#include "hnsw_vdpu.h"
#include "faiss/index_io.h"
#include "faiss/cppcontrib/knowhere/impl/CountSizeIOWriter.h"
#include "index/hnsw/impl/IndexConditionalWrapper.h"
#include "index/vdpu/impl/vdpu_brute_force_wrapper.h"
#include "io/memory_io.h"
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/feature.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/log.h"
#include "knowhere/utils.h"
#include "hnsw_vdpu_config.h"
#include "index/vdpu/impl/vdpu_utils.h"

namespace knowhere {

template <typename DataType>
HnswVdpuIndexNode<DataType>::HnswVdpuIndexNode(const int32_t version, const Object&) : IndexNode(version) {
    static_assert(std::is_same_v<DataType, fp32>, "VDPU currently only supports fp32");
}

template <typename DataType>
Status
HnswVdpuIndexNode<DataType>::Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool) {
    auto hnsw_cfg = dynamic_cast<const FaissVdpuHnswConfig&>(*cfg);

    auto metric = check_vdpu_metric(hnsw_cfg.metric_type.value());
    if (!metric.has_value()) {
        return metric.error();
    }

    std::unique_ptr<faiss::vdpu::VdpuIndexHNSW> new_index;
    try {
        new_index = createIndex(dataset->GetDim(), hnsw_cfg.M.value(), metric.value(), hnsw_cfg.get_vdpu_config());
    } catch (const faiss::FaissException& e) {
        LOG_KNOWHERE_WARNING_ << "FAISS index creation error: " << e.what();
        return Status::faiss_inner_error;
    }

    new_index->hnsw.efConstruction = hnsw_cfg.efConstruction.value();
    
    try {
        new_index->train(dataset->GetRows(), (const float*)dataset->GetTensor());
    } catch (const faiss::FaissException& e) {
        LOG_KNOWHERE_WARNING_ << "FAISS training error: " << e.what();
        return Status::faiss_inner_error;
    }

    index_ = std::move(new_index);
    metric_type_ = hnsw_cfg.metric_type.value();
    return Status::success;
}

template <typename DataType>
Status
HnswVdpuIndexNode<DataType>::Add(const DataSetPtr dataset, std::shared_ptr<Config>, bool) {
    if (!index_) {
        LOG_KNOWHERE_ERROR_ << "Can not add data to an empty index.";
        return Status::empty_index;
    }

    auto rows = dataset->GetRows();
    try {
        index_->add(rows, reinterpret_cast<const float*>(dataset->GetTensor()));
    } catch (const faiss::FaissException& e) {
        LOG_KNOWHERE_WARNING_ << "FAISS add error: " << e.what();
        return Status::faiss_inner_error;
    }
    return Status::success;
}

template <typename DataType>
expected<DataSetPtr>
HnswVdpuIndexNode<DataType>::Search(const DataSetPtr dataset,
                                    std::unique_ptr<Config> cfg,
                                    const BitsetView& bitset,
                                    milvus::OpContext* op_context [[maybe_unused]]) const {
    if (!index_) {
        return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
    }
    if (!index_->is_trained) {
        return expected<DataSetPtr>::Err(Status::index_not_trained, "index not trained");
    }

    const auto rows = dataset->GetRows();
    auto hnsw_cfg = dynamic_cast<const FaissVdpuHnswConfig&>(*cfg);
    const auto k = hnsw_cfg.k.value();

    feder::hnsw::FederResultUniq feder_result;
    if (hnsw_cfg.trace_visit.value()) {
        if (rows != 1) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "a single query vector is required");
        }
        feder_result = std::make_unique<feder::hnsw::FederResult>();
    }

    auto whether_bf_search = WhetherPerformBruteForceSearch(index_.get(), hnsw_cfg, bitset);
    if (!whether_bf_search.has_value()) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "k parameter is missing");
    }

    std::unique_ptr<knowhere::VdpuIndexBruteForceWrapper<faiss::IndexHNSW>> bf_index_wrapper = nullptr;
    if (whether_bf_search.value()) {
        bf_index_wrapper = std::make_unique<knowhere::VdpuIndexBruteForceWrapper<faiss::IndexHNSW>>(
                            static_cast<faiss::vdpu::VdpuIndex<faiss::IndexHNSW>*>(index_.get()));
    }

    auto hnsw_search_params = std::make_unique<faiss::vdpu::SearchParametersHnswVdpu>();
    hnsw_search_params->use_all_candidates_for_search = hnsw_cfg.use_all_candidates_for_search.value();
    hnsw_search_params->use_minimum_index_of_neighbors = hnsw_cfg.use_minimum_index_of_neighbors.value();
    hnsw_search_params->minimum_count = hnsw_cfg.minimum_count.value();
    hnsw_search_params->k = k;
    hnsw_search_params->hnsw_stats = nullptr;
    hnsw_search_params->feder = feder_result.get();
    hnsw_search_params->kAlpha = bitset.filter_ratio() * 0.7f; // NOTE(yoochan.kim): 0.7f is a kind of "magic number", but it is used in the original code.

    if (hnsw_cfg.ef.has_value()) {
        hnsw_search_params->efSearch = hnsw_cfg.ef.value();
    }

    BitsetViewIDSelector bw_idselector(bitset);
    hnsw_search_params->sel = bitset.empty() ? nullptr : &bw_idselector;

    auto ids = std::make_unique<faiss::idx_t[]>(rows * k);
    auto distances = std::make_unique<float[]>(rows * k);
    // Note(yoochan.kim): -1 sentinel stays as faiss::idx_t (signed), never converted to rt_utils::idx_t (unsigned)
    std::memset(ids.get(), -1, rows * k * sizeof(faiss::idx_t));
    const float* queries_ptr = reinterpret_cast<const float*>(dataset->GetTensor());

    try {
        index_->search(rows, queries_ptr, k, distances.get(), ids.get(), hnsw_search_params.get());
    } catch (const faiss::FaissException& e) {
        LOG_KNOWHERE_WARNING_ << "FAISS search error: " << e.what();
        return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
    }

    if (bf_index_wrapper) {
        try {
            bf_index_wrapper->search(rows, queries_ptr, k, distances.get(), ids.get(),
                                    hnsw_search_params.get(), bitset);
        } catch (const faiss::FaissException& e) {
            LOG_KNOWHERE_WARNING_ << "FAISS brute-force search error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }
    }

    auto res = GenResultDataSet(rows, k, std::move(ids), std::move(distances));

    if (feder_result) {
        Json json_visit_info, json_id_set;
        nlohmann::to_json(json_visit_info, feder_result->visit_info_);
        nlohmann::to_json(json_id_set, feder_result->id_set_);
        res->SetJsonInfo(json_visit_info.dump());
        res->SetJsonIdSet(json_id_set.dump());
    }

    return res;
}

template <typename DataType>
expected<DataSetPtr>
HnswVdpuIndexNode<DataType>::GetVectorByIds(const DataSetPtr dataset,
                                            milvus::OpContext* op_context [[maybe_unused]]) const {
    if (!index_) {
        return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
    }
    if (!index_->is_trained) {
        return expected<DataSetPtr>::Err(Status::index_not_trained, "index not trained");
    }
    
    auto dim = Dim();
    auto rows = dataset->GetRows();
    auto ids = dataset->GetIds();
    
    auto data = std::make_unique<float[]>(dim * rows);
    for (int64_t i = 0; i < rows; ++i) {
        const auto id = ids[i];
        assert(id >= 0 && id < index_->ntotal);
        try {
            index_->reconstruct(id, data.get() + i * dim);
        } catch (const faiss::FaissException& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }
    }
    return GenResultDataSet(rows, dim, std::move(data));
}

template <typename DataType>
bool
HnswVdpuIndexNode<DataType>::StaticHasRawData(const knowhere::BaseConfig&, const IndexVersion&) {
    return true;
}

template <typename DataType>
bool
HnswVdpuIndexNode<DataType>::HasRawData(const std::string&) const {
    return true;
}

template <typename DataType>
expected<DataSetPtr>
HnswVdpuIndexNode<DataType>::GetIndexMeta(std::unique_ptr<Config>) const {
    /* TODO(yoochan.kim)
    / GetIndexMeta can be implemented similar to hnswlib HNSW implementation,
    / even though BaseFaissRegularIndexHNSWNode doesn't have it yet. We can extract metadata like ef_construction, M, etc.
    */
    return expected<DataSetPtr>::Err(Status::not_implemented, "GetIndexMeta is not supported for VDPU_HNSW yet");
}

template <typename DataType>
Status
HnswVdpuIndexNode<DataType>::Serialize(BinarySet& binset) const {
    if (!index_) {
        LOG_KNOWHERE_ERROR_ << "Can not serialize empty index.";
        return Status::empty_index;
    }
    
    MemoryIOWriter writer;
    try {
        faiss::write_index(index_.get(), &writer);
    } catch (const faiss::FaissException& e) {
        LOG_KNOWHERE_WARNING_ << "FAISS serialization error: " << e.what();
        return Status::faiss_inner_error;
    }
    
    size_t data_size = writer.tellg();
    std::shared_ptr<uint8_t[]> data(writer.data());
    binset.Append(Type(), data, data_size);
    return Status::success;
}

template <typename DataType>
Status
HnswVdpuIndexNode<DataType>::Deserialize(const BinarySet& binset, std::shared_ptr<Config>) {
    auto binary = binset.GetByName(Type());
    if (binary == nullptr) {
        LOG_KNOWHERE_ERROR_ << "Invalid binary set.";
        return Status::invalid_binary_set;
    }

    MemoryIOReader reader(binary->data.get(), binary->size);
    faiss::Index* index = nullptr;
    try {
        index = faiss::read_index(&reader);
    } catch (const faiss::FaissException& e) {
        LOG_KNOWHERE_WARNING_ << "FAISS deserialization error: " << e.what();
        return Status::faiss_inner_error;
    }
    
    index_.reset(dynamic_cast<faiss::vdpu::VdpuIndexHNSW*>(index));
    if (!index_) {
        LOG_KNOWHERE_ERROR_ << "Failed to cast index to VdpuIndexHNSW.";
        return Status::faiss_inner_error;
    }
    return Status::success;
}

template <typename DataType>
Status
HnswVdpuIndexNode<DataType>::DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg) {
    auto base_cfg = dynamic_cast<const knowhere::BaseConfig&>(*cfg);

    int io_flags = 0;
    if (base_cfg.enable_mmap.value()) {
        io_flags |= faiss::IO_FLAG_MMAP;
    }

    faiss::Index* index = nullptr;
    try {
        index = faiss::read_index(filename.data(), io_flags);
    } catch (const faiss::FaissException& e) {
        LOG_KNOWHERE_WARNING_ << "FAISS file deserialization error: " << e.what();
        return Status::faiss_inner_error;
    }
    
    index_.reset(dynamic_cast<faiss::vdpu::VdpuIndexHNSW*>(index));
    if (!index_) {
        LOG_KNOWHERE_ERROR_ << "Failed to cast index to VdpuIndexHNSW.";
        return Status::faiss_inner_error;
    }
    return Status::success;
}

template <typename DataType>
std::unique_ptr<BaseConfig>
HnswVdpuIndexNode<DataType>::StaticCreateConfig() {
    return std::make_unique<FaissVdpuHnswConfig>();
}

template <typename DataType>
std::unique_ptr<BaseConfig>
HnswVdpuIndexNode<DataType>::CreateConfig() const {
    return StaticCreateConfig();
}

template <typename DataType>
int64_t
HnswVdpuIndexNode<DataType>::Dim() const {
    if (!index_) {
        return 0;
    }
    return index_->d;
}

template <typename DataType>
int64_t
HnswVdpuIndexNode<DataType>::Size() const {
    if (!index_) {
        return 0;
    }
    // Note(yoochan.kim): HNSW has complex graph structure, so use writer to calculate actual size
    faiss::cppcontrib::knowhere::CountSizeIOWriter writer;
    faiss::write_index(index_.get(), &writer);
    return writer.total_size;
}

template <typename DataType>
int64_t
HnswVdpuIndexNode<DataType>::Count() const {
    if (!index_) {
        return 0;
    }
    return index_->ntotal;
}

template <typename DataType>
std::string
HnswVdpuIndexNode<DataType>::Type() const {
    return knowhere::IndexEnum::INDEX_VDPU_HNSW;
}

template <typename DataType>
bool
HnswVdpuIndexNode<DataType>::IsAdditionalScalarSupported(bool) const {
    return false;
}

template <typename DataType>
std::unique_ptr<faiss::vdpu::VdpuIndexHNSW>
HnswVdpuIndexNode<DataType>::createIndex(int d, int M, faiss::MetricType metric, const faiss::vdpu::VdpuConfig& config) {
    return std::make_unique<faiss::vdpu::VdpuIndexHNSW>(d, M, metric, config);
}

template class HnswVdpuIndexNode<knowhere::fp32>;
KNOWHERE_SIMPLE_REGISTER_GLOBAL(VDPU_HNSW, HnswVdpuIndexNode, fp32, knowhere::feature::MMAP | knowhere::feature::MV | knowhere::feature::FLOAT32);

}  // namespace knowhere
