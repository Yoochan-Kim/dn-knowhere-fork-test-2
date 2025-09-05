#include "common/metric.h"
#include "faiss/index_io.h"
#include "faiss/vdpu/VdpuIndexHNSW.h"
#include "faiss/cppcontrib/knowhere/impl/CountSizeIOWriter.h"
#include "hnsw_vdpu_config.h"
#include "index/hnsw/impl/IndexConditionalWrapper.h"
#include "index/vdpu/impl/vdpu_brute_force_wrapper.h"
#include "io/memory_io.h"
#include "knowhere/index/index_node.h"
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/feature.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/log.h"
#include "knowhere/utils.h"

namespace knowhere {

template <typename DataType>
class HnswVdpuIndexNode : public IndexNode {
 public:
    HnswVdpuIndexNode(const int32_t version, const Object&) : IndexNode(version) {
        static_assert(std::is_same_v<DataType, fp32>, "VDPU currently only supports fp32");
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool) override {
        auto hnsw_cfg = dynamic_cast<const FaissVdpuHnswConfig&>(*cfg);

        auto metric = Str2FaissMetricType(hnsw_cfg.metric_type.value());
        if (!metric.has_value()) {
            LOG_KNOWHERE_ERROR_ << "Invalid metric type: " << hnsw_cfg.metric_type.value();
            return Status::invalid_metric_type;
        }

        std::unique_ptr<faiss::vdpu::VdpuIndexHNSW> new_index;
        try {
            new_index = std::make_unique<faiss::vdpu::VdpuIndexHNSW>(dataset->GetDim(), hnsw_cfg.M.value(), metric.value(), hnsw_cfg.getVdpuConfig());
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

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config>, bool) override {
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

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset) const override {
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

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset) const override {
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

    static bool
    StaticHasRawData(const knowhere::BaseConfig&, const IndexVersion&) {
        return true;
    }

    bool
    HasRawData(const std::string&) const override {
        return true;
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config>) const override {
        /* TODO(yoochan.kim)
        / GetIndexMeta can be implemented similar to hnswlib HNSW implementation,
        / even though BaseFaissRegularIndexHNSWNode doesn't have it yet. We can extract metadata like ef_construction, M, etc.
        */
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetIndexMeta is not supported for VDPU_HNSW yet");
    }

    Status
    Serialize(BinarySet& binset) const override {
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

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config>) override {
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

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg) override {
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

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<FaissVdpuHnswConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    int64_t
    Dim() const override {
        if (!index_) {
            return 0;
        }
        return index_->d;
    }

    int64_t
    Size() const override {
        if (!index_) {
            return 0;
        }
        // Note(yoochan.kim): HNSW has complex graph structure, so use writer to calculate actual size
        faiss::cppcontrib::knowhere::CountSizeIOWriter writer;
        faiss::write_index(index_.get(), &writer);
        return writer.total_size;
    }

    int64_t
    Count() const override {
        if (!index_) {
            return 0;
        }
        return index_->ntotal;
    }

    std::string
    Type() const override {
        return "INDEX_VDPU_HNSW";
    }

    bool
    IsAdditionalScalarSupported(bool) const override {
        return false;
    }

 private:
    std::unique_ptr<faiss::vdpu::VdpuIndexHNSW> index_;
    std::string metric_type_;
};

KNOWHERE_SIMPLE_REGISTER_GLOBAL(VDPU_HNSW, HnswVdpuIndexNode, fp32, knowhere::feature::MMAP | knowhere::feature::MV | knowhere::feature::FLOAT32);

}  // namespace knowhere