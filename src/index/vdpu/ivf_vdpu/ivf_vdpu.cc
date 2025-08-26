#include "common/metric.h"
#include "faiss/IndexFlat.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "faiss/index_io.h"
#include "faiss/vdpu/VdpuIndexIVFFlat.h"
#include "faiss/IndexFlatElkan.h"
#include "ivf_vdpu_config.h"
#include "io/memory_io.h"
#include "knowhere/index/index_node.h"
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/config.h"
#include "knowhere/feature.h"
#include "knowhere/feder/IVFFlat.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/log.h"
#include "knowhere/utils.h"
#include <unordered_set>

namespace knowhere {

namespace {
int64_t
MatchNlist(int64_t size, int64_t nlist) {
    const int64_t MIN_POINTS_PER_CENTROID = 39; // magic number from ivf.cc

    if (nlist * MIN_POINTS_PER_CENTROID > size) {
        LOG_KNOWHERE_WARNING_ << "nlist(" << nlist << ") is too large, adjust to a proper value";
        nlist = std::max(static_cast<int64_t>(1), size / MIN_POINTS_PER_CENTROID);
        LOG_KNOWHERE_WARNING_ << "Row num " << size << " match nlist " << nlist;
    }
    return nlist;
}

std::unique_ptr<faiss::IndexFlat>
to_index_flat(std::unique_ptr<faiss::IndexFlat>&& index) {
    return std::make_unique<faiss::IndexFlat>(std::move(*index));
}
}

template <typename DataType>
class IvfVdpuIndexNode : public IndexNode {
 public:
    IvfVdpuIndexNode(const int32_t version, const Object&) : IndexNode(version) {
        // Note(yoochan.kim): VDPU currently only supports fp32
        static_assert(std::is_same_v<DataType, fp32>, "VDPU currently only supports fp32");
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool) override {
        // Note(yoochan.kim): Using direct execution instead of ThreadPool for better performance.
        // ThreadPool in ivf.cc actually degrades priority (nice +10) vs main thread (nice 0).
        // See JIRA: https://dnotitia.atlassian.net/browse/RT-970?focusedCommentId=16733
        
        const auto& ivf_cfg = dynamic_cast<const IvfVdpuConfig&>(*cfg);
        
        auto metric = Str2FaissMetricType(ivf_cfg.metric_type.value());
        if (!metric.has_value()) {
            LOG_KNOWHERE_ERROR_ << "Invalid metric type: " << ivf_cfg.metric_type.value();
            return Status::invalid_metric_type;
        }
        
        auto dim = dataset->GetDim();
        auto rows = dataset->GetRows();
        auto nlist = MatchNlist(rows, ivf_cfg.nlist.value());
        
        const bool use_elkan = ivf_cfg.use_elkan.value_or(true);
        
        // Note(yoochan.kim): Elkan k-means for better recall (slower but more accurate clustering), 
        // is_cosine=false for quantizer. Same as in ivf.cc
        // See JIRA: https://dnotitia.atlassian.net/browse/RT-988?focusedCommentId=16741
        std::unique_ptr<faiss::IndexFlat> quantizer =
            std::make_unique<faiss::IndexFlatElkan>(dim, metric.value(), false, use_elkan);
        
        index_ = std::make_unique<faiss::VdpuIndexIVFFlat>(
            quantizer.get(), dim, nlist, metric.value(), ivf_cfg.getVdpuConfig());
        
        index_->train(rows, (const float*)dataset->GetTensor());
        
        quantizer = to_index_flat(std::move(quantizer));
        index_->quantizer = quantizer.release();
        index_->own_fields = true;
        index_->make_direct_map(true);
        
        return Status::success;
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config>, bool) override {
        if (!index_) {
            LOG_KNOWHERE_ERROR_ << "Can not add data to empty VDPU IVF index.";
            return Status::empty_index;
        }
        index_->add(dataset->GetRows(), (const float*)dataset->GetTensor());
        return Status::success;
    }

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset) const override {
        if (!index_) {
            LOG_KNOWHERE_WARNING_ << "search on empty index";
            return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
        }
        if (!index_->is_trained) {
            LOG_KNOWHERE_WARNING_ << "index not trained";
            return expected<DataSetPtr>::Err(Status::index_not_trained, "index not trained");
        }

        const auto& ivf_cfg = dynamic_cast<const IvfVdpuConfig&>(*cfg);
        
        auto data = dataset->GetTensor();
        auto query_count = dataset->GetRows();
        if (bool is_cosine = IsMetricType(ivf_cfg.metric_type.value(), knowhere::metric::COSINE); is_cosine) {
            std::unique_ptr<float[]> normalized_data = nullptr;
            normalized_data = CopyAndNormalizeVecs((const float*)data, query_count, dataset->GetDim());
            data = normalized_data.get();
        }

        faiss::IVFSearchParameters ivf_search_params;
        ivf_search_params.nprobe = ivf_cfg.nprobe.value();
        ivf_search_params.max_codes = 0;

        BitsetViewIDSelector bw_idselector(bitset);
        faiss::IDSelector* id_selector = (bitset.empty()) ? nullptr : &bw_idselector;
        ivf_search_params.sel = id_selector;

        auto k = ivf_cfg.k.value();
        auto ids = std::make_unique<int64_t[]>(k * query_count);
        auto distances = std::make_unique<float[]>(k * query_count);

        try {
            index_->search(query_count, (const float*)data, k, 
                          distances.get(), ids.get(), &ivf_search_params);
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }

        return GenResultDataSet(query_count, k, std::move(ids), std::move(distances));
    }

    expected<DataSetPtr>
    RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "RangeSearch not supported for VDPU_IVF_FLAT yet");
    }

    // Note(yoochan.kim): VdpuIndexIVFFlat inherits reconstruct functionality from IndexIVF base class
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
    HasRawData(const std::string& metric_type) const override {
        return true;
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config>) const override {
        if (!index_) {
            LOG_KNOWHERE_WARNING_ << "get index meta on empty index";
            return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
        }

        auto ivf_index = dynamic_cast<faiss::IndexIVF*>(index_.get());
        auto ivf_quantizer = dynamic_cast<faiss::IndexFlat*>(ivf_index->quantizer);

        int64_t dim = ivf_index->d;
        int64_t nlist = ivf_index->nlist;
        int64_t ntotal = ivf_index->ntotal;

        feder::ivfflat::IVFFlatMeta meta(nlist, dim, ntotal);
        std::unordered_set<int64_t> id_set;

        for (int32_t i = 0; i < nlist; ++i) {
            std::unique_ptr<faiss::InvertedLists::ScopedIds> sids =
                std::make_unique<faiss::InvertedLists::ScopedIds>(index_->invlists, i);

            auto node_num = index_->invlists->list_size(i);
            auto node_id_codes = sids->get();

            auto centroid_vec = ivf_quantizer->get_xb() + i * dim;

            meta.AddCluster(i, node_id_codes, node_num, centroid_vec, dim);
        }

        Json json_meta, json_id_set;
        nlohmann::to_json(json_meta, meta);
        nlohmann::to_json(json_id_set, id_set);
        return GenResultDataSet(json_meta.dump(), json_id_set.dump());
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
        
        auto data_size = writer.tellg();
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
        
        index_.reset(dynamic_cast<faiss::VdpuIndexIVFFlat*>(index));
        if (!index_) {
            LOG_KNOWHERE_ERROR_ << "Failed to cast to VdpuIndexIVFFlat.";
            return Status::invalid_binary_set;
        }
        index_->make_direct_map(true);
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
        
        index_.reset(dynamic_cast<faiss::VdpuIndexIVFFlat*>(index));
        if (!index_) {
            LOG_KNOWHERE_ERROR_ << "Failed to cast to VdpuIndexIVFFlat.";
            return Status::invalid_binary_set;
        }
        index_->make_direct_map(true);
        return Status::success;
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<IvfVdpuConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    int64_t
    Dim() const override {
        if (!index_) {
            return -1;
        }
        return index_->d;
    }

    int64_t
    Size() const override {
        if (!index_) {
            return 0;
        }
        auto nb = index_->invlists->compute_ntotal();
        auto nlist = index_->nlist;
        auto code_size = index_->code_size;
        return ((nb + nlist) * (code_size + sizeof(int64_t)));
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
        return knowhere::IndexEnum::INDEX_VDPU_IVF_FLAT;
    }
    
 private:
    std::unique_ptr<faiss::VdpuIndexIVFFlat> index_ = nullptr;
};

KNOWHERE_SIMPLE_REGISTER_GLOBAL(VDPU_IVF_FLAT, IvfVdpuIndexNode, fp32, knowhere::feature::MMAP | knowhere::feature::FLOAT32)

} // namespace knowhere