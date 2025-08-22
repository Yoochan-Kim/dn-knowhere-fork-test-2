#include "common/metric.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "faiss/index_io.h"
#include "faiss/vdpu/VdpuIndexFlat.h"
#include "flat_vdpu_config.h"
#include "io/memory_io.h"
#include "knowhere/index/index_node.h"
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/feature.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/log.h"
#include "knowhere/utils.h"

namespace knowhere {

template <typename DataType>
class FlatVdpuIndexNode : public IndexNode {
// Note(yoochan.kim): This class is refactored from FlatIndexNode in src/index/flat/flat.cc
 public:
    FlatVdpuIndexNode(const int32_t version, const Object&) : IndexNode(version) {
        // Note(yoochan.kim): VDPU currently only supports fp32
        static_assert(std::is_same_v<DataType, fp32>, "VDPU currently only supports fp32");
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool) override {
        const auto& f_cfg = dynamic_cast<const FlatVdpuConfig&>(*cfg);
        auto dim = dataset->GetDim();

        auto metric = Str2FaissMetricType(f_cfg.metric_type.value());
        if (!metric.has_value()) {
            LOG_KNOWHERE_ERROR_ << "unsupported metric type: " << f_cfg.metric_type.value();
            return metric.error();
        }

        this->index_ = std::make_unique<faiss::VdpuIndexFlat>(
            dim, metric.value(), f_cfg.getVdpuConfig());

        return Status::success;
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool) override {
        if (!this->index_) {
            LOG_KNOWHERE_ERROR_ << "Can not add data to empty VDPU Flat index.";
            return Status::empty_index;
        }
        
        const auto& f_cfg = dynamic_cast<const FlatVdpuConfig&>(*cfg);

        if (bool is_cosine = IsMetricType(f_cfg.metric_type.value(), knowhere::metric::COSINE); is_cosine) {
            auto normalized_data = CopyAndNormalizeVecs((const DataType*)dataset->GetTensor(), 
                                                       dataset->GetRows(), dataset->GetDim());
            index_->add(dataset->GetRows(), normalized_data.get());
        } else {
            index_->add(dataset->GetRows(), (const DataType*)dataset->GetTensor());
        }
        return Status::success;
    }

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset) const override {
        if (!this->index_) {
            LOG_KNOWHERE_WARNING_ << "search on empty index";
            return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
        }

        const auto& f_cfg = dynamic_cast<const FlatVdpuConfig&>(*cfg);
        auto k = f_cfg.k.value();
        auto query_count = dataset->GetRows();
        auto len = k * query_count;
        auto ids = std::make_unique<int64_t[]>(len);
        auto distances = std::make_unique<float[]>(len);

        BitsetViewIDSelector bw_idselector(bitset);
        faiss::IDSelector* id_selector = (bitset.empty()) ? nullptr : &bw_idselector;

        faiss::SearchParameters search_params;
        search_params.sel = id_selector;
        
        if (bool is_cosine = IsMetricType(f_cfg.metric_type.value(), knowhere::metric::COSINE); is_cosine) {
            auto normalized_query = CopyAndNormalizeVecs((const DataType*)dataset->GetTensor(), 
                                                        dataset->GetRows(), dataset->GetDim());
            index_->search(query_count, normalized_query.get(), k, distances.get(), ids.get(), &search_params);
        } else {
            index_->search(query_count, (const float*)dataset->GetTensor(), k, distances.get(), ids.get(), &search_params);
        }

        return GenResultDataSet(query_count, k, std::move(ids), std::move(distances));
    }

    expected<DataSetPtr>
    RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "RangeSearch not supported for VDPU_FLAT yet");
    }

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetVectorByIds not supported for VDPU_FLAT yet");
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        const auto& f_cfg = dynamic_cast<const FlatConfig&>(config);
        if (knowhere::Version(version) <= Version::GetMinimalVersion()) {
            return !IsMetricType(f_cfg.metric_type.value(), metric::COSINE);
        } else {
            return true;
        }
    }

    bool
    HasRawData(const std::string& metric_type) const override {
        if (this->version_ <= Version::GetMinimalVersion()) {
            return !IsMetricType(metric_type, metric::COSINE);
        } else {
            return true;
        }
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config>) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetIndexMeta not supported for VDPU_FLAT yet");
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
        // Note(yoochan.kim): uint8_t[] required by BinarySet API
        // Note(yoochan.kim): MemoryIOWriter does not destroy data, ownership transferred to BinarySet
        std::shared_ptr<uint8_t[]> data(writer.data());
        binset.Append(Type(), data, data_size);
        return Status::success;
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config>) override {
        std::vector<std::string> names = {Type()};
        auto binary = binset.GetByNames(names);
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

        index_.reset(dynamic_cast<faiss::VdpuIndexFlat*>(index));
        if (!index_) {
            LOG_KNOWHERE_ERROR_ << "Failed to cast index to VdpuIndexFlat.";
            return Status::faiss_inner_error;
        }
        return Status::success;
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg) override {
        auto flat_cfg = dynamic_cast<const knowhere::BaseConfig&>(*cfg);

        int io_flags = 0;
        if (flat_cfg.enable_mmap.value()) {
            io_flags |= faiss::IO_FLAG_MMAP_IFC;
        }

        faiss::Index* index = nullptr;
        try {
            index = faiss::read_index(filename.c_str(), io_flags);
        } catch (const faiss::FaissException& e) {
            LOG_KNOWHERE_WARNING_ << "FAISS deserialization error: " << e.what();
            return Status::faiss_inner_error;
        }
        index_.reset(static_cast<faiss::VdpuIndexFlat*>(index));
        if (!index_) {
            LOG_KNOWHERE_ERROR_ << "Failed to cast index to VdpuIndexFlat.";
            return Status::faiss_inner_error;
        }
        return Status::success;
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<FlatVdpuConfig>();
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

    // NOTE(yoochan.kim): Size() calculates CPU memory only, not VDPU hardware memory
    int64_t
    Size() const override {
        if (!index_) {
            return 0;
        }
        return index_->ntotal * index_->d * sizeof(DataType);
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
        return knowhere::IndexEnum::INDEX_VDPU_FLAT;
    }
    
 private:
    std::unique_ptr<faiss::VdpuIndexFlat> index_ = nullptr;
};


KNOWHERE_SIMPLE_REGISTER_GLOBAL(VDPU_FLAT, FlatVdpuIndexNode, fp32,
                                  knowhere::feature::NO_TRAIN | knowhere::feature::KNN | knowhere::feature::FLOAT32)

} // namespace knowhere