#pragma once

#include "knowhere/index/index_node.h"
#include "faiss/vdpu/VdpuIndexHNSW.h"
#include <memory>
#include <string>

namespace knowhere {

template <typename DataType>
class HnswVdpuIndexNode : public IndexNode {
 public:
    HnswVdpuIndexNode(const int32_t version, const Object&);

    Status Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool) override;
    Status Add(const DataSetPtr dataset, std::shared_ptr<Config>, bool) override;
    expected<DataSetPtr> Search(const DataSetPtr dataset,
                                std::unique_ptr<Config> cfg,
                                const BitsetView& bitset,
                                milvus::OpContext* op_context = nullptr) const override;
    expected<DataSetPtr> GetVectorByIds(const DataSetPtr dataset,
                                        milvus::OpContext* op_context = nullptr) const override;
    static bool StaticHasRawData(const knowhere::BaseConfig&, const IndexVersion&);
    bool HasRawData(const std::string&) const override;
    expected<DataSetPtr> GetIndexMeta(std::unique_ptr<Config>) const override;
    Status Serialize(BinarySet& binset) const override;
    Status Deserialize(const BinarySet& binset, std::shared_ptr<Config>) override;
    Status DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg) override;
    static std::unique_ptr<BaseConfig> StaticCreateConfig();
    std::unique_ptr<BaseConfig> CreateConfig() const override;
    int64_t Dim() const override;
    int64_t Size() const override;
    int64_t Count() const override;
    std::string Type() const override;
    bool IsAdditionalScalarSupported(bool) const override;

 private:
    virtual std::unique_ptr<faiss::vdpu::VdpuIndexHNSW> createIndex(
        int d, int M, faiss::MetricType metric, const faiss::vdpu::VdpuConfig& config);

    std::unique_ptr<faiss::vdpu::VdpuIndexHNSW> index_;
    std::string metric_type_;
};

}  // namespace knowhere
