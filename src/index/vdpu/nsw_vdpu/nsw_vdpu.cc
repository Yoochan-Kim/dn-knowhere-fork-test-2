#include "../hnsw_vdpu/hnsw_vdpu.h"
#include "faiss/vdpu/VdpuIndexNSW.h"
#include "knowhere/index/index_factory.h"

namespace knowhere {

template <typename DataType>
class NswVdpuIndexNode : public HnswVdpuIndexNode<DataType> {
 public:
    NswVdpuIndexNode(const int32_t version, const Object& obj)
        : HnswVdpuIndexNode<DataType>(version, obj) {}

    std::string Type() const override {
        return knowhere::IndexEnum::INDEX_VDPU_NSW;
    }

 private:
    std::unique_ptr<faiss::vdpu::VdpuIndexHNSW> createIndex(
        int d, int M, faiss::MetricType metric, const faiss::vdpu::VdpuConfig& config) override {
        return std::make_unique<faiss::vdpu::VdpuIndexNSW>(d, M, metric, config);
    }
};

template class NswVdpuIndexNode<knowhere::fp32>;
KNOWHERE_SIMPLE_REGISTER_GLOBAL(VDPU_NSW, NswVdpuIndexNode, fp32, knowhere::feature::MMAP | knowhere::feature::MV | knowhere::feature::FLOAT32);

}  // namespace knowhere