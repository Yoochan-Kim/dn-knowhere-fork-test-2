#pragma once

#include <faiss/IndexFlatCodes.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndex.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>

namespace faiss {
class VdpuIndexFlat : public vdpu::VdpuIndex<Index> {
   public:
    explicit VdpuIndexFlat(
            idx_t dimension,
            MetricType metric = METRIC_L2,
            vdpu::VdpuConfig vdpu_config = vdpu::VdpuConfig());
    ~VdpuIndexFlat();

    std::vector<float> vectors;

    void add(idx_t num_vectors, const float* vectors_ptr) override;
    void search(
            idx_t num_queries,
            const float* query_vectors,
            idx_t k,
            float* distances_ptr,
            idx_t* labels_ptr,
            const SearchParameters* params = nullptr) const override;

    void reset() override;
    

   private:
    static constexpr std::size_t kMaxThread = 4; // NOTE: temporary implementation
    static constexpr std::size_t kChunkSize = 1000; // NOTE: temporary implementation

    std::vector<std::pair<float, size_t>> search(
            const std::vector<float>& query_vector,
            size_t k) const;
};
} // namespace faiss
