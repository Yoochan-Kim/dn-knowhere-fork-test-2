#pragma once

#include <faiss/IndexFlatCodes.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndex.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>

namespace faiss {
class VdpuIndexFlat : public vdpu::VdpuIndex<Index> {
   public:
    VdpuIndexFlat() : vdpu::VdpuIndex<Index>(){};

    explicit VdpuIndexFlat(
            idx_t dimension,
            MetricType metric = METRIC_L2,
            vdpu::VdpuConfig vdpu_config = vdpu::VdpuConfig());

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
    
    void reconstruct(idx_t key, float* recons) const override;

   private:
    static constexpr std::size_t kChunkSize = 1000; // NOTE: temporary implementation

    std::vector<std::pair<float, size_t>> search_single_query(
            const std::vector<float>& query_vector,
            const vdpu::VdpuIndexParameters& params) const;
};
} // namespace faiss
