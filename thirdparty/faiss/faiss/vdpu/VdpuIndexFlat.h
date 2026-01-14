#pragma once

#include <faiss/IndexFlatCodes.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndex.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>

namespace faiss::vdpu {

class VdpuIndexFlat : public VdpuIndex<Index> {
    using VdpuIndex<Index>::VdpuIndex;

   public:
    explicit VdpuIndexFlat(
            idx_t dimension,
            MetricType metric = METRIC_L2,
            const VdpuConfig& vdpu_config = VdpuConfig());

    std::vector<float> vectors;

    // Note(yoochan.kim): Use faiss::idx_t for override compatibility with base class Index
    void add(faiss::idx_t num_vectors, const float* vectors_ptr) override;
    void search(
            faiss::idx_t num_queries,
            const float* query_vectors,
            faiss::idx_t k,
            float* distances_ptr,
            faiss::idx_t* labels_ptr,
            const SearchParameters* params = nullptr) const override;

    void reset() override;

    void reconstruct(faiss::idx_t key, float* recons) const override;

   private:
    std::vector<std::pair<idx_t, float>> search_single_query(
            const std::vector<float>& query_vector,
            const VdpuIndexParameters& params) const;
};

} // namespace faiss::vdpu
