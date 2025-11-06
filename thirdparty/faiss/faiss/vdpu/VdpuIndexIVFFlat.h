/**
 * @file VdpuIndexIVFFlat.h
 * @brief VDPU-accelerated IVF index
 *
 * Provides VDPU acceleration while maintaining full compatibility with existing
 * faiss::IndexIVF
 */

#pragma once

#include <faiss/IndexIVFFlat.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndex.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>

namespace faiss::vdpu {

struct DistanceComputer;
class VdpuIndexFlat;

class VdpuIndexIVFFlat : public VdpuIndex<IndexIVFFlat> {
    using VdpuIndex<IndexIVFFlat>::VdpuIndex;

   public:
    explicit VdpuIndexIVFFlat(
            VdpuIndexFlat* quantizer,
            size_t d,
            size_t nlist,
            MetricType metric,
            const VdpuConfig& config);

    void train(idx_t n, const float* x) override;

    void add(idx_t n, const float* x) override;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void search_preassigned(
            idx_t n,
            const float* x,
            idx_t k,
            const idx_t* keys,
            const float* coarse_dis,
            float* distances,
            idx_t* labels,
            bool store_pairs,
            const IVFSearchParameters* params = nullptr,
            IndexIVFStats* ivf_stats = nullptr) const override;

    void add_invlists_vectors_to_vdpu_mem(size_t vector_count, std::optional<size_t> start_idx = std::nullopt);

   private:
    std::vector<std::pair<std::size_t, float>> search_in_cluster(
            const float* query,
            size_t query_dim,
            const idx_t* centroid_index,
            std::size_t centroid_index_size,
            std::size_t k) const;
};

} // namespace faiss::vdpu
