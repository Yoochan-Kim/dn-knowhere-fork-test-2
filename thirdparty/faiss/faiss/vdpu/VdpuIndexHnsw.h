/**
 * @file VdpuIndexHnsw.h
 * @brief VDPU-accelerated HNSW index
 *
 * Provides VDPU acceleration while maintaining full compatibility with existing
 * faiss::IndexHNSW
 */

#pragma once

#include <faiss/IndexHNSW.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/impl/VdpuHNSW.h>

namespace faiss {

struct DistanceComputer;

class VdpuIndexHNSW : public IndexHNSW {
   public:
    vdpu::VdpuHNSW vdpu_hnsw;

    explicit VdpuIndexHNSW(
            int d,
            int M,
            MetricType metric,
            const vdpu::VdpuConfig& config);
    explicit VdpuIndexHNSW(
            Index* storage,
            int M,
            const vdpu::VdpuConfig& config);

    ~VdpuIndexHNSW() override;

    void add(idx_t n, const float* x) override;

    DistanceComputer* get_distance_computer() const override;

    void hnsw_add_vertices(
            IndexHNSW& index_hnsw,
            size_t n0,
            size_t n,
            const float* x,
            bool verbose,
            bool preset_levels) override;
    // SEARCH
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params_in);

    template <class BlockResultHandler>
    void hnsw_search(
            const IndexHNSW* index,
            idx_t n,
            const float* x,
            BlockResultHandler& bres,
            const SearchParameters* params_in);
};
} // namespace faiss