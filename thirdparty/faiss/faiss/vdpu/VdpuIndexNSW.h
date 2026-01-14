/**
 * @file VdpuIndexNSW.h
 * @brief VDPU-accelerated NSW index
 *
 * Provides NSW (Navigable Small World) index with VDPU acceleration
 * by inheriting from VdpuIndexHNSW
 */

#pragma once

#include <faiss/vdpu/VdpuIndexHNSW.h>

namespace faiss::vdpu {

class VdpuIndexNSW : public VdpuIndexHNSW {
    using VdpuIndexHNSW::VdpuIndexHNSW;

   public:
    explicit VdpuIndexNSW(int d, int M, MetricType metric, const VdpuConfig& config)
            : VdpuIndexHNSW(d, M, metric, config) {}

    // Note(yoochan.kim): Use faiss::idx_t for override compatibility with base class IndexHNSW
    void search(
            faiss::idx_t n,
            const float* x,
            faiss::idx_t k,
            float* distances,
            faiss::idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    std::vector<std::pair<idx_t, float>> nsw_search(
            const std::vector<float>& query_vector,
            const VdpuIndexParameters& params) const;
};

} // namespace faiss::vdpu