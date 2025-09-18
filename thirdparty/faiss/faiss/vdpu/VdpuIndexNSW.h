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
   public:
    VdpuIndexNSW() : VdpuIndexHNSW() {}

    explicit VdpuIndexNSW(int d, int M, MetricType metric, VdpuConfig config)
            : VdpuIndexHNSW(d, M, metric, config) {}

    ~VdpuIndexNSW() = default;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    std::vector<std::pair<size_t, float>> nsw_search(
            const std::vector<float>& query_vector,
            const VdpuIndexParameters& params) const;
};

} // namespace faiss::vdpu