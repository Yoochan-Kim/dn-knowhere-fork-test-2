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
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params_in) const override;

    DistanceComputer* get_distance_computer() const override;

   private:
    std::unique_ptr<vdpu::VdpuConfig> vdpu_config_; // VDPU configuration
};
} // namespace faiss