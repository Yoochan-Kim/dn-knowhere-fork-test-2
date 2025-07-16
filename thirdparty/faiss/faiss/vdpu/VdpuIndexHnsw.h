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
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>

namespace faiss {

struct DistanceComputer;

class VdpuIndexHNSW : public IndexHNSW {
   public:
    VdpuIndexHNSW() {};

    explicit VdpuIndexHNSW(
            int d,
            int M,
            MetricType metric,
            vdpu::VdpuConfig config);

    ~VdpuIndexHNSW() override;

    void add(idx_t n, const float* x) override;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    DistanceComputer* get_distance_computer() const override;

    void reset() override;

    /// VDPU-specific methods
    bool is_vdpu_available() const;
    void add_vectors_to_vdpu_mem(size_t n, const float* x, size_t start_idx);

    vdpu::VdpuConfig vdpu_config;       /// Reference to configuration

    void init_vdpu_engine();

    private:
     ::vdpu::IVDPU* vdpu_{nullptr};       /// VDPU interface (non-owning pointer)
};

} // namespace faiss