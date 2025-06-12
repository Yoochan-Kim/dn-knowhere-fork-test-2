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
#include <rt_utils/idset_counter.h>

#include <memory>

namespace faiss {

struct DistanceComputer;

/**
 * @brief VDPU-accelerated HNSW index
 *
 * Extends IndexHNSW to add VDPU acceleration
 */
class VdpuIndexHNSW : public IndexHNSW {
 public:
  vdpu::VdpuHNSW vdpu_hnsw;

  explicit VdpuIndexHNSW(int d = 0, int M = 32, MetricType metric = METRIC_L2);
  explicit VdpuIndexHNSW(Index* storage, int M = 32);

  ~VdpuIndexHNSW() override;

  void add(idx_t n, const float* x) override;
  void search(idx_t n, const float* x, idx_t k, float* distances, idx_t* labels, const SearchParameters* params_in) const override;

  DistanceComputer* get_distance_computer() const override;

  bool is_vdpu_available() const;

  void set_log_idset(bool enable) { 
    if (vdpu_config_) {
      vdpu_config_->log_idset = enable;
    }
  }

  void set_min_idset_size(size_t size) {
    if (vdpu_config_) {
      vdpu_config_->vdpu_min_idset_size_ = size;
    }
  }

  void set_vdpu_config(vdpu::VdpuConfig* config) {
    if (vdpu_config_) {
      delete vdpu_config_;
    }
    vdpu_config_ = config;
    if (vdpu_config_) {
      init_();
    }
  }

  const vdpu::VdpuConfig* get_config() const { return vdpu_config_; }

  const rt_utils::IDsetCounter& get_idset_counter() const {
    return idset_counter_;
  }

 private:
  vdpu::VdpuConfig* vdpu_config_;  // VDPU configuration
  rt_utils::IDsetCounter idset_counter_;

  void init_();
};

/**
 * @brief Create VDPU-accelerated HNSW index
 */
std::unique_ptr<IndexHNSW> create_vdpu_hnsw_index(
    int d, int M = 32, MetricType metric = METRIC_L2);

}  // namespace faiss