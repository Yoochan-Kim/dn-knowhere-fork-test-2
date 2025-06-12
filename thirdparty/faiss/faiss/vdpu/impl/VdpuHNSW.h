/**
 * @file VdpuHNSW.h
 * @brief VDPU-accelerated HNSW implementation
 */

#pragma once

#include <faiss/IndexHNSW.h>
#include <faiss/impl/HNSW.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <vdpu_interface.h>

#include <iostream>
#include <memory>

// Forward declarations
namespace vdpu {
class IVDPU;
}

namespace faiss {

namespace vdpu {

/**
 * @brief VDPU-accelerated distance computer
 *
 * Internal implementation detail of VdpuHNSW.
 * Implements faiss::DistanceComputer interface using VDPU hardware.
 */
struct VdpuDistanceComputer : DistanceComputer {
    const IndexHNSW* index;
    ::vdpu::IVDPU* vdpu; // non-owning pointer
    const float* query;  // query vector pointer
    size_t dimension_;   // vector dimension

    VdpuDistanceComputer(const IndexHNSW* index, ::vdpu::IVDPU* vdpu);
    void set_query(const float* x) override;
    float operator()(idx_t i) override;
    float operator_fallback(idx_t i);
    float symmetric_dis(idx_t i, idx_t j) override;
    float symmetric_dis_fallback(idx_t i, idx_t j);
};

/**
 * @brief VDPU-accelerated HNSW implementation
 *
 * Extends HNSW implementation with VDPU acceleration.
 * Manages vector data storage and VDPU operations directly.
 */
struct VdpuHNSW : HNSW {
    ::vdpu::IVDPU* vdpu_;      /// VDPU interface (non-owning pointer)
    const VdpuConfig* config_; /// Reference to configuration
    int dimension_;            /// Vector dimension
    MetricType metric_type_;   /// Distance metric type

    explicit VdpuHNSW(
            int M,
            int d,
            MetricType metric = METRIC_L2,
            const VdpuConfig* config = nullptr)
            : HNSW(M),
              vdpu_(nullptr),
              config_(config),
              dimension_(d),
              metric_type_(metric) {
        std::cout << "VdpuHNSW: Constructor called with M=" << M << ", d=" << d
                  << std::endl;
        if (config_) {
            std::cout << "VdpuHNSW: Config provided, initializing VDPU engine"
                      << std::endl;
            init_vdpu_engine();
        } else {
            std::cout
                    << "VdpuHNSW: No config provided, VDPU engine initialization deferred"
                    << std::endl;
        }
    }
    ~VdpuHNSW() {
        std::cout << "VdpuHNSW: Destructor called" << std::endl;
        if (vdpu_) {
            vdpu_->destroyInstance();
        }
    }

    void init_vdpu_engine();
    bool is_vdpu_available() const;

    void set_config(const VdpuConfig* config) {
        config_ = config;
        if (config_) {
            init_vdpu_engine();
        }
    }

    /**
     * @brief Create distance computer for VDPU-accelerated search
     * @param index Parent index instance
     * @return Distance computer instance
     */
    DistanceComputer* get_distance_computer(const IndexHNSW* index) const;

    /**
     * @brief Add vectors to VDPU memory
     * @param n Number of vectors
     * @param x Vector data
     * @param start_idx Starting index for storage
     */
    void add_vectors_to_vdpu_mem(size_t n, const float* x, size_t start_idx);

    /**
     * @brief Reset VDPU HNSW state
     */
    void reset();

    /**
     * @brief Check if VDPU can process the given ID set
     * @param idset_size Size of the ID set
     * @return true if conditions are met for VDPU processing
     */
    bool check_vdpu_work_condition(size_t idset_size) const {
        return config_ && config_->check_vdpu_work_condition(idset_size);
    }

    /**
     * @brief Set minimum size for VDPU ID sets
     */
    void set_min_idset_size(size_t size) {
        if (config_) { // TODO: replace with default value
            const_cast<VdpuConfig*>(config_)->vdpu_min_idset_size_ = size;
        }
    }

    /**
     * @brief Enable or disable ID set logging
     */
    void set_log_idset(bool enable) {
        if (config_) { // TODO: replace with default value
            const_cast<VdpuConfig*>(config_)->log_idset = enable;
        }
    }
};

} // namespace vdpu
} // namespace faiss