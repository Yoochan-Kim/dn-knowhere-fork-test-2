/**
 * @file VdpuDistanceComputer.h
 * @brief VDPU-accelerated DistanceComputer implementation
 */

#pragma once

#include <faiss/IndexHNSW.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/ResultHandler.h>
#include <vdpu_interface.h>

#include <cstddef>
#include <memory>

namespace faiss {
namespace vdpu {

/**
 * @brief VDPU-accelerated distance computer
 *
 * Internal implementation detail of VdpuDistanceComputer.
 * Implements faiss::DistanceComputer interface using VDPU hardware.
 */
struct VdpuDistanceComputer : DistanceComputer {
    const IndexHNSW* index;
    ::vdpu::IVDPU* vdpu; // non-owning pointer
    const float* query;  // query vector pointer

    std::vector<float> query_buffer_;
    std::vector<float> vector_buffer_;

    VdpuDistanceComputer(const IndexHNSW* index, ::vdpu::IVDPU* vdpu);
    void set_query(const float* x) override;
    float operator()(idx_t i) override;
    float operator_fallback(idx_t i);
    float symmetric_dis(idx_t i, idx_t j) override;
    float symmetric_dis_fallback(idx_t i, idx_t j);

    template <typename FallbackFunc>
    float calculate_vdpu_distance(
            const std::vector<float>& query_vec,
            const std::vector<size_t>& indices,
            FallbackFunc fallback_func);

    std::vector<std::pair<size_t, float>> calculate_distance_fallback(
            const std::vector<float>& query_vec,
            const std::vector<size_t>& indices);
    std::vector<std::pair<size_t, float>> calculate_distance(
            const std::vector<float>& query_vec,
            const std::vector<size_t>& indices);
    std::vector<std::pair<size_t, float>> calculate_distance(
            const std::vector<size_t>& indices);
    std::vector<std::pair<size_t, float>> calculate_distance(
            const size_t query_idx,
            const std::vector<size_t>& indices);
    std::vector<std::pair<size_t, float>> calculate_distance(
            const std::vector<float>& query_vec,
            const size_t& index);
};
} // namespace vdpu
} // namespace faiss