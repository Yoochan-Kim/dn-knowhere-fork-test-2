/**
 * @file VdpuDistanceComputer.h
 * @brief VDPU-accelerated DistanceComputer implementation
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/ResultHandler.h>
#include <vdpu_interface.h>

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace faiss::vdpu {

using idx_t = faiss::idx_t;

/**
 * @brief VDPU-accelerated distance computer
 *
 * Internal implementation detail of VdpuDistanceComputer.
 * Implements faiss::DistanceComputer interface using VDPU hardware.
 */
struct VdpuDistanceComputer : DistanceComputer {
    const Index* index;
    ::vdpu::IVDPU* vdpu; // non-owning pointer
    const float* query = nullptr;  // query vector pointer

    std::vector<float> query_buffer_;
    std::vector<float> vector_buffer_;
    
    static constexpr std::size_t kBatchSize = 59000; // NOTE: temporary implementation (vdpu_config::kMaxLinkSize)
    static constexpr std::size_t kMaxVDPUSortSize = 256; // NOTE: temporary implementation (vdpu_config::kMaxVDPUSortSize)

    // Constructor using polymorphism - works with any Index type
    VdpuDistanceComputer(const Index* index, ::vdpu::IVDPU* vdpu);
    void set_query(const float* x) override;
    float operator()(idx_t i) override;
    float operator_fallback(idx_t i) const;
    float symmetric_dis(idx_t i, idx_t j) override;
    float symmetric_dis_fallback(idx_t i, idx_t j) const;

    template <typename FallbackFunc>
    float calculate_vdpu_distance(
            const std::vector<float>& query_vec,
            const std::vector<std::size_t>& indices,
            FallbackFunc fallback_func) const;

    std::vector<std::pair<std::size_t, float>> calculate_distance_fallback(
            const std::vector<float>& query_vec,
            const std::vector<std::size_t>& indices) const;
    std::vector<std::pair<std::size_t, float>> calculate_distance(
            const std::vector<float>& query_vec,
            const std::vector<std::size_t>& indices);
    std::vector<std::pair<std::size_t, float>> calculate_distance(
            const std::vector<std::size_t>& indices);
    std::vector<std::pair<std::size_t, float>> calculate_distance(
            const std::size_t query_idx,
            const std::vector<std::size_t>& indices);
    std::vector<std::pair<std::size_t, float>> calculate_distance(
            const std::vector<float>& query_vec,
            const size_t& index);

    float calculate_distance_faiss(
            const float* vec1,
            const float* vec2,
            const size_t& dimension,
            const bool& is_similarity_metric) const;
};

} // namespace faiss::vdpu