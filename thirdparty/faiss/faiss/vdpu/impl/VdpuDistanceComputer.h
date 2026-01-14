/**
 * @file VdpuDistanceComputer.h
 * @brief VDPU-accelerated DistanceComputer implementation
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/impl/DistanceComputer.h>
#include <vdpu_interface.h>
#include <rt_utils/types.h>

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace faiss::vdpu {

using idx_t = rt_utils::idx_t;

/**
 * @brief VDPU-accelerated distance computer
 *
 * Internal implementation detail of VdpuDistanceComputer.
 * Implements faiss::DistanceComputer interface using VDPU hardware.
 */
struct VdpuDistanceComputer : DistanceComputer {
    // Constructor using polymorphism - works with any Index type
    VdpuDistanceComputer(const Index* index, ::vdpu::IVDPU* vdpu, size_t min_idset_size, bool is_cosine, size_t offset = 0);

    void set_query(const float* x) override;
    // Note(yoochan.kim): Use faiss::idx_t for override compatibility with base class DistanceComputer
    float operator()(faiss::idx_t i) override;
    float symmetric_dis(faiss::idx_t i, faiss::idx_t j) override;

    std::vector<std::pair<idx_t, float>> calculate_distance(
            const std::vector<float>& query_vec,
            const std::vector<idx_t>& indices);
    std::vector<std::pair<idx_t, float>> calculate_distance(
            const std::vector<idx_t>& indices);
    std::vector<std::pair<idx_t, float>> calculate_distance(
            const idx_t query_idx,
            const std::vector<idx_t>& indices);
    std::vector<std::pair<idx_t, float>> calculate_distance(
            const std::vector<float>& query_vec,
            const idx_t& target_index);

    const Index* get_index() const { return index_; }
    const float* get_query() const { return query_; }
    const bool is_cosine() const { return is_cosine_; }

private:
    const Index* index_;
    const float* query_ = nullptr;  // query vector pointer
    bool is_cosine_ = true;

    ::vdpu::IVDPU* vdpu_; // non-owning pointer

    std::vector<float> query_buffer_;
    std::vector<float> vector_buffer_;

    const size_t vdpu_offset_;
    const size_t vdpu_min_idset_size_;

    const std::size_t max_batch_size_;
    const std::size_t max_sort_size_;

    std::vector<std::pair<idx_t, float>> calculate_distance_fallback(
            const std::vector<float>& query_vec,
            const std::vector<idx_t>& indices) const;
    std::vector<std::pair<idx_t, float>> calculate_distance_vdpu_batch(
            const std::vector<float>& query_vec,
            const std::vector<idx_t>& indices,
            idx_t start_idx,
            idx_t end_idx);

    float calculate_distance_faiss(
            const float* vec1,
            const float* vec2,
            const size_t& dimension,
            const bool& is_similarity_metric) const;
};

} // namespace faiss::vdpu
