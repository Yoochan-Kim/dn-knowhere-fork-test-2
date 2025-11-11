/**
 * @file VdpuDistanceComputer.h
 * @brief VDPU-accelerated DistanceComputer implementation
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/impl/DistanceComputer.h>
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
    // Constructor using polymorphism - works with any Index type
    VdpuDistanceComputer(const Index* index, ::vdpu::IVDPU* vdpu, size_t min_idset_size, bool is_cosine, size_t offset = 0);

    void set_query(const float* x) override;
    float operator()(idx_t i) override;
    float symmetric_dis(idx_t i, idx_t j) override;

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

    std::vector<std::pair<std::size_t, float>> calculate_distance_fallback(
            const std::vector<float>& query_vec,
            const std::vector<std::size_t>& indices) const;
    std::vector<std::pair<std::size_t, float>> calculate_distance_vdpu_batch(
            const std::vector<float>& query_vec,
            const std::vector<std::size_t>& indices,
            size_t start_idx,
            size_t end_idx);

    float calculate_distance_faiss(
            const float* vec1,
            const float* vec2,
            const size_t& dimension,
            const bool& is_similarity_metric) const;
};

} // namespace faiss::vdpu