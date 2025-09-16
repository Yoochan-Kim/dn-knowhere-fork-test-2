/**
 * @file VdpuDistanceComputer.cpp
 * @brief Implementation of VDPU-accelerated DistanceComputer
 */

#include <faiss/FaissHook.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/utils/distances.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>

#include <vdpu_interface.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace faiss::vdpu {

// VdpuDistanceComputer implementation
VdpuDistanceComputer::VdpuDistanceComputer(
        const Index* index,
        ::vdpu::IVDPU* vdpu)
        : index(index), vdpu(vdpu) {
    query_buffer_.resize(index->d);
    vector_buffer_.resize(index->d);
}

void VdpuDistanceComputer::set_query(const float* x) {
    query = x;
    if (x != nullptr && index != nullptr) {
        query_buffer_.assign(x, x + index->d);
    }
}

template <typename FallbackFunc>
float VdpuDistanceComputer::calculate_vdpu_distance(
        const std::vector<float>& query_vec,
        const std::vector<size_t>& indices,
        FallbackFunc fallback_func) const {
    std::vector<std::pair<size_t, float>> results;
    try {
        results = vdpu->calculate_distance(query_vec, indices);
    } catch (const std::system_error& e) {
        std::cout << "[DEBUG][Warning] VDPU distance calculation failed: "
                  << e.what() << ", falling back to CPU calculation\n";
        return fallback_func();
    }

    if (!results.empty()) {
        return results[0].second; // second is float distance
    } else {
        std::cout
                << "[DEBUG][Warning] VDPU distance calculation returned empty results, "
                << "falling back to CPU calculation\n";
        return fallback_func();
    }
}

float VdpuDistanceComputer::operator()(idx_t i) {
    if (vdpu == nullptr || index == nullptr || i < 0 || query == nullptr) {
        return std::numeric_limits<float>::infinity();
    }

    query_buffer_.assign(query, query + index->d);

    return calculate_vdpu_distance(
            query_buffer_,
            std::vector<std::size_t>{static_cast<std::size_t>(i)},
            [this, i]() { return operator_fallback(i); });
}

float VdpuDistanceComputer::operator_fallback(idx_t i) const {
    std::vector<float> vector_i(index->d);
    index->reconstruct(i, vector_i.data());
    return calculate_distance_faiss(
            query,
            vector_i.data(),
            index->d,
            is_similarity_metric(index->metric_type));
}

float VdpuDistanceComputer::symmetric_dis(idx_t i, idx_t j) {
    if (vdpu == nullptr || index == nullptr || i < 0 || j < 0) {
        return std::numeric_limits<float>::infinity();
    }

    vector_buffer_.resize(index->d);
    index->reconstruct(i, vector_buffer_.data());

    return calculate_vdpu_distance(
            vector_buffer_,
            std::vector<std::size_t>{static_cast<std::size_t>(j)},
            [this, i, j]() { return symmetric_dis_fallback(i, j); });
}

float VdpuDistanceComputer::symmetric_dis_fallback(idx_t i, idx_t j) const {
    std::vector<float> vector_i(index->d);
    std::vector<float> vector_j(index->d);
    index->reconstruct(i, vector_i.data());
    index->reconstruct(j, vector_j.data());
    return calculate_distance_faiss(
            vector_i.data(),
            vector_j.data(),
            index->d,
            is_similarity_metric(index->metric_type));
}

std::vector<std::pair<std::size_t, float>> VdpuDistanceComputer::
        calculate_distance_fallback(
                const std::vector<float>& query_vec,
                const std::vector<std::size_t>& indices) const {
    std::vector<std::pair<std::size_t, float>> results;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        std::vector<float> vector_i(index->d);
        index->reconstruct(indices[i], vector_i.data());
        results.push_back(std::make_pair(
                indices[i],
                calculate_distance_faiss(
                        query_vec.data(),
                        vector_i.data(),
                        index->d,
                        is_similarity_metric(index->metric_type))));
    }
    return results;
}

std::vector<std::pair<std::size_t, float>> VdpuDistanceComputer::
        calculate_distance(
                const std::vector<float>& query_vec,
                const std::vector<std::size_t>& indices) {
    if (indices.empty()) {
        std::cout
                << "[DEBUG][Warning] VDPU distance calculation returned empty results, \n";
        return {};
    }

    const std::size_t num_batches = (indices.size() + kBatchSize - 1) / kBatchSize;
    std::vector<std::pair<std::size_t, float>> all_results;
    all_results.resize(std::min(kMaxVDPUSortSize * num_batches, indices.size()));
    
    std::size_t result_count = 0;
    for (std::size_t start_idx = 0; start_idx < indices.size(); start_idx += kBatchSize) {
        const std::size_t end_idx = std::min(start_idx + kBatchSize, indices.size());
        const std::vector<std::size_t> batch_indices(indices.begin() + start_idx, indices.begin() + end_idx);
        
        std::vector<std::pair<std::size_t, float>> results;
        try {
            results = vdpu->calculate_distance(query_vec, batch_indices);
            if (results.empty()) {
                throw std::system_error(std::make_error_code(std::errc::io_error), "VDPU returned empty result");
            }
        } catch (const std::system_error& e) {
            std::cout << "[DEBUG][Warning] VDPU distance calculation failed: "
                      << e.what() << ", falling back to CPU calculation\n";
            results = calculate_distance_fallback(query_vec, batch_indices);
        }
        
        std::copy(results.begin(), results.end(), all_results.begin() + result_count);
        result_count += results.size();
    }
    
    // NOTE(yoochan.kim): idset(indices) has duplicated ids, so result_count can be less than indices.size()
    all_results.resize(result_count);

    std::sort(all_results.begin(), all_results.end(), 
              [](const auto& a, const auto& b) { return a.second < b.second; });

    return all_results;
}

std::vector<std::pair<std::size_t, float>> VdpuDistanceComputer::
        calculate_distance(const std::vector<std::size_t>& indices) {
    return calculate_distance(query_buffer_, indices);
}

std::vector<std::pair<std::size_t, float>> VdpuDistanceComputer::
        calculate_distance(
                const std::size_t query_idx,
                const std::vector<std::size_t>& indices) {
    std::vector<float> query_vec(index->d);
    index->reconstruct(query_idx, query_vec.data());
    return calculate_distance(query_vec, indices);
}

std::vector<std::pair<std::size_t, float>> VdpuDistanceComputer::
        calculate_distance(
                const std::vector<float>& query_vec,
                const std::size_t& target_index) {
    std::vector<std::size_t> indices{target_index};
    return calculate_distance(query_vec, indices);
}

float VdpuDistanceComputer::calculate_distance_faiss(
        const float* vec1,
        const float* vec2,
        const size_t& dimension,
        const bool& is_similarity_metric) const {
    // NOTE: cosine distance is only calculated for normalized vectors
    return is_similarity_metric ? 1 - fvec_inner_product(vec1, vec2, dimension)
                                : fvec_L2sqr(vec1, vec2, dimension);
}

} // namespace faiss::vdpu