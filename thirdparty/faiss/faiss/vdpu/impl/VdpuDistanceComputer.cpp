/**
 * @file VdpuDistanceComputer.cpp
 * @brief Implementation of VDPU-accelerated DistanceComputer
 */

#include <faiss/FaissHook.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <rt_utils/parallelism_profiler.h>

#include <rt_utils/build_config.h>
#include <vdpu_interface.h>

#include <cstddef>

namespace faiss::vdpu {

// VdpuDistanceComputer implementation
VdpuDistanceComputer::VdpuDistanceComputer(
        const Index* index,
        ::vdpu::IVDPU* vdpu,
        size_t min_idset_size,
        bool is_cosine,
        size_t offset)
        : index_(index), vdpu_(vdpu), vdpu_min_idset_size_(min_idset_size), is_cosine_(is_cosine), vdpu_offset_(offset),
          max_batch_size_(vdpu_->getConstraints().max_idset_size), max_sort_size_(vdpu_->getConstraints().max_sort_size) {
    query_buffer_.resize(index_->d);
    vector_buffer_.resize(index_->d);

    if constexpr (rt_utils::BuildConfig::kDev) {
        std::cout << "[DEBUG][VdpuDistanceComputer] DEV mode enabled - CPU fallback on VDPU errors\n";
    }
}

void VdpuDistanceComputer::set_query(const float* x) {
    query_ = x;
    if (x != nullptr && index_ != nullptr) {
        query_buffer_.assign(x, x + index_->d);
    }
}

float VdpuDistanceComputer::operator()(faiss::idx_t i) {
    if (vdpu_ == nullptr || index_ == nullptr || i < 0 || query_ == nullptr) {
        return std::numeric_limits<float>::infinity();
    }

    std::vector<float> vector_i(index_->d);
    index_->reconstruct(i, vector_i.data());
    return calculate_distance_faiss(
            query_,
            vector_i.data(),
            index_->d,
            is_similarity_metric(index_->metric_type));
}

float VdpuDistanceComputer::symmetric_dis(faiss::idx_t i, faiss::idx_t j) {
    if (vdpu_ == nullptr || index_ == nullptr || i < 0 || j < 0) {
        return std::numeric_limits<float>::infinity();
    }

    std::vector<float> vector_i(index_->d);
    std::vector<float> vector_j(index_->d);
    index_->reconstruct(i, vector_i.data());
    index_->reconstruct(j, vector_j.data());
    return calculate_distance_faiss(
            vector_i.data(),
            vector_j.data(),
            index_->d,
            is_similarity_metric(index_->metric_type));
}

std::vector<std::pair<idx_t, float>> VdpuDistanceComputer::
        calculate_distance(
                const std::vector<float>& query_vec,
                const std::vector<idx_t>& indices) {
    PARALLELISM_PROFILE_START("calculate_distance_total");
    if (indices.empty()) {
        std::cout << "[DEBUG][Warning] VDPU distance calculation returned empty results,\n";
        PARALLELISM_PROFILE_END("calculate_distance_total");
        return {};
    }

    if (indices.size() < vdpu_min_idset_size_) {
        auto result = calculate_distance_fallback(query_vec, indices);
        PARALLELISM_PROFILE_END("calculate_distance_total");
        return result;
    }

    const std::size_t num_batches = (indices.size() + max_batch_size_ - 1) / max_batch_size_;
    std::vector<std::pair<idx_t, float>> all_results;
    all_results.resize(std::min(max_sort_size_ * num_batches, indices.size()));

    std::size_t result_count = 0;
    for (std::size_t start_idx = 0; start_idx < indices.size(); start_idx += max_batch_size_) {
        const std::size_t end_idx = std::min(start_idx + max_batch_size_, indices.size());

        auto results = calculate_distance_vdpu_batch(query_vec, indices, start_idx, end_idx);

        std::copy(results.begin(), results.end(), all_results.begin() + result_count);
        result_count += results.size();
    }

    // NOTE(yoochan.kim): idset(indices) has duplicated ids, so result_count can be less than indices.size()
    all_results.resize(result_count);

    std::sort(all_results.begin(), all_results.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });

    PARALLELISM_PROFILE_END("calculate_distance_total");
    return all_results;
}

std::vector<std::pair<idx_t, float>> VdpuDistanceComputer::
        calculate_distance(const std::vector<idx_t>& indices) {
    return calculate_distance(query_buffer_, indices);
}

std::vector<std::pair<idx_t, float>> VdpuDistanceComputer::
        calculate_distance(
                const idx_t query_idx,
                const std::vector<idx_t>& indices) {
    std::vector<float> query_vec(index_->d);
    index_->reconstruct(query_idx, query_vec.data());
    return calculate_distance(query_vec, indices);
}

std::vector<std::pair<idx_t, float>> VdpuDistanceComputer::
        calculate_distance(
                const std::vector<float>& query_vec,
                const idx_t& target_index) {
    std::vector<idx_t> indices{target_index + vdpu_offset_};
    return calculate_distance(query_vec, indices);
}

std::vector<std::pair<idx_t, float>> VdpuDistanceComputer::
        calculate_distance_fallback(
                const std::vector<float>& query_vec,
                const std::vector<idx_t>& indices) const {
    PARALLELISM_PROFILE_START("vdpu_cpu_fallback_calculate_distance");
    std::vector<std::pair<idx_t, float>> results;
    for (const auto idx : indices) {
        std::vector<float> vector_i(index_->d);
        index_->reconstruct(idx, vector_i.data());
        results.push_back(std::make_pair(
                idx,
                calculate_distance_faiss(
                        query_vec.data(),
                        vector_i.data(),
                        index_->d,
                        is_similarity_metric(index_->metric_type))));
    }
    PARALLELISM_PROFILE_END("vdpu_cpu_fallback_calculate_distance");
    return results;
}

std::vector<std::pair<idx_t, float>> VdpuDistanceComputer::
        calculate_distance_vdpu_batch(
                const std::vector<float>& query_vec,
                const std::vector<idx_t>& indices,
                idx_t start_idx,
                idx_t end_idx) {
    std::vector<idx_t> vdpu_batch_indices(indices.begin() + start_idx, indices.begin() + end_idx);
    if (vdpu_offset_ > 0) {
        for (auto& idx : vdpu_batch_indices) {
            idx += vdpu_offset_;
        }
    }

    std::vector<std::pair<idx_t, float>> results;
    try {
        PARALLELISM_PROFILE_TARGET_START();
        auto vdpu_results = vdpu_->calculate_distance(query_vec.data(), query_vec.size(), vdpu_batch_indices, rt_utils::data_info::DataType::FP32, is_cosine_);
        results.assign(vdpu_results.begin(), vdpu_results.end());
        PARALLELISM_PROFILE_TARGET_END();

        if (results.empty()) {
            throw std::system_error(std::make_error_code(std::errc::io_error), "VDPU returned empty result");
        }
    } catch (const std::system_error& e) {
        if constexpr (rt_utils::BuildConfig::kDev) {
            std::cout << "[DEBUG][Warning] VDPU distance calculation failed: "
                      << e.what() << ", falling back to CPU calculation\n";

            const std::vector<idx_t> original_batch(indices.begin() + start_idx, indices.begin() + end_idx);
            return calculate_distance_fallback(query_vec, original_batch);
        } else {
            FAISS_THROW_MSG("VDPU distance calculation failed: " + std::string(e.what()));
        }
    }
    if (vdpu_offset_ > 0) {
        for (auto& [id, distance] : results) {
            id -= vdpu_offset_;
        }
    }
    return results;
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
