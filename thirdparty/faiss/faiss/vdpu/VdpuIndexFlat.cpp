#include <faiss/utils/distances.h>
#include <faiss/vdpu/VdpuIndexFlat.h>
#include <vdpu_interface.h>
#include <iostream>
#include <numeric>
#include <queue>
#include <algorithm>
#include "knowhere/utils.h"
#include "faiss/vdpu/VdpuConfig.h"
#include <algorithm>

namespace faiss {
VdpuIndexFlat::VdpuIndexFlat(
        idx_t dimension,
        MetricType metric,
        vdpu::VdpuConfig vdpu_config)
        : vdpu::VdpuIndex<Index>(vdpu_config, dimension, metric) {}

void VdpuIndexFlat::add(idx_t num_vectors, const float* vectors_ptr) {
    vectors.insert(vectors.end(), vectors_ptr, vectors_ptr + num_vectors * d);
    add_vectors_to_vdpu_mem(num_vectors, vectors_ptr, ntotal);
    ntotal += num_vectors;
}

void VdpuIndexFlat::search(
        idx_t num_queries,
        const float* query_vectors,
        idx_t k,
        float* distances_ptr,
        idx_t* labels_ptr,
        const SearchParameters* params) const {


        vdpu::VdpuIndexParameters vdpu_params;
        vdpu_params.k = k;
        vdpu_params.sel = params ? params->sel : nullptr;
    
    search_thread_dispatcher(
            num_queries,
            query_vectors,
            distances_ptr,
            labels_ptr,
            vdpu_params,
            [this](const std::vector<float>& query_vector, const vdpu::VdpuIndexParameters& vdpu_params_in) {
                return search_single_query(query_vector, vdpu_params_in);
            });
}

void VdpuIndexFlat::reset() {
    ntotal = 0;
    vectors.clear();
    vectors.shrink_to_fit(); // 메모리 해제
}

// Note(yoochan.kim): Added to maintain consistency with faiss interface
void VdpuIndexFlat::reconstruct(idx_t key, float* recons) const {
    const float* vector_data = &vectors[key * d];
    std::copy(vector_data, vector_data + d, recons);
}

std::vector<std::pair<float, size_t>> VdpuIndexFlat::search_single_query(
        const std::vector<float>& query_vector,
        const vdpu::VdpuIndexParameters& params) const {

    std::priority_queue<
            std::pair<float, size_t>,
            std::vector<std::pair<float, size_t>>>
            result_queue;

    for (auto start_idx = 0; start_idx < ntotal; start_idx += kChunkSize) {
        auto end_idx = std::min(start_idx + kChunkSize, (std::size_t)ntotal);
        auto indices = std::vector<std::size_t>(end_idx - start_idx);
        std::iota(indices.begin(), indices.end(), start_idx);

        std::vector<std::pair<std::size_t, float>> results =
                vdpu_distance_computer->calculate_distance(
                        query_vector, indices);

        for (const auto& [index, distance] : results) {
            if (params.sel && !params.sel->is_member(index)) {
                continue;
            }

            result_queue.push(std::make_pair(distance, index));

            if (result_queue.size() > params.k) {
                result_queue.pop();
            }

            // Note(yoochan.kim): Early termination since calculate_distance returns sorted results
            if (result_queue.size() == params.k &&
                distance >= result_queue.top().first) {
                break;
            }
        }
    }

    std::vector<std::pair<float, size_t>> result;
    result.reserve(result_queue.size());
    while (!result_queue.empty()) {
        result.push_back(result_queue.top());
        result_queue.pop();
    }
    // Note(yoochan.kim): Reverse to get results in ascending order of distance
    std::reverse(result.begin(), result.end());

    return result;
}

} // namespace faiss