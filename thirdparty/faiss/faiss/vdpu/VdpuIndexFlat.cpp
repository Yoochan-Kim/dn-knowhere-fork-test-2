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

namespace faiss::vdpu {
VdpuIndexFlat::VdpuIndexFlat(
        idx_t dimension,
        MetricType metric,
        VdpuConfig config)
        : vdpu::VdpuIndex<Index>(std::move(config), dimension, metric) {}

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


        VdpuIndexParameters vdpu_params;
        vdpu_params.k = k;
        vdpu_params.sel = params ? params->sel : nullptr;
    
    search_thread_dispatcher(
            num_queries,
            query_vectors,
            distances_ptr,
            labels_ptr,
            vdpu_params,
            [this](const std::vector<float>& query_vector, const VdpuIndexParameters& vdpu_params_in) {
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

std::vector<std::pair<size_t, float>> VdpuIndexFlat::search_single_query(
        const std::vector<float>& query_vector,
        const VdpuIndexParameters& params) const {

    std::vector<std::size_t> candidates_index;
    for (std::size_t i = 0; i < ntotal; ++i) {
        if (!params.sel || params.sel->is_member(i)) {
            candidates_index.push_back(i);
        }
    }

    auto distance_results =
            vdpu_distance_computer->calculate_distance(query_vector, candidates_index);

    const std::size_t result_count = std::min(distance_results.size(), params.k);
    std::vector<std::pair<size_t, float>> result(result_count);
    std::copy_n(distance_results.begin(), result_count, result.begin());

    return result;
}

} // namespace faiss::vdpu