#include <faiss/utils/distances.h>
#include <faiss/vdpu/VdpuIndexFlat.h>
#include <faiss/impl/IDSelector.h>
#include <vdpu_interface.h>
#include "knowhere/utils.h"
#include "faiss/vdpu/VdpuConfig.h"

namespace faiss::vdpu {
VdpuIndexFlat::VdpuIndexFlat(
        idx_t dimension,
        MetricType metric,
        const VdpuConfig& config)
        : vdpu::VdpuIndex<Index>(config, dimension, metric) {}

void VdpuIndexFlat::add(faiss::idx_t num_vectors, const float* vectors_ptr) {
    vectors.insert(vectors.end(), vectors_ptr, vectors_ptr + num_vectors * d);
    add_vectors_to_vdpu_mem(num_vectors, vectors_ptr);
    ntotal += num_vectors;
}

void VdpuIndexFlat::search(
        faiss::idx_t num_queries,
        const float* query_vectors,
        faiss::idx_t k,
        float* distances_ptr,
        faiss::idx_t* labels_ptr,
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
            [this](const std::vector<float>& query_vector, const VdpuIndexParameters& vdpu_params_in, std::size_t) {
                return search_single_query(query_vector, vdpu_params_in);
            });
}

void VdpuIndexFlat::reset() {
    ntotal = 0;
    vectors.clear();
    vectors.shrink_to_fit(); // 메모리 해제
}

// Note(yoochan.kim): Added to maintain consistency with faiss interface
void VdpuIndexFlat::reconstruct(faiss::idx_t key, float* recons) const {
    const float* vector_data = &vectors[key * d];
    std::copy(vector_data, vector_data + d, recons);
}

std::vector<std::pair<idx_t, float>> VdpuIndexFlat::search_single_query(
        const std::vector<float>& query_vector,
        const VdpuIndexParameters& params) const {

    std::vector<std::size_t> candidates_index;
    for (faiss::idx_t i = 0; i < ntotal; ++i) {
        if (!params.sel || params.sel->is_member(i)) {
            candidates_index.push_back(i);
        }
    }

    auto results = get_vdpu_distance_computer()->calculate_distance(query_vector, candidates_index);
    results.resize(std::min(results.size(), params.k));
    return results;
}

} // namespace faiss::vdpu