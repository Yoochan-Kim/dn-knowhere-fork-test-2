/**
 * @file VdpuIndexNSW.cpp
 * @brief Implementation of VDPU-accelerated NSW index
 */

#include <faiss/vdpu/VdpuIndexNSW.h>

namespace faiss::vdpu {

void VdpuIndexNSW::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    // setup search parameter
    VdpuIndexParameters vdpu_params = setup_search_parameters(k, params);

    search_thread_dispatcher(
            n,
            x,
            distances,
            labels,
            vdpu_params,
            [this](const std::vector<float>& query_vector,
                   const VdpuIndexParameters& vdpu_params_in,
                   std::size_t) {
                return nsw_search(query_vector, vdpu_params_in);
            });
}

/**
 * Performs NSW (Navigable Small World) search for a single query vector.
 *
 * @param query_vector The query vector to search for
 * @param params Search parameters including k and other HNSW-specific settings
 * @return Vector of (index, distance) pairs for the k nearest neighbors
 */
std::vector<std::pair<size_t, float>> VdpuIndexNSW::nsw_search(
        const std::vector<float>& query_vector,
        const VdpuIndexParameters& params) const {
    if (hnsw.entry_point == -1) {
        std::vector<std::pair<size_t, float>> dummy;
        return dummy;
    }

    std::queue<size_t> candidates;
    candidates.push(hnsw.entry_point);
    auto search_layer_result = search_layer(query_vector, 0, candidates, params);

    const size_t total_elements = search_layer_result.size();
    const size_t keep_count = std::min(total_elements, params.k);
    const size_t skip_count = total_elements - keep_count;

    // Note(yoochan): Skip top results with larger distances
    for (size_t i = 0; i < skip_count; ++i) {
        search_layer_result.pop();
    }

    std::vector<std::pair<size_t, float>> result(keep_count);

    for (size_t i = keep_count; i > 0; --i) {
        const auto [distance, index] = search_layer_result.top();
        result[i - 1] = {index, distance};
        search_layer_result.pop();
    }

    return result;
}

} // namespace faiss::vdpu