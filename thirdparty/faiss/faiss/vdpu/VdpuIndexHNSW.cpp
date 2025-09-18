#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/vdpu/VdpuIndexHNSW.h>
#include <vdpu_interface.h>

namespace faiss::vdpu {

/**************************************************************
 * Implementation of VdpuIndexHNSW
 **************************************************************/

VdpuIndexHNSW::VdpuIndexHNSW(
        int d,
        int M,
        MetricType metric,
        VdpuConfig config)
        : VdpuIndex<IndexHNSW>(std::move(config), new IndexFlat(d, metric), M) {
    own_fields = true; // We own the storage
}

faiss::DistanceComputer* VdpuIndexHNSW::get_distance_computer() const {
    // Note(roydh): Return a new VdpuDistanceComputer instance for external use
    // This follows the pattern of other Index implementations
    // Note(taejun): Also, sonarqube suggests to avoid returning a raw pointer,
    // but in this case, we follow the existing pattern in Faiss for compatibility.
    return new VdpuDistanceComputer(this, vdpu_.get());
}

void VdpuIndexHNSW::add(idx_t n, const float* x) {
    // Add vectors to VDPU memory if available
    if (is_vdpu_available()) {
        add_vectors_to_vdpu_mem(n, x, ntotal);
    }

    // Use parent's add method for HNSW structure
    // Need to implement this for VDPU-accelerated add
    IndexHNSW::add(n, x);
}

VdpuIndexParameters VdpuIndexHNSW::setup_search_parameters(
        idx_t k,
        const SearchParameters* params) const {
    VdpuIndexParameters vdpu_params;

    if (params != nullptr) {
        vdpu_params.sel = params->sel;
        // copy params to search_parameter if params is not nullptr
        if (dynamic_cast<const SearchParametersHnswVdpu*>(params) != nullptr) {
            auto search_parameter =
                    *dynamic_cast<const SearchParametersHnswVdpu*>(params);
            vdpu_params.hnsw.ef_search = search_parameter.efSearch;
            vdpu_params.hnsw.check_relative_distance =
                    search_parameter.check_relative_distance;
            vdpu_params.hnsw.k_alpha = search_parameter.kAlpha;
        } else {
            vdpu_params.hnsw.ef_search = hnsw.efSearch;
            vdpu_params.hnsw.check_relative_distance = hnsw.check_relative_distance;
        }
    } else { // use default value
        vdpu_params.hnsw.ef_search = hnsw.efSearch;
        vdpu_params.hnsw.check_relative_distance = hnsw.check_relative_distance;
    }
    vdpu_params.k = k;

    return vdpu_params;
}

void VdpuIndexHNSW::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    if (!is_vdpu_available()) {
        // Fallback to parent implementation
        IndexHNSW::search(n, x, k, distances, labels, params);
        return;
    }

    // setup search parameter
    VdpuIndexParameters vdpu_params = setup_search_parameters(k, params);

    search_thread_dispatcher(
            n,
            x,
            distances,
            labels,
            vdpu_params,
            [this](const std::vector<float>& query_vector,
                   const VdpuIndexParameters& vdpu_params_in, std::size_t) {
                return hnsw_search_single_query(query_vector, vdpu_params_in);
            });
}

void VdpuIndexHNSW::reset() {
    IndexHNSW::reset();

    // Reset VDPU state if needed
}

// search 3 (formal HNSW::search)
std::vector<std::pair<size_t, float>> VdpuIndexHNSW::
        hnsw_search_single_query(
                const std::vector<float>& query_vector,
                const VdpuIndexParameters& params) const {
    if (hnsw.entry_point == -1) {
        std::vector<std::pair<size_t, float>> dummy;
        return dummy;
    }

    std::priority_queue<std::pair<float, size_t>> search_layer_result;
    if (hnsw.upper_beam == 1) { // number of entry points for each level
        size_t nearest_vector_index =
                hnsw.entry_point; // highest level entry point
        for (int level = hnsw.max_level; level >= 1; --level) {
            nearest_vector_index = find_nearest_index_greedy(
                    query_vector, level, nearest_vector_index);
        }
        std::queue<size_t> candidates;
        candidates.push(nearest_vector_index);
        search_layer_result =
                search_layer(query_vector, 0, candidates, params);
    } else {
        std::queue<size_t> candidates;
        candidates.push(hnsw.entry_point); // highest level entry point
        for (int level = hnsw.max_level; level >= 0; --level) {
            search_layer_result =
                    search_layer(query_vector, level, candidates, params);
            size_t next_candidiate_size = std::min(
                    search_layer_result.size(),
                    static_cast<size_t>(
                            hnsw.upper_beam)); // number of entry points for
                                               // each level (upper_beam)
            while (!candidates.empty()) {
                candidates.pop();
            }
            for (size_t i = 0; i < next_candidiate_size; ++i) {
                candidates.push(search_layer_result.top().second);
                search_layer_result.pop();
            }
        }
    }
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
        result[i-1] = {index, distance};
        search_layer_result.pop();
    }

    return result;
}

// search 4
// formal HNSW::greedy_update_nearest
// TODO: more algorithm for greedy search
size_t VdpuIndexHNSW::find_nearest_index_greedy(
        const std::vector<float>& query_vector,
        const int search_level,
        const size_t search_start_index) const {
    size_t current_nearest_vector_index = search_start_index;

    float current_nearest_distance =
            vdpu_distance_computer
                    ->calculate_distance(query_vector, search_start_index)[0]
                    .second;
    std::vector<size_t> neighbors_index;
    std::vector<std::pair<size_t, float>> distance_results;
    neighbors_index = get_neighbors_index(current_nearest_vector_index, search_level);
    while (!neighbors_index.empty()) {
        distance_results = vdpu_distance_computer->calculate_distance(query_vector, neighbors_index);

        if (distance_results[0].second >= current_nearest_distance) break;

        current_nearest_distance = distance_results[0].second;
        current_nearest_vector_index = distance_results[0].first;

        neighbors_index = get_neighbors_index(current_nearest_vector_index, search_level);
    }
    return current_nearest_vector_index;
}

// search 5 (formal HNSW::search_from_candidates)
// TODO: code refactoring for bounded and unbounded search
std::priority_queue<std::pair<float, size_t>> VdpuIndexHNSW::search_layer(
        const std::vector<float>& query_vector,
        const int search_level,
        std::queue<size_t>& candidates,
        const VdpuIndexParameters& params) const {
    std::priority_queue<std::pair<float, size_t>> top_candidates;

    bool is_distance_based_stop = false;
    size_t ef_search = params.hnsw.ef_search;

    std::vector<bool> node_visited(storage->ntotal, false);
    std::vector<bool> node_calculated(storage->ntotal, false);

    std::vector<size_t> candidates_index;
    while (!candidates.empty()) {
        candidates_index.push_back(candidates.front());
        candidates.pop();
    }
    auto calculate_result = vdpu_distance_computer->calculate_distance(
            query_vector, candidates_index);
    for (const auto& [index, distance] : calculate_result) {
        top_candidates.emplace(distance, index);
        candidates.emplace(index);
    }

    std::vector<size_t> vdpu_calculate_index;
    float accumulated_alpha = 0.0f;

    while (candidates.size() > 0) {
        if (params.hnsw.use_all_candidates_for_search) {
            vdpu_calculate_index = get_index_of_neighbors_from_all_candidates(
                    candidates,
                    search_level,
                    node_calculated,
                    node_visited,
                    params,
                    accumulated_alpha);
        } else if (params.hnsw.use_minimum_index_of_neighbors) { // calculate minimum
                                                            // count of
                                                            // neighbors;
            vdpu_calculate_index =
                    get_minimum_index_of_neighbors_from_all_candidates(
                            candidates,
                            search_level,
                            node_calculated,
                            node_visited,
                            params,
                            accumulated_alpha);
        } else { // default option
            size_t current_vector_index = candidates.front();
            candidates.pop();
            if (node_visited[current_vector_index]) {
                continue;
            }
            node_visited[current_vector_index] = true;

            vdpu_calculate_index = get_index_of_neighbors(
                    current_vector_index,
                    search_level,
                    node_calculated,
                    params,
                    accumulated_alpha);
        }

        if (vdpu_calculate_index.empty()) { // already calculated all neighbors
            continue;
        }

        auto distance_results = vdpu_distance_computer->calculate_distance(
                query_vector, vdpu_calculate_index);

        // top_candidates's farthest distance is threshold
        for (const auto& [node_id, distance] : distance_results) {
            if (top_candidates.size() < ef_search) {
                // If we haven't reached ef_search yet, add all results
                top_candidates.emplace(distance, node_id);
                candidates.push(node_id);
            } else if (distance < top_candidates.top().first) {
                // Replace the farthest candidate with closer one
                top_candidates.pop();
                top_candidates.emplace(distance, node_id);
                candidates.push(node_id);
            }
        }
    }
    return top_candidates;
}

std::vector<size_t> VdpuIndexHNSW::get_neighbors_index(
        const size_t node_id,
        const int search_level) const {
    std::vector<size_t> neighbors_index;
    size_t begin, end;
    hnsw.neighbor_range(node_id, search_level, &begin, &end);
    for (size_t i = begin; i < end; ++i) {
        if (hnsw.neighbors[i] < 0) {
            break;
        }
        neighbors_index.push_back(hnsw.neighbors[i]);
    }
    return neighbors_index;
}

std::vector<size_t> VdpuIndexHNSW::get_index_of_neighbors(
        const size_t node_id,
        const int search_level,
        std::vector<bool>& is_calculated,
        const VdpuIndexParameters& params,
        float& accumulated_alpha) const {
    std::vector<size_t> neighbors_index;
    size_t begin, end;
    hnsw.neighbor_range(node_id, search_level, &begin, &end);
    for (size_t i = begin; i < end; ++i) {
        if (hnsw.neighbors[i] < 0) {
            break;
        }
        if (is_calculated[hnsw.neighbors[i]]) {
            continue;
        }

        if (params.sel && !params.sel->is_member(hnsw.neighbors[i])) {
            accumulated_alpha += params.hnsw.k_alpha;
            if (accumulated_alpha < 1.0f) {
                continue;
            }
            accumulated_alpha -= 1.0f;
        }

        is_calculated[hnsw.neighbors[i]] = true;
        neighbors_index.push_back(hnsw.neighbors[i]);
    }
    return neighbors_index;
}

std::vector<size_t> VdpuIndexHNSW::get_index_of_neighbors_from_all_candidates(
        std::queue<size_t>& candidates,
        const int search_level,
        std::vector<bool>& is_calculated,
        std::vector<bool>& is_visited,
        const VdpuIndexParameters& params,
        float& accumulated_alpha) const {
    std::vector<size_t> all_neighbors_index;
    std::vector<size_t> neighbors_index;
    while (!candidates.empty()) {
        size_t candidate = candidates.front();
        candidates.pop();
        if (is_visited[candidate]) {
            continue;
        }
        is_visited[candidate] = true;
        neighbors_index = get_index_of_neighbors(
                candidate,
                search_level,
                is_calculated,
                params,
                accumulated_alpha);
        all_neighbors_index.insert(
                all_neighbors_index.end(),
                neighbors_index.begin(),
                neighbors_index.end());
    }
    return all_neighbors_index;
}

std::vector<size_t> VdpuIndexHNSW::get_index_of_next_hop_neighbors(
        const std::vector<size_t>& vdpu_calculate_index,
        const int search_level,
        std::vector<bool>& is_calculated,
        std::vector<bool>& is_visited,
        const size_t last_hop_start_index,
        const VdpuIndexParameters& params,
        float& accumulated_alpha) const {
    std::vector<size_t> next_hop_neighbors_index;
    for (size_t i = last_hop_start_index; i < vdpu_calculate_index.size();
         ++i) {
        size_t current_index = vdpu_calculate_index[i];
        if (is_visited[current_index]) {
            continue;
        }
        is_visited[current_index] = true;
        auto neighbors_index = get_index_of_neighbors(
                current_index,
                search_level,
                is_calculated,
                params,
                accumulated_alpha);
        next_hop_neighbors_index.insert(
                next_hop_neighbors_index.end(),
                neighbors_index.begin(),
                neighbors_index.end());
    }
    return next_hop_neighbors_index;
}

std::vector<size_t> VdpuIndexHNSW::
        get_minimum_index_of_neighbors_from_all_candidates(
                std::queue<size_t>& candidates,
                const int search_level,
                std::vector<bool>& is_calculated,
                std::vector<bool>& is_visited,
                const VdpuIndexParameters& params,
                float& accumulated_alpha) const {
    const size_t minimum_count = params.hnsw.minimum_count;
    std::vector<size_t> minimum_index_of_neighbors;
    std::vector<size_t> neighbors_index;
    while (minimum_index_of_neighbors.size() < minimum_count &&
           !candidates.empty()) {
        auto candidate = candidates.front();
        candidates.pop();
        if (is_visited[candidate]) {
            continue;
        }
        is_visited[candidate] = true;
        neighbors_index = get_index_of_neighbors(
                candidate,
                search_level,
                is_calculated,
                params,
                accumulated_alpha);
        minimum_index_of_neighbors.insert(
                minimum_index_of_neighbors.end(),
                neighbors_index.begin(),
                neighbors_index.end());
    }

    size_t last_visited_index = 0;
    while (minimum_index_of_neighbors.size() < minimum_count) {
        if (last_visited_index >=
            minimum_index_of_neighbors.size()) { // no more neighbors
            break;
        }
        if (is_visited[minimum_index_of_neighbors
                               [last_visited_index]]) { // already visited
            ++last_visited_index;
            continue;
        }
        is_visited[minimum_index_of_neighbors[last_visited_index]] = true;
        neighbors_index = get_index_of_neighbors(
                minimum_index_of_neighbors[last_visited_index],
                search_level,
                is_calculated,
                params,
                accumulated_alpha);
        minimum_index_of_neighbors.insert(
                minimum_index_of_neighbors.end(),
                neighbors_index.begin(),
                neighbors_index.end());
        ++last_visited_index;
    }

    return minimum_index_of_neighbors;
}

} // namespace faiss::vdpu
