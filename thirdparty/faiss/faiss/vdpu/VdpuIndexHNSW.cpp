#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/vdpu/VdpuIndexHNSW.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <vdpu_interface.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

namespace faiss {

/**************************************************************
 * Implementation of VdpuIndexHNSW
 **************************************************************/

VdpuIndexHNSW::VdpuIndexHNSW(
        int d,
        int M,
        MetricType metric,
        vdpu::VdpuConfig config)
        : IndexHNSW(new IndexFlat(d, metric), M), vdpu_config(config) {
    own_fields = true; // We own the storage
    init_vdpu();
}

VdpuIndexHNSW::~VdpuIndexHNSW() {
    if (vdpu_) {
        vdpu_->destroyInstance();
    }
}

// Initialize VDPU engine and distance computer
// This method is separated from the constructor because in deserialization,
// constructor with no arguments is called first, and then init_vdpu() is called
// to set up the VDPU engine.
void VdpuIndexHNSW::init_vdpu() {
    FAISS_THROW_IF_MSG(is_vdpu_available(), "VDPU already initialized");
    init_vdpu_engine();
    vdpu_distance_computer_ =
            std::make_unique<vdpu::VdpuDistanceComputer>(this, vdpu_);
}

void VdpuIndexHNSW::init_vdpu_engine() {
    // Check available FPGA cards
    std::vector<size_t> available_fpga;
    try {
        available_fpga = ::vdpu::IVDPU::list_available_fpga();
    } catch (const std::exception& e) {
        std::cout << "[DEBUG][Warning] Failed to list available FPGA cards: "
                  << e.what() << "\n";
        vdpu_ = nullptr;
        return;
    }

    if (available_fpga.empty()) {
        std::cout << "[DEBUG][Warning] No VDPU cards available\n";
        return;
    }

    for (auto target_vdpu_index : vdpu_config.vdpu_card_index) {
        if (std::find(
                    available_fpga.begin(),
                    available_fpga.end(),
                    target_vdpu_index) == available_fpga.end()) {
            std::cout << "[DEBUG][Warning] VDPU card " << target_vdpu_index
                      << " is not available.\n";
            return;
        }
    }

    // Check dimension support
    if (storage->d != 512 && storage->d != 1024) {
        std::cout
                << "[DEBUG][Warning] VDPU only supports 512 and 1024 dimensions, current dim: "
                << storage->d << "\n";
        return;
    }

    // Check configuration validity
    if (!vdpu_config.check_vdpu_work_condition(
                vdpu_config.vdpu_min_idset_size)) {
        std::cout
                << "[DEBUG][Warning] Invalid VDPU configuration: min_idset_size("
                << vdpu_config.vdpu_min_idset_size << ") is not valid" << "\n";
        return;
    }

    // Initialize VDPU interface
    try {
        if (!vdpu_config.vdpu_card_index.empty()) {
            vdpu_ = &::vdpu::IVDPU::getInstance(
                    vdpu_config.vdpu_card_index, vdpu_config.vdpu_sw_reset);
        } else {
            vdpu_ = &::vdpu::IVDPU::getInstance(vdpu_config.vdpu_sw_reset);
        }
    } catch (const std::exception& e) {
        std::cout << "[DEBUG][Warning] Failed to get VDPU instance: "
                  << e.what() << "\n";
        vdpu_ = nullptr;
        return;
    }

    if (vdpu_) {
        try {
            vdpu_->setDimension(storage->d);
            vdpu_->setIsCosine(is_similarity_metric(storage->metric_type));
            std::cout << "[DEBUG] VDPU initialized successfully with dimension "
                      << storage->d << " and is cosine: " << std::boolalpha << is_similarity_metric(storage->metric_type) << std::noboolalpha << "\n";
        } catch (const std::exception& e) {
            std::cout << "[DEBUG][Warning] Failed to set VDPU dimension: "
                      << e.what() << "\n";
            vdpu_ = nullptr;
        }
    }
}

void VdpuIndexHNSW::add_vectors_to_vdpu_mem(
        size_t n,
        const float* x,
        size_t start_idx) {
    if (!vdpu_ || !x) {
        return;
    }

    try {
        std::vector<std::vector<float>> vectors(n);
        for (size_t i = 0; i < n; i++) {
            vectors[i].assign(x + i * storage->d, x + (i + 1) * storage->d);
        }
        vdpu_->write_multiple_vectors(n, storage->d, vectors, start_idx);
    } catch (const std::exception& e) {
        FAISS_THROW_MSG(
                "Failed to add vectors to VDPU memory: " +
                std::string(e.what()));
    }
}

bool VdpuIndexHNSW::is_vdpu_available() const {
    return vdpu_ != nullptr;
}

DistanceComputer* VdpuIndexHNSW::get_distance_computer() const {
    return new vdpu::VdpuDistanceComputer(this, vdpu_);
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
    SearchParametersVdpu search_parameter;
    if (params != nullptr) {
        // copy params to search_parameter if params is not nullptr
        if (dynamic_cast<const SearchParametersVdpu*>(params) != nullptr) {
            search_parameter =
                    *dynamic_cast<const SearchParametersVdpu*>(params);
        } else {
            search_parameter.sel = params->sel;
            search_parameter.efSearch = hnsw.efSearch;
            search_parameter.check_relative_distance =
                    hnsw.check_relative_distance;
        }
    } else { // use default value
        search_parameter.efSearch = hnsw.efSearch;
        search_parameter.check_relative_distance = hnsw.check_relative_distance;
        search_parameter.sel = nullptr;
    }
    search_parameter.k = k;

    // convert C style to C++ STD
    std::vector<std::vector<std::vector<float>>> queries;
    for (size_t i = 0; i < n; ++i) {
        queries.push_back(std::vector<std::vector<float>>(
                1,
                std::vector<float>(
                        x + i * storage->d, x + (i + 1) * storage->d)));
    }

    auto start_time = std::chrono::high_resolution_clock::now();
    auto result = hnsw_search_dispatch(queries, search_parameter);
    // Copy results to faiss interface arrays for compatibility between faiss
    // and vdpu
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < k; ++j) {
            distances[i * k + j] = result[i][j].second;
            labels[i * k + j] = result[i][j].first;
        }
    }
    auto end_time = std::chrono::high_resolution_clock::now();
    std::cout << "[DEBUG] VDPU search DONE\n search time: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(
                         end_time - start_time)
                         .count()
              << "ms\n search result size: " << result.size() << "\n";
}

void VdpuIndexHNSW::reset() {
    IndexHNSW::reset();

    // Reset VDPU state if needed
}

// search 2
/**
 * @brief Search multiple queries in parallel
 * @param queries Query vectors
 * @param params Search parameters
 * @return Result vector with size of query_count
 */
std::vector<std::vector<std::pair<size_t, float>>> VdpuIndexHNSW::
        hnsw_search_dispatch(
                const std::vector<std::vector<std::vector<float>>>& queries,
                const SearchParametersVdpu& params) const {
    std::vector<std::vector<std::pair<size_t, float>>> results;
    results.resize(queries.size());

    size_t max_thread = std::min(vdpu_config.vdpu_max_thread, queries.size());
    std::vector<std::thread> search_threads(max_thread);
    std::vector<bool> is_thread_running(max_thread, false);
    std::mutex is_thread_running_mutex;
    std::mutex results_mutex;
    std::mutex queries_mutex;

    size_t current_query_index = 0;
    while (current_query_index < queries.size()) {
        for (size_t i = 0; i < max_thread; ++i) {
            if (is_thread_running[i]) {
                continue;
            }
            if (search_threads[i].joinable()) {
                search_threads[i].join();
            }
            is_thread_running[i] = true;
            search_threads[i] = std::thread([&, i, current_query_index]() {
                std::vector<float> query_vector;
                {
                    std::lock_guard<std::mutex> lock(queries_mutex);
                    query_vector = queries[current_query_index][0];
                }
                auto single_query_result =
                        hnsw_search_single_query(query_vector, params);
                while (single_query_result.size() > params.k) {
                    single_query_result.pop();
                }
                for (int j = params.k - 1; j >= 0; --j) {
                    {
                        std::lock_guard<std::mutex> lock(results_mutex);
                        results[current_query_index].emplace_back(
                                single_query_result.top().second,
                                single_query_result.top().first);
                    }
                    single_query_result.pop();
                }
                std::lock_guard<std::mutex> lock(is_thread_running_mutex);
                is_thread_running[i] = false;
            });
            ++current_query_index;
        }
    }

    for (auto& thread : search_threads) {
        thread.join();
    }

    return results;
}

// search 3 (formal HNSW::search)
std::priority_queue<std::pair<float, size_t>> VdpuIndexHNSW::
        hnsw_search_single_query(
                const std::vector<float>& query_vector,
                const SearchParametersVdpu& params) const {
    if (hnsw.entry_point == -1) {
        std::cout << "entry_point가 -1\n";
        std::priority_queue<std::pair<float, size_t>> dummy;
        return dummy;
    }

    if (hnsw.upper_beam == 1) { // number of entry points for each level
        size_t nearest_vector_index =
                hnsw.entry_point; // highest level entry point
        for (int level = hnsw.max_level; level >= 1; --level) {
            nearest_vector_index = find_nearest_index_greedy(
                    query_vector, level, nearest_vector_index);
        }
        std::queue<size_t> candidates;
        candidates.push(nearest_vector_index);
        auto search_layer_result =
                search_layer(query_vector, 0, candidates, params);
        return search_layer_result;
    } else {
        std::queue<size_t> candidates;
        std::priority_queue<std::pair<float, size_t>> search_layer_result;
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
        return search_layer_result;
    }
}

// search 4
// formal HNSW::greedy_update_nearest
// TODO: more algorithm for greedy search
size_t VdpuIndexHNSW::find_nearest_index_greedy(
        const std::vector<float>& query_vector,
        const size_t search_level,
        const size_t search_start_index) const {
    size_t current_nearest_vector_index = search_start_index;

    float current_nearest_distance =
            vdpu_distance_computer_
                    ->calculate_distance(query_vector, search_start_index)[0]
                    .second;
    std::vector<size_t> neighbors_index;
    std::vector<std::pair<size_t, float>> distance_results;
    while (true) {
        neighbors_index =
                get_neighbors_index(current_nearest_vector_index, search_level);
        if (neighbors_index.empty()) {
            break;
        }
        distance_results = vdpu_distance_computer_->calculate_distance(
                query_vector, neighbors_index);

        if (distance_results[0].second < current_nearest_distance) {
            current_nearest_distance = distance_results[0].second;
            current_nearest_vector_index = distance_results[0].first;
        } else {
            break;
        }
    }
    return current_nearest_vector_index;
}

// search 5 (formal HNSW::search_from_candidates)
// TODO: code refactoring for bounded and unbounded search
std::priority_queue<std::pair<float, size_t>> VdpuIndexHNSW::search_layer(
        const std::vector<float>& query_vector,
        const size_t search_level,
        std::queue<size_t>& candidates,
        const SearchParametersVdpu& params) const {
    std::priority_queue<std::pair<float, size_t>> top_candidates;

    bool is_distance_based_stop = false;
    size_t ef_search = params.efSearch;

    std::vector<bool> node_visited(storage->ntotal, false);
    std::vector<bool> node_calculated(storage->ntotal, false);

    std::vector<size_t> candidates_index;
    while (!candidates.empty()) {
        candidates_index.push_back(candidates.front());
        candidates.pop();
    }
    auto calculate_result = vdpu_distance_computer_->calculate_distance(
            query_vector, candidates_index);
    for (auto& result : calculate_result) {
        auto index = result.first;
        auto distance = result.second;
        top_candidates.emplace(std::make_pair(distance, index));
        candidates.emplace(index);
    }

    std::vector<size_t> vdpu_calculate_index;
    float accumulated_alpha = 0.0f;

    while (candidates.size() > 0) {
        if (params.use_all_candidates_for_search) {
            vdpu_calculate_index = get_index_of_neighbors_from_all_candidates(
                    candidates, search_level, node_calculated, node_visited, params, accumulated_alpha);
        } else if (params.use_minimum_index_of_neighbors) { // calculate minimum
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
                    current_vector_index, search_level, node_calculated, params, accumulated_alpha);
        }

        if (vdpu_calculate_index.empty()) { // already calculated all neighbors
            continue;
        }

        auto distance_results = vdpu_distance_computer_->calculate_distance(
                query_vector, vdpu_calculate_index);

        // top_candidates's farthest distance is threshold
        for (auto& result : distance_results) {
            if (result.second <= top_candidates.top().first) {
                top_candidates.emplace(result.second, result.first);
                candidates.push(result.first);
            }
            // top_candidates's size can not exceed ef_search
            if (top_candidates.size() >= ef_search) {
                top_candidates.pop();
            }
        }
    }
    return top_candidates;
}

std::vector<size_t> VdpuIndexHNSW::get_neighbors_index(
        const size_t node_id,
        const size_t search_level) const {
    std::vector<size_t> neighbors_index;
    size_t begin, end;
    hnsw.neighbor_range(node_id, search_level, &begin, &end);
    for (size_t i = begin; i < end; ++i) {
        if (hnsw.neighbors[i] < 0) {
            break;
        }
    }
    return neighbors_index;
}

std::vector<size_t> VdpuIndexHNSW::get_index_of_neighbors(
        const size_t node_id,
        const size_t search_level,
        std::vector<bool>& is_calculated,
        const SearchParametersVdpu& params,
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
            accumulated_alpha += params.kAlpha;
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
        const size_t search_level,
        std::vector<bool>& is_calculated,
        std::vector<bool>& is_visited,
        const SearchParametersVdpu& params,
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
        neighbors_index =
                get_index_of_neighbors(candidate, search_level, is_calculated, params, accumulated_alpha);
        all_neighbors_index.insert(
                all_neighbors_index.end(),
                neighbors_index.begin(),
                neighbors_index.end());
    }
    return all_neighbors_index;
}

std::vector<size_t> VdpuIndexHNSW::get_index_of_next_hop_neighbors(
        const std::vector<size_t>& vdpu_calculate_index,
        const size_t search_level,
        std::vector<bool>& is_calculated,
        std::vector<bool>& is_visited,
        const size_t last_hop_start_index,
        const SearchParametersVdpu& params,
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
                current_index, search_level, is_calculated, params, accumulated_alpha);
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
                const size_t search_level,
                std::vector<bool>& is_calculated,
                std::vector<bool>& is_visited,
                const SearchParametersVdpu& params,
                float& accumulated_alpha) const {
    const size_t minimum_count = params.minimum_count;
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
        neighbors_index =
                get_index_of_neighbors(candidate, search_level, is_calculated, params, accumulated_alpha);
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
        auto neighbors_index = get_index_of_neighbors(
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

} // namespace faiss
