/**
 * @file VdpuHNSW.cpp
 * @brief Implementation of VDPU-accelerated HNSW
 */

#include <faiss/FaissHook.h>
#include <faiss/utils/distances.h>
#include <faiss/vdpu/impl/VdpuHNSW.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/HNSW.h>
#include <vdpu_interface.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <limits>
#include <vector>
#include <cstdint>

#include "faiss/vdpu/impl/VdpuHNSW.h"

namespace faiss {
namespace vdpu {

// VdpuDistanceComputer implementation
VdpuDistanceComputer::VdpuDistanceComputer(
        const IndexHNSW* index,
        ::vdpu::IVDPU* vdpu)
        : index(index), vdpu(vdpu), query(nullptr) {
    query_buffer_.resize(index->d);
    vector_buffer_.resize(index->d);
}

void VdpuDistanceComputer::set_query(const float* x) {
    query = x;
}

template <typename FallbackFunc>
float VdpuDistanceComputer::calculate_vdpu_distance(
        const std::vector<float>& query_vec,
        const std::vector<size_t>& indices,
        FallbackFunc fallback_func) {
    try {
        auto results = vdpu->calculate_distance(query_vec, indices);
        if (!results.empty()) {
            return results[0].second; // second is float distance
        } else {
            std::cout
                    << "[DEBUG][Warning] VDPU distance calculation returned empty results, "
                    << "falling back to CPU calculation" << std::endl;
            return fallback_func();
        }
    } catch (const std::exception& e) {
        std::cout << "[DEBUG][Warning] VDPU distance calculation failed: "
                  << e.what() << ", falling back to CPU calculation"
                  << std::endl;
        return fallback_func();
    }
}

float VdpuDistanceComputer::operator()(idx_t i) {
    if (!vdpu || !index || i < 0 || !query) {
        return std::numeric_limits<float>::infinity();
    }

    query_buffer_.assign(query, query + index->d);

    return calculate_vdpu_distance(
            query_buffer_,
            std::vector<size_t>{static_cast<size_t>(i)},
            [this, i]() { return operator_fallback(i); });
}

float VdpuDistanceComputer::operator_fallback(idx_t i) {
    std::vector<float> vector_i(index->d);
    index->storage->reconstruct(i, vector_i.data());
    return fvec_L2sqr(query, vector_i.data(), index->d);
}

float VdpuDistanceComputer::symmetric_dis(idx_t i, idx_t j) {
    if (!vdpu || !index || i < 0 || j < 0) {
        return std::numeric_limits<float>::infinity();
    }

    vector_buffer_.resize(index->d);
    index->storage->reconstruct(i, vector_buffer_.data());

    return calculate_vdpu_distance(
            vector_buffer_,
            std::vector<size_t>{static_cast<size_t>(j)},
            [this, i, j]() { return symmetric_dis_fallback(i, j); });
}

float VdpuDistanceComputer::symmetric_dis_fallback(idx_t i, idx_t j) {
    std::vector<float> vector_i(index->d);
    index->storage->reconstruct(i, vector_i.data());
    std::vector<float> vector_j(index->d);
    index->storage->reconstruct(j, vector_j.data());
    return fvec_L2sqr(vector_i.data(), vector_j.data(), index->d);
}

std::vector<std::pair<size_t, float>> VdpuDistanceComputer::
        calculate_distance_fallback(
                const std::vector<float>& query_vec,
                const std::vector<size_t>& indices) {
    std::vector<std::pair<size_t, float>> results;
    for (size_t i = 0; i < indices.size(); ++i) {
        std::vector<float> vector_i(index->d);
        index->storage->reconstruct(indices[i], vector_i.data());
        results.push_back(std::make_pair(
                indices[i],
                fvec_L2sqr(query_vec.data(), vector_i.data(), index->d)));
    }
    return results;
}

std::vector<std::pair<size_t, float>> VdpuDistanceComputer::calculate_distance(
        const std::vector<float>& query_vec,
        const std::vector<size_t>& indices) {
    std::vector<std::pair<size_t, float>> results;
    if (indices.empty()) {
        std::cout << "[DEBUG][Warning] VDPU distance calculation returned empty results, \n";
    }
    try {
        results = vdpu->calculate_distance(query_vec, indices);
        if (!results.empty()) {
            return results;
        } else {
            std::cout
                    << "[DEBUG][Warning] VDPU distance calculation returned empty results, "
                    << "falling back to CPU calculation" << std::endl;
            return calculate_distance_fallback(query_vec, indices);
        }
    } catch (const std::exception& e) {
        std::cout << "[DEBUG][Warning] VDPU distance calculation failed: "
                  << e.what() << ", falling back to CPU calculation"
                  << std::endl;
        return calculate_distance_fallback(query_vec, indices);
    }
}

std::vector<std::pair<size_t, float>> VdpuDistanceComputer::calculate_distance(
        const std::vector<size_t>& indices) {
    return calculate_distance(query_buffer_, indices);
}

// VdpuHNSW implementation
void VdpuHNSW::init_vdpu_engine() {
    try {
        // Check available FPGA cards
        std::vector<size_t> available_fpga =
                ::vdpu::IVDPU::list_available_fpga();
        if (available_fpga.empty()) {
            std::cout << "[DEBUG][Warning] No VDPU cards available"
                      << std::endl;
            return;
        }

        for (auto target_vdpu_index : vdpu_config_->vdpu_card_index) {
            if (std::find(
                        available_fpga.begin(),
                        available_fpga.end(),
                        target_vdpu_index) == available_fpga.end()) {
                std::cout << "[DEBUG][Warning] VDPU card " << target_vdpu_index
                          << " is not available." << std::endl;
                return;
            }
        }

        // Check dimension support
        if (dimension_ != 512 && dimension_ != 1024) {
            std::cout
                    << "[DEBUG][Warning] VDPU only supports 512 and 1024 dimensions, "
                    << "current dim: " << dimension_ << std::endl;
            return;
        }

        // Check configuration validity
        if (!vdpu_config_->check_vdpu_work_condition(
                    vdpu_config_->vdpu_min_idset_size_)) {
            std::cout
                    << "[DEBUG][Warning] Invalid VDPU configuration: min_idset_size("
                    << vdpu_config_->vdpu_min_idset_size_ << ") is not valid"
                    << std::endl;
            return;
        }

        // Initialize VDPU interface with auto-reset enabled
        if (!vdpu_config_->vdpu_card_index.empty()) {
            // Use specified VDPU cards
            vdpu_ = &::vdpu::IVDPU::getInstance(
                    vdpu_config_->vdpu_card_index, vdpu_config_->vdpu_sw_reset);
        } else {
            // Use all available cards
            vdpu_ = &::vdpu::IVDPU::getInstance(vdpu_config_->vdpu_sw_reset);
        }

        if (vdpu_) {
            vdpu_->setDimension(dimension_);
            std::cout << "[DEBUG] VDPU initialized successfully with dimension "
                      << dimension_ << std::endl;
        }
    } catch (const std::exception& e) {
        FAISS_THROW_MSG("Failed to initialize VDPU: " + std::string(e.what()));
    }
}

std::vector<std::pair<size_t, float>> VdpuDistanceComputer::calculate_distance(
        const size_t query_idx,
        const std::vector<size_t>& indices) {
    std::vector<float> query_vec(index->d);
    index->storage->reconstruct(query_idx, query_vec.data());
    return calculate_distance(query_vec, indices);
}



bool VdpuHNSW::is_vdpu_available() const {
    return vdpu_ != nullptr;
}

DistanceComputer* VdpuHNSW::get_distance_computer(
        const IndexHNSW* storage) const {
    return new VdpuDistanceComputer(storage, vdpu_);
}

void VdpuHNSW::add_vectors_to_vdpu_mem(
        size_t n,
        const float* x,
        size_t start_idx) {
    if (!vdpu_ || !x) {
        return;
    }

    try {
        std::vector<std::vector<float>> vectors(n);

        for (size_t i = 0; i < n; i++) {
            vectors[i].assign(x + i * dimension_, x + (i + 1) * dimension_);
        }

        vdpu_->write_multiple_vectors(n, dimension_, vectors, start_idx);
    } catch (const std::exception& e) {
        FAISS_THROW_MSG(
                "Failed to add vectors to VDPU memory: " +
                std::string(e.what()));
    }
}

void VdpuHNSW::add_with_locks(
        DistanceComputer& ptdis,
        int pt_level,
        int pt_id,
        std::vector<omp_lock_t>& locks,
        VisitedTable& vt,
        bool keep_max_size_level0) {
    //  greedy search on upper levels

    storage_idx_t nearest;
#pragma omp critical
    {
        nearest = entry_point;

        if (nearest == -1) {
            max_level = pt_level;
            entry_point = pt_id;
        }
    }

    if (nearest < 0) {
        return;
    }

    omp_set_lock(&locks[pt_id]);

    int level = max_level; // level at which we start adding neighbors
    float d_nearest = ptdis(nearest);

    for (; level > pt_level; --level) {
        greedy_update_nearest(*this, ptdis, level, nearest, d_nearest);
    }

    for (; level >= 0; --level) {
        add_links_starting_from(
                ptdis,
                pt_id,
                nearest,
                d_nearest,
                level,
                locks.data(),
                vt,
                keep_max_size_level0);
    }

    omp_unset_lock(&locks[pt_id]);

    if (pt_level > max_level) {
        max_level = pt_level;
        entry_point = pt_id;
    }
}

/// greedily update a nearest vector at a given level
HNSWStats VdpuHNSW::greedy_update_nearest(
        const HNSW& hnsw,
        DistanceComputer& qdis,
        int level,
        storage_idx_t& nearest,
        float& d_nearest) {
    HNSWStats stats;


    auto& vdpu_distance_computer = reinterpret_cast<VdpuDistanceComputer&>(qdis);

    while (true) {
        storage_idx_t prev_nearest = nearest;

        size_t begin = 0;
        size_t end = 0;
        hnsw.neighbor_range(nearest, level, &begin, &end);

        // vector of indices for VDPU distance calculation
        std::vector<size_t> indices; 
        for (size_t i = begin; i < end; ++i) {
            storage_idx_t v = hnsw.neighbors[i];
            if (v < 0)
                continue;
            indices.push_back(v);
        }

        if (indices.empty()) { // for safety, VDPU version added
            return stats;
        }

        auto results = vdpu_distance_computer.calculate_distance(indices);
        
        auto closet_index = results[0].first;
        auto closet_distance = results[0].second;
        if (closet_distance < d_nearest) {
            nearest = closet_index;
            d_nearest = closet_distance;
        }

        // update stats
        stats.ndis += indices.size();
        stats.nhops += 1;

        if (nearest == prev_nearest) {
            return stats;
        }
    }
}

/// search neighbors on a single level, starting from an entry point
void VdpuHNSW::search_neighbors_to_add(
        HNSW& hnsw,
        DistanceComputer& qdis,
        std::priority_queue<NodeDistCloser>& results,
        int entry_point,
        float d_entry_point,
        int level,
        VisitedTable& vt) {
    auto& vdpu_distance_computer = reinterpret_cast<VdpuDistanceComputer&>(qdis);

    std::vector<size_t> candidates;
    candidates.push_back(entry_point);
    float closest_distance = d_entry_point;

    results.emplace(d_entry_point, entry_point);
    vt.set(entry_point);

    while (!candidates.empty()) {
        std::vector<size_t> indices;
        for (auto candidate : candidates) {
            size_t begin = 0;
            size_t end = 0;
            hnsw.neighbor_range(candidate, level, &begin, &end);

            for (size_t i = begin; i < end; ++i) {
                storage_idx_t nodeId = hnsw.neighbors[i];
                if (nodeId < 0)
                    continue;
                if (vt.get(nodeId)) {
                    continue;
                }
                indices.push_back(nodeId);
                vt.set(nodeId);
            }
        }
        candidates.clear(); // VDPU will search all candidates's neighbors at once

        if (indices.empty()) { // for safety, prevent wrong VDPU calculation request
            break;
        }

        auto vdpu_results = vdpu_distance_computer.calculate_distance(indices);

        for (auto vdpu_result : vdpu_results) { // for all candidates's neighbors
            // for huristic search, do not uppdate closest_distance in this loop
            if (results.size() < hnsw.efConstruction || closest_distance > vdpu_result.second) { 
                results.emplace(vdpu_result.second, vdpu_result.first);
                candidates.push_back(vdpu_result.first);
                if (results.size() > hnsw.efConstruction) {
                    results.pop();
                }
            }
        }
        closest_distance = results.top().d; // update closest_distance after all neighbors are searched
    }
    vt.advance();
}

/// Finds neighbors and builds links with them, starting from an entry
/// point. The own neighbor list is assumed to be locked.
void VdpuHNSW::add_links_starting_from(
        DistanceComputer& ptdis,
        storage_idx_t pt_id,
        storage_idx_t nearest,
        float d_nearest,
        int level,
        omp_lock_t* locks,
        VisitedTable& vt,
        bool keep_max_size_level0) {
    std::priority_queue<NodeDistCloser> link_targets;

    search_neighbors_to_add(
            *this, ptdis, link_targets, nearest, d_nearest, level, vt);

    // but we can afford only this many neighbors
    int M = nb_neighbors(level);

    shrink_neighbor_list_closer(ptdis, link_targets, M, keep_max_size_level0);

    std::vector<storage_idx_t> neighbors;
    neighbors.reserve(link_targets.size());
    while (!link_targets.empty()) {
        storage_idx_t other_id = link_targets.top().id;
        add_link(*this, ptdis, pt_id, other_id, level, keep_max_size_level0);
        neighbors.push_back(other_id);
        link_targets.pop();
    }

    omp_unset_lock(&locks[pt_id]);
    for (storage_idx_t other_id : neighbors) {
        omp_set_lock(&locks[other_id]);
        add_link(*this, ptdis, other_id, pt_id, level, keep_max_size_level0);
        omp_unset_lock(&locks[other_id]);
    }
    omp_set_lock(&locks[pt_id]);
}

/// remove neighbors from the list to make it smaller than max_size
void VdpuHNSW::shrink_neighbor_list_closer(
        DistanceComputer& qdis,
        std::priority_queue<NodeDistCloser>& resultSet1,
        int max_size,
        bool keep_max_size_level0) {
    if (resultSet1.size() < max_size) {
        return;
    }
    std::priority_queue<NodeDistFarther> resultSet;
    std::vector<NodeDistFarther> returnlist;

    while (resultSet1.size() > 0) {
        resultSet.emplace(resultSet1.top().d, resultSet1.top().id);
        resultSet1.pop();
    }

    shrink_neighbor_list(
            qdis, resultSet, returnlist, max_size, keep_max_size_level0);

    for (NodeDistFarther curen2 : returnlist) {
        resultSet1.emplace(curen2.d, curen2.id);
    }
}

/** Enumerate vertices from nearest to farthest from query, keep a
 * neighbor only if there is no previous neighbor that is closer to
 * that vertex than the query.
 */
void VdpuHNSW::shrink_neighbor_list(
        DistanceComputer& qdis,
        std::priority_queue<NodeDistFarther>& input,
        std::vector<NodeDistFarther>& output,
        int max_size,
        bool keep_max_size_level0) {
    // This prevents number of neighbors at
    // level 0 from being shrunk to less than 2 * M.
    // This is essential in making sure
    // `faiss::gpu::GpuIndexCagra::copyFrom(IndexHNSWCagra*)` is functional
    std::vector<NodeDistFarther> outsiders;
    auto& vdpu_distance_computer = reinterpret_cast<VdpuDistanceComputer&>(qdis);

    while (input.size() > 0) {
        NodeDistFarther v1 = input.top();
        input.pop();
        float dist_v1_q = v1.d;

        bool good = true;

        std::vector<size_t> indices;
        for (NodeDistFarther v2 : output) {
            indices.push_back(v2.id);
        }
        if (indices.empty()) {
            continue;
        }
        auto results = vdpu_distance_computer.calculate_distance(v1.id, indices);

        if (results[0].second < dist_v1_q) {
            good = false;
        }

        if (good) {
            output.push_back(v1);
            if (output.size() >= max_size) {
                return;
            }
        } else if (keep_max_size_level0) {
            outsiders.push_back(v1);
        }
    }
    size_t idx = 0;
    while (keep_max_size_level0 && (output.size() < max_size) &&
           (idx < outsiders.size())) {
        output.push_back(outsiders[idx++]);
    }
}

/// add a link between two elements, possibly shrinking the list
/// of links to make room for it.
void VdpuHNSW::add_link(
        HNSW& hnsw,
        DistanceComputer& qdis,
        storage_idx_t src,
        storage_idx_t dest,
        int level,
        bool keep_max_size_level0) {
    auto& vdpu_distance_computer = reinterpret_cast<VdpuDistanceComputer&>(qdis);

    size_t begin = 0;
    size_t end = 0;
    hnsw.neighbor_range(src, level, &begin, &end);
    if (hnsw.neighbors[end - 1] == -1) {
        // there is enough room, find a slot to add it
        size_t i = end;
        while (i > begin) {
            if (hnsw.neighbors[i - 1] != -1)
                break;
            i--;
        }
        hnsw.neighbors[i] = dest;
        return;
    }


    // otherwise we let them fight out which to keep

    // // copy to resultSet...
    std::vector<size_t> indices;
    indices.push_back(dest);
    for (size_t i = begin; i < end; ++i) {
        storage_idx_t neigh = hnsw.neighbors[i];
        if (neigh < 0)
            continue;
        indices.push_back(neigh);
    }

    auto results = vdpu_distance_computer.calculate_distance(src, indices);

    std::priority_queue<NodeDistCloser> resultSet;
    for (auto result : results) {
        resultSet.emplace(result.second, result.first);
    }

    shrink_neighbor_list_closer(qdis, resultSet, end - begin, keep_max_size_level0);

    // ...and back
    size_t i = begin;
    while (resultSet.size()) {
        hnsw.neighbors[i++] = resultSet.top().id;
        resultSet.pop();
    }
    // they may have shrunk more than just by 1 element
    while (i < end) {
        hnsw.neighbors[i++] = -1;
    }
}



} // namespace vdpu
} // namespace faiss