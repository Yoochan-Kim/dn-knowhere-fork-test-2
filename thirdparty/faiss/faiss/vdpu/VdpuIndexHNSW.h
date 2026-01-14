/**
 * @file VdpuIndexHNSW.h
 * @brief VDPU-accelerated HNSW index
 *
 * Provides VDPU acceleration while maintaining full compatibility with existing
 * faiss::IndexHNSW
 */

#pragma once

#include <faiss/IndexHNSW.h>
#include <faiss/vdpu/VdpuIndex.h>
#include <index/hnsw/impl/IndexHNSWWrapper.h>
#include <rt_utils/types.h>

namespace faiss::vdpu {

using idx_t = rt_utils::idx_t;

struct DistanceComputer;

struct SearchParametersHnswVdpu : knowhere::SearchParametersHNSWWrapper {
    size_t k = 1;
    bool use_all_candidates_for_search = true;
    bool use_minimum_index_of_neighbors = false;
    size_t minimum_count = 1000;
};

class VdpuIndexHNSW : public VdpuIndex<IndexHNSW> {
    using VdpuIndex<IndexHNSW>::VdpuIndex;

   public:
    explicit VdpuIndexHNSW(
            int d,
            int M,
            MetricType metric,
            const VdpuConfig& config);

    // Note(yoochan.kim): Use faiss::idx_t for override compatibility with base class IndexHNSW
    void add(faiss::idx_t n, const float* x) override;

    void search(
            faiss::idx_t n,
            const float* x,
            faiss::idx_t k,
            float* distances,
            faiss::idx_t* labels,
            const SearchParameters* params = nullptr) const override;


    std::vector<std::pair<idx_t, float>> hnsw_search_single_query(
            const std::vector<float>& query_vector,
            const VdpuIndexParameters& params) const;

    idx_t find_nearest_index_greedy(
            const std::vector<float>& query_vector,
            const int search_level,
            const idx_t search_start_index) const;

    std::priority_queue<std::pair<float, idx_t>> search_layer(
            const std::vector<float>& query_vector,
            const int search_level,
            std::queue<idx_t>& candidates,
            const VdpuIndexParameters& params) const;

    std::vector<idx_t> get_neighbors_index(
            const idx_t node_id,
            const int search_level) const;

    std::vector<idx_t> get_index_of_neighbors(
            const idx_t node_id,
            const int search_level,
            std::vector<bool>& is_calculated,
            const VdpuIndexParameters& params,
            float& accumulated_alpha) const;

    std::vector<idx_t> get_index_of_neighbors_from_all_candidates(
            std::queue<idx_t>& candidates,
            const int search_level,
            std::vector<bool>& is_calculated,
            std::vector<bool>& is_visited,
            const VdpuIndexParameters& params,
            float& accumulated_alpha) const;

    std::vector<idx_t> get_index_of_next_hop_neighbors(
            const std::vector<idx_t>& vdpu_calculate_index,
            const int search_level,
            std::vector<bool>& is_calculated,
            std::vector<bool>& is_visited,
            const idx_t last_hop_start_index,
            const VdpuIndexParameters& params,
            float& accumulated_alpha) const;

    std::vector<idx_t> get_minimum_index_of_neighbors_from_all_candidates(
            std::queue<idx_t>& candidates,
            const int search_level,
            std::vector<bool>& is_calculated,
            std::vector<bool>& is_visited,
            const VdpuIndexParameters& params,
            float& accumulated_alpha) const;

   protected:
    VdpuIndexParameters setup_search_parameters(
            idx_t k,
            const SearchParameters* params) const;
};

} // namespace faiss::vdpu