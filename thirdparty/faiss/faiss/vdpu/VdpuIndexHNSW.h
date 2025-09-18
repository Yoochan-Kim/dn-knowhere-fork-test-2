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

namespace faiss::vdpu {

struct DistanceComputer;

struct SearchParametersHnswVdpu : knowhere::SearchParametersHNSWWrapper {
    size_t k = 1;
    bool use_all_candidates_for_search = false;
    bool use_minimum_index_of_neighbors = false;
    size_t minimum_count = 1000;

    ~SearchParametersHnswVdpu() = default;
};

class VdpuIndexHNSW : public VdpuIndex<IndexHNSW> {
   public:
    VdpuIndexHNSW() : VdpuIndex<IndexHNSW>(){};

    explicit VdpuIndexHNSW(
            int d,
            int M,
            MetricType metric,
            VdpuConfig config);

    void add(idx_t n, const float* x) override;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    faiss::DistanceComputer* get_distance_computer() const override;

    void reset() override;

    std::vector<std::pair<size_t, float>> hnsw_search_single_query(
            const std::vector<float>& query_vector,
            const VdpuIndexParameters& params) const;

    size_t find_nearest_index_greedy(
            const std::vector<float>& query_vector,
            const int search_level,
            const size_t search_start_index) const;

    std::priority_queue<std::pair<float, size_t>> search_layer(
            const std::vector<float>& query_vector,
            const int search_level,
            std::queue<size_t>& candidates,
            const VdpuIndexParameters& params) const;

    std::vector<size_t> get_neighbors_index(
            const size_t node_id,
            const int search_level) const;

    std::vector<size_t> get_index_of_neighbors(
            const size_t node_id,
            const int search_level,
            std::vector<bool>& is_calculated,
            const VdpuIndexParameters& params,
            float& accumulated_alpha) const;

    std::vector<size_t> get_index_of_neighbors_from_all_candidates(
            std::queue<size_t>& candidates,
            const int search_level,
            std::vector<bool>& is_calculated,
            std::vector<bool>& is_visited,
            const VdpuIndexParameters& params,
            float& accumulated_alpha) const;

    std::vector<size_t> get_index_of_next_hop_neighbors(
            const std::vector<size_t>& vdpu_calculate_index,
            const int search_level,
            std::vector<bool>& is_calculated,
            std::vector<bool>& is_visited,
            const size_t last_hop_start_index,
            const VdpuIndexParameters& params,
            float& accumulated_alpha) const;

    std::vector<size_t> get_minimum_index_of_neighbors_from_all_candidates(
            std::queue<size_t>& candidates,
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