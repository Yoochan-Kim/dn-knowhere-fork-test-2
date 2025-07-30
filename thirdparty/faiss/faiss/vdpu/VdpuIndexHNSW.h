/**
 * @file VdpuIndexHNSW.h
 * @brief VDPU-accelerated HNSW index
 *
 * Provides VDPU acceleration while maintaining full compatibility with existing
 * faiss::IndexHNSW
 */

#pragma once

#include <faiss/IndexHNSW.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <index/hnsw/impl/IndexHNSWWrapper.h>

namespace faiss {

struct DistanceComputer;

struct SearchParametersVdpu : knowhere::SearchParametersHNSWWrapper {
    size_t k = 1;
    bool use_all_candidates_for_search = false;
    bool use_minimum_index_of_neighbors = false;
    size_t minimum_count = 1000;

    ~SearchParametersVdpu() {}
};

class VdpuIndexHNSW : public IndexHNSW {
   public:
    VdpuIndexHNSW() {};

    explicit VdpuIndexHNSW(
            int d,
            int M,
            MetricType metric,
            vdpu::VdpuConfig config);

    void init_vdpu();

    ~VdpuIndexHNSW() override;

    void add(idx_t n, const float* x) override;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    DistanceComputer* get_distance_computer() const override;

    void reset() override;

    /// VDPU-specific methods
    bool is_vdpu_available() const;
    void add_vectors_to_vdpu_mem(size_t n, const float* x, size_t start_idx);
    vdpu::VdpuConfig vdpu_config;

   private:
    ::vdpu::IVDPU* vdpu_{nullptr}; /// VDPU interface (non-owning pointer)

    std::unique_ptr<vdpu::VdpuDistanceComputer> vdpu_distance_computer_{
            nullptr};

    void init_vdpu_engine();

    std::vector<std::vector<std::pair<size_t, float>>> hnsw_search_dispatch(
            const std::vector<std::vector<std::vector<float>>>& queries,
            const SearchParametersVdpu& params) const;

    std::priority_queue<std::pair<float, size_t>> hnsw_search_single_query(
            const std::vector<float>& query_vector,
            const SearchParametersVdpu& params) const;

    size_t find_nearest_index_greedy(
            const std::vector<float>& query_vector,
            const size_t search_level,
            const size_t search_start_index) const;

    std::priority_queue<std::pair<float, size_t>> search_layer(
            const std::vector<float>& query_vector,
            const size_t search_level,
            std::queue<size_t>& candidates,
            const SearchParametersVdpu& params) const;

    std::vector<size_t> get_neighbors_index(
            const size_t node_id,
            const size_t search_level) const;

    std::vector<size_t> get_index_of_neighbors(
            const size_t node_id,
            const size_t search_level,
            std::vector<bool>& is_calculated,
            const SearchParametersVdpu& params,
            float& accumulated_alpha) const;

    std::vector<size_t> get_index_of_neighbors_from_all_candidates(
            std::queue<size_t>& candidates,
            const size_t search_level,
            std::vector<bool>& is_calculated,
            std::vector<bool>& is_visited,
            const SearchParametersVdpu& params,
            float& accumulated_alpha) const;

    std::vector<size_t> get_index_of_next_hop_neighbors(
            const std::vector<size_t>& vdpu_calculate_index,
            const size_t search_level,
            std::vector<bool>& is_calculated,
            std::vector<bool>& is_visited,
            const size_t last_hop_start_index,
            const SearchParametersVdpu& params,
            float& accumulated_alpha) const;

    std::vector<size_t> get_minimum_index_of_neighbors_from_all_candidates(
            std::queue<size_t>& candidates,
            const size_t search_level,
            std::vector<bool>& is_calculated,
            std::vector<bool>& is_visited,
            const SearchParametersVdpu& params,
            float& accumulated_alpha) const;
};
} // namespace faiss