/**
 * @file VdpuHNSW.h
 * @brief VDPU-accelerated HNSW implementation
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/IndexHNSW.h>
#include <faiss/MetricType.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/HNSW.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <vdpu_interface.h>

#include <cstddef>
#include <memory>

// Forward declarations
namespace vdpu {
class IVDPU;
}

namespace faiss {

namespace vdpu {

/**
 * @brief VDPU-accelerated distance computer
 *
 * Internal implementation detail of VdpuHNSW.
 * Implements faiss::DistanceComputer interface using VDPU hardware.
 */
struct VdpuDistanceComputer : DistanceComputer {
    const IndexHNSW* index;
    ::vdpu::IVDPU* vdpu; // non-owning pointer
    const float* query;  // query vector pointer

    std::vector<float> query_buffer_;
    std::vector<float> vector_buffer_;

    VdpuDistanceComputer(const IndexHNSW* index, ::vdpu::IVDPU* vdpu);
    void set_query(const float* x) override;
    float operator()(idx_t i) override;
    float operator_fallback(idx_t i);
    float symmetric_dis(idx_t i, idx_t j) override;
    float symmetric_dis_fallback(idx_t i, idx_t j);

    template <typename FallbackFunc>
    float calculate_vdpu_distance(
            const std::vector<float>& query_vec,
            const std::vector<size_t>& indices,
            FallbackFunc fallback_func);

    std::vector<std::pair<size_t, float>> calculate_distance_fallback(
            const std::vector<float>& query_vec,
            const std::vector<size_t>& indices);
    std::vector<std::pair<size_t, float>> calculate_distance(
            const std::vector<float>& query_vec,
            const std::vector<size_t>& indices);
    std::vector<std::pair<size_t, float>> calculate_distance(
            const std::vector<size_t>& indices);
    std::vector<std::pair<size_t, float>> calculate_distance(
            const size_t query_idx,
            const std::vector<size_t>& indices);
};

/**
 * @brief VDPU-accelerated HNSW implementation
 *
 * Extends HNSW implementation with VDPU acceleration.
 * Manages vector data storage and VDPU operations directly.
 */
class VdpuHNSW : public HNSW {
    using storage_idx_t = int32_t;

   private:
    ::vdpu::IVDPU* vdpu_{nullptr}; /// VDPU interface (non-owning pointer)
    const VdpuConfig* vdpu_config_{nullptr}; /// Reference to configuration
    int dimension_{0};                       /// Vector dimension
    MetricType metric_type_{METRIC_L2};      /// Distance metric type

   public:
    explicit VdpuHNSW(
            int M,
            int d,
            MetricType metric,
            const VdpuConfig* vdpu_config)
            : HNSW(M),
              vdpu_(nullptr),
              vdpu_config_(vdpu_config),
              dimension_(d),
              metric_type_(metric) {
        init_vdpu_engine();
    }
    ~VdpuHNSW() {
        if (vdpu_) {
            vdpu_->destroyInstance();
        }
    }

    bool is_vdpu_available() const;
    DistanceComputer* get_distance_computer(const IndexHNSW* index) const;
    void add_vectors_to_vdpu_mem(size_t n, const float* x, size_t start_idx);
    void reset();

    void add_with_locks(
            DistanceComputer& ptdis,
            int pt_level,
            int pt_id,
            std::vector<omp_lock_t>& locks,
            VisitedTable& vt,
            bool keep_max_size_level0 = false) override;

    HNSWStats greedy_update_nearest(
            const HNSW& hnsw,
            DistanceComputer& qdis,
            int level,
            storage_idx_t& nearest,
            float& d_nearest); // NOTE: static function cannot be overridden

    void search_neighbors_to_add(
            HNSW& hnsw,
            DistanceComputer& qdis,
            std::priority_queue<NodeDistCloser>& results,
            int entry_point,
            float d_entry_point,
            int level,
            VisitedTable& vt) override;

    void add_links_starting_from(
            DistanceComputer& ptdis,
            storage_idx_t pt_id,
            storage_idx_t nearest,
            float d_nearest,
            int level,
            omp_lock_t* locks,
            VisitedTable& vt,
            bool keep_max_size_level0 = false) override;

    void shrink_neighbor_list_closer(
            DistanceComputer& qdis,
            std::priority_queue<NodeDistCloser>& resultSet1,
            int max_size,
            bool keep_max_size_level0 =
                    false); // NOTE: static function cannot be overridden

    void shrink_neighbor_list(
            DistanceComputer& qdis,
            std::priority_queue<NodeDistFarther>& input,
            std::vector<NodeDistFarther>& output,
            int max_size,
            bool keep_max_size_level0 =
                    false); // NOTE: static function cannot be overridden

    void add_link(
            HNSW& hnsw,
            DistanceComputer& qdis,
            storage_idx_t src,
            storage_idx_t dest,
            int level,
            bool keep_max_size_level0 = false) override;

    // SEARCH
    HNSWStats search(
            DistanceComputer& qdis,
            ResultHandler<C>& res,
            VisitedTable& vt,
            const SearchParametersHNSW* params);

    std::priority_queue<Node> search_from_candidate_unbounded(
            const HNSW& hnsw,
            const Node& node,
            DistanceComputer& qdis,
            int ef,
            VisitedTable* vt,
            HNSWStats& stats);

    int search_from_candidates(
            const HNSW& hnsw,
            DistanceComputer& qdis,
            ResultHandler<C>& res,
            MinimaxHeap& candidates,
            VisitedTable& vt,
            HNSWStats& stats,
            int level,
            int nres_in = 0,
            const SearchParametersHNSW* params = nullptr);
            

   private:
    void init_vdpu_engine();
};

} // namespace vdpu
} // namespace faiss