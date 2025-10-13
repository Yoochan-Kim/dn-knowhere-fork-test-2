#pragma once

#include <faiss/Index.h>
#include <faiss/impl/FaissAssert.h>
#include <vector>
#include <limits>

#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <faiss/vdpu/VdpuIndex.h>
#include "knowhere/bitsetview.h"

namespace knowhere {

using idx_t = faiss::idx_t;

// VDPU-accelerated brute force search wrapper
template <typename BaseIndex>
struct VdpuIndexBruteForceWrapper {
private:
    faiss::vdpu::VdpuIndex<BaseIndex>* vdpu_index;

public:
    explicit VdpuIndexBruteForceWrapper(faiss::vdpu::VdpuIndex<BaseIndex>* underlying_index) 
        : vdpu_index(underlying_index) {}

    /// entry point for search
    void
    search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances, faiss::idx_t* labels,
           const faiss::SearchParameters* params) const {
        search(n, x, k, distances, labels, params, BitsetView{});
    }

    /// search with bitset for bf_search_needed logic
    void
    search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances, faiss::idx_t* labels,
           const faiss::SearchParameters* params, const BitsetView& bitset) const {
        FAISS_THROW_IF_NOT(k > 0);

        std::unique_ptr<faiss::vdpu::VdpuDistanceComputer> dis(
            static_cast<faiss::vdpu::VdpuDistanceComputer*>(vdpu_index->get_distance_computer()));
        faiss::IDSelector* sel = (params == nullptr) ? nullptr : params->sel;

        std::vector<std::size_t> valid_indices;
        for (idx_t i = 0; i < vdpu_index->ntotal; ++i) {
            if (sel == nullptr || sel->is_member(i)) {
                valid_indices.push_back(static_cast<std::size_t>(i));
            }
        }

        auto bf_search_needed = [bitset, k](const idx_t* local_ids) {
            if (bitset.empty()) return false;

            size_t real_topk = 0;
            for (idx_t j = 0; j < k; ++j) {
                if (local_ids[j] >= 0) ++real_topk;
            }
            return (real_topk < k && real_topk < bitset.size() - bitset.count());
        };

        // NOTE(yoochan.kim): Use VdpuIndex's search_thread_dispatcher for consistent parallel processing
        faiss::vdpu::VdpuIndexParameters search_params;
        search_params.k = k;
        search_params.sel = sel;

        vdpu_index->search_thread_dispatcher(
            n,
            x,
            distances,
            labels,
            search_params,
            [&, k](const std::vector<float>& query_vector,
                   const faiss::vdpu::VdpuIndexParameters& params,
                   std::size_t query_idx) -> std::vector<std::pair<std::size_t, float>> {
                idx_t* const local_ids = labels + query_idx * k;

                if (!bf_search_needed(local_ids)) {
                    return {}; // Skip BF search if not needed
                }

                auto distance_results = dis->calculate_distance(query_vector, valid_indices);

                // NOTE(yoochan.kim): No need to fill leftovers with -1 since:
                // 1. BF finds >= HNSW results (full search vs approximation)
                // 2. Remaining slots already initialized to -1 by memset in faiss_hnsw.cc

                idx_t results_count = std::min(static_cast<idx_t>(k), static_cast<idx_t>(distance_results.size()));
                distance_results.resize(results_count);

                return distance_results;
            }
        );
    }

    /// TODO(yoochan.kim): need to implement range_search later.
    /// void
    /// range_search(faiss::idx_t n, const float* x, float radius, faiss::RangeSearchResult* result,
    ///              const faiss::SearchParameters* params) const;
};

}  // namespace knowhere