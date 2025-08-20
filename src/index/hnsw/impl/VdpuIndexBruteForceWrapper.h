#pragma once

#include <faiss/Index.h>
#include <faiss/impl/FaissAssert.h>
#include <thread>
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

        // NOTE(yoochan.kim): Pessimistic assumption - BF search is rarely needed
        // Each thread checks its assigned queries and performs BF only when needed
        constexpr std::size_t kMaxThread = 8; // TODO(yoochan.kim): Modify to retrieve from vdpu driver.
        std::vector<std::thread> search_threads;
        std::size_t query_size_per_thread = n / kMaxThread;

        for (std::size_t i = 0; i < kMaxThread; ++i) {
            std::size_t start_idx = i * query_size_per_thread;
            std::size_t end_idx = start_idx + query_size_per_thread;
            if (i == kMaxThread - 1) {
                end_idx = n;
            }

            search_threads.emplace_back([&, start_idx, end_idx]() {
                for (std::size_t j = start_idx; j < end_idx; ++j) {
                    idx_t* const local_ids = labels + j * k;
                    float* const local_distances = distances + j * k;

                    if (!bf_search_needed(local_ids)) {
                        continue;
                    }

                    std::vector<float> query_vector(
                        x + j * vdpu_index->d,
                        x + (j + 1) * vdpu_index->d
                    );
                    
                    auto distance_results = dis->calculate_distance(query_vector, valid_indices);
                    
                    idx_t results_count = std::min(k, static_cast<idx_t>(distance_results.size()));
                    for (idx_t l = 0; l < results_count; ++l) {
                        local_distances[l] = distance_results[l].second;
                        local_ids[l] = static_cast<idx_t>(distance_results[l].first);
                    }

                    // NOTE(yoochan.kim): No need to fill leftovers with -1 since:
                    // 1. BF finds >= HNSW results (full search vs approximation)
                    // 2. Remaining slots already initialized to -1 by memset in faiss_hnsw.cc
                }
            });
        }

        for (auto& thread : search_threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }

    /// TODO(yoochan.kim): need to implement range_search later.
    /// void
    /// range_search(faiss::idx_t n, const float* x, float radius, faiss::RangeSearchResult* result,
    ///              const faiss::SearchParameters* params) const;
};

}  // namespace knowhere
