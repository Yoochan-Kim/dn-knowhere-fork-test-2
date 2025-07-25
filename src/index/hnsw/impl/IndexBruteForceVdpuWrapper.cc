#include "index/hnsw/impl/IndexBruteForceVdpuWrapper.h"

#include <faiss/cppcontrib/knowhere/impl/Bruteforce.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/FaissAssert.h>
#include "knowhere/bitsetview_idselector.h"

namespace knowhere {

/* NOTE(yoochan.kim) */
/* This code is just copy of IndexBruteForceWrapper.cc now. (Not implemented) */

using idx_t = faiss::idx_t;

// the following structure is a hack, because GCC cannot properly
//   de-virtualize a plain BitsetViewIDSelector.
struct BitsetViewIDSelectorWrapper final {
    const BitsetView bitset_view;

    inline BitsetViewIDSelectorWrapper(BitsetView bitset_view) : bitset_view{bitset_view} {
    }

    [[nodiscard]] inline bool
    is_member(faiss::idx_t id) const {
        // it is by design that bitset_view.empty() is not tested here
        return (!bitset_view.test(id));
    }
};

struct BitsetViewWithMappingIDSelectorWrapper final {
    const BitsetView bitset_view;
    const uint32_t* out_id_mapping;

    inline BitsetViewWithMappingIDSelectorWrapper(BitsetView bitset_view, const uint32_t* out_id_mapping)
        : bitset_view{bitset_view}, out_id_mapping{out_id_mapping} {
    }

    [[nodiscard]] inline bool
    is_member(faiss::idx_t id) const {
        // it is by design that bitset_view.empty() and out_id_mapping == nullptr is not tested here
        return (!bitset_view.test(out_id_mapping[id]));
    }
};

void
IndexBruteForceVdpuWrapper::search(faiss::idx_t n, const float* __restrict x, faiss::idx_t k, float* __restrict distances,
                               faiss::idx_t* __restrict labels,
                               const faiss::SearchParameters* __restrict params) const {
    FAISS_THROW_IF_NOT(k > 0);

    std::unique_ptr<faiss::DistanceComputer> dis(index->get_distance_computer());

    // no parallelism by design
    for (idx_t i = 0; i < n; i++) {
        // prepare the query
        dis->set_query(x + i * index->d);

        // allocate heap
        idx_t* const __restrict local_ids = labels + i * index->d;
        float* const __restrict local_distances = distances + i * index->d;

        // set up a filter
        faiss::IDSelector* sel = (params == nullptr) ? nullptr : params->sel;

        // NOTE(yoochan.kim): This original code has duplicated code here so I refactored it.
        if (is_similarity_metric(index->metric_type)) {
            search_with_comparator<faiss::CMin<float, idx_t>>(*dis, sel, k, local_distances, local_ids);
        } else {
            search_with_comparator<faiss::CMax<float, idx_t>>(*dis, sel, k, local_distances, local_ids);
        }
    }
}

template<typename MetricComparator>
void IndexBruteForceVdpuWrapper::search_with_comparator(
    faiss::DistanceComputer& dis, 
    faiss::IDSelector* sel, 
    faiss::idx_t k, 
    float* local_distances, 
    faiss::idx_t* local_ids) const {

    // try knowhere-specific filter
    if (const knowhere::BitsetViewWithMappingIDSelector* __restrict bw_idselector =
            dynamic_cast<const knowhere::BitsetViewWithMappingIDSelector*>(sel);
        bw_idselector && !bw_idselector->bitset_view.empty()) {
        BitsetViewWithMappingIDSelectorWrapper bw_idselector_w(bw_idselector->bitset_view,
                                                                bw_idselector->out_id_mapping);

        faiss::cppcontrib::knowhere::brute_force_search_impl<MetricComparator, faiss::DistanceComputer,
                                                                BitsetViewWithMappingIDSelectorWrapper>(
            index->ntotal, dis, bw_idselector_w, k, local_distances, local_ids);
    } else if (const knowhere::BitsetViewIDSelector* __restrict bw_idselector =
                    dynamic_cast<const knowhere::BitsetViewIDSelector*>(sel);
                bw_idselector && !bw_idselector->bitset_view.empty()) {
        BitsetViewIDSelectorWrapper bw_idselector_w(bw_idselector->bitset_view);

        faiss::cppcontrib::knowhere::brute_force_search_impl<MetricComparator, faiss::DistanceComputer,
                                                                BitsetViewIDSelectorWrapper>(
            index->ntotal, dis, bw_idselector_w, k, local_distances, local_ids);
    } else {
        faiss::IDSelectorAll sel_all;
        faiss::cppcontrib::knowhere::brute_force_search_impl<MetricComparator, faiss::DistanceComputer, faiss::IDSelectorAll>(
            index->ntotal, dis, sel_all, k, local_distances, local_ids);
    }
}

}  // namespace knowhere
