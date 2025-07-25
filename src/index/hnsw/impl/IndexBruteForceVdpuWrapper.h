#pragma once

#include <faiss/Index.h>

#include "index/hnsw/impl/IndexBruteForceWrapper.h"
#include "faiss/vdpu/VdpuConfig.h"

namespace knowhere {

// override a search procedure to perform a brute-force search.
struct IndexBruteForceVdpuWrapper : public knowhere::IndexBruteForceWrapper {
    faiss::vdpu::VdpuConfig vdpu_config; // NOTE(yoochan.kim): I have no idea whether this is needed or not, But I think it is needed to use VDPU.

    IndexBruteForceVdpuWrapper(faiss::Index* underlying_index, faiss::vdpu::VdpuConfig vdpu_config) : IndexBruteForceWrapper(underlying_index), vdpu_config(vdpu_config) {}

    /// entry point for search
    void
    search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances, faiss::idx_t* labels,
           const faiss::SearchParameters* params) const override;

    /// TODO(yoochan.kim): need to implement range_search later.
    /// void
    /// range_search(faiss::idx_t n, const float* x, float radius, faiss::RangeSearchResult* result,
    ///              const faiss::SearchParameters* params) const override;

    /// Perform search with a custom comparator
    /// NOTE(yoochan.kim): 중복 코드 제거를 위해 분리한 함수입니다. 다른 파일에서 이 함수를 사용할 경우 explicit instantiation이 필요합니다. (현재는 없이 사용)
    template<typename MetricComparator>
    void search_with_comparator(
        faiss::DistanceComputer& dis, 
        faiss::IDSelector* sel, 
        faiss::idx_t k, 
        float* local_distances, 
        faiss::idx_t* local_ids) const;
};

}  // namespace knowhere
