#ifndef HNSW_VDPU_CONFIG_H
#define HNSW_VDPU_CONFIG_H

#include "index/hnsw/base_hnsw_config.h"
#include "index/vdpu/faiss_vdpu_config.h"

namespace knowhere {

class FaissVdpuHnswConfig : public BaseHnswConfig {
 public:
    VDPU_CONFIG_FIELDS
    
    CFG_BOOL use_all_candidates_for_search;
    CFG_BOOL use_minimum_index_of_neighbors;
    CFG_INT minimum_count;

    KNOHWERE_DECLARE_CONFIG(FaissVdpuHnswConfig) {
        VDPU_CONFIG_DECLARE
        KNOWHERE_CONFIG_DECLARE_FIELD(use_all_candidates_for_search)
            .description("Use all candidates for search")
            .set_default(false)
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(use_minimum_index_of_neighbors)
            .description("Use minimum index of neighbors for search")
            .set_default(false)
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(minimum_count)
            .description("Minimum count of neighbors for search")
            .set_default(1000)
            .for_search();
    }
    
    VDPU_GET_CONFIG_METHOD
};

}  // namespace knowhere

#endif /* HNSW_VDPU_CONFIG_H */