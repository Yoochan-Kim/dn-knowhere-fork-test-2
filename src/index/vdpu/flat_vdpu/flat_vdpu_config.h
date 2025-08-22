
#ifndef FLAT_VDPU_CONFIG_H
#define FLAT_VDPU_CONFIG_H

#include "index/flat/flat_config.h"
#include "index/vdpu/faiss_vdpu_config.h"

namespace knowhere {

class FlatVdpuConfig : public FlatConfig {
 public:
    VDPU_CONFIG_FIELDS
    
    KNOHWERE_DECLARE_CONFIG(FlatVdpuConfig) {
        VDPU_CONFIG_DECLARE
    }
    
    VDPU_GET_CONFIG_METHOD
};

} // namespace knowhere

#endif /* FLAT_VDPU_CONFIG_H */