#ifndef IVF_VDPU_CONFIG_H
#define IVF_VDPU_CONFIG_H

#include "index/ivf/ivf_config.h"
#include "index/vdpu/faiss_vdpu_config.h"

namespace knowhere {

class IvfVdpuConfig : public IvfFlatConfig {
 public:
    VDPU_CONFIG_FIELDS
    
    KNOHWERE_DECLARE_CONFIG(IvfVdpuConfig) {
        VDPU_CONFIG_DECLARE
    }
    
    VDPU_GET_CONFIG_METHOD
};

} // namespace knowhere

#endif /* IVF_VDPU_CONFIG_H */