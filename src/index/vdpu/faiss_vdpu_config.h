#ifndef FAISS_VDPU_CONFIG_H
#define FAISS_VDPU_CONFIG_H

#include "knowhere/config.h"
#include "faiss/vdpu/VdpuConfig.h"

namespace knowhere {

#define VDPU_CONFIG_FIELDS \
    CFG_BOOL vdpu_sw_reset;

#define VDPU_CONFIG_DECLARE \
    KNOWHERE_CONFIG_DECLARE_FIELD(vdpu_sw_reset) \
        .description("Flag for software reset of VDPU") \
        .set_default(false) \
        .for_train();

#define VDPU_GET_CONFIG_METHOD \
    faiss::vdpu::VdpuConfig get_vdpu_config() const { \
        faiss::vdpu::VdpuConfig config; \
        config.vdpu_sw_reset = vdpu_sw_reset.value(); \
        config.vdpu_min_idset_size = 32; \
        return config; \
    }
    
} // namespace knowhere

#endif /* FAISS_VDPU_CONFIG_H */