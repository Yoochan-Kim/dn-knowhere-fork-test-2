#ifndef FAISS_VDPU_CONFIG_H
#define FAISS_VDPU_CONFIG_H

#include "knowhere/config.h"
#include "faiss/vdpu/VdpuConfig.h"

namespace knowhere {

std::vector<size_t> parseVdpuCardIndices(const CFG_STRING& vdpu_card_index);

#define VDPU_CONFIG_FIELDS \
    CFG_BOOL vdpu_sw_reset; \
    CFG_STRING vdpu_card_index;

#define VDPU_CONFIG_DECLARE \
    KNOWHERE_CONFIG_DECLARE_FIELD(vdpu_sw_reset) \
        .description("Flag for software reset of VDPU") \
        .set_default(false) \
        .for_train(); \
    KNOWHERE_CONFIG_DECLARE_FIELD(vdpu_card_index) \
        .description("VDPU card indices to use") \
        .set_default("") \
        .for_train();

#define VDPU_GET_CONFIG_METHOD \
    faiss::vdpu::VdpuConfig getVdpuConfig() const { \
        faiss::vdpu::VdpuConfig config; \
        config.log_idset = false; \
        config.vdpu_sw_reset = vdpu_sw_reset.value(); \
        config.vdpu_min_idset_size = 32; \
        config.vdpu_card_index = parseVdpuCardIndices(vdpu_card_index); \
        return config; \
    }
    
} // namespace knowhere

#endif /* FAISS_VDPU_CONFIG_H */