#pragma once

#include <cstddef>
#include <vector>

namespace faiss::vdpu {

/**
 * @brief Hardware configuration settings for VDPU acceleration
 */
struct VdpuConfig {
    bool vdpu_sw_reset{false};          /// Flag for software reset of VDPU
    size_t vdpu_min_idset_size{32};      /// Minimum size for VDPU ID sets
    std::vector<size_t> vdpu_card_index; /// VDPU card indices to use

    VdpuConfig() = default;
};

} // namespace faiss::vdpu