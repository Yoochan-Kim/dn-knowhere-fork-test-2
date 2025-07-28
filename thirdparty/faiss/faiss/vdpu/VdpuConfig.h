#pragma once

#include <cstddef>
#include <vector>

namespace faiss {
namespace vdpu {

/**
 * @brief Hardware configuration settings for VDPU acceleration
 */
struct VdpuConfig {
    size_t vdpu_idset_limit = 15000;     /// Maximum limit for VDPU ID sets
    bool log_idset;                      /// Flag for logging ID sets
    bool vdpu_sw_reset;                  /// Flag for software reset of VDPU
    size_t vdpu_min_idset_size;          /// Minimum size for VDPU ID sets
    std::vector<size_t> vdpu_card_index; /// VDPU card indices to use

    size_t vdpu_max_thread =
            8; // NOTE: temporary value, half of VDPU Command Stream Count

    VdpuConfig()
            : log_idset(false),
              vdpu_sw_reset(false),
              vdpu_min_idset_size(0),
              vdpu_card_index({0}) {}

    bool check_vdpu_work_condition(size_t idset_size) const {
        return vdpu_min_idset_size <= idset_size &&
                idset_size <= vdpu_idset_limit;
    }
};

} // namespace vdpu
} // namespace faiss