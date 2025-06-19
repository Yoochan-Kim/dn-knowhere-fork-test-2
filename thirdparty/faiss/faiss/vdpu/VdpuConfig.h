#pragma once

#include <cstddef>
#include <vector>

namespace faiss {
namespace vdpu {

/**
 * @brief Hardware configuration settings for VDPU acceleration
 */
struct VdpuConfig {
    const size_t vdpu_idset_limit_ = 15000; /// Maximum limit for VDPU ID sets
    bool log_idset;                         /// Flag for logging ID sets
    bool vdpu_sw_reset;                     /// Flag for software reset of VDPU
    size_t vdpu_min_idset_size_;            /// Minimum size for VDPU ID sets
    std::vector<size_t> vdpu_card_index;    /// VDPU card indices to use

    VdpuConfig()
            : log_idset(false),
              vdpu_sw_reset(false),
              vdpu_min_idset_size_(0),
              vdpu_card_index({0}) {}

    bool check_vdpu_work_condition(size_t idset_size) const {
        return vdpu_min_idset_size_ <= idset_size &&
                idset_size <= vdpu_idset_limit_;
    }
};

} // namespace vdpu
} // namespace faiss