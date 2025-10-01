#pragma once

#include <cstddef>
#include <vector>

namespace faiss::vdpu {

/**
 * @brief Hardware configuration settings for VDPU acceleration
 */
struct VdpuConfig {
    size_t vdpu_idset_limit{15000};     /// Maximum limit for VDPU ID sets
    bool log_idset{false};              /// Flag for logging ID sets
    bool vdpu_sw_reset{false};          /// Flag for software reset of VDPU
    size_t vdpu_min_idset_size{32};      /// Minimum size for VDPU ID sets
    std::vector<size_t> vdpu_card_index; /// VDPU card indices to use

    size_t vdpu_max_thread =
            8; // NOTE: temporary value, half of VDPU Command Stream Count

    VdpuConfig() = default;

    bool check_vdpu_work_condition(size_t idset_size) const {
        return vdpu_min_idset_size <= idset_size &&
                idset_size <= vdpu_idset_limit;
    }
};

} // namespace faiss::vdpu