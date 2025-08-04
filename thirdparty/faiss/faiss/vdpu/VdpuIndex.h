#pragma once

#include <faiss/Index.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <vdpu_interface.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <vector>

namespace faiss {
namespace vdpu {

template <typename BaseIndex>
class VdpuIndex : public BaseIndex {
   public:
    VdpuIndex() : BaseIndex(), vdpu_config(), vdpu_(nullptr) {}

    template <typename... Args>
    VdpuIndex(vdpu::VdpuConfig config, Args&&... args)
            : BaseIndex(std::forward<Args>(args)...),
              vdpu_config(config),
              vdpu_(nullptr) {
        init_vdpu();
    }

    virtual ~VdpuIndex() {
        if (vdpu_) {
            vdpu_->destroyInstance();
        }
    }

    // Initialize VDPU engine and distance computer
    // This method is separated from the constructor because in deserialization,
    // constructor with no arguments is called first, and then init_vdpu() is
    // called to set up the VDPU engine.
    bool init_vdpu() {
        if (is_vdpu_available()) {
            std::cout << "[DEBUG][Warning] VDPU already initialized\n";
            return false;
        }

        init_vdpu_engine();
        if (is_vdpu_available()) {
            vdpu_distance_computer =
                    std::make_unique<VdpuDistanceComputer>(this, vdpu_);
        }
        return is_vdpu_available();
    }

    bool is_vdpu_available() const {
        return vdpu_ != nullptr;
    }

    void add_vectors_to_vdpu_mem(size_t n, const float* x, size_t start_idx) {
        if (!vdpu_ || !x) {
            return;
        }

        try {
            std::vector<std::vector<float>> vectors(n);
            for (size_t i = 0; i < n; i++) {
                vectors[i].assign(x + i * this->d, x + (i + 1) * this->d);
            }
            vdpu_->write_multiple_vectors(n, this->d, vectors, start_idx);
        } catch (const std::exception& e) {
            FAISS_THROW_MSG(
                    "Failed to add vectors to VDPU memory: " +
                    std::string(e.what()));
        }
    }

    VdpuDistanceComputer* get_vdpu_distance_computer() const {
        if (vdpu_distance_computer) {
            return new VdpuDistanceComputer(this, vdpu_);
        }
        return nullptr;
    }

    ::vdpu::IVDPU* get_vdpu_interface() const {
        return vdpu_;
    }

    const vdpu::VdpuConfig& get_vdpu_config() const {
        return vdpu_config;
    }

   public:
    vdpu::VdpuConfig vdpu_config;
    std::unique_ptr<VdpuDistanceComputer> vdpu_distance_computer{nullptr};

   protected:
    ::vdpu::IVDPU* vdpu_{nullptr};

    void init_vdpu_engine() {
        // Check available FPGA cards
        auto available_fpga = check_available_fpga_cards();
        if (available_fpga.empty()) {
            std::cout << "[DEBUG][Warning] No VDPU cards available\n";
            return;
        }

        // Check dimension support
        if (!is_dimension_supported()) {
            std::cout
                    << "[DEBUG][Warning] VDPU only supports 512 and 1024 dimensions, current dim: "
                    << this->d << "\n";
            return;
        }

        // Check configuration validity
        if (!is_config_valid()) {
            std::cout
                    << "[DEBUG][Warning] Invalid VDPU configuration: min_idset_size("
                    << vdpu_config.vdpu_min_idset_size << ") is not valid"
                    << "\n";
            return;
        }

        // Initialize VDPU interface
        try {
            if (!vdpu_config.vdpu_card_index.empty()) {
                vdpu_ = &::vdpu::IVDPU::getInstance(
                        vdpu_config.vdpu_card_index, vdpu_config.vdpu_sw_reset);
            } else {
                vdpu_ = &::vdpu::IVDPU::getInstance(vdpu_config.vdpu_sw_reset);
            }
        } catch (const std::exception& e) {
            std::cout << "[DEBUG][Warning] Failed to get VDPU instance: "
                      << e.what() << "\n";
            vdpu_ = nullptr;
            return;
        }

        if (vdpu_) {
            try {
                vdpu_->setDimension(this->d);
                vdpu_->setIsCosine(is_similarity_metric(this->metric_type));
                std::cout << "[DEBUG] VDPU initialized successfully with dimension "
                      << this->d << " and is cosine: " << std::boolalpha << is_similarity_metric(this->metric_type) << std::noboolalpha << "\n";
            } catch (const std::exception& e) {
                std::cout << "[DEBUG][Warning] Failed to set VDPU dimension: "
                          << e.what() << "\n";
                vdpu_ = nullptr;
            }
        }
    }

    std::vector<size_t> check_available_fpga_cards() {
        std::vector<size_t> available_fpga;
        try {
            available_fpga = ::vdpu::IVDPU::list_available_fpga();
        } catch (const std::exception& e) {
            std::cout
                    << "[DEBUG][Warning] Failed to list available FPGA cards: "
                    << e.what() << "\n";
            return {};
        }

        // Check if configured card indices are available
        for (auto target_vdpu_index : vdpu_config.vdpu_card_index) {
            if (std::find(
                        available_fpga.begin(),
                        available_fpga.end(),
                        target_vdpu_index) == available_fpga.end()) {
                std::cout << "[DEBUG][Warning] VDPU card " << target_vdpu_index
                          << " is not available.\n";
                return {};
            }
        }

        return available_fpga;
    }

    bool is_dimension_supported() const {
        return this->d == 512 || this->d == 1024;
    }

    bool is_config_valid() const {
        return vdpu_config.check_vdpu_work_condition(
                vdpu_config.vdpu_min_idset_size);
    }
};

} // namespace vdpu
} // namespace faiss