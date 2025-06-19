/**
 * @file VdpuHNSW.cpp
 * @brief Implementation of VDPU-accelerated HNSW
 */

#include <faiss/FaissHook.h>
#include <faiss/IndexFlat.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/vdpu/impl/VdpuHNSW.h>
#include <vdpu_interface.h>

#include <algorithm>
#include <iostream>
#include <vector>

namespace faiss {
namespace vdpu {

// VdpuDistanceComputer implementation
VdpuDistanceComputer::VdpuDistanceComputer(
        const IndexHNSW* index,
        ::vdpu::IVDPU* vdpu)
        : index(index), vdpu(vdpu), query(nullptr) {
    if (index) {
        dimension_ = static_cast<size_t>(index->d);
    }
}

void VdpuDistanceComputer::set_query(const float* x) {
    query = x;
}

std::atomic<size_t> vdpu_on_running(0);
constexpr size_t vdpu_max_on_running = 8;

float VdpuDistanceComputer::operator()(idx_t i) {
    if (!vdpu || !index || i < 0 || !query) {
        return std::numeric_limits<float>::infinity();
    }

    std::vector<float> query_vec(query, query + dimension_);
    std::vector<size_t> indices = {static_cast<size_t>(i)};

    try {
        while (vdpu_on_running >= vdpu_max_on_running) {
            std::this_thread::sleep_for(std::chrono::microseconds(1));
        }
        vdpu_on_running.fetch_add(1);
        auto results = vdpu->calculate_distance(query_vec, indices);
        vdpu_on_running.fetch_sub(1);
        if (!results.empty()) {
            return results[0].second; // second is float distance
        } else {
            std::cout << "[Error] VDPU distance calculation failed: "
                      << "results is empty" << std::endl;
            return operator_fallback(i);
        }
    } catch (const std::exception& e) {
        std::cerr << "[Error] VDPU distance calculation failed: " << e.what()
                  << std::endl;
        vdpu_on_running.fetch_sub(1);
        return operator_fallback(i);
    }
}

float VdpuDistanceComputer::operator_fallback(idx_t i) {
    std::vector<float> vector_i(dimension_);
    index->storage->reconstruct(i, vector_i.data());
    return fvec_L2sqr(query, vector_i.data(), dimension_);
}

float VdpuDistanceComputer::symmetric_dis(idx_t i, idx_t j) {
    if (!vdpu || !index || i < 0 || j < 0 || !query) {
        return std::numeric_limits<float>::infinity();
    }

    std::vector<float> vector_i(dimension_);
    index->storage->reconstruct(i, vector_i.data());

    std::vector<size_t> indices = {static_cast<size_t>(j)};

    try {
        while (vdpu_on_running >= vdpu_max_on_running) {
            std::this_thread::sleep_for(std::chrono::microseconds(1));
        }
        vdpu_on_running.fetch_add(1);
        auto results = vdpu->calculate_distance(vector_i, indices);
        if (!results.empty()) {
            vdpu_on_running.fetch_sub(1);
            return results[0].second;
        } else {
            std::cout << "[Error] VDPU symmetric distance calculation failed: "
                      << "results is empty" << std::endl;
            return symmetric_dis_fallback(i, j);
        }
    } catch (const std::exception& e) {
        vdpu_on_running.fetch_sub(1);
        std::cerr << "[Error] VDPU symmetric distance calculation failed: "
                  << e.what() << std::endl;
        return symmetric_dis_fallback(i, j);
    }
}

float VdpuDistanceComputer::symmetric_dis_fallback(idx_t i, idx_t j) {
    std::vector<float> vector_i(dimension_);
    index->storage->reconstruct(i, vector_i.data());
    std::vector<float> vector_j(dimension_);
    index->storage->reconstruct(j, vector_j.data());
    return fvec_L2sqr(vector_i.data(), vector_j.data(), dimension_);
}

// VdpuHNSW implementation
void VdpuHNSW::init_vdpu_engine() {
    std::cout << "VdpuHNSW: init_vdpu_engine called" << std::endl;

    if (!config_) {
        std::cout
                << "VdpuHNSW: No config provided, skipping VDPU initialization"
                << std::endl;
        return;
    }

    try {
        // Check available FPGA cards
        std::vector<size_t> available_fpga =
                ::vdpu::IVDPU::list_available_fpga();
        if (available_fpga.empty()) {
            std::cerr << "[Warning] No VDPU cards available" << std::endl;
            return;
        }

        for (auto target_vdpu_index : config_->vdpu_card_index) {
            if (std::find(
                        available_fpga.begin(),
                        available_fpga.end(),
                        target_vdpu_index) == available_fpga.end()) {
                std::cerr << "[Warning] VDPU card " << target_vdpu_index
                          << " is not available." << std::endl;
                return;
            }
        }

        // Check dimension support
        if (dimension_ != 512 && dimension_ != 1024) {
            std::cerr
                    << "[Warning] VDPU only supports 512 and 1024 dimensions, "
                       "current dim: "
                    << dimension_ << std::endl;
            return;
        }

        // Check configuration
        if (!config_ ||
            !config_->check_vdpu_work_condition(
                    config_->vdpu_min_idset_size_)) {
            std::cerr << "[Warning] Invalid VDPU configuration: min_idset_size("
                      << (config_ ? config_->vdpu_min_idset_size_ : 0)
                      << ") is not valid" << std::endl;
            return;
        }

        // Initialize VDPU interface with auto-reset enabled
        if (config_ && !config_->vdpu_card_index.empty()) {
            // Use specified VDPU cards
            vdpu_ = &::vdpu::IVDPU::getInstance(
                    config_->vdpu_card_index, config_->vdpu_sw_reset);
        } else {
            // Use all available cards
            vdpu_ = &::vdpu::IVDPU::getInstance(config_->vdpu_sw_reset);
        }

        if (vdpu_) {
            vdpu_->setDimension(dimension_);
            std::cout << "[Info] VDPU initialized successfully with dimension "
                      << dimension_ << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "[Error] Failed to initialize VDPU: " << e.what()
                  << std::endl;
    }
}

bool VdpuHNSW::is_vdpu_available() const {
    return vdpu_ != nullptr;
}

DistanceComputer* VdpuHNSW::get_distance_computer(
        const IndexHNSW* storage) const {
    return new VdpuDistanceComputer(storage, vdpu_);
}

void VdpuHNSW::add_vectors_to_vdpu_mem(
        size_t n,
        const float* x,
        size_t start_idx) {
    if (!vdpu_ || !x) {
        return;
    }

    try {
        std::vector<std::vector<float>> vectors(n);

        for (size_t i = 0; i < n; i++) {
            vectors[i].assign(x + i * dimension_, x + (i + 1) * dimension_);
        }

        vdpu_->write_multiple_vectors(n, dimension_, vectors, start_idx);
    } catch (const std::exception& e) {
        std::cerr << "[Error] Failed to add vectors to VDPU memory: "
                  << e.what() << std::endl;
    }
}

} // namespace vdpu
} // namespace faiss