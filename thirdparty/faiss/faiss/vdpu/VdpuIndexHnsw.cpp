#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/vdpu/VdpuIndexHnsw.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <vdpu_interface.h>

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace faiss {

/**************************************************************
 * Implementation of VdpuIndexHNSW
 **************************************************************/

VdpuIndexHNSW::VdpuIndexHNSW(
        int d,
        int M,
        MetricType metric,
        vdpu::VdpuConfig config)
        : IndexHNSW(new IndexFlat(d, metric), M),
          vdpu_config(config) {
    own_fields = true; // We own the storage
    init_vdpu_engine();
}

VdpuIndexHNSW::~VdpuIndexHNSW() {
    if (vdpu_) {
        vdpu_->destroyInstance();
    }
}

void VdpuIndexHNSW::init_vdpu_engine() {
    // Check available FPGA cards
    std::vector<size_t> available_fpga;
    try {
        available_fpga = ::vdpu::IVDPU::list_available_fpga();
    } catch (const std::exception& e) {
        std::cout << "[DEBUG][Warning] Failed to list available FPGA cards: "
                  << e.what() << "\n";
        vdpu_ = nullptr;
        return;
    }

    if (available_fpga.empty()) {
        std::cout << "[DEBUG][Warning] No VDPU cards available\n";
        return;
    }

    for (auto target_vdpu_index : vdpu_config.vdpu_card_index) {
        if (std::find(
                    available_fpga.begin(),
                    available_fpga.end(),
                    target_vdpu_index) == available_fpga.end()) {
            std::cout << "[DEBUG][Warning] VDPU card " << target_vdpu_index
                      << " is not available.\n";
            return;
        }
    }

    // Check dimension support
    if (storage->d != 512 && storage->d != 1024) {
        std::cout
                << "[DEBUG][Warning] VDPU only supports 512 and 1024 dimensions, current dim: "
                << storage->d << "\n";
        return;
    }

    // Check configuration validity
    if (!vdpu_config.check_vdpu_work_condition(
                vdpu_config.vdpu_min_idset_size)) {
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
            vdpu_->setDimension(storage->d);
            std::cout << "[DEBUG] VDPU initialized successfully with dimension "
                      << storage->d << "\n";
        } catch (const std::exception& e) {
            std::cout << "[DEBUG][Warning] Failed to set VDPU dimension: "
                      << e.what() << "\n";
            vdpu_ = nullptr;
        }
    }
}

void VdpuIndexHNSW::add_vectors_to_vdpu_mem(
        size_t n,
        const float* x,
        size_t start_idx) {
    if (!vdpu_ || !x) {
        return;
    }

    try {
        std::vector<std::vector<float>> vectors(n);
        for (size_t i = 0; i < n; i++) {
            vectors[i].assign(x + i * storage->d , x + (i + 1) * storage->d);
        }
        vdpu_->write_multiple_vectors(n, storage->d, vectors, start_idx);
    } catch (const std::exception& e) {
        FAISS_THROW_MSG(
                "Failed to add vectors to VDPU memory: " +
                std::string(e.what()));
    }
}

bool VdpuIndexHNSW::is_vdpu_available() const {
    return vdpu_ != nullptr;
}

DistanceComputer* VdpuIndexHNSW::get_distance_computer() const {
    return new vdpu::VdpuDistanceComputer(this, vdpu_);
}

void VdpuIndexHNSW::add(idx_t n, const float* x) {
    // Add vectors to VDPU memory if available
    if (is_vdpu_available()) {
        add_vectors_to_vdpu_mem(n, x, ntotal);
    }

    // Use parent's add method for HNSW structure
    // Need to implement this for VDPU-accelerated add
    IndexHNSW::add(n, x);
}

void VdpuIndexHNSW::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    if (!is_vdpu_available()) {
        // Fallback to parent implementation
        IndexHNSW::search(n, x, k, distances, labels, params);
        return;
    }

    // VDPU-accelerated search
    // Need to implement this for VDPU-accelerated search
    std::cout << "[DEBUG] Using VDPU-accelerated search\n";
    IndexHNSW::search(n, x, k, distances, labels, params);
}

void VdpuIndexHNSW::reset() {
    IndexHNSW::reset();

    // Reset VDPU state if needed
}

} // namespace faiss