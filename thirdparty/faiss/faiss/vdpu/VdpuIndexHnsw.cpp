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
        const vdpu::VdpuConfig& config)
        : IndexHNSW(new IndexFlat(d, metric), M),
          vdpu_config_(&config),
          index_hnsw_(nullptr),
          owns_index_hnsw_(false),
          dimension_(d),
          metric_type_(metric) {
    own_fields = true; // We own the storage
    init_vdpu_engine();
}

VdpuIndexHNSW::VdpuIndexHNSW(
        IndexHNSW* index_hnsw,
        const vdpu::VdpuConfig& config)
        : IndexHNSW(
                  index_hnsw->storage,
                  index_hnsw->hnsw.cum_nneighbor_per_level.size() > 1
                          ? index_hnsw->hnsw.cum_nneighbor_per_level[1]
                          : 32),
          vdpu_config_(&config),
          index_hnsw_(index_hnsw),
          owns_index_hnsw_(true),
          dimension_(index_hnsw->d),
          metric_type_(index_hnsw->metric_type) {
    own_fields = false; // We don't own the storage

    // Copy HNSW state from the existing index
    hnsw = index_hnsw->hnsw;
    ntotal = index_hnsw->ntotal;

    init_vdpu_engine();
}

VdpuIndexHNSW::~VdpuIndexHNSW() {
    if (owns_index_hnsw_ && index_hnsw_) {
        delete index_hnsw_;
        index_hnsw_ = nullptr;
    }
}

void VdpuIndexHNSW::init_vdpu_engine() {
    try {
        // Check available FPGA cards
        std::vector<size_t> available_fpga =
                ::vdpu::IVDPU::list_available_fpga();
        if (available_fpga.empty()) {
            std::cout << "[DEBUG][Warning] No VDPU cards available"
                      << std::endl;
            return;
        }

        for (auto target_vdpu_index : vdpu_config_->vdpu_card_index) {
            if (std::find(
                        available_fpga.begin(),
                        available_fpga.end(),
                        target_vdpu_index) == available_fpga.end()) {
                std::cout << "[DEBUG][Warning] VDPU card " << target_vdpu_index
                          << " is not available." << std::endl;
                return;
            }
        }

        // Check dimension support
        if (dimension_ != 512 && dimension_ != 1024) {
            std::cout
                    << "[DEBUG][Warning] VDPU only supports 512 and 1024 dimensions, current dim: "
                    << dimension_ << std::endl;
            return;
        }

        // Check configuration validity
        if (!vdpu_config_->check_vdpu_work_condition(
                    vdpu_config_->vdpu_min_idset_size_)) {
            std::cout
                    << "[DEBUG][Warning] Invalid VDPU configuration: min_idset_size("
                    << vdpu_config_->vdpu_min_idset_size_ << ") is not valid"
                    << std::endl;
            return;
        }

        // Initialize VDPU interface
        if (!vdpu_config_->vdpu_card_index.empty()) {
            vdpu_ = &::vdpu::IVDPU::getInstance(
                    vdpu_config_->vdpu_card_index, vdpu_config_->vdpu_sw_reset);
        } else {
            vdpu_ = &::vdpu::IVDPU::getInstance(vdpu_config_->vdpu_sw_reset);
        }

        if (vdpu_) {
            vdpu_->setDimension(dimension_);
            std::cout << "[DEBUG] VDPU initialized successfully with dimension "
                      << dimension_ << std::endl;
        }
    } catch (const std::exception& e) {
        std::cout << "[DEBUG][Warning] Failed to initialize VDPU: " << e.what()
                  << std::endl;
        vdpu_ = nullptr;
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
            vectors[i].assign(x + i * dimension_, x + (i + 1) * dimension_);
        }
        vdpu_->write_multiple_vectors(n, dimension_, vectors, start_idx);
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
    std::cout << "[DEBUG] Using VDPU-accelerated search" << std::endl;
    IndexHNSW::search(n, x, k, distances, labels, params);
}

void VdpuIndexHNSW::reset() {
    IndexHNSW::reset();

    // Reset VDPU state if needed
}

} // namespace faiss