/**
 * @file VdpuHNSW.cpp
 * @brief Implementation of VDPU-accelerated HNSW
 */

#include <faiss/FaissHook.h>
#include <faiss/utils/distances.h>
#include <faiss/vdpu/impl/VdpuHNSW.h>
#include <vdpu_interface.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <limits>
#include <vector>

namespace faiss {
namespace vdpu {

// VdpuDistanceComputer implementation
VdpuDistanceComputer::VdpuDistanceComputer(
        const IndexHNSW* index,
        ::vdpu::IVDPU* vdpu)
        : index(index), vdpu(vdpu), query(nullptr) {
    query_buffer_.resize(index->d);
    vector_buffer_.resize(index->d);
}

void VdpuDistanceComputer::set_query(const float* x) {
    query = x;
}

template <typename FallbackFunc>
float VdpuDistanceComputer::calculate_vdpu_distance(
        const std::vector<float>& query_vec,
        const std::vector<size_t>& indices,
        FallbackFunc fallback_func) {
    try {
        auto results = vdpu->calculate_distance(query_vec, indices);
        if (!results.empty()) {
            return results[0].second; // second is float distance
        } else {
            std::cout
                    << "[DEBUG][Warning] VDPU distance calculation returned empty results, "
                    << "falling back to CPU calculation" << std::endl;
            return fallback_func();
        }
    } catch (const std::exception& e) {
        std::cout << "[DEBUG][Warning] VDPU distance calculation failed: "
                  << e.what() << ", falling back to CPU calculation"
                  << std::endl;
        return fallback_func();
    }
}

float VdpuDistanceComputer::operator()(idx_t i) {
    if (!vdpu || !index || i < 0 || !query) {
        return std::numeric_limits<float>::infinity();
    }

    query_buffer_.assign(query, query + index->d);

    return calculate_vdpu_distance(
            query_buffer_,
            std::vector<size_t>{static_cast<size_t>(i)},
            [this, i]() { return operator_fallback(i); });
}

float VdpuDistanceComputer::operator_fallback(idx_t i) {
    std::vector<float> vector_i(index->d);
    index->storage->reconstruct(i, vector_i.data());
    return fvec_L2sqr(query, vector_i.data(), index->d);
}

float VdpuDistanceComputer::symmetric_dis(idx_t i, idx_t j) {
    if (!vdpu || !index || i < 0 || j < 0) {
        return std::numeric_limits<float>::infinity();
    }

    vector_buffer_.resize(index->d);
    index->storage->reconstruct(i, vector_buffer_.data());

    return calculate_vdpu_distance(
            vector_buffer_,
            std::vector<size_t>{static_cast<size_t>(j)},
            [this, i, j]() { return symmetric_dis_fallback(i, j); });
}

float VdpuDistanceComputer::symmetric_dis_fallback(idx_t i, idx_t j) {
    std::vector<float> vector_i(index->d);
    index->storage->reconstruct(i, vector_i.data());
    std::vector<float> vector_j(index->d);
    index->storage->reconstruct(j, vector_j.data());
    return fvec_L2sqr(vector_i.data(), vector_j.data(), index->d);
}

std::vector<std::pair<size_t, float>> VdpuDistanceComputer::
        calculate_distance_fallback(
                const std::vector<float>& query_vec,
                const std::vector<size_t>& indices) {
    std::vector<std::pair<size_t, float>> results;
    for (size_t i = 0; i < indices.size(); ++i) {
        std::vector<float> vector_i(index->d);
        index->storage->reconstruct(indices[i], vector_i.data());
        results.push_back(std::make_pair(
                indices[i],
                fvec_L2sqr(query_vec.data(), vector_i.data(), index->d)));
    }
    return results;
}

std::vector<std::pair<size_t, float>> VdpuDistanceComputer::calculate_distance(
        const std::vector<float>& query_vec,
        const std::vector<size_t>& indices) {
    std::vector<std::pair<size_t, float>> results;
    try {
        results = vdpu->calculate_distance(query_vec, indices);
        if (!results.empty()) {
            return results;
        } else {
            std::cout
                    << "[DEBUG][Warning] VDPU distance calculation returned empty results, "
                    << "falling back to CPU calculation" << std::endl;
            return calculate_distance_fallback(query_vec, indices);
        }
    } catch (const std::exception& e) {
        std::cout << "[DEBUG][Warning] VDPU distance calculation failed: "
                  << e.what() << ", falling back to CPU calculation"
                  << std::endl;
        return calculate_distance_fallback(query_vec, indices);
    }
}

std::vector<std::pair<size_t, float>> VdpuDistanceComputer::calculate_distance(
        const std::vector<size_t>& indices) {
    return calculate_distance(query_buffer_, indices);
}

// VdpuHNSW implementation
void VdpuHNSW::init_vdpu_engine() {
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
                    << "[DEBUG][Warning] VDPU only supports 512 and 1024 dimensions, "
                    << "current dim: " << dimension_ << std::endl;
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

        // Initialize VDPU interface with auto-reset enabled
        if (!vdpu_config_->vdpu_card_index.empty()) {
            // Use specified VDPU cards
            vdpu_ = &::vdpu::IVDPU::getInstance(
                    vdpu_config_->vdpu_card_index, vdpu_config_->vdpu_sw_reset);
        } else {
            // Use all available cards
            vdpu_ = &::vdpu::IVDPU::getInstance(vdpu_config_->vdpu_sw_reset);
        }

        if (vdpu_) {
            vdpu_->setDimension(dimension_);
            std::cout << "[DEBUG] VDPU initialized successfully with dimension "
                      << dimension_ << std::endl;
        }
    } catch (const std::exception& e) {
        FAISS_THROW_MSG("Failed to initialize VDPU: " + std::string(e.what()));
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
        FAISS_THROW_MSG(
                "Failed to add vectors to VDPU memory: " +
                std::string(e.what()));
    }
}

void VdpuHNSW::add_with_locks(
        DistanceComputer& ptdis,
        int pt_level,
        int pt_id,
        std::vector<omp_lock_t>& locks,
        VisitedTable& vt,
        bool keep_max_size_level0) {
    //  greedy search on upper levels

    storage_idx_t nearest;
#pragma omp critical
    {
        nearest = entry_point;

        if (nearest == -1) {
            max_level = pt_level;
            entry_point = pt_id;
        }
    }

    if (nearest < 0) {
        return;
    }

    omp_set_lock(&locks[pt_id]);

    int level = max_level; // level at which we start adding neighbors
    float d_nearest = ptdis(nearest);

    for (; level > pt_level; level--) {
        greedy_update_nearest(*this, ptdis, level, nearest, d_nearest);
    }

    for (; level >= 0; level--) {
        add_links_starting_from(
                ptdis,
                pt_id,
                nearest,
                d_nearest,
                level,
                locks.data(),
                vt,
                keep_max_size_level0);
    }

    omp_unset_lock(&locks[pt_id]);

    if (pt_level > max_level) {
        max_level = pt_level;
        entry_point = pt_id;
    }
}

} // namespace vdpu
} // namespace faiss