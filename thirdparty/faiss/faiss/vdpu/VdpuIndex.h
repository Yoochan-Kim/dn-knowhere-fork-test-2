#pragma once

#include <faiss/Index.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <vdpu_interface.h>

#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <vector>

namespace faiss {
namespace vdpu {

struct VdpuIndexParameters {
    IDSelector* sel = nullptr;
    size_t k = 1;
    struct Hnsw {
        bool use_all_candidates_for_search = true;
        bool use_minimum_index_of_neighbors = false;
        size_t minimum_count = 1000;
        std::size_t ef_search = 200;
        bool check_relative_distance = false;
        float k_alpha = 0.0f;
    } hnsw;
};

struct VdpuDeleter {
    void operator()(::vdpu::IVDPU* vdpu) const {
        if (vdpu) {
            vdpu->destroyInstance();
        }
    }
};

template <typename BaseIndex>
class VdpuIndex : public BaseIndex {
   public:
    static constexpr std::size_t kMaxThread = 4;

    VdpuIndex() : BaseIndex(), vdpu_config(), vdpu_(nullptr) {}

    template <typename... Args>
    explicit VdpuIndex(vdpu::VdpuConfig config, Args&&... args)
            : BaseIndex(std::forward<Args>(args)...),
              vdpu_config(config),
              vdpu_(nullptr) {
        init_vdpu();
    }

    // Initialize VDPU engine and distance computer
    // This method is separated from the constructor because in deserialization,
    // constructor with no arguments is called first, and then init_vdpu() is
    // called to set up the VDPU engine.
    bool init_vdpu() {
        FAISS_THROW_IF_MSG(is_vdpu_available(), "VDPU already initialized");
        init_vdpu_engine();
        vdpu_distance_computer =
                std::make_unique<VdpuDistanceComputer>(this, vdpu_.get());
        return is_vdpu_available();
    }

    bool is_vdpu_available() const {
        return vdpu_ != nullptr;
    }

    void add_vectors_to_vdpu_mem(size_t n, const float* x, size_t start_idx) {
        if (!vdpu_ || !x) {
            FAISS_THROW_MSG("VDPU or x is not initialized");
        }

        try {
            std::vector<std::vector<float>> vectors(n);
            for (size_t i = 0; i < n; ++i) {
                vectors[i].assign(x + i * this->d, x + (i + 1) * this->d);
            }
            vdpu_->write_multiple_vectors(n, this->d, vectors, start_idx);
        } catch (const std::exception& e) {
            FAISS_THROW_MSG(
                    "Failed to add vectors to VDPU memory: " +
                    std::string(e.what()));
        }
    }

    vdpu::VdpuConfig vdpu_config;
    std::unique_ptr<VdpuDistanceComputer> vdpu_distance_computer{nullptr};
    std::unique_ptr<::vdpu::IVDPU, VdpuDeleter> vdpu_{nullptr};

    void init_vdpu_engine() {
        // Check available FPGA cards
        auto available_fpga = check_available_fpga_cards();
        if (available_fpga.empty()) {
            std::cout << "[DEBUG][Warning] No VDPU cards available\n";
            return;
        }

        // Check dimension support
        if (!is_dimension_supported()) {
            std::cout << "[DEBUG][Warning] VDPU only supports " 
                    << get_supported_dimensions_string() 
                    << " dimensions, current dim: " << this->d << "\n";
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
                vdpu_.reset(&::vdpu::IVDPU::getInstance(
                        vdpu_config.vdpu_card_index, vdpu_config.vdpu_sw_reset));
            } else {
                vdpu_.reset(&::vdpu::IVDPU::getInstance(vdpu_config.vdpu_sw_reset));
            }
        } catch (const std::exception& e) {
            vdpu_ = nullptr;
            FAISS_THROW_MSG(
                    "Failed to get VDPU instance: " + std::string(e.what()));
        }

        if (vdpu_) {
            try {
                vdpu_->setDimension(this->d);
                vdpu_->setIsCosine(is_similarity_metric(this->metric_type));
                std::cout
                        << "[DEBUG] VDPU initialized successfully with dimension "
                        << this->d << " and is cosine: " << std::boolalpha
                        << is_similarity_metric(this->metric_type)
                        << std::noboolalpha << "\n";
            } catch (const std::exception& e) {
                vdpu_ = nullptr;
                FAISS_THROW_MSG(
                        "Failed to set VDPU dimension: " +
                        std::string(e.what()));
            }
        }
    }

    std::vector<size_t> check_available_fpga_cards() {
        std::vector<size_t> available_fpga;
        try {
            available_fpga = ::vdpu::IVDPU::list_available_fpga();
        } catch (const std::exception& e) {
            vdpu_ = nullptr;
            FAISS_THROW_MSG(
                    "Failed to list available FPGA cards: " +
                    std::string(e.what()));
        }

        for (auto target_vdpu_index : vdpu_config.vdpu_card_index) {
            if (std::find(
                        available_fpga.begin(),
                        available_fpga.end(),
                        target_vdpu_index) == available_fpga.end()) {
                FAISS_THROW_MSG(
                        "VDPU card " + std::to_string(target_vdpu_index) +
                        " is not available.");
            }
        }

        return available_fpga;
    }

    
    // TODO(yoochan.kim): Modify this when the VDPU interface is updated to support engine-specific kSupportedVectorDimSize
    std::string get_supported_dimensions_string() const {
        std::string result;
        for (const auto& dim : F210Config::kSupportedVectorDimSize) {
            if (!result.empty()) result += ", ";
            result += std::to_string(dim);
        }
        return result;
    }

    // TODO(yoochan.kim): Modify this when the VDPU interface is updated to support engine-specific kSupportedVectorDimSize
    bool is_dimension_supported() const {
        return std::find(
                       F210Config::kSupportedVectorDimSize.begin(),
                       F210Config::kSupportedVectorDimSize.end(),
                       this->d) != F210Config::kSupportedVectorDimSize.end();
    }

    bool is_config_valid() const {
        return vdpu_config.check_vdpu_work_condition(
                vdpu_config.vdpu_min_idset_size);
    }

    template<typename SearchFunction>
    void search_thread_dispatcher(
            idx_t num_queries,
            const float* query_vectors,
            float* distances_ptr,
            idx_t* labels_ptr,
            const VdpuIndexParameters& params,
            SearchFunction search_function) const {
        std::vector<std::thread> search_threads;
        std::mutex result_write_mutex;


        std::size_t query_size_per_thread = num_queries / kMaxThread;

        for (std::size_t i = 0; i < kMaxThread; ++i) {
            std::size_t start_idx = i * query_size_per_thread;
            std::size_t end_idx = start_idx + query_size_per_thread;
            if (i == kMaxThread - 1) {
                end_idx = num_queries;
            }

            search_threads.emplace_back([this, &query_vectors, &search_function, &params, &result_write_mutex, &distances_ptr, &labels_ptr, start_idx, end_idx]() {
                for (std::size_t j = start_idx; j < end_idx; ++j) {
                    std::vector<float> query_vector(
                            query_vectors + j * this->d,
                            query_vectors + (j + 1) * this->d);
                    auto result = search_function(query_vector, params);
                    {
                        std::lock_guard lock(result_write_mutex);
                        for (std::size_t k = 0; k < result.size(); ++k) {
                            distances_ptr[j * params.k + k] = result[k].first;
                            labels_ptr[j * params.k + k] = result[k].second;
                        }
                    }
                }
            });
        }

        // wait for all threads to finish
        for (auto& thread : search_threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }
}; // VdpuIndex
} // namespace vdpu
} // namespace faiss