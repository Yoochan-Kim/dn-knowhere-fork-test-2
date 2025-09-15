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

namespace faiss::vdpu{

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

    VdpuIndex() : BaseIndex(), vdpu_config() {}

    template <typename... Args>
    explicit VdpuIndex(VdpuConfig config, Args&&... args)
            : BaseIndex(std::forward<Args>(args)...),
              vdpu_config(std::move(config)) {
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

    VdpuConfig vdpu_config;
    std::unique_ptr<VdpuDistanceComputer> vdpu_distance_computer{nullptr};
    std::unique_ptr<::vdpu::IVDPU, VdpuDeleter> vdpu_{nullptr};

    void init_vdpu_engine() {
        // Check available FPGA cards
        auto available_fpga = check_available_fpga_cards();
        if (available_fpga.empty()) {
            std::cout << "[DEBUG][Warning] No VDPU cards available\n";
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

        if (!is_vdpu_available()) {
            return;
        }

        // Check dimension support
        if (!is_dimension_supported()) {
            std::cout << "[DEBUG][Warning] VDPU only supports "
                    << get_supported_dimensions_string()
                    << " dimensions, current dim: " << this->d << "\n";
            vdpu_ = nullptr;
            return;
        }

        try {
            vdpu_->setDimension(this->d);
            vdpu_->setIsCosine(is_similarity_metric(this->metric_type));
        } catch (const std::system_error& e) {
            vdpu_ = nullptr;
            FAISS_THROW_MSG(std::string(e.what()));
        }
        
        std::cout << "[DEBUG] VDPU initialized successfully with dimension "
                  << this->d << " and is cosine: " << std::boolalpha
                  << is_similarity_metric(this->metric_type)
                  << std::noboolalpha << "\n";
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

    std::string get_supported_dimensions_string() const {
        std::string result;
        for (const auto& dim : vdpu_->getSupportedVectorDimensions()) {
            if (!result.empty()) result += ", ";
            result += std::to_string(dim);
        }
        return result;
    }

    bool is_dimension_supported() const {
        const auto supported_dims = vdpu_->getSupportedVectorDimensions();
        return std::find(supported_dims.begin(), supported_dims.end(), this->d) != supported_dims.end();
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
        static_assert(std::is_invocable_r_v<
            std::vector<std::pair<std::size_t, float>>,
            SearchFunction,
            const std::vector<float>&,
            const VdpuIndexParameters&,
            std::size_t
        >, "SearchFunction must have signature: std::vector<std::pair<std::size_t, float>>(const std::vector<float>&, const VdpuIndexParameters&, std::size_t)");
        std::vector<std::thread> search_threads;
        std::mutex result_write_mutex;


        std::size_t query_size_per_thread = num_queries / kMaxThread;

        for (std::size_t thread_idx = 0; thread_idx < kMaxThread; ++thread_idx) {
            std::size_t start_query_idx = thread_idx * query_size_per_thread;
            std::size_t end_query_idx = start_query_idx + query_size_per_thread;
            if (thread_idx == kMaxThread - 1) {
                end_query_idx = num_queries;
            }

            search_threads.emplace_back([this, &query_vectors, &search_function, &params, &result_write_mutex, &distances_ptr, &labels_ptr, start_query_idx, end_query_idx]() {
                for (std::size_t query_idx = start_query_idx; query_idx < end_query_idx; ++query_idx) {
                    std::vector<float> query_vector(
                            query_vectors + query_idx * this->d,
                            query_vectors + (query_idx + 1) * this->d);
                    auto result = search_function(query_vector, params, query_idx);
                    {
                        std::lock_guard lock(result_write_mutex);
                        for (std::size_t result_idx = 0; result_idx < result.size(); ++result_idx) {
                            distances_ptr[query_idx * params.k + result_idx] = result[result_idx].second;
                            
                            // Note(yoochan.kim): Implicit conversion from size_t to idx_t occurs here.
                            // VDPU returns size_t type IDs (labels), but faiss requires idx_t (int64_t) as label type.
                            // This conversion is currently unavoidable but requires discussion for future alignment.
                            labels_ptr[query_idx * params.k + result_idx] = result[result_idx].first;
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

} // namespace faiss::vdpu