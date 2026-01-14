#pragma once

#include <faiss/Index.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <rt_utils/parallelism_profiler.h>
#include <faiss/vdpu/VdpuThreadPoolManager.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <vdpu_interface.h>
#include <rt_utils/types.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <optional>
#include <vector>
#include <variant>

#include "rt_utils/thread_pool.h"

namespace faiss::vdpu{

using idx_t = rt_utils::idx_t;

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
    };
    Hnsw hnsw;
};

struct VdpuDeleter {
    void operator()(::vdpu::IVDPU* vdpu) const {
        if (vdpu) {
            vdpu->destroyInstance();
        }
    }
};

inline constexpr std::nullopt_t AUTO_CAPACITY = std::nullopt;
using VdpuCapacity = std::optional<size_t>;

template <typename BaseIndex>
class VdpuIndex : public BaseIndex {
   public:
    template<typename OtherBaseIndex>
    friend class VdpuIndex;

    VdpuIndex() : BaseIndex() {}

    template <typename... Args>
    explicit VdpuIndex(size_t vdpu_offset_start, VdpuCapacity capacity, VdpuConfig config, Args&&... args)
            : BaseIndex(std::forward<Args>(args)...),
              vdpu_config_(std::move(config)),
              vdpu_offset_(vdpu_offset_start),
              vdpu_max_capacity_(capacity) {
        init_vdpu();
    }

    template <typename... Args>
    explicit VdpuIndex(size_t vdpu_offset_start, VdpuCapacity capacity, VdpuConfig config, std::weak_ptr<::vdpu::IVDPU> vdpu, Args&&... args)
            : BaseIndex(std::forward<Args>(args)...),
              vdpu_config_(std::move(config)),
              is_vdpu_owner_(false),
              vdpu_offset_(vdpu_offset_start),
              vdpu_max_capacity_(capacity),
              vdpu_(vdpu) {
        init_vdpu();
    }

    template <typename... Args>
    explicit VdpuIndex(VdpuConfig config, Args&&... args)
            : BaseIndex(std::forward<Args>(args)...),
              vdpu_config_(std::move(config)) {
        init_vdpu();
    }

    // Initialize VDPU engine and distance computer
    // This method is separated from the constructor because in deserialization,
    // constructor with no arguments is called first, and then init_vdpu() is
    // called to set up the VDPU engine.
    bool init_vdpu() {
        FAISS_THROW_IF_MSG(is_vdpu_initialized_, "VDPU already initialized");

        if (is_vdpu_owner_) {
            FAISS_THROW_IF_MSG(is_vdpu_available() , "VDPU is already available");
            init_vdpu_engine();
        } else {
            FAISS_THROW_IF_MSG(!is_vdpu_available(), "VDPU is not available");
            load_vdpu_constraints();
        }

        FAISS_THROW_IF_MSG(!is_vdpu_available(), "VDPU is not available");

        // Note(yoochan.kim): For deserialization or constructors without explicit capacity,
        // set default capacity based on constraints, accounting for offset
        if (!vdpu_max_capacity_.has_value()) {
            size_t max_vectors = get_max_vectors();
            if (vdpu_offset_ >= max_vectors) {
                FAISS_THROW_MSG(get_offset_error_message());
            }
            vdpu_max_capacity_ = max_vectors - vdpu_offset_;
        }

        // Validate capacity after constraints are loaded
        if (!is_valid_capacity()) {
            FAISS_THROW_MSG(get_capacity_error_message());
        }

        vdpu_distance_computer =
                std::make_unique<VdpuDistanceComputer>(this, get_vdpu_ptr(), vdpu_config_.vdpu_min_idset_size,  is_similarity_metric(this->metric_type), vdpu_offset_);

        search_pool_ = VdpuThreadPoolManager::get_vdpu_thread_pool(get_vdpu_ptr(), max_threads_);
        is_vdpu_initialized_ = true;
        return true;
    }

    bool configure_vdpu_before_init(
            VdpuConfig config,
            bool is_owner,
            size_t vdpu_offset_start = 0,
            VdpuCapacity vdpu_max_capacity = AUTO_CAPACITY,
            std::weak_ptr<::vdpu::IVDPU> shared_vdpu = {}) {
        FAISS_THROW_IF_MSG(is_vdpu_initialized_, "Cannot configure after VDPU is initialized");

        vdpu_config_ = std::move(config);
        is_vdpu_owner_ = is_owner;
        vdpu_offset_ = vdpu_offset_start;
        vdpu_max_capacity_ = vdpu_max_capacity;

        if (!is_owner) {
            vdpu_ = shared_vdpu;
        }

        return true;
    }

    bool is_vdpu_available() const {
        return get_vdpu_ptr() != nullptr;
    }

    void add_vectors_to_vdpu_mem(const std::size_t n, const float* x, const std::optional<std::size_t> start_idx = std::nullopt) {
        FAISS_THROW_IF_MSG(!get_vdpu_ptr() || !x, "VDPU or x is not initialized");

        const std::size_t actual_start_idx = start_idx.value_or(this->ntotal);
        FAISS_THROW_IF_MSG(!is_vdpu_capacity_available(n, actual_start_idx), "VDPU capacity exceeded");

        const std::size_t vdpu_start_idx = vdpu_offset_ + actual_start_idx;
        get_vdpu_ptr()->write_multiple_vectors(n, this->d, x, vdpu_start_idx);
    }

    VdpuConfig get_vdpu_config() const {
        return vdpu_config_;
    }

    size_t get_vdpu_offset() const {
        return vdpu_offset_;
    }

    VdpuCapacity get_vdpu_capacity() const {
        return vdpu_max_capacity_;
    }

    std::weak_ptr<::vdpu::IVDPU> get_weak_vdpu() const {
        return std::visit([](const auto& ptr) -> std::weak_ptr<::vdpu::IVDPU> {
            return ptr;
        }, vdpu_);
    }

    template<typename SearchFunction>
    void search_thread_dispatcher(
            faiss::idx_t num_queries,
            const float* query_vectors,
            float* distances_ptr,
            faiss::idx_t* labels_ptr,
            const VdpuIndexParameters& params,
            SearchFunction search_function) const {
        static_assert(std::is_invocable_r_v<
            std::vector<std::pair<idx_t, float>>,
            SearchFunction,
            const std::vector<float>&,
            const VdpuIndexParameters&,
            idx_t
        >, "SearchFunction must have signature: std::vector<std::pair<idx_t, float>>(const std::vector<float>&, const VdpuIndexParameters&, idx_t)");

        PARALLELISM_PROFILE_START("search_thread_dispatcher");

        std::vector<std::future<void>> futures;
        futures.reserve(num_queries);

        for (faiss::idx_t query_idx = 0; query_idx < num_queries; ++query_idx) {
            futures.emplace_back(search_pool_->submit([this, &query_vectors, &search_function, &params, &distances_ptr, &labels_ptr, query_idx]() {
                std::vector<float> query_vector(
                        query_vectors + query_idx * this->d,
                        query_vectors + (query_idx + 1) * this->d);

                PARALLELISM_PROFILE_START("vdpu_index_search_function");
                auto result = search_function(query_vector, params, query_idx);
                PARALLELISM_PROFILE_END("vdpu_index_search_function");

                for (std::size_t result_idx = 0; result_idx < result.size(); ++result_idx) {
                    distances_ptr[query_idx * params.k + result_idx] = result[result_idx].second;

                    // Note(yoochan.kim): Explicit conversion from idx_t (rt_utils::idx_t = uint64_t) to faiss::idx_t (int64_t).
                    // VdpuIndex internals use rt_utils::idx_t (uint64_t), but FAISS API requires faiss::idx_t (int64_t) as label type.
                    labels_ptr[query_idx * params.k + result_idx] = static_cast<faiss::idx_t>(result[result_idx].first);
                }
            }));
        }

        for (auto& future : futures) {
            future.get();
        }

        PARALLELISM_PROFILE_END("search_thread_dispatcher");

        if constexpr (rt_utils::BuildConfig::kParallelismProfile) {
            std::vector<std::future<void>> merge_futures;
            for (size_t i = 0; i < max_threads_; ++i) {
                merge_futures.emplace_back(search_pool_->submit([]() {
                    PARALLELISM_PROFILE_MERGE();
                }));
            }
            for (auto& future : merge_futures) {
                future.get();
            }
        }
    }

    size_t get_max_vectors() const {
        FAISS_THROW_IF_MSG(this->d <= 0, "Invalid dimension: dimension must be positive");
        return memory_size_ / (this->d * sizeof(float));
    }

    faiss::DistanceComputer* get_distance_computer() const override {
        // Note(roydh): Return a new VdpuDistanceComputer instance for external use
        // This follows the pattern of other Index implementations
        // Note(taejun): Also, sonarqube suggests to avoid returning a raw pointer,
        // but in this case, we follow the existing pattern in Faiss for compatibility.
        return new VdpuDistanceComputer(this, get_vdpu_ptr(), vdpu_config_.vdpu_min_idset_size, vdpu_offset_);
    }

    template<typename OtherBaseIndex>
    void transfer_vdpu_ownership_to(VdpuIndex<OtherBaseIndex>& target) {
        FAISS_THROW_IF_MSG(!is_vdpu_owner_, "Cannot transfer ownership from non-owner");
        FAISS_THROW_IF_MSG(target.is_vdpu_owner_, "Target already owns VDPU");

        auto shared_vdpu = std::visit([](auto& ptr) -> std::shared_ptr<::vdpu::IVDPU> {
            using T = std::decay_t<decltype(ptr)>;
            if constexpr (std::is_same_v<T, std::shared_ptr<::vdpu::IVDPU>>) {
                return ptr;
            }
            return nullptr;
        }, vdpu_);

        FAISS_THROW_IF_MSG(!shared_vdpu, "Failed to extract shared_ptr from owner");

        // Transfer ownership
        vdpu_ = std::weak_ptr<::vdpu::IVDPU>(shared_vdpu);
        is_vdpu_owner_ = false;

        target.vdpu_ = shared_vdpu;
        target.is_vdpu_owner_ = true;
    }

   protected:
    VdpuDistanceComputer* get_vdpu_distance_computer() const {
        return vdpu_distance_computer.get();
    }

   private:
    std::unique_ptr<VdpuDistanceComputer> vdpu_distance_computer{nullptr};
    bool is_vdpu_owner_ = true;
    bool is_vdpu_initialized_ = false;
    size_t vdpu_offset_ = 0;
    VdpuConfig vdpu_config_;
    VdpuCapacity vdpu_max_capacity_ = AUTO_CAPACITY;
    std::shared_ptr<rt_utils::ThreadPool> search_pool_;
    std::variant<std::shared_ptr<::vdpu::IVDPU>, std::weak_ptr<::vdpu::IVDPU>> vdpu_;

    size_t memory_size_ = 0;
    std::vector<uint32_t> support_dims_;
    std::size_t max_threads_;

    ::vdpu::IVDPU* get_vdpu_ptr() const {
        return std::visit([](const auto& ptr) -> ::vdpu::IVDPU* {
            using T = std::decay_t<decltype(ptr)>;
            if constexpr (std::is_same_v<T, std::shared_ptr<::vdpu::IVDPU>>) {
                return ptr.get();
            } else {
                auto locked = ptr.lock();
                return locked ? locked.get() : nullptr;
            }
        }, vdpu_);
    }

    void load_vdpu_constraints() {
        auto constraints = get_vdpu_ptr()->getConstraints();
        memory_size_ = constraints.memory_size;
        support_dims_ = constraints.support_dim;
        max_threads_ = constraints.max_threads;

        PARALLELISM_PROFILE_SET_TARGET("vdpu_calculate_distance");
        PARALLELISM_PROFILE_SET_MAX_THREADS(max_threads_);
    }

    void init_vdpu_engine() {
        // Check available FPGA cards
        check_available_fpga_cards();

        // Initialize VDPU interface
        ::vdpu::IVDPU* raw_vdpu = vdpu_config_.vdpu_card_index.empty()
            ? &::vdpu::IVDPU::getInstance(vdpu_config_.vdpu_sw_reset)
            : &::vdpu::IVDPU::getInstance(vdpu_config_.vdpu_card_index, vdpu_config_.vdpu_sw_reset);

        // TODO(taejun): IVDPU will support RAII pattern when IPC is applied
        // Use make_shared when VdpuDeleter is removed
        vdpu_ = std::shared_ptr<::vdpu::IVDPU>(raw_vdpu, VdpuDeleter{});

        FAISS_THROW_IF_MSG(!is_vdpu_available(), "Failed to initialize VDPU instance");

        // Load constraints first to populate support_dims_
        load_vdpu_constraints();

        // Check dimension support
        if (!is_dimension_supported()) {
            auto supported_dimensions = get_supported_dimensions_string();
            vdpu_ = nullptr;
            FAISS_THROW_MSG("VDPU only supports " + supported_dimensions +
                           " dimensions, current dim: " + std::to_string(this->d));
        }

        std::cout << "[DEBUG] VDPU initialized successfully.\n";
    }

    void check_available_fpga_cards() {
        std::vector<size_t> available_fpga = ::vdpu::IVDPU::list_available_fpga();

        for (auto target_vdpu_index : vdpu_config_.vdpu_card_index) {
            if (std::find(available_fpga.begin(), available_fpga.end(), target_vdpu_index) == available_fpga.end()) {
                FAISS_THROW_MSG("VDPU card " + std::to_string(target_vdpu_index) + " is not available.");
            }
        }
    }

    std::string get_supported_dimensions_string() const {
        std::string result;
        for (const auto& dim : support_dims_) {
            if (!result.empty()) result += ", ";
            result += std::to_string(dim);
        }
        return result;
    }

    bool is_dimension_supported() const {
        return std::find(support_dims_.begin(), support_dims_.end(), this->d) != support_dims_.end();
    }

    bool is_valid_capacity() const {
        // Note(yoochan.kim): Temporary implementation. Should be handled by VDPU driver later.
        // Current implementation assumes no separate interface for HBM usage.
        if (!vdpu_max_capacity_.has_value()) return false;
        size_t max_vectors = get_max_vectors();
        return vdpu_offset_ + vdpu_max_capacity_.value() <= max_vectors;
    }

    bool is_vdpu_capacity_available(size_t n, std::optional<size_t> start_idx = std::nullopt) const {
        if (!vdpu_max_capacity_.has_value()) return false;
        size_t actual_start_idx = start_idx.value_or(this->ntotal);
        return actual_start_idx + n <= vdpu_max_capacity_.value();
    }

    std::string get_offset_error_message() const {
        size_t max_vectors = get_max_vectors();
        return "VDPU offset out of bounds. Offset: " +
               std::to_string(vdpu_offset_) + ", Total capacity: " +
               std::to_string(max_vectors);
    }

    std::string get_capacity_error_message() const {
        size_t max_vectors = get_max_vectors();
        size_t requested = vdpu_offset_ + vdpu_max_capacity_.value();
        return "VDPU out of memory. Tried to allocate " +
               std::to_string(requested) + " vectors (" +
               std::to_string(max_vectors) + " total capacity; " +
               std::to_string(vdpu_offset_) + " offset start; " +
               std::to_string(max_vectors - vdpu_offset_) + " available)";
    }
}; // VdpuIndex

} // namespace faiss::vdpu