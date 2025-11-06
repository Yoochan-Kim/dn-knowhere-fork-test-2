#pragma once

#include <faiss/Index.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuThreadPoolManager.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <vdpu_interface.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>
#include <optional>
#include <system_error>
#include <thread>
#include <vector>
#include <variant>

#include "rt_utils/thread_pool.h"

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
                std::make_unique<VdpuDistanceComputer>(this, get_vdpu_ptr(), vdpu_config_.vdpu_min_idset_size, vdpu_offset_);

        search_pool_ = VdpuThreadPoolManager::GetVdpuThreadPool(get_vdpu_ptr(), max_threads_);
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
            FAISS_THROW_IF_MSG(shared_vdpu.expired(), "VDPU reference is invalid");
            vdpu_ = shared_vdpu;
        }

        return true;
    }

    bool is_vdpu_available() const {
        return get_vdpu_ptr() != nullptr;
    }

    void add_vectors_to_vdpu_mem(size_t n, const float* x, std::optional<size_t> start_idx = std::nullopt) {
        FAISS_THROW_IF_MSG(!get_vdpu_ptr() || !x, "VDPU or x is not initialized");

        size_t actual_start_idx = start_idx.value_or(this->ntotal);
        FAISS_THROW_IF_MSG(!is_vdpu_capacity_available(n, actual_start_idx), "VDPU capacity exceeded");

        // TODO(taejun): Tune staging buffer size for optimal performance
        constexpr std::size_t kHostStagingBufferBytes = (64ULL << 20);  // 64MiB
        const std::size_t vector_dim = this->d;
        const std::size_t bytes_per_vector = vector_dim * sizeof(float);
        const std::size_t max_staging_vector_cnt =
            std::max<std::size_t>(1, kHostStagingBufferBytes / bytes_per_vector);

        // Reuse staging buffer across iterations
        const std::size_t staging_vector_cnt = std::min(n, max_staging_vector_cnt);
        const std::size_t staging_buf_size = staging_vector_cnt * vector_dim;
        std::vector<float> staging_buf(staging_buf_size);

        size_t index = 0;
        const std::size_t end_index = n;  // exclusive end index
        while (index < end_index) {
            // The number of vectors to process in this iteration: min(remaining vectors, staging capacity).
            // Ensures the final batch (which may be smaller than capacity) is handled without overrun,
            // and is used consistently for memcpy bounds, VDPU write count, and offset updates.
            const std::size_t cur_iter_staging_vector_cnt =
                std::min(end_index - index, max_staging_vector_cnt);
            assert(staging_buf.size() >= cur_iter_staging_vector_cnt * vector_dim);

            std::memcpy(staging_buf.data(),
                        x + index * vector_dim,
                        cur_iter_staging_vector_cnt * vector_dim * sizeof(float));

            size_t vdpu_write_idx = vdpu_offset_ + actual_start_idx + index;

            // Retry logic for vdpu->write_multiple_vectors failures with exponential backoff
            const int max_write_retries = 3;
            int write_retry_attempt;

            for (write_retry_attempt = 0; write_retry_attempt < max_write_retries; ++write_retry_attempt) {
                if (get_vdpu_ptr()->write_multiple_vectors(cur_iter_staging_vector_cnt, vector_dim, staging_buf, vdpu_write_idx)) {
                    break;  // Success, exit retry loop
                } else if (write_retry_attempt < max_write_retries - 1) {
                    // Exponential backoff: wait 2^retry milliseconds
                    std::this_thread::sleep_for(std::chrono::milliseconds(1 << write_retry_attempt));
                }
            }

            if (write_retry_attempt == max_write_retries) {
                throw std::system_error(
                    std::make_error_code(std::errc::device_or_resource_busy),
                    "VDPU write_multiple_vectors failed after " + std::to_string(max_write_retries) + " retries");
            }

            index += cur_iter_staging_vector_cnt;
        }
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

        std::vector<std::future<void>> futures;
        futures.reserve(num_queries);

        for (idx_t query_idx = 0; query_idx < num_queries; ++query_idx) {
            futures.emplace_back(search_pool_->submit([this, &query_vectors, &search_function, &params, &distances_ptr, &labels_ptr, query_idx]() {
                std::vector<float> query_vector(
                        query_vectors + query_idx * this->d,
                        query_vectors + (query_idx + 1) * this->d);

                auto result = search_function(query_vector, params, query_idx);

                for (std::size_t result_idx = 0; result_idx < result.size(); ++result_idx) {
                    distances_ptr[query_idx * params.k + result_idx] = result[result_idx].second;

                    // Note(yoochan.kim): Implicit conversion from size_t to idx_t occurs here.
                    // VDPU returns size_t type IDs (labels), but faiss requires idx_t (int64_t) as label type.
                    // This conversion is currently unavoidable but requires discussion for future alignment.
                    labels_ptr[query_idx * params.k + result_idx] = result[result_idx].first;
                }
            }));
        }

        for (auto& future : futures) {
            future.get();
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
    }

    void init_vdpu_engine() {
        // Check available FPGA cards
        if (auto available_fpga = check_available_fpga_cards(); available_fpga.empty()) {
            std::cout << "[DEBUG][Warning] No VDPU cards available\n";
            return;
        }

        // Initialize VDPU interface
        ::vdpu::IVDPU* raw_vdpu = nullptr;
        try {
            raw_vdpu = vdpu_config_.vdpu_card_index.empty()
                ? &::vdpu::IVDPU::getInstance(vdpu_config_.vdpu_sw_reset)
                : &::vdpu::IVDPU::getInstance(vdpu_config_.vdpu_card_index, vdpu_config_.vdpu_sw_reset);
        } catch (const std::system_error& e) {
            FAISS_THROW_MSG("Failed to get VDPU instance: " + std::string(e.what()));
        }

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

        try {
            get_vdpu_ptr()->setDimension(this->d);
            get_vdpu_ptr()->setIsCosine(is_similarity_metric(this->metric_type));
        } catch (const std::system_error& e) {
            vdpu_ = std::shared_ptr<::vdpu::IVDPU>();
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
            vdpu_ = std::shared_ptr<::vdpu::IVDPU>();
            FAISS_THROW_MSG(
                    "Failed to list available FPGA cards: " +
                    std::string(e.what()));
        }

        for (auto target_vdpu_index : vdpu_config_.vdpu_card_index) {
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