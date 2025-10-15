#pragma once

#include <faiss/Index.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <vdpu_interface.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <optional>
#include <vector>
#include <variant>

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

template <typename BaseIndex>
class VdpuIndex : public BaseIndex {
   public:
    std::unique_ptr<VdpuDistanceComputer> vdpu_distance_computer{nullptr};

    VdpuIndex() : BaseIndex(), vdpu_config_(), is_vdpu_owner_(true),
                  vdpu_offset_(0), vdpu_max_capacity_(std::nullopt) {}

    template <typename... Args>
    explicit VdpuIndex(size_t vdpu_offset_start, size_t vdpu_max_capacity, VdpuConfig config, Args&&... args)
            : BaseIndex(std::forward<Args>(args)...),
              vdpu_config_(std::move(config)),
              is_vdpu_owner_(true),
              vdpu_offset_(vdpu_offset_start),
              vdpu_max_capacity_(vdpu_max_capacity) {
        init_vdpu();
    }

    template <typename... Args>
    explicit VdpuIndex(size_t vdpu_offset_start, size_t vdpu_max_capacity, VdpuConfig config,
                      std::weak_ptr<::vdpu::IVDPU> vdpu, Args&&... args)
            : BaseIndex(std::forward<Args>(args)...),
              vdpu_config_(std::move(config)),
              is_vdpu_owner_(false),
              vdpu_offset_(vdpu_offset_start),
              vdpu_max_capacity_(vdpu_max_capacity),
              vdpu_(vdpu) {
        init_vdpu();
    }

    template <typename... Args>
    explicit VdpuIndex(VdpuConfig config, Args&&... args)
            : BaseIndex(std::forward<Args>(args)...),
              vdpu_config_(std::move(config)),
              is_vdpu_owner_(true),
              vdpu_offset_(0),
              vdpu_max_capacity_(std::nullopt) {
        init_vdpu();
    }

    template <typename... Args>
    explicit VdpuIndex(size_t vdpu_offset_start, VdpuConfig config, Args&&... args)
            : BaseIndex(std::forward<Args>(args)...),
              vdpu_config_(std::move(config)),
              is_vdpu_owner_(true),
              vdpu_offset_(vdpu_offset_start),
              vdpu_max_capacity_(std::nullopt) {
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

        is_vdpu_initialized_ = true;
        return true;
    }

    bool configure_vdpu_before_init(
            VdpuConfig config,
            bool is_owner,
            size_t vdpu_offset_start = 0,
            std::optional<size_t> vdpu_max_capacity = std::nullopt,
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

        std::vector<std::vector<float>> vectors(n);
        for (size_t i = 0; i < n; ++i) {
            vectors[i].assign(x + i * this->d, x + (i + 1) * this->d);
        }

        size_t vdpu_start_idx = vdpu_offset_ + actual_start_idx;
        try {
            get_vdpu_ptr()->write_multiple_vectors(n, this->d, vectors, vdpu_start_idx);
        } catch (const std::exception& e) {
            FAISS_THROW_MSG("Failed to add vectors to VDPU memory: " + std::string(e.what()));
        }
    }

    VdpuConfig get_vdpu_config() const {
        return vdpu_config_;
    }

    std::weak_ptr<::vdpu::IVDPU> get_weak_vdpu() const {
        return std::visit([](const auto& ptr) -> std::weak_ptr<::vdpu::IVDPU> {
            using T = std::decay_t<decltype(ptr)>;
            if constexpr (std::is_same_v<T, std::shared_ptr<::vdpu::IVDPU>>) {
                return ptr;
            } else {
                return ptr;
            }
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

    void transfer_vdpu_ownership_to(VdpuIndex& target) {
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

   private:
    bool is_vdpu_owner_;
    bool is_vdpu_initialized_ = false;
    size_t vdpu_offset_;
    VdpuConfig vdpu_config_;
    std::optional<size_t> vdpu_max_capacity_;
    std::variant<std::shared_ptr<::vdpu::IVDPU>, std::weak_ptr<::vdpu::IVDPU>> vdpu_;

    size_t memory_size_ = 0;
    std::vector<uint32_t> support_dims_;

    // Note(yoochan.kim) maximum thread count = 32*4 = 128 where Milvus has task thread pool which size is 32.
    // TODO(yoochan.kim) we need to make global threadpool instead of creating threads every search call.
    // TODO(yoochan.kim): This will be replaced with value from vdpu constraints.max_threads
    // TODO(yoochan.kim): std::size_t max_threads_;
    static constexpr std::size_t kMaxThread = 4;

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
        // TODO(yoochan.kim): max_threads_ = constraints.max_threads;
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