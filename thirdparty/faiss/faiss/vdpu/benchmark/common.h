#pragma once

#include <faiss/Index.h>
#include <faiss/index_io.h>
#include <faiss/impl/FaissException.h>
#include <chrono>
#include <vector>
#include <algorithm>
#include <string>
#include <iostream>
#include <fstream>
#include <memory>
#include <thread>
#include <future>

#include <rt_utils/benchmark_utils.h>
#include <rt_utils/stats_utils.h>
#include <rt_utils/thread_pool.h>
#include <rt_utils/parallelism_profiler.h>

namespace faiss::vdpu {

struct BenchmarkResult {
    double recall;
    double qps;
    double mean_latency_ms;
    double min_latency_ms;
    double max_latency_ms;
    double p50_latency_ms;
    double p95_latency_ms;
    double p99_latency_ms;
};

/**
 * @brief Common benchmark options used by all benchmark types.
 */
struct CommonBenchmarkOptions {
    // Dataset paths
    std::string base_vectors_path;
    std::string query_vectors_path;
    std::string ground_truth_path;

    // Index configuration
    int dimension = 0;
    std::string metric = "L2";
    int k = 10;

    // VDPU configuration (optional)
    int vdpu_min_idset_size = 32;
    bool vdpu_sw_reset = false;

    // Benchmark execution parameters
    int num_queries = 0;
    int warmup = 0;
    int batch_size = 1;
    int concurrency = 1;
    double duration_sec = 10.0;
    bool verbose = false;

    // Index caching
    bool use_index_cache = false;
    std::string index_cache_path;
};

/**
 * @brief Result from a single worker thread in multithreaded benchmark.
 */
struct WorkerResult {
    std::vector<double> latencies_ms;       ///< Latency of each batch processed by this worker
    size_t num_queries_processed;           ///< Total number of queries processed by this worker
    std::vector<faiss::idx_t> labels;       ///< Result labels for recall computation (num_queries_processed * topk)
};

/**
 * @brief Train and add vectors to index, measuring build time.
 * @param index Index to build (IndexFlat, IndexIVFFlat, VdpuIndexFlat, etc.)
 * @param num_vectors Number of vectors to add
 * @param vectors Vector data in row-major format (num_vectors * dimension)
 * @param build_time_sec Output: total time in seconds for train + add
 * @return true if successful, false if vectors is empty or exception occurs
 */
template<typename IndexType>
inline bool build_index(
        IndexType& index,
        faiss::idx_t num_vectors,
        const std::vector<float>& vectors,
        double& build_time_sec) {

    if (vectors.empty()) {
        std::cerr << "Error: empty dataset provided to build_index" << std::endl;
        return false;
    }

    auto build_start = std::chrono::high_resolution_clock::now();
    try {
        index.train(num_vectors, vectors.data());
        index.add(num_vectors, vectors.data());
    } catch (const std::exception& e) {
        std::cerr << "Exception during index build: " << e.what() << std::endl;
        return false;
    }
    auto build_end = std::chrono::high_resolution_clock::now();

    build_time_sec = std::chrono::duration<double>(build_end - build_start).count();
    return true;
}

/**
 * @brief Execute a single batch search and measure latency.
 * @param index The index to search on (IndexFlat, IndexIVFFlat, IndexHNSW, etc.)
 * @param query_ptr Pointer to query vectors (batch_size * dimension)
 * @param topk Number of nearest neighbors to retrieve
 * @param batch_size Number of queries in this batch
 * @param result_labels Output: label IDs of found neighbors (batch_size * topk, pre-allocated)
 * @param result_distances Output: distance values of found neighbors (batch_size * topk, pre-allocated)
 * @return Latency in milliseconds for this batch
 */
inline double benchmark_search_core(
        faiss::Index& index,
        const float* query_ptr,
        faiss::idx_t topk,
        faiss::idx_t batch_size,
        faiss::idx_t* result_labels,
        float* result_distances) {

    auto start = std::chrono::high_resolution_clock::now();

    try {
        index.search(batch_size, query_ptr, topk, result_distances, result_labels);
    } catch (const faiss::FaissException& e) {
        std::cerr << "Faiss exception in search: " << e.what() << std::endl;
        throw;
    }

    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

/**
 * @brief Run comprehensive search benchmark on pre-built index.
 * @param index Index to benchmark (must be already built or loaded)
 * @param dataset Benchmark dataset containing query vectors
 * @param ground_truth Ground truth labels for recall computation
 * @param options Common benchmark options containing execution parameters
 * @return BenchmarkResult containing recall, QPS, and latency percentiles
 */
inline BenchmarkResult run_benchmark(
        faiss::Index& index,
        const rt_utils::BenchmarkDataset<float>& dataset,
        const std::vector<faiss::idx_t>& ground_truth,
        const CommonBenchmarkOptions& options) {

    faiss::idx_t topk = options.k;
    faiss::idx_t batch_size = options.batch_size;
    size_t concurrency = options.concurrency;
    double duration_sec = options.duration_sec;
    size_t warmup_iterations = options.warmup;
    bool verbose = options.verbose;

    faiss::idx_t num_queries = dataset.num_queries;
    if (batch_size == 0) {
        batch_size = num_queries;
    }

    if (warmup_iterations > 0) {
        std::cout << "Running warmup (" << warmup_iterations << " iterations with full batch)..." << std::endl;
        std::vector<faiss::idx_t> warmup_labels(num_queries * topk);
        std::vector<float> warmup_distances(num_queries * topk);

        for (size_t iter = 0; iter < warmup_iterations; ++iter) {
            benchmark_search_core(index,
                                dataset.query_vectors.data(),
                                topk,
                                num_queries,
                                warmup_labels.data(),
                                warmup_distances.data());
        }
        std::cout << "Warmup complete" << std::endl;
    }

    std::cout << "Running benchmark (concurrency=" << concurrency
              << ", duration=" << duration_sec << "s, batch_size=" << batch_size << ")..." << std::endl;

    rt_utils::ThreadPool pool(concurrency);
    std::vector<std::future<WorkerResult>> futures(concurrency);

    std::atomic<bool> run_flag{false};
    std::atomic<size_t> ready_count{0};

    auto worker_task = [&index, &dataset, &run_flag, &ready_count,
                       topk, batch_size, num_queries]() -> WorkerResult {
        WorkerResult result;
        result.num_queries_processed = 0;

        // Signal ready and wait for start (false → true)
        ready_count.fetch_add(1, std::memory_order_relaxed);
        while (!run_flag.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        faiss::idx_t iteration = 0;
        std::vector<float> distances(batch_size * topk);
        std::vector<faiss::idx_t> labels(batch_size * topk);

        // Run until stop signal (true → false)
        while (run_flag.load(std::memory_order_acquire)) {
            faiss::idx_t query_start_idx = (iteration * batch_size) % num_queries;
            faiss::idx_t current_batch_size = batch_size;
            if (query_start_idx + batch_size > num_queries) {
                current_batch_size = num_queries - query_start_idx;
            }

            double latency_ms = benchmark_search_core(index,
                                                     dataset.query_vectors.data() + query_start_idx * dataset.dimension,
                                                     topk,
                                                     current_batch_size,
                                                     labels.data(),
                                                     distances.data());

            // Note(yoochan.kim): push_back/insert used here because total iteration count is unknown until duration expires
            result.latencies_ms.push_back(latency_ms);
            result.labels.insert(result.labels.end(), labels.begin(), labels.begin() + current_batch_size * topk);
            result.num_queries_processed += current_batch_size;

            iteration++;
        }

        return result;
    };

    for (size_t worker_id = 0; worker_id < concurrency; ++worker_id) {
        futures[worker_id] = pool.submit(worker_task);
    }

    // Wait for all workers to be ready
    while (ready_count.load(std::memory_order_acquire) < concurrency) {
        std::this_thread::yield();
    }

    PARALLELISM_PROFILE_ROOT_START();
    auto benchmark_start = std::chrono::high_resolution_clock::now();
    run_flag.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::duration<double>(duration_sec));
    run_flag.store(false, std::memory_order_release);

    std::vector<WorkerResult> worker_results(concurrency);
    for (size_t i = 0; i < concurrency; ++i) {
        worker_results[i] = futures[i].get();
    }

    auto benchmark_end = std::chrono::high_resolution_clock::now();
    PARALLELISM_PROFILE_ROOT_END();
    double actual_duration_sec = std::chrono::duration<double>(benchmark_end - benchmark_start).count();

    // Calculate total sizes for efficient allocation
    size_t total_latencies = 0;
    size_t total_labels = 0;
    size_t total_queries_processed = 0;
    for (const auto& result : worker_results) {
        total_latencies += result.latencies_ms.size();
        total_labels += result.labels.size();
        total_queries_processed += result.num_queries_processed;
    }

    std::vector<double> all_latencies_ms(total_latencies);
    std::vector<faiss::idx_t> all_labels(total_labels);
    std::vector<faiss::idx_t> all_ground_truth(total_labels);

    size_t latency_offset = 0;
    size_t label_offset = 0;
    for (const auto& result : worker_results) {
        std::copy(result.latencies_ms.begin(), result.latencies_ms.end(),
                 all_latencies_ms.begin() + latency_offset);
        std::copy(result.labels.begin(), result.labels.end(),
                 all_labels.begin() + label_offset);

        // Reconstruct ground truth for queries processed by this worker (round-robin from 0)
        faiss::idx_t num_worker_queries = result.num_queries_processed;
        for (faiss::idx_t q = 0; q < num_worker_queries; ++q) {
            faiss::idx_t query_idx = q % num_queries;
            std::copy(ground_truth.begin() + query_idx * topk,
                     ground_truth.begin() + (query_idx + 1) * topk,
                     all_ground_truth.begin() + label_offset + q * topk);
        }

        latency_offset += result.latencies_ms.size();
        label_offset += result.labels.size();
    }

    std::cout << "Search complete (processed " << total_queries_processed
              << " queries in " << actual_duration_sec << " seconds)" << std::endl;

    if (verbose) {
        for (size_t worker_idx = 0; worker_idx < worker_results.size(); ++worker_idx) {
            const auto& worker = worker_results[worker_idx];
            for (size_t batch_idx = 0; batch_idx < worker.latencies_ms.size(); ++batch_idx) {
                std::cout << "Thread " << worker_idx << " Batch " << batch_idx
                          << ": " << worker.latencies_ms[batch_idx] << " ms" << std::endl;
            }
        }
    }

    double recall = rt_utils::calculate_recall(all_ground_truth, all_labels,
                                               total_queries_processed,
                                               topk);
    double qps = total_queries_processed / actual_duration_sec;

    PARALLELISM_PROFILE_DUMP_STATS();

    return BenchmarkResult{
        recall,
        qps,
        rt_utils::mean(all_latencies_ms),
        rt_utils::min(all_latencies_ms),
        rt_utils::max(all_latencies_ms),
        rt_utils::percentile(all_latencies_ms, 0.5),
        rt_utils::percentile(all_latencies_ms, 0.95),
        rt_utils::percentile(all_latencies_ms, 0.99)
    };
}

/**
 * @brief Load and validate benchmark dataset from files.
 * @param options Common benchmark options containing paths and parameters
 * @param dataset Output: loaded benchmark dataset
 * @param ground_truth Output: ground truth labels converted to idx_t
 * @param metric_type Output: Faiss metric type enum
 * @return true if successful, false if load or validation fails
 */
inline bool prepare_benchmark_dataset(
        const CommonBenchmarkOptions& options,
        rt_utils::BenchmarkDataset<float>& dataset,
        std::vector<faiss::idx_t>& ground_truth,
        faiss::MetricType& metric_type) {

    if (!rt_utils::load_benchmark_dataset<float>(
            options.base_vectors_path, options.query_vectors_path, options.ground_truth_path,
            dataset, options.k, options.num_queries)) {
        return false;
    }

    ground_truth.assign(dataset.ground_truth.begin(), dataset.ground_truth.end());

    if (dataset.dimension != options.dimension) {
        std::cerr << "Dimension mismatch: expected=" << options.dimension
                  << ", actual=" << dataset.dimension << std::endl;
        return false;
    }

    metric_type = (options.metric == "L2") ? faiss::METRIC_L2 : faiss::METRIC_INNER_PRODUCT;

    return true;
}

/**
 * @brief Add benchmark result metrics to output with optional prefixed names.
 *
 * Adds all metrics from BenchmarkResult to output object with given prefix.
 * If prefix is empty, output keys have no prefix: recall, qps, mean_latency_ms, etc.
 * If prefix is non-empty, output keys: {prefix}_recall, {prefix}_qps, {prefix}_mean_latency_ms, etc.
 *
 * @param output Output object to add metrics to
 * @param result Benchmark result containing all metrics
 * @param prefix Prefix for output keys (e.g., "flat", "vdpu_hnsw"), empty string for no prefix (default: "")
 */
inline void add_benchmark_result(
        rt_utils::BenchmarkOutput& output,
        const BenchmarkResult& result,
        const std::string& prefix = "") {
    std::string key_prefix = prefix.empty() ? "" : prefix + "_";
    output.add(key_prefix + "recall", result.recall)
          .add(key_prefix + "qps", result.qps)
          .add(key_prefix + "mean_latency_ms", result.mean_latency_ms)
          .add(key_prefix + "min_latency_ms", result.min_latency_ms)
          .add(key_prefix + "max_latency_ms", result.max_latency_ms)
          .add(key_prefix + "p50_latency_ms", result.p50_latency_ms)
          .add(key_prefix + "p95_latency_ms", result.p95_latency_ms)
          .add(key_prefix + "p99_latency_ms", result.p99_latency_ms);
}

/**
 * @brief Try to load cached index if caching is enabled.
 * @param options Common benchmark options containing cache settings
 * @return Pointer to loaded index if successful and use_cache=true, nullptr otherwise (caller owns the pointer)
 */
inline faiss::Index* try_load_cached_index(const CommonBenchmarkOptions& options) {
    if (!options.use_index_cache) {
        return nullptr;
    }

    faiss::Index* index = nullptr;
    try {
        index = faiss::read_index(options.index_cache_path.c_str());
    } catch (const std::exception& e) {
        std::cerr << "Exception while loading index: " << e.what() << std::endl;
        return nullptr;
    }
    std::cout << "Index loaded: " << options.index_cache_path << " (build skipped)" << std::endl;
    return index;
}

/**
 * @brief Save index to cache file using Faiss serialization.
 * @param index Index to save
 * @param path Path to the cache file
 */
inline void try_save_index(const faiss::Index* index, const std::string& path) {
    try {
        faiss::write_index(index, path.c_str());
        std::cout << "Index saved: " << path << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Exception while saving index: " << e.what() << std::endl;
    }
}

/**
 * @brief Build index and optionally save to cache file.
 * @param index Index to build
 * @param dataset Benchmark dataset containing base vectors
 * @param options Common benchmark options containing cache settings
 * @param build_time_sec Output: total time in seconds for build
 * @return true if successful, false otherwise
 */
inline bool build_and_save_index(
        faiss::Index& index,
        const rt_utils::BenchmarkDataset<float>& dataset,
        const CommonBenchmarkOptions& options,
        double& build_time_sec) {

    std::cout << "Building index..." << std::endl;
    if (!build_index(index, dataset.num_base, dataset.base_vectors, build_time_sec)) {
        std::cerr << "Failed to build index" << std::endl;
        return false;
    }
    std::cout << "Index build complete (" << build_time_sec << " seconds)" << std::endl;

    // Save index cache if requested
    if (options.use_index_cache && !options.index_cache_path.empty()) {
        try_save_index(&index, options.index_cache_path);
    }

    return true;
}

/**
 * @brief Add common benchmark CLI options to input parser.
 * @param input BenchmarkInput parser to add options to
 * @param options Common benchmark options struct
 * @param enable_vdpu_options Whether to enable VDPU-specific options (default: false)
 */
inline void add_common_benchmark_options(
        rt_utils::BenchmarkInput& input,
        CommonBenchmarkOptions& options,
        bool enable_vdpu_options = false) {

    // Dataset paths
    input.add_option("--base_vectors_path", options.base_vectors_path, "Path to base vectors file")->required()->check(rt_utils::ExistingFile);
    input.add_option("--query_vectors_path", options.query_vectors_path, "Path to query vectors file")->required()->check(rt_utils::ExistingFile);
    input.add_option("--ground_truth_path", options.ground_truth_path, "Path to ground truth file")->required()->check(rt_utils::ExistingFile);

    // Index configuration
    input.add_option("--dimension", options.dimension, "Vector dimension")->required()->check(rt_utils::PositiveNumber);
    input.add_option("--metric", options.metric, "Distance metric (L2 or IP)")->check(rt_utils::IsMember({"L2", "IP"}));
    input.add_option("--k", options.k, "Top-k neighbors to search")->check(rt_utils::PositiveNumber);

    // VDPU configuration (optional)
    if (enable_vdpu_options) {
        input.add_option("--vdpu_min_idset_size", options.vdpu_min_idset_size, "VDPU minimum ID set size")->check(rt_utils::NonNegativeNumber);
        input.add_option("--vdpu_sw_reset", options.vdpu_sw_reset, "VDPU software reset");
    }

    // Benchmark execution parameters
    input.add_option("--num_queries", options.num_queries, "Number of queries to run (0 for all)")->check(rt_utils::NonNegativeNumber);
    input.add_option("--warmup", options.warmup, "Number of warmup iterations")->check(rt_utils::NonNegativeNumber);
    input.add_option("--batch_size", options.batch_size, "Batch size for queries (1=single, 0=full batch)")->check(rt_utils::NonNegativeNumber);
    input.add_option("--concurrency", options.concurrency, "Number of concurrent worker threads")->check(rt_utils::PositiveNumber);
    input.add_option("--duration_sec", options.duration_sec, "Duration in seconds for benchmark execution")->check(rt_utils::PositiveNumber);
    input.add_option("--verbose", options.verbose, "Verbose output");

    // Index caching
    input.add_option("--use_index_cache", options.use_index_cache, "Enable index caching (save/load pre-built index)");
    input.add_option("--index_cache_path", options.index_cache_path, "Path to index cache file");
}

} // namespace faiss::vdpu
