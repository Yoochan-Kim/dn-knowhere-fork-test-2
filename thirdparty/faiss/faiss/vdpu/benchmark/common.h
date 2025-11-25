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

#include <rt_utils/benchmark_utils.h>
#include <rt_utils/stats_utils.h>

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
        int num_vectors,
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
 * @brief Execute search on batches and measure per-batch latencies.
 * @param index The index to search on (IndexFlat, IndexIVFFlat, IndexHNSW, etc.)
 * @param queries Query vectors in row-major format (num_queries * dimension)
 * @param dimension Dimensionality of vectors
 * @param topk Number of nearest neighbors to retrieve
 * @param batch_size Number of queries to process per batch
 * @param num_batches Number of batches to process
 * @param result_labels Output: label IDs of found neighbors (num_queries * topk)
 * @param result_distances Output: distance values of found neighbors (num_queries * topk) (pre-allocated)
 * @param latencies_ms Output: latency in milliseconds for each batch (pre-allocated)
 */
inline void benchmark_search_core(
        faiss::Index& index,
        const std::vector<float>& queries,
        size_t dimension,
        size_t topk,
        size_t batch_size,
        size_t num_batches,
        std::vector<faiss::idx_t>& result_labels,
        std::vector<float>& result_distances,
        std::vector<double>& latencies_ms) {

    for (size_t batch_idx = 0; batch_idx < num_batches; ++batch_idx) {
        size_t offset = batch_idx * batch_size;

        auto start = std::chrono::high_resolution_clock::now();

        try {
            index.search(batch_size,
                        queries.data() + offset * dimension,
                        topk,
                        result_distances.data() + offset * topk,
                        result_labels.data() + offset * topk);
        } catch (const faiss::FaissException& e) {
            std::cerr << "Faiss exception in search at batch " << batch_idx << ": " << e.what() << std::endl;
            throw;
        }

        auto end = std::chrono::high_resolution_clock::now();
        latencies_ms[batch_idx] = std::chrono::duration<double, std::milli>(end - start).count();
    }
}

/**
 * @brief Run comprehensive search benchmark on pre-built index.
 * @param index Index to benchmark (must be already built or loaded)
 * @param dataset Benchmark dataset containing query vectors
 * @param ground_truth Ground truth labels for recall computation
 * @param topk Number of neighbors to retrieve in search
 * @param batch_size Number of queries per batch (1=single query, 0=full batch)
 * @param min_batches Minimum number of batches required (0=no minimum)
 * @param warmup_iterations Number of warmup runs before benchmark
 * @param num_iterations Number of benchmark iterations to measure
 * @param verbose If true, print per-batch latencies
 * @return BenchmarkResult containing recall, QPS, and latency percentiles
 */
inline BenchmarkResult run_benchmark(
        faiss::Index& index,
        const rt_utils::BenchmarkDataset<float>& dataset,
        const std::vector<faiss::idx_t>& ground_truth,
        size_t topk,
        size_t batch_size = 1,
        size_t min_batches = 0,
        size_t warmup_iterations = 0,
        size_t num_iterations = 1,
        bool verbose = false) {

    // Validate batch parameters
    size_t num_queries = dataset.num_queries;
    if (batch_size == 0) {
        batch_size = num_queries;
    }
    if (batch_size > num_queries) {
        std::cerr << "Error: batch_size (" << batch_size
                  << ") > num_queries (" << num_queries << ")" << std::endl;
        throw std::runtime_error("batch_size exceeds num_queries");
    }

    size_t num_batches = num_queries / batch_size;
    if (min_batches > 0 && num_batches < min_batches) {
        std::cerr << "Error: Only " << num_batches << " batches available, "
                  << "but min_batches=" << min_batches << " required." << std::endl;
        std::cerr << "Provide at least " << (min_batches * batch_size)
                  << " queries for batch_size=" << batch_size << std::endl;
        throw std::runtime_error("Insufficient queries for minimum batches");
    }

    // Run benchmark
    std::cout << "Running search benchmark..." << std::endl;

    std::vector<faiss::idx_t> result_labels(num_queries * topk);
    std::vector<float> result_distances(num_queries * topk);
    std::vector<double> all_latencies_ms;
    std::vector<double> batch_latencies(num_batches);

    for (size_t iter = 0; iter < warmup_iterations; ++iter) {
        benchmark_search_core(index, dataset.query_vectors, dataset.dimension, topk, batch_size, num_batches,
                             result_labels, result_distances, batch_latencies);
    }

    for (size_t iter = 0; iter < num_iterations; ++iter) {
        benchmark_search_core(index, dataset.query_vectors, dataset.dimension, topk, batch_size, num_batches,
                             result_labels, result_distances, batch_latencies);

        all_latencies_ms.insert(all_latencies_ms.end(),
                               batch_latencies.begin(),
                               batch_latencies.end());
    }

    std::cout << "Search complete" << std::endl;

    double recall = rt_utils::calculate_recall(ground_truth, result_labels, num_queries, topk);

    if (verbose) {
        for (size_t i = 0; i < all_latencies_ms.size(); ++i) {
            std::cout << "Batch " << i << ": " << all_latencies_ms[i] << " ms" << std::endl;
        }
    }

    double total_time_ms = rt_utils::sum(all_latencies_ms);
    double qps = (num_queries * num_iterations * 1000.0) / total_time_ms;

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
 * @param base_path Path to base vectors file
 * @param query_path Path to query vectors file
 * @param gt_path Path to ground truth labels file
 * @param expected_dimension Expected dimensionality of vectors
 * @param metric Distance metric ("L2" or "IP")
 * @param k Top-k value for ground truth
 * @param num_queries_limit Limit number of queries (0 = no limit)
 * @param dataset Output: loaded benchmark dataset
 * @param ground_truth Output: ground truth labels converted to idx_t
 * @param metric_type Output: Faiss metric type enum
 * @return true if successful, false if load or validation fails
 */
inline bool prepare_benchmark_dataset(
        const std::string& base_path,
        const std::string& query_path,
        const std::string& gt_path,
        int expected_dimension,
        const std::string& metric,
        int k,
        int num_queries_limit,
        rt_utils::BenchmarkDataset<float>& dataset,
        std::vector<faiss::idx_t>& ground_truth,
        faiss::MetricType& metric_type) {

    if (!rt_utils::load_benchmark_dataset<float>(
            base_path, query_path, gt_path,
            dataset, k, num_queries_limit)) {
        return false;
    }

    ground_truth.assign(dataset.ground_truth.begin(), dataset.ground_truth.end());

    if (dataset.dimension != expected_dimension) {
        std::cerr << "Dimension mismatch: expected=" << expected_dimension
                  << ", actual=" << dataset.dimension << std::endl;
        return false;
    }

    metric_type = (metric == "L2") ? faiss::METRIC_L2 : faiss::METRIC_INNER_PRODUCT;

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
 * @param use_cache Whether to attempt loading from cache
 * @param cached_path Path to the cache file
 * @return Pointer to loaded index if successful and use_cache=true, nullptr otherwise (caller owns the pointer)
 */
inline faiss::Index* try_load_cached_index(
        bool use_cache,
        const std::string& cached_path) {
    if (!use_cache) {
        return nullptr;
    }

    faiss::Index* index = nullptr;
    try {
        index = faiss::read_index(cached_path.c_str());
    } catch (const std::exception& e) {
        std::cerr << "Exception while loading index: " << e.what() << std::endl;
        return nullptr;
    }
    std::cout << "Index loaded: " << cached_path << " (build skipped)" << std::endl;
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
 * @param build_time_sec Output: total time in seconds for build
 * @param use_index_cache Enable index cache saving
 * @param index_cache_path Path to save index cache
 * @return true if successful, false otherwise
 */
inline bool build_and_save_index(
        faiss::Index& index,
        const rt_utils::BenchmarkDataset<float>& dataset,
        double& build_time_sec,
        bool use_index_cache = false,
        const std::string& index_cache_path = "") {

    std::cout << "Building index..." << std::endl;
    if (!build_index(index, dataset.num_base, dataset.base_vectors, build_time_sec)) {
        std::cerr << "Failed to build index" << std::endl;
        return false;
    }
    std::cout << "Index build complete (" << build_time_sec << " seconds)" << std::endl;

    // Save index cache if requested
    if (use_index_cache && !index_cache_path.empty()) {
        try_save_index(&index, index_cache_path);
    }

    return true;
}

} // namespace faiss::vdpu
