#include <faiss/vdpu/VdpuIndexNSW.h>
#include "common.h"
#include "common_hnsw.h"

int main(int argc, char** argv) {
    rt_utils::BenchmarkInput input("VdpuIndexNSW Benchmark", "bench_vdpu_nsw");

    std::string base_vectors_path;
    std::string query_vectors_path;
    std::string ground_truth_path;

    int dimension = 0;
    int M = 64;
    std::string metric = "L2";
    int ef_construction = 200;

    int k = 10;
    int ef_search = 200;
    int upper_beam = 1;

    int vdpu_min_idset_size = 32;
    bool vdpu_sw_reset = false;

    int num_queries = 0;
    int warmup = 0;
    int num_iterations = 1;
    int batch_size = 1;
    int min_batches = 0;
    bool verbose = false;
    bool use_index_cache = false;
    std::string index_cache_path = "./vdpu_nsw_index_cache.index";
    bool use_graph_cache = false;
    std::string graph_cache_path = "./nsw_graph_cache.graph";
    input.add_option("--base_vectors_path", base_vectors_path, "Path to base vectors file")->required()->check(rt_utils::ExistingFile);
    input.add_option("--query_vectors_path", query_vectors_path, "Path to query vectors file")->required()->check(rt_utils::ExistingFile);
    input.add_option("--ground_truth_path", ground_truth_path, "Path to ground truth file")->required()->check(rt_utils::ExistingFile);

    input.add_option("--dimension", dimension, "Vector dimension")->required()->check(rt_utils::PositiveNumber);
    input.add_option("--metric", metric, "Distance metric (L2 or IP)")->check(rt_utils::IsMember({"L2", "IP"}));
    input.add_option("--k", k, "Top-k neighbors to search")->check(rt_utils::PositiveNumber);

    input.add_option("--M", M, "HNSW M parameter")->check(rt_utils::PositiveNumber);
    input.add_option("--ef_construction", ef_construction, "HNSW efConstruction parameter")->check(rt_utils::PositiveNumber);
    input.add_option("--ef_search", ef_search, "HNSW efSearch parameter")->check(rt_utils::PositiveNumber);
    input.add_option("--upper_beam", upper_beam, "HNSW upper beam parameter")->check(rt_utils::PositiveNumber);

    input.add_option("--vdpu_min_idset_size", vdpu_min_idset_size, "VDPU minimum ID set size")->check(rt_utils::PositiveNumber);
    input.add_option("--vdpu_sw_reset", vdpu_sw_reset, "VDPU software reset");

    input.add_option("--num_queries", num_queries, "Number of queries to run (0 for all)")->check(rt_utils::NonNegativeNumber);
    input.add_option("--warmup", warmup, "Number of warmup iterations")->check(rt_utils::NonNegativeNumber);
    input.add_option("--num_iterations", num_iterations, "Number of benchmark iterations")->check(rt_utils::PositiveNumber);
    input.add_option("--batch_size", batch_size, "Batch size for queries (1=single, 0=full batch)")->check(rt_utils::NonNegativeNumber);
    input.add_option("--min_batches", min_batches, "Minimum number of full batches required (0=no requirement)")->check(rt_utils::NonNegativeNumber);
    input.add_option("--verbose", verbose, "Verbose output");
    input.add_option("--use_index_cache", use_index_cache, "Enable index caching (save/load pre-built index)");
    input.add_option("--index_cache_path", index_cache_path, "Path to index cache file (default: ./vdpu_nsw_index_cache.index)");
    input.add_option("--use_graph_cache", use_graph_cache, "Enable graph caching (save/load pre-built HNSW graph)");
    input.add_option("--graph_cache_path", graph_cache_path, "Path to graph cache file (default: ./nsw_graph_cache.graph)");

    BENCHMARK_INPUT_PARSE(input, argc, argv);

    if (use_index_cache && use_graph_cache) {
        std::cerr << "Error: --use_index_cache and --use_graph_cache cannot be used simultaneously" << std::endl;
        return 1;
    }

    rt_utils::BenchmarkDataset<float> dataset;
    std::vector<faiss::idx_t> ground_truth;
    faiss::MetricType metric_type;

    if (!faiss::vdpu::prepare_benchmark_dataset(
                base_vectors_path, query_vectors_path, ground_truth_path,
                dimension, metric, k, num_queries,
                dataset, ground_truth, metric_type)) {
        return 1;
    }

    rt_utils::BenchmarkOutput output;

    std::unique_ptr<faiss::Index> index(
        faiss::vdpu::try_load_cached_index(use_index_cache, index_cache_path));
    bool skip_build = (index != nullptr);

    bool graph_loaded = false;
    if (!index) {
        faiss::vdpu::VdpuConfig vdpu_config;
        vdpu_config.vdpu_min_idset_size = vdpu_min_idset_size;
        vdpu_config.vdpu_sw_reset = vdpu_sw_reset;

        auto vdpu_nsw_index = std::make_unique<faiss::vdpu::VdpuIndexNSW>(dataset.dimension, M, metric_type, vdpu_config);
        vdpu_nsw_index->hnsw.efConstruction = ef_construction;
        vdpu_nsw_index->hnsw.efSearch = ef_search;
        vdpu_nsw_index->hnsw.upper_beam = upper_beam;

        if (use_graph_cache) {
            graph_loaded = faiss::vdpu::load_hnsw_graph(*vdpu_nsw_index, graph_cache_path,
                                                         dataset.base_vectors.data(),
                                                         dataset.num_base);
        }

        skip_build = graph_loaded;
        index = std::move(vdpu_nsw_index);
    }

    if (!skip_build) {
        double build_time = 0.0;
        if (!faiss::vdpu::build_and_save_index(*index, dataset, build_time,
                                                use_index_cache, index_cache_path)) {
            return 1;
        }
    }

    if (use_graph_cache && !skip_build) {
        auto* vdpu_nsw_index = dynamic_cast<faiss::vdpu::VdpuIndexNSW*>(index.get());
        if (vdpu_nsw_index) {
            faiss::vdpu::save_hnsw_graph(*vdpu_nsw_index, graph_cache_path);
        }
    }

    auto result = faiss::vdpu::run_benchmark(
        *index, dataset, ground_truth, k,
        batch_size, min_batches, warmup, num_iterations, verbose);
    faiss::vdpu::add_benchmark_result(output, result);

    output.print();

    return 0;
}
