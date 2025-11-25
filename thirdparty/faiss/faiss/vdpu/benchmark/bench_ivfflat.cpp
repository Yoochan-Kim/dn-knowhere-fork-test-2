#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include "common.h"

int main(int argc, char** argv) {
    rt_utils::BenchmarkInput input("IndexIVFFlat Benchmark", "bench_ivfflat");

    std::string base_vectors_path;
    std::string query_vectors_path;
    std::string ground_truth_path;

    int dimension = 0;
    int nlist = 256;
    std::string metric = "L2";

    int k = 10;
    int nprobe = 64;

    int num_queries = 0;
    int warmup = 0;
    int num_iterations = 1;
    int batch_size = 1;
    int min_batches = 0;
    bool verbose = false;
    bool use_index_cache = false;
    std::string index_cache_path = "./ivfflat_index_cache.index";
    input.add_option("--base_vectors_path", base_vectors_path, "Path to base vectors file")->required()->check(rt_utils::ExistingFile);
    input.add_option("--query_vectors_path", query_vectors_path, "Path to query vectors file")->required()->check(rt_utils::ExistingFile);
    input.add_option("--ground_truth_path", ground_truth_path, "Path to ground truth file")->required()->check(rt_utils::ExistingFile);

    input.add_option("--dimension", dimension, "Vector dimension")->required()->check(rt_utils::PositiveNumber);
    input.add_option("--metric", metric, "Distance metric (L2 or IP)")->check(rt_utils::IsMember({"L2", "IP"}));
    input.add_option("--k", k, "Top-k neighbors to search")->check(rt_utils::PositiveNumber);

    input.add_option("--nlist", nlist, "IVF nlist parameter")->check(rt_utils::PositiveNumber);
    input.add_option("--nprobe", nprobe, "IVF nprobe parameter")->check(rt_utils::PositiveNumber);

    input.add_option("--num_queries", num_queries, "Number of queries to run (0 for all)")->check(rt_utils::NonNegativeNumber);
    input.add_option("--warmup", warmup, "Number of warmup iterations")->check(rt_utils::NonNegativeNumber);
    input.add_option("--num_iterations", num_iterations, "Number of benchmark iterations")->check(rt_utils::PositiveNumber);
    input.add_option("--batch_size", batch_size, "Batch size for queries (1=single, 0=full batch)")->check(rt_utils::NonNegativeNumber);
    input.add_option("--min_batches", min_batches, "Minimum number of full batches required (0=no requirement)")->check(rt_utils::NonNegativeNumber);
    input.add_option("--verbose", verbose, "Verbose output");
    input.add_option("--use_index_cache", use_index_cache, "Enable index caching (save/load pre-built index)");
    input.add_option("--index_cache_path", index_cache_path, "Path to index cache file (default: ./ivfflat_index_cache.index)");

    BENCHMARK_INPUT_PARSE(input, argc, argv);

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

    if (!index) {
        auto quantizer = std::make_unique<faiss::IndexFlat>(dataset.dimension, metric_type);
        auto ivf_index = std::make_unique<faiss::IndexIVFFlat>(quantizer.get(), dataset.dimension, nlist, metric_type);
        ivf_index->quantizer = quantizer.release();
        ivf_index->own_fields = true;
        ivf_index->nprobe = nprobe;
        index = std::move(ivf_index);
    }

    if (!skip_build) {
        double build_time = 0.0;
        if (!faiss::vdpu::build_and_save_index(*index, dataset, build_time,
                                                use_index_cache, index_cache_path)) {
            return 1;
        }
    }

    auto result = faiss::vdpu::run_benchmark(
        *index, dataset, ground_truth, k,
        batch_size, min_batches, warmup, num_iterations, verbose);
    faiss::vdpu::add_benchmark_result(output, result);

    output.print();

    return 0;
}
