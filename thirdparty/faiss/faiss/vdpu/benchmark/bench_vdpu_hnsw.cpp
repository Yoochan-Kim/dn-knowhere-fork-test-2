#include <faiss/vdpu/VdpuIndexHNSW.h>
#include "common.h"
#include "common_hnsw.h"

int main(int argc, char** argv) {
    rt_utils::BenchmarkInput input("VdpuIndexHNSW Benchmark", "bench_vdpu_hnsw");

    faiss::vdpu::CommonBenchmarkOptions common_opts;
    common_opts.index_cache_path = "./vdpu_hnsw_index_cache.index";

    faiss::vdpu::HnswBenchmarkOptions hnsw_opts;
    hnsw_opts.graph_cache_path = "./hnsw_graph_cache.graph";

    faiss::vdpu::add_common_benchmark_options(input, common_opts, true);
    faiss::vdpu::add_hnsw_options(input, hnsw_opts);

    BENCHMARK_INPUT_PARSE(input, argc, argv);

    if (!faiss::vdpu::validate_cache_options(common_opts, hnsw_opts)) {
        return 1;
    }

    rt_utils::BenchmarkDataset<float> dataset;
    std::vector<faiss::idx_t> ground_truth;
    faiss::MetricType metric_type;

    if (!faiss::vdpu::prepare_benchmark_dataset(common_opts, dataset, ground_truth, metric_type)) {
        return 1;
    }

    rt_utils::BenchmarkOutput output;

    std::unique_ptr<faiss::Index> index(faiss::vdpu::try_load_cached_index(common_opts));
    bool skip_build = (index != nullptr);

    bool graph_loaded = false;
    if (!index) {
        faiss::vdpu::VdpuConfig vdpu_config;
        vdpu_config.vdpu_min_idset_size = common_opts.vdpu_min_idset_size;
        vdpu_config.vdpu_sw_reset = common_opts.vdpu_sw_reset;

        auto vdpu_index = std::make_unique<faiss::vdpu::VdpuIndexHNSW>(dataset.dimension, hnsw_opts.M, metric_type, vdpu_config);
        vdpu_index->hnsw.efConstruction = hnsw_opts.ef_construction;
        vdpu_index->hnsw.efSearch = hnsw_opts.ef_search;
        vdpu_index->hnsw.upper_beam = hnsw_opts.upper_beam;

        if (hnsw_opts.use_graph_cache) {
            graph_loaded = faiss::vdpu::load_hnsw_graph(*vdpu_index, hnsw_opts.graph_cache_path,
                                                         dataset.base_vectors.data(),
                                                         dataset.num_base);
        }

        skip_build = graph_loaded;
        index = std::move(vdpu_index);
    }

    if (!skip_build) {
        double build_time = 0.0;
        if (!faiss::vdpu::build_and_save_index(*index, dataset, common_opts, build_time)) {
            return 1;
        }
    }

    if (hnsw_opts.use_graph_cache && !skip_build) {
        auto* vdpu_index = dynamic_cast<faiss::vdpu::VdpuIndexHNSW*>(index.get());
        if (vdpu_index) {
            faiss::vdpu::save_hnsw_graph(*vdpu_index, hnsw_opts.graph_cache_path);
        }
    }

    auto result = faiss::vdpu::run_benchmark(*index, dataset, ground_truth, common_opts);
    faiss::vdpu::add_benchmark_result(output, result);

    output.print();

    return 0;
}
