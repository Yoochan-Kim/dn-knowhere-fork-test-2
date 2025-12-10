#include <faiss/vdpu/VdpuIndexFlat.h>
#include "common.h"

int main(int argc, char** argv) {
    rt_utils::BenchmarkInput input("VdpuIndexFlat Benchmark", "bench_vdpu_flat");

    faiss::vdpu::CommonBenchmarkOptions common_opts;
    common_opts.index_cache_path = "./vdpu_flat_index_cache.index";
    common_opts.vdpu_min_idset_size = 32;

    faiss::vdpu::add_common_benchmark_options(input, common_opts, true);

    BENCHMARK_INPUT_PARSE(input, argc, argv);

    rt_utils::BenchmarkDataset<float> dataset;
    std::vector<faiss::idx_t> ground_truth;
    faiss::MetricType metric_type;

    if (!faiss::vdpu::prepare_benchmark_dataset(common_opts, dataset, ground_truth, metric_type)) {
        return 1;
    }

    rt_utils::BenchmarkOutput output;

    std::unique_ptr<faiss::Index> index(faiss::vdpu::try_load_cached_index(common_opts));
    bool skip_build = (index != nullptr);

    if (!index) {
        faiss::vdpu::VdpuConfig vdpu_config;
        vdpu_config.vdpu_min_idset_size = common_opts.vdpu_min_idset_size;
        vdpu_config.vdpu_sw_reset = common_opts.vdpu_sw_reset;

        index = std::make_unique<faiss::vdpu::VdpuIndexFlat>(dataset.dimension, metric_type, vdpu_config);
    }

    if (!skip_build) {
        double build_time = 0.0;
        if (!faiss::vdpu::build_and_save_index(*index, dataset, common_opts, build_time)) {
            return 1;
        }
    }

    auto result = faiss::vdpu::run_benchmark(*index, dataset, ground_truth, common_opts);
    faiss::vdpu::add_benchmark_result(output, result);

    output.print();

    return 0;
}
