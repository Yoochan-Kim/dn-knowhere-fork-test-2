#include <faiss/vdpu/VdpuIndexIVFFlat.h>
#include <faiss/vdpu/VdpuIndexFlat.h>
#include "common.h"
#include "common_ivf.h"

int main(int argc, char** argv) {
    rt_utils::BenchmarkInput input("VdpuIndexIVFFlat Benchmark", "bench_vdpu_ivfflat");

    faiss::vdpu::CommonBenchmarkOptions common_opts;
    common_opts.index_cache_path = "./vdpu_ivfflat_index_cache.index";

    faiss::vdpu::IvfBenchmarkOptions ivf_opts;

    faiss::vdpu::add_common_benchmark_options(input, common_opts, true);
    faiss::vdpu::add_ivf_options(input, ivf_opts);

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

        auto quantizer = std::make_unique<faiss::vdpu::VdpuIndexFlat>(
            0, ivf_opts.nlist, vdpu_config, dataset.dimension, metric_type);

        auto vdpu_index = std::make_unique<faiss::vdpu::VdpuIndexIVFFlat>(quantizer.get(), dataset.dimension, ivf_opts.nlist, metric_type, vdpu_config);
        vdpu_index->quantizer = quantizer.release();
        vdpu_index->own_fields = true;
        vdpu_index->nprobe = ivf_opts.nprobe;
        index = std::move(vdpu_index);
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
