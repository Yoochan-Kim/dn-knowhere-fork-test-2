#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include "common.h"
#include "common_ivf.h"

int main(int argc, char** argv) {
    rt_utils::BenchmarkInput input("IndexIVFFlat Benchmark", "bench_ivfflat");

    faiss::vdpu::CommonBenchmarkOptions common_opts;
    common_opts.index_cache_path = "./ivfflat_index_cache.index";

    faiss::vdpu::IvfBenchmarkOptions ivf_opts;

    faiss::vdpu::add_common_benchmark_options(input, common_opts);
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
        auto quantizer = std::make_unique<faiss::IndexFlat>(dataset.dimension, metric_type);
        auto ivf_index = std::make_unique<faiss::IndexIVFFlat>(quantizer.get(), dataset.dimension, ivf_opts.nlist, metric_type);
        ivf_index->quantizer = quantizer.release();
        ivf_index->own_fields = true;
        ivf_index->nprobe = ivf_opts.nprobe;
        index = std::move(ivf_index);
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
