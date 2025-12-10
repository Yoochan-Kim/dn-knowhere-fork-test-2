#pragma once

#include <rt_utils/benchmark_utils.h>

namespace faiss::vdpu {

/**
 * @brief IVF-specific benchmark options.
 */
struct IvfBenchmarkOptions {
    int nlist = 256;
    int nprobe = 64;
};

/**
 * @brief Add IVF-specific CLI options to input parser.
 * @param input BenchmarkInput parser to add options to
 * @param options IVF benchmark options struct
 */
inline void add_ivf_options(
        rt_utils::BenchmarkInput& input,
        IvfBenchmarkOptions& options) {

    input.add_option("--nlist", options.nlist, "IVF nlist parameter")->check(rt_utils::PositiveNumber);
    input.add_option("--nprobe", options.nprobe, "IVF nprobe parameter")->check(rt_utils::PositiveNumber);
}

} // namespace faiss::vdpu
