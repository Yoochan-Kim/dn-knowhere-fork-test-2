#pragma once

#include <faiss/IndexHNSW.h>
#include <faiss/IndexFlat.h>
#include <faiss/vdpu/VdpuIndexHNSW.h>
#include <faiss/vdpu/VdpuIndexNSW.h>
#include <fstream>
#include <iostream>
#include <string>
#include <cstring>
#include <rt_utils/benchmark_utils.h>

namespace faiss::vdpu {

struct CommonBenchmarkOptions;

// Constants
constexpr uint32_t HNSW_GRAPH_MAGIC = 0x484E5357;  // "HNSW" in hex
constexpr uint32_t HNSW_GRAPH_VERSION = 1;

/**
 * @brief HNSW-specific benchmark options.
 */
struct HnswBenchmarkOptions {
    int M = 64;
    int ef_construction = 200;
    int ef_search = 200;
    int upper_beam = 1;

    // Graph caching
    bool use_graph_cache = false;
    std::string graph_cache_path;
};

// Helper functions for binary I/O
template<typename T>
inline bool write_value(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    return out.good();
}

template<typename T>
inline bool write_vector(std::ofstream& out, const std::vector<T>& vec) {
    size_t size = vec.size();
    if (!write_value(out, size)) {
        return false;
    }
    if (size > 0) {
        out.write(reinterpret_cast<const char*>(vec.data()), size * sizeof(T));
    }
    return out.good();
}

template<typename T>
inline bool read_value(std::ifstream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    return in.good();
}

template<typename T>
inline bool read_vector(std::ifstream& in, std::vector<T>& vec) {
    size_t size;
    if (!read_value(in, size)) {
        return false;
    }
    if (size > 0) {
        vec.resize(size);
        in.read(reinterpret_cast<char*>(vec.data()), size * sizeof(T));
    }
    return in.good();
}

// Write HNSW metadata and parameters
inline bool write_hnsw_metadata(std::ofstream& out, const faiss::IndexHNSW& index) {
    const auto& hnsw = index.hnsw;

    return write_value(out, index.d) &&
           write_value(out, index.ntotal) &&
           write_value(out, index.metric_type) &&
           write_value(out, hnsw.max_level) &&
           write_value(out, hnsw.entry_point) &&
           write_value(out, hnsw.efConstruction) &&
           write_value(out, hnsw.efSearch) &&
           write_value(out, hnsw.upper_beam);
}

// Write HNSW graph structure
inline bool write_hnsw_structure(std::ofstream& out, const faiss::HNSW& hnsw) {
    if (!write_vector(out, hnsw.assign_probas) ||
        !write_vector(out, hnsw.cum_nneighbor_per_level) ||
        !write_vector(out, hnsw.levels) ||
        !write_vector(out, hnsw.offsets)) {
        return false;
    }

    // Handle MaybeOwnedVector<storage_idx_t> for neighbors
    size_t neighbors_size = hnsw.neighbors.size();
    if (!write_value(out, neighbors_size)) {
        return false;
    }
    if (neighbors_size > 0) {
        out.write(reinterpret_cast<const char*>(hnsw.neighbors.data()),
                  neighbors_size * sizeof(HNSW::storage_idx_t));
    }
    return out.good();
}

// Read and validate HNSW metadata
inline bool read_hnsw_metadata(std::ifstream& in, const faiss::IndexHNSW& index,
                                faiss::idx_t expected_num_vectors) {
    int saved_d;
    faiss::idx_t saved_ntotal;
    MetricType saved_metric;

    if (!read_value(in, saved_d) ||
        !read_value(in, saved_ntotal) ||
        !read_value(in, saved_metric)) {
        std::cerr << "Failed to read metadata" << std::endl;
        return false;
    }

    if (saved_d != index.d) {
        std::cerr << "Dimension mismatch: saved=" << saved_d
                  << ", index=" << index.d << std::endl;
        return false;
    }
    if (saved_ntotal != expected_num_vectors) {
        std::cerr << "Vector count mismatch: saved=" << saved_ntotal
                  << ", provided=" << expected_num_vectors << std::endl;
        return false;
    }
    if (saved_metric != index.metric_type) {
        std::cerr << "Metric type mismatch" << std::endl;
        return false;
    }

    return true;
}

// Read HNSW parameters
inline bool read_hnsw_parameters(std::ifstream& in, faiss::HNSW& hnsw) {
    return read_value(in, hnsw.max_level) &&
           read_value(in, hnsw.entry_point) &&
           read_value(in, hnsw.efConstruction) &&
           read_value(in, hnsw.efSearch) &&
           read_value(in, hnsw.upper_beam);
}

// Read HNSW graph structure
inline bool read_hnsw_structure(std::ifstream& in, faiss::HNSW& hnsw) {
    if (!read_vector(in, hnsw.assign_probas) ||
        !read_vector(in, hnsw.cum_nneighbor_per_level) ||
        !read_vector(in, hnsw.levels) ||
        !read_vector(in, hnsw.offsets)) {
        return false;
    }

    // Handle MaybeOwnedVector<storage_idx_t> for neighbors
    size_t neighbors_size;
    if (!read_value(in, neighbors_size)) {
        return false;
    }
    if (neighbors_size > 0) {
        hnsw.neighbors.resize(neighbors_size);
        in.read(reinterpret_cast<char*>(hnsw.neighbors.data()),
                neighbors_size * sizeof(HNSW::storage_idx_t));
    }
    return in.good();
}

// Inject vectors directly into storage
inline bool inject_vectors_to_storage(faiss::IndexHNSW& index,
                                      const float* base_vectors,
                                      faiss::idx_t num_vectors) {
    auto* storage = dynamic_cast<faiss::IndexFlat*>(index.storage);
    if (!storage) {
        std::cerr << "Storage is not IndexFlat type" << std::endl;
        return false;
    }

    size_t code_size = storage->code_size;
    storage->codes.resize(num_vectors * code_size);
    std::memcpy(storage->codes.data(), base_vectors, num_vectors * code_size);
    storage->ntotal = num_vectors;
    index.ntotal = num_vectors;

    // VDPU-specific: transfer vectors to VDPU memory if this is VdpuIndexHNSW or VdpuIndexNSW
    auto* vdpu_hnsw = dynamic_cast<faiss::vdpu::VdpuIndexHNSW*>(&index);
    auto* vdpu_nsw = dynamic_cast<faiss::vdpu::VdpuIndexNSW*>(&index);

    if (vdpu_hnsw) {
        vdpu_hnsw->add_vectors_to_vdpu_mem(storage->ntotal, storage->get_xb(), 0);
    } else if (vdpu_nsw) {
        vdpu_nsw->add_vectors_to_vdpu_mem(storage->ntotal, storage->get_xb(), 0);
    }

    return true;
}

/**
 * @brief Save only the HNSW graph structure to a binary file.
 *
 * This function saves only the graph topology (levels, offsets, neighbors, entry_point)
 * without saving the vector data, significantly reducing file size.
 *
 * @param index The HNSW index to save (IndexHNSW, VdpuIndexHNSW, or derived type)
 * @param path Path to the output file
 * @return true if successful, false otherwise
 */
inline bool save_hnsw_graph(const faiss::IndexHNSW& index, const std::string& path) {
    try {
        std::ofstream out(path, std::ios::binary);
        if (!out.is_open()) {
            std::cerr << "Failed to open file for writing: " << path << std::endl;
            return false;
        }

        bool success = write_value(out, HNSW_GRAPH_MAGIC) &&
                       write_value(out, HNSW_GRAPH_VERSION) &&
                       write_hnsw_metadata(out, index) &&
                       write_hnsw_structure(out, index.hnsw);

        if (success) {
            std::cout << "Graph saved: " << path << std::endl;
        }
        return success;

    } catch (const std::exception& e) {
        std::cerr << "Exception while saving HNSW graph: " << e.what() << std::endl;
        return false;
    }
}

/**
 * @brief Load HNSW graph structure and inject base vectors directly.
 *
 * This function loads the graph topology from a file and directly injects
 * the base vectors into storage without calling add(), enabling complete
 * build phase skip with only fast memcpy operation.
 *
 * @param index The HNSW index to load into (must be pre-constructed with correct params)
 * @param graph_path Path to the saved graph file
 * @param base_vectors Base vector data in row-major format
 * @param num_vectors Number of vectors to inject
 * @return true if successful, false otherwise
 */
inline bool load_hnsw_graph(faiss::IndexHNSW& index,
                            const std::string& graph_path,
                            const float* base_vectors,
                            faiss::idx_t num_vectors) {
    try {
        std::ifstream in(graph_path, std::ios::binary);
        if (!in.is_open()) {
            std::cerr << "Failed to open file for reading: " << graph_path << std::endl;
            return false;
        }

        uint32_t magic;
        uint32_t version;
        if (!read_value(in, magic) || !read_value(in, version)) {
            std::cerr << "Failed to read file header" << std::endl;
            return false;
        }

        if (magic != HNSW_GRAPH_MAGIC) {
            std::cerr << "Invalid file format (magic number mismatch)" << std::endl;
            return false;
        }

        if (version != HNSW_GRAPH_VERSION) {
            std::cerr << "Unsupported file version: " << version << std::endl;
            return false;
        }

        if (!read_hnsw_metadata(in, index, num_vectors)) {
            return false;
        }

        if (!read_hnsw_parameters(in, index.hnsw)) {
            std::cerr << "Failed to read HNSW parameters" << std::endl;
            return false;
        }

        if (!read_hnsw_structure(in, index.hnsw)) {
            std::cerr << "Failed to read HNSW structure" << std::endl;
            return false;
        }

        if (!inject_vectors_to_storage(index, base_vectors, num_vectors)) {
            return false;
        }

        std::cout << "Graph loaded: " << graph_path << " (build skipped)" << std::endl;
        return true;

    } catch (const std::exception& e) {
        std::cerr << "Exception while loading HNSW graph: " << e.what() << std::endl;
        return false;
    }
}

/**
 * @brief Add HNSW-specific CLI options to input parser.
 * @param input BenchmarkInput parser to add options to
 * @param options HNSW benchmark options struct
 */
inline void add_hnsw_options(
        rt_utils::BenchmarkInput& input,
        HnswBenchmarkOptions& options) {

    input.add_option("--M", options.M, "HNSW M parameter")->check(rt_utils::PositiveNumber);
    input.add_option("--ef_construction", options.ef_construction, "HNSW efConstruction parameter")->check(rt_utils::PositiveNumber);
    input.add_option("--ef_search", options.ef_search, "HNSW efSearch parameter")->check(rt_utils::PositiveNumber);
    input.add_option("--upper_beam", options.upper_beam, "HNSW upper beam parameter")->check(rt_utils::PositiveNumber);
    input.add_option("--use_graph_cache", options.use_graph_cache, "Enable graph caching (save/load pre-built HNSW graph)");
    input.add_option("--graph_cache_path", options.graph_cache_path, "Path to graph cache file");
}

/**
 * @brief Validate that index_cache and graph_cache are not used simultaneously.
 * @param common_opts Common benchmark options
 * @param hnsw_opts HNSW benchmark options
 * @return true if validation passes (not both enabled), false otherwise
 */
inline bool validate_cache_options(
        const CommonBenchmarkOptions& common_opts,
        const HnswBenchmarkOptions& hnsw_opts) {
    if (common_opts.use_index_cache && hnsw_opts.use_graph_cache) {
        std::cerr << "Error: --use_index_cache and --use_graph_cache cannot be used simultaneously" << std::endl;
        return false;
    }
    return true;
}

} // namespace faiss::vdpu