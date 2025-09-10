#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/utils/Heap.h>
#include <faiss/vdpu/VdpuIndexFlat.h>
#include <faiss/vdpu/VdpuIndexIVFFlat.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <vdpu_interface.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <queue>
#include <set>
#include <stdexcept>
#include <thread>

namespace faiss::vdpu {

VdpuIndexIVFFlat::VdpuIndexIVFFlat(
        Index* quantizer,
        std::size_t d,
        std::size_t nlist,
        MetricType metric,
        VdpuConfig config)
        : VdpuIndex<IndexIVFFlat>(std::move(config), quantizer, d, nlist, metric) {
    // VDPU initialization is handled by the base class
}

void VdpuIndexIVFFlat::add(idx_t vector_count, const float* vectors) {
    add_vectors_to_vdpu_mem(vector_count, vectors, ntotal);
    IndexIVFFlat::add(vector_count, vectors); // add base ntotal to xids
}

void VdpuIndexIVFFlat::search(
        idx_t query_count,
        const float* query_vectors,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    if (!is_vdpu_available()) {
        // Fallback to parent implementation
        IndexIVFFlat::search(query_count, query_vectors, k, distances, labels, params);
        return;
    }

    const IVFSearchParameters* ivf_params = nullptr;
    if (params) {
        ivf_params = dynamic_cast<const IVFSearchParameters*>(params);
        FAISS_THROW_IF_NOT_MSG(
                ivf_params, "IndexIVF params have incorrect type");
    }
    const std::size_t nprobe =
            std::min(nlist, ivf_params ? ivf_params->nprobe : this->nprobe);
    FAISS_THROW_IF_NOT(nprobe > 0);

    std::unique_ptr<idx_t[]> centroid_index(new idx_t[query_count * nprobe]);
    std::unique_ptr<float[]> centroid_distances(new float[query_count * nprobe]);

    // Step 1: find nearest clusters (use VDPU index for VDPU acceleration)
    quantizer->search(
            query_count,
            query_vectors,
            nprobe,
            centroid_distances.get(),
            centroid_index.get(),
            ivf_params ? ivf_params->quantizer_params : nullptr);

    // Step 2: Fine search within selected clusters
    // VDPU acceleration happens here via VdpuInvertedListScanner::scan_codes
    search_preassigned(
            query_count,
            query_vectors,
            k,
            centroid_index.get(),
            centroid_distances.get(),
            distances,
            labels,
            false,
            ivf_params);
}

void VdpuIndexIVFFlat::search_preassigned(
        idx_t query_count,
        const float* query_vectors,
        idx_t k,
        const idx_t* centroid_index,
        const float* centroid_distances,
        float* distances,
        idx_t* labels,
        bool store_pairs,
        const IVFSearchParameters* params,
        IndexIVFStats* ivf_stats) const {
    
    const std::size_t nprobe = std::min(nlist, params->nprobe);

    std::size_t query_size_per_thread = query_count / kMaxThread;
    std::vector<std::thread> search_threads;
    search_threads.reserve(kMaxThread);
    
    for (std::size_t i = 0; i < kMaxThread; ++i) {
        std::size_t start_idx = i * query_size_per_thread;
        std::size_t end_idx = start_idx + query_size_per_thread;
        if (i == kMaxThread - 1) {
            end_idx = query_count;
        }

        search_threads.emplace_back([start_idx, end_idx, distances, labels, query_vectors, centroid_index, nprobe, k, this]() {
            for (std::size_t query_idx = start_idx; query_idx < end_idx; ++query_idx) {
                const float* query_ptr = query_vectors + query_idx * d;
                auto results = search_in_cluster(query_ptr, d, centroid_index + query_idx * nprobe, nprobe);
                
                // Write results directly to output arrays
                std::size_t result_count = std::min(results.size(), static_cast<std::size_t>(k));
                std::size_t output_offset = query_idx * k;
                
                // Fill with actual results
                for (std::size_t result_idx = 0; result_idx < result_count; ++result_idx) {
                    distances[output_offset + result_idx] = results[result_idx].second;
                    labels[output_offset + result_idx] = results[result_idx].first;
                }
            }
        });
    }

    // Wait for all threads to complete
    for (auto& thread : search_threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
}

std::vector<std::pair<std::size_t, float>> VdpuIndexIVFFlat::search_in_cluster(
        const float* query,
        std::size_t query_dim,
        const idx_t* centroid_index_ptr,
        std::size_t centroid_index_size) const {

    // Pre-calculate total size needed for memory allocation
    std::size_t total_size = 0;
    for (std::size_t i = 0; i < centroid_index_size; ++i) {
        const std::size_t centroid = centroid_index_ptr[i];
        const std::size_t segment_count = invlists->get_segment_num(centroid);
        for (std::size_t segment_index = 0; segment_index < segment_count; ++segment_index) {
            total_size += invlists->get_segment_size(centroid, segment_index);
        }
    }

    // Reserve and resize memory once
    std::vector<std::size_t> search_index;
    search_index.resize(total_size);  // Resize instead of reserve for direct copying
    std::size_t offset = 0;

    // Collect all indices using direct copy
    for (std::size_t i = 0; i < centroid_index_size; ++i) { // for each centroid
        const std::size_t centroid = centroid_index_ptr[i];
        const std::size_t segment_count = invlists->get_segment_num(centroid);
        for (std::size_t segment_index = 0; segment_index < segment_count; ++segment_index) { // for each segment in the centroid
            const std::size_t segment_size = invlists->get_segment_size(centroid, segment_index);
            const std::size_t segment_offset = invlists->get_segment_offset(centroid, segment_index);

            InvertedLists::ScopedIds sids(invlists, centroid, segment_offset);
            const idx_t* ids = sids.get();
            if (ids != nullptr) {
                std::copy_n(ids, segment_size, search_index.begin() + offset);
                offset += segment_size;
            }
        }
    }
    std::vector<float> query_vector(query, query + query_dim);
    return vdpu_distance_computer->calculate_distance(query_vector, search_index);
}

void VdpuIndexIVFFlat::reset() {
    IndexIVFFlat::reset();
    // Reset VDPU state if needed
}

/**
 * @brief Add all vectors from inverted lists to VDPU memory in ID-sorted order.
 *
 * Collects vectors from all inverted lists, sorts them by vector ID (0,1,2,...),
 * and uploads to VDPU memory in a single batch operation for optimal performance.
 */
void VdpuIndexIVFFlat::add_invlists_vectors_to_vdpu_mem() {
    if (!vdpu_ || !invlists) {
        FAISS_THROW_MSG("VDPU or invlists not initialized");
    }

    // Note(yoochan.kim): Collect ID-vector pairs for sorting by ID before VDPU upload
    std::vector<std::pair<idx_t, const float*>> id_vector_pairs;
    id_vector_pairs.resize(ntotal);

    std::size_t idx = 0;
    for (std::size_t list_id = 0; list_id < nlist; ++list_id) {
        if (const auto list_size = invlists->list_size(list_id); list_size > 0) {
            const auto* codes = invlists->get_codes(list_id);
            const auto* ids = invlists->get_ids(list_id);
            if (!codes || !ids) {
                FAISS_THROW_MSG("Invalid codes or ids pointer");
            }

            const auto* vectors = reinterpret_cast<const float*>(codes);
            for (std::size_t i = 0; i < list_size; ++i) {
                id_vector_pairs[idx++] = {ids[i], vectors + i * d};
            }
        }
    }

    std::sort(id_vector_pairs.begin(), id_vector_pairs.end());

    // Note(yoochan.kim): Copy vectors in ID-sorted order for atomicity and minimal VDPU call overhead
    std::vector<float> all_vectors;
    all_vectors.resize(ntotal * d);
    std::size_t offset = 0;
    for (const auto& [id, vector_ptr] : id_vector_pairs) {
        // TODO(yoochan.kim): Consider moving data into vdpu and deleting it from host memory
        std::copy(vector_ptr, vector_ptr + d, all_vectors.data() + offset);
        offset += d;
    }

    if (!all_vectors.empty()) {
        add_vectors_to_vdpu_mem(ntotal, all_vectors.data(), 0);
    }
}


faiss::DistanceComputer* VdpuIndexIVFFlat::get_distance_computer() const {
    // Note(roydh): Return a new VdpuDistanceComputer instance for external use
    // This follows the pattern of other Index implementations
    return new VdpuDistanceComputer(this, vdpu_.get());
}

InvertedListScanner* VdpuIndexIVFFlat::get_InvertedListScanner(
        bool store_pairs,
        const IDSelector* sel,
        const IVFSearchParameters* params) const {
    return new VdpuInvertedListScanner(this, store_pairs, sel);
}

VdpuInvertedListScanner::VdpuInvertedListScanner(
        const VdpuIndexIVFFlat* index,
        bool store_pairs,
        const IDSelector* sel)
        : InvertedListScanner(store_pairs, sel), index(index) {
    code_size = index->code_size;
    keep_max = (index->metric_type == METRIC_INNER_PRODUCT);
}

void VdpuInvertedListScanner::set_query(const float* query_vector) {
    query_vec.assign(query_vector, query_vector + index->d);

    // Use VdpuIndex's distance computer (already initialized)
    if (index->vdpu_distance_computer) {
        index->vdpu_distance_computer->set_query(query_vec.data());
    }
}

void VdpuInvertedListScanner::set_list(
        idx_t list_no_arg,
        float coarse_dis_arg) {
    list_no = list_no_arg;
    coarse_dis = coarse_dis_arg;
}

float VdpuInvertedListScanner::distance_to_code(const uint8_t* code) const {
    // VdpuDistanceComputer handles all fallback processing
    // (automatic CPU fallback when VDPU acceleration fails)
    if (index->vdpu_distance_computer) {
        return index->vdpu_distance_computer->calculate_distance_faiss(
                query_vec.data(),
                reinterpret_cast<const float*>(code),
                index->d,
                index->metric_type == METRIC_INNER_PRODUCT);
    }

    // Fallback to default IndexIVFFlat behavior only when VdpuDistanceComputer
    // is unavailable
    FAISS_THROW_MSG("VdpuDistanceComputer not available");
}

std::size_t VdpuInvertedListScanner::scan_codes(
        std::size_t n,
        const uint8_t* codes,
        const float* code_norms,
        const idx_t* ids,
        float* distances,
        idx_t* labels,
        std::size_t k,
        std::size_t& scan_cnt) const {
    const float* vectors = reinterpret_cast<const float*>(codes);
    std::size_t nup = 0;

    // Distance calculation using VdpuDistanceComputer
    // (internal VDPU acceleration attempt with automatic CPU fallback when
    // needed)
    for (std::size_t i = 0; i < n; ++i) {
        if (sel && !sel->is_member(ids[i])) {
            continue;
        }

        const float* vec = vectors + i * index->d;
        float dis = 0.0f;

        // VdpuDistanceComputer handles all fallback processing
        if (index->vdpu_distance_computer) {
            dis = index->vdpu_distance_computer->calculate_distance_faiss(
                    query_vec.data(),
                    vec,
                    index->d,
                    index->metric_type == METRIC_INNER_PRODUCT);
        } else {
            FAISS_THROW_MSG("VdpuDistanceComputer not available");
        }

        // Apply normalization if needed
        if (code_norms && index->metric_type == METRIC_INNER_PRODUCT) {
            dis /= code_norms[i];
        }

        // Update heap
        if (!keep_max && dis < distances[0]) {
            maxheap_replace_top(k, distances, labels, dis, ids[i]);
            ++nup;
        } else if (keep_max && dis > distances[0]) {
            minheap_replace_top(k, distances, labels, dis, ids[i]);
            ++nup;
        }
        ++scan_cnt;
    }
    return nup;
}

} // namespace faiss::vdpu