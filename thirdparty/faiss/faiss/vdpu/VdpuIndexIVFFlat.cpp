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

namespace faiss {

VdpuIndexIVFFlat::VdpuIndexIVFFlat(
        Index* quantizer,
        size_t d,
        size_t nlist,
        MetricType metric,
        vdpu::VdpuConfig config)
        : vdpu::VdpuIndex<IndexIVFFlat>(config, quantizer, d, nlist, metric) {
    // VDPU initialization is handled by the base class
}

void VdpuIndexIVFFlat::add(idx_t n, const float* x) {
    // TODO: Need to implement this
    IndexIVFFlat::add(n, x);
}

void VdpuIndexIVFFlat::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    if (!is_vdpu_available()) {
        // Fallback to parent implementation
        IndexIVFFlat::search(n, x, k, distances, labels, params);
        return;
    }

    const IVFSearchParameters* ivf_params = nullptr;
    if (params) {
        ivf_params = dynamic_cast<const IVFSearchParameters*>(params);
        FAISS_THROW_IF_NOT_MSG(
                ivf_params, "IndexIVF params have incorrect type");
    }
    const size_t nprobe =
            std::min(nlist, ivf_params ? ivf_params->nprobe : this->nprobe);
    FAISS_THROW_IF_NOT(nprobe > 0);

    std::unique_ptr<idx_t[]> idx(new idx_t[n * nprobe]);
    std::unique_ptr<float[]> coarse_dis(new float[n * nprobe]);

    // Step 1: Coarse quantization - find nprobe nearest clusters
    // TODO: This could be accelerated with VDPU if quantizer is VdpuIndexFlat
    quantizer->search(
            n,
            x,
            nprobe,
            coarse_dis.get(),
            idx.get(),
            ivf_params ? ivf_params->quantizer_params : nullptr);

    // Step 2: VDPU optimization is handled automatically by
    // VdpuDistanceComputer (automatic VDPU memory management and CPU fallback
    // when needed)

    // Prefetch for traditional CPU execution
    invlists->prefetch_lists(idx.get(), n * nprobe);

    // Step 3: Fine search within selected clusters
    // VDPU acceleration happens here via VdpuInvertedListScanner::scan_codes
    search_preassigned(
            n,
            x,
            k,
            idx.get(),
            coarse_dis.get(),
            distances,
            labels,
            false,
            ivf_params);
}

void VdpuIndexIVFFlat::search_preassigned(
        idx_t n,
        const float* x,
        idx_t k,
        const idx_t* keys,
        const float* coarse_dis,
        float* distances,
        idx_t* labels,
        bool store_pairs,
        const IVFSearchParameters* params,
        IndexIVFStats* ivf_stats) const {
    // Delegate to base IndexIVF implementation
    // The VDPU acceleration occurs automatically through:
    // 1. get_InvertedListScanner() returns VdpuInvertedListScanner
    // 2. VdpuInvertedListScanner::scan_codes() uses VDPU for distance
    // computation
    // 3. VdpuDistanceComputer handles VDPU/CPU fallback internally

    // TODO: Could add VDPU-specific optimizations here such as:
    // - Batch processing multiple queries
    // - Custom list scanning order based on VDPU memory layout
    // - Direct VDPU memory access for codes instead of copying

    IndexIVFFlat::search_preassigned(
            n,
            x,
            k,
            keys,
            coarse_dis,
            distances,
            labels,
            store_pairs,
            params,
            ivf_stats);
}

void VdpuIndexIVFFlat::reset() {
    IndexIVFFlat::reset();
    // Reset VDPU state if needed
}

DistanceComputer* VdpuIndexIVFFlat::get_distance_computer() const {
    // Note(roydh): Return a new VdpuDistanceComputer instance for external use
    // This follows the pattern of other Index implementations
    return new vdpu::VdpuDistanceComputer(this, vdpu_.get());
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

size_t VdpuInvertedListScanner::scan_codes(
        size_t n,
        const uint8_t* codes,
        const float* code_norms,
        const idx_t* ids,
        float* distances,
        idx_t* labels,
        size_t k,
        size_t& scan_cnt) const {
    const float* vectors = reinterpret_cast<const float*>(codes);
    size_t nup = 0;

    // Distance calculation using VdpuDistanceComputer
    // (internal VDPU acceleration attempt with automatic CPU fallback when
    // needed)
    for (size_t i = 0; i < n; i++) {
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
            nup++;
        } else if (keep_max && dis > distances[0]) {
            minheap_replace_top(k, distances, labels, dis, ids[i]);
            nup++;
        }
        scan_cnt++;
    }
    return nup;
}

} // namespace faiss