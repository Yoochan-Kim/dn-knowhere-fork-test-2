#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/utils/Heap.h>
#include <faiss/vdpu/VdpuIndexFlat.h>
#include <faiss/vdpu/VdpuIndexIVFFlat.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <vdpu_interface.h>
#include <cstring>
namespace faiss::vdpu {

VdpuIndexIVFFlat::VdpuIndexIVFFlat(
        VdpuIndexFlat* quantizer,
        std::size_t d,
        std::size_t nlist,
        MetricType metric,
        const VdpuConfig& config)
        : VdpuIndex<IndexIVFFlat>(
                nlist,                                 // vdpu_offset_start
                AUTO_CAPACITY,                         // auto capacity for IVF data
                config,                                // VdpuConfig (will be copied by base constructor)
                quantizer->get_weak_vdpu(),            // shared VDPU
                quantizer, d, nlist, metric) {         // Args for IndexIVFFlat
    // Transfer ownership from quantizer to this index
    quantizer->transfer_vdpu_ownership_to(*this);
}

void VdpuIndexIVFFlat::train(faiss::idx_t n, const float* x) {
    auto vdpu_quantizer = dynamic_cast<VdpuIndexFlat*>(quantizer);

    std::unique_ptr<IndexFlat> cpu_quantizer = nullptr;
    if (metric_type == METRIC_L2) {
        cpu_quantizer = std::make_unique<IndexFlatL2>(d);
    } else if (metric_type == METRIC_INNER_PRODUCT) {
        cpu_quantizer = std::make_unique<IndexFlatIP>(d);
    } else {
        FAISS_THROW_MSG("Unsupported metric type for VdpuIndexIVFFlat");
    }

    quantizer = cpu_quantizer.get();

    IndexIVFFlat::train(n, x);
    const float* centroids = cpu_quantizer->get_xb();
    quantizer = vdpu_quantizer;
    vdpu_quantizer->reset();  // Note(yoochan.kim): Required for retrain scenarios
    vdpu_quantizer->add(nlist, centroids);
}

void VdpuIndexIVFFlat::add(faiss::idx_t vector_count, const float* vectors) {
    add_vectors_to_vdpu_mem(vector_count, vectors);
    IndexIVFFlat::add(vector_count, vectors); // add base ntotal to xids
}

void VdpuIndexIVFFlat::search(
        faiss::idx_t query_count,
        const float* query_vectors,
        faiss::idx_t k,
        float* distances,
        faiss::idx_t* labels,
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

    std::vector<faiss::idx_t> centroid_indices(query_count * nprobe);
    std::vector<float> centroid_distances(query_count * nprobe);

    // Step 1: find nearest clusters (use VDPU index for VDPU acceleration)
    quantizer->search(
            query_count,
            query_vectors,
            nprobe,
            centroid_distances.data(),
            centroid_indices.data(),
            ivf_params ? ivf_params->quantizer_params : nullptr);

    // Step 2: Fine search within selected clusters
    // VDPU acceleration happens here via VdpuInvertedListScanner::scan_codes
    search_preassigned(
            query_count,
            query_vectors,
            k,
            centroid_indices.data(),
            centroid_distances.data(),
            distances,
            labels,
            false,
            ivf_params);
}

void VdpuIndexIVFFlat::search_preassigned(
        faiss::idx_t query_count,
        const float* query_vectors,
        faiss::idx_t k,
        const faiss::idx_t* centroid_indices,
        const float* centroid_distances,
        float* distances,
        faiss::idx_t* labels,
        bool store_pairs,
        const IVFSearchParameters* params,
        IndexIVFStats* ivf_stats) const {

    const std::size_t nprobe = std::min(nlist, params ? params->nprobe : this->nprobe);

    VdpuIndexParameters vdpu_params;
    vdpu_params.k = k;
    vdpu_params.sel = params ? params->sel : nullptr;

    search_thread_dispatcher(
            query_count,
            query_vectors,
            distances,
            labels,
            vdpu_params,
            [this, &centroid_indices, nprobe, k](const std::vector<float>& query_vector, [[maybe_unused]] const VdpuIndexParameters& vdpu_params_in, std::size_t query_idx) {
                return search_in_cluster(query_vector.data(), query_vector.size(), centroid_indices + query_idx * nprobe, nprobe, k);
            });
}

std::vector<std::pair<idx_t, float>> VdpuIndexIVFFlat::search_in_cluster(
        const float* query,
        std::size_t query_dim,
        const faiss::idx_t* centroid_index_ptr,
        std::size_t centroid_index_size,
        std::size_t k) const {

    // Pre-calculate total size needed for memory allocation
    idx_t total_size = 0;
    for (std::size_t i = 0; i < centroid_index_size; ++i) {
        const auto centroid = static_cast<std::size_t>(centroid_index_ptr[i]);
        const auto segment_count = invlists->get_segment_num(centroid);
        for (std::size_t segment_index = 0; segment_index < segment_count; ++segment_index) {
            total_size += invlists->get_segment_size(centroid, segment_index);
        }
    }

    // Reserve and resize memory once
    std::vector<idx_t> search_index;
    search_index.resize(total_size);
    idx_t offset = 0;

    // Collect all indices with type conversion from faiss::idx_t to vdpu::idx_t
    for (std::size_t i = 0; i < centroid_index_size; ++i) { // for each centroid
        const auto centroid = static_cast<std::size_t>(centroid_index_ptr[i]);
        const auto segment_count = invlists->get_segment_num(centroid);
        for (std::size_t segment_index = 0; segment_index < segment_count; ++segment_index) { // for each segment in the centroid
            const auto segment_size = invlists->get_segment_size(centroid, segment_index);
            const auto segment_offset = invlists->get_segment_offset(centroid, segment_index);

            InvertedLists::ScopedIds sids(invlists, centroid, segment_offset);
            const faiss::idx_t* faiss_ids = sids.get();
            if (faiss_ids != nullptr) {
                // Note(yoochan.kim): reinterpret_cast is safe here since both faiss::idx_t (int64_t) and
                // vdpu::idx_t (uint64_t) are 64-bit integers with identical memory layout
                const idx_t* vdpu_ids = reinterpret_cast<const idx_t*>(faiss_ids);
                std::copy_n(vdpu_ids, segment_size, search_index.begin() + offset);
                offset += segment_size;
            }
        }
    }
    const std::vector<float> query_vector(query, query + query_dim);
    auto results = get_vdpu_distance_computer()->calculate_distance(query_vector, search_index);
    results.resize(std::min(results.size(), k));
    return results;
}

/**
 * @brief Add all vectors from inverted lists to VDPU memory in ID-sorted order.
 *
 * Collects vectors from all inverted lists, sorts them by vector ID (0,1,2,...),
 * and uploads to VDPU memory in a single batch operation for optimal performance.
 */
void VdpuIndexIVFFlat::add_invlists_vectors_to_vdpu_mem(size_t vector_count, std::optional<size_t> start_idx) {
    FAISS_THROW_IF_MSG(!is_vdpu_available(), "VDPU not initialized");
    FAISS_THROW_IF_MSG(!invlists, "Invlists not initialized");
    FAISS_THROW_IF_MSG(vector_count == 0, "Vector count must be greater than 0");

    // Note(yoochan.kim): Collect ID-vector pairs for sorting by ID before VDPU upload
    std::vector<std::pair<idx_t, const float*>> id_vector_pairs;
    id_vector_pairs.resize(vector_count);

    std::size_t idx = 0;
    for (std::size_t list_id = 0; list_id < nlist; ++list_id) {
        if (const auto list_size = invlists->list_size(list_id); list_size > 0) {
            const auto* codes = invlists->get_codes(list_id);
            const auto* ids = invlists->get_ids(list_id);
            if (!codes || !ids) {
                FAISS_THROW_MSG("Invalid codes or ids pointer");
            }

            const auto* vectors = static_cast<const float*>(static_cast<const void*>(codes));
            for (auto i = 0; i < list_size; ++i) {
                id_vector_pairs[idx] = {ids[i], vectors + i * d};
                ++idx;
            }
        }
    }

    std::sort(id_vector_pairs.begin(), id_vector_pairs.end());

    // Note(yoochan.kim): Copy vectors in ID-sorted order for atomicity and minimal VDPU call overhead
    std::vector<float> all_vectors;
    all_vectors.resize(vector_count * d);
    std::size_t offset = 0;
    for (const auto& [id, vector_ptr] : id_vector_pairs) {
        // TODO(yoochan.kim): Consider moving data into vdpu and deleting it from host memory
        std::copy(vector_ptr, vector_ptr + d, all_vectors.data() + offset);
        offset += d;
    }

    if (!all_vectors.empty()) {
        add_vectors_to_vdpu_mem(vector_count, all_vectors.data(), start_idx);
    }
}



} // namespace faiss::vdpu