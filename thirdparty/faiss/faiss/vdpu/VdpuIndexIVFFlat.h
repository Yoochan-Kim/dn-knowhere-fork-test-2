/**
 * @file VdpuIndexIVFFlat.h
 * @brief VDPU-accelerated IVF index
 *
 * Provides VDPU acceleration while maintaining full compatibility with existing
 * faiss::IndexIVF
 */

#pragma once

#include <faiss/IndexIVFFlat.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndex.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>

namespace faiss::vdpu {

struct DistanceComputer;

class VdpuIndexIVFFlat : public VdpuIndex<IndexIVFFlat> {
    friend struct VdpuInvertedListScanner; // Allow access to private members

   public:
    VdpuIndexIVFFlat() : VdpuIndex<IndexIVFFlat>() {}

    explicit VdpuIndexIVFFlat(
            Index* quantizer,
            size_t d,
            size_t nlist,
            MetricType metric,
            VdpuConfig config);

    void add(idx_t n, const float* x) override;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void search_preassigned(
            idx_t n,
            const float* x,
            idx_t k,
            const idx_t* keys,
            const float* coarse_dis,
            float* distances,
            idx_t* labels,
            bool store_pairs,
            const IVFSearchParameters* params = nullptr,
            IndexIVFStats* ivf_stats = nullptr) const override;

    faiss::DistanceComputer* get_distance_computer() const override;

    InvertedListScanner* get_InvertedListScanner(
            bool store_pairs = false,
            const IDSelector* sel = nullptr,
            const IVFSearchParameters* params = nullptr) const override;

    void reset() override;

    void add_invlists_vectors_to_vdpu_mem();

private:
    std::vector<std::pair<std::size_t, float>> search_in_cluster(
            const float* query,
            size_t query_dim,
            const idx_t* centroid_index,
            std::size_t centroid_index_size,
            std::size_t k) const;

};

struct VdpuInvertedListScanner : InvertedListScanner {
    const VdpuIndexIVFFlat* index;
    std::vector<float> query_vec;
    float coarse_dis;

    VdpuInvertedListScanner(
            const VdpuIndexIVFFlat* index,
            bool store_pairs = false,
            const IDSelector* sel = nullptr);

    void set_query(const float* query_vector) override;
    void set_list(idx_t list_no, float coarse_dis) override;
    float distance_to_code(const uint8_t* code) const override;

    size_t scan_codes(
            size_t n,
            const uint8_t* codes,
            const float* code_norms,
            const idx_t* ids,
            float* distances,
            idx_t* labels,
            size_t k,
            size_t& scan_cnt) const override;

    virtual ~VdpuInvertedListScanner() = default;
};

} // namespace faiss::vdpu
