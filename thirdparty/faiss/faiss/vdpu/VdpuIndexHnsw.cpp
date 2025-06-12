#include <faiss/IndexFlat.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/vdpu/VdpuIndexHnsw.h>
#include <vdpu_interface.h>

#include <iostream>
#include <stdexcept>

namespace faiss {

namespace {

using MinimaxHeap = HNSW::MinimaxHeap;
using storage_idx_t = HNSW::storage_idx_t;
using NodeDistFarther = HNSW::NodeDistFarther;

DistanceComputer* storage_distance_computer(const Index* storage) {
    if (is_similarity_metric(storage->metric_type)) {
        return new NegativeDistanceComputer(storage->get_distance_computer());
    } else {
        return storage->get_distance_computer();
    }
}

// TODO: Needs to be optimised for VDPU
void hnsw_add_vertices(
        VdpuIndexHNSW& index_hnsw,
        size_t n0,
        size_t n,
        const float* x,
        bool verbose,
        bool preset_levels = false) {
    size_t d = index_hnsw.d;
    vdpu::VdpuHNSW& hnsw = index_hnsw.vdpu_hnsw;
    size_t ntotal = n0 + n;
    double t0 = getmillisecs();
    if (verbose) {
        std::cout << "VdpuIndexHNSW: hnsw_add_vertices: adding " << n
                  << " elements on top of " << n0
                  << " (preset_levels=" << preset_levels << ")" << std::endl;
    }

    if (n == 0) {
        return;
    }

    int max_level = hnsw.prepare_level_tab(n, preset_levels);

    if (verbose) {
        std::cout << "VdpuIndexHNSW: hnsw_add_vertices: max_level = "
                  << max_level << std::endl;
    }

    std::vector<omp_lock_t> locks(ntotal);
    for (int i = 0; i < ntotal; i++)
        omp_init_lock(&locks[i]);

    // add vectors from highest to lowest level
    std::vector<int> hist;
    std::vector<int> order(n);

    { // make buckets with vectors of the same level

        // build histogram
        for (int i = 0; i < n; i++) {
            storage_idx_t pt_id = i + n0;
            int pt_level = hnsw.levels[pt_id] - 1;
            while (pt_level >= hist.size())
                hist.push_back(0);
            hist[pt_level]++;
        }

        // accumulate
        std::vector<int> offsets(hist.size() + 1, 0);
        for (int i = 0; i < hist.size() - 1; i++) {
            offsets[i + 1] = offsets[i] + hist[i];
        }

        // bucket sort
        for (int i = 0; i < n; i++) {
            storage_idx_t pt_id = i + n0;
            int pt_level = hnsw.levels[pt_id] - 1;
            order[offsets[pt_level]++] = pt_id;
        }
    }

    idx_t check_period = InterruptCallback::get_period_hint(
            max_level * index_hnsw.d * hnsw.efConstruction);

    { // perform add
        RandomGenerator rng2(789);

        int i1 = n;

        for (int pt_level = hist.size() - 1;
             pt_level >= !index_hnsw.init_level0;
             pt_level--) {
            int i0 = i1 - hist[pt_level];

            if (verbose) {
                printf("Adding %d elements at level %d\n", i1 - i0, pt_level);
            }

            // random permutation to get rid of dataset order bias
            for (int j = i0; j < i1; j++)
                std::swap(order[j], order[j + rng2.rand_int(i1 - j)]);

            bool interrupt = false;

#pragma omp parallel if (i1 > i0 + 100)
            {
                VisitedTable vt(ntotal);

                // std::unique_ptr<DistanceComputer> dis(
                //         storage_distance_computer(index_hnsw.storage));

                std::unique_ptr<DistanceComputer> dis(
                        index_hnsw.get_distance_computer());

                int prev_display =
                        verbose && omp_get_thread_num() == 0 ? 0 : -1;
                size_t counter = 0;

                // here we should do schedule(dynamic) but this segfaults for
                // some versions of LLVM. The performance impact should not be
                // too large when (i1 - i0) / num_threads >> 1
#pragma omp for schedule(static)
                for (int i = i0; i < i1; i++) {
                    storage_idx_t pt_id = order[i];
                    dis->set_query(x + (pt_id - n0) * d);

                    // cannot break
                    if (interrupt) {
                        continue;
                    }

                    hnsw.add_with_locks(
                            *dis,
                            pt_level,
                            pt_id,
                            locks,
                            vt,
                            index_hnsw.keep_max_size_level0 && (pt_level == 0));

                    if (prev_display >= 0 && i - i0 > prev_display + 10000) {
                        prev_display = i - i0;
                        printf("  %d / %d\r", i - i0, i1 - i0);
                        fflush(stdout);
                    }
                    if (counter % check_period == 0) {
                        if (InterruptCallback::is_interrupted()) {
                            interrupt = true;
                        }
                    }
                    counter++;
                }
            }
            if (interrupt) {
                FAISS_THROW_MSG("computation interrupted");
            }
            i1 = i0;
        }
        if (index_hnsw.init_level0) {
            FAISS_ASSERT(i1 == 0);
        } else {
            FAISS_ASSERT((i1 - hist[0]) == 0);
        }
    }
    if (verbose) {
        printf("Done in %.3f ms\n", getmillisecs() - t0);
    }

    for (int i = 0; i < ntotal; i++) {
        omp_destroy_lock(&locks[i]);
    }
}

template <class BlockResultHandler>
void hnsw_search(
        const VdpuIndexHNSW* index,
        idx_t n,
        const float* x,
        BlockResultHandler& bres,
        const SearchParameters* params_in) {
    FAISS_THROW_IF_NOT_MSG(
            index->storage,
            "No storage index, please use IndexHNSWFlat (or variants) "
            "instead of IndexHNSW directly");
    const SearchParametersHNSW* params = nullptr;
    const vdpu::VdpuHNSW& hnsw = index->vdpu_hnsw;

    int efSearch = hnsw.efSearch;
    if (params_in) {
        params = dynamic_cast<const SearchParametersHNSW*>(params_in);
        FAISS_THROW_IF_NOT_MSG(params, "params type invalid");
        efSearch = params->efSearch;
    }
    size_t n1 = 0, n2 = 0, ndis = 0, nhops = 0;

    idx_t check_period = InterruptCallback::get_period_hint(
            hnsw.max_level * index->d * efSearch);

    for (idx_t i0 = 0; i0 < n; i0 += check_period) {
        idx_t i1 = std::min(i0 + check_period, n);

#pragma omp parallel if (i1 - i0 > 1)
        {
            VisitedTable vt(index->ntotal);
            typename BlockResultHandler::SingleResultHandler res(bres);

            std::unique_ptr<DistanceComputer> dis(
                    index->get_distance_computer());

#pragma omp for reduction(+ : n1, n2, ndis, nhops) schedule(guided)
            for (idx_t i = i0; i < i1; i++) {
                res.begin(i);
                dis->set_query(x + i * index->d);

                HNSWStats stats = hnsw.search(*dis, res, vt, params);
                n1 += stats.n1;
                n2 += stats.n2;
                ndis += stats.ndis;
                nhops += stats.nhops;
                res.end();
            }
        }
        InterruptCallback::check();
    }

    hnsw_stats.combine({n1, n2, ndis, nhops});
}

} // anonymous namespace

/**************************************************************
 * Implementation of VdpuIndexHNSW
 **************************************************************/

VdpuIndexHNSW::VdpuIndexHNSW(int d, int M, MetricType metric)
        : IndexHNSW(new IndexFlat(d, metric), M),
          vdpu_hnsw(M, d, metric),
          vdpu_config_(nullptr) {
    std::cout << "VdpuIndexHNSW: Constructor called with d=" << d << ", M=" << M
              << std::endl;
    own_fields = true;
    std::cout << "VdpuIndexHNSW: Storage initialized" << std::endl;
}

VdpuIndexHNSW::VdpuIndexHNSW(Index* storage, int M)
        : IndexHNSW(storage, M),
          vdpu_hnsw(M, storage->d, storage->metric_type),
          vdpu_config_(nullptr) {
    std::cout << "VdpuIndexHNSW: Constructor with storage called" << std::endl;
}

void VdpuIndexHNSW::init_() {
    std::cout << "VdpuIndexHNSW: init_ called" << std::endl;
    if (!vdpu_config_) {
        throw std::runtime_error(
                "VDPU configuration must be set before initialization");
    }

    // Set up VDPU HNSW
    std::cout << "VdpuIndexHNSW: Setting VDPU HNSW config" << std::endl;
    vdpu_hnsw.set_config(vdpu_config_);

    // NOTE:Copying existing HNSW and vdpu_hnsw is required because they are different objects
    std::cout << "VdpuIndexHNSW: Copying HNSW parameters" << std::endl;
    vdpu_hnsw.efConstruction = hnsw.efConstruction;
    vdpu_hnsw.efSearch = hnsw.efSearch;
    vdpu_hnsw.check_relative_distance = hnsw.check_relative_distance;
    vdpu_hnsw.upper_beam = hnsw.upper_beam;

    std::cout << "VdpuIndexHNSW: init_ completed successfully" << std::endl;
}

VdpuIndexHNSW::~VdpuIndexHNSW() {
    std::cout << "VdpuIndexHNSW: Destructor called" << std::endl;
    if (vdpu_config_) {
        delete vdpu_config_;
        vdpu_config_ = nullptr;
        std::cout << "VdpuIndexHNSW: Config deleted" << std::endl;
    }
    if (own_fields && storage) {
        delete storage;
        storage = nullptr;
        std::cout << "VdpuIndexHNSW: Storage deleted" << std::endl;
    }
}

DistanceComputer* VdpuIndexHNSW::get_distance_computer() const {
    return vdpu_hnsw.get_distance_computer(this);
}

void VdpuIndexHNSW::add(idx_t n, const float* x) {
    std::cout << "VdpuIndexHNSW: add called with n=" << n << std::endl;
    if (!vdpu_config_ || !vdpu_hnsw.is_vdpu_available()) {
        throw std::runtime_error("VDPU is not properly initialized");
    }
    vdpu_hnsw.add_vectors_to_vdpu_mem(
            n, x, ntotal); // ntotal이 마지막 벡터의 인덱스

    int n0 = ntotal;
    storage->add(n, x);       // Add vectors to storage
    ntotal = storage->ntotal; // Update total count
    hnsw_add_vertices(*this, n0, n, x, true, hnsw.levels.size() == ntotal);
}

void VdpuIndexHNSW::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params_in) const {
    FAISS_THROW_IF_NOT(k > 0);

    using RH = HeapBlockResultHandler<HNSW::C>;
    RH bres(n, distances, labels, k);

    hnsw_search(this, n, x, bres, params_in);

    if (is_similarity_metric(this->metric_type)) {
        // we need to revert the negated distances
        for (size_t i = 0; i < k * n; i++) {
            distances[i] = -distances[i];
        }
    }
}

bool VdpuIndexHNSW::is_vdpu_available() const {
    bool available = vdpu_config_ != nullptr && vdpu_hnsw.is_vdpu_available();
    std::cout << "VdpuIndexHNSW: is_vdpu_available called, result=" << available
              << std::endl;
    return available;
}

/**************************************************************
 * Implementation of Factory Function
 **************************************************************/

std::unique_ptr<IndexHNSW> create_vdpu_hnsw_index(
        int d,
        int M,
        MetricType metric) {
    std::cout << "create_vdpu_hnsw_index: Creating index with d=" << d
              << ", M=" << M << std::endl;
    try {
        auto index = std::make_unique<VdpuIndexHNSW>(d, M, metric);
        auto config = new vdpu::VdpuConfig();
        index->set_vdpu_config(config);
        std::cout << "create_vdpu_hnsw_index: Index created successfully"
                  << std::endl;
        return index;
    } catch (const std::runtime_error& e) {
        std::cout
                << "create_vdpu_hnsw_index: Failed to create VDPU index, falling back to regular HNSW"
                << std::endl;
        FAISS_THROW_IF_NOT_FMT(
                false,
                "VDPU initialization failed: %s. Falling back to regular HNSW.",
                e.what());

        // Fallback to regular HNSW
        auto index = std::make_unique<IndexHNSW>(d, M, metric);
        index->storage = new IndexFlat(d, metric); // Use regular flat storage
        index->own_fields = true;
        std::cout << "create_vdpu_hnsw_index: Regular HNSW index created"
                  << std::endl;
        return index;
    }
}

} // namespace faiss