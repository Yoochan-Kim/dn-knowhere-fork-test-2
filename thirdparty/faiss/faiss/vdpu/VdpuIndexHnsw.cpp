#include <faiss/IndexFlat.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/vdpu/VdpuIndexHnsw.h>
#include <faiss/vdpu/impl/VdpuHNSW.h>
#include <vdpu_interface.h>

#include <iostream>
#include <stdexcept>

namespace faiss {
/**************************************************************
 * Implementation of VdpuIndexHNSW
 **************************************************************/

VdpuIndexHNSW::VdpuIndexHNSW(
        int d,
        int M,
        MetricType metric,
        const vdpu::VdpuConfig& config)
        : IndexHNSW(new IndexFlat(d, metric), M),
          vdpu_hnsw(M, d, metric, &config) {
    // new IndexFlat() is a composite pattern of faiss
    own_fields = true;
    hnsw_ptr = &vdpu_hnsw;
    }

VdpuIndexHNSW::VdpuIndexHNSW(
        Index* storage,
        int M,
        const vdpu::VdpuConfig& config)
        : IndexHNSW(storage, M),
          vdpu_hnsw(M, storage->d, storage->metric_type, &config) {
    hnsw_ptr = &vdpu_hnsw;
    }

VdpuIndexHNSW::~VdpuIndexHNSW() {
    if (own_fields && storage) {
        delete storage;
        storage = nullptr;
    }
}

DistanceComputer* VdpuIndexHNSW::get_distance_computer() const {
    return vdpu_hnsw.get_distance_computer(this);
}

void VdpuIndexHNSW::add(idx_t n, const float* x) {
    if (!vdpu_hnsw.is_vdpu_available()) {
        FAISS_THROW_MSG("VDPU is not properly initialized");
    }

    vdpu_hnsw.add_vectors_to_vdpu_mem(
            n, x, ntotal); // ntotal이 마지막 벡터의 인덱스

    int n0 = ntotal;
    storage->add(n, x);       // Add vectors to storage
    ntotal = storage->ntotal; // Update total count
    hnsw_add_vertices(*this, n0, n, x, true, hnsw.levels.size() == ntotal);
}

void VdpuIndexHNSW::hnsw_add_vertices(
        IndexHNSW& index_hnsw,
        size_t n0,
        size_t n,
        const float* x,
        bool verbose,
        bool preset_levels = false) {
    size_t d = index_hnsw.d;
    HNSW& hnsw = index_hnsw.hnsw;
    size_t ntotal = n0 + n;
    double t0 = getmillisecs();
    if (verbose) {
        std::cout << "hnsw_add_vertices: adding " << n << " elements on top of " << n0 << " (preset_levels=" << preset_levels << ")" << std::endl;
    }

    if (n == 0) {
        return;
    }

    int max_level = hnsw.prepare_level_tab(n, preset_levels);

    if (verbose) {
        std::cout << "  max_level = " << max_level << std::endl;
    }

    std::vector<omp_lock_t> locks(ntotal);
    for (int i = 0; i < ntotal; ++i)
        omp_init_lock(&locks[i]);

    // add vectors from highest to lowest level
    std::vector<int> hist;
    std::vector<int> order(n);

    { // make buckets with vectors of the same level

        // build histogram
        for (int i = 0; i < n; ++i) {
            storage_idx_t pt_id = i + n0;
            int pt_level = hnsw.levels[pt_id] - 1;
            while (pt_level >= hist.size())
                hist.push_back(0);
            ++hist[pt_level];
        }

        // accumulate
        std::vector<int> offsets(hist.size() + 1, 0);
        for (int i = 0; i < hist.size() - 1; ++i) {
            offsets[i + 1] = offsets[i] + hist[i];
        }

        // bucket sort
        for (int i = 0; i < n; ++i) {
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
                std::cout << "Adding " << i1 - i0 << " elements at level " << pt_level << std::endl;
            }

            // random permutation to get rid of dataset order bias
            for (int j = i0; j < i1; ++j)
                std::swap(order[j], order[j + rng2.rand_int(i1 - j)]);

            bool interrupt = false;

#pragma omp parallel if (i1 > i0 + 100)
            {
                VisitedTable vt(ntotal);

                std::unique_ptr<DistanceComputer> dis(this->get_distance_computer());
                int prev_display =
                        verbose && omp_get_thread_num() == 0 ? 0 : -1;
                size_t counter = 0;

                // here we should do schedule(dynamic) but this segfaults for
                // some versions of LLVM. The performance impact should not be
                // too large when (i1 - i0) / num_threads >> 1
#pragma omp for schedule(static)
                for (int i = i0; i < i1; ++i) {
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
                        std::cout << "  " << i - i0 << " / " << i1 - i0 << "\r" << std::flush;
                    }
                    if (counter % check_period == 0) {
                        if (InterruptCallback::is_interrupted()) {
                            interrupt = true;
                        }
                    }
                    ++counter;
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
        std::cout << "Done in " << getmillisecs() - t0 << " ms" << std::endl;
    }

    for (int i = 0; i < ntotal; ++i) {
        omp_destroy_lock(&locks[i]);
    }
}

} // namespace faiss