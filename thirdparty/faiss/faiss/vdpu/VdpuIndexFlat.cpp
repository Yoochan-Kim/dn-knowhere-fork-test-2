#include <faiss/utils/distances.h>
#include <faiss/vdpu/VdpuIndexFlat.h>
#include <vdpu_interface.h>
#include <iostream>
#include <numeric>
#include <queue>
#include <algorithm>
#include "knowhere/utils.h"

namespace faiss {
VdpuIndexFlat::VdpuIndexFlat(
        idx_t dimension,
        MetricType metric,
        vdpu::VdpuConfig vdpu_config)
        : vdpu::VdpuIndex<Index>(vdpu_config, dimension, metric) {}

VdpuIndexFlat::~VdpuIndexFlat() {
    if (vdpu_) {
        vdpu_->destroyInstance();
    }
}

void VdpuIndexFlat::add(idx_t num_vectors, const float* vectors_ptr) {
    vectors.insert(vectors.end(), vectors_ptr, vectors_ptr + num_vectors * d);
    add_vectors_to_vdpu_mem(num_vectors, vectors_ptr, ntotal);
    ntotal += num_vectors;
}

void VdpuIndexFlat::search(
        idx_t num_queries,
        const float* query_vectors,
        idx_t k,
        float* distances_ptr,
        idx_t* labels_ptr,
        const SearchParameters* params) const {
    std::vector<std::thread> search_threads(kMaxThread);
    std::vector<bool> is_thread_running(kMaxThread, false);
    std::mutex is_thread_running_mutex;
    std::mutex result_mutex;

    size_t current_query_index = 0;
    while (current_query_index < num_queries) {
        for (auto i = 0; i < kMaxThread; ++i) {
            if (is_thread_running[i]) {
                continue;
            }
            if (search_threads[i].joinable()) {
                search_threads[i].join();
            }
            is_thread_running[i] = true;
            search_threads[i] = std::thread([&, i, current_query_index]() {
                std::vector<float> query_vector(
                        query_vectors + current_query_index * d,
                        query_vectors + (current_query_index + 1) * d);

                auto result = search(query_vector, k);
                {
                    std::lock_guard<std::mutex> lock(result_mutex);
                    for (auto j = 0; j < result.size(); ++j) {
                        distances_ptr[current_query_index * k + j] =
                                result[j].first;
                        labels_ptr[current_query_index * k + j] =
                                result[j].second;
                    }
                }
                std::lock_guard<std::mutex> lock(is_thread_running_mutex);
                is_thread_running[i] = false;
            });
            ++current_query_index;
            if (current_query_index >= num_queries) {
                break;
            }
        }
    }

    for (auto& thread : search_threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
}

void VdpuIndexFlat::reset() {
    ntotal = 0;
    vectors.clear();
    vectors.shrink_to_fit(); // 메모리 해제
}

std::vector<std::pair<float, size_t>> VdpuIndexFlat::search(
        const std::vector<float>& query_vector,
        size_t k) const {

    std::priority_queue<
            std::pair<float, size_t>,
            std::vector<std::pair<float, size_t>>,
            std::greater<std::pair<float, size_t>>>
            result_queue;

    for (auto start_idx = 0; start_idx < ntotal; start_idx += kChunkSize) {
        auto end_idx = std::min(start_idx + kChunkSize, (std::size_t)ntotal);
        auto indices = std::vector<std::size_t>(end_idx - start_idx);
        std::iota(indices.begin(), indices.end(), start_idx);

        std::vector<std::pair<std::size_t, float>> results =
                vdpu_distance_computer->calculate_distance(
                        query_vector, indices);

        for (auto i = 0; i < std::min(k, results.size()); ++i) {
            result_queue.push(
                    std::make_pair(results[i].second, results[i].first));
        }
        while (result_queue.size() > k) {
            result_queue.pop();
        }
    }

    std::vector<std::pair<float, size_t>> result;
    while (!result_queue.empty()) {
        auto result_pair = result_queue.top();
        result.push_back(std::make_pair(result_pair.first, result_pair.second));
        result_queue.pop();
    }

    return result;
}

} // namespace faiss