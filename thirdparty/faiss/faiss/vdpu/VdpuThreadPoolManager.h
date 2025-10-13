#pragma once

#include <map>
#include <memory>
#include <mutex>

#include "rt_utils/thread_pool.h"
#include "vdpu_interface.h"

namespace faiss::vdpu {

class VdpuThreadPoolManager {
public:
    static std::shared_ptr<rt_utils::ThreadPool> GetVdpuThreadPool(
            ::vdpu::IVDPU* vdpu_ptr,
            size_t num_threads) {
        if (!vdpu_ptr) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lock(pool_map_mutex_);

        auto it = pool_map_.find(vdpu_ptr);
        if (it != pool_map_.end()) {
            return it->second;
        }

        auto new_pool = std::make_shared<rt_utils::ThreadPool>(num_threads);
        pool_map_[vdpu_ptr] = new_pool;

        return new_pool;
    }

    VdpuThreadPoolManager() = delete;
    VdpuThreadPoolManager(const VdpuThreadPoolManager&) = delete;
    VdpuThreadPoolManager& operator=(const VdpuThreadPoolManager&) = delete;

private:
    inline static std::mutex pool_map_mutex_;
    inline static std::map<::vdpu::IVDPU*, std::shared_ptr<rt_utils::ThreadPool>> pool_map_;
};

}  // namespace faiss::vdpu
