#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/vdpu/VdpuIndexHnsw.h>
#include <faiss/IndexFlat.h>
#include <vdpu_interface.h>

#include <stdexcept>
#include <iostream>

namespace faiss {

/**************************************************************
 * Implementation of VdpuIndexHNSW
 **************************************************************/

VdpuIndexHNSW::VdpuIndexHNSW(int d, int M, MetricType metric)
    : IndexHNSW(new IndexFlat(d, metric), M), 
      vdpu_hnsw(M, d, metric),
      vdpu_config_(nullptr) {
  std::cout << "VdpuIndexHNSW: Constructor called with d=" << d << ", M=" << M << std::endl;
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
    throw std::runtime_error("VDPU configuration must be set before initialization");
  }

  // Set up VDPU HNSW
  std::cout << "VdpuIndexHNSW: Setting VDPU HNSW config" << std::endl;
  vdpu_hnsw.set_config(vdpu_config_);

  // Copy HNSW parameters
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
  std::cout << "VdpuIndexHNSW: get_distance_computer called" << std::endl;
  return vdpu_hnsw.get_distance_computer(this);
}

void VdpuIndexHNSW::add(idx_t n, const float* x) {
  std::cout << "VdpuIndexHNSW: add called with n=" << n << std::endl;
  if (!vdpu_config_ || !vdpu_hnsw.is_vdpu_available()) {
    throw std::runtime_error("VDPU is not properly initialized");
  }
  storage->add(n, x);  // Add vectors to storage
  ntotal = storage->ntotal;  // Update total count
  std::cout << "VdpuIndexHNSW: add completed, ntotal=" << ntotal << std::endl;
}

bool VdpuIndexHNSW::is_vdpu_available() const {
  bool available = vdpu_config_ != nullptr && vdpu_hnsw.is_vdpu_available();
  std::cout << "VdpuIndexHNSW: is_vdpu_available called, result=" << available << std::endl;
  return available;
}

/**************************************************************
 * Implementation of Factory Function
 **************************************************************/

std::unique_ptr<IndexHNSW> create_vdpu_hnsw_index(int d, int M,
                                                  MetricType metric) {
  std::cout << "create_vdpu_hnsw_index: Creating index with d=" << d << ", M=" << M << std::endl;
  try {
    auto index = std::make_unique<VdpuIndexHNSW>(d, M, metric);
    auto config = new vdpu::VdpuConfig();
    index->set_vdpu_config(config);
    std::cout << "create_vdpu_hnsw_index: Index created successfully" << std::endl;
    return index;
  } catch (const std::runtime_error& e) {
    std::cout << "create_vdpu_hnsw_index: Failed to create VDPU index, falling back to regular HNSW" << std::endl;
    FAISS_THROW_IF_NOT_FMT(
        false, "VDPU initialization failed: %s. Falling back to regular HNSW.",
        e.what());

    // Fallback to regular HNSW
    auto index = std::make_unique<IndexHNSW>(d, M, metric);
    index->storage = new IndexFlat(d, metric);  // Use regular flat storage
    index->own_fields = true;
    std::cout << "create_vdpu_hnsw_index: Regular HNSW index created" << std::endl;
    return index;
  }
}

}  // namespace faiss