# VDPU (Vector Distance Processing Unit) for Faiss

VDPU is an extension module that provides hardware acceleration for the Faiss library. This module accelerates the HNSW (Hierarchical Navigable Small World) algorithm through VDPU hardware.

## Code Structure

```
faiss/vdpu/
├── impl/                      # Core implementation directory
│   ├── VdpuHNSW.h            # HNSW algorithm with VDPU acceleration
│   └── VdpuHNSW.cpp          # Implementation of VDPU-accelerated HNSW
├── test/                      # Test directory
│   ├── test_vdpu_hnsw.cpp    # Unit tests for core VDPU HNSW functionality
│   └── test_vdpu_index_hnsw.cpp # Integration tests for VDPU Index
├── VdpuConfig.h              # VDPU hardware configuration and parameters
├── VdpuIndexHnsw.h           # Faiss-compatible VDPU HNSW Index interface
└── VdpuIndexHnsw.cpp         # Implementation of VDPU HNSW Index
```

### Key Components

1. **Core Implementation (`impl/`)**
   - `VdpuHNSW`: Core implementation of HNSW algorithm with VDPU acceleration
     * Vector distance computation using VDPU hardware
     * VDPU memory management and data transfer
     * Hardware status monitoring and error handling
     * Direct interaction with VDPU driver

2. **Index Interface (`VdpuIndexHnsw`)**
   - High-level interface compatible with Faiss IndexHNSW
   - Manages index lifecycle and vector operations
   - Handles automatic fallback to CPU when VDPU is unavailable
   - Provides configuration and monitoring interfaces

3. **Configuration (`VdpuConfig`)**
   - Hardware configuration parameters
     * VDPU card selection and management
     * Memory allocation settings
     * Performance tuning parameters
   - Runtime behavior control
     * Minimum dataset size for VDPU acceleration
     * Logging and debugging options

4. **Test Suite (`test/`)**
   - Unit Tests (`test_vdpu_hnsw.cpp`)
     * VDPU hardware interaction
     * Memory management
     * Vector operations
     * Error handling
   - Integration Tests (`test_vdpu_index_hnsw.cpp`)
     * Index creation and initialization
     * Vector addition and management
     * Configuration changes
     * Hardware fallback scenarios

## Build Instructions

### Requirements
- Permission to access VDPU driver and runtime library
- CMake 3.10 or higher
- C++14 compliant compiler

### Build Steps
1. Create and enter build directory
```bash
cd dnknowhere/thirdparty/faiss
rm -rf build && mkdir build && cd build
```

2. Configure CMake
```bash
cmake ..
```

3. Run build
```bash
make -j$(nproc)
```

## Testing

### Running Unit Tests
```bash
cd build
ctest -V  # Run only VDPU-related tests
```

### Test Categories
1. **VdpuHNSW Tests** (`test_vdpu_hnsw`)
   - VDPU initialization
   - Memory management
   - Basic operation verification

2. **VdpuIndexHNSW Tests** (`test_vdpu_index_hnsw`)
   - Index initialization
   - Configuration management
   - Vector addition

### Important Notes
- Verify VDPU device recognition before running tests
- Ensure sufficient system memory (minimum 4GB recommended)
- Some tests may be skipped in environments without VDPU cards
