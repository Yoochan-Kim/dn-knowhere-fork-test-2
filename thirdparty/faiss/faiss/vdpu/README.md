# VDPU (Vector Distance Processing Unit) for Faiss

VDPU is a custom hardware acceleration extension module for the Faiss library. This module accelerates the HNSW (Hierarchical Navigable Small World) and NSW (Navigable Small World) algorithms through VDPU hardware.

## Code Structure

```
faiss/vdpu/
├── impl/                      # Core implementation directory
│   ├── VdpuDistanceComputer.h            # VDPU-accelerated distance computer interface
│   └── VdpuDistanceComputer.cpp          # VDPU-accelerated distance computer implementation
├── test/                      # Test directory
│   ├── test_vdpu_dis_com.cpp    # Unit tests for VDPU distance computer
│   ├── test_vdpu_index_hnsw.cpp # Integration tests for VDPU HNSW Index
│   ├── test_vdpu_index_flat.cpp # Integration tests for VDPU Flat Index
│   ├── test_vdpu_index_nsw.cpp  # Integration tests for VDPU NSW Index
│   └── CMakeLists.txt           # Test build configuration
├── script/                     # Script directory
│   └── code_format_correction.sh # Code format correction script
├── VdpuConfig.h              # VDPU hardware configuration and parameters
├── VdpuIndexHNSW.h           # Faiss-compatible VDPU HNSW Index interface
├── VdpuIndexHNSW.cpp         # VDPU HNSW Index implementation
├── VdpuIndexFlat.h              # VDPU Flat Index interface
├── VdpuIndexFlat.cpp            # VDPU Flat Index implementation
├── VdpuIndexNSW.h               # VDPU NSW Index interface
├── VdpuIndexNSW.cpp             # VDPU NSW Index implementation
├── CMakeLists.txt            # VDPU module build configuration
└── .clang_format             # Code formatting configuration
```

VdpuIndexHNSW search parameter's hierarchy
```mermaid
classDiagram
    class SearchParameters {
        <<abstract>>
        +IDSelector* sel
        +~SearchParameters()
    }
    
    class SearchParametersHNSW {
        +int efSearch
        +bool check_relative_distance
        +~SearchParametersHNSW()
    }
    
    class SearchParametersHNSWWrapper {
        +HNSWStats* hnsw_stats
        +float kAlpha
        +~SearchParametersHNSWWrapper()
    }
    
    class SearchParametersHnswVdpu {
        +size_t k
        +bool use_all_candidates_for_search
        +bool use_minimum_index_of_neighbors
        +size_t minimum_count
        +~SearchParametersHnswVdpu()
    }
    
    class VdpuIndexParameters {
        +IDSelector* sel
        +size_t k
        +bool use_all_candidates_for_search
        +bool use_minimum_index_of_neighbors
        +size_t minimum_count
        +size_t ef_search
        +bool check_relative_distance
        +float k_alpha
    }
    
    SearchParameters <|-- SearchParametersHNSW : extends
    SearchParametersHNSW <|-- SearchParametersHNSWWrapper : extends
    SearchParametersHNSWWrapper <|-- SearchParametersHnswVdpu : extends
    
    SearchParametersHnswVdpu --> VdpuIndexParameters : value copy (parameter mapping)
```

### Key Components

1. **Core Implementation (`impl/`)**
   - `VdpuDistanceComputer`: Distance computer using VDPU hardware
     * Vector distance computation using VDPU hardware
     * VDPU memory management and data transfer
     * Hardware status monitoring and error handling
     * Direct interaction with VDPU driver
     * CPU fallback mechanism

2. **Index Interface (`VdpuIndexHNSW`)**
   - High-level interface fully compatible with existing Faiss IndexHNSW
   - Manages index lifecycle and vector operations
   - Handles automatic fallback to CPU when VDPU is unavailable
   - Provides configuration and monitoring interfaces
   - Supports multi-query search

3. **NSW Index Interface (`VdpuIndexNSW`)**
   - VDPU-accelerated NSW (Navigable Small World) index
   - Inherits from VdpuIndexHNSW for simplified graph-based search
   - Provides NSW-specific optimizations
   - Single-layer navigation structure
   - Efficient approximate nearest neighbor search
   - Compatible with existing Faiss interfaces

4. **Flat Index Interface (`VdpuIndexFlat`)**
   - VDPU-accelerated flat index for exact nearest neighbor search
   - Supports both L2 and Inner Product distance metrics
   - Efficient vector storage and retrieval
   - Hardware-accelerated distance computation
   - Compatible with Faiss IndexFlat interface

5. **Configuration (`VdpuConfig`)**
   - Hardware configuration parameters
     * VDPU card selection and management (`vdpu_card_index`)
     * ID set size limits (`vdpu_idset_limit`)
     * Minimum ID set size (`vdpu_min_idset_size`)
   - Runtime behavior control
     * Software reset option (`vdpu_sw_reset`)
     * Logging and debugging options (`log_idset`)
     * Work condition validation (`check_vdpu_work_condition`)

6. **Test Suite (`test/`)**
   - Unit Tests (`test_vdpu_dis_com.cpp`)
     * VDPU distance computer initialization
     * Memory management
     * Vector operations
     * Error handling
     * Fallback mechanisms
   - Integration Tests (`test_vdpu_index_hnsw.cpp`)
     * Index creation and initialization
     * Vector addition and management
     * Configuration changes
     * Hardware fallback scenarios
     * Search accuracy validation
   - NSW Index Tests (`test_vdpu_index_nsw.cpp`)
     * NSW index initialization and configuration
     * Vector addition and graph construction
     * Search accuracy and recall validation
     * Parameter optimization testing
     * Multi-query search performance
   - Flat Index Tests (`test_vdpu_index_flat.cpp`)
     * Flat index initialization and configuration
     * Vector addition and storage management
     * Exact nearest neighbor search validation
     * Index reset and vector reload functionality
     * Multi-query search with different distance metrics

7. **Build System**
   - `CMakeLists.txt`: VDPU module build configuration
   - Separate CMakeLists.txt for tests
   - Source and header passing to parent scope

## Build Instructions

### Requirements
- Permission to access VDPU driver and runtime library
- CMake 3.10 or higher
- C++17 compliant compiler
- VDPU hardware (XDMA or QDMA card)

### Build Steps
1. Navigate to faiss directory
```bash
cd dnknowhere/thirdparty/faiss
```

2. Build all in one step
```bash
python run_test.py --build
```

3. Build with debug mode (optional)
```bash
python run_test.py --build --debug
```

4. Build with VDPU mockup
```bash
python run_test.py --build --vdpu_mockup
```

## Testing

### Running Unit Tests
```bash
# Run tests only (build directory must exist)
python run_test.py --test

# Build and run tests in one command
python run_test.py --build --test
```

### Clean Build Directory
```bash
python run_test.py --clean
```

### Test Categories
1. **VdpuDistanceComputer Tests** (`test_vdpu_dis_com`)
   - VDPU initialization
   - Memory management
   - Basic operation verification
   - Distance calculation accuracy
   - Fallback mechanisms

2. **VdpuIndexHNSW Tests** (`test_vdpu_index_hnsw`)
   - Index initialization
   - Configuration management
   - Vector addition
   - Search accuracy and recall
   - Multi-query search

3. **VdpuIndexNSW Tests** (`test_vdpu_index_nsw`)
   - NSW index initialization
   - Graph construction verification
   - Search accuracy and recall metrics
   - Parameter tuning validation
   - Multi-query batch processing

4. **VdpuIndexFlat Tests** (`test_vdpu_index_flat`)
   - Flat index initialization with L2 and Inner Product metrics
   - Vector addition and management
   - Search accuracy validation
   - Index reset functionality
   - Vector reload and verification
   - Multi-query search with random query vectors

### Important Notes
- Verify VDPU device recognition before running tests
- Ensure sufficient system memory (minimum 4GB recommended)
- Some tests may be skipped in environments without VDPU cards
- Supports XDMA cards (index 0) or QDMA cards (index 100)
- Hardware acceleration condition: `vdpu_min_idset_size <= idset_size <= vdpu_idset_limit`
