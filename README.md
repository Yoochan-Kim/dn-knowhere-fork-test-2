<p>
    <img src="static/knowhere-logo.png" alt="Knowhere Logo"/>
</p>

This document will help you to build the Knowhere repository from source code and to run unit tests. Please [file an issue](https://github.com/zilliztech/knowhere/issues/new) if there's a problem.

## Introduction

Knowhere is written in C++. It is an independent project that act as Milvus's internal core.

## Building Knowhere Within Milvus

If you wish to only use Knowhere within Milvus without changing any of the Knowhere source code, we suggest that you move to the [Milvus main project](https://github.com/milvus-io/milvus) and build Milvus directly, where Knowhere is then built implicitly during Milvus build.

## System Requirements

All Linux distributions are available for Knowhere development. However, a majority of our contributor worked with Ubuntu or CentOS systems, with a small portion of Mac (both x86_64 and Apple Silicon) contributors. If you would like Knowhere to build and run on other distributions, you are more than welcome to file an issue and contribute!

Here's a list of verified OS types where Knowhere can successfully build and run:

- Ubuntu 20.04 x86_64
- Ubuntu 20.04 Aarch64
- MacOS (x86_64)
- MacOS (Apple Silicon)

## Building Knowhere From Source Code

#### Install Dependencies

```bash
$ sudo apt install build-essential libopenblas-openmp-dev libaio-dev python3-dev python3-pip
$ pip3 install conan==1.61.0 --user
$ export PATH=$PATH:$HOME/.local/bin
```

#### Build From Source Code

* Ubuntu 20.04

```bash
$ mkdir build && cd build
#add conan remote
$ conan remote add default-conan-local https://milvus01.jfrog.io/artifactory/api/conan/default-conan-local
#DEBUG CPU
$ conan install .. --build=missing -o with_ut=True -s compiler.libcxx=libstdc++11 -s build_type=Debug
#RELEASE CPU
$ conan install .. --build=missing -o with_ut=True -s compiler.libcxx=libstdc++11 -s build_type=Release
#DEBUG GPU
$ conan install .. --build=missing -o with_ut=True -o with_cuvs=True -s compiler.libcxx=libstdc++11 -s build_type=Debug
#RELEASE GPU
$ conan install .. --build=missing -o with_ut=True -o with_cuvs=True -s compiler.libcxx=libstdc++11 -s build_type=Release
#DISKANN SUPPORT
$ conan install .. --build=missing -o with_ut=True -o with_diskann=True -s compiler.libcxx=libstdc++11 -s build_type=Debug/Release
#build with conan
$ conan build ..
#verbose
export VERBOSE=1
```

* MacOS

```bash
#RELEASE CPU
conan install .. --build=missing -o with_ut=True -s compiler.libcxx=libc++ -s build_type=Release
#DEBUG CPU
conan install .. --build=missing -o with_ut=True -s compiler.libcxx=libc++ -s build_type=Debug
#build with conan
conan build ..
```

#### Running Unit Tests

```bash
# in build directories
#Debug
$ ./Debug/tests/ut/knowhere_tests
#Release
$ ./Release/tests/ut/knowhere_tests
```

#### Clean up

```bash
$ git clean -fxd
```

## GEN PYTHON WHEEL(NEED REALSE BUILD)

install dependency:

```
sudo apt install swig python3-dev
pip3 install bfloat16
```

after build knowhere:

```bash
cd python
python3 setup.py bdist_wheel
```

install knowhere wheel:

```bash
pip3 install dist/pyknowhere-0.0.0-cp38-cp38-linux_x86_64.whl
```

clean

```bash
cd python
rm -rf build
rm -rf dist
rm -rf knowhere.egg-info
rm knowhere/knowhere_wrap.cpp
rm knowhere/swigknowhere.py
```

## Contributing

### Pre-Commit

Before submitting a pull request, please make sure running pre-commit checks locally to ensure the code is ready for review. Use the following command to install pre-commit checks:

```bash
pip3 install pre-commit
pre-commit install --hook-type pre-commit --hook-type pre-push

# If clang-format and clang-tidy not already installed:
# linux
apt install clang-format clang-tidy
# mac
brew install llvm
ln -s "$(brew --prefix llvm)/bin/clang-format" "/usr/local/bin/clang-format"
ln -s "$(brew --prefix llvm)/bin/clang-tidy" "/usr/local/bin/clang-tidy"
```

## VDPU Index Support

dnknowhere supports VDPU (Vector Data Processing Unit) accelerated indexes, enabling high-performance vector similarity search using specialized hardware acceleration.

### Building dnknowhere with VDPU Support

#### Prerequisites

Before building with VDPU support, ensure you have the standard build dependencies installed (see "Building Knowhere From Source Code" section above).

Additionally, you'll need to set up a Python 3.11 virtual environment and install Conan:

```bash
# 1. Create the python3.11 virtual environment
python3.11 -m venv your_env_name

# 2. Activate the virtual environment
source your_env_name/bin/activate

# 3. Install Conan 1.61.0
pip3 install conan==1.61.0
```

#### Build Commands

```bash
# Make build directory and enter it
mkdir -p build && cd build

# Add conan remote (only needed once)
conan remote add default-conan-local https://milvus01.jfrog.io/artifactory/api/conan/default-conan-local

# Build with VDPU support (Real hardware) 
# -o with_ut=True enables unit test building
conan install .. --build=missing -o with_ut=True -o with_vdpu=True -s compiler.libcxx=libstdc++11 -s build_type=Release
conan build ..

# Build with VDPU mockup (for testing without hardware)
conan install .. --build=missing -o with_ut=True -o with_vdpu=mockup -s compiler.libcxx=libstdc++11 -s build_type=Release
conan build ..
```

#### Running VDPU Tests

```bash
# Run VDPU specific tests
./Release/tests/ut/knowhere_tests "[VDPU]"
```

### VDPU Index Types

dnknowhere supports the following VDPU-accelerated index types:

- **VDPU_HNSW**: VDPU-accelerated Hierarchical Navigable Small World index
- **VDPU_FLAT**: VDPU-accelerated brute-force search index  
- **VDPU_IVF_FLAT**: VDPU-accelerated Inverted File Flat index

All VDPU indexes currently support only `VECTOR_FLOAT` (fp32) data type.


### Using VDPU Indexes

#### Basic Usage Example

The following example demonstrates how to create a VDPU index, build it with training data, and perform vector similarity search:

```cpp
#include "knowhere/index/index_factory.h"
#include "knowhere/dataset.h"
#include "knowhere/comp/index_param.h"

// Create a VDPU index (VDPU_FLAT, VDPU_IVF_FLAT, VDPU_HNSW)
auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
auto index_result = knowhere::IndexFactory::Instance().Create<knowhere::fp32>("VDPU_HNSW", version);

if (index_result.has_value()) {
    auto index = index_result.value();
    
    // Prepare your data (assuming you have float vector data)
    int dimension = 512;      /* your vector data dimension */
    int total_count = 1000;   /* your vector data size*/
    float* your_vector_data = /* your vector data */;
    
    auto dataset = knowhere::GenDataSet(total_count, dimension, your_vector_data);
    
    // Configure index parameters
    knowhere::Json config;
    config[knowhere::meta::METRIC_TYPE] = "L2"; // or "IP", "COSINE"
    config[knowhere::meta::DIM] = dimension;
    config[knowhere::meta::ROWS] = total_count;
    config[knowhere::meta::INDEX_TYPE] = "VDPU_HNSW";
    config[knowhere::meta::TOPK] = 10;
    
    // Build the index
    auto build_status = index.Build(dataset, config);
    if (build_status == knowhere::Status::success) {
        // Index is ready for search operations
        
        // Perform search
        float* your_query_data = /* your query vectors */;
        int query_count = 5;
        auto query_dataset = knowhere::GenDataSet(query_count, dimension, your_query_data);
        
        auto search_result = index.Search(query_dataset, config, knowhere::BitsetView());
        if (search_result.has_value()) {
            // Process search results
            auto result_dataset = search_result.value();
            // Result contains IDs and distances of nearest neighbors
        }
    }
}
```

#### Index Configuration Parameters

Common parameters for VDPU indexes:

- `knowhere::meta::METRIC_TYPE`: Distance metric ("L2", "IP", "COSINE")
- `knowhere::meta::DIM`: Vector dimension
- `knowhere::meta::ROWS`: Number of vectors in dataset
- `knowhere::meta::INDEX_TYPE`: VDPU index type
- `knowhere::meta::TOPK`: Number of nearest neighbors to return in search

#### Supported Operations

VDPU indexes support the following operations:

- **Build**: Create index from training data (combines training and adding vectors in one operation)
- **Train**: Train index from training data
- **Add**: Add new vectors to existing index
- **Search**: Find k nearest neighbors  
- **Serialize/Deserialize**: Save and load index
> **Note**: The `Build` operation typically combines both training and adding vectors in a single step. For most use cases, you'll use `Build` rather than separate train/add operations.



### Additional References

#### Source Code References
- **Index type definitions**: `include/knowhere/index/index_table.h`
- **Parameter definitions**: `include/knowhere/comp/index_param.h`
- **VDPU-specific configurations**: `src/index/vdpu/`
- **Test examples and advanced usage**: `tests/ut/vdpu/`
