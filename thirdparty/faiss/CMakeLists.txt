# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# =============================================================================
# Copyright (c) 2023, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

cmake_minimum_required(VERSION 3.23.1 FATAL_ERROR)

set(FAISS_LANGUAGES CXX)

if(FAISS_ENABLE_GPU)
  list(APPEND FAISS_LANGUAGES CUDA)
endif()

if(FAISS_ENABLE_RAFT)
include(cmake/thirdparty/fetch_rapids.cmake)
include(rapids-cmake)
include(rapids-cpm)
include(rapids-cuda)
include(rapids-export)
include(rapids-find)

rapids_cuda_init_architectures(faiss)
rapids_cuda_init_architectures(pyfaiss)
rapids_cuda_init_architectures(faiss_c_library)
endif()

project(faiss
  VERSION 1.8.0
  DESCRIPTION "A library for efficient similarity search and clustering of dense vectors."
  HOMEPAGE_URL "https://github.com/facebookresearch/faiss"
  LANGUAGES ${FAISS_LANGUAGES})
include(GNUInstallDirs)
include(CTest)
include(FetchContent)

set(CMAKE_CXX_STANDARD 17)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

find_package(Boost REQUIRED)

find_path(XXHASH_INCLUDE_DIR xxhash.h PATH_SUFFIXES xxhash)
find_library(XXHASH_LIBRARY NAMES xxhash)
if(NOT XXHASH_INCLUDE_DIR OR NOT XXHASH_LIBRARY)
  message(FATAL_ERROR "xxhash headers or library not found; set XXHASH_INCLUDE_DIR and XXHASH_LIBRARY")
endif()

add_library(xxhash_imported UNKNOWN IMPORTED)
set_target_properties(xxhash_imported PROPERTIES
  IMPORTED_LOCATION "${XXHASH_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${XXHASH_INCLUDE_DIR}")
add_library(xxHash::xxhash ALIAS xxhash_imported)

# Valid values are "generic", "avx2", "avx512".
option(FAISS_OPT_LEVEL "" "generic")
option(FAISS_ENABLE_GPU "Enable support for GPU indexes." OFF)
option(FAISS_ENABLE_RAFT "Enable RAFT for GPU indexes." OFF)
option(FAISS_ENABLE_PYTHON "Build Python extension." OFF)
option(FAISS_ENABLE_C_API "Build C API." OFF)
option(FAISS_ENABLE_CCACHE "Build with ccache." OFF)
option(FAISS_ENABLE_VDPU "Enable VDPU for VDPU indexes." ON)

# Fetch milvus-common headers so Knowhere sources can include filemanager/*
set(MILVUS_COMMON_GIT_REPO "https://github.com/zilliztech/milvus-common.git" CACHE STRING "Git repo for milvus-common")
set(MILVUS_COMMON_GIT_TAG "85e6ef9" CACHE STRING "Git tag or SHA for milvus-common")

FetchContent_Declare(
  milvus_common
  GIT_REPOSITORY ${MILVUS_COMMON_GIT_REPO}
  GIT_TAG ${MILVUS_COMMON_GIT_TAG}
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SOURCE_SUBDIR cpp)

FetchContent_GetProperties(milvus_common)
if(NOT milvus_common_POPULATED)
  FetchContent_Populate(milvus_common)
endif()

set(FAISS_MILVUS_COMMON_INCLUDE_DIR "${milvus_common_SOURCE_DIR}/include"
    CACHE INTERNAL "Path to milvus-common headers used by FAISS dependencies")

if (FAISS_ENABLE_CCACHE)
    find_program(CCACHE_FOUND ccache)
    if (CCACHE_FOUND)
        message(STATUS "Using ccache: ${CCACHE_FOUND}")
        set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE ${CCACHE_FOUND})
        set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK ${CCACHE_FOUND})
        # let ccache preserve C++ comments, because some of them may be
        # meaningful to the compiler
        set(ENV{CCACHE_COMMENTS} "1")
    endif (CCACHE_FOUND)
endif()

if(FAISS_ENABLE_GPU)
  set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DUSE_GPU")
  enable_language(CUDA)
endif()

if(FAISS_ENABLE_RAFT)
  find_package(raft COMPONENTS compiled distributed)
endif()

if(FAISS_ENABLE_VDPU)
  set(FETCHCONTENT_UPDATES_DISCONNECTED FALSE)

  if(GIT_BRANCH STREQUAL "main")
    set(DEFAULT_GIT_TAG "main")
  else()
    set(DEFAULT_GIT_TAG "dev")
  endif()

  find_package(glog REQUIRED)
  find_package(gflags REQUIRED)

  set(VDPU_DRIVER_GIT_REPO "https://github.com/dn-inc/vdpu-driver.git" CACHE STRING "Git repo for vdpu_driver")
  set(VDPU_DRIVER_GIT_TAG "${DEFAULT_GIT_TAG}" CACHE STRING "Git tag or SHA for vdpu_driver")

  set(RT_UTILS_GIT_REPO "https://github.com/dn-inc/rt-utils.git" CACHE STRING "Git repo for rt_utils")
  set(RT_UTILS_GIT_TAG "${DEFAULT_GIT_TAG}" CACHE STRING "Git tag or SHA for rt_utils")

  message(STATUS "Using vdpu_driver from: ${VDPU_DRIVER_GIT_REPO}@${VDPU_DRIVER_GIT_TAG}")
  message(STATUS "Using rt_utils from: ${RT_UTILS_GIT_REPO}@${RT_UTILS_GIT_TAG}")

  # disable testing for vdpu_driver
  set(VDPU_DRIVER_BUILD_TESTS OFF CACHE BOOL "Disable testing for vdpu_driver" FORCE)
  set(RT_UTILS_BUILD_TESTS OFF CACHE BOOL "Disable testing for rt_utils" FORCE)

  # Fetch rt_utils first (dependency of vdpu_driver)
  FetchContent_Declare(
    rt_utils
    GIT_REPOSITORY ${RT_UTILS_GIT_REPO}
    GIT_TAG ${RT_UTILS_GIT_TAG}
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

  FetchContent_Declare(
    vdpu_driver
    GIT_REPOSITORY ${VDPU_DRIVER_GIT_REPO}
    GIT_TAG ${VDPU_DRIVER_GIT_TAG}
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

  FetchContent_MakeAvailable(rt_utils vdpu_driver)

  include_directories(
    ${vdpu_driver_SOURCE_DIR}
    ${rt_utils_SOURCE_DIR}
  )
endif()

if(VDPU_MOCKUP)
  add_compile_definitions(VDPU_MOCKUP)
endif()

if(PARALLELISM_PROFILE)
  add_compile_definitions(PARALLELISM_PROFILE)
  message(STATUS "Parallelism profiling enabled for faiss")
endif()

if (DEBUG)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g")
  if(ASAN)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address")
    message(STATUS "Address sanitizer enabled.")
  endif()

  if(TSAN)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=thread")
    message(STATUS "Thread sanitizer enabled.")
  endif()
endif()

add_subdirectory(faiss)

if(FAISS_ENABLE_VDPU)
  if(TARGET vdpu)
    target_link_libraries(faiss PRIVATE vdpu rt_utils glog::glog ${GFLAGS_LIBRARIES})
  else()
    message(FATAL_ERROR "vdpu_driver target not found for linking")
  endif()
  enable_testing()
endif()

if(FAISS_ENABLE_GPU)
  add_subdirectory(faiss/gpu)
endif()

if(FAISS_ENABLE_PYTHON)
  add_subdirectory(faiss/python)
endif()

if(FAISS_ENABLE_C_API)
  add_subdirectory(c_api)
endif()

add_subdirectory(demos)
add_subdirectory(benchs)
add_subdirectory(tutorial/cpp)

# CTest must be included in the top level to enable `make test` target.
if(BUILD_TESTING)
  add_subdirectory(tests)

  if(FAISS_ENABLE_GPU)
    add_subdirectory(faiss/gpu/test)
  endif()
endif()
