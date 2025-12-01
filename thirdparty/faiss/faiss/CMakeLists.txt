# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Get the project root directory (3 levels up from current CMakeLists.txt)
get_filename_component(KNOWHERE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

# Set common include directories for all targets
set(COMMON_INCLUDE_DIRS
  $<BUILD_INTERFACE:${KNOWHERE_ROOT}/include>
  $<BUILD_INTERFACE:${KNOWHERE_ROOT}/src>
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
)

if(DEFINED FAISS_MILVUS_COMMON_INCLUDE_DIR AND FAISS_MILVUS_COMMON_INCLUDE_DIR)
  list(APPEND COMMON_INCLUDE_DIRS $<BUILD_INTERFACE:${FAISS_MILVUS_COMMON_INCLUDE_DIR}>)
endif()

if(Boost_FOUND)
  list(APPEND COMMON_INCLUDE_DIRS ${Boost_INCLUDE_DIRS})
endif()

if("${CMAKE_SYSTEM}" MATCHES "Linux")
  file(GLOB AVX2_CPP "*avx.cpp" "impl/*avx.cpp" "utils/*avx2.cpp")
  add_library(faiss_avx2 OBJECT ${AVX2_CPP})
  target_compile_options(faiss_avx2 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma -mf16c -mpopcnt>)
  target_include_directories(faiss_avx2 PUBLIC ${COMMON_INCLUDE_DIRS})
  set_target_properties(faiss_avx2 PROPERTIES POSITION_INDEPENDENT_CODE ON)

  file(GLOB AVX512_CPP "*avx512.cpp" "impl/*avx512.cpp" "utils/*avx512.cpp")
  add_library(faiss_avx512 OBJECT ${AVX512_CPP})
  target_compile_options(faiss_avx512 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mavx512f -mavx512dq -mavx512bw
                         -mavx512vl -mfma -mf16c -mpopcnt>)
  target_include_directories(faiss_avx512 PUBLIC ${COMMON_INCLUDE_DIRS})
  set_target_properties(faiss_avx512 PROPERTIES POSITION_INDEPENDENT_CODE ON)

  set(KNOWHERE_UTILS_SRC
    ${KNOWHERE_ROOT}/src/simd/distances_ref.cc
    ${KNOWHERE_ROOT}/src/simd/hook.cc
    ${KNOWHERE_ROOT}/src/simd/distances_sse.cc
    ${KNOWHERE_ROOT}/src/simd/distances_avx.cc
    ${KNOWHERE_ROOT}/src/simd/distances_avx512.cc
    ${KNOWHERE_ROOT}/src/simd/distances_avx512icx.cc
    ${KNOWHERE_ROOT}/src/common/utils.cc
    ${KNOWHERE_ROOT}/src/common/config.cc
    ${KNOWHERE_ROOT}/src/common/log.cc
    ${KNOWHERE_ROOT}/src/common/range_util.cc
    ${KNOWHERE_ROOT}/src/io/memory_io.cc
  )

  add_library(knowhere_utils STATIC ${KNOWHERE_UTILS_SRC})

  target_include_directories(knowhere_utils PUBLIC ${COMMON_INCLUDE_DIRS})
  target_link_libraries(knowhere_utils PUBLIC Boost::boost xxHash::xxhash)

  set(SSE42_FLAGS "-msse4.2")
  set(SSE42_POPCNT_FLAGS "-msse4.2 -mpopcnt")
  set(AVX2_FLAGS "-mavx2 -mfma -mf16c -mpopcnt")
  set(AVX512_FLAGS "-mavx512f -mavx512dq -mavx512bw -mavx512vl -mpopcnt")
  set(ICX_FLAGS "-march=icelake-server")

  set_source_files_properties("${KNOWHERE_ROOT}/src/simd/distances_ref.cc" "${KNOWHERE_ROOT}/src/simd/hook.cc"
    PROPERTIES COMPILE_FLAGS ${SSE42_FLAGS})
  set_source_files_properties("${KNOWHERE_ROOT}/src/simd/distances_sse.cc"
    PROPERTIES COMPILE_FLAGS ${SSE42_POPCNT_FLAGS})
  set_source_files_properties("${KNOWHERE_ROOT}/src/simd/distances_avx.cc"
    PROPERTIES COMPILE_FLAGS ${AVX2_FLAGS})
  set_source_files_properties("${KNOWHERE_ROOT}/src/simd/distances_avx512.cc"
    PROPERTIES COMPILE_FLAGS ${AVX512_FLAGS})
  set_source_files_properties("${KNOWHERE_ROOT}/src/simd/distances_avx512icx.cc"
    PROPERTIES COMPILE_FLAGS ${ICX_FLAGS})

  set_target_properties(knowhere_utils PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    EXPORT_NAME knowhere_utils
  )
endif()

set(FAISS_SRC
  AutoTune.cpp
  Clustering.cpp
  FaissHook.cpp
  IVFlib.cpp
  Index.cpp
  Index2Layer.cpp
  IndexAdditiveQuantizer.cpp
  IndexAdditiveQuantizerFastScan.cpp
  IndexBinary.cpp
  IndexBinaryFlat.cpp
  IndexBinaryFromFloat.cpp
  IndexBinaryHNSW.cpp
  IndexBinaryHash.cpp
  IndexBinaryIVF.cpp
  IndexCosine.cpp
  IndexFastScan.cpp
  IndexFlat.cpp
  IndexFlatCodes.cpp
  IndexHNSW.cpp
  IndexIDMap.cpp
  IndexIVF.cpp
  #IndexIVFThreadSafe.cpp
  IndexIVFAdditiveQuantizer.cpp
  IndexIVFAdditiveQuantizerFastScan.cpp
  IndexIVFFastScan.cpp
  IndexIVFFlat.cpp
  IndexIVFIndependentQuantizer.cpp
  IndexIVFPQ.cpp
  IndexIVFPQFastScan.cpp
  IndexIVFPQR.cpp
  IndexIVFRaBitQ.cpp
  IndexIVFSpectralHash.cpp
  IndexLSH.cpp
  IndexNNDescent.cpp
  IndexLattice.cpp
  IndexNSG.cpp
  IndexPQ.cpp
  IndexPQFastScan.cpp
  IndexPreTransform.cpp
  #IndexRHNSW.cpp
  IndexRaBitQ.cpp
  IndexRefine.cpp
  IndexReplicas.cpp
  #IndexSQHybrid.cpp
  IndexRowwiseMinMax.cpp
  IndexScalarQuantizer.cpp
  IndexScaNN.cpp
  IndexShards.cpp
  IndexShardsIVF.cpp
  MatrixStats.cpp
  MetaIndexes.cpp
  VectorTransform.cpp
  clone_index.cpp
  index_factory.cpp
  IndexIVFScalarQuantizerCC.cpp
  impl/AuxIndexStructures.cpp
  impl/FaissException.cpp
  impl/HNSW.cpp
  impl/IDSelector.cpp
  impl/NSG.cpp
  impl/PolysemousTraining.cpp
  impl/ProductQuantizer.cpp
  #impl/RHNSW.cpp
  impl/AdditiveQuantizer.cpp
  impl/ResidualQuantizer.cpp
  impl/LocalSearchQuantizer.cpp
  impl/ScalarQuantizer.cpp
  impl/ScalarQuantizerDC.cpp
  impl/ScalarQuantizerOp.cpp
  impl/index_read.cpp
  impl/index_write.cpp
  impl/io.cpp
  impl/kmeans1d.cpp
  impl/lattice_Zn.cpp
  impl/pq4_fast_scan.cpp
  impl/pq4_fast_scan_search_1.cpp
  impl/pq4_fast_scan_search_qbs.cpp
  impl/io.cpp
  impl/lattice_Zn.cpp
  impl/ProductAdditiveQuantizer.cpp
  impl/RaBitQuantizer.cpp
  impl/mapped_io.cpp
  impl/zerocopy_io.cpp
  impl/CodePacker.cpp
  impl/NNDescent.cpp
  impl/residual_quantizer_encode_steps.cpp
  invlists/BlockInvertedLists.cpp
  invlists/DirectMap.cpp
  invlists/InvertedLists.cpp
  invlists/InvertedListsIOHook.cpp
  utils/Heap.cpp
  utils/WorkerThread.cpp
  utils/binary_distances.cpp
  utils/distances.cpp
  utils/distances_simd.cpp
  utils/extra_distances.cpp
  utils/hamming.cpp
  utils/sorting.cpp
  utils/partitioning.cpp
  utils/quantize_lut.cpp
  utils/random.cpp
  utils/utils.cpp
  utils/bit_table.cpp
  utils/data_backup_file.cpp
)

if("${CMAKE_SYSTEM}" MATCHES "Linux")
  set(FAISS_SRC
          ${FAISS_SRC}
          $<TARGET_OBJECTS:faiss_avx2>
          $<TARGET_OBJECTS:faiss_avx512>
        )
endif()

set(FAISS_HEADERS
  AutoTune.h
  Clustering.h
  FaissHook.h
  IVFlib.h
  Index.h
  Index2Layer.h
  IndexAdditiveQuantizer.h
  IndexAdditiveQuantizerFastScan.h
  IndexBinary.h
  IndexBinaryFlat.h
  IndexBinaryFromFloat.h
  IndexBinaryHNSW.h
  IndexBinaryHash.h
  IndexBinaryIVF.h
  IndexCosine.h
  IndexFastScan.h
  IndexFlat.h
  IndexFlatCodes.h
  IndexHNSW.h
  IndexIDMap.h
  IndexIVF.h
  IndexIVFAdditiveQuantizer.h
  IndexIVFAdditiveQuantizerFastScan.h
  IndexIVFFastScan.h
  IndexIVFFlat.h
  IndexIVFIndependentQuantizer.h
  IndexIVFPQ.h
  IndexIVFPQFastScan.h
  IndexIVFPQR.h
  IndexIVFSpectralHash.h
  IndexLSH.h
  IndexLattice.h
  IndexNNDescent.h
  IndexNSG.h
  IndexPQ.h
  IndexPQFastScan.h
  IndexPreTransform.h
  #IndexRHNSW.h
  IndexRaBitQ.h
  IndexRefine.h
  IndexReplicas.h
  IndexAdditiveQuantizer.h
  #IndexSQHybrid.h
  IndexRowwiseMinMax.h
  IndexScalarQuantizer.h
  IndexIVFScalarQuantizerCC.h
  IndexScaNN.h
  IndexShards.h
  IndexShardsIVF.h
  MatrixStats.h
  MetaIndexes.h
  MetricType.h
  VectorTransform.h
  clone_index.h
  index_factory.h
  index_io.h
  impl/AdditiveQuantizer.h
  impl/AuxIndexStructures.h
  impl/FaissAssert.h
  impl/FaissException.h
  impl/HNSW.h
  impl/IDSelector.h
  impl/LocalSearchQuantizer.h
  impl/NNDescent.h
  impl/NSG.h
  impl/PolysemousTraining.h
  impl/ProductQuantizer-inl.h
  impl/ProductQuantizer.h
  #impl/RHNSW.h
  impl/ProductAdditiveQuantizer.h
  impl/RaBitQuantizer.h
  impl/ResidualQuantizer.h
  impl/ResultHandler.h
  impl/ScalarQuantizer.h
  impl/ScalarQuantizerCodec.h
  impl/ScalarQuantizerDC.h
  impl/ScalarQuantizerOp.h
  impl/ThreadedIndex-inl.h
  impl/ThreadedIndex.h
  impl/io.h
  impl/io_macros.h
  impl/kmeans1d.h
  impl/lattice_Zn.h
  impl/platform_macros.h
  impl/pq4_fast_scan.h
  impl/simd_result_handlers.h
  impl/mapped_io.h
  impl/zerocopy_io.h
  impl/CodePacker.h
  impl/residual_quantizer_encode_steps.h
  invlists/BlockInvertedLists.h
  invlists/DirectMap.h
  invlists/InvertedLists.h
  invlists/InvertedListsIOHook.h
  utils/AlignedTable.h
  utils/Heap.h
  utils/WorkerThread.h
  utils/binary_distances.h
  utils/distances.h
  utils/extra_distances-inl.h
  utils/extra_distances.h
  utils/hamming-inl.h
  utils/hamming.h
  utils/jaccard-inl.h
  utils/sorting.h
  utils/ordered_key_value.h
  utils/partitioning.h
  utils/quantize_lut.h
  utils/random.h
  utils/simdlib.h
  utils/simdlib_avx2.h
  utils/simdlib_emulated.h
  utils/simdlib_neon.h
  utils/structure-inl.h
  utils/utils.h
  utils/data_backup_file.h
)

# OK for MSYS
# if(NOT WIN32)
  list(APPEND FAISS_SRC invlists/OnDiskInvertedLists.cpp)
  list(APPEND FAISS_HEADERS invlists/OnDiskInvertedLists.h)
# endif()

if(FAISS_ENABLE_VDPU AND "${CMAKE_SYSTEM}" MATCHES "Linux")
  # Add VDPU-specific include directories and dependencies
  target_include_directories(knowhere_utils INTERFACE
    $<BUILD_INTERFACE:${vdpu_driver_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${rt_utils_SOURCE_DIR}/include>
  )
  target_link_libraries(knowhere_utils PUBLIC
    glog::glog
    vdpu
  )
  # Add knowhere_utils to export set
  install(TARGETS knowhere_utils
    EXPORT faiss-targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
  # Add VDPU sources and headers
  add_subdirectory(vdpu)
  list(APPEND FAISS_SRC ${VDPU_SOURCES_FOR_FAISS})
  list(APPEND FAISS_HEADERS ${VDPU_HEADERS_FOR_FAISS})
  enable_testing()
endif()

# Export FAISS_HEADERS variable to parent scope.
set(FAISS_HEADERS ${FAISS_HEADERS} PARENT_SCOPE)

add_library(faiss ${FAISS_SRC})
#add_library(faiss_avx2 ${FAISS_SRC})

#if(NOT FAISS_OPT_LEVEL STREQUAL "avx2" AND NOT FAISS_OPT_LEVEL STREQUAL "avx512")
#  set_target_properties(faiss_avx2 PROPERTIES EXCLUDE_FROM_ALL TRUE)
#endif()
#if(NOT WIN32)
#  target_compile_options(faiss_avx2 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma -mf16c -mpopcnt>)
#else()
#  # MSVC enables FMA with /arch:AVX2; no separate flags for F16C, POPCNT
#  # Ref. FMA (under /arch:AVX2): https://docs.microsoft.com/en-us/cpp/build/reference/arch-x64
#  # Ref. F16C (2nd paragraph): https://walbourn.github.io/directxmath-avx2/
#  # Ref. POPCNT: https://docs.microsoft.com/en-us/cpp/intrinsics/popcnt16-popcnt-popcnt64
#  target_compile_options(faiss_avx2 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
#endif()

# add_library(faiss_avx512 ${FAISS_SRC})
# if(NOT FAISS_OPT_LEVEL STREQUAL "avx512")
#   set_target_properties(faiss_avx512 PROPERTIES EXCLUDE_FROM_ALL TRUE)
# endif()
# if(NOT WIN32)
#   # All modern CPUs support F, CD, VL, DQ, BW extensions.
#   # Ref: https://en.wikipedia.org/wiki/AVX512
#   target_compile_options(faiss_avx512 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma -mf16c -mavx512f -mavx512cd -mavx512vl -mavx512dq -mavx512bw -mpopcnt>)
# else()
#   target_compile_options(faiss_avx512 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX512>)
#   # we need bigobj for the swig wrapper
#   add_compile_options(/bigobj)
# endif()

# Handle `#include <faiss/foo.h>`.
target_include_directories(faiss PUBLIC
  $<BUILD_INTERFACE:${COMMON_INCLUDE_DIRS}>)
if("${CMAKE_SYSTEM}" MATCHES "Linux")
  target_link_libraries(faiss PUBLIC knowhere_utils)
endif()
# Handle `#include <faiss/foo.h>`.
#target_include_directories(faiss_avx2 PUBLIC
#  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>)
# Handle `#include <faiss/foo.h>`.
# target_include_directories(faiss_avx512 PUBLIC
#   $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>)

set_target_properties(faiss PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  WINDOWS_EXPORT_ALL_SYMBOLS ON
)
#set_target_properties(faiss_avx2 PROPERTIES
#  POSITION_INDEPENDENT_CODE ON
#  WINDOWS_EXPORT_ALL_SYMBOLS ON
#)
# set_target_properties(faiss_avx512 PROPERTIES
#   POSITION_INDEPENDENT_CODE ON
#   WINDOWS_EXPORT_ALL_SYMBOLS ON
# )

if(WIN32)
  target_compile_definitions(faiss PRIVATE FAISS_MAIN_LIB)
  #target_compile_definitions(faiss_avx2 PRIVATE FAISS_MAIN_LIB)
  # target_compile_definitions(faiss_avx512 PRIVATE FAISS_MAIN_LIB)
endif()

string(FIND "${CMAKE_CXX_FLAGS}" "FINTEGER" finteger_idx)
if (${finteger_idx} EQUAL -1)
  target_compile_definitions(faiss PRIVATE FINTEGER=int)
endif()
target_compile_options(faiss PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-msse4.2 -mpopcnt>)
#target_compile_definitions(faiss_avx2 PRIVATE FINTEGER=int)
# target_compile_definitions(faiss_avx512 PRIVATE FINTEGER=int)

find_package(OpenMP REQUIRED)
target_link_libraries(faiss PRIVATE OpenMP::OpenMP_CXX)
#target_link_libraries(faiss_avx2 PRIVATE OpenMP::OpenMP_CXX)
# target_link_libraries(faiss_avx512 PRIVATE OpenMP::OpenMP_CXX)

find_package(MKL)
if(MKL_FOUND AND FAISS_WITH_MKL)
  target_link_libraries(faiss PRIVATE ${MKL_LIBRARIES})
  #target_link_libraries(faiss_avx2 PRIVATE ${MKL_LIBRARIES})
  # target_link_libraries(faiss_avx512 PRIVATE ${MKL_LIBRARIES})
else()
  message(STATUS "Build Faiss with OpenBlas/LAPACK")
  find_package(BLAS REQUIRED)
  message(STATUS "Faiss BLAS libraries: ${BLAS_LIBRARIES}")
  target_link_libraries(faiss PRIVATE ${BLAS_LIBRARIES})
  #target_link_libraries(faiss_avx2 PRIVATE ${BLAS_LIBRARIES})
  # target_link_libraries(faiss_avx512 PRIVATE ${BLAS_LIBRARIES})

  find_package(LAPACK REQUIRED)
  message(STATUS "Faiss LAPACK libraries: ${BLAS_LIBRARIES}")
  target_link_libraries(faiss PRIVATE ${LAPACK_LIBRARIES})
  #target_link_libraries(faiss_avx2 PRIVATE ${LAPACK_LIBRARIES})
  # target_link_libraries(faiss_avx512 PRIVATE ${LAPACK_LIBRARIES})
endif()

install(TARGETS faiss
  EXPORT faiss-targets
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
#if(FAISS_OPT_LEVEL STREQUAL "avx2")
#  install(TARGETS faiss_avx2
#    EXPORT faiss-targets
#    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
#    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
#  )
#endif()
# if(FAISS_OPT_LEVEL STREQUAL "avx512")
#   install(TARGETS faiss_avx2 faiss_avx512
#     EXPORT faiss-targets
#     ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
#     LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
#   )
# endif()

foreach(header ${FAISS_HEADERS})
  get_filename_component(dir ${header} DIRECTORY )
  install(FILES ${header}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/faiss/${dir}
  )
endforeach()

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  "${PROJECT_BINARY_DIR}/cmake/faiss-config-version.cmake"
  VERSION ${CMAKE_PROJECT_VERSION}
  COMPATIBILITY AnyNewerVersion
)

configure_file(${PROJECT_SOURCE_DIR}/cmake/faiss-config.cmake.in
  ${PROJECT_BINARY_DIR}/cmake/faiss-config.cmake
  COPYONLY
)
install(FILES ${PROJECT_BINARY_DIR}/cmake/faiss-config.cmake
  ${PROJECT_BINARY_DIR}/cmake/faiss-config-version.cmake
  DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/faiss
)

install(EXPORT faiss-targets
  DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/faiss
)
