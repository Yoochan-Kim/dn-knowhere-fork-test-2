file(GLOB VDPU_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/impl/*.cpp"
)

file(GLOB VDPU_HEADERS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/impl/*.h"
)

# Pass VDPU sources and headers to parent scope (for inclusion in faiss library)
set(VDPU_SOURCES_FOR_FAISS ${VDPU_SOURCES} PARENT_SCOPE)
set(VDPU_HEADERS_FOR_FAISS ${VDPU_HEADERS} PARENT_SCOPE)
set(VDPU_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR} PARENT_SCOPE)

if(BUILD_BENCHMARKS)
    add_subdirectory(benchmark)
else()
    add_subdirectory(test)
endif()
