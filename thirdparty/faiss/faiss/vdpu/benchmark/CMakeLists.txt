file(GLOB BENCHMARK_SOURCES "bench_*.cpp")

foreach(BENCH_SRC ${BENCHMARK_SOURCES})
    get_filename_component(BENCH_NAME ${BENCH_SRC} NAME_WE)
    add_executable(${BENCH_NAME} ${BENCH_SRC})

    target_link_libraries(${BENCH_NAME}
        PRIVATE
            faiss
            rt_utils
    )

    target_include_directories(${BENCH_NAME}
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
    )
endforeach()
