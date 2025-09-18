find_package(GTest REQUIRED)
find_package(glog REQUIRED)

if(STRESS_TEST)
  set(VDPU_UNIT_TESTS ${VDPU_UNIT_TESTS} test_vdpu_index_stress)
else()
  set(VDPU_UNIT_TESTS ${VDPU_UNIT_TESTS}
    test_vdpu_dis_com
    test_vdpu_index
    test_vdpu_index_hnsw
    test_vdpu_index_flat
    test_vdpu_index_ivfflat
    test_vdpu_index_nsw
    )
endif()

if(COV)
    add_compile_options(--coverage -g -O0)
    add_link_options(--coverage -g)
endif()

foreach(test_name ${VDPU_UNIT_TESTS})
  add_executable(${test_name} ${test_name}.cpp)
  target_include_directories(${test_name} PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/..
  )
  target_link_libraries(${test_name} PRIVATE
    faiss
    vdpu
    rt_utils
    GTest::gtest
    GTest::gtest_main
    glog::glog
    pthread
  )
  add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()
