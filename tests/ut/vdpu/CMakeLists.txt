# VDPU tests
knowhere_file_glob(GLOB_RECURSE VDPU_TEST_SRCS *.cc)

add_executable(knowhere_vdpu_tests ${VDPU_TEST_SRCS})

set_target_properties(knowhere_vdpu_tests PROPERTIES
  CXX_STANDARD 17
)

target_link_libraries(knowhere_vdpu_tests PRIVATE
        GTest::gtest
        GTest::gtest_main
        atomic
        stdc++fs
        knowhere)