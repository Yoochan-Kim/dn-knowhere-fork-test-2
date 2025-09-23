#include "vdpu_test_fixture.h"
#include "catch2/generators/catch_generators.hpp"

auto vdpu_nsw_config = [](knowhere::Json& conf) {
    conf[knowhere::indexparam::HNSW_M] = 32;
    conf[knowhere::indexparam::EFCONSTRUCTION] = 50;
    conf[knowhere::indexparam::EF] = 100;
    conf[knowhere::indexparam::USE_ALL_CANDIDATES_FOR_SEARCH] = false;
    conf[knowhere::indexparam::USE_MINIMUM_INDEX_OF_NEIGHBORS] = false;
    conf[knowhere::indexparam::MINIMUM_COUNT] = 1000;
};

TEST_CASE_METHOD(VdpuTestFixture, "VDPU NSW Index Registration", "[VDPU_NSW][VDPU]") {
    TestRegistration("VDPU_NSW");
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU NSW Train", "[VDPU_NSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestTrain("VDPU_NSW", distance_type, dimension, total_count, vdpu_nsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU NSW Add", "[VDPU_NSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestAdd("VDPU_NSW", distance_type, dimension, total_count, vdpu_nsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU NSW GetVectorByIds", "[VDPU_NSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestGetVectorByIds("VDPU_NSW", distance_type, dimension, total_count, vdpu_nsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU NSW Search", "[VDPU_NSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestSearch("VDPU_NSW", distance_type, dimension, total_count, vdpu_nsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU NSW Serialize", "[VDPU_NSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestSerialize("VDPU_NSW", distance_type, dimension, total_count, vdpu_nsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU NSW Recall", "[VDPU_NSW][VDPU]") {
    const float kMinRecall = 0.95f;
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestRecall("VDPU_NSW", distance_type, dimension, total_count, kMinRecall, vdpu_nsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU NSW Type", "[VDPU_NSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestType("VDPU_NSW", distance_type, dimension, total_count, vdpu_nsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU NSW Dim", "[VDPU_NSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestDim("VDPU_NSW", distance_type, dimension, total_count, vdpu_nsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU NSW Size", "[VDPU_NSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestSize("VDPU_NSW", distance_type, dimension, total_count, vdpu_nsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU NSW Count", "[VDPU_NSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestCount("VDPU_NSW", distance_type, dimension, total_count, vdpu_nsw_config);
}