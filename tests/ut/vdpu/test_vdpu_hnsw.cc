#include "vdpu_test_fixture.h"
#include "catch2/generators/catch_generators.hpp"

auto vdpu_hnsw_config = [](knowhere::Json& conf) {
    conf[knowhere::indexparam::HNSW_M] = 32;
    conf[knowhere::indexparam::EFCONSTRUCTION] = 50;
    conf[knowhere::indexparam::EF] = 100;
    conf[knowhere::indexparam::USE_ALL_CANDIDATES_FOR_SEARCH] = false;
    conf[knowhere::indexparam::USE_MINIMUM_INDEX_OF_NEIGHBORS] = false;
    conf[knowhere::indexparam::MINIMUM_COUNT] = 1000;
};

TEST_CASE_METHOD(VdpuTestFixture, "VDPU HNSW Index Registration", "[VDPU_HNSW][VDPU]") {
    TestRegistration("VDPU_HNSW");
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU HNSW Train", "[VDPU_HNSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestTrain("VDPU_HNSW", distance_type, dimension, total_count, vdpu_hnsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU HNSW Add", "[VDPU_HNSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestAdd("VDPU_HNSW", distance_type, dimension, total_count, vdpu_hnsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU HNSW Search", "[VDPU_HNSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestSearch("VDPU_HNSW", distance_type, dimension, total_count, vdpu_hnsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU HNSW Serialize", "[VDPU_HNSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestSerialize("VDPU_HNSW", distance_type, dimension, total_count, vdpu_hnsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU HNSW GetVectorByIds", "[VDPU_HNSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestGetVectorByIds("VDPU_HNSW", distance_type, dimension, total_count, vdpu_hnsw_config);
}


TEST_CASE_METHOD(VdpuTestFixture, "VDPU HNSW Recall", "[VDPU_HNSW][VDPU]") {
    const float kMinRecall = 0.95f;
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestRecall("VDPU_HNSW", distance_type, dimension, total_count, kMinRecall, vdpu_hnsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU HNSW Type", "[VDPU_HNSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestType("VDPU_HNSW", distance_type, dimension, total_count, vdpu_hnsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU HNSW Dim", "[VDPU_HNSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestDim("VDPU_HNSW", distance_type, dimension, total_count, vdpu_hnsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU HNSW Size", "[VDPU_HNSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestSize("VDPU_HNSW", distance_type, dimension, total_count, vdpu_hnsw_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU HNSW Count", "[VDPU_HNSW][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestCount("VDPU_HNSW", distance_type, dimension, total_count, vdpu_hnsw_config);
}