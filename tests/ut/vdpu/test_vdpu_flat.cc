#include "vdpu_test_fixture.h"
#include "catch2/generators/catch_generators.hpp"

auto vdpu_flat_config = [](knowhere::Json&) {
    // No additional parameters for VDPU_FLAT
};

TEST_CASE_METHOD(VdpuTestFixture, "VDPU FLAT Index Registration", "[VDPU_FLAT][VDPU]") {
    TestRegistration("VDPU_FLAT");
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU FLAT Train", "[VDPU_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestTrain("VDPU_FLAT", distance_type, dimension, total_count, vdpu_flat_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU FLAT Add", "[VDPU_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestAdd("VDPU_FLAT", distance_type, dimension, total_count, vdpu_flat_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU FLAT Search", "[VDPU_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestSearch("VDPU_FLAT", distance_type, dimension, total_count, vdpu_flat_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU FLAT Data Types", "[VDPU_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestDataTypes("VDPU_FLAT", distance_type, dimension, total_count, vdpu_flat_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU FLAT Serialize", "[VDPU_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestSerialize("VDPU_FLAT", distance_type, dimension, total_count, vdpu_flat_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU FLAT Recall", "[VDPU_FLAT][VDPU]") {
    const float kMinRecall = 1.0f;
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestRecall("VDPU_FLAT", distance_type, dimension, total_count, kMinRecall, vdpu_flat_config);
}