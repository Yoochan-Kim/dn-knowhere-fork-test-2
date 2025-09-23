#include "vdpu_test_fixture.h"
#include "catch2/generators/catch_generators.hpp"

auto vdpu_ivf_config = [](knowhere::Json& conf) {
    conf[knowhere::indexparam::NLIST] = 16;
    conf[knowhere::indexparam::NPROBE] = 16;
};

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT Index Registration", "[VDPU_IVF_FLAT][VDPU]") {
    TestRegistration("VDPU_IVF_FLAT");
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT Train", "[VDPU_IVF_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestTrain("VDPU_IVF_FLAT", distance_type, dimension, total_count, vdpu_ivf_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT Add", "[VDPU_IVF_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestAdd("VDPU_IVF_FLAT", distance_type, dimension, total_count, vdpu_ivf_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT Search", "[VDPU_IVF_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestSearch("VDPU_IVF_FLAT", distance_type, dimension, total_count, vdpu_ivf_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT GetVectorByIds", "[VDPU_IVF_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestGetVectorByIds("VDPU_IVF_FLAT", distance_type, dimension, total_count, vdpu_ivf_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT GetIndexMeta", "[VDPU_IVF_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestGetIndexMeta("VDPU_IVF_FLAT", distance_type, dimension, total_count, vdpu_ivf_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT Serialize", "[VDPU_IVF_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestSerialize("VDPU_IVF_FLAT", distance_type, dimension, total_count, vdpu_ivf_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT Recall", "[VDPU_IVF_FLAT][VDPU]") {
    const float kMinRecall = 0.95f;
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);
    TestRecall("VDPU_IVF_FLAT", distance_type, dimension, total_count, kMinRecall, vdpu_ivf_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT Type", "[VDPU_IVF_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestType("VDPU_IVF_FLAT", distance_type, dimension, total_count, vdpu_ivf_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT Dim", "[VDPU_IVF_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestDim("VDPU_IVF_FLAT", distance_type, dimension, total_count, vdpu_ivf_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT Size", "[VDPU_IVF_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestSize("VDPU_IVF_FLAT", distance_type, dimension, total_count, vdpu_ivf_config);
}

TEST_CASE_METHOD(VdpuTestFixture, "VDPU IVF FLAT Count", "[VDPU_IVF_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dimension = GENERATE(512);
    auto total_count = GENERATE(256, 1000);

    TestCount("VDPU_IVF_FLAT", distance_type, dimension, total_count, vdpu_ivf_config);
}