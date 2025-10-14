#include "vdpu_test_fixture.h"

auto vdpu_flat_config = [](knowhere::Json&) {
    // No additional parameters for VDPU_FLAT
};

struct VdpuFlatTestParams {
    const char* distance_type;
    int dimension;
    int total_count;
};

class VdpuFlatTest : public VdpuTestFixture,
                     public ::testing::WithParamInterface<VdpuFlatTestParams> {};

TEST_F(VdpuTestFixture, VdpuFlatRegistration) {
    TestRegistration("VDPU_FLAT");
}

// Parameterized tests
TEST_P(VdpuFlatTest, Train) {
    auto params = GetParam();
    TestTrain("VDPU_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_flat_config);
}

TEST_P(VdpuFlatTest, Add) {
    auto params = GetParam();
    TestAdd("VDPU_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_flat_config);
}

TEST_P(VdpuFlatTest, Search) {
    auto params = GetParam();
    TestSearch("VDPU_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_flat_config);
}

TEST_P(VdpuFlatTest, Serialize) {
    auto params = GetParam();
    TestSerialize("VDPU_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_flat_config);
}

TEST_P(VdpuFlatTest, GetVectorByIds) {
    auto params = GetParam();
    TestGetVectorByIds("VDPU_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_flat_config);
}

TEST_P(VdpuFlatTest, Recall) {
    const float kMinRecall = 1.0f;
    auto params = GetParam();
    TestRecall("VDPU_FLAT", params.distance_type, params.dimension, params.total_count, kMinRecall, vdpu_flat_config);
}

TEST_P(VdpuFlatTest, Type) {
    auto params = GetParam();
    TestType("VDPU_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_flat_config);
}

TEST_P(VdpuFlatTest, Dim) {
    auto params = GetParam();
    TestDim("VDPU_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_flat_config);
}

TEST_P(VdpuFlatTest, Size) {
    auto params = GetParam();
    TestSize("VDPU_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_flat_config);
}

TEST_P(VdpuFlatTest, Count) {
    auto params = GetParam();
    TestCount("VDPU_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_flat_config);
}

INSTANTIATE_TEST_SUITE_P(
    VdpuFlatTests,
    VdpuFlatTest,
    ::testing::Values(
        VdpuFlatTestParams{"L2", 512, 256},
        VdpuFlatTestParams{"L2", 512, 1000},
        VdpuFlatTestParams{"IP", 512, 256},
        VdpuFlatTestParams{"IP", 512, 1000},
        VdpuFlatTestParams{"COSINE", 512, 256},
        VdpuFlatTestParams{"COSINE", 512, 1000}
    )
);