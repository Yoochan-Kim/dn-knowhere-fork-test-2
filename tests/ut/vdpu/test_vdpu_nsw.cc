#include "vdpu_test_fixture.h"

auto vdpu_nsw_config = [](knowhere::Json& conf) {
    conf[knowhere::indexparam::HNSW_M] = 32;
    conf[knowhere::indexparam::EFCONSTRUCTION] = 50;
    conf[knowhere::indexparam::EF] = 100;
    conf[knowhere::indexparam::USE_ALL_CANDIDATES_FOR_SEARCH] = false;
    conf[knowhere::indexparam::USE_MINIMUM_INDEX_OF_NEIGHBORS] = false;
    conf[knowhere::indexparam::MINIMUM_COUNT] = 1000;
};

struct VdpuNswTestParams {
    const char* distance_type;
    int dimension;
    int total_count;
};

class VdpuNswTest : public VdpuTestFixture,
                    public ::testing::WithParamInterface<VdpuNswTestParams> {};

TEST_F(VdpuTestFixture, VdpuNswRegistration) {
    TestRegistration("VDPU_NSW");
}

TEST_P(VdpuNswTest, Train) {
    auto params = GetParam();
    TestTrain("VDPU_NSW", params.distance_type, params.dimension, params.total_count, vdpu_nsw_config);
}

TEST_P(VdpuNswTest, Add) {
    auto params = GetParam();
    TestAdd("VDPU_NSW", params.distance_type, params.dimension, params.total_count, vdpu_nsw_config);
}

TEST_P(VdpuNswTest, GetVectorByIds) {
    auto params = GetParam();
    TestGetVectorByIds("VDPU_NSW", params.distance_type, params.dimension, params.total_count, vdpu_nsw_config);
}

TEST_P(VdpuNswTest, Search) {
    auto params = GetParam();
    TestSearch("VDPU_NSW", params.distance_type, params.dimension, params.total_count, vdpu_nsw_config);
}

TEST_P(VdpuNswTest, Serialize) {
    auto params = GetParam();
    TestSerialize("VDPU_NSW", params.distance_type, params.dimension, params.total_count, vdpu_nsw_config);
}

TEST_P(VdpuNswTest, Recall) {
    const float kMinRecall = 0.95f;
    auto params = GetParam();
    TestRecall("VDPU_NSW", params.distance_type, params.dimension, params.total_count, kMinRecall, vdpu_nsw_config);
}

TEST_P(VdpuNswTest, Type) {
    auto params = GetParam();
    TestType("VDPU_NSW", params.distance_type, params.dimension, params.total_count, vdpu_nsw_config);
}

TEST_P(VdpuNswTest, Dim) {
    auto params = GetParam();
    TestDim("VDPU_NSW", params.distance_type, params.dimension, params.total_count, vdpu_nsw_config);
}

TEST_P(VdpuNswTest, Size) {
    auto params = GetParam();
    TestSize("VDPU_NSW", params.distance_type, params.dimension, params.total_count, vdpu_nsw_config);
}

TEST_P(VdpuNswTest, Count) {
    auto params = GetParam();
    TestCount("VDPU_NSW", params.distance_type, params.dimension, params.total_count, vdpu_nsw_config);
}

INSTANTIATE_TEST_SUITE_P(
    VdpuNswTests,
    VdpuNswTest,
    ::testing::Values(
        VdpuNswTestParams{"L2", 512, 256},
        VdpuNswTestParams{"L2", 512, 1000},
        VdpuNswTestParams{"IP", 512, 256},
        VdpuNswTestParams{"IP", 512, 1000},
        VdpuNswTestParams{"COSINE", 512, 256},
        VdpuNswTestParams{"COSINE", 512, 1000}
    )
);