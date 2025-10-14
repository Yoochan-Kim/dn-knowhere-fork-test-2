#include "vdpu_test_fixture.h"

auto vdpu_hnsw_config = [](knowhere::Json& conf) {
    conf[knowhere::indexparam::HNSW_M] = 32;
    conf[knowhere::indexparam::EFCONSTRUCTION] = 50;
    conf[knowhere::indexparam::EF] = 100;
    conf[knowhere::indexparam::USE_ALL_CANDIDATES_FOR_SEARCH] = false;
    conf[knowhere::indexparam::USE_MINIMUM_INDEX_OF_NEIGHBORS] = false;
    conf[knowhere::indexparam::MINIMUM_COUNT] = 1000;
};

struct VdpuHnswTestParams {
    const char* distance_type;
    int dimension;
    int total_count;
};

class VdpuHnswTest : public VdpuTestFixture,
                     public ::testing::WithParamInterface<VdpuHnswTestParams> {};

TEST_F(VdpuTestFixture, VdpuHnswRegistration) {
    TestRegistration("VDPU_HNSW");
}

TEST_P(VdpuHnswTest, Train) {
    auto params = GetParam();
    TestTrain("VDPU_HNSW", params.distance_type, params.dimension, params.total_count, vdpu_hnsw_config);
}

TEST_P(VdpuHnswTest, Add) {
    auto params = GetParam();
    TestAdd("VDPU_HNSW", params.distance_type, params.dimension, params.total_count, vdpu_hnsw_config);
}

TEST_P(VdpuHnswTest, Search) {
    auto params = GetParam();
    TestSearch("VDPU_HNSW", params.distance_type, params.dimension, params.total_count, vdpu_hnsw_config);
}

TEST_P(VdpuHnswTest, Serialize) {
    auto params = GetParam();
    TestSerialize("VDPU_HNSW", params.distance_type, params.dimension, params.total_count, vdpu_hnsw_config);
}

TEST_P(VdpuHnswTest, GetVectorByIds) {
    auto params = GetParam();
    TestGetVectorByIds("VDPU_HNSW", params.distance_type, params.dimension, params.total_count, vdpu_hnsw_config);
}

TEST_P(VdpuHnswTest, Recall) {
    const float kMinRecall = 0.95f;
    auto params = GetParam();
    TestRecall("VDPU_HNSW", params.distance_type, params.dimension, params.total_count, kMinRecall, vdpu_hnsw_config);
}

TEST_P(VdpuHnswTest, Type) {
    auto params = GetParam();
    TestType("VDPU_HNSW", params.distance_type, params.dimension, params.total_count, vdpu_hnsw_config);
}

TEST_P(VdpuHnswTest, Dim) {
    auto params = GetParam();
    TestDim("VDPU_HNSW", params.distance_type, params.dimension, params.total_count, vdpu_hnsw_config);
}

TEST_P(VdpuHnswTest, Size) {
    auto params = GetParam();
    TestSize("VDPU_HNSW", params.distance_type, params.dimension, params.total_count, vdpu_hnsw_config);
}

TEST_P(VdpuHnswTest, Count) {
    auto params = GetParam();
    TestCount("VDPU_HNSW", params.distance_type, params.dimension, params.total_count, vdpu_hnsw_config);
}

INSTANTIATE_TEST_SUITE_P(
    VdpuHnswTests,
    VdpuHnswTest,
    ::testing::Values(
        VdpuHnswTestParams{"L2", 512, 256},
        VdpuHnswTestParams{"L2", 512, 1000},
        VdpuHnswTestParams{"IP", 512, 256},
        VdpuHnswTestParams{"IP", 512, 1000},
        VdpuHnswTestParams{"COSINE", 512, 256},
        VdpuHnswTestParams{"COSINE", 512, 1000}
    )
);