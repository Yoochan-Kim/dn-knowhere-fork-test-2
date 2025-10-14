#include "vdpu_test_fixture.h"

auto vdpu_ivf_config = [](knowhere::Json& conf) {
    conf[knowhere::indexparam::NLIST] = 16;
    conf[knowhere::indexparam::NPROBE] = 16;
};

struct VdpuIvfTestParams {
    const char* distance_type;
    int dimension;
    int total_count;
};

class VdpuIvfTest : public VdpuTestFixture,
                    public ::testing::WithParamInterface<VdpuIvfTestParams> {};

TEST_F(VdpuTestFixture, VdpuIvfRegistration) {
    TestRegistration("VDPU_IVF_FLAT");
}

TEST_P(VdpuIvfTest, Train) {
    auto params = GetParam();
    TestTrain("VDPU_IVF_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_ivf_config);
}

TEST_P(VdpuIvfTest, Add) {
    auto params = GetParam();
    TestAdd("VDPU_IVF_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_ivf_config);
}

TEST_P(VdpuIvfTest, Search) {
    auto params = GetParam();
    TestSearch("VDPU_IVF_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_ivf_config);
}

TEST_P(VdpuIvfTest, GetVectorByIds) {
    auto params = GetParam();
    TestGetVectorByIds("VDPU_IVF_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_ivf_config);
}

TEST_P(VdpuIvfTest, GetIndexMeta) {
    auto params = GetParam();
    TestGetIndexMeta("VDPU_IVF_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_ivf_config);
}

TEST_P(VdpuIvfTest, Serialize) {
    auto params = GetParam();
    TestSerialize("VDPU_IVF_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_ivf_config);
}

TEST_P(VdpuIvfTest, Recall) {
    const float kMinRecall = 0.95f;
    auto params = GetParam();
    TestRecall("VDPU_IVF_FLAT", params.distance_type, params.dimension, params.total_count, kMinRecall, vdpu_ivf_config);
}

TEST_P(VdpuIvfTest, Type) {
    auto params = GetParam();
    TestType("VDPU_IVF_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_ivf_config);
}

TEST_P(VdpuIvfTest, Dim) {
    auto params = GetParam();
    TestDim("VDPU_IVF_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_ivf_config);
}

TEST_P(VdpuIvfTest, Size) {
    auto params = GetParam();
    TestSize("VDPU_IVF_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_ivf_config);
}

TEST_P(VdpuIvfTest, Count) {
    auto params = GetParam();
    TestCount("VDPU_IVF_FLAT", params.distance_type, params.dimension, params.total_count, vdpu_ivf_config);
}

INSTANTIATE_TEST_SUITE_P(
    VdpuIvfTests,
    VdpuIvfTest,
    ::testing::Values(
        VdpuIvfTestParams{"L2", 512, 256},
        VdpuIvfTestParams{"L2", 512, 1000},
        VdpuIvfTestParams{"IP", 512, 256},
        VdpuIvfTestParams{"IP", 512, 1000},
        VdpuIvfTestParams{"COSINE", 512, 256},
        VdpuIvfTestParams{"COSINE", 512, 1000}
    )
);