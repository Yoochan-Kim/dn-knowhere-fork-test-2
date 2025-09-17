#include <faiss/IndexFlat.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndex.h>
#include <gtest/gtest.h>
#include <rt_utils/utils.h>
#include <vector>

class VdpuIndexTest : public ::testing::Test {
   protected:
    void SetUp() override {
        vdpu_config.vdpu_min_idset_size = 32;
        vdpu_config.vdpu_sw_reset = false;
        vdpu_config.log_idset = true;
        index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
                vdpu_config, dimension);
    }

    static constexpr int dimension = 512;
    faiss::vdpu::VdpuConfig vdpu_config;
    std::unique_ptr<faiss::vdpu::VdpuIndex<faiss::IndexFlat>> index;
};

TEST_F(VdpuIndexTest, VdpuInitialization) {
    EXPECT_TRUE(index->is_vdpu_available());
}

TEST_F(VdpuIndexTest, VdpuConfiguration) {
    const auto& config = index->vdpu_config;
    EXPECT_EQ(config.vdpu_min_idset_size, 32);
    EXPECT_EQ(config.vdpu_sw_reset, false);
    EXPECT_EQ(config.log_idset, true);
}

TEST_F(VdpuIndexTest, AddVectorsToVdpuMemory) {
    std::vector<float> test_vectors =
            rt_utils::normed_vector_gen<float>(dimension, 10, 47);
    EXPECT_NO_THROW(
            { index->add_vectors_to_vdpu_mem(10, test_vectors.data(), 0); });
}

struct VdpuIndexDimensionTestParam {
    int dimension;
    bool should_succeed;
    
    VdpuIndexDimensionTestParam(int dim, bool succeed) 
        : dimension(dim), should_succeed(succeed) {}
};

class VdpuIndexDimensionTest : public ::testing::TestWithParam<VdpuIndexDimensionTestParam> {
protected:
    void SetUp() override {
        vdpu_config.vdpu_min_idset_size = 32;
        vdpu_config.vdpu_sw_reset = false;
        vdpu_config.log_idset = true;
    }

    faiss::vdpu::VdpuConfig vdpu_config;
};

TEST_P(VdpuIndexDimensionTest, DimensionTest) {
    const auto& param = GetParam();
    
    if (param.should_succeed) {
        EXPECT_NO_THROW({
            faiss::vdpu::VdpuIndex<faiss::IndexFlat> index(vdpu_config, param.dimension);
            EXPECT_EQ(index.d, param.dimension);
        });
    } else {
        EXPECT_THROW({
            faiss::vdpu::VdpuIndex<faiss::IndexFlat> index(vdpu_config, param.dimension);
        }, std::exception);
    }
}

INSTANTIATE_TEST_SUITE_P(
    DimensionTests,
    VdpuIndexDimensionTest,
    ::testing::Values(
        // Supported dimensions
        VdpuIndexDimensionTestParam(256, true),
        VdpuIndexDimensionTestParam(512, true),
        VdpuIndexDimensionTestParam(768, true),
        VdpuIndexDimensionTestParam(1024, true),
        
        // Unsupported dimensions
        VdpuIndexDimensionTestParam(-1, false),
        VdpuIndexDimensionTestParam(0, false),
        VdpuIndexDimensionTestParam(1, false),
        VdpuIndexDimensionTestParam(300, false),
        VdpuIndexDimensionTestParam(513, false)
    ));