#include <faiss/IndexFlat.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndex.h>
#include <gtest/gtest.h>
#include <rt_utils/test_util.h>
#include <rt_utils/utils.h>
#include <memory>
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

TEST_F(VdpuIndexTest, DimensionSupport) {
    std::vector<int> supported_dims = {256, 512, 768, 1024};

    EXPECT_NO_THROW({
        for (int dim : supported_dims) {
            faiss::vdpu::VdpuIndex<faiss::IndexFlat> test_index(
                    vdpu_config, dim);
        }
    });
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
