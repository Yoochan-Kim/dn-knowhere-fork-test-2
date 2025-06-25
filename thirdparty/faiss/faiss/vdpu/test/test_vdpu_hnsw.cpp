/**
 * @file test_vdpu_hnsw.cpp
 * @brief Unit tests for VDPU HNSW implementation
 */
#include <faiss/IndexHNSW.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/impl/VdpuHNSW.h>
#include <gtest/gtest.h>
#include <rt_utils/test_util.h>
#include <rt_utils/utils.h>
#include <vdpu_interface.h>
#include <memory>
#include <vector>

using namespace faiss;
using namespace faiss::vdpu;

// TODO: remove these constants after vdpu_interface.h is updated
constexpr int XDMA_CARD_INDEX = 0;
constexpr int QDMA_CARD_INDEX = 100;

class VdpuHNSWTest : public ::testing::Test {
   public:
    void SetUp() override {
        dimension = 512;
        M = 16;
        test_vectors = rt_utils::normed_vector_gen<float>(dimension, 10, 42);
        index = std::make_unique<IndexHNSW>(dimension, M, METRIC_L2);

        vdpu_config = std::make_unique<VdpuConfig>();
        vdpu_config->vdpu_min_idset_size_ = 100;
        vdpu_config->vdpu_sw_reset = false;

        // Try to initialize VDPU with available cards
        vdpu_config->vdpu_card_index = {
                XDMA_CARD_INDEX}; // Use first XDMA VDPU card
        vdpu_hnsw = std::make_unique<VdpuHNSW>(
                M, dimension, METRIC_L2, vdpu_config.get());
        if (!vdpu_hnsw->is_vdpu_available()) {
            vdpu_config->vdpu_card_index = {
                    QDMA_CARD_INDEX}; // Use first QDMA VDPU card
            vdpu_hnsw = std::make_unique<VdpuHNSW>(
                    M, dimension, METRIC_L2, vdpu_config.get());
        }
    }

    std::unique_ptr<VdpuConfig> vdpu_config;
    std::unique_ptr<VdpuHNSW> vdpu_hnsw;
    std::unique_ptr<IndexHNSW> index;
    int dimension;
    int M;
    std::vector<float> test_vectors;
};

TEST_F(VdpuHNSWTest, ConfigurationTest) {
    size_t small_size = vdpu_config->vdpu_min_idset_size_ - 1;
    size_t large_size = vdpu_config->vdpu_min_idset_size_ + 1;

    EXPECT_FALSE(vdpu_config->check_vdpu_work_condition(small_size));
    EXPECT_TRUE(vdpu_config->check_vdpu_work_condition(large_size));
    EXPECT_FALSE(vdpu_config->check_vdpu_work_condition(
            vdpu_config->vdpu_idset_limit_ + 1));
}

TEST_F(VdpuHNSWTest, VectorCopyTest) {
    EXPECT_NO_THROW(vdpu_hnsw->add_vectors_to_vdpu_mem(
            test_vectors.size() / dimension, test_vectors.data(), 0));
}

// Test VdpuDistanceComputer functionality
class VdpuDistanceComputerTest : public ::testing::Test {
   public:
    void SetUp() override {
        dimension = 512;
        M = 16;
        vdpu_config = std::make_unique<VdpuConfig>();
        vdpu_config->vdpu_min_idset_size_ = 100;
        vdpu_config->vdpu_sw_reset = false;
        index = std::make_unique<IndexHNSW>(dimension, M, METRIC_L2);
        vdpu = &::vdpu::IVDPU::getInstance(false);
        dist_computer =
                std::make_unique<VdpuDistanceComputer>(index.get(), vdpu);
    }

    void TearDown() override {
        vdpu->destroyInstance();
    }

    int dimension;
    int M;
    std::unique_ptr<VdpuConfig> vdpu_config;
    std::unique_ptr<IndexHNSW> index;
    ::vdpu::IVDPU* vdpu;
    std::unique_ptr<VdpuDistanceComputer> dist_computer;
};

// Test VdpuDistanceComputer initialization
TEST_F(VdpuDistanceComputerTest, InitializationTest) {
    EXPECT_EQ(dist_computer->index, index.get());
    EXPECT_EQ(dist_computer->query_buffer_.size(), dimension);
    EXPECT_EQ(dist_computer->vector_buffer_.size(), dimension);
    EXPECT_EQ(dist_computer->query, nullptr);
}

// Test VdpuDistanceComputer set_query functionality
TEST_F(VdpuDistanceComputerTest, SetQueryTest) {
    std::vector<float> query(dimension, 1.0f);
    dist_computer->set_query(query.data());
    EXPECT_EQ(dist_computer->query, query.data());

    dist_computer->set_query(nullptr);
    EXPECT_EQ(dist_computer->query, nullptr);
}

// Test VdpuDistanceComputer error handling
TEST_F(VdpuDistanceComputerTest, ErrorHandlingTest) {
    // Test with null query
    auto dist = dist_computer->operator()(0);
    EXPECT_EQ(dist, std::numeric_limits<float>::infinity());

    // Test with invalid index
    std::vector<float> query(dimension, 1.0f);
    dist_computer->set_query(query.data());
    dist = dist_computer->operator()(-1);
    EXPECT_EQ(dist, std::numeric_limits<float>::infinity());
}

// Test VdpuDistanceComputer symmetric distance
TEST_F(VdpuDistanceComputerTest, SymmetricDistanceTest) {
    // Test symmetric_dis with invalid indices
    auto dist1 = dist_computer->symmetric_dis(-1, 0);
    auto dist2 = dist_computer->symmetric_dis(0, -1);

    EXPECT_EQ(dist1, std::numeric_limits<float>::infinity());
    EXPECT_EQ(dist2, std::numeric_limits<float>::infinity());
}
