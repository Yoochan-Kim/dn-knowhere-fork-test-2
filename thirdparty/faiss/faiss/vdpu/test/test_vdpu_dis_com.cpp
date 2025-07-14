/**
 * @file test_vdpu_hnsw.cpp
 * @brief Unit tests for VDPU HNSW implementation
 */
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndexHnsw.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <gtest/gtest.h>
#include <rt_utils/test_util.h>
#include <rt_utils/utils.h>
#include <vdpu_interface.h>
#include <memory>
#include <vector>

using namespace faiss;
using namespace faiss::vdpu;

// Test VdpuDistanceComputer functionality
class VdpuDistanceComputerTest : public ::testing::Test {
   public:
    void SetUp() override {
        dimension = 512;
        M = 16;
        vdpu_config = std::make_unique<VdpuConfig>();
        vdpu_config->vdpu_min_idset_size_ = 100;
        vdpu_config->vdpu_sw_reset = false;

        // Create index - it will handle VDPU initialization internally
        index = std::make_unique<VdpuIndexHNSW>(
                dimension, M, METRIC_L2, *vdpu_config);

        // Use the index's distance computer instead of creating our own
        dist_computer = std::unique_ptr<VdpuDistanceComputer>(
                static_cast<VdpuDistanceComputer*>(
                        index->get_distance_computer()));
    }

    void TearDown() override {
        // No need to destroy VDPU instance - the index handles it
    }

    int dimension;
    int M;
    std::unique_ptr<VdpuConfig> vdpu_config;
    std::unique_ptr<VdpuIndexHNSW> index;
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
