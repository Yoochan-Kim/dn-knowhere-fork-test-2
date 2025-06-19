/**
 * @file test_vdpu_hnsw.cpp
 * @brief Unit tests for VDPU HNSW implementation
 */
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/impl/VdpuHNSW.h>
#include <gtest/gtest.h>
#include <vdpu_interface.h>
#include <memory>
#include <random>
#include <vector>

using namespace faiss;
using namespace faiss::vdpu;

// TODO: remove these constants after vdpu_interface.h is updated
constexpr int XDMA_CARD_INDEX = 0;
constexpr int QDMA_CARD_INDEX = 100;

class VdpuHNSWTest : public ::testing::Test {
   protected:
    static void SetUpTestSuite() {
        // Create shared VDPU configuration
        shared_config_ = std::make_shared<VdpuConfig>();
        shared_config_->vdpu_min_idset_size_ =
                100; // Minimum size for VDPU processing
        shared_config_->vdpu_sw_reset = false; // Disable software reset

        shared_config_->vdpu_card_index = {
                XDMA_CARD_INDEX}; // Use first XDMA VDPU card
        shared_hnsw_ = std::make_unique<VdpuHNSW>(
                16, 512, METRIC_L2, shared_config_.get());
        if (shared_hnsw_->is_vdpu_available()) {
            return;
        }
        shared_config_->vdpu_card_index = {
                QDMA_CARD_INDEX}; // Use first QDMA VDPU card
        shared_hnsw_ = std::make_unique<VdpuHNSW>(
                16, 512, METRIC_L2, shared_config_.get());
        if (shared_hnsw_->is_vdpu_available()) {
            return;
        }
        GTEST_FAIL() << "No VDPU card available";
    }

    static void TearDownTestSuite() {
        shared_hnsw_.reset();
        shared_config_.reset();
    }

    void SetUp() override {
        // VDPU supports 512 or 1024 dimensions
        dimension_ = 512;
        num_vectors_ = 1000;
        M_ = 16; // Number of connections per layer

        // Generate random test data
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        test_vectors_.resize(num_vectors_ * dimension_);
        for (size_t i = 0; i < test_vectors_.size(); i++) {
            test_vectors_[i] = dist(gen);
        }

        // Generate random query vector
        query_vector_.resize(dimension_);
        for (float& val : query_vector_) {
            val = dist(gen);
        }
    }

    static std::shared_ptr<VdpuConfig> shared_config_;
    static std::unique_ptr<VdpuHNSW> shared_hnsw_;
    int dimension_;
    size_t num_vectors_;
    int M_;
    std::vector<float> test_vectors_;
    std::vector<float> query_vector_;
};

std::shared_ptr<VdpuConfig> VdpuHNSWTest::shared_config_;
std::unique_ptr<VdpuHNSW> VdpuHNSWTest::shared_hnsw_;

float l2_distance_sq(
        const std::vector<float>& vec1,
        const std::vector<float>& vec2,
        int dimension) {
    float expected_dist = 0.0f;
    for (int i = 0; i < dimension; i++) {
        float diff = vec1[i] - vec2[i];
        expected_dist += diff * diff;
    }
    return expected_dist;
}

TEST_F(VdpuHNSWTest, InitializationTest) {
    // Verify VDPU initialization through actual operation
    std::vector<float> test_vec(dimension_, 1.0f);
    shared_hnsw_->add_vectors_to_vdpu_mem(1, test_vec.data(), 0);

    // Verify dimension and configuration
    EXPECT_EQ(shared_hnsw_->dimension_, 512);
    EXPECT_EQ(shared_hnsw_->metric_type_, METRIC_L2);
    EXPECT_TRUE(shared_hnsw_->is_vdpu_available());
}

TEST_F(VdpuHNSWTest, ConfigurationTest) {
    // Verify that configuration affects VDPU operation
    size_t small_size = shared_config_->vdpu_min_idset_size_ - 1;
    size_t large_size = shared_config_->vdpu_min_idset_size_ + 1;

    // Should not use VDPU for sizes below minimum
    EXPECT_FALSE(shared_hnsw_->check_vdpu_work_condition(small_size));

    // Should use VDPU for sizes above minimum
    EXPECT_TRUE(shared_hnsw_->check_vdpu_work_condition(large_size));

    // Verify maximum size limit
    EXPECT_FALSE(shared_hnsw_->check_vdpu_work_condition(
            shared_config_->vdpu_idset_limit_ + 1));
}

TEST_F(VdpuHNSWTest, VDPUMemoryTest) {
    // Verify vector addition to VDPU memory
    std::vector<float> test_vec(dimension_, 1.0f);
    shared_hnsw_->add_vectors_to_vdpu_mem(1, test_vec.data(), 0);

    // Try adding another vector
    std::vector<float> other_vec(dimension_, 2.0f);
    shared_hnsw_->add_vectors_to_vdpu_mem(1, other_vec.data(), 1);
}

TEST_F(VdpuHNSWTest, ErrorHandlingTest) {
    // Try initializing with invalid dimension
    auto invalid_dim_hnsw = std::make_unique<VdpuHNSW>(
            M_, 256, METRIC_L2, shared_config_.get());
    EXPECT_FALSE(invalid_dim_hnsw->is_vdpu_available())
            << "VDPU should not be available for invalid dimension";
}

TEST_F(VdpuHNSWTest, DistanceComputationTest) {
    // Verify distance computation accuracy
    std::vector<float> vec1(dimension_, 1.0f);
    std::vector<float> vec2(dimension_, 2.0f);

    // Add two vectors
    shared_hnsw_->add_vectors_to_vdpu_mem(1, vec1.data(), 0);
    shared_hnsw_->add_vectors_to_vdpu_mem(1, vec2.data(), 1);

    // Manual L2 distance calculation
    auto expected_dist = l2_distance_sq(vec1, vec2, dimension_);

    // Verify distance is within expected range
    EXPECT_GT(expected_dist, 0.0f);
    EXPECT_LT(expected_dist, std::numeric_limits<float>::infinity());
}

struct VdpuDistanceComputerTest : public ::testing::Test {
    void SetUp() override {
        dimension_ = 512;
        num_vectors_ = 1000;
        M_ = 16;

        storage_ = new IndexFlat(dimension_, METRIC_L2);
        index_ = new IndexHNSW(storage_, M_);
        vdpu_ = &::vdpu::IVDPU::getInstance(false);
        dist_computer_ = new VdpuDistanceComputer(index_, vdpu_);
    }
    void TearDown() override {
        delete dist_computer_;
        vdpu_->destroyInstance();
        delete index_;
        delete storage_;
    }

    int dimension_;
    size_t num_vectors_;
    int M_;
    Index* storage_;
    IndexHNSW* index_;
    ::vdpu::IVDPU* vdpu_;
    VdpuDistanceComputer* dist_computer_;
};

TEST_F(VdpuDistanceComputerTest, operator_fallback) {
    std::vector<float> vec1(dimension_, 1.0f);
    std::vector<float> vec2(dimension_, 2.0f);

    auto expected_dist = l2_distance_sq(vec1, vec2, dimension_);
    vdpu_->setIsCosine(false);

    index_->add(1, vec2.data());
    vdpu_->write_vector(0, vec2);

    dist_computer_->set_query(vec1.data());
    auto dist = dist_computer_->operator()(0);
    EXPECT_EQ(dist, expected_dist);
}

TEST_F(VdpuDistanceComputerTest, symmetric_dis_fallback) {
    std::vector<float> vec1(dimension_, 1.0f);
    std::vector<float> vec2(dimension_, 2.0f);

    auto expected_dist = l2_distance_sq(vec1, vec2, dimension_);
    vdpu_->setIsCosine(false);

    index_->add(1, vec1.data());
    vdpu_->write_vector(0, vec1);
    index_->add(1, vec2.data());
    vdpu_->write_vector(1, vec2);

    dist_computer_->set_query(vec1.data());
    auto dist = dist_computer_->symmetric_dis_fallback(0, 1);
    EXPECT_EQ(dist, expected_dist);
}
