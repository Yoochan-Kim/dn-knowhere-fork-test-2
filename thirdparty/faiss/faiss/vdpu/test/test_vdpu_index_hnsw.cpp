/**
 * @file test_vdpu_index_hnsw.cpp
 * @brief Unit tests for VDPU HNSW Index
 */

#include <gtest/gtest.h>
#include <faiss/vdpu/VdpuIndexHnsw.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <memory>
#include <vector>
#include <random>
#include <iostream>

using namespace faiss;

class VdpuIndexHnswTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        std::cout << "SetUpTestSuite: Initializing config" << std::endl;
        // Initialize VDPU configuration
        config_ = std::make_unique<faiss::vdpu::VdpuConfig>();
        config_->vdpu_min_idset_size_ = 100;
        config_->vdpu_sw_reset = false;
        config_->log_idset = false;
        config_->vdpu_card_index = {0};
        std::cout << "SetUpTestSuite: Config initialized" << std::endl;
    }

    static void TearDownTestSuite() {
        std::cout << "TearDownTestSuite: Cleaning up config" << std::endl;
        config_.reset();
    }

    void SetUp() override {
        std::cout << "SetUp: Starting test setup" << std::endl;
        ASSERT_TRUE(config_) << "VDPU configuration is not initialized";

        // Create index instance with pre-configured settings
        try {
            std::cout << "SetUp: Creating VdpuIndexHNSW" << std::endl;
            index_ = new faiss::VdpuIndexHNSW(dimension_, M_);
            std::cout << "SetUp: VdpuIndexHNSW created" << std::endl;

            std::cout << "SetUp: Setting VDPU config" << std::endl;
            auto new_config = new faiss::vdpu::VdpuConfig(*config_);
            std::cout << "SetUp: New config created" << std::endl;
            index_->set_vdpu_config(new_config);
            std::cout << "SetUp: Config set" << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "Failed to initialize VDPU: " << e.what() << std::endl;
            delete index_;
            index_ = nullptr;
            return;
        }

        std::cout << "SetUp: Generating test data" << std::endl;
        // Generate random test data
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        
        test_vectors_.resize(num_vectors_ * dimension_);
        for (size_t i = 0; i < test_vectors_.size(); i++) {
            test_vectors_[i] = dist(gen);
        }
        
        query_vector_.resize(dimension_);
        for (float& val : query_vector_) {
            val = dist(gen);
        }
        std::cout << "SetUp: Test data generated" << std::endl;
    }

    void TearDown() override {
        std::cout << "TearDown: Cleaning up test" << std::endl;
        if (index_) {
            delete index_;
            index_ = nullptr;
        }
    }

    static constexpr int dimension_ = 512;  // VDPU supports 512 or 1024
    static constexpr int M_ = 32;          // Number of connections per layer
    static constexpr size_t num_vectors_ = 500;
    static constexpr size_t k_ = 10;       // Number of nearest neighbors

    static std::unique_ptr<faiss::vdpu::VdpuConfig> config_;
    faiss::VdpuIndexHNSW* index_;
    std::vector<float> test_vectors_;
    std::vector<float> query_vector_;
};

std::unique_ptr<faiss::vdpu::VdpuConfig> VdpuIndexHnswTest::config_;

TEST_F(VdpuIndexHnswTest, InitializationTest) {
    std::cout << "InitializationTest: Starting test" << std::endl;
    ASSERT_TRUE(index_) << "VDPU index initialization failed";
    std::cout << "InitializationTest: Index pointer check passed" << std::endl;

    ASSERT_TRUE(index_->is_vdpu_available()) << "VDPU is not available";
    std::cout << "InitializationTest: VDPU availability check passed" << std::endl;

    EXPECT_EQ(index_->d, dimension_);
    std::cout << "InitializationTest: Dimension check passed" << std::endl;

    EXPECT_EQ(index_->vdpu_hnsw.dimension_, dimension_);
    std::cout << "InitializationTest: VDPU HNSW dimension check passed" << std::endl;

    EXPECT_EQ(index_->vdpu_hnsw.metric_type_, METRIC_L2);
    std::cout << "InitializationTest: Metric type check passed" << std::endl;
}

TEST_F(VdpuIndexHnswTest, ConfigurationTest) {
    ASSERT_TRUE(index_) << "VDPU index initialization failed";
    ASSERT_TRUE(index_->is_vdpu_available()) << "VDPU is not available";

    // Test configuration changes
    index_->set_min_idset_size(200);
    index_->set_log_idset(true);

    const auto* config = index_->get_config();
    ASSERT_TRUE(config) << "VDPU configuration is null";
    EXPECT_EQ(config->vdpu_min_idset_size_, 200);
    EXPECT_TRUE(config->log_idset);

    // Test VDPU work conditions
    size_t small_size = config->vdpu_min_idset_size_ - 1;
    size_t large_size = config->vdpu_min_idset_size_ + 1;
    
    EXPECT_FALSE(index_->vdpu_hnsw.check_vdpu_work_condition(small_size));
    EXPECT_TRUE(index_->vdpu_hnsw.check_vdpu_work_condition(large_size));
    EXPECT_FALSE(index_->vdpu_hnsw.check_vdpu_work_condition(config->vdpu_idset_limit_ + 1));
}

TEST_F(VdpuIndexHnswTest, AddVectorsTest) {
    ASSERT_TRUE(index_) << "VDPU index initialization failed";
    ASSERT_TRUE(index_->is_vdpu_available()) << "VDPU is not available";

    // Add test vectors
    index_->add(num_vectors_, test_vectors_.data());
    EXPECT_EQ(index_->ntotal, num_vectors_);
} 

TEST_F(VdpuIndexHnswTest, SearchTest) {
    index_->add(num_vectors_, test_vectors_.data());
    std::cout << "max_level: " << index_->vdpu_hnsw.max_level << std::endl;
    std::cout << "entry_point: " << index_->vdpu_hnsw.entry_point << std::endl;

    size_t recall = 0;
    for (size_t i = 0; i < num_vectors_ / 10; i++) {
        std::vector<faiss::idx_t> labels(k_); // result labels
        std::vector<float> distances(k_);     // result distances
        std::vector<float> query_vector(dimension_);
        for (size_t j = 0; j < dimension_; j++) {
            query_vector[j] = test_vectors_[i * dimension_ + j];
        }
        index_->search(
                1,
                query_vector.data(),
                k_,
                distances.data(),
                labels.data(),
                nullptr);

        if (i == labels[0]) {
            recall++;
        }
    }
    double recall_rate = static_cast<double>(recall) / (num_vectors_ / 10);
    std::cout << "Recall: " << recall_rate << std::endl;
    EXPECT_EQ(recall_rate, 1.0F);
}