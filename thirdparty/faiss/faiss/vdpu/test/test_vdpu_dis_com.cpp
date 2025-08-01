/**
 * @file test_vdpu_dis_com.cpp
 * @brief Unit tests for VDPU DistanceComputer implementation
 */
#include <faiss/IndexFlat.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndexHNSW.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <gtest/gtest.h>
#include <rt_utils/test_util.h>
#include <rt_utils/utils.h>
#include <vdpu_interface.h>
#include <memory>
#include <vector>

class VdpuDistanceComputerTest : public ::testing::Test {
   public:
    void SetUp() override {
        if (!initialized) {
            faiss::vdpu::VdpuConfig vdpu_config;
            // Initialize VDPU configuration
            vdpu_config.vdpu_min_idset_size = 32;
            vdpu_config.vdpu_sw_reset = false;
            vdpu_config.log_idset = true;

            index = std::make_unique<faiss::VdpuIndexHNSW>(
                    dimension, M, faiss::METRIC_L2, vdpu_config);

            if (!index->is_vdpu_available()) {
                std::cout << "No VDPU card available, tests will be skipped" << std::endl;
                GTEST_FAIL();
            }

            test_vectors = rt_utils::normed_vector_gen<float>(
                    dimension, num_vectors, 47);
            query_vectors = rt_utils::normed_vector_gen<float>(
                    dimension, num_queries, 47);

            index->add(num_vectors, test_vectors.data());

            initialized = true;
        }

        dist_computer = std::unique_ptr<faiss::vdpu::VdpuDistanceComputer>(
                static_cast<faiss::vdpu::VdpuDistanceComputer*>(
                        index->get_distance_computer()));
    }

    static void TearDownTestSuite() {
        if (initialized) {
            // Reset all static resources
            dist_computer.reset();
            index.reset();
            test_vectors.clear();
            query_vectors.clear();
            initialized = false;
        }
    }

    // fixed test parameters
    static constexpr int dimension = 512;
    static constexpr int M = 32;
    static constexpr size_t num_vectors = 5000;
    static constexpr size_t num_queries = 50;
    static constexpr size_t k = 5;
    static constexpr float epsilon = 1e-5f;

    // use all test fixtures as static variables to avoid reinitialization
    static bool initialized;
    static std::unique_ptr<faiss::VdpuIndexHNSW> index;
    static std::unique_ptr<faiss::vdpu::VdpuDistanceComputer> dist_computer;
    static std::vector<float> test_vectors;
    static std::vector<float> query_vectors;
};

bool VdpuDistanceComputerTest::initialized = false;
std::unique_ptr<faiss::VdpuIndexHNSW> VdpuDistanceComputerTest::index;
std::unique_ptr<faiss::vdpu::VdpuDistanceComputer> VdpuDistanceComputerTest::dist_computer;
std::vector<float> VdpuDistanceComputerTest::test_vectors;
std::vector<float> VdpuDistanceComputerTest::query_vectors;


TEST_F(VdpuDistanceComputerTest, InitializationTest) {
    EXPECT_EQ(dist_computer->index, index.get());
    EXPECT_EQ(dist_computer->query_buffer_.size(), dimension);
    EXPECT_EQ(dist_computer->vector_buffer_.size(), dimension);
    EXPECT_EQ(dist_computer->query, nullptr);
}

TEST_F(VdpuDistanceComputerTest, SetQueryTest) {
    // Use first query vector
    const float* first_query = query_vectors.data();
    dist_computer->set_query(first_query);
    EXPECT_EQ(dist_computer->query, first_query);

    dist_computer->set_query(nullptr);
    EXPECT_EQ(dist_computer->query, nullptr);
}

TEST_F(VdpuDistanceComputerTest, OperatorTest) {
    // Use first stored vector as query to ensure distance to itself is 0
    std::vector<float> first_vector(dimension);
    index->storage->reconstruct(0, first_vector.data());
    dist_computer->set_query(first_vector.data());

    // Test distance from query to itself (should be very close to 0)
    auto dist_self = dist_computer->operator()(0);
    EXPECT_NEAR(dist_self, 0.0f, epsilon);

    // Test distance to different vector (should be > 0)
    if (index->ntotal > 1) {
        auto dist_other = dist_computer->operator()(1);
        EXPECT_GT(dist_other, 0.0f);
    }
}

TEST_F(VdpuDistanceComputerTest, SymmetricDistanceTest) {
    // Test distance between different vectors
    auto dist = dist_computer->symmetric_dis(0, 1);
    EXPECT_GT(dist, 0.0f);

    // Test symmetry - should be exactly equal
    auto dist_reverse = dist_computer->symmetric_dis(1, 0);
    EXPECT_FLOAT_EQ(dist, dist_reverse);

    // Test distance from vector to itself (should be very close to 0)
    auto dist_self = dist_computer->symmetric_dis(0, 0);
    EXPECT_NEAR(dist_self, 0.0f, epsilon);
}

// Test calculate_distance with query vector and indices
TEST_F(VdpuDistanceComputerTest, CalculateDistanceWithQueryTest) {
    // Use first stored vector as query to ensure distance to itself is 0
    std::vector<float> first_vector(dimension);
    index->storage->reconstruct(0, first_vector.data());
    std::vector<size_t> indices = {0, 1, 2};
    auto results = dist_computer->calculate_distance(first_vector, indices);

    EXPECT_EQ(results.size(), indices.size());

    // Verify specific results
    for (size_t i = 0; i < results.size(); ++i) {
        EXPECT_EQ(results[i].first, indices[i]);
        if (indices[i] == 0) {
            // Distance to first vector (same as query) should be very close
            EXPECT_NEAR(results[i].second, 0.0f, epsilon);
        } else {
            // Distance to other vectors should be > 0
            EXPECT_GT(results[i].second, 0.0f);
        }
    }
}

// Test calculate_distance with indices only (using set query)
TEST_F(VdpuDistanceComputerTest, CalculateDistanceWithIndicesTest) {
    // Use first stored vector as query to ensure distance to itself is 0
    std::vector<float> first_vector(dimension);
    index->storage->reconstruct(0, first_vector.data());
    dist_computer->set_query(first_vector.data());

    std::vector<size_t> indices = {0, 1};
    auto results = dist_computer->calculate_distance(indices);

    EXPECT_EQ(results.size(), indices.size());

    // Verify specific results
    for (size_t i = 0; i < results.size(); ++i) {
        EXPECT_EQ(results[i].first, indices[i]);
        if (indices[i] == 0) {
            // Distance to first vector (same as query) should be very close
            EXPECT_NEAR(results[i].second, 0.0f, epsilon);
        } else {
            // Distance to other vectors should be > 0
            EXPECT_GT(results[i].second, 0.0f);
        }
    }
}

TEST_F(VdpuDistanceComputerTest, CalculateDistanceWithQueryIndexTest) {
    size_t query_idx = 0;
    std::vector<size_t> indices = {1, 2};
    auto results = dist_computer->calculate_distance(query_idx, indices);

    EXPECT_EQ(results.size(), indices.size());

    // Verify specific results
    for (size_t i = 0; i < results.size(); ++i) {
        EXPECT_EQ(results[i].first, indices[i]);
        // All distances should be > 0 since we're comparing to different
        // vectors
        EXPECT_GT(results[i].second, 0.0f);
    }

    // Test consistency: distance from 0 to 1 should equal distance from 1 to 0
    auto dist_0_to_1 =
            results[0].second; // distance from query_idx(0) to indices[0](1)
    auto reverse_dist = dist_computer->symmetric_dis(0, 1);
    EXPECT_FLOAT_EQ(dist_0_to_1, reverse_dist);
}

TEST_F(VdpuDistanceComputerTest, FallbackMethodsTest) {
    // Use first stored vector as query to ensure distance to itself is 0
    std::vector<float> first_vector(dimension);
    index->storage->reconstruct(0, first_vector.data());
    dist_computer->set_query(first_vector.data());

    // Test operator fallback - distance to first vector should be very close
    auto dist_fallback = dist_computer->operator_fallback(0);
    EXPECT_NEAR(dist_fallback, 0.0f, epsilon);

    // Test symmetric distance fallback
    if (index->ntotal >= 2) {
        auto sym_dist_fallback = dist_computer->symmetric_dis_fallback(0, 1);
        EXPECT_GT(sym_dist_fallback, 0.0f);

        // Test symmetry in fallback
        auto sym_dist_reverse = dist_computer->symmetric_dis_fallback(1, 0);
        EXPECT_FLOAT_EQ(sym_dist_fallback, sym_dist_reverse);
    }

    // Test calculate distance fallback
    std::vector<size_t> indices = {0};
    auto results_fallback =
            dist_computer->calculate_distance_fallback(first_vector, indices);
    EXPECT_EQ(results_fallback.size(), indices.size());

    // Distance to first vector should be very close to 0
    EXPECT_EQ(results_fallback[0].first, 0u);
    EXPECT_NEAR(results_fallback[0].second, 0.0f, epsilon);
}
