/**
 * @file test_vdpu_dis_com.cpp
 * @brief Unit tests for VDPU DistanceComputer implementation
 */
#include <faiss/IndexFlat.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndexFlat.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <gtest/gtest.h>
#include <rt_utils/test_util.h>
#include <rt_utils/types.h>
#include <rt_utils/utils.h>
#include <vdpu_interface.h>
#include <vector>

using idx_t = rt_utils::idx_t;

template <bool USE_COSINE_DISTANCE = false>
class VdpuDistanceComputerTest : public ::testing::Test {
   public:
    void SetUp() override {
        if (!initialized) {
            faiss::vdpu::VdpuConfig vdpu_config;
            // Initialize VDPU configuration
            vdpu_config.vdpu_min_idset_size = min_idset_size;
            vdpu_config.vdpu_sw_reset = false;

            if constexpr (USE_COSINE_DISTANCE) {
                index = std::make_unique<faiss::vdpu::VdpuIndexFlat>(
                        vdpu_config, dimension, faiss::METRIC_INNER_PRODUCT);
            } else {
                index = std::make_unique<faiss::vdpu::VdpuIndexFlat>(
                        vdpu_config, dimension, faiss::METRIC_L2);
            }

            if (!index->is_vdpu_available()) {
                std::cout << "No VDPU card available, tests will be skipped"
                          << std::endl;
                GTEST_FAIL();
            }

            test_vectors = rt_utils::normed_vector_gen<float>(
                    dimension, num_vectors, 47);
            query_vectors = rt_utils::normed_vector_gen<float>(
                    dimension, num_queries, 47);

            index->add(num_vectors, test_vectors.data());

            initialized = true;
        }

        dist_computer.reset(static_cast<faiss::vdpu::VdpuDistanceComputer*>(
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
    static constexpr size_t num_vectors = 5000;
    static constexpr size_t num_queries = 50;
    static constexpr size_t k = 5;
    static constexpr float epsilon = 1e-5f;
    static constexpr size_t min_idset_size = 32;

    static bool initialized;
    static std::unique_ptr<faiss::vdpu::VdpuIndexFlat> index;
    static std::unique_ptr<faiss::vdpu::VdpuDistanceComputer> dist_computer;
    static std::vector<float> test_vectors;
    static std::vector<float> query_vectors;
};

// Static member variable definitions
template <bool USE_COSINE_DISTANCE>
bool VdpuDistanceComputerTest<USE_COSINE_DISTANCE>::initialized = false;

template <bool USE_COSINE_DISTANCE>
std::unique_ptr<faiss::vdpu::VdpuIndexFlat>
        VdpuDistanceComputerTest<USE_COSINE_DISTANCE>::index;

template <bool USE_COSINE_DISTANCE>
std::unique_ptr<faiss::vdpu::VdpuDistanceComputer>
        VdpuDistanceComputerTest<USE_COSINE_DISTANCE>::dist_computer;

template <bool USE_COSINE_DISTANCE>
std::vector<float> VdpuDistanceComputerTest<USE_COSINE_DISTANCE>::test_vectors;

template <bool USE_COSINE_DISTANCE>
std::vector<float> VdpuDistanceComputerTest<USE_COSINE_DISTANCE>::query_vectors;

// Type aliases for template instantiations
using VdpuDistanceComputerTestL2 = VdpuDistanceComputerTest<false>;
using VdpuDistanceComputerTestCosine = VdpuDistanceComputerTest<true>;

template <bool USE_COSINE_DISTANCE>
void InitializationTest(VdpuDistanceComputerTest<USE_COSINE_DISTANCE>* test) {
    EXPECT_EQ(test->dist_computer->get_index(), test->index.get());
    EXPECT_EQ(test->dist_computer->get_query(), nullptr);
}
TEST_F(VdpuDistanceComputerTestL2, InitializationTest) {
    InitializationTest(this);
}
TEST_F(VdpuDistanceComputerTestCosine, InitializationTest) {
    InitializationTest(this);
}

template <bool USE_COSINE_DISTANCE>
void SetQueryTest(VdpuDistanceComputerTest<USE_COSINE_DISTANCE>* test) {
    // Use first query vector
    const float* first_query = test->query_vectors.data();
    test->dist_computer->set_query(first_query);
    EXPECT_EQ(test->dist_computer->get_query(), first_query);

    test->dist_computer->set_query(nullptr);
    EXPECT_EQ(test->dist_computer->get_query(), nullptr);
}

TEST_F(VdpuDistanceComputerTestL2, SetQueryTest) {
    SetQueryTest(this);
}
TEST_F(VdpuDistanceComputerTestCosine, SetQueryTest) {
    SetQueryTest(this);
}

template <bool USE_COSINE_DISTANCE>
void OperatorTest(VdpuDistanceComputerTest<USE_COSINE_DISTANCE>* test) {
    // Use second stored vector as query to ensure distance to itself is 0
    std::vector<float> second_vector(test->dimension);
    test->index->reconstruct(1, second_vector.data());
    test->dist_computer->set_query(second_vector.data());

    // Test distance from query to itself (should be very close to 0)
    auto dist_self = test->dist_computer->operator()(1);
    EXPECT_NEAR(dist_self, 0.0f, test->epsilon);

    // Test distance to different vector (should be > 0)
    if (test->index->ntotal > 1) {
        auto dist_other = test->dist_computer->operator()(0);
        EXPECT_GT(dist_other, 0.0f);
    }
}

TEST_F(VdpuDistanceComputerTestL2, OperatorTest) {
    OperatorTest(this);
}
TEST_F(VdpuDistanceComputerTestCosine, OperatorTest) {
    OperatorTest(this);
}

template <bool USE_COSINE_DISTANCE>
void SymmetricDistanceTest(
        VdpuDistanceComputerTest<USE_COSINE_DISTANCE>* test) {
    // Test distance between different vectors
    auto dist = test->dist_computer->symmetric_dis(1, 2);
    EXPECT_GT(dist, 0.0f);

    // Test symmetry - should be exactly equal
    auto dist_reverse = test->dist_computer->symmetric_dis(2, 1);
    EXPECT_NEAR(dist, dist_reverse, test->epsilon);

    // Test distance from vector to itself (should be very close to 0)
    auto dist_self = test->dist_computer->symmetric_dis(1, 1);
    EXPECT_NEAR(dist_self, 0.0f, test->epsilon);
}

TEST_F(VdpuDistanceComputerTestL2, SymmetricDistanceTest) {
    SymmetricDistanceTest(this);
}
TEST_F(VdpuDistanceComputerTestCosine, SymmetricDistanceTest) {
    SymmetricDistanceTest(this);
}

template <bool USE_COSINE_DISTANCE>
void CalculateDistanceWithQueryTest(
        VdpuDistanceComputerTest<USE_COSINE_DISTANCE>* test) {
    // Use first stored vector as query to ensure distance to itself is 0
    std::vector<float> first_vector(test->dimension);
    test->index->reconstruct(0, first_vector.data());
    std::vector<idx_t> indices = {0, 1, 2};
    auto results =
            test->dist_computer->calculate_distance(first_vector, indices);

    EXPECT_EQ(results.size(), indices.size());

    // Verify specific results
    for (idx_t i = 0; i < results.size(); ++i) {
        EXPECT_EQ(results[i].first, indices[i]);
        if (indices[i] == 0) {
            // Distance to first vector (same as query) should be very close
            EXPECT_NEAR(results[i].second, 0.0f, test->epsilon);
        } else {
            // Distance to other vectors should be > 0
            EXPECT_GT(results[i].second, 0.0f);
        }
    }
}

TEST_F(VdpuDistanceComputerTestL2, CalculateDistanceWithQueryTest) {
    CalculateDistanceWithQueryTest(this);
}
TEST_F(VdpuDistanceComputerTestCosine, CalculateDistanceWithQueryTest) {
    CalculateDistanceWithQueryTest(this);
}

// Test calculate_distance with indices only (using set query)
template <bool USE_COSINE_DISTANCE>
void CalculateDistanceWithIndicesTest(
        VdpuDistanceComputerTest<USE_COSINE_DISTANCE>* test) {
    // Use first stored vector as query to ensure distance to itself is 0
    std::vector<float> first_vector(test->dimension);
    test->index->reconstruct(0, first_vector.data());
    test->dist_computer->set_query(first_vector.data());

    std::vector<idx_t> indices = {0, 1};
    auto results = test->dist_computer->calculate_distance(indices);

    EXPECT_EQ(results.size(), indices.size());

    // Verify specific results
    for (idx_t i = 0; i < results.size(); ++i) {
        EXPECT_EQ(results[i].first, indices[i]);
        if (indices[i] == 0) {
            // Distance to first vector (same as query) should be very close
            EXPECT_NEAR(results[i].second, 0.0f, test->epsilon);
        } else {
            // Distance to other vectors should be > 0
            EXPECT_GT(results[i].second, 0.0f);
        }
    }
}

TEST_F(VdpuDistanceComputerTestL2, CalculateDistanceWithIndicesTest) {
    CalculateDistanceWithIndicesTest(this);
}
TEST_F(VdpuDistanceComputerTestCosine, CalculateDistanceWithIndicesTest) {
    CalculateDistanceWithIndicesTest(this);
}

template <bool USE_COSINE_DISTANCE>
void CalculateDistanceWithQueryIndexTest(
        VdpuDistanceComputerTest<USE_COSINE_DISTANCE>* test) {
    idx_t query_idx = 0;
    std::vector<idx_t> indices = {0, 1};
    auto results = test->dist_computer->calculate_distance(query_idx, indices);

    EXPECT_EQ(results.size(), indices.size());

    // Verify specific results
    for (idx_t i = 0; i < results.size(); ++i) {
        EXPECT_EQ(results[i].first, indices[i]);
        // All distances should be > 0 since we're comparing to different
        // vectors
        if (i == 0) {
            EXPECT_NEAR(results[i].second, 0.0f, test->epsilon);
        } else {
            EXPECT_GT(results[i].second, 0.0f);
        }
    }

    // Test consistency: distance from 0 to 1 should equal distance from 1 to 0
    auto dist_0_to_1 =
            results[1].second; // distance from query_idx(0) to indices[0](1)
    auto reverse_dist = test->dist_computer->symmetric_dis(0, 1);
    EXPECT_NEAR(dist_0_to_1, reverse_dist, test->epsilon);
}

TEST_F(VdpuDistanceComputerTestL2, CalculateDistanceWithQueryIndexTest) {
    CalculateDistanceWithQueryIndexTest(this);
}
TEST_F(VdpuDistanceComputerTestCosine, CalculateDistanceWithQueryIndexTest) {
    CalculateDistanceWithQueryIndexTest(this);
}

template <bool USE_COSINE_DISTANCE>
void FallbackPathTest(VdpuDistanceComputerTest<USE_COSINE_DISTANCE>* test) {
    // Test CPU fallback path with small idset (< min_idset_size)
    // Note(yoochan.kim): We use the second vector as query instead of the first one due to the issue RT-1088

    // Use second stored vector as query to ensure distance to itself is 0
    std::vector<float> second_vector(test->dimension);
    test->index->reconstruct(1, second_vector.data());

    // Create small idset (< 32) to trigger fallback path
    std::vector<idx_t> small_indices = {1, 2, 3, 4, 5}; // 5 < 32
    auto results = test->dist_computer->calculate_distance(
            second_vector, small_indices);

    EXPECT_EQ(results.size(), small_indices.size());

    // Distance to second vector (index 1) should be very close to 0
    EXPECT_EQ(results[0].first, static_cast<idx_t>(1));
    EXPECT_NEAR(results[0].second, 0.0f, test->epsilon);

    // Distances to other vectors should be > 0
    for (idx_t i = 1; i < results.size(); ++i) {
        EXPECT_GT(results[i].second, 0.0f);
    }
}

TEST_F(VdpuDistanceComputerTestL2, FallbackPathTest) {
    FallbackPathTest(this);
}
TEST_F(VdpuDistanceComputerTestCosine, FallbackPathTest) {
    FallbackPathTest(this);
}

template <bool USE_COSINE_DISTANCE>
void VdpuPathTest(VdpuDistanceComputerTest<USE_COSINE_DISTANCE>* test) {
    // Test VDPU path with large idset (≥ min_idset_size)

    // Use first stored vector as query
    std::vector<float> first_vector(test->dimension);
    test->index->reconstruct(0, first_vector.data());

    // Create large idset (≥ 32) to use VDPU path
    std::vector<idx_t> large_indices;
    for (idx_t i = 0; i < 50; ++i) {  // 50 ≥ 32
        large_indices.push_back(i);
    }

    auto results = test->dist_computer->calculate_distance(
            first_vector, large_indices);

    EXPECT_EQ(results.size(), large_indices.size());

    // Distance to first vector (index 0) should be very close to 0
    EXPECT_EQ(results[0].first, static_cast<idx_t>(0));
    EXPECT_NEAR(results[0].second, 0.0f, test->epsilon);

    // Distances to other vectors should be > 0
    for (idx_t i = 1; i < results.size(); ++i) {
        EXPECT_GT(results[i].second, 0.0f);
    }
}

TEST_F(VdpuDistanceComputerTestL2, VdpuPathTest) {
    VdpuPathTest(this);
}
TEST_F(VdpuDistanceComputerTestCosine, VdpuPathTest) {
    VdpuPathTest(this);
}

template <bool USE_COSINE_DISTANCE>
void EmptyIndicesTest(VdpuDistanceComputerTest<USE_COSINE_DISTANCE>* test) {
    std::vector<float> query_vector(test->dimension);
    test->index->reconstruct(0, query_vector.data());

    std::vector<idx_t> empty_indices;
    auto results = test->dist_computer->calculate_distance(query_vector, empty_indices);
    EXPECT_TRUE(results.empty());
}

TEST_F(VdpuDistanceComputerTestL2, EmptyIndicesTest) {
    EmptyIndicesTest(this);
}
TEST_F(VdpuDistanceComputerTestCosine, EmptyIndicesTest) {
    EmptyIndicesTest(this);
}

template <bool USE_COSINE_DISTANCE>
void OffsetConstructionTest(VdpuDistanceComputerTest<USE_COSINE_DISTANCE>* test) {
    // Get raw VDPU pointer from index using weak_ptr
    ::vdpu::IVDPU* vdpu_ptr = test->index->get_weak_vdpu().lock().get();

    // Create distance computers with different offsets
    auto dc_offset_0 = std::make_unique<faiss::vdpu::VdpuDistanceComputer>(
        test->index.get(), vdpu_ptr, test->min_idset_size, 0);

    auto dc_offset_100 = std::make_unique<faiss::vdpu::VdpuDistanceComputer>(
        test->index.get(), vdpu_ptr, test->min_idset_size, 100);

    auto dc_offset_1000 = std::make_unique<faiss::vdpu::VdpuDistanceComputer>(
        test->index.get(), vdpu_ptr, test->min_idset_size, 1000);

    // Verify that distance computers can perform calculations
    // (indirect verification that offset is properly set)
    std::vector<float> query_vector(test->dimension);
    test->index->reconstruct(0, query_vector.data());

    std::vector<idx_t> indices = {0, 1, 2};
    auto results = dc_offset_0->calculate_distance(query_vector, indices);
    EXPECT_EQ(results.size(), indices.size());
    EXPECT_NEAR(results[0].second, 0.0f, test->epsilon);
}

TEST_F(VdpuDistanceComputerTestL2, OffsetConstructionTest) {
    OffsetConstructionTest(this);
}
TEST_F(VdpuDistanceComputerTestCosine, OffsetConstructionTest) {
    OffsetConstructionTest(this);
}

// ============================================================================
// VdpuDistanceComputerOffsetTest: Tests for offset-based VDPU sharing
// ============================================================================

template <bool USE_COSINE_DISTANCE = false>
class VdpuDistanceComputerOffsetTest : public ::testing::Test {
   public:
    void SetUp() override {
        faiss::vdpu::VdpuConfig vdpu_config;
        vdpu_config.vdpu_min_idset_size = min_idset_size;
        vdpu_config.vdpu_sw_reset = false;

        // Create owner index: offset=0, capacity=offset_capacity
        owner_index = std::make_unique<faiss::vdpu::VdpuIndexFlat>(
            0, offset_capacity, vdpu_config, dimension,
            USE_COSINE_DISTANCE ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);

        if (!owner_index->is_vdpu_available()) {
            std::cout << "No VDPU card available, offset tests will be skipped" << std::endl;
            GTEST_SKIP();
        }

        // Get shared VDPU
        auto weak_vdpu = owner_index->get_weak_vdpu();

        // Create non-owner index with offset 100
        index_offset_100 = std::make_unique<faiss::vdpu::VdpuIndexFlat>(
            100, offset_capacity, vdpu_config, weak_vdpu, dimension,
            USE_COSINE_DISTANCE ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);
    }

    static constexpr int dimension = 512;
    static constexpr size_t offset_capacity = 100;
    static constexpr float epsilon = 1e-5f;
    static constexpr size_t min_idset_size = 32;

    std::unique_ptr<faiss::vdpu::VdpuIndexFlat> owner_index;
    std::unique_ptr<faiss::vdpu::VdpuIndexFlat> index_offset_100;
};

// Type aliases for template instantiations
using VdpuDistanceComputerOffsetTestL2 = VdpuDistanceComputerOffsetTest<false>;
using VdpuDistanceComputerOffsetTestCosine = VdpuDistanceComputerOffsetTest<true>;

template <bool USE_COSINE_DISTANCE>
void SameVectorDifferentOffsetTest(VdpuDistanceComputerOffsetTest<USE_COSINE_DISTANCE>* test) {
    // Prepare: same vector for both indices
    std::vector<float> reference_vector = rt_utils::normed_vector_gen<float>(
        test->dimension, 1, 42);

    // Add same vector to both indices (stored at different VDPU memory locations)
    test->owner_index->add(1, reference_vector.data());
    test->index_offset_100->add(1, reference_vector.data());

    // Get distance computers from each index
    std::unique_ptr<faiss::DistanceComputer> dc_0;
    dc_0.reset(test->owner_index->get_distance_computer());

    std::unique_ptr<faiss::DistanceComputer> dc_100;
    dc_100.reset(test->index_offset_100->get_distance_computer());

    // Set query to the same reference vector
    dc_0->set_query(reference_vector.data());
    dc_100->set_query(reference_vector.data());

    // Both should calculate distance 0 to themselves (logical index 0)
    auto dist_0 = (*dc_0)(0);
    auto dist_100 = (*dc_100)(0);

    // Both distances should be near 0 (same vector)
    EXPECT_NEAR(dist_0, 0.0f, test->epsilon);
    EXPECT_NEAR(dist_100, 0.0f, test->epsilon);
    EXPECT_NEAR(dist_0, dist_100, test->epsilon);
}

TEST_F(VdpuDistanceComputerOffsetTestL2, SameVectorDifferentOffsetTest) {
    SameVectorDifferentOffsetTest(this);
}
TEST_F(VdpuDistanceComputerOffsetTestCosine, SameVectorDifferentOffsetTest) {
    SameVectorDifferentOffsetTest(this);
}
