#include <faiss/IndexFlat.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndexHNSW.h>
#include <gtest/gtest.h>
#include <rt_utils/utils.h>
#include <iostream>
#include <vector>
#include <iomanip>

// Define test parameters clearly
struct TestParameters {
    bool use_cosine;
    bool use_all_candidates;
    bool use_min_index;
    int min_count;
    
    std::string toString() const {
        std::stringstream ss;
        ss << "cosine=" << std::boolalpha << use_cosine
           << ", all_candidates=" << use_all_candidates
           << ", min_index=" << use_min_index
           << ", min_count=" << min_count;
        return ss.str();
    }
};

/**
 * Test class for VDPU HNSW index search accuracy (recall)
 * Validates recall performance for various search parameter combinations.
 */
class VdpuIndexHnswSearchRecallTest
        : public ::testing::TestWithParam<TestParameters> {
   protected:
    // Define test constants clearly
    static constexpr int DIMENSION = 512;
    static constexpr int HNSW_M = 32;
    static constexpr faiss::idx_t NUM_VECTORS = 5000;
    static constexpr faiss::idx_t NUM_QUERIES = 50;
    static constexpr faiss::idx_t K = 5;
    static constexpr size_t EF_SEARCH = 200;
    static constexpr float MIN_RECALL_THRESHOLD = 0.95f;
    static constexpr int VDPU_MIN_IDSET_SIZE = 32;
    static constexpr int RANDOM_SEED = 47;

    void SetUp() override {
        auto params = GetParam();
        if (!initialized || params.use_cosine != use_cosine) {
            if (index) {
                index.reset();
            }

            // Initialize VDPU configuration
            faiss::vdpu::VdpuConfig vdpu_config;
            vdpu_config.vdpu_min_idset_size = VDPU_MIN_IDSET_SIZE;
            vdpu_config.vdpu_sw_reset = false;

            index = std::make_unique<faiss::vdpu::VdpuIndexHNSW>(
                    DIMENSION,
                    HNSW_M,
                    params.use_cosine ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2,
                    vdpu_config);

            if (!index->is_vdpu_available()) {
                std::cout << "No VDPU card available, tests will be skipped"
                          << std::endl;
                GTEST_SKIP() << "VDPU not available";
            }

            // Create test vectors
            test_vectors = rt_utils::normed_vector_gen<float>(
                    DIMENSION, NUM_VECTORS, RANDOM_SEED);

            // Create query vectors
            query_vectors = rt_utils::normed_vector_gen<float>(
                    DIMENSION, NUM_QUERIES, RANDOM_SEED);

            index->add(NUM_VECTORS, test_vectors.data());

            // Calculate ground truth results
            getGroundTruthResults(
                    NUM_QUERIES,
                    query_vectors.data(),
                    ground_truth_labels,
                    ground_truth_distances,
                    params.use_cosine);

            // Ground truth recall should always be 1.0 (self-comparison)
            ground_truth_recall = 1.0f;

            std::cout << "Ground truth recall: " << ground_truth_recall
                      << std::endl;
            initialized = true;
            use_cosine = params.use_cosine;
        }
    }

    static void TearDownTestSuite() {
        if (initialized) {
            index.reset();
            test_vectors.clear();
            query_vectors.clear();
            ground_truth_labels.clear();
            ground_truth_distances.clear();
            initialized = false;
        }
    }

    /**
     * Helper function to calculate ground truth results
     * @param num_queries_param number of queries
     * @param query_data query vector data
     * @param gt_labels ground truth labels output
     * @param gt_distances ground truth distances output
     * @param use_cosine whether to use cosine similarity
     */
    void getGroundTruthResults(
            faiss::idx_t num_queries_param,
            const float* query_data,
            std::vector<faiss::idx_t>& gt_labels,
            std::vector<float>& gt_distances,
            bool use_cosine_) const {
        // Select appropriate ground truth index based on metric
        std::unique_ptr<faiss::Index> ground_truth_index;
        if (use_cosine_) {
            ground_truth_index = std::make_unique<faiss::IndexFlatIP>(DIMENSION);
        } else {
            ground_truth_index = std::make_unique<faiss::IndexFlatL2>(DIMENSION);
        }
        
        ground_truth_index->add(NUM_VECTORS, test_vectors.data());

        gt_labels.resize(K * num_queries_param);
        gt_distances.resize(K * num_queries_param);

        ground_truth_index->search(
                num_queries_param,
                query_data,
                K,
                gt_distances.data(),
                gt_labels.data(),
                nullptr);
    }

    /**
     * Helper function to get VDPU HNSW search results
     * @param num_queries_param number of queries
     * @param query_data query vector data
     * @param test_labels search result labels output
     * @param test_distances search result distances output
     * @param params search parameters
     */
    void getVdpuHNSWResults(
            faiss::idx_t num_queries_param,
            const float* query_data,
            std::vector<faiss::idx_t>& test_labels,
            std::vector<float>& test_distances,
            const faiss::vdpu::SearchParametersHnswVdpu& params) const {
        test_labels.resize(K * num_queries_param);
        test_distances.resize(K * num_queries_param);

        index->search(
                num_queries_param,
                query_data,
                K,
                test_distances.data(),
                test_labels.data(),
                &params);
    }

    /**
     * Helper function to calculate recall rate
     * @param test_labels test result labels
     * @param ground_truth ground truth labels
     * @param k number of neighbors to search
     * @return recall rate (0.0 ~ 1.0)
     */
    float calculateRecall(
            const std::vector<faiss::idx_t>& test_labels,
            const std::vector<faiss::idx_t>& current_ground_truth_labels,
            faiss::idx_t k) const {
        if (k == 0) return 0.0f;

        std::set<faiss::idx_t> test_set(
                test_labels.begin(), test_labels.begin() + k);
        std::set<faiss::idx_t> gt_set(
                current_ground_truth_labels.begin(), current_ground_truth_labels.begin() + k);

        faiss::idx_t intersection_count = 0;
        for (const auto& label : test_set) {
            if (gt_set.count(label) > 0) {
                ++intersection_count;
            }
        }

        return static_cast<float>(intersection_count) / static_cast<float>(k);
    }

    // use all test fixtures as static variables to avoid reinitialization
    static bool initialized;
    static bool use_cosine;
    static std::unique_ptr<faiss::vdpu::VdpuIndexHNSW> index;
    static std::vector<float> test_vectors;
    static std::vector<float> query_vectors;

    static std::vector<faiss::idx_t> ground_truth_labels;
    static std::vector<float> ground_truth_distances;
    static float ground_truth_recall;
};

bool VdpuIndexHnswSearchRecallTest::initialized;
bool VdpuIndexHnswSearchRecallTest::use_cosine;
std::unique_ptr<faiss::vdpu::VdpuIndexHNSW> VdpuIndexHnswSearchRecallTest::index;
std::vector<float> VdpuIndexHnswSearchRecallTest::test_vectors;
std::vector<float> VdpuIndexHnswSearchRecallTest::query_vectors;
std::vector<faiss::idx_t> VdpuIndexHnswSearchRecallTest::ground_truth_labels;
std::vector<float> VdpuIndexHnswSearchRecallTest::ground_truth_distances;
float VdpuIndexHnswSearchRecallTest::ground_truth_recall;

/**
 * Main recall test
 * Validates search accuracy of VDPU HNSW index by comparing with ground truth
 */
TEST_P(VdpuIndexHnswSearchRecallTest, RecallTest) {
    EXPECT_EQ(index->ntotal, NUM_VECTORS) 
        << "Index should contain " << NUM_VECTORS << " vectors";

    std::vector<faiss::idx_t> result_labels;
    std::vector<float> result_distances;

    auto params = GetParam();

    faiss::vdpu::SearchParametersHnswVdpu search_params;
    search_params.use_all_candidates_for_search = params.use_all_candidates;
    search_params.use_minimum_index_of_neighbors = params.use_min_index;
    search_params.minimum_count = params.min_count;
    search_params.efSearch = EF_SEARCH;

    getVdpuHNSWResults(
            NUM_QUERIES,
            query_vectors.data(),
            result_labels,
            result_distances,
            search_params);

    float test_recall = 0.0f;

    for (faiss::idx_t q = 0; q < NUM_QUERIES; ++q) {
        std::vector<faiss::idx_t> test_q(
                result_labels.begin() + q * K,
                result_labels.begin() + (q + 1) * K);
        std::vector<faiss::idx_t> gt_q(
                ground_truth_labels.begin() + q * K,
                ground_truth_labels.begin() + (q + 1) * K);
        test_recall += calculateRecall(test_q, gt_q, K);
    }

    test_recall /= NUM_QUERIES;

    // Improved result logging
    std::cout << std::fixed << std::setprecision(4)
              << "Recall: " << test_recall 
              << " (params: " << params.toString() << ")" << std::endl;

    EXPECT_GE(test_recall, MIN_RECALL_THRESHOLD)
            << "Test recall: " << test_recall
            << " (params: " << params.toString() << ")"
            << " - Expected at least " << MIN_RECALL_THRESHOLD;
}

INSTANTIATE_TEST_SUITE_P(
        VdpuIndexHnswSearchRecallTestInstantiation,
        VdpuIndexHnswSearchRecallTest,
        ::testing::Values(
                // L2 distance tests
                TestParameters{false, false, false, 0},      // Default settings
                TestParameters{false, true, false, 0},       // Use all candidates
                TestParameters{false, false, true, 100},     // Use minimum index, small threshold
                TestParameters{false, false, true, 500},     // Use minimum index, medium threshold
                TestParameters{false, false, true, 1000},    // Use minimum index, large threshold
                TestParameters{false, false, false, 1000},   // No minimum index, large threshold

                // Cosine similarity tests
                TestParameters{true, false, false, 0},       // Default settings
                TestParameters{true, true, false, 0},        // Use all candidates
                TestParameters{true, false, true, 100},      // Use minimum index, small threshold
                TestParameters{true, false, true, 500},      // Use minimum index, medium threshold
                TestParameters{true, false, true, 1000},     // Use minimum index, large threshold
                TestParameters{true, false, false, 1000}     // No minimum index, large threshold
        ));

/**
 * Non-parameterized test fixture for VDPU HNSW tests
 * Used for tests that don't need parameter variations
 */
class VdpuIndexHnswTest : public ::testing::Test {
protected:
    static constexpr int DIMENSION = 512;
    static constexpr int HNSW_M = 32;
    static constexpr faiss::idx_t NUM_VECTORS = 5000;
    static constexpr faiss::idx_t NUM_QUERIES = 50;
    static constexpr faiss::idx_t K = 5;
    static constexpr size_t EF_SEARCH = 200;
    static constexpr int VDPU_MIN_IDSET_SIZE = 32;
    static constexpr int RANDOM_SEED = 47;

    void SetUp() override {
        faiss::vdpu::VdpuConfig vdpu_config;
        vdpu_config.vdpu_min_idset_size = VDPU_MIN_IDSET_SIZE;
        vdpu_config.vdpu_sw_reset = false;

        index = std::make_unique<faiss::vdpu::VdpuIndexHNSW>(
                DIMENSION,
                HNSW_M,
                faiss::METRIC_L2,
                vdpu_config);

        if (!index->is_vdpu_available()) {
            GTEST_SKIP() << "VDPU not available";
        }

        test_vectors = rt_utils::normed_vector_gen<float>(
                DIMENSION, NUM_VECTORS, RANDOM_SEED);
        query_vectors = rt_utils::normed_vector_gen<float>(
                DIMENSION, NUM_QUERIES, RANDOM_SEED);

        index->add(NUM_VECTORS, test_vectors.data());
    }

    void TearDown() override {
        if (index) {
            index.reset();
        }
    }

    std::unique_ptr<faiss::vdpu::VdpuIndexHNSW> index;
    std::vector<float> test_vectors;
    std::vector<float> query_vectors;
};

/**
 * Test upper beam parameter
 */
TEST_F(VdpuIndexHnswTest, UpperBeamTest) {
    std::vector<faiss::idx_t> result_labels(K * NUM_QUERIES);
    std::vector<float> result_distances(K * NUM_QUERIES);
    faiss::vdpu::SearchParametersHnswVdpu search_params;
    search_params.efSearch = EF_SEARCH;

    index->hnsw.upper_beam = 2;

    EXPECT_NO_THROW({
        index->search(
                NUM_QUERIES,
                query_vectors.data(),
                K,
                result_distances.data(),
                result_labels.data(),
                &search_params);
    });
}