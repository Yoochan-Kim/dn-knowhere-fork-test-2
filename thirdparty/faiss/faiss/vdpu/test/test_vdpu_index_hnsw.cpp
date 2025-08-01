#include <faiss/IndexFlat.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndexHNSW.h>
#include <gtest/gtest.h>
#include <rt_utils/utils.h>
#include <algorithm>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <vector>

using namespace faiss;

class VdpuIndexHnswSearchRecallTest
        : public ::testing::TestWithParam<std::tuple<bool, bool, int>> {
   protected:
    void SetUp() override {
        if (!initialized) {
            // Initialize VDPU configuration
            faiss::vdpu::VdpuConfig vdpu_config;
            vdpu_config.vdpu_min_idset_size = 32;
            vdpu_config.vdpu_sw_reset = false;
            vdpu_config.log_idset = true;

            index = std::make_unique<faiss::VdpuIndexHNSW>(
                    dimension, M, METRIC_L2, vdpu_config);

            if (!index->is_vdpu_available()) {
                std::cout << "No VDPU card available, tests will be skipped" << std::endl;
                GTEST_FAIL();
            }

            // Create test vectors
            test_vectors = rt_utils::normed_vector_gen<float>(
                    dimension, num_vectors, 47);

            // Create query vectors
            query_vectors = rt_utils::normed_vector_gen<float>(
                    dimension, num_queries, 47);

            index->add(num_vectors, test_vectors.data());

            // Calculate ground truth results

            getGroundTruthResults(
                    num_queries,
                    query_vectors.data(),
                    ground_truth_labels,
                    ground_truth_distances);

            ground_truth_recall = calculateRecall(
                    ground_truth_labels, ground_truth_labels, k);

            std::cout << "Ground truth recall: " << ground_truth_recall
                      << std::endl;
            initialized = true;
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

    // Helper function to get ground truth results
    void getGroundTruthResults(
            size_t num_queries_param,
            const float* query_data,
            std::vector<faiss::idx_t>& gt_labels,
            std::vector<float>& gt_distances) {
        faiss::IndexFlatL2 ground_truth_index(dimension);
        ground_truth_index.add(num_vectors, test_vectors.data());

        gt_labels.resize(k * num_queries_param);
        gt_distances.resize(k * num_queries_param);

        ground_truth_index.search(
                num_queries_param,
                query_data,
                k,
                gt_distances.data(),
                gt_labels.data(),
                nullptr);
    }

    // Helper function to get VDPU HNSW search results
    void getVdpuHNSWResults(
            size_t num_queries_param,
            const float* query_data,
            std::vector<faiss::idx_t>& test_labels,
            std::vector<float>& test_distances,
            const SearchParametersVdpu& params) {
        test_labels.resize(k * num_queries_param);
        test_distances.resize(k * num_queries_param);

        index->search(
                num_queries_param,
                query_data,
                k,
                test_distances.data(),
                test_labels.data(),
                &params);
    }

    // Helper function to calculate recall rate
    float calculateRecall(
            const std::vector<faiss::idx_t>& test_labels,
            const std::vector<faiss::idx_t>& ground_truth_labels,
            size_t k) {
        std::set<faiss::idx_t> test_set(
                test_labels.begin(), test_labels.begin() + k);
        std::set<faiss::idx_t> gt_set(
                ground_truth_labels.begin(), ground_truth_labels.begin() + k);

        size_t intersection_count = 0;
        for (const auto& label : test_set) {
            if (gt_set.count(label) > 0) {
                intersection_count++;
            }
        }

        return static_cast<float>(intersection_count) / k;
    }


    // fixed test parameters
    static constexpr int dimension = 512;
    static constexpr int M = 32;
    static constexpr size_t num_vectors = 5000;
    static constexpr size_t num_queries = 50;
    static constexpr size_t k = 5;
    static constexpr size_t ef_search = 200;


    // use all test fixtures as static variables to avoid reinitialization
    static bool initialized;
    static std::unique_ptr<faiss::VdpuIndexHNSW> index;
    static std::vector<float> test_vectors;
    static std::vector<float> query_vectors;

    static std::vector<faiss::idx_t> ground_truth_labels;
    static std::vector<float> ground_truth_distances;
    static float ground_truth_recall;
};

bool VdpuIndexHnswSearchRecallTest::initialized;
std::unique_ptr<faiss::VdpuIndexHNSW> VdpuIndexHnswSearchRecallTest::index;
std::vector<float> VdpuIndexHnswSearchRecallTest::test_vectors;
std::vector<float> VdpuIndexHnswSearchRecallTest::query_vectors;
std::vector<faiss::idx_t> VdpuIndexHnswSearchRecallTest::ground_truth_labels;
std::vector<float> VdpuIndexHnswSearchRecallTest::ground_truth_distances;
float VdpuIndexHnswSearchRecallTest::ground_truth_recall;

TEST_P(VdpuIndexHnswSearchRecallTest, RecallTest) {
    EXPECT_EQ(index->ntotal, num_vectors); // check if index is added correctly

    std::vector<faiss::idx_t> result_labels;
    std::vector<float> result_distances;

    auto [use_all_candidates, use_min_index, min_count] = GetParam();

    SearchParametersVdpu search_params;
    search_params.use_all_candidates_for_search = use_all_candidates;
    search_params.use_minimum_index_of_neighbors = use_min_index;
    search_params.minimum_count = min_count;
    search_params.efSearch = ef_search;

    getVdpuHNSWResults(
            num_queries,
            query_vectors.data(),
            result_labels,
            result_distances,
            search_params);

    float test_recall = 0.0f;

    for (size_t q = 0; q < num_queries; q++) {
        std::vector<faiss::idx_t> test_q(
                result_labels.begin() + q * k,
                result_labels.begin() + (q + 1) * k);
        std::vector<faiss::idx_t> gt_q(
                ground_truth_labels.begin() + q * k,
                ground_truth_labels.begin() + (q + 1) * k);
        test_recall += calculateRecall(test_q, gt_q, k);
    }

    test_recall /= num_queries;

    EXPECT_GE(test_recall, 0.95f)
            << "Test recall: " << test_recall
            << " (use_all_candidates=" << use_all_candidates
            << ", use_min_index=" << use_min_index
            << ", min_count=" << min_count << ")";
}

INSTANTIATE_TEST_SUITE_P(
        VdpuIndexHnswSearchRecallTestInstantiation,
        VdpuIndexHnswSearchRecallTest,
        ::testing::Values(
                std::make_tuple(false, false, 0),
                std::make_tuple(true, false, 0),
                std::make_tuple(false, true, 100),
                std::make_tuple(false, true, 500),
                std::make_tuple(false, true, 1000)));
