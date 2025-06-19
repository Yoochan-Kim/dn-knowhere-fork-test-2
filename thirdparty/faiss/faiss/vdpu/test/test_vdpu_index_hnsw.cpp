#include <faiss/IndexFlat.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndexHnsw.h>
#include <gtest/gtest.h>
#include <rt_utils/utils.h>
#include <algorithm>
#include <memory>
#include <random>
#include <set>
#include <vector>

using namespace faiss;

// TODO: remove these constants after vdpu_interface.h is updated
constexpr int XDMA_CARD_INDEX = 0;
constexpr int QDMA_CARD_INDEX = 100;

class VdpuIndexHnswTest : public ::testing::Test {
   protected:
    void SetUp() override {
        // Initialize VDPU configuration
        vdpu_config.vdpu_min_idset_size_ = 32;
        vdpu_config.vdpu_sw_reset = false;
        vdpu_config.log_idset = true;

        vdpu_config.vdpu_card_index = {XDMA_CARD_INDEX};
        index = new faiss::VdpuIndexHNSW(dimension, M, METRIC_L2, vdpu_config);

        if (!index->vdpu_hnsw.is_vdpu_available()) {
            vdpu_config.vdpu_card_index = {QDMA_CARD_INDEX};
            index = new faiss::VdpuIndexHNSW(
                    dimension, M, METRIC_L2, vdpu_config);
        }
        if (!index->vdpu_hnsw.is_vdpu_available()) {
            GTEST_FAIL() << "No VDPU card available";
        }

        // Create training vectors
        train_vectors = rt_utils::normed_vector_gen(dimension, num_vectors, 47);

        // Create query vectors
        query_vectors = rt_utils::normed_vector_gen(dimension, num_queries, 47);
    }

    void TearDown() override {
        delete index;
    }

    // Helper function to get ground truth results
    void getGroundTruthResults(
            size_t num_queries_param,
            const float* query_data,
            std::vector<faiss::idx_t>& gt_labels,
            std::vector<float>& gt_distances) {
        faiss::IndexFlatL2 ground_truth_index(dimension);
        ground_truth_index.add(num_vectors, train_vectors.data());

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
            std::vector<float>& test_distances) {
        test_labels.resize(k * num_queries_param);
        test_distances.resize(k * num_queries_param);

        index->search(
                num_queries_param,
                query_data,
                k,
                test_distances.data(),
                test_labels.data(),
                nullptr);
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

    static constexpr int dimension = 512;
    static constexpr int M = 32;
    static constexpr size_t num_vectors = 100;
    static constexpr size_t num_queries = 10;
    static constexpr size_t k = 5;

    faiss::vdpu::VdpuConfig vdpu_config;
    faiss::VdpuIndexHNSW* index;
    std::vector<float> train_vectors;
    std::vector<float> query_vectors;
};

TEST_F(VdpuIndexHnswTest, ConstructorTest) {
    EXPECT_EQ(index->d, dimension);
    EXPECT_EQ(index->metric_type, METRIC_L2);
    EXPECT_EQ(index->ntotal, 0);
    EXPECT_EQ(index->vdpu_hnsw.dimension_, dimension);
    EXPECT_EQ(index->vdpu_hnsw.metric_type_, METRIC_L2);

    // Test VDPU config is properly set
    EXPECT_TRUE(index->vdpu_hnsw.config_);
    EXPECT_FALSE(index->vdpu_hnsw.config_->vdpu_sw_reset);
    EXPECT_TRUE(index->vdpu_hnsw.config_->log_idset);
    EXPECT_EQ(index->vdpu_hnsw.config_->vdpu_min_idset_size_, 32);
    EXPECT_EQ(
            index->vdpu_hnsw.config_->check_vdpu_work_condition(num_vectors),
            true);
}

TEST_F(VdpuIndexHnswTest, AddVectorsTest) {
    index->add(num_vectors, train_vectors.data());
    EXPECT_EQ(index->ntotal, num_vectors);
}

TEST_F(VdpuIndexHnswTest, RecallTest) {
    index->add(num_vectors, train_vectors.data());

    std::vector<faiss::idx_t> gt_labels, test_labels;
    std::vector<float> gt_distances, test_distances;

    // Get ground truth and VDPU results
    getGroundTruthResults(
            num_queries, query_vectors.data(), gt_labels, gt_distances);
    getVdpuHNSWResults(
            num_queries, query_vectors.data(), test_labels, test_distances);

    // Calculate recall for each query
    float total_recall = 0.0f;
    for (size_t q = 0; q < num_queries; q++) {
        std::vector<faiss::idx_t> test_q(
                test_labels.begin() + q * k, test_labels.begin() + (q + 1) * k);
        std::vector<faiss::idx_t> gt_q(
                gt_labels.begin() + q * k, gt_labels.begin() + (q + 1) * k);
        total_recall += calculateRecall(test_q, gt_q, k);
    }

    float average_recall = total_recall / num_queries;

    // VDPU HNSW should provide reasonable recall (at least 90%)
    EXPECT_GE(average_recall, 0.95f) << "Average recall: " << average_recall;
}

TEST_F(VdpuIndexHnswTest, MultipleQueriesRecallTest) {
    index->add(num_vectors, train_vectors.data());

    std::vector<faiss::idx_t> gt_labels, test_labels;
    std::vector<float> gt_distances, test_distances;

    // Get ground truth and VDPU results for multiple queries
    getGroundTruthResults(
            num_queries, query_vectors.data(), gt_labels, gt_distances);
    getVdpuHNSWResults(
            num_queries, query_vectors.data(), test_labels, test_distances);

    // Calculate recall for all queries
    float total_recall = 0.0f;
    for (size_t q = 0; q < num_queries; q++) {
        std::vector<faiss::idx_t> test_q(
                test_labels.begin() + q * k, test_labels.begin() + (q + 1) * k);
        std::vector<faiss::idx_t> gt_q(
                gt_labels.begin() + q * k, gt_labels.begin() + (q + 1) * k);
        total_recall += calculateRecall(test_q, gt_q, k);
    }

    float average_recall = total_recall / num_queries;

    // Multiple queries should maintain good recall performance
    EXPECT_GE(average_recall, 0.95f) << "Average recall: " << average_recall;
}