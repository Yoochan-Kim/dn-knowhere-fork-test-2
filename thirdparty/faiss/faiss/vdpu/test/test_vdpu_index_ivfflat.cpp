#include <faiss/IndexFlat.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndexIVFFlat.h>
#include <faiss/vdpu/VdpuIndexFlat.h>
#include <faiss/vdpu/impl/VdpuDistanceComputer.h>
#include <gtest/gtest.h>
#include <rt_utils/utils.h>
#include <vector>

class VdpuIndexIVFFlatTest : public ::testing::Test {
   protected:
    // Essential test parameters
    static constexpr int DIMENSION = 512;
    static constexpr size_t NLIST = 16;
    static constexpr faiss::idx_t NUM_TRAIN_VECTORS = 1000;
    static constexpr faiss::idx_t NUM_VECTORS = 500;
    static constexpr faiss::idx_t NUM_QUERIES = 100;
    static constexpr faiss::idx_t K = 10;
    static constexpr float MIN_RECALL_THRESHOLD = 0.95f;

    void SetUp() override {
        faiss::vdpu::VdpuConfig vdpu_config;
        vdpu_config.vdpu_min_idset_size = 32;
        vdpu_config.vdpu_sw_reset = false;

        auto quantizer = std::make_unique<faiss::vdpu::VdpuIndexFlat>(
            0, NLIST, vdpu_config, DIMENSION, faiss::METRIC_L2);

        index = std::make_unique<faiss::vdpu::VdpuIndexIVFFlat>(
                quantizer.get(), DIMENSION, NLIST, faiss::METRIC_L2, vdpu_config);

        index->own_fields = true;
        index->quantizer = quantizer.release();

        train_vectors = rt_utils::normed_vector_gen<float>(
                DIMENSION, NUM_TRAIN_VECTORS, 42);
        test_vectors =
                rt_utils::normed_vector_gen<float>(DIMENSION, NUM_VECTORS, 47);
        query_vectors =
                rt_utils::normed_vector_gen<float>(DIMENSION, NUM_QUERIES, 123);

        // Train and add vectors
        index->train(NUM_TRAIN_VECTORS, train_vectors.data());
        index->add(NUM_VECTORS, test_vectors.data());

        // Calculate ground truth results for recall tests
        getGroundTruthResults();
    }

    void TearDown() override {
        index.reset();
        train_vectors.clear();
        test_vectors.clear();
        query_vectors.clear();
        ground_truth_labels.clear();
        ground_truth_distances.clear();
    }

    void getGroundTruthResults() {
        faiss::IndexFlatL2 ground_truth_index(DIMENSION);
        ground_truth_index.add(NUM_VECTORS, test_vectors.data());

        ground_truth_labels.resize(K * NUM_QUERIES);
        ground_truth_distances.resize(K * NUM_QUERIES);

        ground_truth_index.search(
                NUM_QUERIES,
                query_vectors.data(),
                K,
                ground_truth_distances.data(),
                ground_truth_labels.data(),
                nullptr);
    }

    float calculateRecall(
            const std::vector<faiss::idx_t>& test_labels,
            const std::vector<faiss::idx_t>& current_ground_truth_labels,
            faiss::idx_t k) const {
        if (k == 0)
            return 0.0f;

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

    std::unique_ptr<faiss::vdpu::VdpuIndexIVFFlat> index;
    std::vector<float> train_vectors;
    std::vector<float> test_vectors;
    std::vector<float> query_vectors;
    std::vector<faiss::idx_t> ground_truth_labels;
    std::vector<float> ground_truth_distances;
};

TEST_F(VdpuIndexIVFFlatTest, IVFProperties) {
    EXPECT_TRUE(index != nullptr);
    EXPECT_EQ(index->d, DIMENSION);
    EXPECT_EQ(index->nlist, NLIST);
    EXPECT_TRUE(index->is_trained);
    EXPECT_EQ(index->ntotal, NUM_VECTORS);
}

TEST_F(VdpuIndexIVFFlatTest, QuantizerTest) {
    EXPECT_TRUE(index->quantizer != nullptr);
    EXPECT_EQ(index->quantizer->d, DIMENSION);
    EXPECT_TRUE(index->quantizer->is_trained);
    EXPECT_EQ(index->quantizer->ntotal, NLIST);
}

TEST_F(VdpuIndexIVFFlatTest, NprobeParameter) {
    std::vector<faiss::idx_t> result_labels(K);
    std::vector<float> result_distances(K);

    faiss::IVFSearchParameters params;
    params.nprobe = 16;

    EXPECT_NO_THROW(index->search(
            1,
            query_vectors.data(),
            K,
            result_distances.data(),
            result_labels.data(),
            &params));

    bool found_result = false;
    for (faiss::idx_t i = 0; i < K; ++i) {
        if (result_labels[i] >= 0) {
            found_result = true;
            break;
        }
    }
    EXPECT_TRUE(found_result) << "IVF search with nprobe should succeed";
}

TEST_F(VdpuIndexIVFFlatTest, RecallTest) {
    EXPECT_EQ(index->ntotal, NUM_VECTORS)
            << "Index should contain " << NUM_VECTORS << " vectors";

    std::vector<faiss::idx_t> result_labels(K * NUM_QUERIES);
    std::vector<float> result_distances(K * NUM_QUERIES);

    faiss::IVFSearchParameters search_params;
    search_params.nprobe = 16;

    index->search(
            NUM_QUERIES,
            query_vectors.data(),
            K,
            result_distances.data(),
            result_labels.data(),
            &search_params);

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
    EXPECT_GE(test_recall, MIN_RECALL_THRESHOLD)
            << "Test recall: " << test_recall
            << " (nprobe=16) - Expected at least " << MIN_RECALL_THRESHOLD;
}

TEST_F(VdpuIndexIVFFlatTest, AddInvlistsToVdpuMem) {
    // Note(taejun): Currently add_invlists_vectors_to_vdpu_mem is only used when deserializing
    // a VdpuIndexIVFFlat index. The functionality of this function will be tested by knowhere unit tests.
    // Here we just check that the function can be called without errors.
    EXPECT_NO_THROW(index->add_invlists_vectors_to_vdpu_mem(index->ntotal));
}

TEST_F(VdpuIndexIVFFlatTest, AddInvlistsWithZeroVectors) {
    EXPECT_THROW({
        index->add_invlists_vectors_to_vdpu_mem(0);
    }, std::exception);
}

TEST_F(VdpuIndexIVFFlatTest, SearchWithNullParams) {
    std::vector<faiss::idx_t> result_labels(K);
    std::vector<float> result_distances(K);

    EXPECT_NO_THROW(index->search(
        1,
        query_vectors.data(),
        K,
        result_distances.data(),
        result_labels.data(),
        nullptr));
}