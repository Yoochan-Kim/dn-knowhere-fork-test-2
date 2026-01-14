#include <faiss/vdpu/VdpuIndexFlat.h>
#include <gtest/gtest.h>
#include <rt_utils/utils.h>
#include <random>
#include "knowhere/utils.h"

class VdpuIndexFlatTest : public ::testing::TestWithParam<bool> {
   protected:
    void SetUp() override {
        index = std::make_unique<faiss::vdpu::VdpuIndexFlat>(
                DIMENSION, GetParam() ? faiss::METRIC_L2 : faiss::METRIC_INNER_PRODUCT, faiss::vdpu::VdpuConfig());

        test_vectors = rt_utils::normed_vector_gen<float>(
                DIMENSION, NUM_VECTORS, std::random_device{}());
    }

    void TearDown() override {
        index.reset();
        test_vectors.clear();
    }

   public:
    static constexpr int DIMENSION = 512;
    static constexpr faiss::idx_t NUM_VECTORS = 1000;
    static constexpr faiss::idx_t NUM_QUERIES = 10;
    static constexpr faiss::idx_t K = 5;

    std::unique_ptr<faiss::vdpu::VdpuIndexFlat> index;
    std::vector<float> test_vectors;
};

TEST_P(VdpuIndexFlatTest, TestAdd) {
    faiss::idx_t increment = 10;
    index->add(increment, test_vectors.data());
    EXPECT_EQ(index->ntotal, increment);
}

TEST_P(VdpuIndexFlatTest, TestSearch) {
    index->add(NUM_VECTORS, test_vectors.data());
    std::vector<faiss::idx_t> random_indices(NUM_QUERIES);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<faiss::idx_t> dis(0, NUM_VECTORS - 1);

    std::vector<float> query_vector(DIMENSION * NUM_QUERIES);
    for (faiss::idx_t i = 0; i < NUM_QUERIES; ++i) {
        random_indices[i] = dis(gen);
        for (int j = 0; j < DIMENSION; ++j) {
            query_vector[i * DIMENSION + j] =
                    test_vectors[random_indices[i] * DIMENSION + j];
        }
    }

    std::vector<float> distances(K * NUM_QUERIES);
    std::vector<faiss::idx_t> labels(K * NUM_QUERIES);
    index->search(
            NUM_QUERIES,
            query_vector.data(),
            K,
            distances.data(),
            labels.data());

    for (faiss::idx_t i = 0; i < NUM_QUERIES; ++i) {
        std::cout << "Query " << random_indices[i] << " ";
        if (labels[i * K] == random_indices[i]) {
            std::cout << "OK" << std::endl;
        } else {
            std::cout << "NG" << std::endl;
        }
        EXPECT_EQ(labels[i * K], random_indices[i]);
    }
}


TEST_P(VdpuIndexFlatTest, TestReset) {
    index->add(NUM_VECTORS, test_vectors.data());
    index->reset();
    EXPECT_EQ(index->ntotal, 0);
}

TEST_P(VdpuIndexFlatTest, ReloadVectors) {
    index->add(NUM_VECTORS, test_vectors.data());
    auto backup_vectors = index->vectors;
    index->reset();
    index->add(NUM_VECTORS, backup_vectors.data());


    std::vector<float> query_vector(DIMENSION * NUM_QUERIES);
    for (faiss::idx_t i = 0; i < NUM_QUERIES; ++i) {
        for (int j = 0; j < DIMENSION; ++j) {
            query_vector[i * DIMENSION + j] = test_vectors[i * DIMENSION + j];
        }
    }

    std::vector<float> distances(K * NUM_QUERIES);
    std::vector<faiss::idx_t> labels(K * NUM_QUERIES);
    index->search(
            NUM_QUERIES,
            query_vector.data(),
            K,
            distances.data(),
            labels.data());

    for (faiss::idx_t i = 0; i < NUM_QUERIES; ++i) {
        std::cout << "Query " << i << " ";
        if (labels[i * K] == i) {
            std::cout << "OK" << std::endl;
        } else {
            std::cout << "NG" << std::endl;
        }
        EXPECT_EQ(labels[i * K], i);
    }
}
INSTANTIATE_TEST_CASE_P(VdpuIndexFlatTest, VdpuIndexFlatTest, testing::Bool());
