#include <faiss/vdpu/VdpuIndexFlat.h>
#include <faiss/vdpu/VdpuIndexIVFFlat.h>
#include <faiss/vdpu/VdpuIndexHNSW.h>
#include <faiss/IndexFlat.h>
#include <gtest/gtest.h>
#include <rt_utils/utils.h>
#include <random>

//NOTE: this stress test is designed to test the functionality and stability of each index implementation
//rather than evaluating the algorithm itself during development. It aims to verify that basic recall
//rates are achieved using a sufficiently large number of elements.

struct VdpuIndexStressTest : public ::testing::Test {
   protected:
    void SetUp() override {
        if (test_vectors.empty()) {
            test_vectors = rt_utils::normed_vector_gen<float>(
                    DIMENSION, NUM_VECTORS, std::random_device{}());
        }
        
        // Reset VDPU config for test isolation
        vdpu_config.vdpu_min_idset_size = 32;
        vdpu_config.vdpu_sw_reset = false;
        vdpu_config.log_idset = false;
    }

    void TearDown() override {
    }

   public:
    static constexpr int DIMENSION = 512;
    static constexpr size_t NUM_VECTORS = 10000;
    static constexpr size_t K = 5;

    static std::vector<float> test_vectors;

    std::vector<float> distances;
    std::vector<faiss::idx_t> labels;

    double calculate_self_retrieval_rate() { // TODO: Test code refactoring needed, other index has similar code
        size_t correct = 0;
        for (size_t i = 0; i < NUM_VECTORS; ++i) {
            bool found_self = false;
            for (size_t j = 0; j < K; ++j) { // TODO: check all K results are fully retrieved
                if (labels[i * K + j] == static_cast<faiss::idx_t>(i)) {
                    found_self = true;
                }
            }
            if (found_self) {
                ++correct;
            }
        }
        return static_cast<double>(correct) / NUM_VECTORS;
    }
    faiss::vdpu::VdpuConfig vdpu_config;
};

std::vector<float> VdpuIndexStressTest::test_vectors;

TEST_F(VdpuIndexStressTest, index_flat) {
    // Use vdpu_config for consistency with other tests
    faiss::vdpu::VdpuIndexFlat index(DIMENSION, faiss::METRIC_L2, vdpu_config);

    std::cout << "Add Vectors " << NUM_VECTORS << std::endl;
    index.add(NUM_VECTORS, test_vectors.data());

    distances.resize(NUM_VECTORS * K);
    labels.resize(NUM_VECTORS * K);

    std::cout << "Search Vectors " << NUM_VECTORS << std::endl;
    index.search(NUM_VECTORS, test_vectors.data(), K, distances.data(), labels.data());

    std::cout << "Self-Retrieval Rate " << calculate_self_retrieval_rate() << std::endl;
    EXPECT_GT(calculate_self_retrieval_rate(), 0.9);
}

TEST_F(VdpuIndexStressTest, index_flat_ivf) {
    // Create quantizer for IVFFlat
    auto quantizer = std::make_unique<faiss::IndexFlat>(DIMENSION, faiss::METRIC_L2);
    
    // Create VdpuIndexIVFFlat with 1024 clusters
    faiss::vdpu::VdpuIndexIVFFlat index(quantizer.get(), DIMENSION, 1024, faiss::METRIC_L2, vdpu_config);
    
    // Transfer ownership of quantizer to index
    index.own_fields = true;
    index.quantizer = quantizer.release();

    std::cout << "Training with " << NUM_VECTORS << " vectors" << std::endl;
    index.train(NUM_VECTORS, test_vectors.data());
    
    std::cout << "Add Vectors " << NUM_VECTORS << std::endl;
    index.add(NUM_VECTORS, test_vectors.data());

    distances.resize(NUM_VECTORS * K);
    labels.resize(NUM_VECTORS * K);

    // Set search parameters
    faiss::IVFSearchParameters search_params;
    search_params.nprobe = index.nlist; // Search all clusters (nlist = 1024)

    std::cout << "Search Vectors " << NUM_VECTORS << " with nprobe=" << search_params.nprobe << std::endl;
    index.search(NUM_VECTORS, test_vectors.data(), K, distances.data(), labels.data(), &search_params);

    auto self_retrieval_rate = calculate_self_retrieval_rate();
    std::cout << "Self-Retrieval Rate " << self_retrieval_rate << std::endl;
    EXPECT_GT(self_retrieval_rate, 0.9);

}

TEST_F(VdpuIndexStressTest, index_hnsw) {
    faiss::vdpu::VdpuIndexHNSW index(DIMENSION, 32, faiss::METRIC_L2, vdpu_config);
    
    index.hnsw.efSearch = 200;

    std::cout << "Add Vectors " << NUM_VECTORS << std::endl;
    index.add(NUM_VECTORS, test_vectors.data());

    distances.resize(NUM_VECTORS * K);
    labels.resize(NUM_VECTORS * K);
    
    std::cout << "Search Vectors " << NUM_VECTORS << " with efSearch=" << index.hnsw.efSearch << std::endl;
    index.search(NUM_VECTORS, test_vectors.data(), K, distances.data(), labels.data());

    auto self_retrieval_rate = calculate_self_retrieval_rate();
    std::cout << "Self-Retrieval Rate " << self_retrieval_rate << std::endl;
    EXPECT_GT(self_retrieval_rate, 0.9);
}