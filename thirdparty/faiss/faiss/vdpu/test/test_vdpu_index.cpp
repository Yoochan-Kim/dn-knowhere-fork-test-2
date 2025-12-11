#include <faiss/IndexFlat.h>
#include <faiss/vdpu/VdpuConfig.h>
#include <faiss/vdpu/VdpuIndex.h>
#include <gtest/gtest.h>
#include <rt_utils/utils.h>
#include <vector>

class VdpuIndexTest : public ::testing::Test {
protected:
    void SetUp() override {
        vdpu_config.vdpu_min_idset_size = 32;
        vdpu_config.vdpu_sw_reset = false;
        index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
                0, 10, vdpu_config, dimension);
    }

    static constexpr int dimension = 512;
    faiss::vdpu::VdpuConfig vdpu_config;
    std::unique_ptr<faiss::vdpu::VdpuIndex<faiss::IndexFlat>> index;
};

TEST_F(VdpuIndexTest, VdpuInitialization) {
    EXPECT_TRUE(index->is_vdpu_available());
}

TEST_F(VdpuIndexTest, OffsetOutOfBounds) {
    // Test that offset >= max_vectors triggers offset error message
    size_t max_vectors = index->get_max_vectors();
    index.reset();

    // Try to create index with offset >= max_vectors
    EXPECT_THROW({
        index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            max_vectors, faiss::vdpu::AUTO_CAPACITY, vdpu_config, dimension);
    }, faiss::FaissException);
}

TEST_F(VdpuIndexTest, CapacityExceedsMemory) {
    // Test that offset + capacity > max_vectors triggers capacity error message
    size_t max_vectors = index->get_max_vectors();
    index.reset();

    // Try to create index with offset + capacity > max_vectors
    size_t offset = max_vectors / 2;
    size_t capacity = max_vectors - offset + 1; // 1 more than available

    EXPECT_THROW({
        index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            offset, capacity, vdpu_config, dimension);
    }, faiss::FaissException);
}

TEST_F(VdpuIndexTest, VdpuDefaultConstructor) {
    EXPECT_NO_THROW(index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>());
    index->d = dimension;
    EXPECT_NO_THROW(index->configure_vdpu_before_init(vdpu_config, true));
    EXPECT_NO_THROW(index->init_vdpu());
    EXPECT_TRUE(index->is_vdpu_available());
}

TEST_F(VdpuIndexTest, VdpuDefaultConstructorNonOwner) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Create owner index first
    auto owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            0, 100, vdpu_config, dimension);
    EXPECT_TRUE(owner->is_vdpu_available());

    // Create non-owner index using default constructor
    auto non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>();
    non_owner->d = dimension;

    // Configure as non-owner with shared VDPU
    EXPECT_NO_THROW(non_owner->configure_vdpu_before_init(
            vdpu_config, false, 100, 100, owner->get_weak_vdpu()));
    EXPECT_NO_THROW(non_owner->init_vdpu());
    EXPECT_TRUE(non_owner->is_vdpu_available());
}

TEST_F(VdpuIndexTest, NonOwnerOffsetOutOfBounds) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Create owner index first
    auto owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            0, 100, vdpu_config, dimension);
    size_t max_vectors = owner->get_max_vectors();

    // Create non-owner with offset >= max_vectors and AUTO_CAPACITY
    auto non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>();
    non_owner->d = dimension;

    EXPECT_NO_THROW(non_owner->configure_vdpu_before_init(
            vdpu_config, false, max_vectors, faiss::vdpu::AUTO_CAPACITY, owner->get_weak_vdpu()));
    EXPECT_THROW(non_owner->init_vdpu(), faiss::FaissException);
}

TEST_F(VdpuIndexTest, NonOwnerCapacityExceeded) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Create owner index first
    auto owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            0, 100, vdpu_config, dimension);
    size_t max_vectors = owner->get_max_vectors();

    // Create non-owner with offset + capacity > max_vectors
    auto non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>();
    non_owner->d = dimension;

    size_t offset = max_vectors / 2;
    size_t capacity = max_vectors - offset + 1;  // 1 more than available

    EXPECT_NO_THROW(non_owner->configure_vdpu_before_init(
            vdpu_config, false, offset, capacity, owner->get_weak_vdpu()));
    EXPECT_THROW(non_owner->init_vdpu(), faiss::FaissException);
}

TEST_F(VdpuIndexTest, ConfigureAfterInit) {
    EXPECT_THROW({
        index->configure_vdpu_before_init(vdpu_config, true);
    }, std::exception);
}

TEST_F(VdpuIndexTest, ConfigureVdpuBeforeInitOwner) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    auto new_index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>();
    new_index->d = dimension;

    faiss::vdpu::VdpuConfig config;
    config.vdpu_min_idset_size = 64;
    config.vdpu_sw_reset = true;

    EXPECT_TRUE(new_index->configure_vdpu_before_init(config, true, 0, 100));

    EXPECT_NO_THROW(new_index->init_vdpu());
    EXPECT_TRUE(new_index->is_vdpu_available());
    EXPECT_EQ(new_index->get_vdpu_config().vdpu_min_idset_size, 64);
    EXPECT_EQ(new_index->get_vdpu_offset(), 0);
    EXPECT_EQ(new_index->get_vdpu_capacity().value(), 100);
}

TEST_F(VdpuIndexTest, ConfigureVdpuBeforeInitNonOwner) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Create owner first
    auto owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            0, 100, vdpu_config, dimension);

    // Create non-owner using configure_vdpu_before_init
    auto non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>();
    non_owner->d = dimension;

    faiss::vdpu::VdpuConfig config;
    config.vdpu_min_idset_size = 128;

    EXPECT_TRUE(non_owner->configure_vdpu_before_init(
            config, false, 100, 50, owner->get_weak_vdpu()));

    EXPECT_NO_THROW(non_owner->init_vdpu());
    EXPECT_TRUE(non_owner->is_vdpu_available());
    EXPECT_EQ(non_owner->get_vdpu_config().vdpu_min_idset_size, 128);
    EXPECT_EQ(non_owner->get_vdpu_offset(), 100);
    EXPECT_EQ(non_owner->get_vdpu_capacity().value(), 50);
}

TEST_F(VdpuIndexTest, VdpuConfiguration) {
    const auto& config = index->get_vdpu_config();
    EXPECT_EQ(config.vdpu_min_idset_size, 32);
    EXPECT_EQ(config.vdpu_sw_reset, false);
}

TEST_F(VdpuIndexTest, GetVdpuConfig) {
    faiss::vdpu::VdpuConfig config = index->get_vdpu_config();
    EXPECT_EQ(config.vdpu_min_idset_size, 32);
    EXPECT_EQ(config.vdpu_sw_reset, false);
    EXPECT_TRUE(config.vdpu_card_index.empty());
}

TEST_F(VdpuIndexTest, GetVdpuOffset) {
    EXPECT_EQ(index->get_vdpu_offset(), 0);

    // Release existing index to avoid VDPU conflict
    index.reset();

    // Test with non-zero offset
    auto offset_index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            100, 50, vdpu_config, dimension);
    EXPECT_EQ(offset_index->get_vdpu_offset(), 100);
}

TEST_F(VdpuIndexTest, GetWeakVdpuFromNonOwner) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Create owner
    auto owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            0, 100, vdpu_config, dimension);

    // Get weak_ptr from owner (shared_ptr path)
    auto weak_from_owner = owner->get_weak_vdpu();
    EXPECT_FALSE(weak_from_owner.expired());

    // Create non-owner
    auto non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            100, 100, vdpu_config, weak_from_owner, dimension);

    // Get weak_ptr from non-owner (weak_ptr path)
    auto weak_from_non_owner = non_owner->get_weak_vdpu();
    EXPECT_FALSE(weak_from_non_owner.expired());
}

TEST_F(VdpuIndexTest, SearchThreadDispatcher) {
    // Add vectors to index
    std::vector<float> vectors = rt_utils::normed_vector_gen<float>(dimension, 5, 42);
    index->add_vectors_to_vdpu_mem(5, vectors.data());
    index->ntotal = 5;

    // Prepare search
    faiss::idx_t num_queries = 2;
    std::vector<float> query_vectors = rt_utils::normed_vector_gen<float>(dimension, num_queries, 123);

    faiss::vdpu::VdpuIndexParameters params;
    params.k = 3;

    std::vector<float> distances(num_queries * params.k);
    std::vector<faiss::idx_t> labels(num_queries * params.k);

    // Call search_thread_dispatcher with a simple search function
    auto search_function = [](const std::vector<float>& query_vector,
                              const faiss::vdpu::VdpuIndexParameters& p,
                              std::size_t) -> std::vector<std::pair<std::size_t, float>> {
        std::vector<std::pair<std::size_t, float>> results;
        for (size_t i = 0; i < p.k; ++i) {
            results.emplace_back(i, static_cast<float>(i) * 0.1f);
        }
        return results;
    };

    EXPECT_NO_THROW(index->search_thread_dispatcher(
            num_queries, query_vectors.data(), distances.data(), labels.data(), params, search_function));

    // Verify results
    for (faiss::idx_t q = 0; q < num_queries; ++q) {
        for (size_t i = 0; i < params.k; ++i) {
            EXPECT_EQ(labels[q * params.k + i], static_cast<faiss::idx_t>(i));
            EXPECT_FLOAT_EQ(distances[q * params.k + i], static_cast<float>(i) * 0.1f);
        }
    }
}

TEST_F(VdpuIndexTest, VdpuGetters) {
    EXPECT_EQ(index->get_vdpu_offset(), 0);
    EXPECT_TRUE(index->get_vdpu_capacity().has_value());
    EXPECT_EQ(index->get_vdpu_capacity().value(), 10);
    EXPECT_GT(index->get_max_vectors(), 0);
}

TEST_F(VdpuIndexTest, GetDistanceComputer) {
    std::unique_ptr<faiss::DistanceComputer> dc;
    dc.reset(index->get_distance_computer());
    EXPECT_NE(dc, nullptr);
}

TEST_F(VdpuIndexTest, GetDistanceComputerWithOffset) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Create index with non-zero offset
    auto offset_index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            100, 50, vdpu_config, dimension);

    std::unique_ptr<faiss::DistanceComputer> dc;
    dc.reset(offset_index->get_distance_computer());
    EXPECT_NE(dc, nullptr);
}

TEST_F(VdpuIndexTest, GetDistanceComputerFromNonOwner) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Create owner
    auto owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            0, 100, vdpu_config, dimension);

    // Create non-owner
    auto non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            100, 100, vdpu_config, owner->get_weak_vdpu(), dimension);

    std::unique_ptr<faiss::DistanceComputer> dc;
    dc.reset(non_owner->get_distance_computer());
    EXPECT_NE(dc, nullptr);
}

TEST_F(VdpuIndexTest, IsVdpuAvailableOwnerPath) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Test get_vdpu_ptr() with shared_ptr (owner)
    auto owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            0, 100, vdpu_config, dimension);

    // This calls get_vdpu_ptr() which visits shared_ptr path
    EXPECT_TRUE(owner->is_vdpu_available());
}

TEST_F(VdpuIndexTest, IsVdpuAvailableNonOwnerPath) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Test get_vdpu_ptr() with weak_ptr (non-owner)
    auto owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            0, 100, vdpu_config, dimension);

    auto non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            100, 100, vdpu_config, owner->get_weak_vdpu(), dimension);

    // This calls get_vdpu_ptr() which visits weak_ptr path (lock and get)
    EXPECT_TRUE(non_owner->is_vdpu_available());

    // After owner destruction, non_owner's weak_ptr becomes expired
    owner.reset();
    EXPECT_FALSE(non_owner->is_vdpu_available());
}

TEST_F(VdpuIndexTest, UnsupportedDimensionError) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Test with unsupported dimension (triggers get_supported_dimensions_string)
    constexpr int unsupported_dim = 300;  // Not in supported list (256, 512, 768, 1024)

    EXPECT_THROW({
        auto unsupported_index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
                0, 100, vdpu_config, unsupported_dim);
    }, faiss::FaissException);
}

TEST_F(VdpuIndexTest, UnsupportedDimensionErrorWithDefaultConstructor) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Test unsupported dimension via default constructor + configure + init
    constexpr int unsupported_dim = 513;

    auto new_index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>();
    new_index->d = unsupported_dim;

    EXPECT_NO_THROW(new_index->configure_vdpu_before_init(vdpu_config, true, 0, 100));
    EXPECT_THROW(new_index->init_vdpu(), faiss::FaissException);
}

TEST_F(VdpuIndexTest, UnavailableFpgaCardError) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Test with unavailable FPGA card index
    faiss::vdpu::VdpuConfig config_with_invalid_card;
    config_with_invalid_card.vdpu_min_idset_size = 32;
    config_with_invalid_card.vdpu_sw_reset = false;
    config_with_invalid_card.vdpu_card_index = {9999};  // Non-existent card index

    EXPECT_THROW({
        auto invalid_card_index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
                0, 100, config_with_invalid_card, dimension);
    }, faiss::FaissException);
}

TEST_F(VdpuIndexTest, UnavailableFpgaCardErrorWithDefaultConstructor) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Test unavailable FPGA card via default constructor + configure + init
    faiss::vdpu::VdpuConfig config_with_invalid_card;
    config_with_invalid_card.vdpu_min_idset_size = 32;
    config_with_invalid_card.vdpu_sw_reset = false;
    config_with_invalid_card.vdpu_card_index = {8888};  // Non-existent card index

    auto new_index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>();
    new_index->d = dimension;

    EXPECT_NO_THROW(new_index->configure_vdpu_before_init(config_with_invalid_card, true, 0, 100));
    EXPECT_THROW(new_index->init_vdpu(), faiss::FaissException);
}

TEST_F(VdpuIndexTest, UnsupportedDimensionErrorMessage) {
    // Release existing index to avoid VDPU conflict
    index.reset();

    // Test that unsupported dimension triggers get_supported_dimensions_string()
    // which builds a comma-separated list of supported dimensions
    constexpr int unsupported_dim = 333;

    try {
        auto unsupported_index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
                0, 100, vdpu_config, unsupported_dim);
        FAIL() << "Expected FaissException";
    } catch (const faiss::FaissException& e) {
        std::string error_msg = e.what();
        // Error message should contain supported dimensions list
        EXPECT_TRUE(error_msg.find("VDPU only supports") != std::string::npos);
        EXPECT_TRUE(error_msg.find("333") != std::string::npos);  // current dim in message
    }
}

TEST_F(VdpuIndexTest, OffsetErrorMessage) {
    // Test that offset >= max_vectors triggers get_offset_error_message()
    size_t max_vectors = index->get_max_vectors();
    index.reset();

    try {
        index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
                max_vectors, faiss::vdpu::AUTO_CAPACITY, vdpu_config, dimension);
        FAIL() << "Expected FaissException";
    } catch (const faiss::FaissException& e) {
        std::string error_msg = e.what();
        // Error message should contain offset error info
        EXPECT_TRUE(error_msg.find("VDPU offset out of bounds") != std::string::npos);
        EXPECT_TRUE(error_msg.find("Offset:") != std::string::npos);
        EXPECT_TRUE(error_msg.find("Total capacity:") != std::string::npos);
    }
}

TEST_F(VdpuIndexTest, CapacityErrorMessage) {
    // Test that offset + capacity > max_vectors triggers get_capacity_error_message()
    size_t max_vectors = index->get_max_vectors();
    index.reset();

    size_t offset = max_vectors / 2;
    size_t capacity = max_vectors - offset + 1;  // 1 more than available

    try {
        index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
                offset, capacity, vdpu_config, dimension);
        FAIL() << "Expected FaissException";
    } catch (const faiss::FaissException& e) {
        std::string error_msg = e.what();
        // Error message should contain capacity error info
        EXPECT_TRUE(error_msg.find("VDPU out of memory") != std::string::npos);
        EXPECT_TRUE(error_msg.find("total capacity") != std::string::npos);
        EXPECT_TRUE(error_msg.find("offset start") != std::string::npos);
        EXPECT_TRUE(error_msg.find("available") != std::string::npos);
    }
}

TEST_F(VdpuIndexTest, AddVectorsToVdpuMemory) {
    std::vector<float> test_vectors =
            rt_utils::normed_vector_gen<float>(dimension, 5, 47);
    EXPECT_NO_THROW(
            { index->add_vectors_to_vdpu_mem(5, test_vectors.data()); });
}

TEST_F(VdpuIndexTest, AddVectorsWithStartIdx) {
    std::vector<float> test_vectors =
            rt_utils::normed_vector_gen<float>(dimension, 5, 47);

    EXPECT_NO_THROW(index->add_vectors_to_vdpu_mem(2, test_vectors.data()));
    index->ntotal = 2;

    EXPECT_NO_THROW(
            { index->add_vectors_to_vdpu_mem(3, test_vectors.data(), 3); });
}

TEST_F(VdpuIndexTest, AddVectorsCapacityExceeded) {
    std::vector<float> fill_vectors =
            rt_utils::normed_vector_gen<float>(dimension, 10, 47);
    EXPECT_NO_THROW({
        index->add_vectors_to_vdpu_mem(10, fill_vectors.data());
    });

    // Note(yoochan.kim): Manually update ntotal for unit testing add_vectors_to_vdpu_mem
    index->ntotal = 10;

    std::vector<float> excess_vectors =
            rt_utils::normed_vector_gen<float>(dimension, 3, 47);
    EXPECT_THROW({
        index->add_vectors_to_vdpu_mem(3, excess_vectors.data());
    }, std::exception);
}

struct VdpuIndexDimensionTestParam {
    int dimension;
    bool should_succeed;
    
    VdpuIndexDimensionTestParam(int dim, bool succeed) 
        : dimension(dim), should_succeed(succeed) {}
};

class VdpuIndexDimensionTest : public ::testing::TestWithParam<VdpuIndexDimensionTestParam> {
protected:
    void SetUp() override {
        vdpu_config.vdpu_min_idset_size = 32;
        vdpu_config.vdpu_sw_reset = false;
    }

    faiss::vdpu::VdpuConfig vdpu_config;
};

TEST_P(VdpuIndexDimensionTest, DimensionTest) {
    const auto& param = GetParam();
    
    if (param.should_succeed) {
        EXPECT_NO_THROW({
            faiss::vdpu::VdpuIndex<faiss::IndexFlat> index(0, 1, vdpu_config, param.dimension);
            EXPECT_EQ(index.d, param.dimension);
        });
    } else {
        EXPECT_THROW({
            faiss::vdpu::VdpuIndex<faiss::IndexFlat> index(0, 1, vdpu_config, param.dimension);
        }, std::exception);
    }
}

INSTANTIATE_TEST_SUITE_P(
    DimensionTests,
    VdpuIndexDimensionTest,
    ::testing::Values(
        // Supported dimensions
        VdpuIndexDimensionTestParam(256, true),
        VdpuIndexDimensionTestParam(512, true),
        VdpuIndexDimensionTestParam(768, true),
        VdpuIndexDimensionTestParam(1024, true),
        
        // Unsupported dimensions
        VdpuIndexDimensionTestParam(-1, false),
        VdpuIndexDimensionTestParam(0, false),
        VdpuIndexDimensionTestParam(1, false),
        VdpuIndexDimensionTestParam(300, false),
        VdpuIndexDimensionTestParam(513, false)
    ));

class VdpuIndexSharingTest : public ::testing::Test {
protected:
    void SetUp() override {
        vdpu_config.vdpu_min_idset_size = 32;
        vdpu_config.vdpu_sw_reset = false;
    }

    static constexpr int dimension = 512;
    faiss::vdpu::VdpuConfig vdpu_config;
};

TEST_F(VdpuIndexSharingTest, BasicSharing) {
    // Create owner index
    auto owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
        0, 100, vdpu_config, dimension);

    EXPECT_TRUE(owner->is_vdpu_available());

    // Get weak_ptr for sharing
    auto weak_vdpu = owner->get_weak_vdpu();
    EXPECT_FALSE(weak_vdpu.expired());

    // Create multiple non-owners using shared VDPU
    auto non_owner1 = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
        100, 100, vdpu_config, weak_vdpu, dimension);

    auto non_owner2 = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
        200, 100, vdpu_config, weak_vdpu, dimension);

    EXPECT_TRUE(non_owner1->is_vdpu_available());
    EXPECT_TRUE(non_owner2->is_vdpu_available());

    // Test that all indexes can successfully add vectors (verifying they share VDPU)
    std::vector<float> test_vectors = rt_utils::normed_vector_gen<float>(dimension, 5, 42);

    EXPECT_NO_THROW(owner->add_vectors_to_vdpu_mem(5, test_vectors.data()));
    EXPECT_NO_THROW(non_owner1->add_vectors_to_vdpu_mem(5, test_vectors.data()));
    EXPECT_NO_THROW(non_owner2->add_vectors_to_vdpu_mem(5, test_vectors.data()));
}

TEST_F(VdpuIndexSharingTest, OffsetValidation) {
    auto owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
        0, 50, vdpu_config, dimension);

    auto weak_vdpu = owner->get_weak_vdpu();
    auto non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
        50, 50, vdpu_config, weak_vdpu, dimension);

    // Test offset-based capacity limits by trying to add vectors
    std::vector<float> test_vectors = rt_utils::normed_vector_gen<float>(dimension, 25, 42);

    // Owner should be able to add within its range (0-49)
    EXPECT_NO_THROW(owner->add_vectors_to_vdpu_mem(25, test_vectors.data()));

    // Non-owner should be able to add within its range (50-99)
    EXPECT_NO_THROW(non_owner->add_vectors_to_vdpu_mem(25, test_vectors.data()));

    // Test capacity exceeded for owner
    std::vector<float> large_vectors = rt_utils::normed_vector_gen<float>(dimension, 60, 42);
    EXPECT_THROW(owner->add_vectors_to_vdpu_mem(60, large_vectors.data()), std::exception);

    // Test capacity exceeded for non-owner
    EXPECT_THROW(non_owner->add_vectors_to_vdpu_mem(60, large_vectors.data()), std::exception);
}

TEST_F(VdpuIndexSharingTest, OwnerLifecycle) {
    std::weak_ptr<::vdpu::IVDPU> shared_weak_vdpu;
    std::unique_ptr<faiss::vdpu::VdpuIndex<faiss::IndexFlat>> existing_non_owner;

    {
        // Create owner index
        auto owner_index = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            0, 100, vdpu_config, dimension);

        EXPECT_TRUE(owner_index->is_vdpu_available());

        // Get weak_ptr for sharing
        shared_weak_vdpu = owner_index->get_weak_vdpu();
        EXPECT_FALSE(shared_weak_vdpu.expired());

        // Create non-owner while owner exists
        existing_non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            100, 100, vdpu_config, shared_weak_vdpu, dimension);

        EXPECT_TRUE(existing_non_owner->is_vdpu_available());

        // Test that both can add vectors
        std::vector<float> test_vectors = rt_utils::normed_vector_gen<float>(dimension, 5, 42);
        EXPECT_NO_THROW(owner_index->add_vectors_to_vdpu_mem(5, test_vectors.data()));
        EXPECT_NO_THROW(existing_non_owner->add_vectors_to_vdpu_mem(5, test_vectors.data()));
    } // owner_index goes out of scope and is destroyed

    // After owner destruction, weak_ptr should be expired
    EXPECT_TRUE(shared_weak_vdpu.expired());

    // Existing non-owner should become invalid
    EXPECT_FALSE(existing_non_owner->is_vdpu_available());

    // Trying to create new non-owner with expired weak_ptr should throw
    EXPECT_THROW({
        auto orphaned_non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            200, 100, vdpu_config, shared_weak_vdpu, dimension);
    }, std::exception);
}

TEST_F(VdpuIndexSharingTest, InvalidWeakPtrConstruction) {
    // Test with default-constructed (invalid) weak_ptr
    std::weak_ptr<::vdpu::IVDPU> invalid_weak_ptr;
    EXPECT_TRUE(invalid_weak_ptr.expired());

    // Should throw exception during construction
    EXPECT_THROW({
        auto invalid_non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
            0, 100, vdpu_config, invalid_weak_ptr, dimension);
    }, std::exception);
}

TEST_F(VdpuIndexSharingTest, OwnershipTransfer) {
    auto owner1 = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
        0, 100, vdpu_config, dimension);
    EXPECT_TRUE(owner1->is_vdpu_available());

    auto weak_vdpu = owner1->get_weak_vdpu();

    auto non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
        100, 100, vdpu_config, weak_vdpu, dimension);
    EXPECT_TRUE(non_owner->is_vdpu_available());
    EXPECT_NO_THROW(owner1->transfer_vdpu_ownership_to(*non_owner));
    EXPECT_TRUE(owner1->is_vdpu_available());
    EXPECT_TRUE(non_owner->is_vdpu_available());

    owner1.reset();
    EXPECT_TRUE(non_owner->is_vdpu_available());
}

TEST_F(VdpuIndexSharingTest, TransferOwnershipExtractSharedPtr) {
    // Create owner index
    auto owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
        0, 100, vdpu_config, dimension);
    EXPECT_TRUE(owner->is_vdpu_available());

    // Create non-owner index
    auto weak_vdpu = owner->get_weak_vdpu();
    auto non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>(
        100, 100, vdpu_config, weak_vdpu, dimension);
    EXPECT_TRUE(non_owner->is_vdpu_available());

    // Transfer ownership - this triggers std::visit to extract shared_ptr
    owner->transfer_vdpu_ownership_to(*non_owner);

    // Verify ownership transferred
    EXPECT_TRUE(non_owner->is_vdpu_available());

    // After owner destruction, non_owner should still work
    owner.reset();
    EXPECT_TRUE(non_owner->is_vdpu_available());

    // non_owner can now transfer ownership to another
    auto another_non_owner = std::make_unique<faiss::vdpu::VdpuIndex<faiss::IndexFlat>>();
    another_non_owner->d = dimension;
    another_non_owner->configure_vdpu_before_init(
        vdpu_config, false, 200, 100, non_owner->get_weak_vdpu());
    another_non_owner->init_vdpu();

    non_owner->transfer_vdpu_ownership_to(*another_non_owner);
    non_owner.reset();
    EXPECT_TRUE(another_non_owner->is_vdpu_available());
}