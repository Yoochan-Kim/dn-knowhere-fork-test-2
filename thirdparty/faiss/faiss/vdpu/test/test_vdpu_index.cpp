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

TEST_F(VdpuIndexTest, ConfigureAfterInit) {
    EXPECT_THROW({
        index->configure_vdpu_before_init(vdpu_config, true);
    }, std::exception);
}

TEST_F(VdpuIndexTest, VdpuConfiguration) {
    const auto& config = index->get_vdpu_config();
    EXPECT_EQ(config.vdpu_min_idset_size, 32);
    EXPECT_EQ(config.vdpu_sw_reset, false);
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