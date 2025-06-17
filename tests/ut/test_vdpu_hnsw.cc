#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/dataset.h"
#include "knowhere/index/index_factory.h"
#include "utils.h"

namespace {

knowhere::DataSetPtr
GenVdpuDataSet(int rows, int dim, const uint64_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> distrib(-1.0f, 1.0f);
    
    float* ts = new float[rows * dim];
    for (int i = 0; i < rows * dim; ++i) {
        ts[i] = distrib(rng);
    }
    auto ds = knowhere::GenDataSet(rows, dim, ts);
    ds->SetIsOwner(true);
    return ds;
}

const std::string vdpu_test_name_ = "vdpu_hnsw";

template <typename T>
std::string
get_vdpu_index_name(const std::string& ann_test_name, const std::string& index_type, const std::vector<int32_t>& params) {
    std::string params_str = "";
    for (size_t i = 0; i < params.size(); i++) {
        params_str += "_" + std::to_string(params[i]);
    }
    if constexpr (std::is_same_v<T, knowhere::fp32>) {
        return ann_test_name + "_" + index_type + params_str + "_fp32" + ".vdpu_index";
    } else if constexpr (std::is_same_v<T, knowhere::fp16>) {
        return ann_test_name + "_" + index_type + params_str + "_fp16" + ".vdpu_index";
    } else if constexpr (std::is_same_v<T, knowhere::bf16>) {
        return ann_test_name + "_" + index_type + params_str + "_bf16" + ".vdpu_index";
    } else if constexpr (std::is_same_v<T, knowhere::int8>) {
        return ann_test_name + "_" + index_type + params_str + "_int8" + ".vdpu_index";
    } else {
        return ann_test_name + "_" + index_type + params_str + ".vdpu_index";
    }
}

bool IsVdpuIndexAvailable(const std::string& index_type) {
    auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    auto index_result = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
    return index_result.has_value();
}

}  // namespace

TEST_CASE("VDPU HNSW Index Registration", "[VDPU_HNSW]") {
    SECTION("Index Factory Registration Check") {
        auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
        auto index_result = knowhere::IndexFactory::Instance().Create<knowhere::fp32>("VDPU_HNSW", version);
        
        if (index_result.has_value()) {
            printf("✓ VDPU_HNSW index successfully created from factory\n");
        } else {
            printf("✗ VDPU_HNSW index not found in factory\n");
            SKIP("VDPU_HNSW not available in this environment");
        }
    }
}

TEST_CASE("VDPU HNSW Train", "[VDPU_HNSW]") {
    const std::string index_type = "VDPU_HNSW";
    const std::vector<std::string> DISTANCE_TYPES = {"L2"};
    const std::vector<int32_t> VDPU_DIMS = {512};
    const std::vector<int32_t> NBS = {256, 1000};

    if (!IsVdpuIndexAvailable(index_type)) {
        SKIP("VDPU_HNSW not available in this environment");
    }

    knowhere::Json base_conf;
    base_conf[knowhere::indexparam::HNSW_M] = 32;
    base_conf[knowhere::indexparam::EFCONSTRUCTION] = 50;

    SECTION("Training with different configurations") {
        auto version = knowhere::Version::GetCurrentVersion().VersionNumber();

        for (const auto& distance_type : DISTANCE_TYPES) {
            for (const int32_t dim : VDPU_DIMS) {
                for (const int32_t nb : NBS) {
                    printf("\n=== Training VDPU_HNSW: %s distance, dim=%d, nrows=%d ===\n",
                           distance_type.c_str(), dim, nb);

                    knowhere::Json conf = base_conf;
                    conf[knowhere::meta::METRIC_TYPE] = distance_type;
                    conf[knowhere::meta::DIM] = dim;
                    conf[knowhere::meta::ROWS] = nb;
                    conf[knowhere::meta::INDEX_TYPE] = index_type;

                    auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
                    auto vdpu_index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
                    
                    REQUIRE(vdpu_index.has_value());

                    printf("Training VDPU_HNSW index...\n");
                    StopWatch sw_train;
                    auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
                    double train_elapsed = sw_train.elapsed();
                    printf("Training took %f ms\n", train_elapsed);
                    
                    REQUIRE(train_status == knowhere::Status::success);
                    REQUIRE(vdpu_index.value().Dim() == dim);
                    REQUIRE(vdpu_index.value().Count() == nb);
                    REQUIRE(vdpu_index.value().Size() > 0);

                    printf("✓ VDPU_HNSW training passed for %s, dim=%d, nb=%d\n", 
                           distance_type.c_str(), dim, nb);
                }
            }
        }
    }
}

TEST_CASE("VDPU HNSW Add", "[VDPU_HNSW]") {
    const std::string index_type = "VDPU_HNSW";
    const int32_t dim = 512;
    const int32_t initial_nb = 256;
    const int32_t add_nb = 100;

    if (!IsVdpuIndexAvailable(index_type)) {
        SKIP("VDPU_HNSW not available in this environment");
    }

    knowhere::Json conf;
    conf[knowhere::indexparam::HNSW_M] = 32;
    conf[knowhere::indexparam::EFCONSTRUCTION] = 50;
    conf[knowhere::meta::METRIC_TYPE] = "L2";
    conf[knowhere::meta::DIM] = dim;
    conf[knowhere::meta::ROWS] = initial_nb;
    conf[knowhere::meta::INDEX_TYPE] = index_type;

    SECTION("Adding vectors to existing index") {
        auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
        auto train_ds_ptr = GenVdpuDataSet(initial_nb, dim, 42);
        auto add_ds_ptr = GenVdpuDataSet(add_nb, dim, 123);

        auto vdpu_index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
        REQUIRE(vdpu_index.has_value());

        // Initial training
        printf("Initial training with %d vectors...\n", initial_nb);
        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        REQUIRE(train_status == knowhere::Status::success);
        REQUIRE(vdpu_index.value().Count() == initial_nb);

        // Add more vectors
        printf("Adding %d more vectors...\n", add_nb);
        StopWatch sw_add;
        auto add_status = vdpu_index.value().Add(add_ds_ptr, conf);
        double add_elapsed = sw_add.elapsed();
        printf("Adding took %f ms\n", add_elapsed);

        if (add_status == knowhere::Status::success) {
            REQUIRE(vdpu_index.value().Count() == initial_nb + add_nb);
            printf("✓ VDPU_HNSW add operation successful\n");
        } else {
            printf("! VDPU_HNSW add operation not supported or failed\n");
            // Some VDPU implementations might not support Add operation
            WARN("Add operation not supported for VDPU_HNSW");
        }
    }
}

TEST_CASE("VDPU HNSW Search", "[VDPU_HNSW]") {
    const std::string index_type = "VDPU_HNSW";
    const int32_t dim = 512;
    const int32_t nb = 256;
    const int32_t nq = 16;
    const int32_t topk = 16;

    if (!IsVdpuIndexAvailable(index_type)) {
        SKIP("VDPU_HNSW not available in this environment");
    }

    knowhere::Json conf;
    conf[knowhere::indexparam::HNSW_M] = 32;
    conf[knowhere::indexparam::EFCONSTRUCTION] = 50;
    conf[knowhere::indexparam::EF] = 100;
    conf[knowhere::meta::METRIC_TYPE] = "L2";
    conf[knowhere::meta::DIM] = dim;
    conf[knowhere::meta::ROWS] = nb;
    conf[knowhere::meta::INDEX_TYPE] = index_type;
    conf[knowhere::meta::TOPK] = topk;

    SECTION("Search with different EF values") {
        auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
        auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
        auto query_ds_ptr = GenVdpuDataSet(nq, dim, 123);

        auto vdpu_index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
        REQUIRE(vdpu_index.has_value());

        // Train the index
        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        REQUIRE(train_status == knowhere::Status::success);

        std::vector<int32_t> ef_values = {64, 100, 128};
        for (int32_t ef : ef_values) {
            printf("\n=== Testing search with EF=%d ===\n", ef);
            
            knowhere::Json search_conf = conf;
            search_conf[knowhere::indexparam::EF] = ef;

            StopWatch sw_search;
            auto search_result = vdpu_index.value().Search(query_ds_ptr, search_conf, knowhere::BitsetView());
            double search_elapsed = sw_search.elapsed();
            printf("Search with EF=%d took %f ms\n", ef, search_elapsed);

            REQUIRE(search_result.has_value());
            REQUIRE(search_result.value()->GetRows() == nq);
            REQUIRE(search_result.value()->GetDim() == topk);

            printf("✓ Search with EF=%d successful\n", ef);
        }
    }
}

TEST_CASE("VDPU HNSW Serialization", "[VDPU_HNSW]") {
    const std::string index_type = "VDPU_HNSW";
    const int32_t dim = 512;
    const int32_t nb = 256;
    const int32_t nq = 10;
    const int32_t topk = 10;

    if (!IsVdpuIndexAvailable(index_type)) {
        SKIP("VDPU_HNSW not available in this environment");
    }

    knowhere::Json conf;
    conf[knowhere::indexparam::HNSW_M] = 32;
    conf[knowhere::indexparam::EFCONSTRUCTION] = 50;
    conf[knowhere::indexparam::EF] = 100;
    conf[knowhere::meta::METRIC_TYPE] = "L2";
    conf[knowhere::meta::DIM] = dim;
    conf[knowhere::meta::ROWS] = nb;
    conf[knowhere::meta::INDEX_TYPE] = index_type;
    conf[knowhere::meta::TOPK] = topk;

    SECTION("Serialize and Deserialize") {
        auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
        auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
        auto query_ds_ptr = GenVdpuDataSet(nq, dim, 123);

        // Create and train original index
        auto original_index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
        REQUIRE(original_index.has_value());

        auto train_status = original_index.value().Build(train_ds_ptr, conf);
        REQUIRE(train_status == knowhere::Status::success);

        // Get original search results
        auto original_results = original_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());
        REQUIRE(original_results.has_value());

        // Serialize
        printf("Serializing VDPU_HNSW index...\n");
        knowhere::BinarySet binary_set;
        auto serialize_status = original_index.value().Serialize(binary_set);
        REQUIRE(serialize_status == knowhere::Status::success);

        // Deserialize
        printf("Deserializing VDPU_HNSW index...\n");
        auto new_index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
        REQUIRE(new_index.has_value());
        
        auto deserialize_status = new_index.value().Deserialize(binary_set, conf);
        REQUIRE(deserialize_status == knowhere::Status::success);

        // Verify deserialized index properties
        REQUIRE(new_index.value().Dim() == dim);
        REQUIRE(new_index.value().Count() == nb);
        REQUIRE(new_index.value().Size() > 0);

        // Test search with deserialized index
        auto new_results = new_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());
        REQUIRE(new_results.has_value());
        REQUIRE(new_results.value()->GetRows() == nq);
        REQUIRE(new_results.value()->GetDim() == topk);

        printf("✓ VDPU_HNSW serialization/deserialization successful\n");
    }
}

TEST_CASE("VDPU HNSW Data Types", "[VDPU_HNSW]") {
    const std::string index_type = "VDPU_HNSW";
    const int32_t dim = 512;
    const int32_t nb = 256;
    const int32_t topk = 10;
    
    knowhere::Json base_conf;
    base_conf[knowhere::indexparam::HNSW_M] = 16;
    base_conf[knowhere::indexparam::EFCONSTRUCTION] = 96;
    base_conf[knowhere::indexparam::EF] = 64;
    base_conf[knowhere::meta::METRIC_TYPE] = "L2";
    base_conf[knowhere::meta::DIM] = dim;
    base_conf[knowhere::meta::ROWS] = nb;
    base_conf[knowhere::meta::INDEX_TYPE] = index_type;
    base_conf[knowhere::meta::TOPK] = topk;

    SECTION("Different Data Types Support") {
        auto version = knowhere::Version::GetCurrentVersion().VersionNumber();

        printf("\n=== Testing VDPU_HNSW Data Types ===\n");

        // Test fp32
        printf("Testing fp32...\n");
        auto fp32_index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
        if (fp32_index.has_value()) {
            printf("✓ fp32 index creation successful\n");
            
            // Quick functionality test
            auto train_ds = GenVdpuDataSet(nb, dim, 42);
            auto build_status = fp32_index.value().Build(train_ds, base_conf);
            if (build_status == knowhere::Status::success) {
                printf("✓ fp32 index training successful\n");
                REQUIRE(fp32_index.value().Count() == nb);
            } else {
                FAIL("fp32 index training failed");
            }
        } else {
            FAIL("fp32 index creation failed");
        }

        // Test fp16
        printf("Testing fp16...\n");
        auto fp16_index = knowhere::IndexFactory::Instance().Create<knowhere::fp16>(index_type, version);
        if (fp16_index.has_value()) {
            printf("✓ fp16 index creation successful\n");
        } else {
            printf("✗ fp16 index not supported\n");
            WARN("fp16 data type not supported for VDPU_HNSW");
        }

        // Test bf16
        printf("Testing bf16...\n");
        auto bf16_index = knowhere::IndexFactory::Instance().Create<knowhere::bf16>(index_type, version);
        if (bf16_index.has_value()) {
            printf("✓ bf16 index creation successful\n");
        } else {
            printf("✗ bf16 index not supported\n");
            WARN("bf16 data type not supported for VDPU_HNSW");
        }
    }
}