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
#include "rt_utils/utils.h"

namespace {

knowhere::DataSetPtr
GenVdpuDataSet(int rows, int dim, const uint64_t seed = 42) {
    std::vector<float> vec_data = rt_utils::normed_vector_gen<float>(dim, rows, seed);
    float* ts = new float[rows * dim];
    std::copy(vec_data.begin(), vec_data.end(), ts);
    auto ds = knowhere::GenDataSet(rows, dim, ts);
    ds->SetIsOwner(true);
    return ds;
}

const std::string vdpu_test_name_ = "vdpu_hnsw";

}  // namespace

class VdpuHnswFixture {
protected:
    const std::string index_type = "VDPU_HNSW";
    const std::vector<std::string> DISTANCE_TYPES = {"L2"};
    const std::vector<int32_t> VDPU_DIMS = {512};
    const std::vector<int32_t> NBS = {256, 1000};
    
    const int32_t dim = 512;
    const int32_t nb = 256;
    const int32_t nq = 16;
    const int32_t topk = 16;
    const int32_t initial_nb = 256;
    const int32_t add_nb = 100;
    const int32_t ef_construction = 50;
    const int32_t ef = 100;
    
    knowhere::Json conf;
    
    VdpuHnswFixture() {
        conf[knowhere::meta::METRIC_TYPE] = "L2";
        conf[knowhere::meta::DIM] = dim;
        conf[knowhere::meta::ROWS] = nb;
        conf[knowhere::meta::INDEX_TYPE] = index_type;
        conf[knowhere::meta::TOPK] = topk;
        conf[knowhere::indexparam::HNSW_M] = 32;
        conf[knowhere::indexparam::EFCONSTRUCTION] = ef_construction;
        conf[knowhere::indexparam::EF] = ef;
        conf[knowhere::indexparam::VDPU_SW_RESET] = false;
        conf[knowhere::indexparam::VDPU_CARD_INDEX] = "100";
    }
    
    bool IsVdpuIndexAvailable() {
        auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
        auto index_result = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
        return index_result.has_value();
    }
    
    auto CreateIndex() {
        auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
        return knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
    }
};

TEST_CASE_METHOD(VdpuHnswFixture, "VDPU HNSW Index Registration", "[VDPU_HNSW]") {
    SECTION("Index Factory Registration Check") {
        auto index_result = CreateIndex();
        
        if (index_result.has_value()) {
            printf("✓ VDPU_HNSW index successfully created from factory\n");
        } else {
            printf("✗ VDPU_HNSW index not found in factory\n");
            SKIP("VDPU_HNSW not available in this environment");
        }
    }
}

TEST_CASE_METHOD(VdpuHnswFixture, "VDPU HNSW Train", "[VDPU_HNSW]") {
    if (!IsVdpuIndexAvailable()) {
        SKIP("VDPU_HNSW not available in this environment");
    }

    SECTION("Training with different configurations") {
        for (const auto& distance_type : DISTANCE_TYPES) {
            for (const int32_t test_dim : VDPU_DIMS) {
                for (const int32_t test_nb : NBS) {
                    printf("\n=== Training VDPU_HNSW: %s distance, dim=%d, nrows=%d ===\n",
                           distance_type.c_str(), test_dim, test_nb);

                    auto train_ds_ptr = GenVdpuDataSet(test_nb, test_dim, 42);
                    auto vdpu_index = CreateIndex();
                    
                    REQUIRE(vdpu_index.has_value());

                    printf("Training VDPU_HNSW index...\n");
                    StopWatch sw_train;
                    auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
                    double train_elapsed = sw_train.elapsed();
                    printf("Training took %f ms\n", train_elapsed);
                    
                    REQUIRE(train_status == knowhere::Status::success);
                    REQUIRE(vdpu_index.value().Dim() == test_dim);
                    REQUIRE(vdpu_index.value().Count() == test_nb);
                    REQUIRE(vdpu_index.value().Size() > 0);

                    printf("✓ VDPU_HNSW training passed for %s, dim=%d, nb=%d\n", 
                           distance_type.c_str(), test_dim, test_nb);
                }
            }
        }
    }
}

TEST_CASE_METHOD(VdpuHnswFixture, "VDPU HNSW Add", "[VDPU_HNSW]") {
    if (!IsVdpuIndexAvailable()) {
        SKIP("VDPU_HNSW not available in this environment");
    }

    SECTION("Adding vectors to existing index") {
        auto train_ds_ptr = GenVdpuDataSet(initial_nb, dim, 42);
        auto add_ds_ptr = GenVdpuDataSet(add_nb, dim, 123);

        auto vdpu_index = CreateIndex();
        REQUIRE(vdpu_index.has_value());

        printf("Initial training with %d vectors...\n", initial_nb);
        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        REQUIRE(train_status == knowhere::Status::success);
        REQUIRE(vdpu_index.value().Count() == initial_nb);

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
            WARN("Add operation not supported for VDPU_HNSW");
        }
    }
}

TEST_CASE_METHOD(VdpuHnswFixture, "VDPU HNSW Search", "[VDPU_HNSW]") {
    if (!IsVdpuIndexAvailable()) {
        SKIP("VDPU_HNSW not available in this environment");
    }
    SECTION("Search") {

        auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
        auto query_ds_ptr = GenVdpuDataSet(nq, dim, 123);

        auto vdpu_index = CreateIndex();
        REQUIRE(vdpu_index.has_value());

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        REQUIRE(train_status == knowhere::Status::success);
            
        StopWatch sw_search;
        auto search_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());
        double search_elapsed = sw_search.elapsed();
        printf("Search with EF=%d took %f ms\n", ef, search_elapsed);

        REQUIRE(search_result.has_value());
        REQUIRE(search_result.value()->GetRows() == nq);
        REQUIRE(search_result.value()->GetDim() == topk);

        printf("✓ Search with EF=%d successful\n", ef);
    }
}

TEST_CASE_METHOD(VdpuHnswFixture, "VDPU HNSW Data Types", "[VDPU_HNSW]") {
    SECTION("Different Data Types Support") {
        printf("\n=== Testing VDPU_HNSW Data Types ===\n");

        printf("Testing fp32...\n");
        auto fp32_index = CreateIndex();
        if (fp32_index.has_value()) {
            printf("✓ fp32 index creation successful\n");
            
            auto train_ds = GenVdpuDataSet(nb, dim, 42);
            auto build_status = fp32_index.value().Build(train_ds, conf);
            if (build_status == knowhere::Status::success) {
                printf("✓ fp32 index training successful\n");
                REQUIRE(fp32_index.value().Count() == nb);
            } else {
                FAIL("fp32 index training failed");
            }
        } else {
            FAIL("fp32 index creation failed");
        }
    }
}