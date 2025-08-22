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
#include "knowhere/binaryset.h"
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

const std::string vdpu_test_name_ = "vdpu_flat";

}  // namespace

class VdpuFlatFixture {
protected:
    const std::string index_type = "VDPU_FLAT";

    const int32_t nq = 16;
    const int32_t add_nb = 100;
    const int32_t topk = 16;
    const bool vdpu_sw_reset = false;

    VdpuFlatFixture() = default;
    
    bool IsVdpuIndexAvailable() {
        auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
        auto index_result = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
        return index_result.has_value();
    }
    
    auto CreateIndex() {
        auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
        return knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
    }
    
    knowhere::Json CreateConfig(const std::string& distance_type, int32_t dim, int32_t nb) {
        knowhere::Json conf;
        conf[knowhere::meta::METRIC_TYPE] = distance_type;
        conf[knowhere::meta::DIM] = dim;
        conf[knowhere::meta::ROWS] = nb;
        conf[knowhere::meta::INDEX_TYPE] = index_type;
        conf[knowhere::meta::TOPK] = topk;
        conf[knowhere::indexparam::VDPU_SW_RESET] = vdpu_sw_reset;
        return conf;
    }
};

TEST_CASE_METHOD(VdpuFlatFixture, "VDPU FLAT Index Registration", "[VDPU_FLAT][VDPU]") {
    SECTION("Index Factory Registration Check") {
        auto index_result = CreateIndex();
        REQUIRE(index_result.has_value());
    }
}

TEST_CASE_METHOD(VdpuFlatFixture, "VDPU FLAT Train", "[VDPU_FLAT][VDPU]") {
    if (!IsVdpuIndexAvailable()) {
        SKIP("VDPU_FLAT not available in this environment");
    }

    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dim = GENERATE(512);
    auto nb = GENERATE(256, 1000);

    SECTION("Training with different configurations") {
        auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
        auto vdpu_index = CreateIndex();
        
        REQUIRE(vdpu_index.has_value());

        auto conf = CreateConfig(distance_type, dim, nb);
        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        REQUIRE(train_status == knowhere::Status::success);
        REQUIRE(vdpu_index.value().Dim() == dim);
        REQUIRE(vdpu_index.value().Count() == nb);
        REQUIRE(vdpu_index.value().Size() > 0);
    }
}

TEST_CASE_METHOD(VdpuFlatFixture, "VDPU FLAT Add", "[VDPU_FLAT][VDPU]") {
    if (!IsVdpuIndexAvailable()) {
        SKIP("VDPU_FLAT not available in this environment");
    }

    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dim = GENERATE(512);
    auto nb = GENERATE(256, 1000);

    SECTION("Adding vectors to existing index") {
        auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
        auto add_ds_ptr = GenVdpuDataSet(add_nb, dim, 123);

        auto vdpu_index = CreateIndex();
        REQUIRE(vdpu_index.has_value());

        auto conf = CreateConfig(distance_type, dim, nb);
        
        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        REQUIRE(train_status == knowhere::Status::success);
        REQUIRE(vdpu_index.value().Count() == nb);

        auto add_status = vdpu_index.value().Add(add_ds_ptr, conf);

        REQUIRE(add_status == knowhere::Status::success);
        REQUIRE(vdpu_index.value().Count() == nb + add_nb);
    }
}

TEST_CASE_METHOD(VdpuFlatFixture, "VDPU FLAT Search", "[VDPU_FLAT][VDPU]") {
    if (!IsVdpuIndexAvailable()) {
        SKIP("VDPU_FLAT not available in this environment");
    }
    
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dim = GENERATE(512);
    auto nb = GENERATE(256, 1000);
    
    SECTION("Search") {
        auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
        auto query_ds_ptr = GenVdpuDataSet(nq, dim, 123);

        auto vdpu_index = CreateIndex();
        REQUIRE(vdpu_index.has_value());

        auto conf = CreateConfig(distance_type, dim, nb);
        
        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        REQUIRE(train_status == knowhere::Status::success);
            
        auto search_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());

        REQUIRE(search_result.has_value());
        REQUIRE(search_result.value()->GetRows() == nq);
        REQUIRE(search_result.value()->GetDim() == topk);
    }
}

TEST_CASE_METHOD(VdpuFlatFixture, "VDPU FLAT Data Types", "[VDPU_FLAT][VDPU]") {
    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dim = GENERATE(512);
    auto nb = GENERATE(256, 1000);
    
    SECTION("Testing VDPU_FLAT Data Types") {
        auto fp32_index = CreateIndex();
        REQUIRE(fp32_index.has_value());

        auto train_ds = GenVdpuDataSet(nb, dim, 42);
        auto conf = CreateConfig(distance_type, dim, nb);
        
        auto build_status = fp32_index.value().Build(train_ds, conf);
        REQUIRE(build_status == knowhere::Status::success);
        REQUIRE(fp32_index.value().Count() == nb);
    }
}

TEST_CASE_METHOD(VdpuFlatFixture, "VDPU FLAT Serialize", "[VDPU_FLAT][VDPU]") {
    if (!IsVdpuIndexAvailable()) {
        SKIP("VDPU_FLAT not available in this environment");
    }

    auto distance_type = GENERATE("L2", "IP", "COSINE");
    auto dim = GENERATE(512);
    auto nb = GENERATE(256, 1000);

    SECTION("Serializing and deserializing an index") {
        auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
        auto query_ds_ptr = GenVdpuDataSet(nq, dim, 123);
        auto vdpu_index = CreateIndex();

        REQUIRE(vdpu_index.has_value());

        auto conf = CreateConfig(distance_type, dim, nb);

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        REQUIRE(train_status == knowhere::Status::success);

        knowhere::BinarySet binset;

        auto serialize_status = vdpu_index.value().Serialize(binset);
        REQUIRE(serialize_status == knowhere::Status::success);

        vdpu_index = CreateIndex();

        auto deserialize_status = vdpu_index.value().Deserialize(binset, conf);
        REQUIRE(deserialize_status == knowhere::Status::success);
    }
}