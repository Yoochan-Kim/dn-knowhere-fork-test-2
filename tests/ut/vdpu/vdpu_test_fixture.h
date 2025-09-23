#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include <catch2/catch_approx.hpp>
#include "knowhere/binaryset.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/dataset.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/version.h"
#include "rt_utils/utils.h"
#include "../utils.h"
class VdpuTestFixture {
private:
    knowhere::IndexVersion version = knowhere::Version::GetCurrentVersion().VersionNumber();
    auto CreateGroundTruthIndex(const std::string& distance_type,
                                int32_t dimension, 
                                int32_t total_count,
                                knowhere::DataSetPtr train_ds_ptr) const{
        auto gt_index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>("FLAT", version);
        REQUIRE(gt_index.has_value());
        
        auto gt_conf = CreateBaseConfig("FLAT", distance_type, dimension, total_count);
        auto gt_train_status = gt_index.value().Build(train_ds_ptr, gt_conf);
        REQUIRE(gt_train_status == knowhere::Status::success);
        
        return gt_index;
    }
    auto GenVdpuDataSet(int rows, int dimension, int seed = 42, bool normed = true) const {
        std::vector<float> vec_data = rt_utils::normed_vector_gen<float>(dimension, rows, seed, normed);
        auto ts = std::make_unique<float[]>(rows * dimension);
        std::copy(vec_data.begin(), vec_data.end(), ts.get());
        auto ds = knowhere::GenDataSet(rows, dimension, ts.release());
        ds->SetIsOwner(true);
        return ds;
    }

public:
    using JsonConfigFn = const std::function<void(knowhere::Json&)>&;
    
    inline static constexpr int query_count = 100;
    inline static constexpr int add_count = 100;
    inline static constexpr int topk = 10;
    inline static constexpr bool vdpu_sw_reset = false;
    inline static constexpr int train_ds_seed = 42;
    inline static constexpr int query_ds_seed = 123;

    VdpuTestFixture() = default;
    
    auto CreateIndex(const std::string& index_type) const {
        return knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
    }
    
    knowhere::Json CreateBaseConfig(const std::string& index_type,
                                    const std::string& distance_type,
                                    int32_t dimension,
                                    int32_t total_count) const {
        knowhere::Json conf;
        conf[knowhere::meta::METRIC_TYPE] = distance_type;
        conf[knowhere::meta::DIM] = dimension;
        conf[knowhere::meta::ROWS] = total_count;
        conf[knowhere::meta::INDEX_TYPE] = index_type;
        conf[knowhere::meta::TOPK] = topk;
        conf[knowhere::indexparam::VDPU_SW_RESET] = vdpu_sw_reset;
        return conf;
    }

    void TestRegistration(const std::string& index_type) const {
        CAPTURE(index_type);
        SECTION("Index Factory Registration Check") {
            auto index_result = CreateIndex(index_type);
            REQUIRE(index_result.has_value());
        }
    }

    void TestTrain(const std::string& index_type,
                   const std::string& distance_type,
                   int32_t dimension,
                   int32_t total_count,
                   JsonConfigFn customize_config) const {

        CAPTURE(index_type, distance_type, dimension, total_count);
        SECTION("Training with different configurations") {
            auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);
            auto vdpu_index = CreateIndex(index_type);
            
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
            if (customize_config) {
                customize_config(conf);
            }

            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);
        }
    }

    void TestAdd(const std::string& index_type,
                 const std::string& distance_type,
                 int32_t dimension,
                 int32_t total_count,
                 JsonConfigFn customize_config) const {

        CAPTURE(index_type, distance_type, dimension, total_count);
        SECTION("Adding vectors to existing index") {
            auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);
            auto add_ds_ptr = GenVdpuDataSet(add_count, dimension, query_ds_seed);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
            if (customize_config) {
                customize_config(conf);
            }
            
            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);
            REQUIRE(vdpu_index.value().Count() == total_count);

            auto add_status = vdpu_index.value().Add(add_ds_ptr, conf);

            REQUIRE(add_status == knowhere::Status::success);
            REQUIRE(vdpu_index.value().Count() == total_count + add_count);
        }
    }

    void TestSearch(const std::string& index_type,
                    const std::string& distance_type,
                    int32_t dimension,
                    int32_t total_count,
                    JsonConfigFn customize_config) const {

        CAPTURE(index_type, distance_type, dimension, total_count);
        SECTION("Search") {
            auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);
            auto query_ds_ptr = GenVdpuDataSet(query_count, dimension, query_ds_seed);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
            if (customize_config) {
                customize_config(conf);
            }
            
            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);
                
            auto search_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());

            REQUIRE(search_result.has_value());
            REQUIRE(search_result.value()->GetRows() == query_count);
            REQUIRE(search_result.value()->GetDim() == topk);
        }
    }

    void TestSerialize(const std::string& index_type,
                       const std::string& distance_type,
                       int32_t dimension,
                       int32_t total_count,
                       JsonConfigFn customize_config) const {

        CAPTURE(index_type, distance_type, dimension, total_count);
        SECTION("Serializing and deserializing an index") {
            auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);
            auto query_ds_ptr = GenVdpuDataSet(query_count, dimension, query_ds_seed);
            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
            if (customize_config) {
                customize_config(conf);
            }

            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);

            auto original_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());
            REQUIRE(original_result.has_value());
            
            auto original_ids = original_result.value()->GetIds();
            auto original_distances = original_result.value()->GetDistance();

            knowhere::BinarySet binset;
            auto serialize_status = vdpu_index.value().Serialize(binset);
            REQUIRE(serialize_status == knowhere::Status::success);

            vdpu_index = CreateIndex(index_type);
            auto deserialize_status = vdpu_index.value().Deserialize(binset, conf);
            REQUIRE(deserialize_status == knowhere::Status::success);

            auto deserialized_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());
            REQUIRE(deserialized_result.has_value());
            
            auto deserialized_ids = deserialized_result.value()->GetIds();
            auto deserialized_distances = deserialized_result.value()->GetDistance();

            for (int i = 0; i < query_count * topk; ++i) {
                REQUIRE(original_ids[i] == deserialized_ids[i]);
                REQUIRE(deserialized_distances[i] == Catch::Approx(original_distances[i]));
            }
        }
    }

    void TestGetVectorByIds(const std::string& index_type,
                           const std::string& distance_type,
                           int32_t dimension,
                           int32_t total_count,
                           JsonConfigFn customize_config) const {

        CAPTURE(index_type, distance_type, dimension, total_count);
        SECTION("GetVectorByIds") {
            auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
            if (customize_config) {
                customize_config(conf);
            }
            
            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);

            constexpr std::array<int64_t, 5> ids = {0, 1, 2, 3, 4};
            auto ids_ds = knowhere::GenIdsDataSet(ids.size(), ids.data());
            
            auto result = vdpu_index.value().GetVectorByIds(ids_ds);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetRows() == ids.size());
            REQUIRE(result.value()->GetDim() == dimension);
        }
    }

    void TestGetIndexMeta(const std::string& index_type,
                          const std::string& distance_type,
                          int32_t dimension,
                          int32_t total_count,
                          JsonConfigFn customize_config) const {

        CAPTURE(index_type, distance_type, dimension, total_count);
        SECTION("GetIndexMeta") {
            auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
            if (customize_config) {
                customize_config(conf);
            }

            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);

            auto meta_result = vdpu_index.value().GetIndexMeta(conf);
            REQUIRE(meta_result.has_value());

            auto meta_ds = meta_result.value();

            auto json_info = meta_ds->GetJsonInfo();
            auto json_id_set = meta_ds->GetJsonIdSet();

            REQUIRE(!json_info.empty());
            REQUIRE(!json_id_set.empty());
        }
    }

    void TestRecall(const std::string& index_type,
                    const std::string& distance_type,
                    int32_t dimension,
                    int32_t total_count,
                    float min_recall_threshold,
                    JsonConfigFn customize_config) const {

        CAPTURE(index_type, distance_type, dimension, total_count);
        SECTION("Recall Test") {
            auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);
            auto query_ds_ptr = GenVdpuDataSet(query_count, dimension, query_ds_seed);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
            if (customize_config) {
                customize_config(conf);
            }

            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);

            auto vdpu_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());
            REQUIRE(vdpu_result.has_value());

            auto gt_index = CreateGroundTruthIndex(distance_type, dimension, total_count, train_ds_ptr);
            auto gt_conf = CreateBaseConfig("FLAT", distance_type, dimension, total_count);
            auto gt_result = gt_index.value().Search(query_ds_ptr, gt_conf, knowhere::BitsetView());
            REQUIRE(gt_result.has_value());

            float recall = GetKNNRecall(*gt_result.value(), *vdpu_result.value());
            REQUIRE(recall >= min_recall_threshold);
        }
    }

    void TestType(const std::string& index_type,
                  const std::string& distance_type,
                  int32_t dimension,
                  int32_t total_count,
                  JsonConfigFn customize_config) const {

        CAPTURE(index_type, distance_type, dimension, total_count);
        SECTION("Type") {
            auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
            if (customize_config) {
                customize_config(conf);
            }

            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);

            REQUIRE(vdpu_index.value().Type() == index_type);
        }
    }

    void TestDim(const std::string& index_type,
                 const std::string& distance_type,
                 int32_t dimension,
                 int32_t total_count,
                 JsonConfigFn customize_config) const {

        CAPTURE(index_type, distance_type, dimension, total_count);
        SECTION("Dim") {
            auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
            if (customize_config) {
                customize_config(conf);
            }

            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);

            REQUIRE(vdpu_index.value().Dim() == dimension);
        }
    }

    void TestSize(const std::string& index_type,
                  const std::string& distance_type,
                  int32_t dimension,
                  int32_t total_count,
                  JsonConfigFn customize_config) const {

        CAPTURE(index_type, distance_type, dimension, total_count);
        SECTION("Size") {
            auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
            if (customize_config) {
                customize_config(conf);
            }

            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);

            REQUIRE(vdpu_index.value().Size() > 0);
        }
    }

    void TestCount(const std::string& index_type,
                   const std::string& distance_type,
                   int32_t dimension,
                   int32_t total_count,
                   JsonConfigFn customize_config) const {

        CAPTURE(index_type, distance_type, dimension, total_count);
        SECTION("Count") {
            auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
            if (customize_config) {
                customize_config(conf);
            }

            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);

            REQUIRE(vdpu_index.value().Count() == total_count);
        }
    }
};