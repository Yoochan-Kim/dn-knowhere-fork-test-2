#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "catch2/catch_test_macros.hpp"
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
                                int32_t dim, 
                                int32_t nb,
                                knowhere::DataSetPtr train_ds_ptr) const{
        auto gt_index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>("FLAT", version);
        REQUIRE(gt_index.has_value());
        
        auto gt_conf = CreateBaseConfig("FLAT", distance_type, dim, nb);
        auto gt_train_status = gt_index.value().Build(train_ds_ptr, gt_conf);
        REQUIRE(gt_train_status == knowhere::Status::success);
        
        return gt_index;
    }
    auto GenVdpuDataSet(int rows, int dim, int seed = 42, bool normed = true) const {
        std::vector<float> vec_data = rt_utils::normed_vector_gen<float>(dim, rows, seed, normed);
        auto ts = std::make_unique<float[]>(rows * dim);
        std::copy(vec_data.begin(), vec_data.end(), ts.get());
        auto ds = knowhere::GenDataSet(rows, dim, ts.release());
        ds->SetIsOwner(true);
        return ds;
    }

public:
    using JsonConfigFn = const std::function<void(knowhere::Json&)>&;
    
    const int32_t nq = 10;
    const int32_t add_nb = 100;
    const int32_t topk = 5;
    const bool vdpu_sw_reset = false;

    VdpuTestFixture() = default;
    
    auto CreateIndex(const std::string& index_type) const {
        return knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version);
    }
    
    knowhere::Json CreateBaseConfig(const std::string& index_type,
                                    const std::string& distance_type,
                                    int32_t dim,
                                    int32_t nb) const {
        knowhere::Json conf;
        conf[knowhere::meta::METRIC_TYPE] = distance_type;
        conf[knowhere::meta::DIM] = dim;
        conf[knowhere::meta::ROWS] = nb;
        conf[knowhere::meta::INDEX_TYPE] = index_type;
        conf[knowhere::meta::TOPK] = topk;
        conf[knowhere::indexparam::VDPU_SW_RESET] = vdpu_sw_reset;
        return conf;
    }

    void TestRegistration(const std::string& index_type) const {
        SECTION("Index Factory Registration Check") {
            auto index_result = CreateIndex(index_type);
            REQUIRE(index_result.has_value());
        }
    }

    void TestTrain(const std::string& index_type,
                   const std::string& distance_type,
                   int32_t dim,
                   int32_t nb,
                   JsonConfigFn customize_config) const {

        SECTION("Training with different configurations") {
            auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
            auto vdpu_index = CreateIndex(index_type);
            
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dim, nb);
            if (customize_config) {
                customize_config(conf);
            }

            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);
            REQUIRE(vdpu_index.value().Dim() == dim);
            REQUIRE(vdpu_index.value().Count() == nb);
            REQUIRE(vdpu_index.value().Size() > 0);
        }
    }

    void TestAdd(const std::string& index_type,
                 const std::string& distance_type,
                 int32_t dim,
                 int32_t nb,
                 JsonConfigFn customize_config) const {

        SECTION("Adding vectors to existing index") {
            auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
            auto add_ds_ptr = GenVdpuDataSet(add_nb, dim, 123);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dim, nb);
            if (customize_config) {
                customize_config(conf);
            }
            
            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);
            REQUIRE(vdpu_index.value().Count() == nb);

            auto add_status = vdpu_index.value().Add(add_ds_ptr, conf);

            REQUIRE(add_status == knowhere::Status::success);
            REQUIRE(vdpu_index.value().Count() == nb + add_nb);
        }
    }

    void TestSearch(const std::string& index_type,
                    const std::string& distance_type,
                    int32_t dim,
                    int32_t nb,
                    JsonConfigFn customize_config) const {
        
        SECTION("Search") {
            auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
            auto query_ds_ptr = GenVdpuDataSet(nq, dim, 123);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dim, nb);
            if (customize_config) {
                customize_config(conf);
            }
            
            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);
                
            auto search_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());

            REQUIRE(search_result.has_value());
            REQUIRE(search_result.value()->GetRows() == nq);
            REQUIRE(search_result.value()->GetDim() == topk);
        }
    }

    void TestDataTypes(const std::string& index_type,
                       const std::string& distance_type,
                       int32_t dim,
                       int32_t nb,
                       JsonConfigFn customize_config) const {
        SECTION("Testing VDPU Data Types") {
            auto fp32_index = CreateIndex(index_type);
            REQUIRE(fp32_index.has_value());

            auto train_ds = GenVdpuDataSet(nb, dim, 42);
            auto conf = CreateBaseConfig(index_type, distance_type, dim, nb);
            if (customize_config) {
                customize_config(conf);
            }
            
            auto build_status = fp32_index.value().Build(train_ds, conf);
            REQUIRE(build_status == knowhere::Status::success);
            REQUIRE(fp32_index.value().Count() == nb);
        }
    }

    void TestSerialize(const std::string& index_type,
                       const std::string& distance_type,
                       int32_t dim,
                       int32_t nb,
                       JsonConfigFn customize_config) const {

        SECTION("Serializing and deserializing an index") {
            auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
            auto query_ds_ptr = GenVdpuDataSet(nq, dim, 123);
            auto vdpu_index = CreateIndex(index_type);

            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dim, nb);
            if (customize_config) {
                customize_config(conf);
            }

            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);

            knowhere::BinarySet binset;

            auto serialize_status = vdpu_index.value().Serialize(binset);
            REQUIRE(serialize_status == knowhere::Status::success);

            vdpu_index = CreateIndex(index_type);

            auto deserialize_status = vdpu_index.value().Deserialize(binset, conf);
            REQUIRE(deserialize_status == knowhere::Status::success);
        }
    }

    void TestGetVectorByIds(const std::string& index_type,
                           const std::string& distance_type,
                           int32_t dim,
                           int32_t nb,
                           JsonConfigFn customize_config) const {
        
        SECTION("GetVectorByIds") {
            auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dim, nb);
            if (customize_config) {
                customize_config(conf);
            }
            
            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);

            std::vector<int64_t> ids = {0, 1, 2, 3, 4};
            auto ids_ds = knowhere::GenIdsDataSet(ids.size(), ids.data());
            
            auto result = vdpu_index.value().GetVectorByIds(ids_ds);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetRows() == ids.size());
            REQUIRE(result.value()->GetDim() == dim);
        }
    }

    void TestGetIndexMeta(const std::string& index_type,
                          const std::string& distance_type,
                          int32_t dim,
                          int32_t nb,
                          JsonConfigFn customize_config) const {
        
        SECTION("GetIndexMeta") {
            auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dim, nb);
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
                    int32_t dim,
                    int32_t nb,
                    float min_recall_threshold,
                    JsonConfigFn customize_config) const {

        SECTION("Recall Test") {
            auto train_ds_ptr = GenVdpuDataSet(nb, dim, 42);
            auto query_ds_ptr = GenVdpuDataSet(nq, dim, 123);

            auto vdpu_index = CreateIndex(index_type);
            REQUIRE(vdpu_index.has_value());

            auto conf = CreateBaseConfig(index_type, distance_type, dim, nb);
            if (customize_config) {
                customize_config(conf);
            }
            
            auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
            REQUIRE(train_status == knowhere::Status::success);

            auto vdpu_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());
            REQUIRE(vdpu_result.has_value());

            auto gt_index = CreateGroundTruthIndex(distance_type, dim, nb, train_ds_ptr);
            auto gt_conf = CreateBaseConfig("FLAT", distance_type, dim, nb);
            auto gt_result = gt_index.value().Search(query_ds_ptr, gt_conf, knowhere::BitsetView());
            REQUIRE(gt_result.has_value());

            float recall = GetKNNRecall(*gt_result.value(), *vdpu_result.value());
            REQUIRE(recall >= min_recall_threshold);
        }
    }
};