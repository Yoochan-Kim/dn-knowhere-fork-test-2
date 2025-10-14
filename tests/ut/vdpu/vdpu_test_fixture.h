#pragma once

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "knowhere/binaryset.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/dataset.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/version.h"
#include "rt_utils/utils.h"

// GetKNNRecall function (adapted from ../utils.h for VDPU GTest)
inline float
GetKNNRecall(const knowhere::DataSet& ground_truth, const knowhere::DataSet& result) {
    auto gt_k = ground_truth.GetDim();
    auto res_k = result.GetDim();
    EXPECT_GE(gt_k, res_k) << "Ground truth k must be >= result k";
    
    auto nq = result.GetRows();
    auto gt_ids = ground_truth.GetIds();
    auto res_ids = result.GetIds();
    
    uint32_t matched_num = 0;
    std::vector<int64_t> intersection;
    intersection.reserve(res_k);

    for (auto i = 0; i < nq; ++i) {
        std::vector<int64_t> gt_ids_sorted(gt_ids + i * gt_k, gt_ids + i * gt_k + res_k);
        std::vector<int64_t> result_ids_sorted(res_ids + i * res_k, res_ids + i * res_k + res_k);

        std::sort(gt_ids_sorted.begin(), gt_ids_sorted.end());
        std::sort(result_ids_sorted.begin(), result_ids_sorted.end());

        intersection.clear();
        std::set_intersection(
            gt_ids_sorted.begin(), gt_ids_sorted.end(),
            result_ids_sorted.begin(), result_ids_sorted.end(),
            std::back_inserter(intersection)
        );

        matched_num += intersection.size();
    }

    return static_cast<float>(matched_num) / static_cast<float>(nq * res_k);
}

class VdpuTestFixture : public ::testing::Test {
protected:
    knowhere::IndexVersion version = knowhere::Version::GetCurrentVersion().VersionNumber();

    static constexpr int query_count = 100;
    static constexpr int add_count = 100;
    static constexpr int topk = 10;
    static constexpr bool vdpu_sw_reset = false;
    static constexpr int train_ds_seed = 42;
    static constexpr int query_ds_seed = 123;

    using JsonConfigFn = std::function<void(knowhere::Json&)>;

    auto CreateGroundTruthIndex(const std::string& distance_type,
                                int32_t dimension,
                                int32_t total_count,
                                knowhere::DataSetPtr train_ds_ptr) const {
        auto gt_index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>("FLAT", version);
        EXPECT_TRUE(gt_index.has_value());

        auto gt_conf = CreateBaseConfig("FLAT", distance_type, dimension, total_count);
        auto gt_train_status = gt_index.value().Build(train_ds_ptr, gt_conf);
        EXPECT_EQ(gt_train_status, knowhere::Status::success);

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
        auto index_result = CreateIndex(index_type);
        EXPECT_TRUE(index_result.has_value());
    }

    void TestTrain(const std::string& index_type,
                   const std::string& distance_type,
                   int32_t dimension,
                   int32_t total_count,
                   JsonConfigFn customize_config) const {
        auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);
        auto vdpu_index = CreateIndex(index_type);

        EXPECT_TRUE(vdpu_index.has_value());

        auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
        if (customize_config) {
            customize_config(conf);
        }

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        EXPECT_EQ(train_status, knowhere::Status::success);
    }

    void TestAdd(const std::string& index_type,
                 const std::string& distance_type,
                 int32_t dimension,
                 int32_t total_count,
                 JsonConfigFn customize_config) const {
        auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);
        auto add_ds_ptr = GenVdpuDataSet(add_count, dimension, query_ds_seed);

        auto vdpu_index = CreateIndex(index_type);
        EXPECT_TRUE(vdpu_index.has_value());

        auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
        if (customize_config) {
            customize_config(conf);
        }

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        EXPECT_EQ(train_status, knowhere::Status::success);
        EXPECT_EQ(vdpu_index.value().Count(), total_count);

        auto add_status = vdpu_index.value().Add(add_ds_ptr, conf);

        EXPECT_EQ(add_status, knowhere::Status::success);
        EXPECT_EQ(vdpu_index.value().Count(), total_count + add_count);
    }

    void TestSearch(const std::string& index_type,
                    const std::string& distance_type,
                    int32_t dimension,
                    int32_t total_count,
                    JsonConfigFn customize_config) const {
        auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);
        auto query_ds_ptr = GenVdpuDataSet(query_count, dimension, query_ds_seed);

        auto vdpu_index = CreateIndex(index_type);
        EXPECT_TRUE(vdpu_index.has_value());

        auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
        if (customize_config) {
            customize_config(conf);
        }

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        EXPECT_EQ(train_status, knowhere::Status::success);

        auto search_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());

        EXPECT_TRUE(search_result.has_value());
        EXPECT_EQ(search_result.value()->GetRows(), query_count);
        EXPECT_EQ(search_result.value()->GetDim(), topk);
    }

    void TestSerialize(const std::string& index_type,
                       const std::string& distance_type,
                       int32_t dimension,
                       int32_t total_count,
                       JsonConfigFn customize_config) const {
        auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);
        auto query_ds_ptr = GenVdpuDataSet(query_count, dimension, query_ds_seed);
        auto vdpu_index = CreateIndex(index_type);
        EXPECT_TRUE(vdpu_index.has_value());

        auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
        if (customize_config) {
            customize_config(conf);
        }

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        EXPECT_EQ(train_status, knowhere::Status::success);

        auto original_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());
        EXPECT_TRUE(original_result.has_value());

        auto original_ids = original_result.value()->GetIds();
        auto original_distances = original_result.value()->GetDistance();

        knowhere::BinarySet binset;
        auto serialize_status = vdpu_index.value().Serialize(binset);
        EXPECT_EQ(serialize_status, knowhere::Status::success);

        vdpu_index = CreateIndex(index_type);
        auto deserialize_status = vdpu_index.value().Deserialize(binset, conf);
        EXPECT_EQ(deserialize_status, knowhere::Status::success);

        auto deserialized_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());
        EXPECT_TRUE(deserialized_result.has_value());

        auto deserialized_ids = deserialized_result.value()->GetIds();
        auto deserialized_distances = deserialized_result.value()->GetDistance();

        for (int i = 0; i < query_count * topk; ++i) {
            EXPECT_EQ(original_ids[i], deserialized_ids[i]);
            EXPECT_FLOAT_EQ(deserialized_distances[i], original_distances[i]);
        }
    }

    void TestGetVectorByIds(const std::string& index_type,
                           const std::string& distance_type,
                           int32_t dimension,
                           int32_t total_count,
                           JsonConfigFn customize_config) const {
        auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

        auto vdpu_index = CreateIndex(index_type);
        EXPECT_TRUE(vdpu_index.has_value());

        auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
        if (customize_config) {
            customize_config(conf);
        }

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        EXPECT_EQ(train_status, knowhere::Status::success);

        constexpr std::array<int64_t, 5> ids = {0, 1, 2, 3, 4};
        auto ids_ds = knowhere::GenIdsDataSet(ids.size(), ids.data());

        auto result = vdpu_index.value().GetVectorByIds(ids_ds);
        EXPECT_TRUE(result.has_value());
        EXPECT_EQ(result.value()->GetRows(), ids.size());
        EXPECT_EQ(result.value()->GetDim(), dimension);
    }

    void TestGetIndexMeta(const std::string& index_type,
                          const std::string& distance_type,
                          int32_t dimension,
                          int32_t total_count,
                          JsonConfigFn customize_config) const {
        auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

        auto vdpu_index = CreateIndex(index_type);
        EXPECT_TRUE(vdpu_index.has_value());

        auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
        if (customize_config) {
            customize_config(conf);
        }

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        EXPECT_EQ(train_status, knowhere::Status::success);

        auto meta_result = vdpu_index.value().GetIndexMeta(conf);
        EXPECT_TRUE(meta_result.has_value());

        auto meta_ds = meta_result.value();

        auto json_info = meta_ds->GetJsonInfo();
        auto json_id_set = meta_ds->GetJsonIdSet();

        EXPECT_FALSE(json_info.empty());
        EXPECT_FALSE(json_id_set.empty());
    }

    void TestRecall(const std::string& index_type,
                    const std::string& distance_type,
                    int32_t dimension,
                    int32_t total_count,
                    float min_recall_threshold,
                    JsonConfigFn customize_config) const {
        auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);
        auto query_ds_ptr = GenVdpuDataSet(query_count, dimension, query_ds_seed);

        auto vdpu_index = CreateIndex(index_type);
        EXPECT_TRUE(vdpu_index.has_value());

        auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
        if (customize_config) {
            customize_config(conf);
        }

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        EXPECT_EQ(train_status, knowhere::Status::success);

        auto vdpu_result = vdpu_index.value().Search(query_ds_ptr, conf, knowhere::BitsetView());
        EXPECT_TRUE(vdpu_result.has_value());

        auto gt_index = CreateGroundTruthIndex(distance_type, dimension, total_count, train_ds_ptr);
        auto gt_conf = CreateBaseConfig("FLAT", distance_type, dimension, total_count);
        auto gt_result = gt_index.value().Search(query_ds_ptr, gt_conf, knowhere::BitsetView());
        EXPECT_TRUE(gt_result.has_value());

        float recall = GetKNNRecall(*gt_result.value(), *vdpu_result.value());
        EXPECT_GE(recall, min_recall_threshold);
    }

    void TestType(const std::string& index_type,
                  const std::string& distance_type,
                  int32_t dimension,
                  int32_t total_count,
                  JsonConfigFn customize_config) const {
        auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

        auto vdpu_index = CreateIndex(index_type);
        EXPECT_TRUE(vdpu_index.has_value());

        auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
        if (customize_config) {
            customize_config(conf);
        }

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        EXPECT_EQ(train_status, knowhere::Status::success);

        EXPECT_EQ(vdpu_index.value().Type(), index_type);
    }

    void TestDim(const std::string& index_type,
                 const std::string& distance_type,
                 int32_t dimension,
                 int32_t total_count,
                 JsonConfigFn customize_config) const {
        auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

        auto vdpu_index = CreateIndex(index_type);
        EXPECT_TRUE(vdpu_index.has_value());

        auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
        if (customize_config) {
            customize_config(conf);
        }

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        EXPECT_EQ(train_status, knowhere::Status::success);

        EXPECT_EQ(vdpu_index.value().Dim(), dimension);
    }

    void TestSize(const std::string& index_type,
                  const std::string& distance_type,
                  int32_t dimension,
                  int32_t total_count,
                  JsonConfigFn customize_config) const {
        auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

        auto vdpu_index = CreateIndex(index_type);
        EXPECT_TRUE(vdpu_index.has_value());

        auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
        if (customize_config) {
            customize_config(conf);
        }

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        EXPECT_EQ(train_status, knowhere::Status::success);

        EXPECT_GT(vdpu_index.value().Size(), 0);
    }

    void TestCount(const std::string& index_type,
                   const std::string& distance_type,
                   int32_t dimension,
                   int32_t total_count,
                   JsonConfigFn customize_config) const {
        auto train_ds_ptr = GenVdpuDataSet(total_count, dimension, train_ds_seed);

        auto vdpu_index = CreateIndex(index_type);
        EXPECT_TRUE(vdpu_index.has_value());

        auto conf = CreateBaseConfig(index_type, distance_type, dimension, total_count);
        if (customize_config) {
            customize_config(conf);
        }

        auto train_status = vdpu_index.value().Build(train_ds_ptr, conf);
        EXPECT_EQ(train_status, knowhere::Status::success);

        EXPECT_EQ(vdpu_index.value().Count(), total_count);
    }
};
