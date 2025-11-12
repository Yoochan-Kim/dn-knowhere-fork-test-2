#include <vector>
#include <algorithm> 
#include "common/metric.h"
#include "knowhere/log.h"
#include "knowhere/expected.h"

namespace knowhere {
    inline expected<faiss::MetricType> check_vdpu_metric(const std::string& metric_type) {
        static const std::unordered_map<std::string, faiss::MetricType> vdpu_metrics = {
            {metric::L2, faiss::MetricType::METRIC_L2},
            {metric::IP, faiss::MetricType::METRIC_INNER_PRODUCT},
            {metric::COSINE, faiss::MetricType::METRIC_INNER_PRODUCT}
        };

        auto it = vdpu_metrics.find(metric_type);
        if (it == vdpu_metrics.end()) {
            LOG_KNOWHERE_ERROR_ << "VDPU index currently only supports L2, IP and COSINE.";
            return expected<faiss::MetricType>::Err(Status::invalid_metric_type,
                                                    "unsupported metric type for VDPU: " + metric_type);
        }

        return it->second;
    }
}