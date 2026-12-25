#pragma once

#include "nc_gguf.hpp"
#include "nc_weight_view.hpp"

namespace strata::nemochonk::gguf_plan {

// Source formats only. In particular type 39 is not the planar runtime layout.
inline WeightCodec codec(NcQuantType type) {
    switch (type) {
        case NcQuantType::BF16:      return WeightCodec::BF16;
        case NcQuantType::F16:       return WeightCodec::F16;
        case NcQuantType::F32:       return WeightCodec::F32;
        case NcQuantType::MXFP4_BLK: return WeightCodec::MXFP4_BLK;
        case NcQuantType::Q4_0:      return WeightCodec::Q4_0;
        case NcQuantType::Q4_1:      return WeightCodec::Q4_1;
        case NcQuantType::Q5_0:      return WeightCodec::Q5_0;
        case NcQuantType::Q5_1:      return WeightCodec::Q5_1;
        case NcQuantType::Q8_0:      return WeightCodec::Q8_0;
        case NcQuantType::Q2_K:      return WeightCodec::Q2_K;
        case NcQuantType::Q3_K:      return WeightCodec::Q3_K;
        case NcQuantType::Q4_K:      return WeightCodec::Q4_K;
        case NcQuantType::Q5_K:      return WeightCodec::Q5_K;
        case NcQuantType::Q6_K:      return WeightCodec::Q6_K;
        default:                     return WeightCodec::Unknown;
    }
}

}  // namespace strata::nemochonk::gguf_plan
