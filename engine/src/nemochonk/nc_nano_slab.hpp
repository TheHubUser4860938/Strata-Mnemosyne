// Device-ready byte order, not a new encoding. Both planar and interleaved
// sides retain all source bytes, including any declared end padding.
#pragma once

#include "nc_nano_target.hpp"

namespace strata::nemochonk::nano {

struct SlabInfo {
    WeightCodec w1, w2;
    uint16_t flags;  // effective transforms for this pair
    uint32_t w2off, bytes;
};

struct ExpertSlab {
    SlabInfo info;
    std::vector<uint8_t> data;
};

inline std::optional<SlabInfo> slab_info(const ExpertView& x) {
    if (x.raw_flags > 3 || !binding::expert_side(x.w1,intermediate,latent) ||
        !binding::expert_side(x.w2,latent,intermediate)) return std::nullopt;
    // Independent sides may come from separate files or in either order.
    // Valid spans cannot overflow on end calculation.
    for (const auto* a : {&x.w1.values,&x.w1.scales,&x.w1.tail}) {
        for (const auto* b : {&x.w2.values,&x.w2.scales,&x.w2.tail}) {
            if (a->source && a->source == b->source &&
                a->offset < b->offset + b->bytes && b->offset < a->offset + a->bytes)
                return std::nullopt;
        }
    }
    // Only the destination has alignment requirements. The matrix shape
    // fixes the value and scale lengths; bound padding before adding it.
    const auto size = [](const TensorView& t) -> uint32_t {
        if (t.tail.bytes >= 16384) return 0;
        const uint64_t n = t.values.bytes + t.scales.bytes + t.tail.bytes;
        if (n % 16 || n > UINT32_MAX/2) return 0;
        return uint32_t(n);
    };
    const uint32_t first = size(x.w1), second = size(x.w2);
    if (!first || !second) return std::nullopt;
    return SlabInfo{x.w1.codec,x.w2.codec,x.effective_flags(),first,first+second};
}

inline std::optional<ExpertSlab> prepare_expert(const ExpertView& x) {
    auto info = slab_info(x);
    if (!info) return std::nullopt;
    ExpertSlab slab{*info,std::vector<uint8_t>(info->bytes)};
    size_t pos = 0;
    for (const auto* t : {&x.w1,&x.w2}) {
        for (const auto* span : {&t->values,&t->scales,&t->tail}) {
            if (span->absent()) continue;
            if (!span->read(slab.data.data()+pos,span->bytes)) return std::nullopt;
            pos += span->bytes;
        }
    }
    return slab;
}

}  // namespace strata::nemochonk::nano
