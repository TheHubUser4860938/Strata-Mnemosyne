#pragma once

#include "nc_model_plan.hpp"
#include "third_party/zstd-dec/common/xxhash.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <vector>

namespace strata::nemochonk::nano {

// Local integrity fingerprint, not authentication. The caller owns a validated,
// immutable plan and its backing for the entire scan.
inline std::optional<uint64_t> model_identity(const ModelPlan& plan) try {
    std::unique_ptr<XXH64_state_t, decltype(&XXH64_freeState)> state(XXH64_createState(), XXH64_freeState);
    if (!state || XXH64_reset(state.get(), 1) != XXH_OK) return std::nullopt;
    const auto update = [&](const void* data, size_t n) {
        return XXH64_update(state.get(), data, n) == XXH_OK;
    };
    // Fixed-width canonical integers; every variable-length field starts with
    // its count, including absent planes. Never hash native structs or offsets.
    const auto word = [&](uint64_t value) {
        XXH64_canonical_t encoded;
        XXH64_canonicalFromHash(&encoded, value);
        return update(encoded.digest, sizeof(encoded.digest));
    };
    const auto integers = [&](const auto& seq) {
        if (!word(seq.size())) return false;
        for (auto v : seq) if (!word(uint64_t(v))) return false;
        return true;
    };
    uint8_t scratch[64 * 1024];
    const auto tensor = [&](const TensorView& t) {
        if (!t.valid() || !word(uint8_t(t.codec)) || !word(t.fwht128) || !integers(t.shape))
            return false;
        for (const auto* span : {&t.values, &t.scales, &t.tail}) {
            if (!word(span->bytes)) return false;
            const auto* mapped = span->ptr();
            for (uint64_t pos = 0; pos < span->bytes;) {
                const auto n = size_t(std::min<uint64_t>(span->bytes - pos, sizeof(scratch)));
                if (!mapped && !span->slice(pos, n).read(scratch, n)) return false;
                if (!update(mapped ? mapped + pos : scratch, n)) return false;
                pos += n;
            }
        }
        return true;
    };

    if (!integers(plan.layer_ids) || !integers(plan.moe_ids) ||
        !word(uint64_t(plan.experts_per_layer)) || !word(plan.tensors.size())) return std::nullopt;
    using Entry = decltype(plan.tensors)::value_type;
    std::vector<const Entry*> ordered;
    ordered.reserve(plan.tensors.size());
    for (const auto& entry : plan.tensors) ordered.push_back(&entry);
    std::sort(ordered.begin(), ordered.end(), [](const Entry* a, const Entry* b) {
        return a->first < b->first;
    });
    for (const auto* entry : ordered) {
        const auto& name = entry->first;
        if (!word(name.size()) || !update(name.data(), name.size()) || !tensor(entry->second))
            return std::nullopt;
    }
    if (!word(plan.experts.size())) return std::nullopt;
    for (const auto& x : plan.experts) {
        if (!word(x.raw_flags) || !word(x.effective_flags()) || !tensor(x.w1) || !tensor(x.w2))
            return std::nullopt;
    }
    if (!word(plan.routing_prior.size())) return std::nullopt;
    for (const float& prior : plan.routing_prior) {
        uint32_t bits;
        static_assert(sizeof(bits) == sizeof(prior));
        std::memcpy(&bits, &prior, sizeof(bits));
        if (!word(bits)) return std::nullopt;
    }
    return XXH64_digest(state.get());
} catch (const std::exception&) {
    return std::nullopt;
}

} // namespace strata::nemochonk::nano
