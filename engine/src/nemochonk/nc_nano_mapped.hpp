#pragma once

#include "nc_nano_slab.hpp"
#include <cstdint>
#include <optional>

namespace strata::nemochonk::nano {

// Borrow the exact prepare_expert byte order for a synchronous host upload.
// The returned span pins the source; only the destination needs device alignment.
inline std::optional<WeightSpan> mapped_expert(const ExpertView& x) {
    const auto info = slab_info(x);
    if (!info) return std::nullopt;

    const auto& first = x.w1.values;
    const auto& source = first.source;
    if (!source.use_count()) return std::nullopt; // non-owning shared_ptr alias
    const auto* base = source->base();
    if (!base) return std::nullopt;

    uint64_t end = first.offset;
    for (const auto* part : {&x.w1.values, &x.w1.scales, &x.w1.tail,
                             &x.w2.values, &x.w2.scales, &x.w2.tail}) {
        if (part->absent()) continue;
        if (part->offset != end || part->source != source ||
            part->source.owner_before(source) || source.owner_before(part->source))
            return std::nullopt;
        // slab_info validated each present span against the stable source extent.
        end = part->offset + part->bytes;
    }
    // Check the one-past address before any call to WeightSpan::ptr().
    if (end - first.offset != info->bytes || end > SIZE_MAX ||
        end > UINTPTR_MAX - reinterpret_cast<uintptr_t>(base)) return std::nullopt;
    return WeightSpan{source, first.offset, info->bytes};
}

} // namespace strata::nemochonk::nano
