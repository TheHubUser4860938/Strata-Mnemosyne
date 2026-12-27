// Host transfer boundary for the target prefill image. No device ownership.
#pragma once

#include "nc_nano_image.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace strata::nemochonk::nano::image {

enum class Plane { History, Ssm, K, V, Index, Logits };

namespace detail {
template<class Byte, class Visit>
bool walk_payload(Pin pin, size_t rows, std::span<Byte> bytes, Visit&& visit) {
    const auto l = layout(pin, rows);
    if (!l || !bytes.data() || bytes.size() != l->payload_bytes) return false;
    const auto next = [&](Plane plane, uint32_t state, size_t n) {
        if (n > bytes.size() || !visit(plane, state, bytes.first(n))) return false;
        bytes = bytes.subspan(n);
        return true;
    };
    for (uint32_t i = 0; i < gdp_count; ++i)
        if (!next(Plane::History, i, history_bytes) || !next(Plane::Ssm, i, ssm_bytes)) return false;
    for (uint32_t i = 0; i < dsa_count; ++i)
        if (!next(Plane::K, i, l->kv_bytes) || !next(Plane::V, i, l->kv_bytes) ||
            !next(Plane::Index, i, l->index_bytes)) return false;
    return next(Plane::Logits, 0, logits_bytes) && bytes.empty();
}

// Widths can leave every plane unaligned. Test exponent bits directly, even
// for signaling NaNs and builds that assume finite floating-point values.
template<class Word>
bool finite_words(std::span<const uint8_t> data, Word exponent) {
    if (data.size() % sizeof(Word)) return false;
    for (size_t off = 0; off < data.size(); off += sizeof(Word)) {
        Word bits;
        std::memcpy(&bits, data.data() + off, sizeof(bits));
        if ((bits & exponent) == exponent) return false;
    }
    return true;
}

inline bool valid_q8(std::span<const uint8_t> data) {
    // k_kv_cache_append_q8_0 stores half(amax / 127), then 32 signed
    // quants clamped to [-127,127]. Rounding the scale to +0 does not
    // imply zero quants: the kernel quantizes using the original amax.
    if (data.size() % 34) return false;
    for (size_t off = 0; off < data.size(); off += 34) {
        uint16_t scale;
        std::memcpy(&scale, data.data() + off, sizeof(scale));
        if (scale >= 0x7c00u || std::memchr(data.data() + off + 2, 0x80, 32)) return false;
    }
    return true;
}

inline bool valid_plane(Pin pin, Plane plane, std::span<const uint8_t> data) {
    switch (plane) {
        case Plane::K:
        case Plane::V:
            if (pin.kv_row_bytes == 272) return valid_q8(data);
            [[fallthrough]];
        case Plane::History:
        case Plane::Index: return finite_words<uint16_t>(data, 0x7f80u);
        case Plane::Ssm:
        case Plane::Logits: return finite_words<uint32_t>(data, 0x7f800000u);
    }
    return false;
}
} // namespace detail

// copy(plane, zero-based state ordinal, span) borrows only this extent.
// Return true after the entire transfer finishes. Completed extents must
// remain immutable. Return the byte count for encode's writer, or 0 on failure.
template<class Copy>
[[nodiscard]] size_t capture_payload(Pin pin, size_t rows, std::span<uint8_t> dst, Copy&& copy) {
    const auto capture = [&](Plane p, uint32_t i, std::span<uint8_t> part) {
        return copy(p, i, part) && detail::valid_plane(pin, p, part);
    };
    return detail::walk_payload(pin, rows, dst, capture) ? dst.size() : 0;
}

// Use the same pin and row count as decode. Keep the source immutable through
// both passes. No restore callback runs on malformed data. A transfer failure
// can leave partial destination state; the backend must invalidate it.
template<class Copy>
[[nodiscard]] bool restore_payload(Pin pin, size_t rows, std::span<const uint8_t> src, Copy&& copy) {
    const auto validate = [&](Plane p, uint32_t, std::span<const uint8_t> part) {
        return detail::valid_plane(pin, p, part);
    };
    return detail::walk_payload(pin, rows, src, validate) && detail::walk_payload(pin, rows, src, copy);
}

} // namespace strata::nemochonk::nano::image
