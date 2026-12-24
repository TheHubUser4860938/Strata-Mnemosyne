#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::nemochonk::k23 {

inline bool enabled(const char* value) {
    return value && value[0] == '1' && value[1] == '\0';
}

inline bool aligned(const void* scores, const void* out, const void* work) {
    return scores && out && work &&
           ((uintptr_t(scores) | uintptr_t(out) | uintptr_t(work)) & 15) == 0;
}

// One histogram, a rank pair, two masks per 32 keys and a count per CTA.
constexpr size_t scratch_words(int stride, int rows) {
    const size_t words = (size_t(stride) + 31) / 32;
    return size_t(rows) * (2048 + 2 + 2 * words + (words + 255) / 256);
}

// The engine's score tile ends at stride, not at the request's max_ctx.
constexpr bool fits(int stride, int rows, int topk, size_t score_floats, size_t work_words) {
    return stride > 524288 && stride <= 1048576 && topk == 2048 &&
           rows >= 32 && rows <= 256 && size_t(rows) * stride <= score_floats &&
           scratch_words(stride, rows) <= work_words;
}

}  // namespace strata::nemochonk::k23
