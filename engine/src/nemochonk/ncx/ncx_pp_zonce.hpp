#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ncx {

// k_zq<false> keeps the same pitches as the two-plane kernel.
constexpr int z_once_chunks = 8, z_once_q_stride = 3072, z_once_scale_stride = 16;

template<class Chunk>
bool z_once_fits(const std::vector<Chunk>& chunks, int total, int capacity, int chunk_cap,
                 const void* saved, const void* live, size_t available_bytes) {
    if (chunks.size() < 2 || chunks.size() > z_once_chunks || chunk_cap != 4096 ||
        capacity <= chunk_cap || capacity > 32768 || total <= 0 || total > capacity) return false;
    int end = 0;
    for (const auto& ch : chunks) {
        if (ch.off != end || ch.len <= 0 || ch.len > chunk_cap || ch.len > total - end) return false;
        end += ch.len;
    }
    if (end != total) return false;

    // Multi-chunk prefill has a separate live wide stream. Never borrow the
    // single-chunk alias, or a partial view into live rows.
    const size_t need = size_t(total) * (z_once_q_stride + z_once_scale_stride * sizeof(float));
    const size_t live_bytes = size_t(capacity) * 3 * 3072 * sizeof(float);
    const auto a = reinterpret_cast<uintptr_t>(saved), b = reinterpret_cast<uintptr_t>(live);
    if (!a || !b || ((a | b) & 15) || need > available_bytes ||
        a > UINTPTR_MAX - need || b > UINTPTR_MAX - live_bytes) return false;
    return a + need <= b || b + live_bytes <= a;
}

} // namespace ncx
