// Native host conversions. The optional qscale matrix supplies one float
// per 32 BF16 values; a nonpositive scale zeros the entire block.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::nemochonk {

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

// Caller has checked the weight extent and the N x (K/32) scale matrix.
inline void host_apply_qscale(int N, int K, uint16_t* w_bf16, const std::vector<float>& scales) {
    const int blocks_per_row = K / 32;
    for (int r = 0; r < N; ++r) {
        const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
        uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
        for (int blk = 0; blk < blocks_per_row; ++blk) {
            const float s = rs[blk];
            if (s <= 0.0f) {
                std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                continue;
            }
            const float inv_s = 1.0f / s;
            for (int j = 0; j < 32; ++j) {
                float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
            }
        }
    }
}

}  // namespace strata::nemochonk
