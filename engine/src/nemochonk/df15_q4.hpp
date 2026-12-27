#pragma once
// df15_q4.hpp - packed signed 4-bit (group 64, one fp32 scale per group)
// format and CPU quantization baseline for DF15 selective Q4 in NcDFlash2.
//
// This header has no CUDA dependency so test_df15_q4_quant.cpp can compile
// and run it with a host compiler. The production quantizer at load time is
// the device mirror k_df2_quant_q4_g64_opt in nc_dflash2.cuh, which
// implements exactly the search below (same candidate factors, same order,
// same tie rule); this CPU baseline is the executable specification the
// tests pin and the CUDA fixture compares the device kernel against.
// Quantization happens only at load; inference never copies to the host.
//
// Format (per group of 64 weights, one fp32 scale):
//   codes are symmetric signed integers in [-7, 7] (quantizer range);
//   nibble = code & 0xF (two's-complement low 4 bits: -7..-1 -> 9..15,
//   0..7 -> 0..7). Nibble 8 decodes to -8 and is supported by the decoder
//   but never emitted by either quantizer.
//   Packed byte i holds elements 2i (low nibble) and 2i+1 (high nibble).
//   Dequantized value = code * scale. One group = 32 packed bytes.
//
// Scale search (finite, bounded, per group, at load):
//   absmax baseline scale0 = amax / 7 is always candidate #1.
//   Coarse grid: factors 0.95, 0.90, ..., 0.50 of scale0 (10 candidates).
//   Refinement: 2 rounds, each capturing the incumbent best factor as a
//   fixed center at round start and trying center +/- step (step starts
//   at 0.025, halved each round), with the factor clamped to
//   [0.50, 1.00] (4 candidates). Capturing the center per round means a
//   winning minus candidate does not shift the plus candidate to
//   re-try the old center.
//   Total evaluations: exactly 15 for a nonzero group (1 counted baseline
//   evaluation for an all-zero group). A candidate replaces the incumbent
//   only on a strictly smaller reconstruction SSE, so ties and the first
//   candidate keep the larger scale, and the chosen SSE is never worse
//   than the absmax baseline on the CPU baseline (double SSE accumulation).
//   Shrinking the scale trades clipping of the largest element(s) for a
//   finer step on the rest of the group; the SSE decides per group.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::nemochonk::df15_q4 {

inline constexpr int kGroupSize = 64;
inline constexpr int kCodeMin = -7; // emitted symmetric range
inline constexpr int kCodeMax = 7;
inline constexpr float kMinFactor = 0.50f;
inline constexpr float kCoarseStep = 0.05f;
inline constexpr int kCoarseSteps = 10; // factors 0.95 .. 0.50
inline constexpr float kRefineStep0 = 0.025f;
inline constexpr int kRefineRounds = 2; // 2 candidates per round
inline constexpr int kMaxEvals = 1 + kCoarseSteps + 2 * kRefineRounds; // 15

inline size_t packed_bytes(size_t n_elems) { return n_elems / 2; }
inline size_t scale_count(size_t n_elems) { return n_elems / (size_t)kGroupSize; }

// The optional .df15_q4_g64 U8 vector contains all codes followed by
// little-endian float scales. Never trust file lengths as GPU dimensions.
inline bool valid_payload(const uint8_t* bytes, size_t size, size_t n) {
    if (!bytes || !n || n % kGroupSize || size != packed_bytes(n) + scale_count(n) * sizeof(float))
        return false;
    for (size_t i = 0; i < scale_count(n); ++i) {
        float scale;
        std::memcpy(&scale, bytes + packed_bytes(n) + i * sizeof(float), sizeof(float));
        if (!std::isfinite(scale) || scale < 0) return false;
    }
    return true;
}

// ---- pack / unpack ---------------------------------------------------------
// Precondition for encode/pack: code in [-8, 7] (decodable range). The mask
// keeps the low 4 bits regardless; callers pass quantizer codes in [-7, 7].
inline uint8_t encode_code(int code) { return (uint8_t)(code & 0xF); }
inline int decode_nibble(uint8_t nibble) {
    const int n = (int)(nibble & 0xFu);
    return n >= 8 ? n - 16 : n; // 8 -> -8, 9..15 -> -7..-1
}
inline uint8_t pack_byte(int even_code, int odd_code) {
    return (uint8_t)(encode_code(even_code) | (uint8_t)(encode_code(odd_code) << 4));
}
inline void unpack_byte(uint8_t byte, int& even_code, int& odd_code) {
    even_code = decode_nibble(byte);
    odd_code = decode_nibble((uint8_t)(byte >> 4));
}
inline int unpack_code(const uint8_t* packed, size_t elem_index) {
    const uint8_t byte = packed[elem_index >> 1];
    return decode_nibble((uint8_t)((elem_index & 1u) ? (byte >> 4) : byte));
}

// ---- per-group evaluation ---------------------------------------------------
// Quantizes w[64] at a fixed scale (round-to-nearest via nearbyint on the
// float product w*inv, matching __float2int_rn in the device kernel),
// clamps to [-7, 7], optionally writes the codes, and returns the SSE
// accumulated in double. Scale 0 means all codes 0.
inline double eval_group_scale(const float w[64], float scale, int codes_out[64]) {
    double sse = 0.0;
    if (!(scale > 0.0f)) {
        for (int i = 0; i < 64; ++i) {
            if (codes_out) codes_out[i] = 0;
            const double d = (double)w[i];
            sse += d * d;
        }
        return sse;
    }
    const float inv = 1.0f / scale;
    for (int i = 0; i < 64; ++i) {
        int q = (int)std::nearbyint((double)(w[i] * inv));
        q = q < kCodeMin ? kCodeMin : (q > kCodeMax ? kCodeMax : q);
        if (codes_out) codes_out[i] = q;
        const double d = (double)w[i] - (double)q * (double)scale;
        sse += d * d;
    }
    return sse;
}

inline void pack_codes(const int codes[64], uint8_t packed[32]) {
    for (int i = 0; i < 32; ++i) packed[i] = pack_byte(codes[2 * i], codes[2 * i + 1]);
}

inline bool group_finite_amax(const float w[64], float& amax_out) {
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) {
        if (!std::isfinite(w[i])) return false;
        amax = std::fmax(amax, std::fabs(w[i]));
    }
    amax_out = amax;
    return true;
}

// Absmax baseline for one group of 64: scale = amax/7, codes in [-7, 7].
// Returns false on null output or any non-finite input (fail closed).
inline bool quantize_group_absmax(const float w[64], uint8_t packed[32],
                                  float* scale_out, double* sse_out) {
    if (!w || !packed || !scale_out) return false;
    float amax = 0.0f;
    if (!group_finite_amax(w, amax)) return false;
    if (!(amax > 0.0f)) {
        *scale_out = 0.0f;
        for (int i = 0; i < 32; ++i) packed[i] = 0;
        if (sse_out) *sse_out = 0.0;
        return true;
    }
    const float scale = amax / 7.0f;
    int codes[64];
    const double sse = eval_group_scale(w, scale, codes);
    pack_codes(codes, packed);
    *scale_out = scale;
    if (sse_out) *sse_out = sse;
    return true;
}

// Optimized scale search for one group of 64 (see header comment). The
// absmax baseline is evaluated first; strict improvement is required to
// replace it, so the result is never worse than quantize_group_absmax.
// evals_out (when given) receives the number of candidate evaluations:
// exactly kMaxEvals for a nonzero group, 1 for an all-zero group.
// Returns false on null output or any non-finite input (fail closed).
inline bool quantize_group_opt(const float w[64], uint8_t packed[32],
                               float* scale_out, double* sse_out,
                               int* evals_out) {
    if (!w || !packed || !scale_out) return false;
    float amax = 0.0f;
    if (!group_finite_amax(w, amax)) return false;
    if (!(amax > 0.0f)) {
        *scale_out = 0.0f;
        for (int i = 0; i < 32; ++i) packed[i] = 0;
        if (sse_out) *sse_out = 0.0;
        if (evals_out) *evals_out = 1;
        return true;
    }
    const float scale0 = amax / 7.0f;
    int evals = 0;
    float best_factor = 1.0f;
    float best_scale = scale0;
    int best_codes[64];
    double best_sse = eval_group_scale(w, scale0, best_codes);
    ++evals;
    auto try_factor = [&](float factor) {
        if (factor < kMinFactor) factor = kMinFactor;
        if (factor > 1.0f) factor = 1.0f;
        const float scale = scale0 * factor;
        int codes[64];
        const double sse = eval_group_scale(w, scale, codes);
        ++evals;
        if (sse < best_sse) {
            best_sse = sse;
            best_factor = factor;
            best_scale = scale;
            for (int i = 0; i < 64; ++i) best_codes[i] = codes[i];
        }
    };
    for (int j = 1; j <= kCoarseSteps; ++j)
        try_factor(1.0f - kCoarseStep * (float)j);
    float step = kRefineStep0;
    for (int round = 0; round < kRefineRounds; ++round) {
        const float center = best_factor; // fixed for this round's +/- pair
        try_factor(center - step);
        try_factor(center + step);
        step *= 0.5f;
    }
    pack_codes(best_codes, packed);
    *scale_out = best_scale;
    if (sse_out) *sse_out = best_sse;
    if (evals_out) *evals_out = evals;
    return true;
}

inline void dequantize_group(const uint8_t packed[32], float scale, float out[64]) {
    if (!packed || !out) return;
    for (int i = 0; i < 64; ++i) out[i] = (float)unpack_code(packed, (size_t)i) * scale;
}

// ---- whole-tensor baseline ---------------------------------------------------
// n must be a positive multiple of 64 (groups never straddle rows when
// K % 64 == 0, and the loader further requires K % 512 for the fused GEMM).
// packed holds n/2 bytes, scales holds n/64 floats. Returns false on bad
// sizes, null pointers, or any non-finite input (fail closed).
inline bool quantize_tensor_impl(const float* w, size_t n, uint8_t* packed,
                                 float* scales, double* sse_out, bool optimize) {
    if (!w || !packed || !scales || n == 0 || (n % (size_t)kGroupSize) != 0) return false;
    double total = 0.0;
    const size_t ng = n / (size_t)kGroupSize;
    for (size_t g = 0; g < ng; ++g) {
        double sse = 0.0;
        const bool ok = optimize
            ? quantize_group_opt(w + g * (size_t)kGroupSize, packed + g * 32,
                                 &scales[g], &sse, nullptr)
            : quantize_group_absmax(w + g * (size_t)kGroupSize, packed + g * 32,
                                    &scales[g], &sse);
        if (!ok) return false;
        total += sse;
    }
    if (sse_out) *sse_out = total;
    return true;
}

inline bool quantize_tensor_opt(const float* w, size_t n, uint8_t* packed,
                                float* scales, double* sse_out) {
    return quantize_tensor_impl(w, n, packed, scales, sse_out, true);
}
inline bool quantize_tensor_absmax(const float* w, size_t n, uint8_t* packed,
                                   float* scales, double* sse_out) {
    return quantize_tensor_impl(w, n, packed, scales, sse_out, false);
}

inline void dequantize_tensor(const uint8_t* packed, const float* scales,
                              size_t n, float* out) {
    if (!packed || !scales || !out) return;
    for (size_t i = 0; i < n; ++i)
        out[i] = (float)unpack_code(packed, i) * scales[i >> 6];
}

} // namespace strata::nemochonk::df15_q4
