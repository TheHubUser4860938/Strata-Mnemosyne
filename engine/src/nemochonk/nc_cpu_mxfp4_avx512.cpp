// engine/src/nemochonk/nc_cpu_mxfp4_avx512.cpp - Isolated AVX-512 TU for MXFP4 CPU dots (Phase 2/3.7).
//
// Compiled ONLY with AVX-512 flags (see CMakeLists per-TU properties); every
// entry point is reached through runtime CPUID dispatch (nc_cpu_mxfp4q8_avx512_ok),
// never called unconditionally. Env STRATA_NC_CPU_AVX512=0 forces the AVX2/scalar
// path for A/B testing. E2M1 magnitudes decode via a register LUT
// (_mm512_permutexvar_epi32 over FP32 bit patterns), sign via xor.
// STRATA_NC_SIGNED_W1=1 (exact) selects the signed-LUT 4-row GEMV for
// MXFP4 W1 at K=768 only (see gemv_4rows_impl); everything else is stock.
#include "nc_cpu_mxfp4.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::nemochonk {

namespace {

bool os_has_zmm_state()
{
    // XCR0 bits: XMM(1) | YMM(2) | opmask(5) | ZMM_Hi256(6) | Hi16_ZMM(7).
    const unsigned long long xcr0 = _xgetbv(0);
    return (xcr0 & 0xE6ull) == 0xE6ull;
}

bool env_allows_avx512()
{
    const char* e = std::getenv("STRATA_NC_CPU_AVX512");
    if (!e) e = std::getenv("STRATA_CPU_AVX512");  // legacy alias
    return !(e && e[0] == '0');
}

// FP32 bit patterns for E2M1 magnitudes {0,.5,1,1.5,2,3,4,6} in lanes 0..7.
// (Byte-LUT decode measured slower on Zen 5 — broadcasts dominated; the
// permutexvar LUT below was the best of the three formulations tried.)
__m512i e2m1_mag_bits()
{
    return _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0,
                            0x40C00000, 0x40800000, 0x40400000, 0x40000000,
                            0x3FC00000, 0x3F800000, 0x3F000000, 0x00000000);
}

// Signed E2M1 by nibble 0..15: {+0,.5,1,1.5,2,3,4,6,-0,-.5,-1,-1.5,-2,-3,-4,-6}.
__m512i e2m1_signed_bits()
{
    return _mm512_set_epi32((int32_t)0xC0C00000u, (int32_t)0xC0800000u,
                            (int32_t)0xC0400000u, (int32_t)0xC0000000u,
                            (int32_t)0xBFC00000u, (int32_t)0xBF800000u,
                            (int32_t)0xBF000000u, (int32_t)0x80000000u,
                            0x40C00000, 0x40800000, 0x40400000, 0x40000000,
                            0x3FC00000, 0x3F800000, 0x3F000000, 0x00000000);
}

// Unpack one 16-byte MXFP4 block (32 nibbles) into two __m512 of FP32 E2M1
// values. Lane j of `lo_ps` is k=2j, lane j of `hi_ps` is k=2j+1.
__attribute__((target("avx512f,avx512bw")))
inline void unpack_block_ps(const uint8_t* __restrict__ packed16, const __m512i& lut,
                            __m512& lo_ps, __m512& hi_ps)
{
    const __m512i bytes = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)packed16));
    const __m512i lo_nib = _mm512_and_si512(bytes, _mm512_set1_epi32(0xF));
    const __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi32(bytes, 4),
                                            _mm512_set1_epi32(0xF));
    __m512i lo_bits = _mm512_permutexvar_epi32(_mm512_and_si512(lo_nib, _mm512_set1_epi32(7)), lut);
    __m512i hi_bits = _mm512_permutexvar_epi32(_mm512_and_si512(hi_nib, _mm512_set1_epi32(7)), lut);
    lo_bits = _mm512_xor_si512(lo_bits, _mm512_slli_epi32(_mm512_and_si512(lo_nib, _mm512_set1_epi32(8)), 28));
    hi_bits = _mm512_xor_si512(hi_bits, _mm512_slli_epi32(_mm512_and_si512(hi_nib, _mm512_set1_epi32(8)), 28));
    lo_ps = _mm512_castsi512_ps(lo_bits);
    hi_ps = _mm512_castsi512_ps(hi_bits);
}

// Signed unpack: full nibble indexes the signed LUT (no &7, no sign xor).
// Hi nibble needs no 0xF mask: zero-extended byte >> 4 is already 0..15.
__attribute__((target("avx512f,avx512bw")))
inline void unpack_block_ps_signed(const uint8_t* __restrict__ packed16, const __m512i& lut,
                                   __m512& lo_ps, __m512& hi_ps)
{
    const __m512i bytes = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)packed16));
    const __m512i lo_nib = _mm512_and_si512(bytes, _mm512_set1_epi32(0xF));
    const __m512i hi_nib = _mm512_srli_epi32(bytes, 4);
    lo_ps = _mm512_castsi512_ps(_mm512_permutexvar_epi32(lo_nib, lut));
    hi_ps = _mm512_castsi512_ps(_mm512_permutexvar_epi32(hi_nib, lut));
}

__attribute__((target("avx512f,avx512bw")))
inline float block_scale_u8(uint8_t e)
{
    // UE8M0: 2^(e-127); e=0 -> 0, e=255 -> inf handled by caller data contract.
    return e == 0 ? 0.f : std::ldexp(1.f, (int)e - 127);
}

} // namespace

bool nc_cpu_mxfp4q8_avx512_ok()
{
    if (!env_allows_avx512()) return false;
    static const bool ok = __builtin_cpu_supports("avx512f") &&
                           __builtin_cpu_supports("avx512bw") &&
                           __builtin_cpu_supports("avx512vl") &&
                           __builtin_cpu_supports("avx512dq") &&
                           os_has_zmm_state();
    return ok;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
float nc_mxfp4_dot_f32_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                   const float* x, int K) noexcept
{
    const int nblk = K / 32;
    const __m512i lut = e2m1_mag_bits();
    const __m512i idx_lo = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16,
                                            14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_hi = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17,
                                            15, 13, 11, 9, 7, 5, 3, 1);
    // Vector accumulator across blocks (single horizontal reduce at the end,
    // like the AVX2 TU) — per-block reduce_add cost 96x per row.
    __m512 tot = _mm512_setzero_ps();
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* pr = packed_row + b * 16;
        if (b + 1 < nblk) _mm_prefetch((const char*)(pr + 16), _MM_HINT_T0);
        __m512 lo_ps, hi_ps;
        unpack_block_ps(pr, lut, lo_ps, hi_ps);
        // x layout: lane j of lo_ps pairs with x-block element 2j, hi_ps with 2j+1.
        // Deinterleave with permutex2var (gather was 6x slower in the Phase 2 test).
        const __m512 x_lo = _mm512_loadu_ps(x + b * 32);       // elements 0..15
        const __m512 x_hi = _mm512_loadu_ps(x + b * 32 + 16);  // elements 16..31
        const __m512 xe = _mm512_permutex2var_ps(x_lo, idx_lo, x_hi);
        const __m512 xo = _mm512_permutex2var_ps(x_lo, idx_hi, x_hi);
        __m512 acc = _mm512_fmadd_ps(lo_ps, xe, _mm512_mul_ps(hi_ps, xo));
        tot = _mm512_fmadd_ps(acc, _mm512_set1_ps(block_scale_u8(scale_row[b])), tot);
    }
    float total = _mm512_reduce_add_ps(tot);
    // Scalar tail (K % 32).
    static constexpr float MAG[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (int i = nblk * 32; i < K; ++i) {
        const int blk = i / 32, j = i % 32;
        const uint32_t nib = (packed_row[blk * 16 + j / 2] >> (4 * (j & 1))) & 0xFu;
        const float w = MAG[nib & 7u] * ((nib & 8u) ? -1.f : 1.f);
        total += block_scale_u8(scale_row[blk]) * w * x[i];
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
float nc_mxfp4q8_dot_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const NcCpuActQ8_1* act, int K) noexcept
{
    const int nblk = K / 32;
    const __m512i lut = e2m1_mag_bits();
    __m512 tot = _mm512_setzero_ps();
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* pr = packed_row + b * 16;
        if (b + 1 < nblk) _mm_prefetch((const char*)(pr + 16), _MM_HINT_T0);
        __m512 lo_ps, hi_ps;
        unpack_block_ps(pr, lut, lo_ps, hi_ps);
        // Q8_1 activations: int8 lanes 0..31; lane j pairs lo=2j, hi=2j+1 (as above).
        const __m512i a_bytes = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)act[b].qs));
        const __m512i a_hi16 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(act[b].qs + 16)));
        const __m512i idx_lo = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16,
                                                14, 12, 10, 8, 6, 4, 2, 0);
        const __m512i idx_hi = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17,
                                                15, 13, 11, 9, 7, 5, 3, 1);
        // Gather signed ints from the 32-wide lane arrays via permutexvar on
        // the combined 2x16 halves: lo lanes are even positions of [a_bytes, a_hi16].
        __m512i ae = _mm512_permutex2var_epi32(a_bytes, idx_lo, a_hi16);
        __m512i ao = _mm512_permutex2var_epi32(a_bytes, idx_hi, a_hi16);
        __m512 acc = _mm512_fmadd_ps(lo_ps, _mm512_cvtepi32_ps(ae),
                                     _mm512_mul_ps(hi_ps, _mm512_cvtepi32_ps(ao)));
        tot = _mm512_fmadd_ps(acc, _mm512_set1_ps(act[b].d * block_scale_u8(scale_row[b])), tot);
    }
    float total = _mm512_reduce_add_ps(tot);
    static constexpr float MAG[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (int i = nblk * 32; i < K; ++i) {
        const int blk = i / 32, j = i % 32;
        const uint32_t nib = (packed_row[blk * 16 + j / 2] >> (4 * (j & 1))) & 0xFu;
        const float w = MAG[nib & 7u] * ((nib & 8u) ? -1.f : 1.f);
        total += act[blk].d * block_scale_u8(scale_row[blk]) * w * (float)act[blk].qs[j];
    }
    return total;
}

// Part B6: 4-row GEMV. One shared x deinterleave per 32-block, four
// independent ZMM accumulators, ONE horizontal reduction per row at the
// end of K (no reduce inside the block loop).
// Signed selects the signed LUT/unpack; KFixed>0 fixes K at compile time
// (the signed dispatch guarantees K==768, so its tail is elided).
template<bool Signed, int KFixed = 0>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
inline void gemv_4rows_impl(const uint8_t* packed_base, size_t packed_stride,
                            const uint8_t* scale_base, size_t scale_stride,
                            const float* x, int K, float out4[4]) noexcept
{
    const int nblk = KFixed > 0 ? KFixed / 32 : K / 32;
    __m512i lut;
    if constexpr (Signed) lut = e2m1_signed_bits(); else lut = e2m1_mag_bits();
    const __m512i idx_lo = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16,
                                            14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_hi = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17,
                                            15, 13, 11, 9, 7, 5, 3, 1);
    __m512 tot0 = _mm512_setzero_ps(), tot1 = _mm512_setzero_ps();
    __m512 tot2 = _mm512_setzero_ps(), tot3 = _mm512_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride,
                   *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base, *s1 = s0 + scale_stride,
                   *s2 = s1 + scale_stride, *s3 = s2 + scale_stride;
    auto scale_ps = [](uint8_t e) -> __m512 {
        // UE8M0 bit trick (e==0 -> 0.0f falls out of the bit pattern).
        const uint32_t bits = (uint32_t)e << 23;
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        return _mm512_set1_ps(f);
    };
    for (int b = 0; b < nblk; ++b) {
        const __m512 x_lo = _mm512_loadu_ps(x + b * 32);
        const __m512 x_hi = _mm512_loadu_ps(x + b * 32 + 16);
        const __m512 xe = _mm512_permutex2var_ps(x_lo, idx_lo, x_hi);
        const __m512 xo = _mm512_permutex2var_ps(x_lo, idx_hi, x_hi);
        auto accum_row = [&](const uint8_t* pr, uint8_t e, __m512& tot) {
            if (e == 0) return;
            __m512 lo_ps, hi_ps;
            if constexpr (Signed) unpack_block_ps_signed(pr + b * 16, lut, lo_ps, hi_ps);
            else unpack_block_ps(pr + b * 16, lut, lo_ps, hi_ps);
            const __m512 acc = _mm512_fmadd_ps(lo_ps, xe, _mm512_mul_ps(hi_ps, xo));
            tot = _mm512_fmadd_ps(acc, scale_ps(e), tot);
        };
        accum_row(p0, s0[b], tot0); accum_row(p1, s1[b], tot1);
        accum_row(p2, s2[b], tot2); accum_row(p3, s3[b], tot3);
        if (b + 1 < nblk) _mm_prefetch((const char*)(p0 + (b + 1) * 16), _MM_HINT_T0);
    }
    out4[0] = _mm512_reduce_add_ps(tot0); out4[1] = _mm512_reduce_add_ps(tot1);
    out4[2] = _mm512_reduce_add_ps(tot2); out4[3] = _mm512_reduce_add_ps(tot3);
    // Scalar tail (K % 32), matching the single-row impl contract.
    if (KFixed == 0 && K != nblk * 32) {
        static constexpr float MAG[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        const uint8_t* rows_p[4] = {p0, p1, p2, p3};
        const uint8_t* rows_s[4] = {s0, s1, s2, s3};
        for (int r = 0; r < 4; ++r) {
            float total = out4[r];
            for (int i = nblk * 32; i < K; ++i) {
                const int blk = i / 32, j = i % 32;
                const uint32_t nib = (rows_p[r][blk * 16 + j / 2] >> (4 * (j & 1))) & 0xFu;
                const float w = MAG[nib & 7u] * ((nib & 8u) ? -1.f : 1.f);
                total += block_scale_u8(rows_s[r][blk]) * w * x[i];
            }
            out4[r] = total;
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t* packed_base, size_t packed_stride,
                                     const uint8_t* scale_base, size_t scale_stride,
                                     const float* x, int K, float out4[4]) noexcept
{
    gemv_4rows_impl<false>(packed_base, packed_stride, scale_base, scale_stride, x, K, out4);
}

// Signed W1 sibling: caller guarantees K == 768 (K argument unused).
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
void nc_mxfp4_gemv_4rows_avx512_signed_impl(const uint8_t* packed_base, size_t packed_stride,
                                            const uint8_t* scale_base, size_t scale_stride,
                                            const float* x, int K, float out4[4]) noexcept
{
    (void)K;
    gemv_4rows_impl<true, 768>(packed_base, packed_stride, scale_base, scale_stride, x, 768, out4);
}

// Part B6: one weight row x cnt activation vectors. Weight unpack ONCE per
// block shared across tokens; per-token deinterleave + FMA into cnt
// independent accumulators (cnt <= 8 by engine contract).
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                        const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept
{
    if (cnt <= 0) return;
    if (cnt > 8) cnt = 8;
    const int nblk = K / 32;
    const __m512i lut = e2m1_mag_bits();
    const __m512i idx_lo = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16,
                                            14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_hi = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17,
                                            15, 13, 11, 9, 7, 5, 3, 1);
    __m512 tot[8];
    for (int m = 0; m < cnt; ++m) tot[m] = _mm512_setzero_ps();
    for (int b = 0; b < nblk; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        __m512 lo_ps, hi_ps;
        unpack_block_ps(packed_row + b * 16, lut, lo_ps, hi_ps);
        const uint32_t sbits = (uint32_t)e << 23;
        float sf;
        std::memcpy(&sf, &sbits, sizeof(sf));
        const __m512 sc = _mm512_set1_ps(sf);
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + b * 32;
            const __m512 x_lo = _mm512_loadu_ps(xb);
            const __m512 x_hi = _mm512_loadu_ps(xb + 16);
            const __m512 xe = _mm512_permutex2var_ps(x_lo, idx_lo, x_hi);
            const __m512 xo = _mm512_permutex2var_ps(x_lo, idx_hi, x_hi);
            const __m512 acc = _mm512_fmadd_ps(lo_ps, xe, _mm512_mul_ps(hi_ps, xo));
            tot[m] = _mm512_fmadd_ps(acc, sc, tot[m]);
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = _mm512_reduce_add_ps(tot[m]);
    if (K != nblk * 32) {
        static constexpr float MAG[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        for (int m = 0; m < cnt; ++m) {
            float total = out_m[m];
            for (int i = nblk * 32; i < K; ++i) {
                const int blk = i / 32, j = i % 32;
                const uint32_t nib = (packed_row[blk * 16 + j / 2] >> (4 * (j & 1))) & 0xFu;
                const float w = MAG[nib & 7u] * ((nib & 8u) ? -1.f : 1.f);
                total += block_scale_u8(scale_row[blk]) * w * x_ptrs[m][i];
            }
            out_m[m] = total;
        }
    }
}

} // namespace strata::nemochonk
