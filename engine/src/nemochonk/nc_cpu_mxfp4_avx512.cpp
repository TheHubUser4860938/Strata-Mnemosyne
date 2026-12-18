// engine/src/nemochonk/nc_cpu_mxfp4_avx512.cpp - Isolated AVX-512 TU for MXFP4 CPU dots (Phase 2/3.7).
//
// Compiled ONLY with AVX-512 flags (see CMakeLists per-TU properties); every
// entry point is reached through runtime CPUID dispatch (nc_cpu_mxfp4q8_avx512_ok),
// never called unconditionally. Env STRATA_CPU_AVX512=0 forces the AVX2/scalar
// path for A/B testing. E2M1 magnitudes decode via a register LUT
// (_mm512_permutexvar_epi32 over FP32 bit patterns), sign via xor.
#include "nc_cpu_mxfp4.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>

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
    const char* e = std::getenv("STRATA_CPU_AVX512");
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

} // namespace strata::nemochonk
