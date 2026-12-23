// Four native MXFP4 W1 rows sharing one 768-element activation vector.
// Only called from the baseline dispatch after CPU and OS checks.
#include <immintrin.h>
#include <bit>
#include <cstdint>

namespace strata::nemochonk {

void nc_signed_w1_768(const uint8_t* packed, const uint8_t* scales,
                      const float* x, float* out) noexcept {
    constexpr int blocks = 768 / 32;
    const auto lut = _mm512_setr_ps(0, .5f, 1, 1.5f, 2, 3, 4, 6,
                                    -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6);
    const auto even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const auto odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
    __m512 sums[4] = {};
    for (int b = 0; b < blocks; ++b) {
        const auto x0 = _mm512_loadu_ps(x + 32 * b);
        const auto x1 = _mm512_loadu_ps(x + 32 * b + 16);
        const auto xe = _mm512_permutex2var_ps(x0, even, x1);
        const auto xo = _mm512_permutex2var_ps(x0, odd, x1);
        for (int r = 0; r < 4; ++r) {
            const int block = r * blocks + b;
            const uint8_t e = scales[block];
            if (!e) continue;
            const auto bytes = _mm512_cvtepu8_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + block * 16)));
            // permutexvar uses the low four bits of each lane as the index.
            const auto lo = _mm512_permutexvar_ps(bytes, lut);
            const auto hi = _mm512_permutexvar_ps(_mm512_srli_epi32(bytes, 4), lut);
            const auto pair = _mm512_fmadd_ps(lo, xe, _mm512_mul_ps(hi, xo));
            const auto scale = _mm512_set1_ps(std::bit_cast<float>(uint32_t(e) << 23));
            sums[r] = _mm512_fmadd_ps(pair, scale, sums[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = _mm512_reduce_add_ps(sums[r]);
}

}  // namespace strata::nemochonk
