#include "ncx_heat.hpp"

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define NCX_HEAT_X86 1
#endif

namespace ncx::heat {

#ifdef NCX_HEAT_X86
bool avx512_available() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512vl");
}

__attribute__((target("avx2,avx512f,avx512vl")))
void scan_avx512(const View& v, uint32_t need, Batch& out) {
    const __m256i cap = _mm256_set1_epi32(static_cast<int>(need));
    const __m512i gen = _mm512_set1_epi64(static_cast<long long>(v.generation));
    int s = 0;
    for (; v.n - s >= 8; s += 8) {
        __mmask8 eligible = _mm256_cmpeq_epi32_mask(_mm256_loadu_epi32(v.cap + s), cap);
        if (!eligible) continue;
        const __m256i prot = _mm256_cvtepu8_epi32(_mm_loadu_si64(v.protect + s));
        eligible &= _mm256_cmpeq_epi32_mask(prot, _mm256_setzero_si256());
        eligible &= _mm512_cmpneq_epi64_mask(_mm512_loadu_si512(v.promo + s), gen);
        if (!eligible) continue;

        // Never gather scores[-1] for free slots, but keep them in the comparison.
        const __m256i ids = _mm256_loadu_epi32(v.expert + s);
        const __mmask8 occupied = _mm256_mask_cmp_epi32_mask(
            eligible, ids, _mm256_setzero_si256(), _MM_CMPINT_NLT);
        const __m512d scores = _mm512_mask_i32gather_pd(
            _mm512_set1_pd(-1.0), occupied, ids, v.scores, 8);
        unsigned hits = _mm512_mask_cmp_pd_mask(
            eligible, scores, _mm512_set1_pd(out.threshold()), _CMP_LE_OQ);
        if (!hits) continue;

        // Equal scores still compete on the full 64-bit LRU timestamp and slot.
        alignas(64) double values[8];
        _mm512_store_pd(values, scores);
        for (; hits; hits &= hits - 1) {
            const int lane = __builtin_ctz(hits);
            out.offer(s + lane, values[lane], v.last[s + lane]);
        }
    }
    for (; s < v.n; ++s) out.visit(v, need, s);
}
#else
bool avx512_available() { return false; }

void scan_avx512(const View& v, uint32_t need, Batch& out) {
    for (int s = 0; s < v.n; ++s) out.visit(v, need, s);
}
#endif

} // namespace ncx::heat
