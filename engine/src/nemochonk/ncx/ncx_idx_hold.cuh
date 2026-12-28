// Ada prefill: keep one 64-query panel live across four consecutive K tiles.
#pragma once

#if defined(__linux__) && defined(__NVCC__) && defined(__CUDA_ARCH_LIST__)
namespace ncx::dsapp {

enum HoldPass { Dense, Pilot, Bitmap, Replay, StripeBitmap };
constexpr int stripe_tiles = 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template<bool Sample, bool Long>
__device__ __forceinline__ void hold_keys(__nv_bfloat16* plane, const __nv_bfloat16* keys, int start, int end, int pos) {
    const int x = (threadIdx.x & 15) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = (threadIdx.x >> 4) + 8*i;
        const uint32_t dst = (uint32_t)__cvta_generic_to_shared(plane + row*136 + x);
        int id = min(start + row, end - 1);
        if constexpr (Sample) {
            const uint32_t salt = id * 0x9e3779b9u + pos * 0x85ebca6bu;
            id = SieveLayout<Long>::step*id + (salt >> SieveLayout<Long>::shift);
        }
        const auto* src = keys + id*128 + x;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(start + row < end ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif

template<bool LegacyFtz, HoldPass Mode, bool Long = false>
__global__ void __launch_bounds__(128, 2) k_dsa_indexer_scores_hold(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ keys, float* __restrict__ scores, int pos, int T, float scale,
    const uint32_t* __restrict__ scratch, uint32_t* __restrict__ masks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr HoldPass Pass = Mode == StripeBitmap ? Bitmap : Mode;
    const int tile = Mode == StripeBitmap ? blockIdx.z * stripe_tiles + blockIdx.x : blockIdx.x;
    const int start = tile * 256, t0 = blockIdx.y * 64;
    const int end = Pass == Pilot ? pos/SieveLayout<Long>::step : pos + min(T, t0 + 64);
    if (start >= end) return;
    if constexpr (Pass == Replay) {
        // The previous collector is complete. One bad row needs a dense panel.
        const int row = t0 + threadIdx.x;
        const bool bad = threadIdx.x < 64 && row < T &&
                         !SieveLayout<Long>::accepts(scratch[row*SIEVE_WORDS + 2]);
        if (!__syncthreads_or(bad)) return;
    }
    __shared__ __align__(16) __nv_bfloat16 buf[2][64*136];
    hold_keys<Pass == Pilot, Long>(buf[0], keys, start, end, pos);

    const int warp = threadIdx.x / 32, r = (threadIdx.x % 32) / 4, c = threadIdx.x % 4;
    const int t = t0 + warp * 16 + r;
    uint32_t cut[2] = {}, last[2] = {};
    if constexpr (Pass == Bitmap) {
        #pragma unroll
        for (int y = 0; y < 2; ++y) {
            const int row = t + 8*y;
            if (row < T) {
                cut[y] = scratch[row*SIEVE_WORDS];
                last[y] = scratch[row*SIEVE_WORDS + 1];
            }
        }
    }
    uint32_t a[4][8][4];
    float weight[4][2];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int y = 0; y < 2; ++y) {
            const int row = t + 8*y;
            float v = row < T ? __bfloat162float(__ldg(w + row*4 + h)) : 0.0f;
            if constexpr (LegacyFtz)
                asm("mul.rn.ftz.f32 %0, %0, %1;" : "+f"(v) : "f"(scale));
            else
                v *= scale;
            weight[h][y] = v;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int off = (row*4 + h)*64 + k*8 + c;
                a[h][k][y]   = row < T ? __ldg(reinterpret_cast<const uint32_t*>(q) + off)     : 0;
                a[h][k][y+2] = row < T ? __ldg(reinterpret_cast<const uint32_t*>(q) + off + 4) : 0;
            }
        }
    }

    #pragma unroll 1
    for (int j = start; j < min(start + 256, end); j += 64) {
        const int plane = (j >> 6) & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        // Publish this tile and retire all reads of the other plane before reuse.
        __syncthreads();
        if (j + 64 < min(start + 256, end)) hold_keys<Pass == Pilot, Long>(buf[plane ^ 1], keys, j + 64, end, pos);
        if (t0 + warp*16 >= T) continue;  // inactive warps still copy and synchronize

        uint32_t flags = 0;
        #pragma unroll 1
        for (int strip = 0; strip < 64; strip += 16) {
            if constexpr (Pass == Bitmap) flags <<= 2;
            // Reuse each B fragment across the four heads. The K16 steps
            // of every dot and the four weighted FP32 adds stay in order.
            float dot[4][2][4] = {};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const auto* b = buf[plane] + (strip + 8*n + r)*136 + k*16 + 2*c;
                    const uint32_t lo = *reinterpret_cast<const uint32_t*>(b);
                    const uint32_t hi = *reinterpret_cast<const uint32_t*>(b + 8);
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) mqa_mma_bf16(dot[h][n], a[h][k], lo, hi);
                }
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float d = dot[h][n][i];
                        if constexpr (LegacyFtz) {
                            asm("max.ftz.f32 %0, 0f00000000, %0;" : "+f"(d));
                            asm("fma.rn.ftz.f32 %0, %1, %2, %0;"
                                : "+f"(sum) : "f"(weight[h][i/2]), "f"(d));
                        } else {
                            sum = fmaf(weight[h][i/2], fmaxf(0.0f, d), sum);
                        }
                    }
                    const int row = t + 8*(i/2), col = j + strip + 8*n + 2*c + i%2;
                    if constexpr (Pass == Pilot) {
                        if (row < T && col < end) scores[(size_t)row * (end - 1 + T) + col] = sum;
                    } else if constexpr (Pass == Bitmap) {
                        const uint32_t key = ord_u32(sum);
                        const bool keep = row < T && col <= pos + row &&
                            (key > cut[i/2] || (key == cut[i/2] && unsigned(col) <= last[i/2]));
                        // Four bytes, one per (row half, key half); two bits per strip.
                        flags |= uint32_t(keep) << (16*(i/2) + 8*n + i%2);
                        if (keep) scores[(size_t)row * (pos + T) + col] = sum;
                    } else if (row < T && col <= pos + row) scores[(size_t)row * (pos + T) + col] = sum;
                }
            }
        }
        if constexpr (Pass == Bitmap) {
            const int slabs = (pos + T + 63)/64;
            masks[((t/16)*slabs + j/64)*32 + threadIdx.x%32] = flags;
        }
    }
#endif
}

}  // namespace ncx::dsapp
#endif

namespace ncx {
bool launch_dsa_indexer_scores_hold(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys,
                                    float* scores, int pos, int T, int heads, int dim, int sm, cudaStream_t st, bool legacy_ftz) {
#if defined(__linux__) && defined(__NVCC__) && defined(__CUDA_ARCH_LIST__)
    constexpr int targets[] = {__CUDA_ARCH_LIST__};
    if (sizeof(targets) != sizeof(int) || targets[0] != 890 || sm != 89 || heads != 4 || dim != 128 ||
        T < 32 || T > 4096 || pos < 0 || pos > 524288 - T || ((uintptr_t(q) | uintptr_t(keys)) & 15)) return false;
    const dim3 grid((pos + T + 255) / 256, (T + 63) / 64);
    const float scale = 1.0f / sqrtf(float(dim * heads));
    if (legacy_ftz) dsapp::k_dsa_indexer_scores_hold<true, dsapp::Dense><<<grid, 128, 0, st>>>(q, w, keys, scores, pos, T, scale, nullptr, nullptr);
    else dsapp::k_dsa_indexer_scores_hold<false, dsapp::Dense><<<grid, 128, 0, st>>>(q, w, keys, scores, pos, T, scale, nullptr, nullptr);
    return true;
#else
    return false;
#endif
}

// The pilot, sparse pass and any dense replay must all use the original tile's arithmetic.
template<bool LegacyFtz, bool Long = false, bool Pilot64 = false, bool Stripe = false, bool RadixCut = false>
static bool indexer_mask(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys,
                         float* scores, int32_t* out, float* work, size_t work_elems, uint32_t* scratch,
                         size_t words, int pos, int T, int heads, int dim, int k, int sm, cudaStream_t st) {
#if defined(__linux__) && defined(__NVCC__) && defined(__CUDA_ARCH_LIST__)
    using namespace dsapp;
    static_assert(!Long || LegacyFtz);
    static_assert(!Pilot64 || Long);
    static_assert(!(Stripe && RadixCut));
    static_assert(!(Stripe || RadixCut) || (LegacyFtz && !Long));
    if constexpr (Stripe || RadixCut) if (pos < 262144) return false;
    // Only the pilot uses the shorter stratum. Keep the full Long layout
    // for the masks, survivor count, replay and exact final selection.
    constexpr bool pilot_long = Long && !Pilot64;
    constexpr int limit = LegacyFtz ? SieveLayout<Long>::chunks * 4096 : 262144;
    constexpr int targets[] = {__CUDA_ARCH_LIST__};
    if (sizeof(targets) != sizeof(int) || targets[0] != 890 || sm != 89 || heads != 4 || dim != 128 ||
        k != SIEVE_K || T < 96 || T > 128 || pos < (Long ? 524288 : 16384) || pos > limit - T ||
        !work || !scratch || words < (size_t)T*SIEVE_WORDS ||
        ((uintptr_t(q) | uintptr_t(keys) | uintptr_t(work)) & 15)) return false;
    const int stride = pos + T, samples = pos/SieveLayout<pilot_long>::step, pilot_stride = samples - 1 + T;
    const size_t masks = (size_t)((T + 15)/16) * ((stride + 63)/64) * 32;
    if (work_elems < masks || work_elems < (size_t)T*pilot_stride) return false;

    const dim3 grid((stride + 255)/256, (T + 63)/64);
    const dim3 pilot((samples + 255)/256, grid.y);
    const float scale = 1.0f / sqrtf(float(dim * heads));
    // Split the existing first-tile profile on aligned 4K prefill chunks.
    // Replay always launches, but can exit without recomputing scores.
    const auto probe = Long && pos % 4096 == 0 ? g_probe : nullptr;
    k_dsa_indexer_scores_hold<LegacyFtz, Pilot, pilot_long><<<pilot, 128, 0, st>>>(q, w, keys, work, pos, T, scale, nullptr, nullptr);
    k_sieve_sample<true, pilot_long, Pilot64 ? 64 : 32><<<T, 256, 0, st>>>(work, pilot_stride, pos, scratch);
    if (probe) probe("bm_pilot");
    // The rank estimate only proposes a prefix. Never consume omitted scores.
    // Put both query panels next to each other for each 512 KiB of keys.
    // Block order is only a locality hint. Padded tiles exit before any loads.
    const dim3 score_grid = Stripe ? dim3(stripe_tiles, grid.y, (grid.x + stripe_tiles - 1) / stripe_tiles) : grid;
    k_dsa_indexer_scores_hold<LegacyFtz, Stripe ? StripeBitmap : Bitmap><<<score_grid, 128, 0, st>>>(
        q, w, keys, scores, pos, T, scale, scratch, reinterpret_cast<uint32_t*>(work));
    if (probe) probe("bm_score");
    k_sieve_collect<true, Long><<<dim3((stride + 4095)/4096, T), 256, 0, st>>>(work, stride, pos, scratch);
    if (probe) probe("bm_collect");
    k_dsa_indexer_scores_hold<LegacyFtz, Replay, Long><<<grid, 128, 0, st>>>(q, w, keys, scores, pos, T, scale, scratch, nullptr);
    if (probe) probe("bm_replay");
    if constexpr (RadixCut)
        k_sieve_finish<SieveFinish::RadixCut><<<T, 256, 0, st>>>(scores, stride, out, pos, scratch);
    else
        k_sieve_finish<Long><<<T, 256, 0, st>>>(scores, stride, out, pos, scratch);
    if (probe) probe("bm_finish");
    return true;
#else
    return false;
#endif
}

bool launch_dsa_indexer_bitmap(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys,
                               float* scores, int32_t* out, float* work, size_t work_elems, uint32_t* scratch,
                               size_t words, int pos, int T, int heads, int dim, int k, int sm, cudaStream_t st) {
    return indexer_mask<true>(q, w, keys, scores, out, work, work_elems, scratch, words, pos, T, heads, dim, k, sm, st);
}

bool launch_dsa_indexer_bitmap_stripe(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys,
                                      float* scores, int32_t* out, float* work, size_t work_elems, uint32_t* scratch,
                                      size_t words, int pos, int T, int heads, int dim, int k, int sm, cudaStream_t st) {
    return indexer_mask<true, false, false, /*Stripe=*/true>(q, w, keys, scores, out, work, work_elems, scratch, words,
                                                           pos, T, heads, dim, k, sm, st);
}

bool launch_dsa_indexer_bitmap_radixcut(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys,
                                        float* scores, int32_t* out, float* work, size_t work_elems, uint32_t* scratch,
                                        size_t words, int pos, int T, int heads, int dim, int k, int sm, cudaStream_t st) {
    return indexer_mask<true, false, false, false, /*RadixCut=*/true>(q, w, keys, scores, out, work, work_elems, scratch, words,
                                                                   pos, T, heads, dim, k, sm, st);
}

bool launch_dsa_indexer_bitmap_long(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys,
                                    float* scores, int32_t* out, float* work, size_t work_elems, uint32_t* scratch,
                                    size_t words, int pos, int T, int heads, int dim, int k, int sm, cudaStream_t st) {
    return indexer_mask<true, true>(q, w, keys, scores, out, work, work_elems, scratch, words, pos, T, heads, dim, k, sm, st);
}

bool launch_dsa_indexer_bitmap_pilot64(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys,
                                       float* scores, int32_t* out, float* work, size_t work_elems, uint32_t* scratch,
                                       size_t words, int pos, int T, int heads, int dim, int k, int sm, cudaStream_t st) {
    return indexer_mask<true, true, /*Pilot64=*/true>(q, w, keys, scores, out, work, work_elems, scratch, words,
                                                     pos, T, heads, dim, k, sm, st);
}

bool launch_dsa_indexer_widemask(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys,
                                 float* scores, int32_t* out, float* work, size_t work_elems, uint32_t* scratch,
                                 size_t words, int pos, int T, int heads, int dim, int k, int sm, cudaStream_t st) {
    return indexer_mask<false>(q, w, keys, scores, out, work, work_elems, scratch, words, pos, T, heads, dim, k, sm, st);
}
}  // namespace ncx
