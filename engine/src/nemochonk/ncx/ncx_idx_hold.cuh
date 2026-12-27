// Ada prefill: keep one 64-query panel live across four consecutive K tiles.
#pragma once

#if defined(__linux__) && defined(__NVCC__) && defined(__CUDA_ARCH_LIST__)
namespace ncx::dsapp {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void hold_keys(__nv_bfloat16* plane, const __nv_bfloat16* keys, int start, int end) {
    const int x = (threadIdx.x & 15) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = (threadIdx.x >> 4) + 8*i;
        const uint32_t dst = (uint32_t)__cvta_generic_to_shared(plane + row*136 + x);
        const auto* src = keys + min(start + row, end - 1)*128 + x;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(start + row < end ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif

template<bool LegacyFtz, bool Store2>
__global__ void __launch_bounds__(128, 2) k_dsa_indexer_scores_hold(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ keys, float* __restrict__ scores, int pos, int T, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int start = blockIdx.x * 256, t0 = blockIdx.y * 64;
    const int end = pos + min(T, t0 + 64);
    if (start >= end) return;
    __shared__ __align__(16) __nv_bfloat16 buf[2][64*136];
    hold_keys(buf[0], keys, start, end);

    const int warp = threadIdx.x / 32, r = (threadIdx.x % 32) / 4, c = threadIdx.x % 4;
    const int t = t0 + warp * 16 + r;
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
        if (j + 64 < min(start + 256, end)) hold_keys(buf[plane ^ 1], keys, j + 64, end);
        if (t0 + warp*16 >= T) continue;  // inactive warps still copy and synchronize

        #pragma unroll 1
        for (int strip = 0; strip < 64; strip += 16) {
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
                float even = 0.0f;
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
                    if constexpr (Store2) {
                        // Adjacent lane results belong to one row. Don't write past its causal edge.
                        if (!(i & 1)) even = sum;
                        else if (row < T && col - 1 <= pos + row) {
                            float* dst = scores + (size_t)row * (pos + T) + (col - 1);
                            if (col <= pos + row) *reinterpret_cast<float2*>(dst) = make_float2(even, sum);
                            else *dst = even;
                        }
                    } else if (row < T && col <= pos + row) scores[(size_t)row * (pos + T) + col] = sum;
                }
            }
        }
    }
#endif
}

}  // namespace ncx::dsapp
#endif

namespace ncx {
template<bool Store2>
static bool launch_hold(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys,
                        float* scores, int pos, int T, int heads, int dim, int sm, cudaStream_t st, bool legacy_ftz) {
#if defined(__linux__) && defined(__NVCC__) && defined(__CUDA_ARCH_LIST__)
    constexpr int targets[] = {__CUDA_ARCH_LIST__};
    if (sizeof(targets) != sizeof(int) || targets[0] != 890 || sm != 89 || heads != 4 || dim != 128 ||
        T < 32 || T > 4096 || pos < 0 || pos > 524288 - T || ((uintptr_t(q) | uintptr_t(keys)) & 15)) return false;
    if (Store2 && (((pos + T) & 1) || (uintptr_t(scores) & 7))) return false;
    const dim3 grid((pos + T + 255) / 256, (T + 63) / 64);
    const float scale = 1.0f / sqrtf(float(dim * heads));
    if (legacy_ftz) dsapp::k_dsa_indexer_scores_hold<true, Store2><<<grid, 128, 0, st>>>(q, w, keys, scores, pos, T, scale);
    else dsapp::k_dsa_indexer_scores_hold<false, Store2><<<grid, 128, 0, st>>>(q, w, keys, scores, pos, T, scale);
    return true;
#else
    return false;
#endif
}

bool launch_dsa_indexer_scores_hold(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys,
                                    float* scores, int pos, int T, int heads, int dim, int sm, cudaStream_t st, bool legacy_ftz) {
    return launch_hold<false>(q, w, keys, scores, pos, T, heads, dim, sm, st, legacy_ftz);
}

bool launch_dsa_indexer_scores_store2(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys,
                                      float* scores, int pos, int T, int heads, int dim, int sm, cudaStream_t st, bool legacy_ftz) {
    return launch_hold<true>(q, w, keys, scores, pos, T, heads, dim, sm, st, legacy_ftz);
}
}  // namespace ncx
