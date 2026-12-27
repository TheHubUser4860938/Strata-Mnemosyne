#pragma once
// engine/src/nemochonk/nc_dflash2.cuh - DFlash2 block-diffusion drafter for NemoChonk (CUDA)
// Implements exact DFlash2DraftModel (5L BF16, 4-tap group-16 dynamic causal conv,
// sliding-window ring KV cache for 5 block_readout taps, target lm_head scoring).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib> // std::abort() for refused DF14/DF15/legacy quantized dispatch (df14_q8_select.hpp also includes it)
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#if defined(NCX_DFLASH2) || (defined(NEMOCHONK_FULL) && defined(NC_NANO_SHARED))
#include <stdexcept>
#endif

#include "../image/vae/safetensors_lite.hpp"
#include "df14_q8_select.hpp" // DF14 selective-Q8 mode/scope/dispatch rules (pure CPU header, unchanged)
#include "df15_q4_select.hpp" // DF15 unified parse: DF14_Q8 controls retained, DF15_Q4 added, mutually exclusive
#include "df15_q4.hpp"        // DF15 packed-Q4 format + CPU quantization baseline (device mirror below)

namespace strata::nemochonk {

// ---- CUDA Kernels for DFlash2 ----

__global__ void k_df2_rmsnorm_bf16(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ y,
                                   int T, int H, float eps) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = x + (size_t)t * H;
    __nv_bfloat16* yr = y + (size_t)t * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
        yr[i] = __float2bfloat16(v);
    }
}

// 4-tap group-16 dynamic causal pre-conv:
// base shape [2, 4, H], dyn shape [T, 2, 4, groups] where groups = H / 16 (192).
__global__ void k_df2_conv4_pre(const __nv_bfloat16* __restrict__ z,
                                const __nv_bfloat16* __restrict__ dyn,
                                const __nv_bfloat16* __restrict__ base,
                                __nv_bfloat16* __restrict__ out,
                                int T, int H, int group_size) {
    int t = blockIdx.x;
    if (t >= T) return;
    const int groups = H / group_size;
    const int dyn_stride = 2 * 4 * groups;
    const __nv_bfloat16* dr = dyn + (size_t)t * dyn_stride; // phase 0: offset 0
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        int g = c / group_size;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (t >= k) {
                float bw = __bfloat162float(base[(size_t)k * H + c]);
                float dw = __bfloat162float(dr[(size_t)k * groups + g]);
                float zv = __bfloat162float(z[(size_t)(t - k) * H + c]);
                acc = fmaf(bw + dw, zv, acc);
            }
        }
        out[(size_t)t * H + c] = __float2bfloat16(acc);
    }
}

// 4-tap group-16 dynamic causal post-conv + residual add:
// base[1, k, c] + dyn[t, 1, k, g]
__global__ void k_df2_conv4_post_add(const __nv_bfloat16* __restrict__ z,
                                     const __nv_bfloat16* __restrict__ dyn,
                                     const __nv_bfloat16* __restrict__ base,
                                     __nv_bfloat16* __restrict__ x,
                                     int T, int H, int group_size) {
    int t = blockIdx.x;
    if (t >= T) return;
    const int groups = H / group_size;
    const int dyn_stride = 2 * 4 * groups;
    const __nv_bfloat16* dr = dyn + (size_t)t * dyn_stride + 4 * groups; // phase 1
    const __nv_bfloat16* b1 = base + (size_t)4 * H;                     // phase 1
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        int g = c / group_size;
        float acc = __bfloat162float(x[(size_t)t * H + c]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (t >= k) {
                float bw = __bfloat162float(b1[(size_t)k * H + c]);
                float dw = __bfloat162float(dr[(size_t)k * groups + g]);
                float zv = __bfloat162float(z[(size_t)(t - k) * H + c]);
                acc = fmaf(bw + dw, zv, acc);
            }
        }
        x[(size_t)t * H + c] = __float2bfloat16(acc);
    }
}

// RMSNorm per head + optional RoPE for Q/K (in-place). `pos` is a device pair [anchor_pos, kv_len]: the
// drafter forward reads its changing inputs from device memory so that it can be replayed as a CUDA graph.
__global__ void k_df2_qk_norm_rope(__nv_bfloat16* __restrict__ q,
                                   __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ q_norm,
                                   const __nv_bfloat16* __restrict__ k_norm,
                                   int T, int n_heads, int n_kv_heads, int head_dim,
                                   const int* __restrict__ pos, float theta, float eps, bool apply_rope) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    bool is_q = (h < n_heads);
    int head_idx = is_q ? h : (h - n_heads);
    if (!is_q && head_idx >= n_kv_heads) return;

    __nv_bfloat16* vec = is_q
        ? (q + ((size_t)t * n_heads + head_idx) * head_dim)
        : (k + ((size_t)t * n_kv_heads + head_idx) * head_dim);
    const __nv_bfloat16* nw = is_q ? q_norm : k_norm;

    int i = threadIdx.x; // head_dim == 128
    float v = __bfloat162float(vec[i]);
    float ss = v * v;
    __shared__ float smem[4];
    int lane = i & 31, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
        if (lane == 0) smem[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();
    v = v * smem[0] * __bfloat162float(nw[i]);

    if (apply_rope) {
        int half = head_dim >> 1;
        int pair = (i < half) ? i : (i - half);
        float freq = 1.0f / powf(theta, (2.0f * (float)pair) / (float)head_dim);
        float ang = (float)(pos[0] + t) * freq;
        float c = cosf(ang), s = sinf(ang);
        __shared__ float tmp[128];
        tmp[i] = v;
        __syncthreads();
        if (i < half) {
            v = tmp[i] * c - tmp[i + half] * s;
        } else {
            v = tmp[i - half] * s + tmp[i] * c;
        }
    }
    vec[i] = __float2bfloat16(v);
}

// K RMSNorm + optional RoPE + write K and V into ring KV cache at (pos0 + t) % window
__global__ void k_df2_kv_ingest_write(const __nv_bfloat16* __restrict__ k_in,
                                      const __nv_bfloat16* __restrict__ v_in,
                                      const __nv_bfloat16* __restrict__ k_norm,
                                      __nv_bfloat16* __restrict__ k_ring,
                                      __nv_bfloat16* __restrict__ v_ring,
                                      int n, int n_kv_heads, int head_dim,
                                      int pos0, int window, float theta, float eps, bool apply_rope) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int i = threadIdx.x; // 0..127
    if (t >= n || h >= n_kv_heads) return;

    const __nv_bfloat16* kv = k_in + ((size_t)t * n_kv_heads + h) * head_dim;
    float v = __bfloat162float(kv[i]);
    float ss = v * v;
    __shared__ float smem[4];
    int lane = i & 31, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
        if (lane == 0) smem[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();
    v = v * smem[0] * __bfloat162float(k_norm[i]);

    if (apply_rope) {
        int half = head_dim >> 1;
        int pair = (i < half) ? i : (i - half);
        float freq = 1.0f / powf(theta, (2.0f * (float)pair) / (float)head_dim);
        float ang = (float)(pos0 + t) * freq;
        float c = cosf(ang), s = sinf(ang);
        __shared__ float tmp[128];
        tmp[i] = v;
        __syncthreads();
        if (i < half) {
            v = tmp[i] * c - tmp[i + half] * s;
        } else {
            v = tmp[i - half] * s + tmp[i] * c;
        }
    }
    int slot = (pos0 + t) % window;
    size_t dst_off = ((size_t)slot * n_kv_heads + h) * head_dim + i;
    k_ring[dst_off] = __float2bfloat16(v);
    v_ring[dst_off] = v_in[((size_t)t * n_kv_heads + h) * head_dim + i];
}

// Online-softmax non-causal attention over [k_ring[ctx_start..ctx_end-1], k_blk[0..T-1]], part 1 of 2.
// ctx_end = min(pos[1], pos[0]) and ctx_start = ctx_end - window come from the device pair `pos`, and the
// context is always cut into n_split ranges (blockIdx.z; empty ranges write zero mass), so the launch has a fixed
// shape and the forward can be replayed as a CUDA graph.
// Grid: (T, n_heads, n_split), Block: 128 threads = 4 warps; a lane holds 4 of the head_dim elements and the
// dot product is a warp shuffle (no barrier per key). Warp w takes the keys ks + w, ks + w + 4, ... and the block
// keys j == w (mod 4) in split zero only. The 4 warps merge once through shared memory.
__global__ void k_df2_ring_attn_part(const __nv_bfloat16* __restrict__ q,
                                     const __nv_bfloat16* __restrict__ k_ring,
                                     const __nv_bfloat16* __restrict__ v_ring,
                                     const __nv_bfloat16* __restrict__ k_blk,
                                     const __nv_bfloat16* __restrict__ v_blk,
                                     float* __restrict__ part_m, float* __restrict__ part_l,
                                     float* __restrict__ part_acc,
                                     int T, const int* __restrict__ pos, int window,
                                     int n_split, int n_heads, int n_kv_heads, int head_dim) {
    const int t = blockIdx.x, h = blockIdx.y, s = blockIdx.z;
    const int kv_h = h / (n_heads / n_kv_heads);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float scale = rsqrtf((float)head_dim);
    const int ctx_end = min(pos[1], pos[0]);
    const int ctx_start = max(0, ctx_end - window);

    const uint2 qu = *reinterpret_cast<const uint2*>(q + ((size_t)t * n_heads + h) * head_dim + lane * 4);
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));

    const int nctx = ctx_end - ctx_start;
    const int per = (nctx + n_split - 1) / n_split;
    const int ks = ctx_start + s * per;
    const int ke = min(ctx_end, ks + per);
    const size_t kv_off = (size_t)kv_h * head_dim;
    float m_max = -1e30f, l_sum = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto attend = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        const uint2 ku = *reinterpret_cast<const uint2*>(kp + lane * 4);
        const uint2 vu = *reinterpret_cast<const uint2*>(vp + lane * 4);
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
        float prod = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
        const float sc = prod * scale;
        const float m_new = fmaxf(m_max, sc);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(sc - m_new);
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
        l_sum = l_sum * alpha + beta;
        a0 = a0 * alpha + beta * v01.x;
        a1 = a1 * alpha + beta * v01.y;
        a2 = a2 * alpha + beta * v23.x;
        a3 = a3 * alpha + beta * v23.y;
        m_max = m_new;
    };

    for (int p = ks + warp; p < ke; p += 4) {
        const size_t off = (size_t)(p % window) * n_kv_heads * head_dim + kv_off;
        attend(k_ring + off, v_ring + off);
    }
    // The merge sums all partitions. Counting the block in each one
    // would multiply its softmax mass by n_split relative to history.
    for (int j = warp; s == 0 && j < T; j += 4) {
        const size_t off = ((size_t)j * n_kv_heads + kv_h) * head_dim;
        attend(k_blk + off, v_blk + off);
    }

    __shared__ float sm[4], sl[4], sa[4][128];
    if (lane == 0) { sm[warp] = m_max; sl[warp] = l_sum; }
    sa[warp][lane * 4 + 0] = a0;
    sa[warp][lane * 4 + 1] = a1;
    sa[warp][lane * 4 + 2] = a2;
    sa[warp][lane * 4 + 3] = a3;
    __syncthreads();
    const int i = threadIdx.x;   // 0..head_dim-1
    float gm = sm[0], gl = 0.0f, ga = 0.0f;
    for (int w = 1; w < 4; ++w) gm = fmaxf(gm, sm[w]);
    for (int w = 0; w < 4; ++w) {
        const float wgt = expf(sm[w] - gm);
        gl += sl[w] * wgt;
        ga += sa[w][i] * wgt;
    }
    const size_t base = ((size_t)s * T + t) * n_heads + h;
    if (i == 0) {
        part_m[base] = gm;
        part_l[base] = gl;
    }
    part_acc[base * head_dim + i] = ga;
}

// Part 2 of 2: merge the n_split ranges of one (row, head) and normalize.
// Grid: (T, n_heads), Block: head_dim threads.
__global__ void k_df2_ring_attn_merge(const float* __restrict__ part_m, const float* __restrict__ part_l,
                                      const float* __restrict__ part_acc,
                                      __nv_bfloat16* __restrict__ out,
                                      int T, int n_split, int n_heads, int head_dim) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float m = -1e30f, l = 0.0f, a = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        const size_t base = ((size_t)s * T + t) * n_heads + h;
        const float ms = part_m[base], ls = part_l[base];
        const float mn = fmaxf(m, ms);
        const float alpha = expf(m - mn), beta = expf(ms - mn);
        a = a * alpha + beta * part_acc[base * head_dim + i];
        l = l * alpha + beta * ls;
        m = mn;
    }
    out[((size_t)t * n_heads + h) * head_dim + i] = __float2bfloat16(l > 0.0f ? (a / l) : 0.0f);
}

// Single-pass shortlist of 32 + online softmax (m_all, l_all) for CandidateSelector.
// Four per thread, then eight per warp: not the exact global top 32.
// Grid: req_depth blocks, Block: 1024 threads (32 warps).
__global__ void __launch_bounds__(1024) k_df2_top32_tail(const float* __restrict__ logits, int V,
                                                         int32_t* __restrict__ cand_ids,
                                                         float* __restrict__ cand_vals,
                                                         float* __restrict__ tail_ml) {
    const int r = blockIdx.x;
    const float* row = logits + (size_t)r * V;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1. Single coalesced pass over V: online softmax + per-thread top-4
    float m = -1e30f, s = 0.0f;
    float b0 = -1e30f, b1 = -1e30f, b2 = -1e30f, b3 = -1e30f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    for (int i = tid; i < V; i += 1024) {
        float v = row[i];
        if (v > m) {
            s = s * expf(m - v) + 1.0f;
            m = v;
        } else {
            s += expf(v - m);
        }
        if (v > b3) {
            if (v > b0)      { b3 = b2; i3 = i2; b2 = b1; i2 = i1; b1 = b0; i1 = i0; b0 = v; i0 = i; }
            else if (v > b1) { b3 = b2; i3 = i2; b2 = b1; i2 = i1; b1 = v; i1 = i; }
            else if (v > b2) { b3 = b2; i3 = i2; b2 = v; i2 = i; }
            else             { b3 = v;  i3 = i; }
        }
    }

    // Reduce online softmax across warp then block
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xffffffff, m, off);
        float os = __shfl_down_sync(0xffffffff, s, off);
        float nm = fmaxf(m, om);
        s = s * expf(m - nm) + os * expf(om - nm);
        m = nm;
    }
    __shared__ float sm_m[32];
    __shared__ float sm_s[32];
    if (lane == 0) { sm_m[warp] = m; sm_s[warp] = s; }
    __syncthreads();
    if (warp == 0) {
        float vm = sm_m[lane];
        float vs = sm_s[lane];
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xffffffff, vm, off);
            float os = __shfl_down_sync(0xffffffff, vs, off);
            float nm = fmaxf(vm, om);
            vs = vs * expf(vm - nm) + os * expf(om - nm);
            vm = nm;
        }
        if (lane == 0) {
            tail_ml[2 * r + 0] = vm;
            tail_ml[2 * r + 1] = vs;
        }
    }

    // 2. Gather per-thread top-1 into shared memory [1024] -> warp 0 picks top-32.
    //    (Using b0..b3: each thread stores its top-4? Just top-1 per thread is 1024 slots;
    //     to avoid collisions, each warp puts its top-8 into sh_v[256].)
    __shared__ float sh_v[256];
    __shared__ int32_t sh_i[256];
    // Simple warp-local top-8 selection over the 32 lanes' top-4 (in registers)
    for (int k = 0; k < 8; ++k) {
        float tv = b0;
        int32_t ti = i0;
        float wv = tv;
        int32_t wi = ti;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
            sh_v[warp * 8 + k] = wv;
            sh_i[warp * 8 + k] = wi;
        }
        if (ti == wi) {
            b0 = b1; i0 = i1;
            b1 = b2; i1 = i2;
            b2 = b3; i2 = i3;
            b3 = -1e30f; i3 = -1;
        }
    }
    __syncthreads();

    // 3. Warp 0 selects final top-32 from the 256 warp-top-8 candidates (8 per lane)
    if (warp == 0) {
        float lv[8];
        int32_t li[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            lv[j] = sh_v[lane + 32 * j];
            li[j] = sh_i[lane + 32 * j];
        }
        for (int k = 0; k < 32; ++k) {
            float mv = lv[0];
            int32_t mi = li[0];
            #pragma unroll
            for (int j = 1; j < 8; ++j) {
                if (lv[j] > mv) { mv = lv[j]; mi = li[j]; }
            }
            float wv = mv;
            int32_t wi = mi;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                cand_ids[r * 32 + k] = wi;
                cand_vals[r * 32 + k] = wv;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (li[j] == wi) { lv[j] = -1e30f; li[j] = -1; }
            }
        }
    }
}

// Bilinear CandidateSelector: 1 CTA of 1024 threads (32 warps = 32 candidates) walks d = 0..n_drafts-1.
// score(c) = raw(c) + sum_k pred[prev][k] * g[d][k] * succ[c][k].
__global__ void __launch_bounds__(1024) k_df2_bilinear_select(
    int anchor_id, int n_drafts, int nv, int rank,
    const int32_t* __restrict__ cand_ids,   // [n_drafts, 32]
    const float* __restrict__ cand_vals,    // [n_drafts, 32]
    const float* __restrict__ tail_ml,      // [n_drafts, 2] (gm, sumexp_all)
    const __nv_bfloat16* __restrict__ g,    // [n_drafts, 256]
    const __nv_bfloat16* __restrict__ pred, // [V, 256]
    const __nv_bfloat16* __restrict__ succ, // [V, 256]
    int32_t* __restrict__ ids_out,          // [n_drafts]
    float* __restrict__ prob_out) {         // [n_drafts]
    __shared__ __align__(16) float pg[256];
    __shared__ float sc_sh[32];
    __shared__ int32_t prev_s;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    for (int d = 0; d < n_drafts; ++d) {
        const int32_t prev = (d == 0) ? anchor_id : prev_s;
        if (tid < rank) {
            float pv = (prev >= 0 && prev < nv) ? __bfloat162float(pred[(size_t)prev * rank + tid]) : 0.0f;
            float gv = __bfloat162float(g[(size_t)d * rank + tid]);
            pg[tid] = pv * gv;
        }
        __syncthreads();

        const int32_t id = cand_ids[d * 32 + warp];
        float dot = 0.0f;
        if (id >= 0 && id < nv) {
            const uint4 sv = *(reinterpret_cast<const uint4*>(succ + (size_t)id * rank) + lane);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&sv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fmaf(pg[lane * 8 + j], __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h[j])), dot);
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
        }
        if (lane == 0) sc_sh[warp] = cand_vals[d * 32 + warp] + dot;
        __syncthreads();

        if (warp == 0) {
            float bv = sc_sh[lane];
            int32_t bi = cand_ids[d * 32 + lane];
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                ids_out[d] = bi;
                // Approximate probability of winner using raw tail sumexp
                float gm = tail_ml[2 * d + 0];
                float tot = tail_ml[2 * d + 1];
                float raw_win = cand_vals[d * 32 + 0];
                for (int k = 0; k < 32; ++k) {
                    if (cand_ids[d * 32 + k] == bi) { raw_win = cand_vals[d * 32 + k]; break; }
                }
                prob_out[d] = (tot > 0.0f) ? (expf(raw_win - gm) / tot) : 0.5f;
                prev_s = bi;
            }
        }
        __syncthreads();
    }
}

__global__ void k_df2_swiglu(const __nv_bfloat16* __restrict__ g,
                             const __nv_bfloat16* __restrict__ u,
                             __nv_bfloat16* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = __bfloat162float(g[i]);
    float uv = __bfloat162float(u[i]);
    float s = gv / (1.0f + expf(-gv));
    out[i] = __float2bfloat16(s * uv);
}

// Optional Q8_0-style drafter weights (group 64, fp32 scale): halves drafter VRAM. Only the drafter's
// acceptance can change; target verification stays exact.
__global__ void k_df2_quant_q8_g64(const __nv_bfloat16* __restrict__ w, int8_t* __restrict__ q,
                                   float* __restrict__ s, size_t n_groups) {
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    const __nv_bfloat16* src = w + g * 64;
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
    const float sc = amax / 127.0f;
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    s[g] = sc;
    for (int i = 0; i < 64; ++i) {
        int v = __float2int_rn(__bfloat162float(src[i]) * inv);
        q[g * 64 + i] = (int8_t)max(-127, min(127, v));
    }
}

__global__ void k_df2_dequant_q8_g64(const int8_t* __restrict__ q, const float* __restrict__ s,
                                     __nv_bfloat16* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16((float)q[i] * s[i >> 6]);
}

// Direct Q8 (g64, fp32 scale) GEMM for N_tok == 16 (DFlash2 draft_body):
// Y[n, m] = sum_k W_q[m, k] * s[m, k/64] * X[n, k]
// Reads int8 weights once with 128-bit coalesced loads; zero d_wscratch traffic.
// Grid: (M_out + 3) / 4, Block: 128 (4 warps, 1 warp per output row m).
// Indexing audit (DF14): lane l of a warp loads weights k = k0 + 16*l .. +15
// (one int4) at each 512-wide K step, so K_in must be a multiple of 512 and
// every 16-weight chunk lies inside one scale group of 64 (srow[k>>6] is the
// right scale for all 16 values). Row pointers Wq + m*K_in and X + n*K_in + k
// need 16-byte alignment, guaranteed for cudaMalloc bases when K_in % 16 == 0.
// Scales are row-major [M_out, K_in/64] and match k_df2_quant_q8_g64's
// flattened grouping because K_in % 64 == 0. The warp shuffle reduction sums
// the 32 lane partials for each of the 16 token rows. Callers must enforce
// these preconditions (df14_q8::fused_dispatch_ok); legacy mode keeps its
// original dequantize-to-scratch fallback for non-16 shapes, DF14 selective
// modes abort instead of ever falling back.
__global__ void __launch_bounds__(128) k_df2_gemm_q8_g64_n16(
    const int8_t* __restrict__ Wq, const float* __restrict__ Ws,
    const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int M_out, int K_in) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 4 + warp;
    if (m >= M_out) return;

    const int n_groups = K_in >> 6;
    const int8_t* wrow = Wq + (size_t)m * K_in;
    const float* srow = Ws + (size_t)m * n_groups;

    float acc[16];
    #pragma unroll
    for (int n = 0; n < 16; ++n) acc[n] = 0.0f;

    for (int k0 = 0; k0 < K_in; k0 += 512) {
        const int k = k0 + (lane << 4);
        const int4 wv4 = *reinterpret_cast<const int4*>(wrow + k);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv4);
        const float sc = srow[k >> 6];

        float wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = (float)wb[j] * sc;

        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const uint4 xv4_0 = *reinterpret_cast<const uint4*>(X + (size_t)n * K_in + k);
            const uint4 xv4_1 = *reinterpret_cast<const uint4*>(X + (size_t)n * K_in + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv4_0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv4_1);
            float dot = acc[n];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(x0[j]);
                dot = fmaf(wf[2 * j],     f0.x, dot);
                dot = fmaf(wf[2 * j + 1], f0.y, dot);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f1 = __bfloat1622float2(x1[j]);
                dot = fmaf(wf[8 + 2 * j],     f1.x, dot);
                dot = fmaf(wf[8 + 2 * j + 1], f1.y, dot);
            }
            acc[n] = dot;
        }
    }

    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        float v = acc[n];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) Y[(size_t)n * M_out + m] = __float2bfloat16(v);
    }
}

// ---- DF15 selective Q4 (packed signed 4-bit, group 64, one fp32 scale) ----
// Format and search mirror df15_q4.hpp exactly (that header is the CPU
// baseline the tests pin): symmetric codes in [-7, 7], nibble = code & 0xF,
// packed byte i holds element 2i in its low nibble and 2i+1 in its high
// nibble, dequantized value = code * scale[group]. Quantization runs only
// at load (k_df2_quant_q4_g64_opt); inference uses the fused GEMM below and
// never dequantizes to scratch or copies to the host.

// SSE of one 64-group at a candidate scale; optionally writes the codes.
// Round-to-nearest via __float2int_rn on w*inv, clamp [-7, 7]. The CPU
// baseline accumulates this SSE in double, this kernel in float; near ties
// the two can pick different scales, both still no worse than absmax up to
// float summation error, which the kernel fixture checks with a tolerance.
__device__ inline float df15_q4_eval_group(const float* v, float scale, int8_t* codes_out) {
    float sse = 0.0f;
    if (!(scale > 0.0f)) {
        for (int i = 0; i < 64; ++i) {
            if (codes_out) codes_out[i] = 0;
            sse = fmaf(v[i], v[i], sse);
        }
        return sse;
    }
    const float inv = 1.0f / scale;
    for (int i = 0; i < 64; ++i) {
        int q = __float2int_rn(v[i] * inv);
        q = max(-7, min(7, q));
        if (codes_out) codes_out[i] = (int8_t)q;
        const float d = v[i] - (float)q * scale;
        sse = fmaf(d, d, sse);
    }
    return sse;
}

// Tries one candidate factor of scale0; replaces the incumbent only on a
// strictly smaller SSE (ties keep the earlier, larger-or-equal scale).
__device__ inline void df15_q4_try_factor(const float* v, float scale0, float factor,
                                          float& best_factor, float& best_scale,
                                          float& best_sse, int8_t* best_codes) {
    if (factor < 0.50f) factor = 0.50f;
    if (factor > 1.0f) factor = 1.0f;
    const float scale = scale0 * factor;
    int8_t cand[64];
    const float sse = df15_q4_eval_group(v, scale, cand);
    if (sse < best_sse) {
        best_sse = sse;
        best_factor = factor;
        best_scale = scale;
        for (int i = 0; i < 64; ++i) best_codes[i] = cand[i];
    }
}

// Load-time Q4 quantizer with explicit bounded scale search per group
// (one thread per group of 64): absmax baseline first (factor 1.00), then
// coarse factors 0.95..0.50 step 0.05, then 2 refinement rounds around a
// per-round fixed center (the incumbent best factor captured at round
// start) +/- step (step 0.025, halved each round, factor clamped to
// [0.50, 1.00]) -- exactly 15 evaluations for a nonzero group. An all-zero
// group gets scale 0 and zero codes. A group containing a non-finite
// weight sets *bad_flag (when non-null) and writes scale 0 / zero codes;
// the loader checks the flag after synchronizing and fails the load.
__global__ void k_df2_quant_q4_g64_opt(const __nv_bfloat16* __restrict__ w,
                                       uint8_t* __restrict__ qpacked,
                                       float* __restrict__ s, size_t n_groups,
                                       int* bad_flag) {
    const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    const __nv_bfloat16* src = w + g * 64;
    float v[64];
    float amax = 0.0f;
    bool bad = false;
    for (int i = 0; i < 64; ++i) {
        v[i] = __bfloat162float(src[i]);
        // Non-finite check by exponent bits (no device isfinite dependency):
        // exponent all-ones means Inf or NaN.
        if (((__float_as_uint(v[i]) >> 23) & 0xFFu) == 0xFFu) bad = true;
        amax = fmaxf(amax, fabsf(v[i]));
    }
    uint8_t* dst = qpacked + g * 32;
    if (bad) {
        if (bad_flag) atomicOr(bad_flag, 1);
        s[g] = 0.0f;
        for (int i = 0; i < 32; ++i) dst[i] = 0;
        return;
    }
    if (!(amax > 0.0f)) {
        s[g] = 0.0f;
        for (int i = 0; i < 32; ++i) dst[i] = 0;
        return;
    }
    const float scale0 = amax / 7.0f;
    float best_factor = 1.0f;
    float best_scale = scale0;
    int8_t best_codes[64];
    float best_sse = df15_q4_eval_group(v, scale0, best_codes);
    for (int j = 1; j <= 10; ++j)
        df15_q4_try_factor(v, scale0, 1.0f - 0.05f * (float)j,
                           best_factor, best_scale, best_sse, best_codes);
    float step = 0.025f;
    for (int round = 0; round < 2; ++round) {
        const float center = best_factor; // fixed for this round's +/- pair
        df15_q4_try_factor(v, scale0, center - step,
                           best_factor, best_scale, best_sse, best_codes);
        df15_q4_try_factor(v, scale0, center + step,
                           best_factor, best_scale, best_sse, best_codes);
        step *= 0.5f;
    }
    s[g] = best_scale;
    for (int i = 0; i < 32; ++i) {
        const uint8_t lo = (uint8_t)(best_codes[2 * i] & 0xF);
        const uint8_t hi = (uint8_t)(best_codes[2 * i + 1] & 0xF);
        dst[i] = (uint8_t)(lo | (uint8_t)(hi << 4));
    }
}

// Q4 dequantize (group 64): used by the standalone kernel fixture to check
// the quantizer. DF15 selective dispatch NEVER calls this -- there is no
// dequantize scratch in selective modes; inference is the fused GEMM only.
__global__ void k_df2_dequant_q4_g64(const uint8_t* __restrict__ qpacked,
                                     const float* __restrict__ s,
                                     __nv_bfloat16* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t byte = qpacked[i >> 1];
    const int nib = (i & 1u) ? (int)(byte >> 4) : (int)(byte & 0xFu);
    const int code = nib >= 8 ? nib - 16 : nib;
    out[i] = __float2bfloat16((float)code * s[i >> 6]);
}

// Direct Q4 (packed signed 4-bit, g64, fp32 scale) GEMM for N_tok == 16,
// the DF15 analogue of k_df2_gemm_q8_g64_n16 (same grid, warp-per-row and
// warp-shuffle reduction): Y[n, m] = sum_k unpack(Wq[m, k]) * s[m, k/64] *
// X[n, k]. Lane l loads weights k = k0 + 16l .. +15 at each 512-wide K
// step: 16 codes = 8 packed bytes as one uint64_t load. Hence K_in % 512
// is required, every 16-code chunk lies within one scale group of 64, and
// the packed pointer needs 8-byte alignment (cudaMalloc base, row stride
// K_in/2 a multiple of 256 when K_in % 512 == 0, chunk offset (k/2) a
// multiple of 8). Scales are row-major [M_out, K_in/64]. Callers must
// enforce these preconditions (df15_q4::fused_dispatch_ok_q4); there is no
// fallback path for a quantized selective weight.
__global__ void __launch_bounds__(128) k_df2_gemm_q4_g64_n16(
    const uint8_t* __restrict__ Wq, const float* __restrict__ Ws,
    const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int M_out, int K_in) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 4 + warp;
    if (m >= M_out) return;

    const int n_groups = K_in >> 6;
    const uint8_t* wrow = Wq + (size_t)m * (size_t)(K_in >> 1);
    const float* srow = Ws + (size_t)m * n_groups;

    float acc[16];
    #pragma unroll
    for (int n = 0; n < 16; ++n) acc[n] = 0.0f;

    for (int k0 = 0; k0 < K_in; k0 += 512) {
        const int k = k0 + (lane << 4);
        const uint64_t packed = *reinterpret_cast<const uint64_t*>(wrow + (k >> 1));
        const float sc = srow[k >> 6];

        float wf[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t byte = (uint32_t)((packed >> (8 * j)) & 0xFFu);
            const int lo = (int)(byte & 0xFu);
            const int hi = (int)(byte >> 4);
            wf[2 * j]     = (float)(lo >= 8 ? lo - 16 : lo) * sc;
            wf[2 * j + 1] = (float)(hi >= 8 ? hi - 16 : hi) * sc;
        }

        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const uint4 xv4_0 = *reinterpret_cast<const uint4*>(X + (size_t)n * K_in + k);
            const uint4 xv4_1 = *reinterpret_cast<const uint4*>(X + (size_t)n * K_in + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv4_0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv4_1);
            float dot = acc[n];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(x0[j]);
                dot = fmaf(wf[2 * j],     f0.x, dot);
                dot = fmaf(wf[2 * j + 1], f0.y, dot);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f1 = __bfloat1622float2(x1[j]);
                dot = fmaf(wf[8 + 2 * j],     f1.x, dot);
                dot = fmaf(wf[8 + 2 * j + 1], f1.y, dot);
            }
            acc[n] = dot;
        }
    }

    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        float v = acc[n];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) Y[(size_t)n * M_out + m] = __float2bfloat16(v);
    }
}

struct NcDFlash2 {
    bool loaded = false;
    bool q8 = false; // legacy STRATA_NC_DF2_Q8 only; false in DF14/DF15 selective modes
    // Unified quantization mode (df15_q4_select.hpp): Legacy keeps the
    // original behaviour incl. legacy Q8; Q8Mlp/Q8Body are DF14 selective Q8;
    // Q4Mlp/Q4Body are DF15 selective Q4. Quantization selectors are mutually
    // exclusive (parse fails closed). Selective tensors dispatch only
    // through their fused N=16 kernel; d_wscratch stays null.
    df15_q4::Mode quant_mode = df15_q4::Mode::Legacy;
    size_t df14_q8_count = 0;   // DF14 selective-Q8 tensors (Q8 modes only)
    size_t df14_q8_elems = 0;
    size_t df15_q4_count = 0;   // DF15 selective-Q4 tensors (Q4 modes only)
    size_t df15_q4_elems = 0;
    struct QInfo { float* scale; size_t n; }; // n = element count M*K (Q4 packed bytes = n/2)
    std::unordered_map<const void*, QInfo> qmap;  // Q8: int8 weight pointer in the bf16* weight fields
    std::unordered_map<const void*, QInfo> q4map; // Q4: packed uint8 weight pointer in the bf16* weight fields
    __nv_bfloat16* d_wscratch = nullptr;
    int dev_id = 0;
    cublasHandle_t cublas = nullptr;

    int H = 3072;
    int I = 12288;
    int n_layers = 5;
    int n_heads = 24;
    int n_kv_heads = 8;
    int head_dim = 128;
    int q_dim = 3072;
    int kv_dim = 1024;
    int block_size = 16;
    int conv_group_size = 16;
    int conv_dyn_dim = 1536; // 2 * 4 * (3072 / 16)
    int mask_token_id = 999;
    int sliding_window = 4096;
    int global_window = 16384;   // span of the full_attention layer (TensorFold NemoChonk DFlash2 config)
    int max_ingest_chunk = 512;
    static constexpr int ingest_tile = 2048;
    float rms_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int target_layers[5] = {0, 10, 19, 29, 39};
    int no_rope_layer = 4;

    struct Layer {
        __nv_bfloat16* wq = nullptr;
        __nv_bfloat16* wk = nullptr;
        __nv_bfloat16* wv = nullptr;
        __nv_bfloat16* wo = nullptr;
        __nv_bfloat16* wg = nullptr;
        __nv_bfloat16* wu = nullptr;
        __nv_bfloat16* wd = nullptr;
        __nv_bfloat16* attn_norm = nullptr;
        __nv_bfloat16* post_norm = nullptr;
        __nv_bfloat16* q_norm = nullptr;
        __nv_bfloat16* k_norm = nullptr;
        __nv_bfloat16* conv_a_proj = nullptr; // [1536, 3072]
        __nv_bfloat16* conv_a_base = nullptr; // [2, 4, 3072]
        __nv_bfloat16* conv_f_proj = nullptr; // [1536, 3072]
        __nv_bfloat16* conv_f_base = nullptr; // [2, 4, 3072]
        __nv_bfloat16* k_ring = nullptr;      // [window, kv_dim]
        __nv_bfloat16* v_ring = nullptr;      // [window, kv_dim]
        int window = 4096;                    // context span of this layer (sliding_window, or global_window)
    };

    __nv_bfloat16* fc_weight = nullptr;
    __nv_bfloat16* hidden_norm = nullptr;
    __nv_bfloat16* norm = nullptr;
    // CandidateSelector (optional, 257.5 MiB BF16)
    bool has_selector = false;
    int selector_rank = 256;
    __nv_bfloat16* sel_hproj = nullptr; // [256, H]
    __nv_bfloat16* sel_pred = nullptr;  // [V, 256]
    __nv_bfloat16* sel_succ = nullptr;  // [V, 256]
    __nv_bfloat16* d_sel_g = nullptr;   // [16, 256]
    int32_t* d_cand_ids = nullptr;      // [16, 32]
    float* d_cand_vals = nullptr;       // [16, 32]
    float* d_tail_ml = nullptr;         // [16, 2]
    std::vector<Layer> layers;

    // Runtime buffers
    __nv_bfloat16* d_taps_chunk = nullptr; // [max_ingest_chunk, 5 * H]
    __nv_bfloat16* d_ctx_tmp = nullptr;    // [max_ingest_chunk, H]
    __nv_bfloat16* d_ctx = nullptr;        // [max_ingest_chunk, H]
    __nv_bfloat16* d_k_ing = nullptr;      // [max_ingest_chunk, kv_dim]
    __nv_bfloat16* d_v_ing = nullptr;      // [max_ingest_chunk, kv_dim]

    __nv_bfloat16* d_x = nullptr;          // [16, H]
    __nv_bfloat16* d_xn = nullptr;         // [16, H]
    __nv_bfloat16* d_dyn = nullptr;        // [16, 1536]
    __nv_bfloat16* d_c = nullptr;          // [16, H]
    __nv_bfloat16* d_q = nullptr;          // [16, q_dim]
    __nv_bfloat16* d_k = nullptr;          // [16, kv_dim]
    __nv_bfloat16* d_v = nullptr;          // [16, kv_dim]
    __nv_bfloat16* d_attn = nullptr;       // [16, q_dim]
    __nv_bfloat16* d_proj = nullptr;       // [16, H]
    __nv_bfloat16* d_mg = nullptr;         // [16, I]
    __nv_bfloat16* d_mu = nullptr;         // [16, I]
    __nv_bfloat16* d_h_out = nullptr;      // [16, H]
    float* d_prob = nullptr;               // [16] top-token probability per draft slot
    // Split attention: per-range (m, l, acc) of the ring attention, merged by k_df2_ring_attn_merge
    static const int max_split = 16;
    float* d_part_m = nullptr;             // [16, 16, n_heads]
    float* d_part_l = nullptr;             // [16, 16, n_heads]
    float* d_part_acc = nullptr;           // [16, 16, n_heads, head_dim]
    // [anchor_pos, kv_len] of the current draft, read on device by the RoPE and attention kernels
    int* d_params = nullptr;
    int* h_params = nullptr;               // pinned, 2 ints

    size_t wscratch_elems = 0;
    int kv_len = 0; // number of valid context positions ingested [0..kv_len-1]

    std::vector<void*> allocs;
    size_t vram_bytes = 0;

    // The NCX and shared proposal owners opt in. Do not consume
    // a legacy caller's CUDA launch status, even in a dual-path build.
#if defined(NCX_DFLASH2) || (defined(NEMOCHONK_FULL) && defined(NC_NANO_SHARED))
    bool checked_host = false, release_failed = false;
    void host_status(int code, const char* op) const {
        if (checked_host && code)
            throw std::runtime_error(std::string("DFlash2: ") + op + " failed: " + std::to_string(code));
    }
    void launch_status() const {
        if (checked_host) host_status(cudaGetLastError(), "kernel launch");
    }
    void release_status(int code, const char* op) noexcept {
        if (checked_host && code) {
            release_failed = true;
            std::fprintf(stderr, "[nc] DFlash2: %s failed: %d\n", op, code);
        }
    }
#else
    static void host_status(int, const char*) {}
    static void launch_status() {}
    static void release_status(int, const char*) {}
#endif
    void free_device(void* p) { release_status(cudaFree(p), "cudaFree"); }

    ~NcDFlash2() { free_all(); }

    void free_all() {
        if (cublas) { release_status(cublasDestroy(cublas), "cublasDestroy"); cublas = nullptr; }
        for (void* p : allocs) {
            if (p) free_device(p);
        }
        allocs.clear();
        layers.clear();
        fc_weight = hidden_norm = norm = nullptr;
        sel_hproj = sel_pred = sel_succ = d_sel_g = nullptr;
        d_cand_ids = nullptr; d_cand_vals = d_tail_ml = nullptr;
        has_selector = false;
        d_taps_chunk = d_ctx_tmp = d_ctx = d_k_ing = d_v_ing = nullptr;
        d_x = d_xn = d_dyn = d_c = d_q = d_k = d_v = d_attn = d_proj = d_mg = d_mu = d_h_out = nullptr;
        d_prob = nullptr;
        d_part_m = d_part_l = d_part_acc = nullptr;
        if (h_params) { release_status(cudaFreeHost(h_params), "cudaFreeHost"); h_params = nullptr; }
        d_params = nullptr;
        kv_len = 0;
        vram_bytes = 0;
        qmap.clear();
        q4map.clear();
        d_wscratch = nullptr;
        quant_mode = df15_q4::Mode::Legacy;
        df14_q8_count = 0;
        df14_q8_elems = 0;
        df15_q4_count = 0;
        df15_q4_elems = 0;
        loaded = false;
    }

    void reset() { kv_len = 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        T* ptr = nullptr;
        const size_t bytes = count * sizeof(T);
        cudaError_t ce = cudaMalloc(&ptr, bytes);
        if (ce != cudaSuccess) {
            err = std::string("NcDFlash2 cudaMalloc failed: ") + cudaGetErrorString(ce);
            return nullptr;
        }
        allocs.push_back(ptr);
        vram_bytes += bytes;
        return ptr;
    }

    bool load_tensor_bf16(const std::string& path, const strata::image::StFile& st, const char* name,
                          __nv_bfloat16*& dst, size_t expected_elems, std::string& err, bool allow_q8 = true) {
        auto it = st.tensors.find(name);
        const auto packed = st.tensors.find(std::string(name) + ".df15_q4_g64");
        if (packed != st.tensors.end()) {
            const auto& t = packed->second;
            const size_t n = expected_elems;
            const size_t codes = df15_q4::packed_bytes(n);
            const size_t scales = df15_q4::scale_count(n);
            const size_t bytes = codes + scales * sizeof(float);
            if (it != st.tensors.end() || !df15_q4::want_quantize_q4(quant_mode, allow_q8, name, n) ||
                t.dtype != "U8" || t.shape.size() != 1 || t.shape[0] != int64_t(bytes) ||
                t.end < t.begin || t.end - t.begin != bytes) {
                err = std::string("NcDFlash2: incompatible DF15 packed tensor or mode: ") + name;
                return false;
            }
            std::vector<unsigned char> host;
            err = strata::image::st_read_tensor(path, st, t, host);
            if (!err.empty()) return false;
            if (!df15_q4::valid_payload(host.data(), host.size(), n)) {
                err = std::string("NcDFlash2: invalid DF15 payload: ") + name;
                return false;
            }
            auto* qp = dev_alloc<uint8_t>(codes, err);
            auto* sp = qp ? dev_alloc<float>(scales, err) : nullptr;
            if (!sp) return false;
            if (cudaMemcpy(qp, host.data(), codes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(sp, host.data() + codes, scales * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = std::string("NcDFlash2: DF15 upload failed: ") + name;
                return false;
            }
            q4map[qp] = {sp, n};
            dst = reinterpret_cast<__nv_bfloat16*>(qp);
            ++df15_q4_count;
            df15_q4_elems += n;
            return true;
        }
        if (it == st.tensors.end()) {
            err = std::string("NcDFlash2: missing tensor ") + name;
            return false;
        }
        const auto& info = it->second;
        size_t n = 1;
        for (int64_t d : info.shape) {
            if (d <= 0 || n > SIZE_MAX / 2 / size_t(d)) {
                err = std::string("NcDFlash2: invalid shape for ") + name;
                return false;
            }
            n *= size_t(d);
        }
        if (expected_elems > 0 && n != expected_elems) {
            err = std::string("NcDFlash2: shape mismatch for ") + name;
            return false;
        }
        std::vector<unsigned char> host_buf;
        std::string rerr = strata::image::st_read_tensor(path, st, info, host_buf);
        if (!rerr.empty()) { err = rerr; return false; }
        if (info.dtype != "BF16" || host_buf.size() != 2 * n) {
            err = std::string("NcDFlash2: expected BF16 tensor ") + name;
            return false;
        }
        // DF15 unified decision (df15_q4_select.hpp): the Q8 helpers
        // reproduce the legacy rule exactly in Legacy mode and apply the
        // DF14 name scope in Q8 mlp/body modes; the Q4 helper applies the
        // same scope in Q4 modes. The paths are mutually exclusive by
        // construction (want_quantize_q8 is false in Q4 modes and vice
        // versa). Selective tensors (either kind) never grow d_wscratch.
        const bool want_q4 = df15_q4::want_quantize_q4(quant_mode, allow_q8, name, n);
        const bool want_q8 = df15_q4::want_quantize_q8(quant_mode, q8, allow_q8, name, n);
        if (want_q4) {
            // Every CUDA call on this path is status-checked; the BF16 temp
            // and the bad-flag allocation are freed on every exit path.
            __nv_bfloat16* tmp = nullptr;
            cudaError_t ce = cudaMalloc(&tmp, n * 2);
            if (ce != cudaSuccess) {
                err = std::string("NcDFlash2: q4 temp alloc failed: ") + cudaGetErrorString(ce);
                return false;
            }
            ce = cudaMemcpy(tmp, host_buf.data(), n * 2, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                free_device(tmp);
                err = std::string("NcDFlash2: q4 temp upload failed: ") + cudaGetErrorString(ce);
                return false;
            }
            uint8_t* qp = dev_alloc<uint8_t>(n / 2, err);
            float* sp = qp ? dev_alloc<float>(n / 64, err) : nullptr;
            if (!qp || !sp) { free_device(tmp); return false; }
            int* bad = nullptr;
            ce = cudaMalloc(&bad, sizeof(int));
            if (ce != cudaSuccess) {
                free_device(tmp);
                err = std::string("NcDFlash2: q4 bad-flag alloc failed: ") + cudaGetErrorString(ce);
                return false;
            }
            ce = cudaMemset(bad, 0, sizeof(int));
            if (ce != cudaSuccess) {
                free_device(bad);
                free_device(tmp);
                err = std::string("NcDFlash2: q4 bad-flag memset failed: ") + cudaGetErrorString(ce);
                return false;
            }
            const size_t ng = n / 64;
            k_df2_quant_q4_g64_opt<<<(unsigned)((ng + 255) / 256), 256>>>(tmp, qp, sp, ng, bad);
            ce = cudaGetLastError(); // launch status
            cudaError_t qe = ce;
            if (qe == cudaSuccess) qe = cudaDeviceSynchronize();
            int bad_host = 0;
            cudaError_t fe = cudaSuccess;
            if (qe == cudaSuccess)
                fe = cudaMemcpy(&bad_host, bad, sizeof(int), cudaMemcpyDeviceToHost);
            free_device(bad);
            free_device(tmp);
            if (qe != cudaSuccess) {
                err = std::string("NcDFlash2: q4 quantize kernel failed: ") + cudaGetErrorString(qe);
                return false;
            }
            if (fe != cudaSuccess) {
                err = std::string("NcDFlash2: q4 bad-flag readback failed: ") + cudaGetErrorString(fe);
                return false;
            }
            if (bad_host != 0) {
                err = std::string("NcDFlash2: DF15_Q4 quantization failed: non-finite BF16 weight in ") + name;
                return false;
            }
            q4map[qp] = {sp, n};
            dst = reinterpret_cast<__nv_bfloat16*>(qp);
            ++df15_q4_count;
            df15_q4_elems += n;
            return true;
        }
        if (want_q8) {
            // Same status discipline as the Q4 path: temp upload, launch and
            // sync are all checked, and the temp is freed on every path.
            __nv_bfloat16* tmp = nullptr;
            cudaError_t ce = cudaMalloc(&tmp, n * 2);
            if (ce != cudaSuccess) {
                err = std::string("NcDFlash2: q8 temp alloc failed: ") + cudaGetErrorString(ce);
                return false;
            }
            ce = cudaMemcpy(tmp, host_buf.data(), n * 2, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                free_device(tmp);
                err = std::string("NcDFlash2: q8 temp upload failed: ") + cudaGetErrorString(ce);
                return false;
            }
            int8_t* qp = dev_alloc<int8_t>(n, err);
            float* sp = qp ? dev_alloc<float>(n / 64, err) : nullptr;
            if (!qp || !sp) { free_device(tmp); return false; }
            const size_t ng = n / 64;
            k_df2_quant_q8_g64<<<(unsigned)((ng + 255) / 256), 256>>>(tmp, qp, sp, ng);
            ce = cudaGetLastError(); // launch status
            if (ce == cudaSuccess) ce = cudaDeviceSynchronize();
            free_device(tmp);
            if (ce != cudaSuccess) {
                err = std::string("NcDFlash2: q8 quantize kernel failed: ") + cudaGetErrorString(ce);
                return false;
            }
            qmap[qp] = {sp, n};
            dst = reinterpret_cast<__nv_bfloat16*>(qp);
            if (quant_mode == df15_q4::Mode::Legacy) {
                if (n > wscratch_elems) wscratch_elems = n;
            } else {
                ++df14_q8_count;
                df14_q8_elems += n;
            }
            return true;
        }
        dst = dev_alloc<__nv_bfloat16>(n, err);
        if (!dst) return false;
        cudaError_t ce = cudaMemcpy(dst, host_buf.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            err = std::string("NcDFlash2 cudaMemcpy failed: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // DF14/DF15 selective coverage check, run after fc + layer tensors load
    // and before loaded=true. Fails closed (returns false) unless exactly
    // the expected tensors are quantized in the active kind's map (the
    // other kind's map must be empty), each with its fused-kernel shape
    // (stored n == M*K elements, K % 512 == 0), fc and every k/v projection
    // stayed BF16, and no dequant scratch exists. Selector pointers are
    // checked separately in load() once the selector has loaded.
    bool validate_df15_coverage(std::string& err) {
        const bool is_q4_mode = df15_q4::is_q4(quant_mode);
        auto fail = [&](const std::string& m) {
            err = std::string("NcDFlash2: ") +
                  (is_q4_mode ? "DF15_Q4" : (quant_mode == df15_q4::Mode::Legacy ? "legacy" : "DF14_Q8")) +
                  " coverage check failed: " + m;
            return false;
        };
        if (quant_mode == df15_q4::Mode::Legacy) {
            if (!q4map.empty())
                return fail("legacy mode must not contain DF15 Q4 tensors (q4map non-empty)");
            return true;
        }
        char mbuf[256];
        if (block_size != 16)
            return fail("block_size != 16 (fused selective kernel is hardcoded to 16 rows)");
        const size_t expected = df15_q4::expected_count(quant_mode, n_layers);
        const size_t got_count = is_q4_mode ? df15_q4_count : df14_q8_count;
        if (got_count != expected) {
            std::snprintf(mbuf, sizeof(mbuf), "quantized %zu tensors, expected %zu",
                          got_count, expected);
            return fail(mbuf);
        }
        if (d_wscratch)
            return fail("selective mode must not allocate dequant scratch (d_wscratch != null)");
        if (is_q4_mode && !qmap.empty())
            return fail("Q4 mode must not contain Q8 tensors (qmap non-empty)");
        if (!is_q4_mode && !q4map.empty())
            return fail("Q8 mode must not contain Q4 tensors (q4map non-empty)");
        auto is_q8 = [&](const __nv_bfloat16* p) {
            return is_q4_mode ? (q4map.find((const void*)p) != q4map.end())
                              : (qmap.find((const void*)p) != qmap.end());
        };
        auto check_q8 = [&](const __nv_bfloat16* p, size_t m_out, int k_in,
                            const char* what) -> bool {
            auto it = is_q4_mode ? q4map.find((const void*)p) : qmap.find((const void*)p);
            auto it_end = is_q4_mode ? q4map.end() : qmap.end();
            if (it == it_end) return fail(std::string(what) + " was not quantized");
            if (!it->second.scale) return fail(std::string(what) + " has a null scale");
            if ((k_in % 512) != 0) return fail(std::string(what) + " K_in is not a multiple of 512");
            if (it->second.n != m_out * (size_t)k_in)
                return fail(std::string(what) + " stored element count != M_out*K_in");
            return true;
        };
        auto check_bf16 = [&](const __nv_bfloat16* p, const char* what) -> bool {
            if (is_q8(p)) return fail(std::string(what) + " must stay BF16 in selective mode");
            return true;
        };
        if (!check_bf16(fc_weight, "fc.weight")) return false;
        for (int l = 0; l < n_layers; ++l) {
            const auto& L = layers[(size_t)l];
            char lbuf[64];
            std::snprintf(lbuf, sizeof(lbuf), "layers.%d ", l);
            if (!check_bf16(L.wk, (std::string(lbuf) + "self_attn.k_proj.weight").c_str()) ||
                !check_bf16(L.wv, (std::string(lbuf) + "self_attn.v_proj.weight").c_str()))
                return false;
            if (!check_q8(L.wg, (size_t)I, H, (std::string(lbuf) + "mlp.gate_proj.weight").c_str()) ||
                !check_q8(L.wu, (size_t)I, H, (std::string(lbuf) + "mlp.up_proj.weight").c_str()) ||
                !check_q8(L.wd, (size_t)H, I, (std::string(lbuf) + "mlp.down_proj.weight").c_str()))
                return false;
            if (df15_q4::df14_tier(quant_mode) == df14_q8::Mode::Body) {
                if (!check_q8(L.wq, (size_t)q_dim, H, (std::string(lbuf) + "self_attn.q_proj.weight").c_str()) ||
                    !check_q8(L.wo, (size_t)H, q_dim, (std::string(lbuf) + "self_attn.o_proj.weight").c_str()) ||
                    !check_q8(L.conv_a_proj, (size_t)conv_dyn_dim, H,
                              (std::string(lbuf) + "attention_conv.kernel_projection.weight").c_str()) ||
                    !check_q8(L.conv_f_proj, (size_t)conv_dyn_dim, H,
                              (std::string(lbuf) + "mlp_conv.kernel_projection.weight").c_str()))
                    return false;
            }
        }
        return true;
    }

    // max_chunk: largest prefill chunk the engine will run; every token of a chunk is captured and ingested,
    // so the ingest staging buffers must hold the full chunk (not just the default 512).
    bool load(const std::string& dir, int gpu_dev_id, std::string& err, int max_chunk = 0) {
        free_all();
        dev_id = gpu_dev_id;
        max_ingest_chunk = std::max(512, max_chunk);
        if (cudaSetDevice(dev_id) != cudaSuccess || cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            err = "NcDFlash2: CUDA initialization failed";
            return false;
        }
        {
            // DF15 unified parse (df15_q4_select.hpp): DF15_Q4 and
            // DF14_Q8 are mutually exclusive; either one valid combined
            // with legacy Q8 on, or any invalid set value, fails closed
            // before any tensor is read. No overrides selects Q4 body.
            const df15_q4::Selection sel = df15_q4::parse(
                std::getenv("DF15_Q4"), std::getenv("DF14_Q8"),
                std::getenv("STRATA_NC_DF2_Q8"));
            if (!sel.ok) { err = sel.error; return false; }
            quant_mode = sel.mode;
            q8 = sel.legacy_q8;
        }
        qmap.clear();
        q4map.clear();
        wscratch_elems = 0;

        const std::string st_path = dir + "/model.safetensors";
        strata::image::StFile st;
        std::string oerr = strata::image::st_read_header(st_path, st);
        if (!oerr.empty()) { err = oerr; return false; }

        if (!load_tensor_bf16(st_path, st, "fc.weight", fc_weight, (size_t)H * (5 * H), err)) return false;
        if (!load_tensor_bf16(st_path, st, "hidden_norm.weight", hidden_norm, (size_t)H, err)) return false;
        if (!load_tensor_bf16(st_path, st, "norm.weight", norm, (size_t)H, err)) return false;

        layers.resize((size_t)n_layers);
        // The full_attention layer (no_rope_layer) attends over global_window taps, the others over sliding_window
        // (TensorFold dflash2_config.zig: global[4] = true, span 16384). STRATA_NC_DF2_GLOBAL=0 keeps 4096 everywhere.
        {
            const char* ge = std::getenv("STRATA_NC_DF2_GLOBAL");
            int longest = 0;
            for (int l = 0; l < n_layers; ++l) {
                layers[(size_t)l].window = (l == no_rope_layer && !(ge && std::atoi(ge) == 0)) ? global_window : sliding_window;
                longest = std::max(longest, layers[(size_t)l].window);
            }
            // No row older than the longest window survives a prefill.
            max_ingest_chunk = std::min(max_ingest_chunk, longest);
        }
        for (int l = 0; l < n_layers; ++l) {
            auto& L = layers[(size_t)l];
            char buf[128];
            auto ld = [&](const char* suffix, __nv_bfloat16*& ptr, size_t n) -> bool {
                std::snprintf(buf, sizeof(buf), "layers.%d.%s", l, suffix);
                return load_tensor_bf16(st_path, st, buf, ptr, n, err);
            };
            if (!ld("self_attn.q_proj.weight", L.wq, (size_t)q_dim * H)) return false;
            if (!ld("self_attn.k_proj.weight", L.wk, (size_t)kv_dim * H)) return false;
            if (!ld("self_attn.v_proj.weight", L.wv, (size_t)kv_dim * H)) return false;
            if (!ld("self_attn.o_proj.weight", L.wo, (size_t)H * q_dim)) return false;
            if (!ld("mlp.gate_proj.weight", L.wg, (size_t)I * H)) return false;
            if (!ld("mlp.up_proj.weight", L.wu, (size_t)I * H)) return false;
            if (!ld("mlp.down_proj.weight", L.wd, (size_t)H * I)) return false;
            if (!ld("input_layernorm.weight", L.attn_norm, (size_t)H)) return false;
            if (!ld("post_attention_layernorm.weight", L.post_norm, (size_t)H)) return false;
            if (!ld("self_attn.q_norm.weight", L.q_norm, (size_t)head_dim)) return false;
            if (!ld("self_attn.k_norm.weight", L.k_norm, (size_t)head_dim)) return false;
            if (!ld("attention_conv.kernel_projection.weight", L.conv_a_proj, (size_t)conv_dyn_dim * H)) return false;
            if (!ld("attention_conv.base_kernel", L.conv_a_base, (size_t)2 * 4 * H)) return false;
            if (!ld("mlp_conv.kernel_projection.weight", L.conv_f_proj, (size_t)conv_dyn_dim * H)) return false;
            if (!ld("mlp_conv.base_kernel", L.conv_f_base, (size_t)2 * 4 * H)) return false;
            if (!(L.k_ring = dev_alloc<__nv_bfloat16>((size_t)L.window * kv_dim, err))) return false;
            if (!(L.v_ring = dev_alloc<__nv_bfloat16>((size_t)L.window * kv_dim, err))) return false;
        }

        if (!validate_df15_coverage(err)) return false;

        // Legacy only: q8 is false in DF14/DF15 selective modes, so no BF16
        // dequantize workspace is allocated there (workspace_bytes=0 below).
        if (q8 && wscratch_elems > 0) {
            d_wscratch = dev_alloc<__nv_bfloat16>(wscratch_elems, err);
            if (!d_wscratch) return false;
        }
        d_taps_chunk = dev_alloc<__nv_bfloat16>((size_t)max_ingest_chunk * 5 * H, err);
        const size_t tile = std::min(ingest_tile, max_ingest_chunk);
        d_ctx_tmp    = dev_alloc<__nv_bfloat16>(tile * H, err);
        d_ctx        = dev_alloc<__nv_bfloat16>(tile * H, err);
        d_k_ing      = dev_alloc<__nv_bfloat16>(tile * kv_dim, err);
        d_v_ing      = dev_alloc<__nv_bfloat16>(tile * kv_dim, err);

        d_x     = dev_alloc<__nv_bfloat16>((size_t)block_size * H, err);
        d_xn    = dev_alloc<__nv_bfloat16>((size_t)block_size * H, err);
        d_dyn   = dev_alloc<__nv_bfloat16>((size_t)block_size * conv_dyn_dim, err);
        d_c     = dev_alloc<__nv_bfloat16>((size_t)block_size * H, err);
        d_q     = dev_alloc<__nv_bfloat16>((size_t)block_size * q_dim, err);
        d_k     = dev_alloc<__nv_bfloat16>((size_t)block_size * kv_dim, err);
        d_v     = dev_alloc<__nv_bfloat16>((size_t)block_size * kv_dim, err);
        d_attn  = dev_alloc<__nv_bfloat16>((size_t)block_size * q_dim, err);
        d_proj  = dev_alloc<__nv_bfloat16>((size_t)block_size * H, err);
        d_mg    = dev_alloc<__nv_bfloat16>((size_t)block_size * I, err);
        d_mu    = dev_alloc<__nv_bfloat16>((size_t)block_size * I, err);
        d_h_out = dev_alloc<__nv_bfloat16>((size_t)block_size * H, err);
        d_prob = dev_alloc<float>(16, err);
        d_part_m   = dev_alloc<float>((size_t)max_split * 16 * n_heads, err);
        d_part_l   = dev_alloc<float>((size_t)max_split * 16 * n_heads, err);
        d_part_acc = dev_alloc<float>((size_t)max_split * 16 * n_heads * head_dim, err);
        d_params = dev_alloc<int>(2, err);
        if (!d_params || cudaHostAlloc(&h_params, 2 * sizeof(int), cudaHostAllocMapped) != cudaSuccess) {
            err = "NcDFlash2: position parameter buffer alloc failed"; return false;
        }
        if (!d_taps_chunk || !d_ctx_tmp || !d_ctx || !d_k_ing || !d_v_ing ||
            !d_x || !d_xn || !d_dyn || !d_c || !d_q || !d_k || !d_v ||
            !d_attn || !d_proj || !d_mg || !d_mu || !d_h_out || !d_prob ||
            !d_part_m || !d_part_l || !d_part_acc) return false;

        // Optional CandidateSelector (loaded if present in model.safetensors and STRATA_NC_DF2_SEL != 0)
        const char* se = std::getenv("STRATA_NC_DF2_SEL");
        if ((!se || std::atoi(se) != 0) && st.tensors.count("candidate_selector.hidden_projection.weight")) {
            std::string serr;
            // The selector codebooks are read directly as BF16 by k_df2_bilinear_select (never through gemm_bf16 /
            // qmap/q4map), so they must stay BF16 when STRATA_NC_DF2_Q8=1. DF14/DF15 selective modes also keep
            // hidden_projection BF16 by name scope (df15_q4_select.hpp tiers), whatever its size.
            if (load_tensor_bf16(st_path, st, "candidate_selector.hidden_projection.weight", sel_hproj, (size_t)selector_rank * H, serr) &&
                load_tensor_bf16(st_path, st, "candidate_selector.predecessor_codebook", sel_pred, size_t(262144) * selector_rank, serr, false) &&
                load_tensor_bf16(st_path, st, "candidate_selector.successor_codebook", sel_succ, size_t(262144) * selector_rank, serr, false) &&
                (d_sel_g = dev_alloc<__nv_bfloat16>((size_t)16 * selector_rank, serr)) &&
                (d_cand_ids = dev_alloc<int32_t>(16 * 32, serr)) &&
                (d_cand_vals = dev_alloc<float>(16 * 32, serr)) &&
                (d_tail_ml = dev_alloc<float>(16 * 2, serr))) {
                has_selector = true;
            } else { err = serr; return false; }
        }
        if (!has_selector) { err = "DFlash2 chain requires a Nano candidate selector"; return false; }

        if (df15_q4::is_selective(quant_mode) && has_selector &&
            (qmap.count((const void*)sel_hproj) || qmap.count((const void*)sel_pred) ||
             qmap.count((const void*)sel_succ) || q4map.count((const void*)sel_hproj) ||
             q4map.count((const void*)sel_pred) || q4map.count((const void*)sel_succ))) {
            err = std::string("NcDFlash2: ") +
                  (df15_q4::is_q4(quant_mode) ? "DF15_Q4" : "DF14_Q8") +
                  " coverage check failed: a candidate_selector tensor "
                  "was quantized (selector must stay BF16)";
            return false;
        }

        loaded = true;
        std::fprintf(stderr, "[nc] Loaded DFlash2 drafter from %s (%.2f GiB VRAM, %d layers, block_size=%d, win=%d)\n",
                     dir.c_str(), (double)vram_bytes / (1024.0 * 1024.0 * 1024.0), n_layers, block_size, sliding_window);
        if (df15_q4::is_q8_selective(quant_mode)) {
            const size_t payload = df14_q8_elems + (df14_q8_elems / 64) * sizeof(float);
            std::fprintf(stderr,
                         "[nc] DFlash2 DF14_Q8=%s: quantized=%zu/%zu elems=%zu payload_bytes=%zu "
                         "(int8=%zu scales=%zu) bf16_bytes=%zu workspace_bytes=0 "
                         "shape_coverage=fused16(K%%512)\n",
                         quant_mode == df15_q4::Mode::Q8Mlp ? "mlp" : "body",
                         df14_q8_count, df15_q4::expected_count(quant_mode, n_layers),
                         df14_q8_elems, payload, df14_q8_elems,
                         (df14_q8_elems / 64) * sizeof(float), df14_q8_elems * 2);
        }
        if (df15_q4::is_q4(quant_mode)) {
            const size_t payload = df15_q4_elems / 2 + (df15_q4_elems / 64) * sizeof(float);
            std::fprintf(stderr,
                         "[nc] DFlash2 DF15_Q4=%s: quantized=%zu/%zu elems=%zu payload_bytes=%zu "
                         "(packed_q4=%zu scales=%zu) bf16_bytes=%zu workspace_bytes=0 "
                         "shape_coverage=fused16(K%%512)\n",
                         quant_mode == df15_q4::Mode::Q4Mlp ? "mlp" : "body",
                         df15_q4_count, df15_q4::expected_count(quant_mode, n_layers),
                         df15_q4_elems, payload, df15_q4_elems / 2,
                         (df15_q4_elems / 64) * sizeof(float), df15_q4_elems * 2);
        }
        return true;
    }

    void gemm_bf16(const __nv_bfloat16* W, const __nv_bfloat16* X, __nv_bfloat16* Y,
                   int M_out, int N_tok, int K_in, cudaStream_t stream) {
        host_status(cublasSetStream(cublas, stream), "cublasSetStream");
        if (df15_q4::is_q4(quant_mode)) {
            // DF15 selective Q4: a quantized weight may only run the fused
            // Q4 N=16 kernel. Any other shape aborts loudly instead of
            // dequantizing to scratch (there is none) or letting cuBLAS
            // read packed nibbles as BF16. A Q8-map hit here is cross-mode
            // contamination and also aborts.
            if (qmap.find((const void*)W) != qmap.end()) {
                std::fprintf(stderr,
                             "[nc] DFlash2 DF15_Q4 fatal: Q8-quantized weight dispatched "
                             "in Q4 mode (M_out=%d N_tok=%d K_in=%d)\n",
                             M_out, N_tok, K_in);
                std::fflush(stderr);
                std::abort();
            }
            auto it = q4map.find((const void*)W);
            if (it != q4map.end()) {
                std::string why;
                if (!df15_q4::fused_dispatch_ok_q4(block_size, N_tok, M_out, K_in,
                                                   it->second.n, it->second.scale != nullptr, &why)) {
                    std::fprintf(stderr,
                                 "[nc] DFlash2 DF15_Q4 fatal: refusing dispatch for quantized "
                                 "weight (M_out=%d N_tok=%d K_in=%d): %s\n",
                                 M_out, N_tok, K_in, why.c_str());
                    std::fflush(stderr);
                    std::abort();
                }
                k_df2_gemm_q4_g64_n16<<<(M_out + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W), it->second.scale, X, Y, M_out, K_in);
                launch_status();
                return;
            }
            // Not quantized (fc, k/v projections, selector, norms): BF16 cuBLAS below.
        } else if (df15_q4::is_q8_selective(quant_mode)) {
            // DF14 selective Q8 (retained control): same rule as DF14 --
            // fused N=16 only, abort on any other shape, never dequantize.
            if (q4map.find((const void*)W) != q4map.end()) {
                std::fprintf(stderr,
                             "[nc] DFlash2 DF14_Q8 fatal: Q4-quantized weight dispatched "
                             "in Q8 mode (M_out=%d N_tok=%d K_in=%d)\n",
                             M_out, N_tok, K_in);
                std::fflush(stderr);
                std::abort();
            }
            auto it = qmap.find((const void*)W);
            if (it != qmap.end()) {
                std::string why;
                if (!df14_q8::fused_dispatch_ok(block_size, N_tok, M_out, K_in,
                                                it->second.n, it->second.scale != nullptr, &why)) {
                    std::fprintf(stderr,
                                 "[nc] DFlash2 DF14_Q8 fatal: refusing dispatch for quantized "
                                 "weight (M_out=%d N_tok=%d K_in=%d): %s\n",
                                 M_out, N_tok, K_in, why.c_str());
                    std::fflush(stderr);
                    std::abort();
                }
                k_df2_gemm_q8_g64_n16<<<(M_out + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const int8_t*>(W), it->second.scale, X, Y, M_out, K_in);
                launch_status();
                return;
            }
            // Not quantized (fc, k/v projections, selector, norms): BF16 cuBLAS below.
        } else if (q8) {
            auto it = qmap.find((const void*)W);
            if (it != qmap.end()) {
                if (N_tok == 16 && (K_in & 511) == 0 && M_out > 0) {
                    k_df2_gemm_q8_g64_n16<<<(M_out + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const int8_t*>(W), it->second.scale, X, Y, M_out, K_in);
                    launch_status();
                    return;
                }
                if (!d_wscratch) {
                    std::fprintf(stderr,
                                 "[nc] DFlash2 fatal: legacy Q8 GEMM needs the dequantize "
                                 "workspace but d_wscratch is null (M_out=%d N_tok=%d K_in=%d)\n",
                                 M_out, N_tok, K_in);
                    std::fflush(stderr);
                    std::abort();
                }
                const size_t n = it->second.n;
                k_df2_dequant_q8_g64<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(
                    reinterpret_cast<const int8_t*>(W), it->second.scale, d_wscratch, n);
                launch_status();
                W = d_wscratch;
            }
        }
        float alpha = 1.0f, beta = 0.0f;
        host_status(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     M_out, N_tok, K_in,
                     &alpha,
                     W, CUDA_R_16BF, K_in,
                     X, CUDA_R_16BF, K_in,
                     &beta,
                     Y, CUDA_R_16BF, M_out,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "cublasGemmEx");
    }

    // Ingest n_cap captured taps (positions pos0 .. pos0 + n_cap - 1) into the 5-layer KV rings.
    // `taps` replaces d_taps_chunk (the gathered rows of an accepted tree path).
    void ingest(int n_cap, int pos0, cudaStream_t stream, const __nv_bfloat16* taps = nullptr) {
        if (n_cap <= 0) return;
        if (!taps) taps = d_taps_chunk;
        for (int off = 0; off < n_cap; off += ingest_tile) {
            const int n = std::min(ingest_tile, n_cap - off);
            gemm_bf16(fc_weight, taps + (size_t)off * 5 * H, d_ctx_tmp, H, n, 5 * H, stream);
            k_df2_rmsnorm_bf16<<<n, 256, 0, stream>>>(d_ctx_tmp, hidden_norm, d_ctx, n, H, rms_eps);
            launch_status();
            for (int l = 0; l < n_layers; ++l) {
                const auto& L = layers[(size_t)l];
                const int skip = std::max(0, n_cap - L.window - off);
                if (skip >= n) continue;
                // Keep the tile shape for GEMM. Trim only the final K/V writes
                // so the resulting positions have distinct ring addresses.
                gemm_bf16(L.wk, d_ctx, d_k_ing, kv_dim, n, H, stream);
                gemm_bf16(L.wv, d_ctx, d_v_ing, kv_dim, n, H, stream);
                const size_t first = (size_t)skip * kv_dim;
                const int rows = n - skip;
                k_df2_kv_ingest_write<<<dim3(rows, n_kv_heads), head_dim, 0, stream>>>(
                    d_k_ing + first, d_v_ing + first, L.k_norm, L.k_ring, L.v_ring,
                    rows, n_kv_heads, head_dim, pos0 + off + skip, L.window, rope_theta, rms_eps, l != no_rope_layer);
                launch_status();
            }
        }
        kv_len = pos0 + n_cap;
    }

    // Publish [anchor_pos, kv_len] for the next draft (before draft_body; outside a graph capture).
    void set_pos(int anchor_pos, cudaStream_t stream) {
        h_params[0] = anchor_pos;
        h_params[1] = kv_len;
        host_status(cudaMemcpyAsync(d_params, h_params, 2 * sizeof(int), cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(position)");
    }

    // Run 5-layer DFlash2 forward on d_x[0..block_size-1] (already filled with [embed(anchor), embed(mask)...]).
    // Output hidden states written to d_h_out[0..block_size-1] (ready for target lm_head).
    // Every launch has a fixed shape and the position comes from d_params, so the whole body can be captured
    // and replayed as one CUDA graph (Impl::run_segment) after a set_pos().
    void draft_body(cudaStream_t stream) {
        const int T = block_size;

        for (int l = 0; l < n_layers; ++l) {
            const auto& L = layers[(size_t)l];
            // Attention sublayer with 4-tap dynamic causal conv
            k_df2_rmsnorm_bf16<<<T, 256, 0, stream>>>(d_x, L.attn_norm, d_xn, T, H, rms_eps);
            launch_status();
            gemm_bf16(L.conv_a_proj, d_xn, d_dyn, conv_dyn_dim, T, H, stream);
            k_df2_conv4_pre<<<T, 256, 0, stream>>>(d_xn, d_dyn, L.conv_a_base, d_c, T, H, conv_group_size);
            launch_status();

            gemm_bf16(L.wq, d_c, d_q, q_dim, T, H, stream);
            gemm_bf16(L.wk, d_c, d_k, kv_dim, T, H, stream);
            gemm_bf16(L.wv, d_c, d_v, kv_dim, T, H, stream);

            bool rope = (l != no_rope_layer);
            k_df2_qk_norm_rope<<<dim3(T, n_heads + n_kv_heads), head_dim, 0, stream>>>(
                d_q, d_k, L.q_norm, L.k_norm, T, n_heads, n_kv_heads, head_dim, d_params, rope_theta, rms_eps, rope);
            launch_status();

            k_df2_ring_attn_part<<<dim3(T, n_heads, max_split), 128, 0, stream>>>(
                d_q, L.k_ring, L.v_ring, d_k, d_v, d_part_m, d_part_l, d_part_acc,
                T, d_params, L.window, max_split, n_heads, n_kv_heads, head_dim);
            launch_status();
            k_df2_ring_attn_merge<<<dim3(T, n_heads), head_dim, 0, stream>>>(
                d_part_m, d_part_l, d_part_acc, d_attn, T, max_split, n_heads, head_dim);
            launch_status();

            gemm_bf16(L.wo, d_attn, d_proj, H, T, q_dim, stream);
            k_df2_conv4_post_add<<<T, 256, 0, stream>>>(d_proj, d_dyn, L.conv_a_base, d_x, T, H, conv_group_size);
            launch_status();

            // MLP sublayer with 4-tap dynamic causal conv
            k_df2_rmsnorm_bf16<<<T, 256, 0, stream>>>(d_x, L.post_norm, d_xn, T, H, rms_eps);
            launch_status();
            gemm_bf16(L.conv_f_proj, d_xn, d_dyn, conv_dyn_dim, T, H, stream);
            k_df2_conv4_pre<<<T, 256, 0, stream>>>(d_xn, d_dyn, L.conv_f_base, d_c, T, H, conv_group_size);
            launch_status();

            gemm_bf16(L.wg, d_c, d_mg, I, T, H, stream);
            gemm_bf16(L.wu, d_c, d_mu, I, T, H, stream);
            k_df2_swiglu<<<(T * I + 255) / 256, 256, 0, stream>>>(d_mg, d_mu, d_mg, T * I);
            launch_status();
            gemm_bf16(L.wd, d_mg, d_proj, H, T, I, stream);
            k_df2_conv4_post_add<<<T, 256, 0, stream>>>(d_proj, d_dyn, L.conv_f_base, d_x, T, H, conv_group_size);
            launch_status();
        }

        // Final norm -> d_h_out[0..T-1]
        k_df2_rmsnorm_bf16<<<T, 256, 0, stream>>>(d_x, norm, d_h_out, T, H, rms_eps);
        launch_status();
    }
};

} // namespace strata::nemochonk
