// Exact prefill selection on Ada. A bad sample can cost time, never a winner.
#pragma once

namespace ncx::dsapp {

constexpr int SIEVE_K = 2048, SIEVE_WORDS = 6400;

// Keep the same scratch budget and default 8192-key pilot at both depths.
// The first three words hold cutoff, tie limit and uncapped count.
// At 1M, 256 chunk descriptors need four more words before the IDs.
template<bool Long>
struct SieveLayout {
    static constexpr int chunks = Long ? 256 : 128;
    static constexpr int ids = Long ? 260 : 256;
    static constexpr int cap = SIEVE_WORDS - ids;
    static constexpr int step = Long ? 128 : 64;
    static constexpr int shift = Long ? 25 : 26;
    static_assert(3 + chunks <= ids && chunks * 4096 == step * 8192);

    // Dense replay must populate every row that finish will rescan.
    static __device__ __forceinline__ bool accepts(uint32_t n) {
        return n >= SIEVE_K && n <= cap;
    }
};

__device__ __forceinline__ uint32_t sieve_exclusive(uint32_t n, uint32_t* sums) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t inc = warp_inc_scan(n, lane);
    if (lane == 31) sums[warp] = inc;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) if (i < warp) inc += sums[i];
    return inc - n;
}

// Each warp owns R consecutive stripes of 32 keys. Select by the same
// unsigned FP32 ordering as the original selector. Rank is one-based.
template<int R, int Step = 64, bool RadixCut = false>
__device__ __forceinline__ uint32_t sieve_kth(const uint32_t (&keys)[R], int first, int n, uint32_t& rank,
                                             uint32_t& last) {
    const int tid = threadIdx.x;
    __shared__ uint32_t hist[2048], groups[256], bin, rem, cnt;
    uint32_t prefix = 0, mask = 0;
    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const int m = pass == 2 ? 1023 : 2047;
        for (int j = tid; j <= m; j += 256) hist[j] = 0;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < R; ++i)
            if (first + 32*i < n && (keys[i] & mask) == prefix)
                atomicAdd(hist + ((keys[i] >> shift) & m), 1u);
        __syncthreads();
        if (pass == 2) find_bin_desc<1024>(hist, groups, tid, rank, bin, rem, cnt);
        else find_bin_desc<2048>(hist, groups, tid, rank, bin, rem, cnt);
        prefix |= bin << shift;
        rank = rem;
        if constexpr (RadixCut) {
            // The entire second-digit bin wins. Its zero-extended prefix
            // admits all higher suffixes and rank covers every exact tie.
            // find_bin_desc has published the same rem and cnt to the CTA.
            if (pass == 1 && rank == cnt) return prefix;
        }
        mask |= uint32_t(m) << shift;
    }
    if constexpr (R == 32 || R == 64) {
        // For e.g. a flat row, approximate rank by position within the
        // cutoff ties. Map the full pilot to 2048 bins at either density.
        constexpr int strata = 256 * R / 2048;
        if (cnt > 1) {
            for (int j = tid; j < 2048; j += 256) hist[j] = 0;
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < R; ++i)
                if (first + 32*i < n && keys[i] == prefix)
                    atomicAdd(hist + 2047 - (first + 32*i)/strata, 1u);
            __syncthreads();
            find_bin_desc<2048>(hist, groups, tid, rank, bin, rem, cnt);
            last = (2048 - bin) * (strata * Step) - 1;
        }
    }
    return prefix;
}

template<bool Bitmap, bool Long, int R = 32>
__global__ void __launch_bounds__(256) k_sieve_sample(
    const float* scores, int stride, int pos, uint32_t* scratch) {
    static_assert(R == 32 || (R == 64 && Bitmap && !Long));
    using Layout = SieveLayout<Long>;
    const int t = blockIdx.x, end = pos + t + 1;
    const int first = threadIdx.x / 32 * (R * 32) + threadIdx.x % 32;
    const float* s = scores + (size_t)t * stride;
    // The packed pilot samples only slabs complete before the first query.
    const int n = (Bitmap ? pos : end) / Layout::step;
    uint32_t keys[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const int b = first + i * 32;
        if constexpr (Bitmap) {
            keys[i] = b < n ? ord_u32(__ldg(s + b)) : 0;
        } else {
            const uint32_t salt = b * 0x9e3779b9u + (end - 1) * 0x85ebca6bu;
            keys[i] = b < n ? ord_u32(__ldg(s + Layout::step*b + (salt >> Layout::shift))) : 0;
        }
    }
    // Aim for 4096 survivors. The next kernel still checks every key.
    uint32_t rank = 4096 / Layout::step, last = end - 1;
    const uint32_t cut = sieve_kth<R, Layout::step>(keys, first, n, rank, last);
    if (!threadIdx.x) {
        uint32_t* row = scratch + t * SIEVE_WORDS;
        row[0] = cut; row[1] = last; row[2] = 0;
    }
}

template<bool Bitmap, bool Long>
__global__ void __launch_bounds__(256) k_sieve_collect(
    const float* scores, int stride, int pos, uint32_t* scratch) {
    using Layout = SieveLayout<Long>;
    const int t = blockIdx.y, c = blockIdx.x, tid = threadIdx.x, lane = tid % 32;
    const int start = 4096*c + 512*(tid/32);
    uint32_t* row = scratch + t * SIEVE_WORDS;
    uint32_t bits = 0;
    if constexpr (Bitmap) {
        const int j = 4096*c + 16*tid;
        if (j <= pos + t) {
            // Four adjacent producer lanes cover rows r and r+8. The producer
            // clears noncausal bits and packs the four strips in reverse order.
            const int slabs = (stride + 63)/64;
            const int q = ((t >> 4)*slabs + (j >> 6))*8 + (t & 7);
            const uint4 v = reinterpret_cast<const uint4*>(scores)[q];
            const int d = 16*((t >> 3) & 1) + 2*(3 - (tid & 3));
            bits =  ((v.x >> d) & 0x303u)
                 | (((v.y >> d) & 0x303u) << 2)
                 | (((v.z >> d) & 0x303u) << 4)
                 | (((v.w >> d) & 0x303u) << 6);
        }
    } else {
        const float* s = scores + (size_t)t * stride;
        const uint32_t cut = row[0], last = row[1];
        // Striped reads; each pair of lanes retains opposite halves of a
        // ballot. Thus lane i can emit its own 16 consecutive IDs in order.
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int j = start + i*32 + lane;
            bool keep = false;
            if (j <= pos + t) {
                const uint32_t key = ord_u32(__ldg(s + j));
                keep = key > cut || (key == cut && uint32_t(j) <= last);
            }
            const uint32_t vote = __ballot_sync(0xffffffffu, keep);
            if (i == lane/2) bits = vote;
        }
        bits = (bits >> ((lane & 1)*16)) & 0xffffu;
    }
    __shared__ uint32_t sums[8], base;
    const uint32_t count = __popc(bits), before = sieve_exclusive(count, sums);
    if (tid == 255) {
        const uint32_t len = before + count;
        base = len ? atomicAdd(row + 2, len) : 0;
        row[3 + c] = (base << 16) | len;
    }
    __syncthreads();
    uint32_t j = base + before;
    for (; bits && j < Layout::cap; bits &= bits - 1)
        row[Layout::ids + j++] = start + 16*lane + __ffs(bits) - 1;
}

template<bool Long, bool RadixCut>
__device__ __forceinline__ void sieve_finish_row(
    const float* scores, int stride, int32_t* out, int pos, const uint32_t* scratch) {
    using Layout = SieveLayout<Long>;
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const uint32_t* row = scratch + t * SIEVE_WORDS;
    const int n = row[2];
    // The admitted set is an entire prefix of (score descending, ID
    // ascending). Outside these bounds ignore it, including partial writes.
    if (!Layout::accepts(n)) {
        topk_det_fast_row(scores, stride, out, pos, SIEVE_K);
        return;
    }
    // Reassemble by logical chunk number, not atomic reservation order.
    __shared__ uint32_t sums[8], ids[Layout::cap];
    __shared__ int delta[Layout::chunks];
    const int chunks = (pos + t + 4096) / 4096;
    const uint32_t desc = tid < chunks ? row[3 + tid] : 0;
    const int logical = sieve_exclusive(desc & 0xffffu, sums);
    if (tid < chunks) delta[tid] = logical - int(desc >> 16);
    __syncthreads();
    for (int j = tid; j < n; j += 256) {
        const int id = row[Layout::ids + j];
        ids[j + delta[id / 4096]] = id;
    }
    __syncthreads();
    constexpr int R = (Layout::cap + 255) / 256;
    const int first = warp * R * 32 + lane;
    const float* s = scores + (size_t)t * stride;
    uint32_t keys[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const int j = first + 32*i;
        keys[i] = j < n ? ord_u32(__ldg(s + ids[j])) : 0;
    }
    uint32_t need = SIEVE_K, unused = 0;
    const uint32_t cut = sieve_kth<R, Layout::step, RadixCut>(keys, first, n, need, unused);
    // One lane per 32-ID stripe. A single packed scan gives both the
    // exact number of preceding winners and the tie budget already used.
    uint32_t gt = 0, eq = 0;
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const bool live = first + 32*i < n;
        const uint32_t a = __ballot_sync(0xffffffffu, live && keys[i] > cut);
        const uint32_t b = __ballot_sync(0xffffffffu, live && keys[i] == cut);
        if (lane == i) { gt = a; eq = b; }
    }
    const uint32_t prior = sieve_exclusive(__popc(gt) | (uint32_t(__popc(eq)) << 16), sums);
    const uint32_t used = min(prior >> 16, need);
    uint32_t dst = (prior & 0xffffu) + used;
    for (uint32_t i = used; eq && i < need; ++i, eq &= eq - 1) gt |= eq & -eq;
    for (; gt; gt &= gt - 1)
        out[(size_t)t*SIEVE_K + dst++] = ids[(warp*R + lane)*32 + __ffs(gt) - 1];
}

template<bool Long>
__global__ void __launch_bounds__(256) k_sieve_finish(
    const float* scores, int stride, int32_t* out, int pos, const uint32_t* scratch) {
    sieve_finish_row<Long, false>(scores, stride, out, pos, scratch);
}

#if defined(__linux__) && defined(__NVCC__) && defined(__CUDA_ARCH_LIST__)
__global__ void __launch_bounds__(256) k_sieve_finish_cut(
    const float* scores, int stride, int32_t* out, int pos, const uint32_t* scratch) {
    sieve_finish_row<false, true>(scores, stride, out, pos, scratch);
}
#endif

} // namespace ncx::dsapp

namespace ncx {
template<bool Long>
static bool topk_sieve(const float* scores, int stride, int32_t* out, int pos, int T, int k,
                       uint32_t* scratch, size_t words, int sm, cudaStream_t st) {
    using namespace dsapp;
    if (sm != 89 || k != SIEVE_K || T <= 8 || T > 128 ||
        pos < (Long ? 524288 : 16384) || pos > SieveLayout<Long>::chunks * 4096 - T ||
        stride < pos + T || !scratch || words < (size_t)T*SIEVE_WORDS) return false;
    k_sieve_sample<false, Long><<<T, 256, 0, st>>>(scores, stride, pos, scratch);
    k_sieve_collect<false, Long><<<dim3((pos + T + 4095)/4096, T), 256, 0, st>>>(scores, stride, pos, scratch);
    k_sieve_finish<Long><<<T, 256, 0, st>>>(scores, stride, out, pos, scratch);
    return true;
}

bool launch_topk_sieve(const float* scores, int stride, int32_t* out, int pos, int T, int k,
                       uint32_t* scratch, size_t words, int sm, cudaStream_t st) {
    return topk_sieve<false>(scores, stride, out, pos, T, k, scratch, words, sm, st);
}

bool launch_topk_sieve_long(const float* scores, int stride, int32_t* out, int pos, int T, int k,
                            uint32_t* scratch, size_t words, int sm, cudaStream_t st) {
    return topk_sieve<true>(scores, stride, out, pos, T, k, scratch, words, sm, st);
}
} // namespace ncx
