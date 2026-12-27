// Exact prefill selection on Ada. A bad sample can cost time, never a winner.
#pragma once

namespace ncx::dsapp {

// One row in the existing selector scratch: cutoff, inclusive tie limit,
// uncapped population, 128 chunk descriptors, padding, then just the IDs.
constexpr int SIEVE_CAP = 6144, SIEVE_IDS = 256;
constexpr int SIEVE_WORDS = SIEVE_IDS + SIEVE_CAP;

__device__ __forceinline__ uint32_t sieve_exclusive(uint32_t n, uint32_t* sums) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t inc = warp_inc_scan(n, lane);
    if (lane == 31) sums[warp] = inc;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) if (i < warp) inc += sums[i];
    return inc - n;
}

template<bool Parallel, int Bins>
__device__ __forceinline__ void sieve_find_bin(const uint32_t* hist, uint32_t* groups, int tid, uint32_t rank,
                                              uint32_t& bin, uint32_t& rem, uint32_t& cnt) {
    if constexpr (!Parallel) {
        find_bin_desc<Bins>(hist, groups, tid, rank, bin, rem, cnt);
    } else {
        constexpr int width = Bins / 256;
        const int hi = Bins - 1 - tid * width;
        uint32_t total = 0;
        #pragma unroll
        for (int i = 0; i < width; ++i) total += hist[hi - i];
        const uint32_t before = sieve_exclusive(total, groups);
        // Descending groups partition one-based ranks into (before, before + total].
        if (before < rank && rank <= before + total) {
            rank -= before;
            #pragma unroll
            for (int i = 0; i < width; ++i) {
                const uint32_t c = hist[hi - i];
                if (rank <= c) { bin = hi - i; rem = rank; cnt = c; break; }
                rank -= c;
            }
        }
        __syncthreads();
    }
}

// Each warp owns R consecutive stripes of 32 keys. Select by the same
// unsigned FP32 ordering as the original selector. Rank is one-based.
template<bool Parallel, int R>
__device__ __forceinline__ uint32_t sieve_kth(const uint32_t (&keys)[R], int first, int n, uint32_t& rank,
                                             uint32_t& last) {
    const int tid = threadIdx.x;
    __shared__ uint32_t hist[2048], groups[Parallel ? 8 : 256], bin, rem, cnt;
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
        if (pass == 2) sieve_find_bin<Parallel, 1024>(hist, groups, tid, rank, bin, rem, cnt);
        else sieve_find_bin<Parallel, 2048>(hist, groups, tid, rank, bin, rem, cnt);
        prefix |= bin << shift;
        rank = rem;
        mask |= uint32_t(m) << shift;
    }
    if constexpr (R == 32) {
        // For e.g. a flat row, approximate rank by position within the
        // cutoff ties. A 256-ID group contains four sampling strata.
        if (cnt > 1) {
            for (int j = tid; j < 2048; j += 256) hist[j] = 0;
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < R; ++i)
                if (first + 32*i < n && keys[i] == prefix)
                    atomicAdd(hist + 2047 - (first + 32*i)/4, 1u);
            __syncthreads();
            sieve_find_bin<Parallel, 2048>(hist, groups, tid, rank, bin, rem, cnt);
            last = (2048 - bin) * 256 - 1;
        }
    }
    return prefix;
}

template<bool Parallel, int K>
__global__ void __launch_bounds__(256) k_sieve_sample(
    const float* scores, int stride, int pos, uint32_t* scratch) {
    const int t = blockIdx.x, end = pos + t + 1;
    const int first = threadIdx.x / 32 * 1024 + threadIdx.x % 32;
    const float* s = scores + (size_t)t * stride;
    uint32_t keys[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int b = first + i * 32;
        const uint32_t salt = b * 0x9e3779b9u + (end - 1) * 0x85ebca6bu;
        keys[i] = b < end/64 ? ord_u32(__ldg(s + 64*b + (salt >> 26))) : 0;
    }
    // One sample per 64: aim midway between K and capacity (rank 64 or 80).
    // The next kernel checks every key.
    uint32_t rank = (K + SIEVE_CAP) / (2 * 64), last = end - 1;
    const uint32_t cut = sieve_kth<Parallel>(keys, first, end/64, rank, last);
    if (!threadIdx.x) {
        uint32_t* row = scratch + t * SIEVE_WORDS;
        row[0] = cut; row[1] = last; row[2] = 0;
    }
}

__global__ void __launch_bounds__(256) k_sieve_collect(
    const float* scores, int stride, int pos, uint32_t* scratch) {
    const int t = blockIdx.y, c = blockIdx.x, tid = threadIdx.x, lane = tid % 32;
    const int start = 4096*c + 512*(tid/32);
    const float* s = scores + (size_t)t * stride;
    uint32_t* row = scratch + t * SIEVE_WORDS;
    const uint32_t cut = row[0], last = row[1];
    // Striped reads; each pair of lanes retains opposite halves of a
    // ballot. Thus lane i can emit its own 16 consecutive IDs in order.
    uint32_t bits = 0;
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
    __shared__ uint32_t sums[8], base;
    const uint32_t count = __popc(bits), before = sieve_exclusive(count, sums);
    if (tid == 255) {
        const uint32_t len = before + count;
        base = len ? atomicAdd(row + 2, len) : 0;
        row[3 + c] = (base << 16) | len;
    }
    __syncthreads();
    uint32_t j = base + before;
    for (; bits && j < SIEVE_CAP; bits &= bits - 1)
        row[SIEVE_IDS + j++] = start + 16*lane + __ffs(bits) - 1;
}

template<bool Parallel, int K>
__global__ void __launch_bounds__(256) k_sieve_finish(
    const float* scores, int stride, int32_t* out, int pos, const uint32_t* scratch) {
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const uint32_t* row = scratch + t * SIEVE_WORDS;
    const int n = row[2];
    // The admitted set is an entire prefix of (score descending, ID
    // ascending). Outside these bounds ignore it, including partial writes.
    if (n < K || n > SIEVE_CAP) {
        topk_det_fast_row(scores, stride, out, pos, K);
        return;
    }
    // Reassemble by logical chunk number, not atomic reservation order.
    __shared__ uint32_t sums[8], ids[SIEVE_CAP];
    __shared__ int delta[128];
    const int chunks = (pos + t + 4096) / 4096;
    const uint32_t desc = tid < chunks ? row[3 + tid] : 0;
    const int logical = sieve_exclusive(desc & 0xffffu, sums);
    if (tid < chunks) delta[tid] = logical - int(desc >> 16);
    __syncthreads();
    for (int j = tid; j < n; j += 256) {
        const int id = row[SIEVE_IDS + j];
        ids[j + delta[id / 4096]] = id;
    }
    __syncthreads();
    constexpr int R = SIEVE_CAP / 256;
    const int first = warp * R * 32 + lane;
    const float* s = scores + (size_t)t * stride;
    uint32_t keys[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const int j = first + 32*i;
        keys[i] = j < n ? ord_u32(__ldg(s + ids[j])) : 0;
    }
    uint32_t need = K, unused = 0;
    const uint32_t cut = sieve_kth<Parallel>(keys, first, n, need, unused);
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
        out[(size_t)t*K + dst++] = ids[(warp*R + lane)*32 + __ffs(gt) - 1];
}

template<bool Parallel, int K>
static void launch_sieve_k(const float* scores, int stride, int32_t* out, int pos, int T,
                           uint32_t* scratch, cudaStream_t st) {
    k_sieve_sample<Parallel, K><<<T, 256, 0, st>>>(scores, stride, pos, scratch);
    k_sieve_collect<<<dim3((pos + T + 4095)/4096, T), 256, 0, st>>>(scores, stride, pos, scratch);
    k_sieve_finish<Parallel, K><<<T, 256, 0, st>>>(scores, stride, out, pos, scratch);
}

template<bool Parallel>
static bool launch_sieve(const float* scores, int stride, int32_t* out, int pos, int T, int k,
                         uint32_t* scratch, size_t words, int sm, cudaStream_t st) {
    if (sm != 89 || T <= 8 || T > 128 || pos < 16384 || pos > 524288 - T ||
        stride < pos + T || !scratch || words < (size_t)T*SIEVE_WORDS) return false;
    if (k == 2048) launch_sieve_k<Parallel, 2048>(scores, stride, out, pos, T, scratch, st);
    else if (k == 4096) launch_sieve_k<Parallel, 4096>(scores, stride, out, pos, T, scratch, st);
    else return false;
    return true;
}

} // namespace ncx::dsapp

namespace ncx {
bool launch_topk_sieve(const float* scores, int stride, int32_t* out, int pos, int T, int k,
                       uint32_t* scratch, size_t words, int sm, cudaStream_t st) {
    return dsapp::launch_sieve<false>(scores, stride, out, pos, T, k, scratch, words, sm, st);
}

bool launch_topk_rank(const float* scores, int stride, int32_t* out, int pos, int T, int k,
                      uint32_t* scratch, size_t words, int sm, cudaStream_t st) {
    return dsapp::launch_sieve<true>(scores, stride, out, pos, T, k, scratch, words, sm, st);
}
} // namespace ncx
