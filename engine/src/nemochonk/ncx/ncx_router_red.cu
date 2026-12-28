// Nano Ultra target router. Compile separately with the same fast math as nc_kernels.cu.
#include "ncx_kernels.hpp"
#include "nc_pdl.cuh"
#include "nc_router_math.cuh"

namespace ncx {
using namespace strata::nemochonk;

constexpr int router_archs[] = {__CUDA_ARCH_LIST__};
static_assert(sizeof(router_archs) == sizeof(int) && router_archs[0] == 890);

__device__ __forceinline__ unsigned router_rank(float key) {
    // Float comparisons in the core tie both signs of zero (including flushed subnormals).
    // Sanitization makes -FLT_MAX the minimum valid key, rank 0x00800000. Reserve 0 for removal.
    unsigned u = __float_as_uint(nc_sanitize_router_key(key));
    if ((u & 0x7fffffffu) < 0x00800000u) u = 0;
    return (u >> 31) ? ~u : (u ^ 0x80000000u);
}

__global__ void k_router_red_512x10(const float* __restrict__ logits, const float* __restrict__ biases,
                                   int32_t* __restrict__ ids, float* __restrict__ weights, float routed_scale) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float b0 = biases ? biases[tid] : 0.0f;
    float b1 = biases ? biases[tid + 256] : 0.0f;
    if (nc_f32_isnan_bits(b0)) b0 = 0.0f;
    if (nc_f32_isnan_bits(b1)) b1 = 0.0f;
    ncpdl::trigger();
    ncpdl::wait();

    const float* row = logits + blockIdx.x * 512;
    const float p0 = nc_safe_sigmoid(row[tid]);
    const float p1 = nc_safe_sigmoid(row[tid + 256]);
    unsigned r0 = router_rank(p0 + b0), r1 = router_rank(p1 + b1);

    // Alternate banks so a fast warp can't overwrite another warp's current finalists.
    __shared__ uint2 finalists[2][8];
    __shared__ float scores[2][8], selected[10];
    constexpr unsigned mask = 0xffffffffu;
    float sum = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < 10; ++k) {
        // Each warp starts with 64 candidates, and only one block winner leaves per round.
        const unsigned best = __reduce_max_sync(mask, max(r0, r1));
        const int id = __reduce_min_sync(mask, r0 == best ? tid : r1 == best ? tid + 256 : 512);
        const float score = __shfl_sync(mask, id < 256 ? p0 : p1, id & 31);
        const int bank = k & 1;
        if (!lane) {
            finalists[bank][warp] = make_uint2(best, id);
            scores[bank][warp] = score;
        }
        __syncthreads();

        // Every warp independently obtains the block winner. Repeated lanes are harmless for max/min.
        const uint2 f = finalists[bank][lane & 7];
        const unsigned top = __reduce_max_sync(mask, f.x);
        const unsigned winner = __reduce_min_sync(mask, f.x == top ? f.y : 512u);
        if (!tid) {
            ids[blockIdx.x * 10 + k] = winner;
            const float p = scores[bank][(winner >> 5) & 7];
            selected[k] = p;
            sum += p;
        }
        if (winner == tid) r0 = 0;
        if (winner == tid + 256) r1 = 0;
    }
    if (!tid) {
        const float inv = sum > 0.0f ? routed_scale / sum : 0.0f;
        for (int k = 0; k < 10; ++k) weights[blockIdx.x * 10 + k] = selected[k] * inv;
    }
}

void launch_router_red_512x10(const float* logits, const float* biases, int32_t* ids, float* weights,
                            int T, float routed_scale, cudaStream_t st) {
    ncpdl::launch(k_router_red_512x10, dim3(T), dim3(256), 0, st, logits, biases, ids, weights, routed_scale);
}
}  // namespace ncx
