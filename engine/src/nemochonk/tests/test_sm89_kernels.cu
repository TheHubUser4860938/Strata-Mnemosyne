// engine/src/nemochonk/tests/test_sm89_kernels.cu - Phase 2 standalone sm_89 micro-kernel sandbox.
//
// Nothing here is wired into the engine forward pass. Each test verifies
// against an FP64/host oracle BEFORE any Phase 3 integration, and every
// device kernel must pass the PTXAS zero-spill gate (tools/check_ptxas_spills.py).
//
// Usage: test_sm89_kernels [2a|unpack|probe|2b|2c|all]   (exit != 0 on failure)
#include "../nc_sm89_ada.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

using std::uint32_t;
using std::uint64_t;
using std::uint8_t;

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t e_ = (expr);                                                \
        if (e_ != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(e_));                              \
            std::exit(2);                                                       \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------- host refs
static uint32_t g_lcg = 12345u;
static uint32_t lcg_u32()
{
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return g_lcg >> 8;
}

static double e4m3_to_f64(uint32_t byte)
{
    const uint32_t s = (byte >> 7) & 1u, e = (byte >> 3) & 0xFu, m = byte & 7u;
    double v = (e == 0) ? (m * 0.001953125) : (1.0 + m * 0.125) * std::ldexp(1.0, (int)e - 7);  // subnormal m/8*2^-6 = m/512
    return s ? -v : v;
}

static double e2m1_to_f64(uint32_t nib)
{
    static constexpr double MAG[8] = {0., .5, 1., 1.5, 2., 3., 4., 6.};
    const double v = MAG[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static double e8m0_to_f64(uint32_t e)
{
    if (e == 0) return 0.0;
    if (e == 0xFFu) return HUGE_VAL;
    return std::ldexp(1.0, (int)e - 127);
}

static uint32_t e2m1_expected_e4m3(uint32_t nib)
{
    static constexpr uint32_t MAG[8] = {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C};
    return MAG[nib & 7u] | ((nib & 8u) ? 0x80u : 0u);
}

// ------------------------------------------------------------- 2A: streaming
template <bool STREAM>
__global__ void k_stream_sum(const uint4* __restrict__ p, uint64_t n4,
                             int passes, uint64_t* __restrict__ out)
{
    // Contiguous chunk per block (grid-stride interleave measured 3x worse:
    // poor DRAM row locality) + four accumulator chains + 4-wide unroll.
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    const uint64_t chunk = (n4 + gridDim.x - 1) / gridDim.x;
    const uint64_t start = (uint64_t)blockIdx.x * chunk;
    const uint64_t end = (start + chunk < n4) ? start + chunk : n4;
    const uint64_t stride = blockDim.x;
    for (int pass = 0; pass < passes; ++pass) {
        uint64_t i = start + threadIdx.x;
        for (; i + 3 * stride < end; i += 4 * stride) {
            const uint4 v0 = STREAM ? __ldcs(p + i) : __ldg(p + i);
            const uint4 v1 = STREAM ? __ldcs(p + i + stride) : __ldg(p + i + stride);
            const uint4 v2 = STREAM ? __ldcs(p + i + 2 * stride) : __ldg(p + i + 2 * stride);
            const uint4 v3 = STREAM ? __ldcs(p + i + 3 * stride) : __ldg(p + i + 3 * stride);
            a0 += (uint64_t)(v0.x + v0.y + v0.z + v0.w);
            a1 += (uint64_t)(v1.x + v1.y + v1.z + v1.w);
            a2 += (uint64_t)(v2.x + v2.y + v2.z + v2.w);
            a3 += (uint64_t)(v3.x + v3.y + v3.z + v3.w);
        }
        for (; i < end; i += stride) {
            const uint4 v = STREAM ? __ldcs(p + i) : __ldg(p + i);
            a0 += (uint64_t)(v.x + v.y + v.z + v.w);
        }
    }
    const uint64_t acc = a0 + a1 + a2 + a3;
    if (acc == 0xdeadbeefcafeull) out[0] = acc; // never true: keeps loads alive
}

// Hot-buffer reader for the L2-residency test: reads `reps` passes over buf.
__global__ void k_hot_read(const uint4* __restrict__ buf, uint64_t n4, int reps, uint32_t* sink)
{
    uint32_t acc = 0;
    for (int r = 0; r < reps; ++r)
        for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4;
             i += (uint64_t)gridDim.x * blockDim.x) {
            const uint4 v = buf[i];
            acc += v.x ^ v.y ^ v.z ^ v.w;
        }
    if (acc == 0) sink[0] = acc;
}

template <bool STREAM>
__global__ void k_cold_stream(const uint4* __restrict__ buf, uint64_t n4, uint32_t* sink)
{
    uint32_t acc = 0;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4;
         i += (uint64_t)gridDim.x * blockDim.x) {
        const uint4 v = STREAM ? __ldcs(buf + i) : __ldg(buf + i);
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0) sink[0] = acc;
}

static int test_2a()
{
    int fails = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("[2A] device: %s, sm_%d%d, L2=%zu MiB, persistingL2Max=%zu MiB, "
                "accessPolicyMaxWindow=%zu MiB\n",
                prop.name, prop.major, prop.minor, prop.l2CacheSize >> 20,
                prop.persistingL2CacheMaxSize >> 20, prop.accessPolicyMaxWindowSize >> 20);

    // --- sustained streaming read bandwidth over a 1.5 GiB buffer ---
    const uint64_t mib = 1ull << 20;
    const uint64_t bytes = 1536 * mib;
    const uint64_t n4 = bytes / 16;
    uint4* buf = nullptr;
    CUDA_CHECK(cudaMalloc(&buf, bytes));
    CUDA_CHECK(cudaMemset(buf, 0xA5, bytes));
    uint64_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, 8));

    auto time_stream = [&](bool stream, const char* label) {
        const int blocks = 1024, threads = 256, passes = 20;
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        if (stream) k_stream_sum<true><<<blocks, threads>>>(buf, n4, 1, d_out);
        else        k_stream_sum<false><<<blocks, threads>>>(buf, n4, 1, d_out);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(e0));
        if (stream) k_stream_sum<true><<<blocks, threads>>>(buf, n4, passes, d_out);
        else        k_stream_sum<false><<<blocks, threads>>>(buf, n4, passes, d_out);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaDeviceSynchronize());
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        const double gbs = (double)bytes * passes / (ms * 1e-3) / 1e9;
        std::printf("[2A] stream %s: %.1f GB/s (%d passes x %.0f MiB in %.2f ms)\n",
                    label, gbs, passes, bytes / (double)mib, ms);
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        return gbs;
    };
    const double gbs_ldg = time_stream(false, "ldg");
    const double gbs_ldcs = time_stream(true, "ldcs");
    std::printf("[2A] NOTE measured vs claimed ~1400 GB/s OC: ldg=%.0f ldcs=%.0f\n",
                gbs_ldg, gbs_ldcs);
    if (gbs_ldg < 100.0) {
        // DVFS-blocked: pure-load kernels pin mem clock at 405 MHz unless the
        // binary has an NVIDIA application-profile rule (the engine binary
        // strata-nemochonk already does). Preferred fix (no sudo): add rules
        // for procname "test_sm89_kernels" AND "test_sm89_kerne" (15-char comm
        // truncation) AND cmdline "test_sm89_kernels", plus "nc_unit_test",
        // to ~/.nv/nvidia-application-profiles-rc with the "LLM full boost"
        // profile (0x166c5e=0). Verified live: 11 -> 1118 GB/s stream,
        // 143 -> 751 FP8 TFLOPS. Fallback: sudo nvidia-smi -lgc 2520 /
        // -lmc 12001,12001 (unlock: -rgc / -rmc).
        std::printf("[2A] FAIL/DVFS-BLOCKED: streaming < 100 GB/s implies idle "
                    "clocks; add an NVIDIA application-profile rule for this "
                    "binary (see source comment) and re-run\n");
        ++fails;
    } else if (gbs_ldg < 900.0) {
        std::printf("[2A] FAIL: streaming < 900 GB/s floor\n");
        ++fails;
    }

    // --- L2 persisting window: hot retention under cold __ldcs streaming ---
    const uint64_t hot_bytes = 24 * mib;
    const uint64_t hot_n4 = hot_bytes / 16;
    uint4* hot = nullptr;
    CUDA_CHECK(cudaMalloc(&hot, hot_bytes));
    CUDA_CHECK(cudaMemset(hot, 0x3C, hot_bytes));
    const uint64_t cold_bytes = 512 * mib;
    uint4* cold = nullptr;
    CUDA_CHECK(cudaMalloc(&cold, cold_bytes));
    CUDA_CHECK(cudaMemset(cold, 0x99, cold_bytes));
    uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sink, 4));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    auto run_hot_cold = [&](bool policy, const char* label) {
        if (policy) {
            size_t set_aside = prop.persistingL2CacheMaxSize / 2;
            if (set_aside > (36ull << 20)) set_aside = 36ull << 20;
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_aside));
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = hot;
            attr.accessPolicyWindow.num_bytes = (size_t)hot_bytes;
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
        } else {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = hot;
            attr.accessPolicyWindow.num_bytes = 0;
            attr.accessPolicyWindow.hitRatio = 0.0f;
            CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
        }
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        const int HB = 256, HT = 256, REPS = 200;
        // warm the hot set, then alternate hot passes with cold streams
        k_hot_read<<<HB, HT, 0, stream>>>(hot, hot_n4, 3, d_sink);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int it = 0; it < 4; ++it) {
            k_hot_read<<<HB, HT, 0, stream>>>(hot, hot_n4, REPS / 4, d_sink);
            k_cold_stream<true><<<HB, HT, 0, stream>>>(cold, cold_bytes / 16, d_sink);
        }
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("[2A] L2 policy %-9s: hot+cold interleaved %.2f ms\n", label, ms);
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        return ms;
    };
    const float ms_no = run_hot_cold(false, "off");
    const float ms_yes = run_hot_cold(true, "on");
    std::printf("[2A] L2 window effect: %.2f ms (off) vs %.2f ms (on), ratio %.3f\n",
                ms_no, ms_yes, ms_yes / ms_no);
    if (prop.major == 8 && prop.minor == 9 && prop.persistingL2CacheMaxSize == 0) {
        std::printf("[2A] FAIL: sm_89 but persistingL2CacheMaxSize == 0\n");
        ++fails;
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(buf));
    CUDA_CHECK(cudaFree(hot));
    CUDA_CHECK(cudaFree(cold));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_sink));
    std::printf("[2A] %s\n", fails ? "FAIL" : "PASS");
    return fails;
}

// ------------------------------------------------------------ unpack exhaust
__global__ void k_unpack_exhaustive(const uint32_t* in_lo, uint32_t* out_lo,
                                    const uint32_t* in_hi, uint32_t* out_hi, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t lo, hi;
    mxfp4_x8_to_fp8_e4m3_x8(in_lo[i], lo, hi);
    out_lo[i] = lo;
    uint32_t lo2, hi2;
    mxfp4_x8_to_fp8_e4m3_x8(in_hi[i], lo2, hi2);
    out_hi[i] = hi2;
}

__global__ void k_unpack_one(uint32_t u, uint32_t* lo, uint32_t* hi)
{
    uint32_t a, b;
    mxfp4_x8_to_fp8_e4m3_x8(u, a, b);
    if (threadIdx.x == 0) { *lo = a; *hi = b; }
}

static int test_unpack()
{
    int fails = 0;
    // patterned byte-order checks first (single warp, thread 0 result)
    struct Pat { uint32_t u, lo, hi; };
    const Pat pats[] = {
        {0x76543210u, 0x3C383000u, 0x4C484440u}, // nibbles 0..7
        {0xFEDCBA98u, 0xBCB8B080u, 0xCCC8C4C0u}, // nibbles 8..15 (all signed)
        {0x88888888u, 0x80808080u, 0x80808080u}, // all -0
        {0x77777777u, 0x4C4C4C4Cu, 0x4C4C4C4Cu}, // all +6
    };
    for (const Pat& p : pats) {
        uint32_t *dlo, *dhi;
        CUDA_CHECK(cudaMalloc(&dlo, 4));
        CUDA_CHECK(cudaMalloc(&dhi, 4));
        k_unpack_one<<<1, 32>>>(p.u, dlo, dhi);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t hlo = 0, hhi = 0;
        CUDA_CHECK(cudaMemcpy(&hlo, dlo, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hhi, dhi, 4, cudaMemcpyDeviceToHost));
        if (hlo != p.lo || hhi != p.hi) {
            std::printf("[unpack] PATTERN FAIL u=0x%08X got lo=0x%08X hi=0x%08X "
                        "want lo=0x%08X hi=0x%08X\n", p.u, hlo, hhi, p.lo, p.hi);
            ++fails;
        }
        CUDA_CHECK(cudaFree(dlo));
        CUDA_CHECK(cudaFree(dhi));
    }
    if (!fails) std::printf("[unpack] patterned byte-order checks PASS\n");

    // exhaustive: all 65536 16-bit halves in both lo and hi positions
    const int N = 65536;
    std::vector<uint32_t> hin(N), hin_hi(N), hexp_lo(N), hexp_hi(N);
    for (int v = 0; v < N; ++v) {
        hin[v] = (uint32_t)v;
        hin_hi[v] = (uint32_t)v << 16;
        uint32_t elo = 0, ehi = 0;
        for (int j = 0; j < 4; ++j) {
            elo |= e2m1_expected_e4m3(((uint32_t)v >> (4 * j)) & 0xFu) << (8 * j);
            ehi |= e2m1_expected_e4m3(((uint32_t)v >> (4 * j)) & 0xFu) << (8 * j);
        }
        hexp_lo[v] = elo;
        hexp_hi[v] = ehi; // same expectation: hi-position nibbles 4..7 of v<<16
    }
    uint32_t *din_lo, *dout_lo, *din_hi, *dout_hi;
    CUDA_CHECK(cudaMalloc(&din_lo, N * 4));
    CUDA_CHECK(cudaMalloc(&dout_lo, N * 4));
    CUDA_CHECK(cudaMalloc(&din_hi, N * 4));
    CUDA_CHECK(cudaMalloc(&dout_hi, N * 4));
    CUDA_CHECK(cudaMemcpy(din_lo, hin.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(din_hi, hin_hi.data(), N * 4, cudaMemcpyHostToDevice));
    k_unpack_exhaustive<<<(N + 255) / 256, 256>>>(din_lo, dout_lo, din_hi, dout_hi, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> hout_lo(N), hout_hi(N);
    CUDA_CHECK(cudaMemcpy(hout_lo.data(), dout_lo, N * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hout_hi.data(), dout_hi, N * 4, cudaMemcpyDeviceToHost));
    int bad_lo = 0, bad_hi = 0;
    for (int v = 0; v < N; ++v) {
        if (hout_lo[v] != hexp_lo[v]) ++bad_lo;
        if (hout_hi[v] != hexp_hi[v]) ++bad_hi;
    }
    std::printf("[unpack] exhaustive 65536: lo mismatches=%d hi mismatches=%d\n", bad_lo, bad_hi);
    if (bad_lo || bad_hi) fails += bad_lo + bad_hi;
    CUDA_CHECK(cudaFree(din_lo));
    CUDA_CHECK(cudaFree(dout_lo));
    CUDA_CHECK(cudaFree(din_hi));
    CUDA_CHECK(cudaFree(dout_hi));
    std::printf("[unpack] %s\n", fails ? "FAIL" : "PASS");
    return fails;
}

// ------------------------------------------------------- MMA probe + issue rate
__global__ void k_mma_one_tile(const uint32_t* A, const uint32_t* B, float* D)
{
    // A: 16x32 row-major packed 4xE4M3 per u32: 16 rows x 8 u32.
    // B: 32x8 col-major: col c, k packed: 8 cols x 8 u32 (b0..) -> layout
    //    B31: index ((k/4)*8 + (k%4)*2 + half)*? -- we mirror fragment needs:
    //    fragment b[0] byte j (lane) = B[k=tid*4+j][gid]; b[1] = B[k=16+tid*4+j][gid].
    // Host packs Bf[half][col][tid] = u32 of 4 bytes B[k=half*16+tid*4+j][col].
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    uint32_t a[4], b[2];
    a[0] = A[gid * 8 + tid];
    a[1] = A[(gid + 8) * 8 + tid];
    a[2] = A[gid * 8 + 4 + tid];
    a[3] = A[(gid + 8) * 8 + 4 + tid];
    b[0] = B[0 * 32 + gid * 4 + tid];
    b[1] = B[1 * 32 + gid * 4 + tid];
    float d[4] = {0, 0, 0, 0};
    const float c[4] = {0, 0, 0, 0};
    mma_fp8_m16n8k32_f32(d, a, b, c);
    D[gid * 8 + tid * 2] = d[0];
    D[gid * 8 + tid * 2 + 1] = d[1];
    D[(gid + 8) * 8 + tid * 2] = d[2];
    D[(gid + 8) * 8 + tid * 2 + 1] = d[3];
}

__global__ void k_mma_issue(int iters, float* sink)
{
    // 16 independent accumulator chains hide MMA latency.
    uint32_t a[4] = {0x3C3C3C3Cu, 0x38383838u, 0x30303030u, 0x443C3830u};
    uint32_t b[2] = {0x3C3C3C3Cu, 0x38303038u};
    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    for (int it = 0; it < iters; ++it) {
        if ((it & 1023) == 0) a[0] += 1u; // rare touch keeps frags live-input
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float d[4];
            mma_fp8_m16n8k32_f32(d, a, b, acc[i]);
            acc[i][0] = d[0]; acc[i][1] = d[1]; acc[i][2] = d[2]; acc[i][3] = d[3];
        }
    }
    float s = 0;
    for (int i = 0; i < 16; ++i) s += acc[i][0] + acc[i][1] + acc[i][2] + acc[i][3];
    if (s == 12345.678f) sink[0] = s;
}

static int test_probe()
{
    int fails = 0;
    // correctness: one 16x32 x 32x8 tile vs FP64 oracle
    {
        uint8_t Aval[16][32], Bval[32][8];
        for (int r = 0; r < 16; ++r)
            for (int k = 0; k < 32; ++k) {
                uint32_t b = 0x30u + (lcg_u32() % 0x19u); // small positive E4M3
                if (lcg_u32() & 1) b |= 0x80u;
                Aval[r][k] = (uint8_t)b;
            }
        for (int k = 0; k < 32; ++k)
            for (int c = 0; c < 8; ++c) {
                uint32_t b = 0x30u + (lcg_u32() % 0x19u);
                if (lcg_u32() & 1) b |= 0x80u;
                Bval[k][c] = (uint8_t)b;
            }
        uint32_t hA[16 * 8], hB[2 * 32];
        for (int r = 0; r < 16; ++r)
            for (int w = 0; w < 8; ++w) {
                uint32_t v = 0;
                for (int j = 0; j < 4; ++j) v |= (uint32_t)Aval[r][w * 4 + j] << (8 * j);
                hA[r * 8 + w] = v;
            }
        for (int half = 0; half < 2; ++half)
            for (int c = 0; c < 8; ++c)
                for (int t = 0; t < 4; ++t) {
                    uint32_t v = 0;
                    for (int j = 0; j < 4; ++j)
                        v |= (uint32_t)Bval[half * 16 + t * 4 + j][c] << (8 * j);
                    hB[half * 32 + c * 4 + t] = v;
                }
        uint32_t *dA, *dB;
        float* dD;
        CUDA_CHECK(cudaMalloc(&dA, sizeof(hA)));
        CUDA_CHECK(cudaMalloc(&dB, sizeof(hB)));
        CUDA_CHECK(cudaMalloc(&dD, 16 * 8 * 4));
        CUDA_CHECK(cudaMemcpy(dA, hA, sizeof(hA), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB, sizeof(hB), cudaMemcpyHostToDevice));
        k_mma_one_tile<<<1, 32>>>(dA, dB, dD);
        CUDA_CHECK(cudaDeviceSynchronize());
        float hD[16 * 8];
        CUDA_CHECK(cudaMemcpy(hD, dD, sizeof(hD), cudaMemcpyDeviceToHost));
        double max_err = 0, max_ref = 0;
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 8; ++c) {
                double ref = 0;
                for (int k = 0; k < 32; ++k) ref += e4m3_to_f64(Aval[r][k]) * e4m3_to_f64(Bval[k][c]);
                max_ref = std::fmax(max_ref, std::fabs(ref));
                max_err = std::fmax(max_err, std::fabs((double)hD[r * 8 + c] - ref));
            }
        std::printf("[probe] mma correctness: max|ref|=%.3f max_err=%.6f\n", max_ref, max_err);
        if (max_err > 1e-3 * (1.0 + max_ref)) {
            std::printf("[probe] FAIL: MMA error above tolerance\n");
            ++fails;
        }
        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dD));
    }
    // issue rate: achieved FP8(m16n8k32,f32) TFLOPS
    {
        float* d_sink;
        CUDA_CHECK(cudaMalloc(&d_sink, 4));
        const int blocks = 512, threads = 256, iters = 100000;
        k_mma_issue<<<blocks, threads>>>(10, d_sink); // warm
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0));
        k_mma_issue<<<blocks, threads>>>(iters, d_sink);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaDeviceSynchronize());
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        const double warps = (double)blocks * (threads / 32);
        const double flops = warps * iters * 16 /*chains*/ * (16.0 * 8 * 32 * 2);
        const double tflops = flops / (ms * 1e-3) / 1e12;
        std::printf("[probe] FP8 MMA f32-acc issue rate: %.1f TFLOPS "
                    "(%g warps x %d iters x16 chains, %.2f ms)\n", tflops, warps, iters, ms);
        if (tflops < 450.0) {
            std::printf("[probe] FAIL: below 450 TFLOPS unlock threshold "
                        "(gpu-unlock-ada inactive, clocks, or probe-bound)\n");
            ++fails;
        }
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaFree(d_sink));
    }
    std::printf("[probe] %s\n", fails ? "FAIL" : "PASS");
    return fails;
}

// ------------------------------------------------------------------ 2B GEMM
// cp_async_cg_16_zfill now lives in nc_sm89_ada.cuh.

// gather8_nib now lives in nc_sm89_ada.cuh (shared with the engine kernels).

// Tiled FP8 GEMM: C[MxN] = A_f32(E4M3 bytes) x dequant(MXFP4 B), BK=32 aligns
// one k-step with one MXFP4 block (one E8M0 scale): acc += mma * w_scale.
template <int STAGES>
__global__ void k_gemm_fp8(int M, int K, int N,
                           const uint8_t* __restrict__ A,   // [M][K] E4M3 bytes
                           const uint8_t* __restrict__ B,   // [N][K/32][16] MXFP4 nibbles
                           const uint8_t* __restrict__ S,   // [N][K/32] UE8M0 scales
                           float* __restrict__ C)           // [M][N] f32
{
    constexpr int BM = 64, BN = 64, BK = 32;
    __shared__ __align__(16) uint8_t As[STAGES][BM * BK];
    __shared__ __align__(16) uint8_t Bs[STAGES][BN * 16];
    __shared__ uint8_t Ss[STAGES][BN];

    const int tid = threadIdx.x;
    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;
    const int KT = K / BK;

    auto load_stage = [&](int stage, int kb) {
        {
            const int arow = tid >> 1, ahalf = tid & 1;
            const int grow = blockRow + arow;
            uint8_t* dst = &As[stage][arow * BK + ahalf * 16];
            if (grow < M) cp_async_cg_16(dst, A + (size_t)grow * K + kb * BK + ahalf * 16);
            else          cp_async_cg_16_zfill(dst, A + (size_t)kb * BK + ahalf * 16);
        }
        if (tid < BN) {
            const int growN = blockCol + tid;
            uint8_t* dst = &Bs[stage][tid * 16];
            if (growN < N) {
                cp_async_cg_16(dst, B + ((size_t)growN * KT + kb) * 16);
                Ss[stage][tid] = S[(size_t)growN * KT + kb];
            } else {
                cp_async_cg_16_zfill(dst, B);
                Ss[stage][tid] = 0;
            }
        }
    };

    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, ltid = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load_stage(s, s);
        cp_async_commit();
    }
    for (int kb = 0; kb < KT; ++kb) {
        cp_async_wait_group<STAGES - 2>();
        __syncthreads();
        const int stage = kb % STAGES;
        if (kb + STAGES - 1 < KT) load_stage((kb + STAGES - 1) % STAGES, kb + STAGES - 1);
        cp_async_commit();

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int rbase = wm * 32 + im * 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&As[stage][(rbase + gid) * BK + ltid * 4]);
            a[1] = *reinterpret_cast<const uint32_t*>(&As[stage][(rbase + gid + 8) * BK + ltid * 4]);
            a[2] = *reinterpret_cast<const uint32_t*>(&As[stage][(rbase + gid) * BK + 16 + ltid * 4]);
            a[3] = *reinterpret_cast<const uint32_t*>(&As[stage][(rbase + gid + 8) * BK + 16 + ltid * 4]);
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int colB = wn * 32 + in * 8 + gid;
                const uint8_t* brow = &Bs[stage][colB * 16];
                uint32_t flo, fhi, b[2];
                mxfp4_x8_to_fp8_e4m3_x8(gather8_nib(brow, ltid * 4), flo, fhi);
                b[0] = flo;
                mxfp4_x8_to_fp8_e4m3_x8(gather8_nib(brow, 16 + ltid * 4), flo, fhi);
                b[1] = flo;
                const float zero4[4] = {0, 0, 0, 0};
                float d[4];
                mma_fp8_m16n8k32_f32(d, a, b, zero4);
                const int dc0 = wn * 32 + in * 8 + ltid * 2;
                const int dc1 = dc0 + 1;
                const uint8_t e0 = Ss[stage][dc0], e1 = Ss[stage][dc1];
                const float s0 = e0 ? ldexpf(1.f, (int)e0 - 127) : 0.f;
                const float s1 = e1 ? ldexpf(1.f, (int)e1 - 127) : 0.f;
                acc[im][in][0] += d[0] * s0;
                acc[im][in][1] += d[1] * s1;
                acc[im][in][2] += d[2] * s0;
                acc[im][in][3] += d[3] * s1;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int rbase = blockRow + wm * 32 + im * 16;
        const int rows[2] = {rbase + gid, rbase + gid + 8};
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int cbase = blockCol + wn * 32 + in * 8 + ltid * 2;
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int m = rows[rr];
                if (m < M) {
                    C[(size_t)m * N + cbase] = acc[im][in][rr * 2];
                    C[(size_t)m * N + cbase + 1] = acc[im][in][rr * 2 + 1];
                }
            }
        }
    }
}

template <int STAGES>
static void launch_gemm(int M, int K, int N, const uint8_t* A, const uint8_t* B,
                        const uint8_t* S, float* C)
{
    dim3 grid(N / 64, (M + 63) / 64);
    k_gemm_fp8<STAGES><<<grid, 128>>>(M, K, N, A, B, S, C);
}

static int test_2b()
{
    int fails = 0;
    std::printf("[2B] FP8 mma GEMM (f32 acc) + MXFP4 unpack + cp.async stages vs FP64 oracle\n");
    const int Ms[] = {1, 17, 128, 1024};
    const int Ks[] = {768, 3072};
    const int Ns[] = {768, 3072};
    for (int M : Ms) for (int K : Ks) for (int N : Ns) {
        const int KT = K / 32;
        std::vector<uint8_t> hA((size_t)M * K), hB((size_t)N * KT * 16), hS((size_t)N * KT);
        for (auto& v : hA) {
            uint32_t b = 0x30u + (lcg_u32() % 0x19u);
            if (lcg_u32() & 1) b |= 0x80u;
            v = (uint8_t)b;
        }
        for (auto& v : hB) v = (uint8_t)(lcg_u32() & 0xFFu);
        for (auto& v : hS) v = (uint8_t)(124 + (lcg_u32() % 7));
        // sampled FP64 oracle outputs: corners + pseudo-random picks
        struct MN { int m, n; };
        std::vector<MN> samples;
        samples.push_back({0, 0});
        samples.push_back({M - 1, N - 1});
        if (M > 1) samples.push_back({1, 0});
        for (int i = 0; i < 62; ++i)
            samples.push_back({(int)(lcg_u32() % (uint32_t)M), (int)(lcg_u32() % (uint32_t)N)});
        std::vector<double> refs(samples.size());
        for (size_t si = 0; si < samples.size(); ++si) {
            const int m = samples[si].m, n = samples[si].n;
            double acc = 0;
            for (int kb = 0; kb < KT; ++kb) {
                const double ws = e8m0_to_f64(hS[(size_t)n * KT + kb]);
                double blk = 0;
                for (int j = 0; j < 32; ++j) {
                    const int k = kb * 32 + j;
                    const uint32_t nib = (hB[((size_t)n * KT + kb) * 16 + (j >> 1)] >> (4 * (j & 1))) & 0xFu;
                    blk += e4m3_to_f64(hA[(size_t)m * K + k]) * e2m1_to_f64(nib);
                }
                acc += ws * blk;
            }
            refs[si] = acc;
        }
        uint8_t *dA, *dB, *dS;
        float* dC;
        CUDA_CHECK(cudaMalloc(&dA, hA.size()));
        CUDA_CHECK(cudaMalloc(&dB, hB.size()));
        CUDA_CHECK(cudaMalloc(&dS, hS.size()));
        CUDA_CHECK(cudaMalloc(&dC, (size_t)M * N * 4));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice));
        const bool big = (int64_t)M * N * K > 768ll * 768 * 768;
        const int stage_list[3] = {2, 3, 4};
        for (int sti = 0; sti < 3; ++sti) {
            const int stg = stage_list[sti];
            if (big && stg != 3) continue;
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            auto run = [&]() {
                if (stg == 2) launch_gemm<2>(M, K, N, dA, dB, dS, dC);
                else if (stg == 3) launch_gemm<3>(M, K, N, dA, dB, dS, dC);
                else launch_gemm<4>(M, K, N, dA, dB, dS, dC);
            };
            run();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(e0));
            run();
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaDeviceSynchronize());
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            std::vector<float> hC((size_t)M * N);
            CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * 4, cudaMemcpyDeviceToHost));
            double max_rel = 0;
            for (size_t si = 0; si < samples.size(); ++si) {
                const double got = hC[(size_t)samples[si].m * N + samples[si].n];
                max_rel = std::fmax(max_rel,
                                    std::fabs(got - refs[si]) / (1.0 + std::fabs(refs[si])));
            }
            const double tflops = 2.0 * (double)M * N * K / (ms * 1e-3) / 1e12;
            std::printf("[2B] M=%d K=%d N=%d stages=%d: max_rel=%.2e %.2f TFLOPS (%.2f ms) %s\n",
                        M, K, N, stg, max_rel, tflops, ms, max_rel < 2e-3 ? "ok" : "FAIL");
            if (max_rel >= 2e-3) ++fails;
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
        }
        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dS));
        CUDA_CHECK(cudaFree(dC));
    }
    std::printf("[2B] %s\n", fails ? "FAIL" : "PASS");
    return fails;
}

// ------------------------------------------------------------------ 2C decode
// Warp-cooperative MXFP4 decode: one warp per (split, output row n); each
// uint4 weight fetch (32 weights) is reused across all M activations in
// registers. Partials [S][M][N] reduced by a second kernel.
template <bool STREAM>
__global__ void k_mxfp4_decode(int M, int K, int N, int splits,
                               const uint8_t* __restrict__ W,   // [N][K/32][16] nibbles
                               const uint8_t* __restrict__ S,   // [N][K/32] UE8M0
                               const float* __restrict__ A,     // [M][K] f32
                               float* __restrict__ partial)     // [S][M][N]
{
    const int KT = K / 32;
    const int warps_per_block = blockDim.x >> 5;
    const int wid = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = splits * N;
    if (wid >= total) return;
    const int split = wid / N;
    const int n = wid - split * N;
    const int kb0 = split * (KT / splits);
    const int kb1 = kb0 + (KT / splits);

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const uint8_t* wrow = W + (size_t)n * KT * 16;
    const uint8_t* srow = S + (size_t)n * KT;
    for (int kb = kb0 + lane; kb < kb1; kb += 32) {
        const uint4 packed = STREAM ? __ldcs(reinterpret_cast<const uint4*>(wrow + kb * 16))
                                    : *reinterpret_cast<const uint4*>(wrow + kb * 16);
        const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
        const uint8_t se = srow[kb];
        const float ws = se ? ldexpf(1.f, (int)se - 127) : 0.f;
        float wv[32];
        #pragma unroll
        for (int h = 0; h < 4; ++h)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                wv[h * 8 + j] = ws * mxfp4_nib_to_f32((words[h] >> (4 * j)) & 0xFu);
        const int kbase = kb * 32;
        for (int m = 0; m < M; ++m) {
            const float* arow = A + (size_t)m * K + kbase;
            float s = 0.f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) s += wv[j] * arow[j];
            acc[m] += s;
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) partial[((size_t)split * M + m) * N + n] = v;
    }
}

__global__ void k_reduce_splits(int M, int N, int splits, const float* __restrict__ partial,
                                float* __restrict__ C)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    const int m = idx / N, n = idx - m * N;
    float s = 0.f;
    for (int sp = 0; sp < splits; ++sp) s += partial[((size_t)sp * M + m) * N + n];
    C[idx] = s;
}

static int test_2c()
{
    int fails = 0;
    std::printf("[2C] warp-cooperative MXFP4 decode M=1..4 + Split-K (N=768 narrow focus)\n");
    struct Case { int N, K, M, splits; bool stream; };
    std::vector<Case> cases;
    for (int sp : {1, 4, 8, 16, 32}) cases.push_back({768, 3072, 1, sp, false});
    cases.push_back({768, 3072, 1, 8, true});
    for (int m : {2, 3, 4}) cases.push_back({768, 3072, m, 8, false});
    cases.push_back({3072, 3072, 1, 1, false});
    cases.push_back({3072, 3072, 4, 8, false});

    for (const Case& cs : cases) {
        const int M = cs.M, K = cs.K, N = cs.N, KT = K / 32, splits = cs.splits;
        std::vector<uint8_t> hW((size_t)N * KT * 16), hS((size_t)N * KT);
        std::vector<float> hA((size_t)M * K);
        for (auto& v : hW) v = (uint8_t)(lcg_u32() & 0xFFu);
        for (auto& v : hS) v = (uint8_t)(124 + (lcg_u32() % 7));
        for (auto& v : hA) v = (float)((int)(lcg_u32() % 2000) - 1000) / 1000.f;
        struct MN { int m, n; };
        std::vector<MN> samples = {{0, 0}, {M - 1, N - 1}};
        for (int i = 0; i < 30; ++i)
            samples.push_back({(int)(lcg_u32() % (uint32_t)M), (int)(lcg_u32() % (uint32_t)N)});
        std::vector<double> refs(samples.size());
        for (size_t si = 0; si < samples.size(); ++si) {
            const int m = samples[si].m, n = samples[si].n;
            double acc = 0;
            for (int kb = 0; kb < KT; ++kb) {
                const double ws = e8m0_to_f64(hS[(size_t)n * KT + kb]);
                for (int j = 0; j < 32; ++j) {
                    const int k = kb * 32 + j;
                    const uint32_t nib = (hW[((size_t)n * KT + kb) * 16 + (j >> 1)] >> (4 * (j & 1))) & 0xFu;
                    acc += ws * e2m1_to_f64(nib) * (double)hA[(size_t)m * K + k];
                }
            }
            refs[si] = acc;
        }
        uint8_t *dW, *dS;
        float *dA, *dP, *dC;
        CUDA_CHECK(cudaMalloc(&dW, hW.size()));
        CUDA_CHECK(cudaMalloc(&dS, hS.size()));
        CUDA_CHECK(cudaMalloc(&dA, hA.size() * 4));
        CUDA_CHECK(cudaMalloc(&dP, (size_t)splits * M * N * 4));
        CUDA_CHECK(cudaMalloc(&dC, (size_t)M * N * 4));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));

        auto launch = [&]() {
            const int warps = splits * N;
            const int blocks = (warps + 7) / 8;
            if (cs.stream) k_mxfp4_decode<true><<<blocks, 256>>>(M, K, N, splits, dW, dS, dA, dP);
            else           k_mxfp4_decode<false><<<blocks, 256>>>(M, K, N, splits, dW, dS, dA, dP);
            k_reduce_splits<<<(M * N + 255) / 256, 256>>>(M, N, splits, dP, dC);
        };
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        float best_ms = 1e30f;
        for (int rep = 0; rep < 5; ++rep) {
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0));
            launch();
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaDeviceSynchronize());
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            best_ms = ms < best_ms ? ms : best_ms;
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
        }
        std::vector<float> hC((size_t)M * N);
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * 4, cudaMemcpyDeviceToHost));
        double max_rel = 0;
        for (size_t si = 0; si < samples.size(); ++si) {
            const double got = hC[(size_t)samples[si].m * N + samples[si].n];
            max_rel = std::fmax(max_rel, std::fabs(got - refs[si]) / (1.0 + std::fabs(refs[si])));
        }
        const double wbytes = (double)N * KT * 16;
        const double gbs = wbytes / (best_ms * 1e-3) / 1e9;
        std::printf("[2C] N=%d K=%d M=%d splits=%d%s: max_rel=%.2e %.1f GB/s (%.3f ms) %s\n",
                    N, K, M, splits, cs.stream ? " ldcs" : "", max_rel, gbs, best_ms,
                    max_rel < 1e-3 ? "ok" : "FAIL");
        if (max_rel >= 1e-3) ++fails;
        CUDA_CHECK(cudaFree(dW));
        CUDA_CHECK(cudaFree(dS));
        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dP));
        CUDA_CHECK(cudaFree(dC));
    }
    std::printf("[2C] %s (GB/s is launch/compute-bound at these tiny sizes; "
                "correctness is the gate)\n", fails ? "FAIL" : "PASS");
    return fails;
}

// === PHASE2-APPEND-MARKER ===

// ------------------------------------------- Part A2 regression tests
// Scalar (non-Ada fallback) MMA must match the FP64 oracle on ANY arch,
// including E4M3 subnormal bytes and the A[1]/A[2] fragment rows.
__global__ void k_mma_scalar_tile(const uint32_t* A, const uint32_t* B, float* D)
{
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    uint32_t a[4], b[2];
    a[0] = A[gid * 8 + tid];
    a[1] = A[(gid + 8) * 8 + tid];
    a[2] = A[gid * 8 + 4 + tid];
    a[3] = A[(gid + 8) * 8 + 4 + tid];
    b[0] = B[gid * 4 + tid];
    b[1] = B[32 + gid * 4 + tid];
    float d[4] = {0, 0, 0, 0};
    const float c[4] = {0, 0, 0, 0};
    mma_fp8_m16n8k32_f32_scalar(d, a, b, c);
    D[gid * 8 + tid * 2] = d[0];
    D[gid * 8 + tid * 2 + 1] = d[1];
    D[(gid + 8) * 8 + tid * 2] = d[2];
    D[(gid + 8) * 8 + tid * 2 + 1] = d[3];
}

static int test_mma_scalar()
{
    int fails = 0;
    uint8_t Aval[16][32], Bval[32][8];
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < 32; ++k) {
            // Mix subnormal (e=0), tiny-normal and mid-range bytes, both signs.
            uint32_t b = (lcg_u32() % 4 == 0) ? (lcg_u32() % 8)          // subnormal
                          : (lcg_u32() % 3 == 0) ? (0x08u + lcg_u32() % 0x18u)
                                                 : (0x30u + lcg_u32() % 0x19u);
            if (lcg_u32() & 1) b |= 0x80u;
            Aval[r][k] = (uint8_t)b;
        }
    for (int k = 0; k < 32; ++k)
        for (int c = 0; c < 8; ++c) {
            uint32_t b = (lcg_u32() % 4 == 0) ? (lcg_u32() % 8)
                          : (0x28u + lcg_u32() % 0x18u);
            if (lcg_u32() & 1) b |= 0x80u;
            Bval[k][c] = (uint8_t)b;
        }
    uint32_t hA[16 * 8], hB[2 * 32];
    for (int r = 0; r < 16; ++r)
        for (int w = 0; w < 8; ++w) {
            uint32_t v = 0;
            for (int j = 0; j < 4; ++j) v |= (uint32_t)Aval[r][w * 4 + j] << (8 * j);
            hA[r * 8 + w] = v;
        }
    for (int half = 0; half < 2; ++half)
        for (int c = 0; c < 8; ++c)
            for (int t = 0; t < 4; ++t) {
                uint32_t v = 0;
                for (int j = 0; j < 4; ++j)
                    v |= (uint32_t)Bval[half * 16 + t * 4 + j][c] << (8 * j);
                hB[half * 32 + c * 4 + t] = v;
            }
    uint32_t *dA, *dB;
    float *dD;
    CUDA_CHECK(cudaMalloc(&dA, sizeof(hA)));
    CUDA_CHECK(cudaMalloc(&dB, sizeof(hB)));
    CUDA_CHECK(cudaMalloc(&dD, 16 * 8 * 4));
    CUDA_CHECK(cudaMemcpy(dA, hA, sizeof(hA), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, sizeof(hB), cudaMemcpyHostToDevice));
    k_mma_scalar_tile<<<1, 32>>>(dA, dB, dD);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hD(16 * 8);
    CUDA_CHECK(cudaMemcpy(hD.data(), dD, hD.size() * 4, cudaMemcpyDeviceToHost));
    double max_rel = 0;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 8; ++c) {
            double ref = 0;
            for (int k = 0; k < 32; ++k)
                ref += e4m3_to_f64(Aval[r][k]) * e4m3_to_f64(Bval[k][c]);
            const double got = hD[r * 8 + c];
            max_rel = std::fmax(max_rel, std::fabs(got - ref) / (1.0 + std::fabs(ref)));
        }
    std::printf("[mma-scalar] max_rel=%.2e\n", max_rel);
    if (max_rel >= 1e-6) ++fails;
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dD));
    std::printf("[mma-scalar] %s\n", fails ? "FAIL" : "PASS");
    return fails;
}

__global__ void k_pair_loader(const uint8_t* row16, uint32_t* out)
{
    // One warp: lane i covers k0_mul4 = (i%4)*4, repeated over 8 groups.
    const int k0 = (threadIdx.x & 3) * 4;
    uint32_t b0, b1;
    load_mxfp4_mma_b_pair(row16, k0, b0, b1);
    const int slot = (threadIdx.x >> 2) * 8 + (k0 >> 2) * 2;
    out[slot] = b0;
    out[slot + 1] = b1;
}

static int test_pair_loader()
{
    int fails = 0;
    uint8_t row[16];
    for (int i = 0; i < 16; ++i) row[i] = (uint8_t)(lcg_u32() & 0xFFu);
    uint8_t *drow;
    uint32_t *dout;
    CUDA_CHECK(cudaMalloc(&drow, 16));
    CUDA_CHECK(cudaMalloc(&dout, 64 * 4));
    CUDA_CHECK(cudaMemcpy(drow, row, 16, cudaMemcpyHostToDevice));
    k_pair_loader<<<1, 32>>>(drow, dout);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> hout(64);
    CUDA_CHECK(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost));
    for (int g = 0; g < 8; ++g)
        for (int k0i = 0; k0i < 4; ++k0i) {
            const int k0 = k0i * 4;
            auto unpack_lo = [&](int kk) {  // host oracle via e2m1_expected_e4m3
                uint32_t lo = 0;
                for (int j = 0; j < 4; ++j) {
                    const int k = kk + j;
                    const uint32_t nib = (row[k >> 1] >> (4 * (k & 1))) & 0xFu;
                    lo |= e2m1_expected_e4m3(nib) << (8 * j);
                }
                return lo;
            };
            const uint32_t want0 = unpack_lo(k0), want1 = unpack_lo(k0 + 16);
            const uint32_t got0 = hout[g * 8 + k0i * 2], got1 = hout[g * 8 + k0i * 2 + 1];
            if (got0 != want0 || got1 != want1) {
                std::printf("[pair] k0=%d got %08X/%08X want %08X/%08X\n", k0, got0, got1,
                            want0, want1);
                ++fails;
            }
        }
    CUDA_CHECK(cudaFree(drow));
    CUDA_CHECK(cudaFree(dout));
    std::printf("[pair] %s\n", fails ? "FAIL" : "PASS");
    return fails;
}

__global__ void k_cp_async_sb(const uint8_t* src, uint8_t* out, int src_bytes)
{
    __shared__ __align__(16) uint8_t dst[16];
    if (threadIdx.x < 16) dst[threadIdx.x] = 0xFF;
    __syncthreads();
    if (threadIdx.x == 0) cp_async_cg_16(dst, src, src_bytes);
    cp_async_commit();
    cp_async_wait_group<0>();
    __syncthreads();
    if (threadIdx.x < 16) out[threadIdx.x] = dst[threadIdx.x];
}

static int test_cp_async_sb()
{
    int fails = 0;
    uint8_t src[16];
    for (int i = 0; i < 16; ++i) src[i] = (uint8_t)(0xA0u + i);
    uint8_t *dsrc, *dout;
    CUDA_CHECK(cudaMalloc(&dsrc, 16));
    CUDA_CHECK(cudaMalloc(&dout, 16));
    CUDA_CHECK(cudaMemcpy(dsrc, src, 16, cudaMemcpyHostToDevice));
    const int cases[] = {16, 0, 8};
    for (int ci = 0; ci < 3; ++ci) {
        const int sb = cases[ci];
        k_cp_async_sb<<<1, 32>>>(dsrc, dout, sb);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint8_t hout[16];
        CUDA_CHECK(cudaMemcpy(hout, dout, 16, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 16; ++i) {
            const uint8_t want = (i < sb) ? src[i] : 0x00;  // tail zero-filled
            if (hout[i] != want) {
                std::printf("[cpasync-sb] src=%d byte %d got %02X want %02X\n", sb, i, hout[i],
                            want);
                ++fails;
            }
        }
    }
    CUDA_CHECK(cudaFree(dsrc));
    CUDA_CHECK(cudaFree(dout));
    std::printf("[cpasync-sb] %s\n", fails ? "FAIL" : "PASS");
    return fails;
}

// ------------------------------------------- Part B1: fp8x2 cvt helper
__global__ void k_cvt_pairs(const uint32_t* in, float2* out, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fp8x2_e4m3_to_f32x2(in[i]);
}

static int test_cvt_f16x2()
{
    int fails = 0;
    const int N = 256 * 256;
    std::vector<uint32_t> hin(N);
    for (int i = 0; i < N; ++i) hin[i] = (uint32_t)i;  // bytes (i&255, i>>8)
    uint32_t* din;
    float2* dout;
    CUDA_CHECK(cudaMalloc(&din, N * 4));
    CUDA_CHECK(cudaMalloc(&dout, N * sizeof(float2)));
    CUDA_CHECK(cudaMemcpy(din, hin.data(), N * 4, cudaMemcpyHostToDevice));
    k_cvt_pairs<<<(N + 255) / 256, 256>>>(din, dout, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float2> hout(N);
    CUDA_CHECK(cudaMemcpy(hout.data(), dout, N * sizeof(float2), cudaMemcpyDeviceToHost));
    int nan_checked = 0;
    for (int i = 0; i < N; ++i) {
        const uint32_t b0 = i & 255, b1 = (i >> 8) & 255;
        const float got[2] = {hout[i].x, hout[i].y};
        const uint32_t bs[2] = {b0, b1};
        for (int j = 0; j < 2; ++j) {
            if (bs[j] == 0x7F || bs[j] == 0xFF) {
                // E4M3 NaN encodings: hardware cvt must yield NaN (the old
                // software decoder wrongly produced 480.0). Packed bytes from
                // nc_pack_e4m3x4 never contain these, but pin the behavior.
                if (!std::isnan(got[j])) ++fails;
                ++nan_checked;
                continue;
            }
            const double want = e4m3_to_f64(bs[j]);
            if (std::fabs(got[j] - want) > 1e-6 * (1.0 + std::fabs(want))) {
                if (fails < 5)
                    std::printf("[cvt] byte %02X got %f want %f\n", bs[j], got[j], want);
                ++fails;
            }
        }
    }
    std::printf("[cvt] pairs checked=%d nan_bytes=%d\n", N, nan_checked);
    CUDA_CHECK(cudaFree(din));
    CUDA_CHECK(cudaFree(dout));
    std::printf("[cvt] %s\n", fails ? "FAIL" : "PASS");
    return fails;
}

__global__ void k_mma_f16acc_tile(const uint32_t* A, const uint32_t* B, float* D)
{
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    uint32_t a[4], b[2];
    a[0] = A[gid * 8 + tid];
    a[1] = A[(gid + 8) * 8 + tid];
    a[2] = A[gid * 8 + 4 + tid];
    a[3] = A[(gid + 8) * 8 + 4 + tid];
    b[0] = B[gid * 4 + tid];
    b[1] = B[32 + gid * 4 + tid];
    float d[4] = {0, 0, 0, 0};
    mma_fp8_m16n8k32_f16acc(d, a, b);
    D[gid * 8 + tid * 2] = d[0];
    D[gid * 8 + tid * 2 + 1] = d[1];
    D[(gid + 8) * 8 + tid * 2] = d[2];
    D[(gid + 8) * 8 + tid * 2 + 1] = d[3];
}

__global__ void k_mma_int8_tile(const uint32_t* A, const uint32_t* B, int32_t* D)
{
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    uint32_t a[4], b[2];
    a[0] = A[gid * 8 + tid];
    a[1] = A[(gid + 8) * 8 + tid];
    a[2] = A[gid * 8 + 4 + tid];
    a[3] = A[(gid + 8) * 8 + 4 + tid];
    b[0] = B[gid * 4 + tid];
    b[1] = B[32 + gid * 4 + tid];
    const int32_t c[4] = {0, 0, 0, 0};
    int32_t d[4];
    mma_int8_m16n8k32_s32(d, a, b, c);
    D[gid * 8 + tid * 2] = d[0];
    D[gid * 8 + tid * 2 + 1] = d[1];
    D[(gid + 8) * 8 + tid * 2] = d[2];
    D[(gid + 8) * 8 + tid * 2 + 1] = d[3];
}

static int test_f16acc_int8()
{
    int fails = 0;
    // Bounded FP8: |a| <= 224 (byte magnitude <= 0x76), |w| <= 6 (<= 0x4C).
    uint8_t Aval[16][32], Bval[32][8];
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < 32; ++k) {
            uint32_t b = lcg_u32() % 0x77u;
            if (r == 0 && k < 32) b = 0x76u;  // worst-case row: all |a|=224
            if (lcg_u32() & 1) b |= 0x80u;
            Aval[r][k] = (uint8_t)b;
        }
    for (int k = 0; k < 32; ++k)
        for (int c = 0; c < 8; ++c) {
            uint32_t b = lcg_u32() % 0x4Du;
            if (k < 32 && c == 0) b = 0x4Cu;  // worst-case col: all |w|=6
            if (lcg_u32() & 1) b |= 0x80u;
            Bval[k][c] = (uint8_t)b;
        }
    uint32_t hA[16 * 8], hB[2 * 32];
    for (int r = 0; r < 16; ++r)
        for (int w = 0; w < 8; ++w) {
            uint32_t v = 0;
            for (int j = 0; j < 4; ++j) v |= (uint32_t)Aval[r][w * 4 + j] << (8 * j);
            hA[r * 8 + w] = v;
        }
    for (int half = 0; half < 2; ++half)
        for (int c = 0; c < 8; ++c)
            for (int t = 0; t < 4; ++t) {
                uint32_t v = 0;
                for (int j = 0; j < 4; ++j) v |= (uint32_t)Bval[half * 16 + t * 4 + j][c] << (8 * j);
                hB[half * 32 + c * 4 + t] = v;
            }
    uint32_t *dA = nullptr, *dB = nullptr;
    float* dD = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, sizeof(hA)));
    CUDA_CHECK(cudaMalloc(&dB, sizeof(hB)));
    CUDA_CHECK(cudaMalloc(&dD, 16 * 8 * 4));
    CUDA_CHECK(cudaMemcpy(dA, hA, sizeof(hA), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, sizeof(hB), cudaMemcpyHostToDevice));
    // Helper internally falls back to f32-acc where f16-acc FP8 MMA is unavailable.
    k_mma_f16acc_tile<<<1, 32>>>(dA, dB, dD);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hD(16 * 8);
    CUDA_CHECK(cudaMemcpy(hD.data(), dD, hD.size() * 4, cudaMemcpyDeviceToHost));
    double max_rel = 0.0;
    bool finite = true;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 8; ++c) {
            double ref = 0;
            for (int k = 0; k < 32; ++k) ref += e4m3_to_f64(Aval[r][k]) * e4m3_to_f64(Bval[k][c]);
            const double got = hD[r * 8 + c];
            finite &= std::isfinite(got);
            max_rel = std::fmax(max_rel, std::fabs(got - ref) / (1.0 + std::fabs(ref)));
        }
    std::printf("[f16acc] max_rel=%.2e finite=%d (bounded |a|<=224, |w|<=6, k32<=43008)\n", max_rel, (int)finite);
    if (max_rel >= 2e-2 || !finite) ++fails;  // fp16 k32 accumulation bound; overflow-to-inf is the failure mode gated
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dD));

    // INT8 tensor-core MMA vs exact integer reference.
    int8_t Ai[16][32], Bi[32][8];
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < 32; ++k) Ai[r][k] = (int8_t)((int)(lcg_u32() % 255) - 127);
    for (int k = 0; k < 32; ++k)
        for (int c = 0; c < 8; ++c) Bi[k][c] = (int8_t)((int)(lcg_u32() % 255) - 127);
    uint32_t hAi[16 * 8], hBi[2 * 32];
    for (int r = 0; r < 16; ++r)
        for (int w = 0; w < 8; ++w) {
            uint32_t v = 0;
            for (int j = 0; j < 4; ++j) v |= (uint32_t)(uint8_t)Ai[r][w * 4 + j] << (8 * j);
            hAi[r * 8 + w] = v;
        }
    for (int half = 0; half < 2; ++half)
        for (int c = 0; c < 8; ++c)
            for (int t = 0; t < 4; ++t) {
                uint32_t v = 0;
                for (int j = 0; j < 4; ++j) v |= (uint32_t)(uint8_t)Bi[half * 16 + t * 4 + j][c] << (8 * j);
                hBi[half * 32 + c * 4 + t] = v;
            }
    int32_t* dDi = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, sizeof(hAi)));
    CUDA_CHECK(cudaMalloc(&dB, sizeof(hBi)));
    CUDA_CHECK(cudaMalloc(&dDi, 16 * 8 * 4));
    CUDA_CHECK(cudaMemcpy(dA, hAi, sizeof(hAi), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hBi, sizeof(hBi), cudaMemcpyHostToDevice));
    k_mma_int8_tile<<<1, 32>>>(dA, dB, dDi);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> hDi(16 * 8);
    CUDA_CHECK(cudaMemcpy(hDi.data(), dDi, hDi.size() * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 8; ++c) {
            int32_t ref = 0;
            for (int k = 0; k < 32; ++k) ref += (int32_t)Ai[r][k] * (int32_t)Bi[k][c];
            if (hDi[r * 8 + c] != ref) ++bad;
        }
    std::printf("[int8mma] mismatches=%d\n", bad);
    if (bad) ++fails;
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dDi));
    std::printf("[f16acc/int8] %s\n", fails ? "FAIL" : "PASS");
    return fails;
}

int main(int argc, char** argv)
{
    const char* what = (argc > 1) ? argv[1] : "all";
    int fails = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    CUDA_CHECK(cudaSetDevice(0));
    if (!(std::strcmp(what, "2a") == 0 || std::strcmp(what, "all") == 0)) {}
    if (std::strcmp(what, "2a") == 0 || std::strcmp(what, "all") == 0) fails += test_2a();
    if (std::strcmp(what, "unpack") == 0 || std::strcmp(what, "all") == 0 || std::strcmp(what, "correct") == 0) fails += test_unpack();
    if (std::strcmp(what, "probe") == 0 || std::strcmp(what, "all") == 0) fails += test_probe();
    if (std::strcmp(what, "2b") == 0 || std::strcmp(what, "all") == 0 || std::strcmp(what, "correct") == 0) fails += test_2b();
    if (std::strcmp(what, "2c") == 0 || std::strcmp(what, "all") == 0 || std::strcmp(what, "correct") == 0) fails += test_2c();
    if (std::strcmp(what, "scalar") == 0 || std::strcmp(what, "all") == 0 || std::strcmp(what, "correct") == 0) fails += test_mma_scalar();
    if (std::strcmp(what, "pair") == 0 || std::strcmp(what, "all") == 0 || std::strcmp(what, "correct") == 0) fails += test_pair_loader();
    if (std::strcmp(what, "cpasync") == 0 || std::strcmp(what, "all") == 0 || std::strcmp(what, "correct") == 0) fails += test_cp_async_sb();
    if (std::strcmp(what, "cvt") == 0 || std::strcmp(what, "all") == 0 || std::strcmp(what, "correct") == 0) fails += test_cvt_f16x2();
    if (std::strcmp(what, "f16acc") == 0 || std::strcmp(what, "all") == 0 || std::strcmp(what, "correct") == 0) fails += test_f16acc_int8();
    // "correct" = clock-independent numerics gates; "all" also
    // runs DVFS-sensitive 2a/probe performance gates.
    std::printf("RESULT: %s (fails=%d)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
