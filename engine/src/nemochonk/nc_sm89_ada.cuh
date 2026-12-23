// engine/src/nemochonk/nc_sm89_ada.cuh - Isolated sm_89 (Ada Lovelace) primitives for NemoChonk.
//
// Phase 2 sandbox header: bit-exact MXFP4(E2M1)->FP8(E4M3) register unpack,
// mma.sync.aligned.m16n8k32 (f32 accumulate by default), and cp.async.cg staging.
// Everything is arch-guarded: Ada paths compile only for __CUDA_ARCH__ == 890
// (__CUDA_ARCH__ >= 800 for cp.async); other archs get scalar fallbacks so
// multi-arch builds keep compiling. Nothing here is wired into the engine
// forward pass yet (Phase 3 integrates behind STRATA_NC_SM89_FAST).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

using std::uint32_t;
using std::uint64_t;
using std::uint8_t;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#define NC_SM89_ADA_DEVICE 1
#else
#define NC_SM89_ADA_DEVICE 0
#endif

// ---------------------------------------------------------------------------
// MXFP4 (E2M1) x8 -> FP8 (E4M3) x8 register unpack (snippet 1).
// Finite E2M1 nibbles {0..7} map bit-for-bit to E4M3 magnitudes
// {0x00,0x30,0x38,0x3C,0x40,0x44,0x48,0x4C}; bit 3 of each nibble is the sign,
// mapping to the E4M3 sign bit (0x80) of the corresponding byte.
// Input u packs 8 nibbles little-endian (nibble i = (u >> 4i) & 0xF, i=0..7).
// fp8_lo receives nibbles 0..3 in bytes 0..3; fp8_hi nibbles 4..7 in bytes 0..3.
__device__ __forceinline__ void mxfp4_x8_to_fp8_e4m3_x8(
    uint32_t u, uint32_t& fp8_lo, uint32_t& fp8_hi)
{
#if defined(__CUDA_ARCH__)
    // __byte_perm (PRMT) exists on sm_20+, so the fast path is NOT Ada-only;
    // only the host compilation pass (no __CUDA_ARCH__) takes the scalar path.
    constexpr uint32_t LUT_LO = 0x3C383000u; // E4M3 magnitudes for E2M1 {0,1,2,3}
    constexpr uint32_t LUT_HI = 0x4C484440u; // E4M3 magnitudes for E2M1 {4,5,6,7}

    const uint32_t mag_lo = __byte_perm(LUT_LO, LUT_HI, u & 0x7777u);
    const uint32_t s_lo   = __byte_perm(u, u, 0x1100u);
    fp8_lo = mag_lo | (s_lo & 0x80008000u) | ((s_lo << 4) & 0x00800080u);

    const uint32_t mag_hi = __byte_perm(LUT_LO, LUT_HI, (u >> 16) & 0x7777u);
    const uint32_t s_hi   = __byte_perm(u, u, 0x3322u);
    fp8_hi = mag_hi | (s_hi & 0x80008000u) | ((s_hi << 4) & 0x00800080u);
#else
    // Scalar fallback (non-Ada compile): same mapping, byte by byte.
    static constexpr uint8_t MAG[8] = {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C};
    uint32_t lo = 0, hi = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t nib = (u >> (4 * i)) & 0xFu;
        const uint32_t b = (uint32_t)MAG[nib & 7u] | ((nib & 8u) ? 0x80u : 0u);
        if (i < 4) lo |= b << (8 * i);
        else       hi |= b << (8 * (i - 4));
    }
    fp8_lo = lo;
    fp8_hi = hi;
#endif
}

// Decode two packed E4M3 bytes (byte0 in bits 0..7, byte1 in bits 8..15) to
// float2. Ada path: one hardware cvt.rn.f16x2.e4m3x2 + half2->float2 (NaN
// bytes 0x7F/0xFF correctly yield NaN). Scalar fallback matches the engine's
// d_fp8_e4m3_to_f32 semantics (packed activation bytes never contain NaN).
__device__ __forceinline__ float2 fp8x2_e4m3_to_f32x2(uint32_t pair)
{
#if NC_SM89_ADA_DEVICE
    uint32_t h = 0;
    asm volatile("{cvt.rn.f16x2.e4m3x2 %0, %1;}\n" : "=r"(h) : "h"((uint16_t)pair));
    return __half22float2(reinterpret_cast<__half2&>(h));
#else
    auto one = [](uint32_t b) -> float {
        const uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) {
            const float v = (float)m * (1.0f / 512.0f);
            return (b & 0x80u) ? -v : v;
        }
        const uint32_t bits = ((b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        return __uint_as_float(bits);
    };
    return make_float2(one(pair & 0xFFu), one((pair >> 8) & 0xFFu));
#endif
}

// Scalar E2M1 nibble -> float value (no scale), for fallbacks/tests.
__device__ __forceinline__ float mxfp4_nib_to_f32(uint32_t nib)
{
    static constexpr float MAG[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float v = MAG[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// ---------------------------------------------------------------------------
// sm_89 FP8 mma.sync m16n8k32. Strictly f32 acc by default; bounded k32
// f16-acc opt-in via STRATA_NC_SM89_FP8_F16ACC=1 (mma_fp8_m16n8k32_f16acc below).
// Fragment mapping (laneid: groupID = laneid >> 2, tid = laneid & 3):
//   A[0]: row=groupID,     col=tid*4 + {0..3}
//   A[1]: row=groupID + 8, col=tid*4 + {0..3}
//   A[2]: row=groupID,     col=tid*4 + 16 + {0..3}
//   A[3]: row=groupID + 8, col=tid*4 + 16 + {0..3}
//   B[0]: row=tid*4 + {0..3},      col=groupID   (B is col-major k x n)
//   B[1]: row=tid*4 + 16 + {0..3}, col=groupID
//   D[0]=(groupID, tid*2), D[1]=(groupID, tid*2+1),
//   D[2]=(groupID+8, tid*2), D[3]=(groupID+8, tid*2+1)
// Scalar warp-shuffle fallback, available on every arch (unit-tested directly
// on sm_89 by tests/test_sm89_kernels.cu). The Ada wrapper below dispatches
// here on non-sm_89 builds.
__device__ __forceinline__ void mma_fp8_m16n8k32_f32_scalar(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4])
{
    // Warp-shuffle gather of the fragment bytes, then a plain k=0..31 FMA
    // loop per lane.
    const int lane = (int)(threadIdx.x & 31u);
    const int gid = lane >> 2, tid = lane & 3;
    auto e4m3 = [](uint32_t byte) -> float {
        const uint32_t s = (byte >> 7) & 1u, e = (byte >> 3) & 0xFu, m = byte & 7u;
        float v = (e == 0) ? (m * 0.001953125f)         // subnormal: m/8 * 2^-6 = m/512
                           : (1.f + m * 0.125f) * ldexpf(1.f, (int)e - 7);
        return s ? -v : v;
    };
    float out[4] = {c[0], c[1], c[2], c[3]};
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        const int kh = k >> 4;              // fragment word half (k<16, k>=16)
        const int srctid = (k >> 2) & 3;    // lane tid holding this k's bytes
        const int bytej = k & 3;
        // Fragment layout: A[0]=(gid,k<16), A[1]=(gid+8,k<16), A[2]=(gid,k>=16),
        // A[3]=(gid+8,k>=16), so rows gid/gid+8 for half kh live in words
        // a[kh*2] / a[kh*2+1] on lanes (gid*4+srctid). B bytes for cols
        // tid*2, tid*2+1 live on lanes ((tid*2)*4+srctid) and
        // ((tid*2+1)*4+srctid) in word b[kh].
        const uint32_t a0w = __shfl_sync(0xFFFFFFFFu, a[kh * 2], gid * 4 + srctid);
        const uint32_t a1w = __shfl_sync(0xFFFFFFFFu, a[kh * 2 + 1], gid * 4 + srctid);
        const uint32_t b0w = __shfl_sync(0xFFFFFFFFu, b[kh], tid * 8 + srctid);
        const uint32_t b1w = __shfl_sync(0xFFFFFFFFu, b[kh], tid * 8 + 4 + srctid);
        const float av0 = e4m3((a0w >> (8 * bytej)) & 0xFFu);
        const float av1 = e4m3((a1w >> (8 * bytej)) & 0xFFu);
        const float bv0 = e4m3((b0w >> (8 * bytej)) & 0xFFu);
        const float bv1 = e4m3((b1w >> (8 * bytej)) & 0xFFu);
        out[0] += av0 * bv0;
        out[1] += av0 * bv1;
        out[2] += av1 * bv0;
        out[3] += av1 * bv1;
    }
    d[0] = out[0]; d[1] = out[1]; d[2] = out[2]; d[3] = out[3];
}

__device__ __forceinline__ void mma_fp8_m16n8k32_f32(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4])
{
#if NC_SM89_ADA_DEVICE
    asm(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    mma_fp8_m16n8k32_f32_scalar(d, a, b, c);
#endif
}

// Bounded FP16-acc FP8 MMA (opt-in, STRATA_NC_SM89_FP8_F16ACC=1). Requires the
// packed A values to satisfy |a| <= 224 and |w| <= 6 (E2M1 max), so a single
// k32 dot is <= 32*224*6 = 43,008 < 65,504 (FP16 max) and a k32 block never
// overflows. Accumulate across k32 blocks in FP32 at the call site.
// D layout (f16x2 pairs): d0=(row gid, cols ltid*2/2+1 packed), d1=(row gid+8, ...).
// Caller scales both a and residual a2 by amax/224 (UE8M0 ceil) before packing.
#if defined(__CUDA_ARCH__) && NC_SM89_ADA_DEVICE && ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define NC_SM89_FP8_F16ACC_OK 1
#else
#define NC_SM89_FP8_F16ACC_OK 0
#endif

__device__ __forceinline__ void mma_fp8_m16n8k32_f16acc(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
#if NC_SM89_FP8_F16ACC_OK
    uint32_t h0 = 0, h1 = 0;
    asm(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(h0), "+r"(h1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
    const float2 p0 = __half22float2(reinterpret_cast<__half2&>(h0));
    const float2 p1 = __half22float2(reinterpret_cast<__half2&>(h1));
    d[0] = p0.x; d[1] = p0.y; d[2] = p1.x; d[3] = p1.y;
#else
    const float z4[4] = {0, 0, 0, 0};
    mma_fp8_m16n8k32_f32(d, a, b, z4);
#endif
}

// INT8 tensor-core MMA (Phase 3 scaffold, STRATA_NC_SM89_Q8P_IMMA=1):
// m16n8k32.s32.s8.s8.s32. A-fragment: 4x.b32 (four s8/thread), B: 2x.b32, D: 4x.s32.
__device__ __forceinline__ void mma_int8_m16n8k32_s32(
    int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const int32_t (&c)[4])
{
#if NC_SM89_ADA_DEVICE
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

// Branchless UE8M0 decode (weights never contain e=255 in this engine).
__device__ __forceinline__ float d_e8m0_to_f32_nb(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// ---------------------------------------------------------------------------
// cp.async.cg staging (snippet 3), sm_80+.
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    // Fallback: plain 16-byte smem copy via uint4 registers.
    *static_cast<uint4*>(smem_ptr) = *static_cast<const uint4*>(gmem_ptr);
#endif
}

// Branchless src-size variant: copies `src_bytes` (0,4,8,16; PTX requires a
// multiple of 4 <= 16) and zero-fills the rest of the 16-byte destination.
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int src_bytes)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    uint8_t* d = static_cast<uint8_t*>(smem_ptr);
    const uint8_t* s = static_cast<const uint8_t*>(gmem_ptr);
    const int n = src_bytes < 0 ? 0 : (src_bytes > 16 ? 16 : src_bytes);
    for (int i = 0; i < 16; ++i) d[i] = (i < n) ? s[i] : uint8_t{0};
#endif
}

// Zero-fill variant (src-size 0): for out-of-range tiles.
__device__ __forceinline__ void cp_async_cg_16_zfill(void* smem_ptr, const void* gmem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    uint32_t* d = static_cast<uint32_t*>(smem_ptr);
    d[0] = d[1] = d[2] = d[3] = 0;
#endif
}

__device__ __forceinline__ void cp_async_commit()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Reads 4 nibbles at k0 (byte-aligned multiple of 4) and 4 nibbles at k0+16
// into one uint32_t (2x uint16_t SMEM loads instead of 16 byte loads), then
// unpacks both MMA B-words b[0], b[1] in ONE mxfp4_x8_to_fp8_e4m3_x8 call.
__device__ __forceinline__ void load_mxfp4_mma_b_pair(
    const uint8_t* brow16, int k0_mul4, uint32_t& b0, uint32_t& b1)
{
    const uint16_t h0 = *reinterpret_cast<const uint16_t*>(brow16 + (k0_mul4 >> 1));
    const uint16_t h1 = *reinterpret_cast<const uint16_t*>(brow16 + 8 + (k0_mul4 >> 1));
    const uint32_t packed = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    mxfp4_x8_to_fp8_e4m3_x8(packed, b0, b1);
}

// Gather 8 consecutive E2M1 nibbles (kstart..kstart+7) from a packed 16-byte
// MXFP4 row into a uint32 (nibble j at bits 4j) for mxfp4_x8_to_fp8_e4m3_x8.
__device__ __forceinline__ uint32_t gather8_nib(const uint8_t* row16, int kstart)
{
    uint32_t u = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int k = kstart + j;
        u |= ((uint32_t)((row16[k >> 1] >> (4 * (k & 1))) & 0xFu)) << (4 * j);
    }
    return u;
}
