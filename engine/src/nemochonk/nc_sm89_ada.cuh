// engine/src/nemochonk/nc_sm89_ada.cuh - Isolated sm_89 (Ada Lovelace) primitives for NemoChonk.
//
// Phase 2 sandbox header: bit-exact MXFP4(E2M1)->FP8(E4M3) register unpack,
// mma.sync.aligned.m16n8k32 (f32 accumulate ONLY), and cp.async.cg staging.
// Everything is arch-guarded: Ada paths compile only for __CUDA_ARCH__ == 890
// (__CUDA_ARCH__ >= 800 for cp.async); other archs get scalar fallbacks so
// multi-arch builds keep compiling. Nothing here is wired into the engine
// forward pass yet (Phase 3 integrates behind STRATA_SM89_FAST).
#pragma once

#include <cstdint>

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
#if NC_SM89_ADA_DEVICE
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

// Scalar E2M1 nibble -> float value (no scale), for fallbacks/tests.
__device__ __forceinline__ float mxfp4_nib_to_f32(uint32_t nib)
{
    static constexpr float MAG[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float v = MAG[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// ---------------------------------------------------------------------------
// sm_89 FP8 mma.sync m16n8k32, f32 accumulate (snippet 2). STRICTLY f32 acc:
// no f16-accumulate FP8 MMA anywhere in this header.
// Fragment mapping (laneid: groupID = laneid >> 2, tid = laneid & 3):
//   A[0]: row=groupID,     col=tid*4 + {0..3}
//   A[1]: row=groupID + 8, col=tid*4 + {0..3}
//   A[2]: row=groupID,     col=tid*4 + 16 + {0..3}
//   A[3]: row=groupID + 8, col=tid*4 + 16 + {0..3}
//   B[0]: row=tid*4 + {0..3},      col=groupID   (B is col-major k x n)
//   B[1]: row=tid*4 + 16 + {0..3}, col=groupID
//   D[0]=(groupID, tid*2), D[1]=(groupID, tid*2+1),
//   D[2]=(groupID+8, tid*2), D[3]=(groupID+8, tid*2+1)
__device__ __forceinline__ void mma_fp8_m16n8k32_f32(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4])
{
#if NC_SM89_ADA_DEVICE
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    // Scalar fallback (compile-correctness on non-Ada archs): warp-shuffle
    // gather of the fragment bytes, then a plain k=0..31 FMA loop per lane.
    const int lane = (int)(threadIdx.x & 31u);
    const int gid = lane >> 2, tid = lane & 3;
    auto e4m3 = [](uint32_t byte) -> float {
        const uint32_t s = (byte >> 7) & 1u, e = (byte >> 3) & 0xFu, m = byte & 7u;
        float v = (e == 0) ? (m * 0.015625f)            // subnormal: m/8 * 2^-6
                           : (1.f + m * 0.125f) * ldexpf(1.f, (int)e - 7);
        return s ? -v : v;
    };
    float out[4] = {c[0], c[1], c[2], c[3]};
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        const int kh = k >> 4;              // fragment word half (k<16, k>=16)
        const int srctid = (k >> 2) & 3;    // lane tid holding this k's bytes
        const int bytej = k & 3;
        // A bytes for rows gid and gid+8 live on lanes (gid*4+srctid) in
        // words a[kh] and a[kh+2]; B bytes for cols tid*2, tid*2+1 live on
        // lanes ((tid*2)*4+srctid) and ((tid*2+1)*4+srctid) in word b[kh].
        const uint32_t a0w = __shfl_sync(0xFFFFFFFFu, a[kh], gid * 4 + srctid);
        const uint32_t a1w = __shfl_sync(0xFFFFFFFFu, a[kh + 2], gid * 4 + srctid);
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
#endif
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
