// engine/src/nemochonk/tests/test_cpu_avx512.cpp - Phase 2D: AVX-512 MXFP4 dots vs FP64 oracle.
//
// Contracts under test (mirroring nc_cpu_mxfp4_avx2.cpp):
//   f32 activations:  nc_mxfp4_dot_f32_avx512_impl(packed, scale, x_f32, K)
//   Q8_1 activations: nc_mxfp4q8_dot_avx512_impl(packed, scale, NcCpuActQ8_1*, K)
// Scale rows are UE8M0 bytes, one per 32-weight block. Exit != 0 on failure.
#include "nc_cpu_mxfp4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::nemochonk {
bool nc_cpu_mxfp4q8_avx512_ok();
float nc_mxfp4_dot_f32_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                   const float* x, int K) noexcept;
float nc_mxfp4q8_dot_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const NcCpuActQ8_1* act, int K) noexcept;
// Part B6: 4-row GEMV + row-multi-token AVX-512 impls.
void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t* packed_base, size_t packed_stride,
                                     const uint8_t* scale_base, size_t scale_stride,
                                     const float* x, int K, float out4[4]) noexcept;
// Signed-LUT sibling (K==768): must match the stock GEMV bit for bit.
void nc_mxfp4_gemv_4rows_avx512_signed_impl(const uint8_t* packed_base, size_t packed_stride,
                                            const uint8_t* scale_base, size_t scale_stride,
                                            const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                        const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;
} // namespace strata::nemochonk

using namespace strata::nemochonk;

static uint32_t g_lcg = 99991u;
static uint32_t lcg_u32()
{
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return g_lcg >> 8;
}

static double e2m1_to_f64(uint32_t nib)
{
    static constexpr double MAG[8] = {0., .5, 1., 1.5, 2., 3., 4., 6.};
    const double v = MAG[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static double e8m0_to_f64(uint32_t e) { return e == 0 ? 0.0 : std::ldexp(1.0, (int)e - 127); }

static double nib_at(const uint8_t* packed, int i)
{
    return e2m1_to_f64((packed[i >> 1] >> (4 * (i & 1))) & 0xFu);
}

static void gen_row(std::vector<uint8_t>& packed, std::vector<uint8_t>& scale,
                    std::vector<float>& x, int K)
{
    const int nblk = (K + 31) / 32;
    packed.assign(nblk * 16, 0);
    scale.assign(nblk, 0);
    x.assign(K, 0);
    for (int b = 0; b < nblk; ++b) {
        scale[b] = (uint8_t)(124 + (lcg_u32() % 7)); // 2^-3 .. 2^3-ish scales
        for (int j = 0; j < 16; ++j) packed[b * 16 + j] = (uint8_t)(lcg_u32() & 0xFFu);
    }
    for (int i = 0; i < K; ++i) x[i] = (float)((lcg_u32() % 2000) / 1000.0 - 1.0);
}

int main()
{
    int fails = 0;
    const bool have512 = nc_cpu_mxfp4q8_avx512_ok();
    std::printf("[2D] avx512 dispatch ok=%d\n", (int)have512);

    // env toggle must force off
    setenv("STRATA_NC_CPU_AVX512", "0", 1);
    if (nc_cpu_mxfp4q8_avx512_ok()) {
        std::printf("[2D] FAIL: STRATA_NC_CPU_AVX512=0 not honored\n");
        ++fails;
    } else {
        std::printf("[2D] STRATA_CPU_AVX512=0 honored\n");
    }
    unsetenv("STRATA_NC_CPU_AVX512");
    unsetenv("STRATA_CPU_AVX512");

    setenv("STRATA_CPU_AVX512", "0", 1);
    // (dispatch is consulted by callers; direct impl calls below are the
    // unguarded TU entry points, as with the AVX2 TU contract.)
    unsetenv("STRATA_CPU_AVX512");

    const int Ks[] = {32, 768, 3072, 1000};
    double worst_rel_f32 = 0, worst_rel_q8 = 0;
    for (int K : Ks) {
        for (int rep = 0; rep < 4; ++rep) {
            std::vector<uint8_t> packed, scale;
            std::vector<float> x;
            gen_row(packed, scale, x, K);
            // FP64 oracle (f32 activations)
            double ref = 0;
            for (int i = 0; i < K; ++i)
                ref += e8m0_to_f64(scale[i / 32]) * nib_at(packed.data(), i) * (double)x[i];
            const float got512 = nc_mxfp4_dot_f32_avx512_impl(packed.data(), scale.data(), x.data(), K);
            const float got2 = nc_mxfp4_dot_f32_avx2_impl(packed.data(), scale.data(), x.data(), K);
            const double rel512 = std::fabs((double)got512 - ref) / (1.0 + std::fabs(ref));
            const double rel2 = std::fabs((double)got2 - ref) / (1.0 + std::fabs(ref));
            const double relx = std::fabs((double)got512 - (double)got2) / (1.0 + std::fabs(ref));
            // AVX2 impl contract is K%32==0 (n_blocks = K>>5 drops tails);
            // the tail case exercises the AVX-512 impl against the oracle only.
            worst_rel_f32 = std::fmax(worst_rel_f32,
                                      (K % 32 == 0) ? std::fmax(rel512, relx) : rel512);
            if (rel512 > 2e-4 || (K % 32 == 0 && relx > 2e-4)) {
                std::printf("[2D] FAIL f32 K=%d rep=%d ref=%.6f avx512=%.6f avx2=%.6f "
                            "rel512=%.2e relx=%.2e\n", K, rep, ref, got512, got2, rel512, relx);
                ++fails;
            }
            // Q8_1 activations: quantize x, oracle on dequantized values.
            const int nblk = (K + 31) / 32;
            std::vector<NcCpuActQ8_1> act(nblk);
            double refq = 0;
            for (int b = 0; b < nblk; ++b) {
                float mx = 0;
                for (int j = 0; j < 32; ++j) {
                    const int i = b * 32 + j;
                    if (i < K) mx = std::fmax(mx, std::fabs(x[i]));
                }
                const float d = mx > 0 ? mx / 127.f : 0.f;
                act[b].d = d;
                act[b].s = 0;
                for (int j = 0; j < 32; ++j) {
                    const int i = b * 32 + j;
                    int q = 0;
                    if (i < K && d > 0) q = (int)std::lrint(x[i] / d);
                    q = q < -127 ? -127 : (q > 127 ? 127 : q);
                    act[b].qs[j] = (int8_t)q;
                    if (i < K)
                        refq += e8m0_to_f64(scale[b]) * nib_at(packed.data(), i) * (d * (double)q);
                }
            }
            const float gotq = nc_mxfp4q8_dot_avx512_impl(packed.data(), scale.data(), act.data(), K);
            const double relq = std::fabs((double)gotq - refq) / (1.0 + std::fabs(refq));
            worst_rel_q8 = std::fmax(worst_rel_q8, relq);
            if (relq > 2e-4) {
                std::printf("[2D] FAIL q8 K=%d rep=%d ref=%.6f got=%.6f rel=%.2e\n",
                            K, rep, refq, gotq, relq);
                ++fails;
            }
        }
    }
    std::printf("[2D] worst rel err: f32=%.2e q8=%.2e (tol 2e-4)\n", worst_rel_f32, worst_rel_q8);

    // Part B6: 4-row GEMV + row-multi-token correctness vs FP64 oracle.
    {
        double worst4 = 0, worstm = 0;
        for (int K : Ks) {
            for (int rep = 0; rep < 4; ++rep) {
                // 4 independent rows, contiguous with per-row strides.
                std::vector<std::vector<uint8_t>> pk4(4), sc4(4);
                std::vector<std::vector<float>> xs(1);
                gen_row(pk4[0], sc4[0], xs[0], K);
                std::vector<float> xw = xs[0];
                for (int r = 1; r < 4; ++r) {
                    std::vector<float> xd;
                    gen_row(pk4[r], sc4[r], xd, K);
                }
                const size_t pstride = pk4[0].size(), sstride = sc4[0].size();
                std::vector<uint8_t> pkall(4 * pstride), scall(4 * sstride);
                for (int r = 0; r < 4; ++r) {
                    std::copy(pk4[r].begin(), pk4[r].end(), pkall.begin() + r * (long)pstride);
                    std::copy(sc4[r].begin(), sc4[r].end(), scall.begin() + r * (long)sstride);
                }
                float refs[4];
                for (int r = 0; r < 4; ++r) {
                    double ref = 0;
                    for (int i = 0; i < K; ++i)
                        ref += e8m0_to_f64(sc4[r][i / 32]) * nib_at(pk4[r].data(), i) * (double)xw[i];
                    refs[r] = (float)ref;
                }
                float out4[4] = {0, 0, 0, 0}, out4b[4] = {0, 0, 0, 0};
                nc_mxfp4_gemv_4rows_avx512_impl(pkall.data(), pstride, scall.data(), sstride,
                                                xw.data(), K, out4);
                nc_mxfp4_gemv_4rows_avx2_impl(pkall.data(), pstride, scall.data(), sstride,
                                             xw.data(), K, out4b);
                for (int r = 0; r < 4; ++r) {
                    const double rel = std::fabs((double)out4[r] - refs[r]) / (1.0 + std::fabs((double)refs[r]));
                    worst4 = std::fmax(worst4, rel);
                    if (rel > 2e-4) {
                        std::printf("[b6] FAIL gemv4 K=%d rep=%d row=%d ref=%.6f got=%.6f rel=%.2e\n",
                                    K, rep, r, refs[r], out4[r], rel);
                        ++fails;
                    }
                    if (K % 32 == 0) {
                        const double relb = std::fabs((double)out4b[r] - refs[r]) / (1.0 + std::fabs((double)refs[r]));
                        if (relb > 2e-4) { std::printf("[b6] FAIL gemv4-avx2 K=%d row=%d rel=%.2e\n", K, r, relb); ++fails; }
                    }
                }
                // Row-multi-token: one row, cnt=4 distinct activation vectors.
                const int CNT = 4;
                std::vector<std::vector<float>> xvs(CNT);
                const float* xptrs[4];
                float refm[4], outm[4] = {0, 0, 0, 0}, outmb[4] = {0, 0, 0, 0};
                for (int m = 0; m < CNT; ++m) {
                    xvs[m].assign(K, 0);
                    for (int i = 0; i < K; ++i) xvs[m][i] = (float)((lcg_u32() % 2000) / 1000.0 - 1.0);
                    xptrs[m] = xvs[m].data();
                    double ref = 0;
                    for (int i = 0; i < K; ++i)
                        ref += e8m0_to_f64(sc4[0][i / 32]) * nib_at(pk4[0].data(), i) * (double)xvs[m][i];
                    refm[m] = (float)ref;
                }
                nc_mxfp4_row_multi_tok_avx512_impl(pk4[0].data(), sc4[0].data(), xptrs, CNT, K, outm);
                nc_mxfp4_row_multi_tok_avx2_impl(pk4[0].data(), sc4[0].data(), xptrs, CNT, K, outmb);
                for (int m = 0; m < CNT; ++m) {
                    const double rel = std::fabs((double)outm[m] - refm[m]) / (1.0 + std::fabs((double)refm[m]));
                    worstm = std::fmax(worstm, rel);
                    if (rel > 2e-4) {
                        std::printf("[b6] FAIL multitok K=%d m=%d ref=%.6f got=%.6f rel=%.2e\n", K, m, refm[m], outm[m], rel);
                        ++fails;
                    }
                    if (K % 32 == 0) {
                        const double relb = std::fabs((double)outmb[m] - refm[m]) / (1.0 + std::fabs((double)refm[m]));
                        if (relb > 2e-4) { std::printf("[b6] FAIL multitok-avx2 K=%d m=%d rel=%.2e\n", K, m, relb); ++fails; }
                    }
                }
            }
        }
        std::printf("[b6] worst rel err: gemv4=%.2e multitok=%.2e (tol 2e-4)\n", worst4, worstm);

        // Signed W1 (K=768): exact bitwise parity with the stock GEMV.
        if (have512) {
            const int K = 768;
            const size_t ps = (size_t)(K / 32) * 16, ss = (size_t)(K / 32);
            auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
            int sfails = 0;
            for (int rep = 0; rep < 16; ++rep) {
                std::vector<std::vector<uint8_t>> pk4(4), sc4(4);
                std::vector<float> xw, xd;
                gen_row(pk4[0], sc4[0], xw, K);
                for (int r = 1; r < 4; ++r) gen_row(pk4[r], sc4[r], xd, K);
                if (rep == 1) for (auto& p : pk4) std::fill(p.begin(), p.end(), (uint8_t)0x88); // -0 nibbles
                if (rep == 2) for (auto& s : sc4) std::fill(s.begin(), s.end(), (uint8_t)0);    // zero scales
                if (rep == 3) for (int i = 0; i < K; ++i) xw[(size_t)i] = (i & 1) ? -0.f : 0.f; // signed zeros
                if (rep == 4) for (auto& p : pk4) std::fill(p.begin(), p.end(), (uint8_t)0xFF);
                std::vector<uint8_t> pkall(4 * ps), scall(4 * ss);
                for (int r = 0; r < 4; ++r) {
                    std::copy(pk4[r].begin(), pk4[r].end(), pkall.begin() + r * (long)ps);
                    std::copy(sc4[r].begin(), sc4[r].end(), scall.begin() + r * (long)ss);
                }
                float a[4], b[4];
                nc_mxfp4_gemv_4rows_avx512_impl(pkall.data(), ps, scall.data(), ss, xw.data(), K, a);
                nc_mxfp4_gemv_4rows_avx512_signed_impl(pkall.data(), ps, scall.data(), ss, xw.data(), K, b);
                if (std::memcmp(a, b, sizeof(a)) != 0) {
                    std::printf("[signed] FAIL K=768 rep=%d stock %08x %08x %08x %08x signed %08x %08x %08x %08x\n",
                                rep, bits(a[0]), bits(a[1]), bits(a[2]), bits(a[3]),
                                bits(b[0]), bits(b[1]), bits(b[2]), bits(b[3]));
                    ++sfails;
                }
            }
            std::printf("[signed] K=768 exact parity: 16 cases, %d fails\n", sfails);
            fails += sfails;
        }

        // Throughput: 4-row GEMV over a >L3 buffer, AVX2 vs AVX-512.
        const int K = 3072, GROUPS = 100000;
        std::vector<uint8_t> pk((size_t)GROUPS * 4 * (K / 32) * 16);
        std::vector<uint8_t> sc((size_t)GROUPS * 4 * (K / 32));
        std::vector<float> x(K);
        for (auto& v : pk) v = (uint8_t)lcg_u32();
        for (auto& v : sc) v = (uint8_t)(124 + (lcg_u32() % 7));
        for (auto& v : x) v = (float)((lcg_u32() % 2000) / 1000.0 - 1.0);
        auto bench4 = [&](const char* name, auto&& fn) {
            const auto t0 = std::chrono::steady_clock::now();
            double acc = 0;
            float o4[4];
            for (int g = 0; g < GROUPS; ++g) {
                fn(pk.data() + (size_t)g * 4 * (K / 32) * 16, (size_t)(K / 32) * 16,
                   sc.data() + (size_t)g * 4 * (K / 32), (size_t)(K / 32), o4);
                acc += o4[0] + o4[1] + o4[2] + o4[3];
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[b6] %s: %.2f GB/s (%.3f s, acc=%.3f)\n", name, (double)pk.size() / s / 1e9, s, acc);
            return (double)pk.size() / s / 1e9;
        };
        const double g2 = bench4("avx2 gemv4", [&](const uint8_t* p, size_t ps, const uint8_t* s, size_t ss, float* o) {
            nc_mxfp4_gemv_4rows_avx2_impl(p, ps, s, ss, x.data(), K, o);
        });
        const double g5 = bench4("avx512 gemv4", [&](const uint8_t* p, size_t ps, const uint8_t* s, size_t ss, float* o) {
            nc_mxfp4_gemv_4rows_avx512_impl(p, ps, s, ss, x.data(), K, o);
        });
        std::printf("[b6] gemv4 avx512/avx2 ratio: %.2fx\n", g5 / g2);
        // Multi-token throughput (1 row x cnt=4 tokens): deinterleave per
        // token may eat the gain - measure, don't guess.
        {
            const int CNT = 4, R2 = 400000;
            std::vector<std::vector<float>> xvs(CNT, std::vector<float>(K));
            const float* xptrs[4];
            for (int m = 0; m < CNT; ++m) {
                for (auto& v : xvs[m]) v = (float)((lcg_u32() % 2000) / 1000.0 - 1.0);
                xptrs[m] = xvs[m].data();
            }
            auto benchm = [&](const char* name, auto&& fn) {
                const auto t0 = std::chrono::steady_clock::now();
                double acc = 0;
                float om[4];
                for (int r = 0; r < R2; ++r) {
                    fn(pk.data() + (size_t)(r % GROUPS) * 4 * (K / 32) * 16, sc.data() + (size_t)(r % GROUPS) * 4 * (K / 32), om);
                    acc += om[0] + om[1] + om[2] + om[3];
                }
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                const double gbs = (double)R2 * (K / 32) * 16 / s / 1e9;
                std::printf("[b6] %s: %.2f GB/s (%.3f s, acc=%.3f)\n", name, gbs, s, acc);
                return gbs;
            };
            const double m2 = benchm("avx2 multitok4", [&](const uint8_t* p, const uint8_t* s, float* o) {
                nc_mxfp4_row_multi_tok_avx2_impl(p, s, xptrs, CNT, K, o);
            });
            const double m5 = benchm("avx512 multitok4", [&](const uint8_t* p, const uint8_t* s, float* o) {
                nc_mxfp4_row_multi_tok_avx512_impl(p, s, xptrs, CNT, K, o);
            });
            std::printf("[b6] multitok4 avx512/avx2 ratio: %.2fx\n", m5 / m2);
        }
    }

    // throughput: single pass over a >L3 weight buffer, both ISAs
    {
        const int K = 3072, ROWS = 200000;
        std::vector<uint8_t> packed((size_t)ROWS * (K / 32) * 16);
        std::vector<uint8_t> scale((size_t)ROWS * (K / 32));
        std::vector<float> x(K);
        for (auto& v : packed) v = (uint8_t)lcg_u32();
        for (auto& v : scale) v = (uint8_t)(124 + (lcg_u32() % 7));
        for (auto& v : x) v = (float)((lcg_u32() % 2000) / 1000.0 - 1.0);
        auto bench = [&](const char* name, auto&& fn) {
            const auto t0 = std::chrono::steady_clock::now();
            double acc = 0;
            for (int r = 0; r < ROWS; ++r)
                acc += fn(packed.data() + (size_t)r * (K / 32) * 16,
                          scale.data() + (size_t)r * (K / 32));
            const auto t1 = std::chrono::steady_clock::now();
            const double s = std::chrono::duration<double>(t1 - t0).count();
            const double gbs = (double)packed.size() / s / 1e9;
            std::printf("[2D] %s: %.2f GB/s (%.3f s, acc=%.3f)\n", name, gbs, s, acc);
            return gbs;
        };
        const double g2 = bench("avx2 f32-dot", [&](const uint8_t* p, const uint8_t* s) {
            return nc_mxfp4_dot_f32_avx2_impl(p, s, x.data(), K);
        });
        const double g512 = bench("avx512 f32-dot", [&](const uint8_t* p, const uint8_t* s) {
            return nc_mxfp4_dot_f32_avx512_impl(p, s, x.data(), K);
        });
        std::printf("[2D] avx512/avx2 ratio: %.2fx\n", g512 / g2);
        // Q8_1 activation path (the engine CPU-pool contract): x quantized once.
        std::vector<NcCpuActQ8_1> act(K / 32);
        for (int b = 0; b < K / 32; ++b) {
            float mx = 0;
            for (int j = 0; j < 32; ++j) mx = std::fmax(mx, std::fabs(x[b * 32 + j]));
            act[b].d = mx / 127.f;
            act[b].s = 0;
            for (int j = 0; j < 32; ++j) {
                int q = (int)std::lrint(x[b * 32 + j] / act[b].d);
                act[b].qs[j] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
            }
        }
        bench("avx512 q8-dot", [&](const uint8_t* p, const uint8_t* s) {
            return nc_mxfp4q8_dot_avx512_impl(p, s, act.data(), K);
        });
    }
    std::printf("[2D] %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
