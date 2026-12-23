// Exercise the production worker, including routing to stock for other widths
// and multi-token groups. A one-hot W2 exposes each activated W1 row.
#include "../nc_cpu_mxfp4.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace strata::nemochonk;

static float bf16(float x) {
    auto u = std::bit_cast<uint32_t>(x);
    return std::bit_cast<float>((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u);
}

static bool check(int width, int count, bool signed_w1) {
    constexpr int rows = 96;
    std::mt19937 rng(739);
    // Misaligned, with all nibble codes including negative zero. Small
    // dyadic inputs make the dot sums exact in either reduction order.
    std::vector<uint8_t> w(rows * width / 2 + 1), s(rows * width / 32 + 1);
    std::vector<uint8_t> w2(width * rows / 2), s2(width * rows / 32, 127);
    std::vector<float> x(count * width), out(x.size());
    for (auto& p : w) p = uint8_t(rng());
    for (auto& e : s) e = rng() % 5 ? uint8_t(124 + rng() % 5) : 0;
    for (auto& v : x) v = (int(rng() % 9) - 4) / 64.f;
    for (int r = 0; r < width; ++r)
        w2[(r * rows + r % rows) / 2] = uint8_t(2 << (4 * (r & 1)));

    CpuExpertGroup group;
    group.w1_packed = w.data() + 1;
    group.w1_scale = s.data() + 1;
    group.w2_packed = w2.data();
    group.w2_scale = s2.data();
    group.count = count;
    for (int t = 0; t < count; ++t) {
        group.token_idx[t] = t;
        group.weight[t] = 1.f;
    }
    CpuMxfp4Pool pool(2);
    pool.run_groups(&group, 1, x.data(), out.data(), count, width, rows, 16.f);
    // A signalled dispatch must publish the same rows even if the caller
    // recycles its route descriptor as soon as start_groups_async returns.
    volatile uint32_t completion = 0;
    for (uint32_t seq = 1; seq <= 3; ++seq) {
        auto route = group;
        std::vector<float> async(out.size());
        pool.start_groups_async(&route, 1, x.data(), async.data(), count, width, rows, 16.f, &completion, seq);
        route = {};
        pool.wait_groups_async();
        if (completion != seq || async != out) return false;
    }
    pool.start_groups_async(nullptr, 0, nullptr, nullptr, 0, width, rows, 16.f, &completion, 4);
    pool.wait_groups_async();
    if (completion != 4) return false;
    constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int t = 0; t < count; ++t) {
        for (int r = 0; r < rows; ++r) {
            double dot = 0;
            for (int j = 0; j < width; ++j) {
                const int i = r * width + j;
                const int nib = (w[1 + i / 2] >> (4 * (i & 1))) & 15;
                const int e = s[1 + i / 32];
                if (e) dot += std::ldexp((nib & 8 ? -1. : 1.) * mag[nib & 7], e - 127) * x[t * width + j];
            }
            const float a = dot > 0 ? bf16(16.f * std::tanh(float(dot) / 16.f)) : 0.f;
            for (int i = r; i < width; i += rows) {
                if (out[t * width + i] != bf16(a * a)) {
                    std::fprintf(stderr, "W1 mismatch K=%d count=%d token=%d row=%d\n", width, count, t, r);
                    return false;
                }
            }
        }
    }
    if (!nc_cpu_has_avx2()) return true;
    // Distinguish actual dispatch from the ISA label. The signed kernel
    // cancels x[0]+x[1] before adding x[16]. AVX2 adds x[16] to x[0]
    // first, losing the unit term. Other shapes must still use AVX2.
    std::fill(x.begin(), x.end(), -0.f);
    std::fill(w.begin(), w.end(), 0x88); // two E2M1 negative zeros
    std::fill(out.begin(), out.end(), 0.f);
    x[0] = 67108864.f;
    x[1] = -x[0];
    x[16] = 1.f;
    w[1] = 0x22;
    w[9] = 0x02;
    s[1] = 127;
    pool.run_groups(&group, 1, x.data(), out.data(), count, width, rows, 16.f);
    const bool use_signed = signed_w1 && width == 768 && count == 1;
    return out[0] == (use_signed ? 1.f : 0.f);
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const char* isa = active_mxfp4_cpu_isa();
    std::printf("MXFP4 dispatch: %s\n", isa);
    const bool enabled = std::strcmp(isa, "avx512-signed-w1") == 0;
    if (!enabled && std::strcmp(argv[1], "signed") == 0 && !nc_cpu_has_signed_w1()) return 77;
    if (enabled != (std::strcmp(argv[1], "signed") == 0)) return 1;
    return check(768, 1, enabled) && check(736, 1, enabled) && check(768, 2, enabled) ? 0 : 1;
}
