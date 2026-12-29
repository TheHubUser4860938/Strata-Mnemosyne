// Host correctness for ncx::heat::Batch::pick: exact-capacity victim vs an independent oracle.
#include "ncx/ncx_heat.hpp"
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
using namespace ncx::heat;
static int fails;
#define CHECK_EQ(got, want) do { const long long g_ = (long long)(got), w_ = (long long)(want); \
    if (g_ != w_) { std::fprintf(stderr, "line %d: got %lld, want %lld\n", __LINE__, g_, w_); ++fails; } } while (0)
// Reference: eligible exact-cap slots ordered by (score, last, slot); a free slot (expert -1) scores -1.
static int oracle(const View& v, uint32_t need) {
    int best = -1; double bs = 0; uint64_t bl = 0;
    for (int i = 0; i < v.n; ++i) {
        if (v.protect[i] || v.promo[i] == v.generation || v.cap[i] != need) continue;
        const double sc = v.expert[i] < 0 ? -1.0 : v.scores[v.expert[i]];
        if (best < 0 || sc < bs || (sc == bs && (v.last[i] < bl || (v.last[i] == bl && i < best)))) { best = i; bs = sc; bl = v.last[i]; }
    }
    return best;
}
int main() {
    // Extra admissions only: an expert on row zero recurs in a later row.
    CHECK_EQ(admit_reuse(true, 0, 1, 0.75f, 5, 8), 1);
    CHECK_EQ(admit_reuse(true, 0, 7, 0.75f, 6, 8), 1);  // original tie
    CHECK_EQ(admit_reuse(true, 0, 1, 0.75f, 4, 8), 0);  // relaxed tie
    CHECK_EQ(admit_reuse(true, 0, 1, 0.75f, 7, 8), 0);  // already hot-bound
    CHECK_EQ(admit_reuse(true, 0, 0, 0.75f, 5, 8), 0);
    CHECK_EQ(admit_reuse(true, 1, 2, 0.75f, 5, 8), 0);  // draft rows only
    CHECK_EQ(admit_reuse(false, 0, 1, 0.75f, 5, 8), 0);
    CHECK_EQ(admit_reuse(true, 0, 1, 0.50f, 5, 8), 0);
    CHECK_EQ(admit_reuse(true, 0, 1, 1.25f, 5, 8), 0);

    std::mt19937_64 rng(0x24520261229ULL);
    std::vector<int> simds{0}; if (avx512_available()) simds.push_back(1);  // SIMD only on runtime support
    const int batches[] = {0, 1};
    // Deterministic core: free win, >32-bit last ties, slot ties, exclusions, rejection, exhaustion.
    {
        const uint64_t GEN = (1ULL << 32) + 9, OLD = GEN - 1, BIG = 1ULL << 32;
        const int expert[] = {0, 1, 2, -1, 3, 4, 5, 6, 7, 8, 9};
        const double scores[] = {2, 1, 1, 0, 0, 1, 1, 0, 0, 3};
        const uint32_t cap[] = {100, 100, 100, 100, 100, 100, 100, 100, 101, 99, 100};
        const uint64_t last[] = {5, BIG + 10, 10, 999, 0, 0, 10, BIG + 10, 0, 0, 0};
        const uint64_t promo[] = {OLD, OLD, OLD, OLD, OLD, GEN, OLD, OLD, OLD, OLD, 9};  // slot 10: low bits == GEN, full value differs
        const char prot0[] = {0, 0, 0, 0, static_cast<char>(-1), 0, 0, 0, 0, 0, 0};  // slot 4: nonzero protect, best score, excluded
        for (int simd : simds) for (int batch : batches) {
            std::vector<char> prot(prot0, prot0 + 11); Batch b;
            View v{11, prot.data(), promo, GEN, cap, expert, last, scores};
            auto take = [&](int want, uint32_t need) {
                const int got = b.pick(v, need, batch != 0, simd != 0);
                CHECK_EQ(got, want);
                if (got >= 0) prot[(size_t)got] = 1;
            };
            CHECK_EQ(b.pick(v, 100, batch != 0, simd != 0), 3);  // free slot wins at score -1
            CHECK_EQ(b.reused, 0);  // first pick scans
            CHECK_EQ(b.pick(v, 100, batch != 0, simd != 0), 3);  // rejection: winner stays eligible
            CHECK_EQ(b.reused, batch != 0);  // repeated pick reuses the cached candidate
            prot[3] = 1;
            take(2, 100);
            CHECK_EQ(b.reused, batch != 0);  // next exact-cap candidate comes from the cache
            take(6, 100); take(1, 100); take(7, 100); take(0, 100); take(10, 100);
            CHECK_EQ(b.pick(v, 100, batch != 0, simd != 0), -1);  // exhausted; 101/99 are not exact-cap fallbacks
            take(8, 101);
            CHECK_EQ(b.reused, 0);  // changed need scans again
            take(9, 99);  // changed need after exhaustion
            CHECK_EQ(b.pick(v, 101, batch != 0, simd != 0), -1); CHECK_EQ(b.pick(v, 99, batch != 0, simd != 0), -1);
        }
    }
    // Tails around the 8-wide SIMD block: only the last slot has the needed capacity.
    for (int n : {1, 7, 8, 9, 15, 16, 17, 33}) {
        std::vector<uint32_t> cap((size_t)n, 7); cap.back() = 100;
        std::vector<int> expert((size_t)n, -1); std::vector<char> prot((size_t)n, 0);
        std::vector<uint64_t> promo((size_t)n, 0), last((size_t)n, 0); const double scores[] = {0};
        View v{n, prot.data(), promo.data(), 123, cap.data(), expert.data(), last.data(), scores};
        for (int simd : simds) for (int batch : batches) { Batch b; CHECK_EQ(b.pick(v, 100, batch != 0, simd != 0), n - 1); CHECK_EQ(b.pick(v, 101, batch != 0, simd != 0), -1); }
    }
    // Deterministic randomized groups: one Batch per group, protect only grows, needs cycle through 8 caps.
    const uint32_t needs[] = {1, 5, 100, 101, 1000, 70000, 1u << 20, 0xfffffffeu};
    const double score_pool[] = {-1.0, 0.0, 0.5, 1.0, 1.0, 2.5};
    for (int trial = 0; trial < 200; ++trial) {
        const int ns[] = {0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 33, 40};
        const int n = ns[rng() % 12], alloc = n > 0 ? n : 1; const uint64_t gen = (1ULL << 32) + 7;
        std::vector<uint32_t> cap((size_t)alloc); std::vector<int> expert((size_t)alloc);
        std::vector<uint64_t> promo((size_t)alloc), last((size_t)alloc); std::vector<char> prot0((size_t)alloc, 0);
        std::vector<double> scores(6); for (auto& s : scores) s = score_pool[rng() % 6];
        for (int i = 0; i < n; ++i) {
            cap[(size_t)i] = needs[rng() % 8];
            expert[(size_t)i] = rng() % 3 == 0 ? -1 : (int)(rng() % 6);
            last[(size_t)i] = rng() % 4 == 0 ? ((rng() % 4) << 32) | (rng() % 5) : rng() % 5;
            const uint64_t pc = rng() % 5; promo[(size_t)i] = pc == 0 ? gen : pc == 1 ? gen - 1 : pc == 2 ? 9 : gen + 1;
            prot0[(size_t)i] = rng() % 4 == 0;
        }
        for (int simd : simds) for (int batch : batches) {
            std::vector<char> prot = prot0; Batch b;
            View v{n, prot.data(), promo.data(), gen, cap.data(), expert.data(), last.data(), scores.data()};
            for (int step = 0; step < 14; ++step) {
                const uint32_t need = needs[rng() % 8]; const int want = oracle(v, need);
                const int got = b.pick(v, need, batch != 0, simd != 0); CHECK_EQ(got, want);
                if (got < 0) continue;
                if (rng() % 3 == 0) CHECK_EQ(b.pick(v, need, batch != 0, simd != 0), got);  // rejection leaves it eligible
                if (rng() % 2) prot[(size_t)got] = 1;  // admission: protect only grows within the group
            }
        }
    }
    if (fails) { std::fprintf(stderr, "ncx heat pick: %d failure(s)\n", fails); return 1; }
    std::printf("ncx heat pick: exact-oracle, tails, ties, exclusions, exhaustion/rejection passed (avx512 %s)\n", avx512_available() ? "supported" : "not supported");
    return 0;
}
