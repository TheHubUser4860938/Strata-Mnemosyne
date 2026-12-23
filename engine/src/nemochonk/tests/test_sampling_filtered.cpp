// The GPU filter appends candidates in an unspecified order. Plain decoding
// must draw from the same distribution as verification, even at a tied cutoff.
#include "../nc_sampling.hpp"

#include <cstdio>

using namespace strata::nemochonk;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static int compare(const std::vector<float>& logits, const NcSamplingParams& sp, size_t keep) {
    const float high = *std::max_element(logits.begin(), logits.end());
    const float cut = high + sp.temp * std::log(sp.min_p);
    std::vector<std::pair<float, int>> candidates;
    for (int i = 0; i < (int)logits.size(); ++i) {
        if (logits[i] >= cut) candidates.emplace_back(logits[i], i);
    }
    NcSamplingDist ref, filtered;
    nc_sampling_dist(logits.data(), (int)logits.size(), sp, ref);
    CHECK(!ref.greedy && ref.ids.size() == keep);
    // Exercise reuse of a previously greedy output.
    nc_sampling_dist(logits.data(), (int)logits.size(), {}, filtered);
    CHECK(filtered.greedy);
    std::mt19937_64 shuffle(1904), a(42), b(42);
    std::reverse(candidates.begin(), candidates.end());
    for (int trial = 0; trial < 32; ++trial) {
        auto trial_candidates = candidates;
        CHECK(nc_sampling_dist_filtered(trial_candidates, sp, filtered));
        CHECK(!filtered.greedy && filtered.ids == ref.ids);
        CHECK(filtered.w == ref.w && filtered.total == ref.total);
        CHECK(nc_sample_dist(filtered, a) == nc_sample_dist(ref, b) && a == b);
        std::shuffle(candidates.begin(), candidates.end(), shuffle);
    }
    return 0;
}

int main() {
    std::vector<std::pair<float, int>> none;
    NcSamplingDist d;
    CHECK(!nc_sampling_dist_filtered(none, {1.f, .95f, .005f, 32}, d));
    std::vector<std::pair<float, int>> one{{0.f, 15}};
    CHECK(!nc_sampling_dist_filtered(one, {}, d));

    std::vector<float> ties(4000, -1000.f);
    for (int i = 0; i < 64; ++i) ties[i * 61 + 5] = 0.f;
    CHECK(compare(ties, {1.f, 1.f, .005f, 1}, 1) == 0);
    CHECK(compare(ties, {1.f, .5f, .005f, 0}, 32) == 0);
    for (float high : {0.f, 32.f, -21.f}) {
        const float temp = high == 32.f ? .7f : 1.f;
        const float cut = high + temp * std::log(.005f);
        // The FP32 log cutoff is inclusive. Do not apply a second probability cut.
        CHECK(compare({cut, std::nextafter(cut, cut - 1.f), high, std::nextafter(cut, cut + 1.f)},
                      {temp, 1.f, .005f, 32}, 3) == 0);
    }
    CHECK(compare({-2.f, 0.f, 1.f, 1.f, -1.f, -1.f, -100.f}, {.7f, 1.f, .005f, 5}, 5) == 0);
    return 0;
}
