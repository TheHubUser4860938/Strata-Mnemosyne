// engine/src/nemochonk/tests/test_edit_pp8.cpp - host regression tests for
// STRATA_NC_EDIT_PP8 fresh-prefill expert placement (nc_edit_pp8.hpp).
//
// Pure host test: no CUDA, no model. It exercises the same templated
// select/publish logic NcEngine::edit_pp8_finish calls in nc_engine.cu.
// The randomized section cross-checks that logic against an independent
// reference (stable sorts of cold experts by descending count and slots
// by resident count and timestamp).
//
// Run: g++ -std=c++20 -O2 -Wall -Wextra test_edit_pp8.cpp -o test_edit_pp8 && ./test_edit_pp8
#include "../nc_edit_pp8.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>

namespace {

using strata::nemochonk::edit_pp8::Swap;

int g_fails = 0;
void chk(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fails;
    }
}

// MoeLayerWeights-shaped stand-in (same field names/types the logic uses).
struct Layer {
    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint64_t> profile_hits;
    std::vector<uint32_t> expert_hits;
    uint64_t lru_clock = 0;
    bool promo_in_flight = false;
};

Layer make_layer(int experts, const std::vector<int>& slots,
                 const std::vector<uint64_t>& stamps, uint64_t clock) {
    Layer m;
    m.expert_to_slot.assign((size_t)experts, -1);
    m.slot_to_expert = slots;
    m.slot_last_use = stamps;
    m.lru_clock = clock;
    m.profile_hits.assign((size_t)experts, 0);
    m.expert_hits.assign((size_t)experts, 0);
    for (int s = 0; s < (int)slots.size(); ++s) m.expert_to_slot[(size_t)slots[(size_t)s]] = s;
    return m;
}

bool same_layer(const Layer& a, const Layer& b) {
    return a.expert_to_slot == b.expert_to_slot && a.slot_to_expert == b.slot_to_expert &&
           a.slot_last_use == b.slot_last_use && a.profile_hits == b.profile_hits &&
           a.expert_hits == b.expert_hits && a.lru_clock == b.lru_clock &&
           a.promo_in_flight == b.promo_in_flight;
}

// Independent reference, generalized to any expert count.
struct RefCache {
    std::vector<int> slots, stamp, loc, heat;
    int clock = 1;
    RefCache(const std::vector<int>& seed, int experts)
        : slots(seed), stamp(seed.size(), 1), loc((size_t)experts, -1), heat((size_t)experts, 0) {
        for (int j = 0; j < (int)seed.size(); ++j) loc[(size_t)seed[(size_t)j]] = j;
    }
};

int ref_rebalance(RefCache& c, const std::vector<uint64_t>& counts, int cap) {
    std::vector<int> cold, hot;
    for (int e = 0; e < (int)c.loc.size(); ++e)
        if (c.loc[(size_t)e] < 0 && counts[(size_t)e]) cold.push_back(e);
    for (int j = 0; j < (int)c.slots.size(); ++j) hot.push_back(j);
    std::stable_sort(cold.begin(), cold.end(),
                     [&](int a, int b) { return counts[(size_t)a] > counts[(size_t)b]; });
    std::stable_sort(hot.begin(), hot.end(), [&](int a, int b) {
        return std::tie(counts[(size_t)c.slots[(size_t)a]], c.stamp[(size_t)a]) <
               std::tie(counts[(size_t)c.slots[(size_t)b]], c.stamp[(size_t)b]);
    });
    int n = 0;
    for (; n < std::min({cap, (int)cold.size(), (int)hot.size()}); ++n) {
        const int s = hot[(size_t)n], e = cold[(size_t)n], v = c.slots[(size_t)s];
        if (counts[(size_t)e] <= counts[(size_t)v]) break;
        c.loc[(size_t)v] = -1;
        c.slots[(size_t)s] = e;
        c.loc[(size_t)e] = s;
        c.heat[(size_t)e] = 0;
        c.stamp[(size_t)s] = ++c.clock;
    }
    return n;
}

void test_env() {
    using strata::nemochonk::edit_pp8::env_enabled;
    chk(!env_enabled(nullptr), "env null off");
    chk(!env_enabled(""), "env empty off");
    chk(!env_enabled("0"), "env 0 off");
    chk(!env_enabled("00"), "env 00 off");
    chk(!env_enabled("true"), "env true off");
    chk(!env_enabled("01"), "env 01 off");
    chk(!env_enabled("1 "), "env trailing-space off");
    chk(!env_enabled(" 1"), "env leading-space off");
    chk(env_enabled("1"), "env 1 on");
    chk(env_enabled(nullptr, true), "eligible Nano default on");
    for (const char* v : {"0", "", "01", "true", "1 "})
        chk(!env_enabled(v, true), "an explicit opt-out or malformed switch must not enable PP8");
    using strata::nemochonk::edit_pp8::quality_warning;
    chk(!quality_warning(nullptr) && !quality_warning("0") && !quality_warning("true"),
        "silent unless explicitly requested");
    const char* warning = quality_warning("1");
    chk(warning && std::strstr(warning, "STRATA_NC_EDIT_PP8") &&
        std::strstr(warning, "experimental") && std::strstr(warning, "top predictions") &&
        std::strstr(warning, "answer quality is unknown") && std::strstr(warning, "STRATA_NC_EDIT_PP8=0"),
        "explicit opt-in distinguishes prediction changes from unknown answer impact");
    chk(quality_warning(nullptr, true) && !quality_warning("0", true), "default warning and opt-out");
    chk(strata::nemochonk::edit_pp8::kMaxSwapsPerLayer == 8, "cap is 8 per layer");
    chk(strata::nemochonk::edit_pp8::kMaxRows == 32768, "tested row cap is 32768");
    using strata::nemochonk::edit_pp8::eligible;
    chk(eligible(0, 1, 1) && eligible(0, 32768, 32768), "fresh request fits a single chunk");
    chk(!eligible(1, 32, 32768) && !eligible(-1, 32, 32768), "no reuse or reuse error");
    chk(!eligible(0, 0, 32768) && !eligible(0, 32769, 65536), "tested row range only");
    chk(!eligible(0, 1025, 1024), "do not rebalance a multi-chunk prefill");
}

void test_hand_cases() {
    // E=6, slots hold {0,1,2}; prefill counts: residents 5/1/3, cold 3:5, 4:4, 5:1.
    Layer m = make_layer(6, {0, 1, 2}, {10, 5, 7}, 10);
    const std::vector<uint64_t> before(6, 100);
    const uint64_t counts[6] = {5, 1, 3, 5, 4, 1};
    for (int e = 0; e < 6; ++e) m.profile_hits[(size_t)e] = before[(size_t)e] + counts[e];
    m.expert_hits[3] = 99;
    m.expert_hits[4] = 7;
    const Layer pristine = m;

    std::vector<Swap> swaps;
    chk(strata::nemochonk::edit_pp8::select_swaps(m, before.data(), before.size(), 19, swaps),
        "hand select ok");
    chk(same_layer(m, pristine), "select does not mutate");
    chk(swaps.size() == 2, "hand swap count == 2 (strict improvement stops at 1<=5)");
    if (swaps.size() == 2) {
        chk(swaps[0].slot == 1 && swaps[0].old_id == 1 && swaps[0].new_id == 3, "hand swap[0] slot1 1->3");
        chk(swaps[1].slot == 2 && swaps[1].old_id == 2 && swaps[1].new_id == 4, "hand swap[1] slot2 2->4");
    }
    chk(strata::nemochonk::edit_pp8::publish_swaps(m, swaps), "hand publish ok");
    chk(m.slot_to_expert == std::vector<int>({0, 3, 4}), "hand slots after publish");
    chk(m.expert_to_slot[1] == -1 && m.expert_to_slot[3] == 1 && m.expert_to_slot[4] == 2,
        "hand maps after publish");
    chk(m.expert_hits[3] == 0 && m.expert_hits[4] == 0, "publish resets incoming heat");
    chk(m.expert_hits[1] == pristine.expert_hits[1], "evicted expert heat untouched");
    chk(m.slot_last_use == std::vector<uint64_t>({10, 11, 12}) && m.lru_clock == 12,
        "publish stamps ++lru_clock in order");
    chk(m.profile_hits == pristine.profile_hits, "profile_hits preserved by publish");
    chk(strata::nemochonk::edit_pp8::valid_maps(m), "valid after publish");

    // Strict inequality: best cold count equals best victim count -> no swap.
    Layer eq = make_layer(4, {0, 1}, {1, 2}, 2);
    const std::vector<uint64_t> zero4(4, 0);
    eq.profile_hits = {3, 9, 3, 1};  // cold 2 (3) vs victim slot0 (3): not strictly greater... slot1 is 9
    std::vector<Swap> none;
    chk(strata::nemochonk::edit_pp8::select_swaps(eq, zero4.data(), zero4.size(), 16, none) &&
            none.empty(),
        "equal best counts -> no swap");
}

void test_failure_noops() {
    Layer m = make_layer(6, {0, 1, 2}, {1, 2, 3}, 3);
    const std::vector<uint64_t> before = {10, 10, 10, 10, 10, 10};
    m.profile_hits = {12, 11, 13, 15, 14, 11};  // deltas sum to 16
    const Layer pristine = m;
    std::vector<Swap> out;
    Layer invalid = m;
    invalid.expert_to_slot[3] = -2;
    chk(!strata::nemochonk::edit_pp8::maps_consistent(invalid), "reject invalid nonresident sentinel");

    chk(!strata::nemochonk::edit_pp8::select_swaps(m, before.data(), before.size(), 15, out) &&
            out.empty() && same_layer(m, pristine),
        "total mismatch -> false, no mutation");
    chk(!strata::nemochonk::edit_pp8::select_swaps(m, before.data(), 5, 16, out) && out.empty(),
        "before size mismatch -> false");
    chk(!strata::nemochonk::edit_pp8::select_swaps(m, nullptr, 6, 16, out) && out.empty(),
        "null before -> false");
    chk(!strata::nemochonk::edit_pp8::select_swaps(m, before.data(), 6, 0, out) && out.empty(),
        "zero expected -> false");

    Layer decreased = m;
    decreased.profile_hits[4] = 9;  // below snapshot
    chk(!strata::nemochonk::edit_pp8::select_swaps(decreased, before.data(), 6, 16, out) &&
            out.empty(),
        "profile decrease -> false");

    Layer promo = m;
    promo.promo_in_flight = true;
    chk(strata::nemochonk::edit_pp8::maps_consistent(promo), "in-flight promo still structurally consistent");
    chk(!strata::nemochonk::edit_pp8::valid_maps(promo), "in-flight promo not valid for select/publish");
    chk(!strata::nemochonk::edit_pp8::select_swaps(promo, before.data(), 6, 16, out) && out.empty(),
        "in-flight promo -> select false");

    // Direct H2D promotion unmaps the victim until the copy commits.
    promo.slot_to_expert[0] = -1;
    promo.expert_to_slot[0] = -1;
    chk(strata::nemochonk::edit_pp8::maps_consistent(promo),
        "pending LRU copy must not block the next prefill snapshot");
    chk(!strata::nemochonk::edit_pp8::valid_maps(promo), "cannot publish into a pending slot");
    promo.promo_in_flight = false;
    chk(!strata::nemochonk::edit_pp8::maps_consistent(promo), "unclaimed hole still rejected");
    promo.slot_to_expert[0] = 4;
    promo.expert_to_slot[4] = 0;
    chk(strata::nemochonk::edit_pp8::valid_maps(promo), "completed promotion enables selection");

    Layer broken = m;
    broken.expert_to_slot[0] = 2;  // slot 2 holds expert 2, not 0
    chk(!strata::nemochonk::edit_pp8::maps_consistent(broken), "broken inverse map detected");
    chk(!strata::nemochonk::edit_pp8::select_swaps(broken, before.data(), 6, 16, out) && out.empty(),
        "broken map -> select false");

    // Stale/duplicate publish must fail without any mutation (validate-all-first).
    Layer pub = make_layer(6, {0, 1, 2}, {1, 2, 3}, 3);
    const Layer pub_pristine = pub;
    const std::vector<Swap> stale = {{0, 0, 3}, {0, 0, 4}};  // duplicate slot
    chk(!strata::nemochonk::edit_pp8::publish_swaps(pub, stale) && same_layer(pub, pub_pristine),
        "duplicate-slot publish -> false, untouched");
    const std::vector<Swap> wrong_old = {{1, 0, 3}};  // slot 1 holds expert 1
    chk(!strata::nemochonk::edit_pp8::publish_swaps(pub, wrong_old) && same_layer(pub, pub_pristine),
        "wrong old_id publish -> false, untouched");
    const std::vector<Swap> resident_new = {{1, 1, 2}};  // expert 2 already resident
    chk(!strata::nemochonk::edit_pp8::publish_swaps(pub, resident_new) && same_layer(pub, pub_pristine),
        "resident new_id publish -> false, untouched");
    const std::vector<Swap> good = {{1, 1, 3}};
    Layer exhausted = pub;
    exhausted.lru_clock = UINT64_MAX;
    const auto prior = exhausted;
    chk(!strata::nemochonk::edit_pp8::publish_swaps(exhausted, good) && same_layer(exhausted, prior),
        "do not wrap the LRU stamp");
    chk(strata::nemochonk::edit_pp8::publish_swaps(pub, good) && pub.slot_to_expert[1] == 3,
        "valid publish applies");
}

void test_random_parity() {
    std::mt19937 rng(786);
    for (int trial = 0; trial < 500; ++trial) {
        const int experts = (trial % 5 == 4) ? 37 : 512;  // Nano plus a small-E shape
        const int cap_slots = (trial % 5 == 4) ? 9 : (127 + trial % 15);
        const int nslots = std::min(cap_slots, experts);
        std::vector<int> all((size_t)experts);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), rng);
        Layer m;
        m.slot_to_expert.assign(all.begin(), all.begin() + nslots);
        RefCache c(m.slot_to_expert, experts);
        m.expert_to_slot = c.loc;
        for (int j = 0; j < nslots; ++j)
            m.slot_last_use.push_back(c.stamp[(size_t)j] = rng() % 120);
        c.clock = 120;
        m.lru_clock = 120;
        std::vector<uint64_t> before;
        std::vector<uint64_t> counts((size_t)experts);
        uint64_t sum = 0;
        for (int e = 0; e < experts; ++e) {
            m.expert_hits.push_back(c.heat[(size_t)e] = (int)(rng() % 20));
            const uint64_t prev = (1ULL << 33) + rng() % 400;
            before.push_back(prev);
            counts[(size_t)e] = (trial % 5 == 0) ? 1 : rng() % 11;
            sum += counts[(size_t)e];
            m.profile_hits.push_back(prev + counts[(size_t)e]);
        }
        const Layer pristine = m;
        std::vector<Swap> swaps;
        chk(strata::nemochonk::edit_pp8::select_swaps(m, before.data(), before.size(), sum, swaps),
            "random select ok");
        chk(same_layer(m, pristine), "random select non-mutating");
        const int expected = ref_rebalance(c, counts, 8);
        chk((int)swaps.size() == expected, "random swap count parity with oracle");
        if (trial % 5 == 0) chk(expected == 0, "all-equal counts -> zero swaps");
        chk(strata::nemochonk::edit_pp8::publish_swaps(m, swaps), "random publish ok");
        chk(m.slot_to_expert == c.slots, "random slots parity");
        chk(m.profile_hits == pristine.profile_hits, "random profile preserved");
        bool maps_ok = true;
        for (int e = 0; e < experts; ++e)
            maps_ok &= (m.expert_to_slot[(size_t)e] == c.loc[(size_t)e] &&
                        (int)m.expert_hits[(size_t)e] == c.heat[(size_t)e]);
        for (int j = 0; j < nslots; ++j)
            maps_ok &= ((int)m.slot_last_use[(size_t)j] == c.stamp[(size_t)j]);
        maps_ok &= ((int)m.lru_clock == c.clock);
        chk(maps_ok, "random maps/heat/stamps/clock parity");
        if (g_fails > 20) return;  // avoid log spam on systematic breakage
    }
}

}  // namespace

int main() {
    test_env();
    test_hand_cases();
    test_failure_noops();
    test_random_parity();
    if (g_fails) {
        std::fprintf(stderr, "FAILED %d checks\n", g_fails);
        return 1;
    }
    std::puts("PASS edit_pp8: env gate, hand cases, failure no-ops, 500-trial oracle parity");
    return 0;
}
