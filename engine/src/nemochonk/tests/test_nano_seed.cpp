// Host only. Compare against the native single-GPU order, not the paged prior.
#include "nc_nano_seed.hpp"
#include <climits>
#include <cstdio>
#include <cstdlib>

using namespace strata::nemochonk::nano;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"%d: %s\n",__LINE__,#x); std::exit(1); } } while (0)

namespace {
// Without a profile require exact preservation, even for a malformed input.
void compare(const Placement& p, const Placement& before, const std::vector<uint64_t>& counts = {}) {
    CHECK(p.bytes == before.bytes && p.pool.size() == before.pool.size());
    for (size_t j=0; j<p.pool.size(); ++j) {
        const auto& a = p.pool[j];
        const auto& b = before.pool[j];
        CHECK(a.offset == b.offset && a.capacity == b.capacity);
        if (counts.empty()) CHECK(a.occupant == b.occupant);
    }
    for (int i=0; i<28; ++i) {
        const auto& m = p.layers[i];
        const auto& old = before.layers[i];
        CHECK(m.policy == old.policy && m.resident == old.resident && m.scratch == old.scratch);
        if (counts.empty()) {
            CHECK(m.slots == old.slots);
            continue;
        }
        // nc_engine.cu: load_moe_experts_placed starts with ascending local IDs.
        std::vector<int> ids(experts);
        std::iota(ids.begin(),ids.end(),0);
        const auto* hits = counts.data()+i*experts;
        std::stable_sort(ids.begin(),ids.end(),[hits](int a,int b) { return hits[a] > hits[b]; });
        for (int s=0; s<experts; ++s) {
            CHECK(m.slots[ids[s]] == (s < m.resident ? s : -1));
            if (s >= m.resident) continue;
            const auto* slot = p.resolve(i,s);
            CHECK(slot && slot->occupant == i*experts+ids[s]);
        }
    }
}

void reject(const Placement& original, const std::vector<uint64_t>& counts) {
    auto p = original;
    CHECK(!seed_split(p,counts));
    compare(p,original);
}
} // namespace

int main() {
    constexpr uint32_t slab = 3342336;
    const std::vector<uint32_t> sizes(28*experts,slab);
    std::vector<uint64_t> counts(sizes.size());
    for (int i=0; i<28; ++i) {
        auto* row = counts.data()+i*experts;
        for (int e=0; e<experts; ++e) row[e] = (e+i)%9;  // ties across the cutoff
        row[i] = UINT64_MAX-1;
        row[experts-1-i] = UINT64_MAX;
        row[32] = (1ULL<<53)+3;
        row[33] = (1ULL<<53)+4;  // distinct integers, same rounded double
    }
    const auto original = counts;
    for (int n : {0,1,3,74,experts}) {
        auto p = place_experts({RoutePolicy::Split,n,0,28ULL*n*slab},sizes,{});
        CHECK(p);
        const auto initial = *p;
        CHECK(seed_split(*p,counts));
        compare(*p,initial,original);
        const auto seeded = *p;
        CHECK(seed_split(*p,{}));
        compare(*p,seeded);
        CHECK(seed_split(*p,counts));
        compare(*p,seeded);
        CHECK(seed_split(*p,std::vector<uint64_t>(counts.size())));
        compare(*p,initial);  // all-zero counts are a profile, unlike empty input
    }

    const auto split = place_experts({RoutePolicy::Split,2,0,56ULL*slab},sizes,{});
    const auto paged = place_experts({RoutePolicy::Paged,0,2,10ULL*slab},sizes,{});
    CHECK(split && paged);
    reject(*paged,counts);
    reject(*paged,{});
    reject(*split,std::vector<uint64_t>(counts.size()-1));
    reject(*split,std::vector<uint64_t>(counts.size()+1));
    const auto corrupt = [&](auto change) {
        auto bad = *split;
        change(bad);
        reject(bad,counts);  // a late error must not reseed earlier layers
    };
    corrupt([](auto& p) { p.layers.front().resident = -1; });
    corrupt([](auto& p) { p.layers.front().resident = INT_MAX; });
    corrupt([](auto& p) { ++p.layers.back().resident; });
    corrupt([](auto& p) { p.layers.back().scratch = 1; });
    corrupt([](auto& p) { p.layers.back().policy = RoutePolicy::Paged; });
    corrupt([](auto& p) { p.layers.back().slots.back() = 0; });
    corrupt([](auto& p) { p.layers.back().slots[1] = -1; });
    corrupt([](auto& p) { p.pool.back().occupant = 1; });  // same ID, wrong MoE
    corrupt([](auto& p) { p.pool.back().occupant = INT_MIN; });
    corrupt([](auto& p) { p.pool.back().occupant = 28*experts; });
    corrupt([](auto& p) { p.pool.back().offset = UINT64_MAX; });
    corrupt([](auto& p) { p.pool.back().capacity -= 16; });
    corrupt([](auto& p) { p.pool.pop_back(); });
    corrupt([](auto& p) { --p.bytes; });
    CHECK(counts == original);
    std::puts("PASS split seeding: native order, footprint, reuse and refusals");
}
