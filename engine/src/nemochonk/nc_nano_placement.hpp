// Host-side pool sizing and initial placement. Explicit diagnostic limits
// and automatic limits use the same ranking and slot layout.
#pragma once

#include "nc_nano_routes.hpp"
#include <algorithm>
#include <numeric>

namespace strata::nemochonk::nano {

struct SlotLimits {
    RoutePolicy policy;
    int per_layer, scratch;
    uint64_t budget;

    // Check the request before sizing. The fixed diagnostic keeps its
    // original 74 slots; automatic Split does not inherit that quota.
    bool supports_team(int workers, bool automatic) const {
        if (policy != RoutePolicy::Split || scratch || (workers != 7 && workers != 8))
            return false;
        return automatic ? !per_layer && !budget
                         : per_layer == 74 && budget == 74ULL*28*3342336;
    }
};

// Current device bytes before the pool. Live usage already includes the
// arena's allocated bytes (including mapped pages), libraries and other users.
struct PoolBudget {
    uint64_t total, free, allocated, arena, cap, reserve;
    uint64_t growth = 0;  // device bytes still to map, excluding host pages
};

inline std::optional<SlotLimits> auto_slots(RoutePolicy policy,PoolBudget b,uint32_t largest) {
    if (!largest || largest%16 || b.free>b.total || (b.cap==0)==(b.reserve==0))
        return std::nullopt;
    if (b.allocated>b.total-b.free || b.growth>b.free) return std::nullopt;

    // Size every bound as if mapping were complete. The snapshot checks
    // guarantee allocated + growth <= total, so neither update can wrap.
    b.free -= b.growth;
    b.allocated += b.growth;
    const uint64_t used = b.total-b.free;
    const auto room = [](uint64_t limit,uint64_t cost) { return limit>cost ? limit-cost : 0; };

    // The launcher cap is already net of reserve. NCX's Ada free floor
    // constrains live free only; with a native reserve, limit-used is free-reserve.
    const uint64_t limit = b.cap ? std::min(b.cap,b.total) : room(b.total,b.reserve);
    uint64_t avail = std::min(room(limit,used),room(b.arena,b.allocated));
    if (b.cap) avail = std::min(avail,room(b.free,384ULL<<20));

    if (policy==RoutePolicy::Split) {
        // Native Ada analytic bound, independent of the live free bound.
        if (largest!=3342336) return std::nullopt;
        avail = std::min(avail,room(room(limit,b.allocated),768ULL<<20));
        const uint64_t set = 28ULL*largest;
        const uint64_t count = std::min<uint64_t>(experts,avail/set);
        if (!count) return std::nullopt;
        return SlotLimits{policy,int(count),0,count*set};
    }
    if (policy!=RoutePolicy::Paged) return std::nullopt;

    // NCX Ada pool granularity and scratch rule. The full-size resident
    // prefix (up to 16) plus scratch must cover ten simultaneous decode
    // misses. Prefill needs equal scratch halves; don't retune odd counts.
    avail &= ~uint64_t(16383);
    const int equivalent = int(std::min<uint64_t>(28*experts,avail/largest));
    if (equivalent<routes) return std::nullopt;
    const int scratch = std::min(equivalent/2,std::clamp(equivalent/8,16,128));
    if (scratch%2) return std::nullopt;
    return SlotLimits{policy,0,scratch,avail};
}

struct PoolSlot {
    int occupant;  // global expert (MoE ordinal * experts + id); -1 for scratch
    uint64_t offset;
    uint32_t capacity;
};

struct Placement {
    std::array<RouteLayout,28> layers;
    std::vector<PoolSlot> pool;
    uint64_t bytes = 0;

    const PoolSlot* resolve(int layer, int slot) const {
        if (layer < 0 || layer >= int(layers.size()) || slot < 0) return nullptr;
        const auto& m = layers[layer];
        if (slot >= m.resident+m.scratch) return nullptr;
        const size_t i = m.policy == RoutePolicy::Split ? size_t(layer)*m.resident+slot : size_t(slot);
        return i < pool.size() ? &pool[i] : nullptr;
    }
};

namespace placement {
// NCX's Nano traffic weights and stable seeding order (ncx_main.cu).
// Uniform/missing priors follow the 0.2.44 round-robin rule.
constexpr std::array<float,28> priority{
    1.40f,1.38f,1.35f,1.32f,1.30f,1.28f,1.15f,1.12f,1.10f,1.08f,1.05f,1.03f,
    1.00f,1.00f,1.00f,1.00f,0.98f,0.98f,0.96f,0.96f,0.94f,0.94f,0.92f,0.92f,
    0.90f,0.90f,0.88f,0.88f
};

inline std::vector<int> ranked(const std::vector<uint32_t>& sizes,const std::vector<float>& prior) {
    std::vector<int> order(sizes.size());
    std::iota(order.begin(),order.end(),0);
    const auto ends = std::minmax_element(prior.begin(),prior.end());
    const bool uniform = prior.empty() || *ends.second - *ends.first <= 1e-7f;
    std::stable_sort(order.begin(),order.end(),[&](int a,int b) {
        const float wa = priority[a/experts], wb = priority[b/experts];
        if (uniform) {
            if (a%experts != b%experts) return a%experts < b%experts;
            return wa > wb;
        }
        const double ha = double(prior[a])*wa, hb = double(prior[b])*wb;
        const double da = ha/sizes[a], db = hb/sizes[b];
        return da != db ? da > db : ha > hb;
    });
    return order;
}
} // namespace placement

inline std::optional<Placement> place_experts(SlotLimits lim, const std::vector<uint32_t>& sizes,
                                               const std::vector<float>& prior) {
    if (sizes.size() != 28*experts || (!prior.empty() && prior.size() != sizes.size()))
        return std::nullopt;
    for (uint32_t n : sizes)
        if (!n || n%16 || (lim.policy==RoutePolicy::Split && n!=sizes.front())) return std::nullopt;
    for (float w : prior) if (!std::isfinite(w) || w < 0 || w > 1) return std::nullopt;
    Placement p{};
    for (auto& m : p.layers) {
        m.policy = lim.policy;
        m.slots.fill(-1);
    }
    if (lim.policy == RoutePolicy::Split) {
        if (lim.per_layer < 0 || lim.per_layer > experts || lim.scratch) return std::nullopt;
        for (int i=0; i<28; ++i) {
            auto& m = p.layers[i];
            m.resident = lim.per_layer;
            for (int s=0; s<m.resident; ++s) {
                const int g = i*experts+s;
                if (sizes[g] > lim.budget-p.bytes) return std::nullopt;
                m.slots[s] = s;
                p.pool.push_back({g,p.bytes,sizes[g]});
                p.bytes += sizes[g];
            }
        }
        return p;
    }
    if (lim.policy != RoutePolicy::Paged || lim.per_layer || lim.scratch < 2 ||
        lim.scratch > experts || lim.scratch%2) return std::nullopt;
    const uint32_t largest = *std::max_element(sizes.begin(),sizes.end());
    const int equivalent = int(std::min<uint64_t>(sizes.size(),lim.budget/largest));
    if (equivalent < std::max(8,2*lim.scratch)) return std::nullopt;
    // Reserve full-sized scratch at the start. Its logical slot numbers
    // follow the residents, so a resident slot never aliases a refill.
    p.bytes = uint64_t(largest)*lim.scratch;
    const size_t full = std::min(16,equivalent-lim.scratch);
    for (int g : placement::ranked(sizes,prior)) {
        const uint32_t n = p.pool.size() < full ? largest : sizes[g];
        if (n > lim.budget-p.bytes) break;
        p.layers[g/experts].slots[g%experts] = int(p.pool.size());
        p.pool.push_back({g,p.bytes,n});
        p.bytes += n;
    }
    for (auto& m : p.layers) {
        m.resident = int(p.pool.size());
        m.scratch = lim.scratch;
    }
    for (int i=0; i<lim.scratch; ++i)
        p.pool.push_back({-1,uint64_t(i)*largest,largest});
    return p;
}

} // namespace strata::nemochonk::nano
