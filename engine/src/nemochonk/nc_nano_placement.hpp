// Fixed placement for short prefill with no eviction, profile updates or
// concurrent decode. The byte ceiling is explicit, never inferred from free VRAM.
#pragma once

#include "nc_nano_routes.hpp"
#include <numeric>

namespace strata::nemochonk::nano {

struct SlotLimits {
    RoutePolicy policy;
    int per_layer, scratch;
    uint64_t budget;
};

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
    for (uint32_t n : sizes) if (!n || n%16) return std::nullopt;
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
