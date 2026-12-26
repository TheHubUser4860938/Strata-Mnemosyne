// Initial host placement only, before loading any resident payloads.
#pragma once

#include "nc_nano_placement.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>

namespace strata::nemochonk::nano {

// Counts use MoE ordinal, then local expert ID. Empty means no learned seed.
inline bool seed_split(Placement& p, const std::vector<uint64_t>& counts) {
    const int n = p.layers.front().resident;
    if ((!counts.empty() && counts.size() != p.layers.size()*experts) ||
        n < 0 || n > experts || p.pool.size() != p.layers.size()*n) return false;

    // Check the entire fixed-stride pool before writing either map. valid()
    // enforces unique inverse slots; every physical slot must also map back.
    const uint64_t slab = n ? p.pool.front().capacity : 0;
    if ((n && !slab) || slab%16 || p.bytes != slab*p.pool.size()) return false;
    for (int i=0; i<int(p.layers.size()); ++i) {
        const auto& m = p.layers[i];
        if (m.policy != RoutePolicy::Split || m.resident != n || !m.valid()) return false;
        const int base = i*experts;
        for (int s=0; s<n; ++s) {
            const int j = i*n+s;
            const auto& slot = p.pool[j];
            if (slot.capacity != slab || slot.offset != slab*j ||
                slot.occupant < base || slot.occupant >= base+experts ||
                m.slots[slot.occupant-base] != s) return false;
        }
    }
    if (counts.empty() || !n) return true;

    // Native 0.2.44 load_moe_experts_placed, no peer: the resident prefix
    // of a stable descending sort on ascending IDs. Keep ties exact at the cut.
    std::array<int,experts> ids;
    for (int i=0; i<int(p.layers.size()); ++i) {
        const int base = i*experts;
        std::iota(ids.begin(),ids.end(),base);
        std::partial_sort(ids.begin(),ids.begin()+n,ids.end(),[&counts](int a,int b) {
            return counts[a] != counts[b] ? counts[a] > counts[b] : a < b;
        });
        auto& slots = p.layers[i].slots;
        slots.fill(-1);
        for (int s=0; s<n; ++s) {
            p.pool[i*n+s].occupant = ids[s];
            slots[ids[s]-base] = s;
        }
    }
    return true;
}

} // namespace strata::nemochonk::nano
