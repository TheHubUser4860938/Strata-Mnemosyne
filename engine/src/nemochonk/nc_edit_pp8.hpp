// engine/src/nemochonk/nc_edit_pp8.hpp - STRATA_NC_EDIT_PP8 placement logic.
//
// After one fresh (nothing-reused) text prefill in the native pipe, copy the
// eight non-resident experts with the highest prefill route counts into the
// eight slots whose residents were used least in that prefill (ties: oldest
// LRU stamp, then lowest slot). This is the A19/PP8 rebalance from the
// IEM9 Signed editing stack, minus its research counters/logging.
//
// Pure host logic: no CUDA and no engine types. `Layer` is any
// MoeLayerWeights-shaped struct providing expert_to_slot, slot_to_expert,
// slot_last_use, profile_hits, expert_hits, lru_clock and promo_in_flight.
// Callers validate every precondition before launching any copy, so a
// `false` return means "do nothing" (publication is still all-or-nothing:
// publish_swaps validates every swap before mutating any map).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

namespace strata::nemochonk::edit_pp8 {

inline constexpr int kMaxSwapsPerLayer = 8;
// Tested freshness window (the IEM9 Signed panel used --chunk 32768).
// Longer fresh prefills stay a no-op rather than extrapolating the rule.
inline constexpr int kMaxRows = 32768;

inline bool eligible(int reused, int rows, int chunk) {
    return reused == 0 && rows > 0 && rows <= chunk && rows <= kMaxRows;
}

// Only an absent switch inherits the loaded model's policy.
inline bool env_enabled(const char* value, bool default_on = false) {
    return value ? std::strcmp(value, "1") == 0 : default_on;
}

inline const char* quality_warning(const char* value, bool default_on = false) {
    return env_enabled(value, default_on)
        ? "[nc] WARNING: experimental PP8 placement enabled for eligible prompts. "
          "PP8 changed top predictions in testing. Its effect on answer quality is unknown. "
          "Set STRATA_NC_EDIT_PP8=0 to disable it.\n"
        : nullptr;
}

struct Swap {
    int slot = -1;
    int old_id = -1;
    int new_id = -1;
};

// Structural map invariants, ignoring async promotion state. A promotion in
// flight is fine here: the snapshot in edit_pp8_begin only reads
// profile_hits, which promotions never change.
template <class Layer>
inline bool maps_consistent(const Layer& m) {
    const size_t experts = m.expert_to_slot.size();
    if (experts == 0 || m.profile_hits.size() != experts || m.expert_hits.size() != experts)
        return false;
    if (m.slot_to_expert.size() != m.slot_last_use.size() || m.slot_to_expert.size() > experts)
        return false;
    for (size_t s = 0; s < m.slot_to_expert.size(); ++s) {
        const int e = m.slot_to_expert[s];
        // Direct promotions unmap their victim before the asynchronous
        // copy. Only the count snapshot may see this temporary hole;
        // valid_maps requires a completed copy and a full inverse map.
        if (e == -1 && m.promo_in_flight) continue;
        if (e < 0 || (size_t)e >= experts) return false;
        if (m.expert_to_slot[(size_t)e] != (int)s) return false;
        if (m.slot_last_use[s] > m.lru_clock) return false;
    }
    for (size_t e = 0; e < experts; ++e) {
        const int s = m.expert_to_slot[e];
        if (s == -1) continue;
        if (s < 0 || (size_t)s >= m.slot_to_expert.size() || m.slot_to_expert[(size_t)s] != (int)e)
            return false;
    }
    return true;
}

// Selection/publication also require no promotion in flight: commit first,
// then decide, so resident slots and LRU stamps are final.
template <class Layer>
inline bool valid_maps(const Layer& m) {
    return !m.promo_in_flight && maps_consistent(m);
}

// Choose swaps for one layer from per-expert route-count deltas
// (profile_hits - before). Requires the deltas to sum to exactly
// `expected_routes` (rows * experts-per-token for a complete fresh
// prefill); any mismatch means the counts do not describe this prefill
// (append/resume/other forwards interleaved) and the caller must no-op.
// Never mutates `m`. On false, `out` is cleared.
template <class Layer>
inline bool select_swaps(const Layer& m, const uint64_t* before, size_t before_count,
                         uint64_t expected_routes, std::vector<Swap>& out) {
    out.clear();
    if (before == nullptr || expected_routes == 0 || !valid_maps(m)) return false;
    const size_t experts = m.expert_to_slot.size();
    if (before_count != experts) return false;

    std::vector<uint64_t> count(experts);
    std::vector<int> incoming;
    incoming.reserve(experts);
    uint64_t total = 0;
    for (size_t e = 0; e < experts; ++e) {
        if (m.profile_hits[e] < before[e]) return false;
        count[e] = m.profile_hits[e] - before[e];
        if (count[e] > expected_routes) return false;
        if (count[e] > std::numeric_limits<uint64_t>::max() - total) return false;
        total += count[e];
        if (m.expert_to_slot[e] < 0 && count[e] > 0) incoming.push_back((int)e);
    }
    if (total != expected_routes) return false;

    std::vector<int> victims(m.slot_to_expert.size());
    for (size_t s = 0; s < victims.size(); ++s) victims[s] = (int)s;
    std::sort(incoming.begin(), incoming.end(), [&](int a, int b) {
        return count[(size_t)a] != count[(size_t)b] ? count[(size_t)a] > count[(size_t)b] : a < b;
    });
    std::sort(victims.begin(), victims.end(), [&](int a, int b) {
        return std::tie(count[(size_t)m.slot_to_expert[(size_t)a]], m.slot_last_use[(size_t)a], a) <
               std::tie(count[(size_t)m.slot_to_expert[(size_t)b]], m.slot_last_use[(size_t)b], b);
    });

    const size_t swaps = std::min({(size_t)kMaxSwapsPerLayer, incoming.size(), victims.size()});
    for (size_t k = 0; k < swaps; ++k) {
        const int s = victims[k];
        const int victim = m.slot_to_expert[(size_t)s];
        const int incoming_id = incoming[k];
        if (count[(size_t)incoming_id] <= count[(size_t)victim]) break;  // strictly better only
        out.push_back({s, victim, incoming_id});
    }
    return true;
}

// Publish validated swaps for one layer: incoming experts become resident
// with heat reset and the newest LRU stamps; evicted experts become
// non-resident. profile_hits (the saved-profile accounting) is untouched.
// Validates every swap before mutating anything; on false nothing changes.
template <class Layer>
inline bool publish_swaps(Layer& m, const std::vector<Swap>& swaps) {
    if (!valid_maps(m)) return false;
    const size_t experts = m.expert_to_slot.size();
    for (size_t i = 0; i < swaps.size(); ++i) {
        const Swap& p = swaps[i];
        if (p.slot < 0 || (size_t)p.slot >= m.slot_to_expert.size()) return false;
        if (p.old_id < 0 || (size_t)p.old_id >= experts) return false;
        if (p.new_id < 0 || (size_t)p.new_id >= experts || p.new_id == p.old_id) return false;
        if (m.slot_to_expert[(size_t)p.slot] != p.old_id) return false;
        if (m.expert_to_slot[(size_t)p.old_id] != p.slot) return false;
        if (m.expert_to_slot[(size_t)p.new_id] != -1) return false;
        for (size_t j = 0; j < i; ++j) {
            if (swaps[j].slot == p.slot || swaps[j].old_id == p.old_id ||
                swaps[j].new_id == p.new_id)
                return false;
        }
    }
    for (const Swap& p : swaps) {
        m.expert_to_slot[(size_t)p.old_id] = -1;
        m.slot_to_expert[(size_t)p.slot] = p.new_id;
        m.expert_to_slot[(size_t)p.new_id] = p.slot;
        m.expert_hits[(size_t)p.new_id] = 0;
        m.slot_last_use[(size_t)p.slot] = ++m.lru_clock;
    }
    return true;
}

}  // namespace strata::nemochonk::edit_pp8
