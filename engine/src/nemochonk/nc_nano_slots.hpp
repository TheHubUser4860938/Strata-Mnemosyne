// Host-only residency, not a device allocation. A paged pool here has a
// fixed byte ceiling, host backing for every expert and one synchronous
// owner. No background promotions or borrowing by the KV cache.
#pragma once

#include "nc_nano_seed.hpp"

namespace strata::nemochonk::nano {

class SlotState {
    Placement layout_;
    std::vector<uint32_t> sizes_;
    std::vector<uint64_t> last_;
    uint64_t clock_ = 0;
    using Reserved = std::bitset<28*experts>;

    SlotState(Placement layout, std::vector<uint32_t> sizes)
        : layout_(std::move(layout)), sizes_(std::move(sizes)) {
        const auto& m = layout_.layers.front();
        if (m.policy == RoutePolicy::Paged) {
            // NCX P13: start in descending seed rank, not with tied ages.
            last_.resize(m.resident);
            for (int s=0; s<m.resident; ++s) last_[s] = m.resident-s;
            clock_ = m.resident+2;
        }
    }

    // NCX pick_victim: prefer exact capacity to a larger slab, then
    // greatest weighted age, breaking ties in increasing slot order.
    int victim(const Reserved& busy, uint32_t bytes, uint64_t now) const {
        int best = -1;
        double age = -1;
        bool exact = false;
        for (int s=0; s<int(last_.size()); ++s) {
            const auto& slot = layout_.pool[s];
            if (busy[s] || slot.capacity<bytes || (exact && slot.capacity!=bytes)) continue;
            const float inv = 1.f/placement::priority[slot.occupant/experts];
            const double score = double(now-last_[s])*inv;
            if (score>age || (!exact && slot.capacity==bytes)) {
                best = s;
                age = score;
                exact = slot.capacity==bytes;
            }
        }
        return best;
    }

    bool paged(int layer) const {
        return layer>=0 && layer<int(layout_.layers.size()) && !last_.empty();
    }

public:
    static std::optional<SlotState> make(SlotLimits lim, std::vector<uint32_t> sizes,
                                         const std::vector<float>& prior,
                                         const std::vector<uint64_t>& counts = {}) {
        auto layout = place_experts(lim,sizes,prior);
        if (!layout || (!counts.empty() && !seed_split(*layout,counts))) return std::nullopt;
        return SlotState(std::move(*layout),std::move(sizes));
    }

    // Count newly resident IDs, not permutations of the same resident set.
    int promoted_by_seed() const {
        const auto& first = layout_.layers.front();
        if (first.policy != RoutePolicy::Split) return 0;
        int changed = 0;
        for (const auto& s : layout_.pool)
            if (s.occupant % experts >= first.resident) ++changed;
        return changed;
    }

    const Placement& view() const { return layout_; }
    const auto& last() const { return last_; }
    uint64_t clock() const { return clock_; }

    // One touch per resident group, not per occurrence. Request reset
    // clears recurrent state but does not reset physical residency.
    bool prefill(int layer, const std::vector<int32_t>& ids) {
        if (!paged(layer) || ids.size()<9*routes || ids.size()>512*routes ||
            ids.size()%routes || clock_>UINT64_MAX-experts) return false;
        std::bitset<experts> seen;
        for (size_t j=0; j<ids.size(); j+=routes) {
            std::bitset<experts> row;
            for (int r=0; r<routes; ++r) {
                const int e = ids[j+r];
                if (e<0 || e>=experts || row[e]) return false;
                row.set(e);
            }
            seen |= row;
        }
        for (int e=0; e<experts; ++e) {
            const int s = layout_.layers[layer].slots[e];
            if (seen[e] && s>=0) last_[s] = clock_++;
        }
        return true;
    }

    // Reserve all ten destinations before publishing any eviction. The
    // caller must load Admit and Scratch groups before using those slots,
    // and discard the pool if a transfer fails.
    std::optional<RoutePlan> decode(int layer, const std::vector<int32_t>& ids,
                                     const std::vector<float>& weights) {
        if (!paged(layer) || ids.size()!=routes || weights.size()!=routes ||
            clock_>UINT64_MAX-routes) return std::nullopt;
        auto& m = layout_.layers[layer];
        std::bitset<experts> seen;
        Reserved busy;
        RoutePlan plan;
        plan.groups.reserve(routes);
        for (int r=0; r<routes; ++r) {
            const int e = ids[r];
            if (e<0 || e>=experts || seen[e] || !std::isfinite(weights[r]) || weights[r]<0)
                return std::nullopt;
            seen.set(e);
            if (m.slots[e]>=0) busy.set(m.slots[e]);
            plan.pairs.push_back(r);
        }
        std::sort(plan.pairs.begin(),plan.pairs.end(),[&](int a,int b) {
            const bool ha = m.slots[ids[a]]>=0, hb = m.slots[ids[b]]>=0;
            return ha!=hb ? ha : ids[a]<ids[b];
        });
        int scratch = 0;
        uint64_t now = clock_;
        for (int r : plan.pairs) {
            const int e = ids[r];
            int s = m.slots[e];
            auto side = RouteSide::Resident;
            if (s<0) {
                s = victim(busy,sizes_[layer*experts+e],now);
                if (s>=0) {
                    busy.set(s);
                    side = RouteSide::Admit;
                } else {
                    if (scratch==m.scratch) return std::nullopt;
                    s = m.resident+scratch++;
                    side = RouteSide::Scratch;
                }
            }
            if (side!=RouteSide::Scratch) ++now;
            const int wave = side==RouteSide::Resident ? -1 : 0;
            plan.groups.push_back({side,e,s,wave,int(plan.groups.size()),1});
        }
        for (const auto& g : plan.groups) {
            if (g.side==RouteSide::Scratch) continue;
            if (g.side==RouteSide::Admit) {
                int& old = layout_.pool[g.slot].occupant;
                layout_.layers[old/experts].slots[old%experts] = -1;
                old = layer*experts+g.expert;
                m.slots[g.expert] = g.slot;
            }
            last_[g.slot] = clock_++;
        }
        return plan;
    }
};

} // namespace strata::nemochonk::nano
