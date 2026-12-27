// Short prefill and opt-in fixed-split continuation. One stable partition of row * routes + rank
// feeds either grouped reductions or independent pair outputs. No mutation
// of resident slots or learned statistics while planning a submission.
#pragma once

#include "nc_nano_target.hpp"
#include <bitset>

namespace strata::nemochonk::nano {

enum class RoutePolicy { Split, Paged };
enum class RouteSide { Resident, Cpu, Scratch, Admit };

// Capacity is the allocation width, not a request to pad a short tail.
// Validate it before multiplying rows by routes or any matrix stride.
constexpr int default_expert_capacity = 31;
constexpr bool valid_expert_capacity(int capacity) {
    return capacity==default_expert_capacity || capacity==32 || capacity==64;
}
constexpr bool valid_expert_rows(int rows,int capacity,bool single=false) {
    return valid_expert_capacity(capacity) && ((single && rows==1) || (rows>=9 && rows<=capacity));
}

struct RouteLayout {
    RoutePolicy policy;
    int resident, scratch;  // slot bounds, not this layer's hit counts
    std::array<int32_t,experts> slots;  // -1 = not resident

    bool valid() const {
        if (resident < 0 || resident > 28*experts) return false;
        if (policy == RoutePolicy::Split) {
            if (resident > experts || scratch != 0) return false;
        } else if (policy == RoutePolicy::Paged) {
            if (scratch < 2 || scratch > experts || scratch % 2) return false;
        } else {
            return false;
        }
        std::bitset<28*experts> used;
        for (int s : slots) {
            if (s == -1) continue;
            if (s < 0 || s >= resident || used[s]) return false;
            used.set(s);
        }
        return true;
    }
};

struct RouteGroup {
    RouteSide side;
    int expert, slot, wave;  // wave >= 0 only for transient, alternating scratch halves
    int begin, count;        // contiguous range in RoutePlan::pairs
};

struct RoutePlan {
    std::vector<int32_t> pairs;  // indices into original ids/weights and per-pair output
    std::vector<RouteGroup> groups;
};

inline std::optional<RoutePlan> plan_routes(const RouteLayout& m, int rows,
                                             const int32_t* ids, size_t num_ids,
                                             const float* weights, size_t num_weights,
                                             bool allow_single_split = false,
                                             int capacity = default_expert_capacity) {
    // At one row all counts tie. The stable order below is exactly
    // the resident subsequence followed by the CPU subsequence.
    // Paged continuations instead need the stateful SlotState::decode.
    if (!valid_expert_rows(rows,capacity,allow_single_split && m.policy==RoutePolicy::Split) ||
        !ids || !weights ||
        num_ids != size_t(rows*routes) || num_weights != num_ids ||
        reinterpret_cast<uintptr_t>(ids) % alignof(int32_t) ||
        reinterpret_cast<uintptr_t>(weights) % alignof(float) || !m.valid()) return std::nullopt;

    std::array<int,experts> count{}, cursor{};
    std::vector<int> order;
    order.reserve(num_ids);
    for (int j=0; j<rows*routes; ++j) {
        const int e = ids[j];
        if (e < 0 || e >= experts || !std::isfinite(weights[j]) || weights[j] < 0)
            return std::nullopt;
        // Two ranks in one row may not name the same expert.
        if (count[e] && cursor[e] == j/routes) return std::nullopt;
        cursor[e] = j/routes;
        if (!count[e]++) order.push_back(e);
    }
    const bool split = m.policy == RoutePolicy::Split;
    std::stable_sort(order.begin(),order.end(),[&](int a,int b) {
        const bool hit = m.slots[a] >= 0;
        if (hit != (m.slots[b] >= 0)) return hit;
        // Native grouped leaves preserve first-touch ties. Pair batches
        // enumerate experts in ascending order within each residency class.
        return split ? hit && count[a] > count[b] : a < b;
    });

    RoutePlan plan;
    plan.pairs.resize(num_ids);
    plan.groups.reserve(order.size());
    int offset = 0, miss = 0;
    for (int e : order) {
        int slot = m.slots[e], wave = -1;
        RouteSide side = RouteSide::Resident;
        if (slot < 0) {
            if (split) {
                side = RouteSide::Cpu;
            } else {
                side = RouteSide::Scratch;
                wave = miss / (m.scratch/2);
                slot = m.resident + miss++ % m.scratch;
            }
        }
        cursor[e] = offset;
        const int end = offset + count[e];
        while (offset < end) {
            const int n = split ? std::min(8,end-offset) : end-offset;
            plan.groups.push_back({side,e,slot,wave,offset,n});
            offset += n;
        }
    }
    for (int j=0; j<rows*routes; ++j) plan.pairs[cursor[ids[j]]++] = j;
    return plan;
}

}  // namespace strata::nemochonk::nano
