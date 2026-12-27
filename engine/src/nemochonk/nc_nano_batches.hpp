#pragma once

#include "nc_nano_cold.hpp"
#include <algorithm>
#include <array>
#include <optional>

namespace strata::nemochonk::nano {

// Permute only the first ExpertBatch's descriptors. Each launch takes a
// slice of order, retaining the original global pair offsets and largest.
// Keep the original 31-row scratch on the default path. A single expert
// can occupy several descriptors, so 512 experts is not a group bound.
template<int Capacity>
struct ResidentBatchStorage {
    static_assert(valid_expert_capacity(Capacity));
    static constexpr int max_rows = Capacity, max_groups = max_rows*routes;
    struct Batch { int begin, count, tasks; }; // range of ordinals, sum of group counts
    int num_groups = 0, num_batches = 0, largest = 0;
    std::array<int,max_groups> order{};
    std::array<Batch,max_groups> batches{};
};
using ResidentBatches = ResidentBatchStorage<default_expert_capacity>;

template<int Capacity=default_expert_capacity>
inline std::optional<ResidentBatchStorage<Capacity>> resident_batches(const ExpertWork& work) {
    if (work.policy()!=RoutePolicy::Split || work.capacity()!=Capacity || !work.valid_shape())
        return std::nullopt;

    using Storage = ResidentBatchStorage<Capacity>;
    std::optional<Storage> result(std::in_place);
    auto& out = *result;
    std::array<int,Storage::max_rows> next{};
    std::array<int,Storage::max_groups> level{};
    const auto& plan = work.plan();
    // Validated Split groups form a resident prefix followed by CPU work.
    // Each has distinct rows. Its earliest launch is the first one after
    // every touched row's last writer, even if another row has a gap.
    for (const auto& g : plan.groups) {
        if (g.side!=RouteSide::Resident) break;
        int batch = 0;
        for (int j=g.begin;j<g.begin+g.count;++j)
            batch = std::max(batch,next[plan.pairs[j]/routes]);
        for (int j=g.begin;j<g.begin+g.count;++j)
            next[plan.pairs[j]/routes] = batch+1;

        level[out.num_groups++] = batch;
        out.num_batches = std::max(out.num_batches,batch+1);
        out.largest = std::max(out.largest,g.count);
        ++out.batches[batch].count;
        out.batches[batch].tasks += g.count;
    }

    // Stable counting sort: fill backwards from exclusive ends, leaving
    // each cursor at the start of its contiguous descriptor range.
    int end = 0;
    for (int i=0;i<out.num_batches;++i) {
        auto& b = out.batches[i];
        end += b.count;
        b.begin = end;
    }
    for (int i=out.num_groups-1;i>=0;--i) {
        auto& b = out.batches[level[i]];
        out.order[--b.begin] = i;
    }
    return result;
}

} // namespace strata::nemochonk::nano
