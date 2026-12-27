#pragma once

#include "nc_nano_staging.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace strata::nemochonk::nano::waves {

struct Range {
    int first, count;         // query offset from pos, whole queries
    std::size_t keys, bytes;  // distinct keys, K + V payload for this wave
};

class Plan {
    struct Part {
        Range range;
        std::vector<std::int32_t> ids;
    };
    int pos_, width_;
    std::size_t cap_;
    std::vector<Part> parts_;

    Plan(int pos,int width,std::size_t cap) : pos_(pos), width_(width), cap_(cap) {}

public:
    // Validate the complete tile before exposing any wave. Own the ranked
    // IDs (including padding), not selector storage or pointers to K/V.
    [[nodiscard]] static std::optional<Plan> make(int pos,int count,
            const std::vector<std::int32_t>& ids,int width,std::size_t cap) {
        if (width!=272 && width!=512) return std::nullopt;
        staging::Gather all;
        if (!staging::make(pos,count,ids,staging::max_entries,all)) return std::nullopt;

        const auto pair_bytes=2*std::size_t(width);
        const auto budget=cap/pair_bytes;
        Plan plan(pos,width,cap);
        int first=0;
        std::size_t keys=0;
        auto append=[&](int end) {
            const auto begin=ids.begin()+first*staging::top;
            const auto stop=ids.begin()+end*staging::top;
            plan.parts_.push_back({{first,end-first,keys,keys*pair_bytes},{begin,stop}});
        };

        // The dense slots suffice now. Reuse the tile-sized source table
        // for the last query containing each key, never indexed by position.
        auto& last=all.source;
        std::fill(last.begin(),last.end(),-1);
        for (int q=0;q<count;++q) {
            std::size_t active=0, added=0;
            for (int r=0;r<staging::top;++r) {
                const auto slot=all.slots[q*staging::top+r];
                if (slot<0) break;
                ++active;
                if (last[slot]<first) ++added;
                last[slot]=q;
            }
            if (active>budget) return std::nullopt;
            if (keys+added>budget) {
                // q is the first non-fitting extension. Its keys are
                // already marked q and staging::make proved them distinct.
                append(q);
                first=q;
                keys=active;
            } else {
                keys+=added;
            }
        }
        append(count);
        return plan;
    }

    std::size_t size() const { return parts_.size(); }
    Range range(std::size_t i) const { return parts_.at(i).range; }

    // Synchronous staging::stage reader (borrow until the next read).
    // The caller keeps the same backing generation across all waves.
    // On failure out still holds the previous tile, not this wave. Its live
    // payload is additional to cap, as are ID/map bytes. Consume and destroy
    // each tile before the next call when only one payload can be live.
    template<class Reader>
    [[nodiscard]] bool stage(std::size_t i,Reader& read,staging::Tile& out) const {
        if (i>=size()) return false;
        const auto& part=parts_[i];
        return staging::stage(pos_+part.range.first,part.range.count,part.ids,
                              width_,cap_,read,out);
    }
};

} // namespace strata::nemochonk::nano::waves
