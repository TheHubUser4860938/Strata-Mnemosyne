#pragma once

#include <bitset>
#include <cstdint>
#include <vector>

namespace ncx {

// One MoE layer, two served chunks. Only the transfers are filtered:
// the device descriptor tables still point to the original staging slots.
struct PPRoutes {
    static constexpr int experts = 512, topk = 10, layers = 28;
    int active = 0;
    int gs[experts], slots[experts];

    bool gather(const int32_t* first, int first_rows, const int32_t* second, int second_rows) {
        live.reset();
        active = 0;
        auto add = [&](const int32_t* ids, int rows) {
            if (!ids || rows < 1 || rows > 4096) return false;
            for (int i = 0; i < rows * topk; ++i) {
                const unsigned e = (unsigned)ids[i];
                if (e >= experts) return false;
                live[e] = true;
            }
            return true;
        };
        if (!add(first, first_rows) || !add(second, second_rows)) {
            live.reset();
            return false;
        }
        active = (int)live.count();
        return true;
    }

    int select(int moe_slot, const std::vector<int>& group, const std::vector<int>& positions) {
        if ((unsigned)moe_slot >= layers || group.size() != positions.size() || group.size() > experts) return -1;
        const int base = moe_slot * experts;
        int n = 0;
        for (std::size_t i = 0; i < group.size(); ++i) {
            const int g = group[i];
            if (g < base || g >= base + experts || positions[i] < 0) return -1;
            if (live[g - base]) {
                gs[n] = g;
                slots[n++] = positions[i];
            }
        }
        return n;
    }

private:
    std::bitset<experts> live;
};

} // namespace ncx
