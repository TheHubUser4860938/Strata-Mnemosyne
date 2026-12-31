#pragma once

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ncx {

// The score budget selects a reduction in run_dsa. Do not widen it when
// reserving space for an ordinary tile after a merge or a wide-tile retry.
struct IdxScores {
    std::size_t budget, storage;  // floats
};

constexpr IdxScores idx_scores(int ctx, int tmax, int pp_max, int tile, bool fit) {
    const std::size_t budget = fit ? 8 * 1048576 : std::size_t(std::min(tmax, tile)) * ctx;
    // pp_begin can borrow more rows than tmax only above the decode limit.
    const int rows = tmax > 8 ? std::max(tmax, pp_max) : tmax;
    return {budget, std::max(budget, std::size_t(std::min(rows, tile)) * ctx)};
}

// A streamed GGUF prefill runs its row kernels in the borrowed expert
// pool. The fixed arena's front is still live for DSA scores. Keep the
// R4 descriptors and one reused group beyond the largest possible tile.
constexpr int pp_score_rows = 128;
inline uint8_t* pp_r4_space(uint8_t* idle, std::size_t bytes, std::size_t ctx,
                           std::size_t slabs, std::size_t tables) {
    constexpr std::size_t score_stride = pp_score_rows * sizeof(float);
    if (!idle || (uintptr_t(idle) & 255u) || !ctx || ctx > bytes / score_stride ||
        !slabs || (slabs & 255u) || !tables) return nullptr;
    const std::size_t offset = ctx * score_stride;
    if (slabs > bytes - offset || tables > bytes - offset - slabs) return nullptr;
    return idle + offset;
}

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
