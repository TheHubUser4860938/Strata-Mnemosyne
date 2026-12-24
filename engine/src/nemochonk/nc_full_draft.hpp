#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace nc_full {

inline bool allow_draft(bool loaded, bool sampled, bool history, int depth) {
    return loaded && !sampled && history && depth > 0;
}

// DF13: the pending token has not entered the trunk. Only copy when every
// complete occurrence of this eight-token suffix in the *prompt* agrees.
inline std::vector<int> copy_first(const std::vector<int>& ids, int pending,
                                   int prompt, int cap, int vocab) {
    constexpr int match = 8, width = 5;
    if (cap < width || prompt < match + width || std::size_t(prompt) > ids.size() ||
        pending < 0 || pending >= vocab) return {};
    const int* tail = ids.data() + ids.size() - (match - 1);
    const int* first = nullptr;
    for (int i = 0; i <= prompt - match - width; ++i) {
        if (ids[i + match - 1] != pending ||
            !std::equal(tail, tail + match - 1, ids.data() + i)) continue;
        const int* seq = ids.data() + i + match;
        if (first && !std::equal(first, first + width, seq)) return {};
        first = seq;
    }
    if (!first || std::any_of(first, first + width, [=](int t) { return t < 0 || t >= vocab; })) return {};
    return {first, first + width};
}

// DF20: estimate expected tokens/ms from conditional proposal probabilities.
// Training data are actual draft and target verify times, not acceptance rules.
class DraftCost {
    double draft = 0, verify[7]{};

    static void update(double& ema, double ms) {
        if (ms > 0) ema = ema > 0 ? 0.8 * ema + 0.2 * ms : ms;
    }
    double cost(int n) const {
        if (verify[n] > 0) return verify[n];
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int points = 0;
        for (int i = 1; i <= 6; ++i) {
            if (verify[i] <= 0) continue;
            sx += i; sy += verify[i]; sxx += i * i; sxy += i * verify[i]; ++points;
        }
        if (points == 0) return 0;
        if (points == 1) return sy * n / sx;
        const double slope = std::max(0., (points * sxy - sx * sy) / (points * sxx - sx * sx));
        return std::max(0., (sy - slope * sx) / points) + slope * n;
    }
public:
    void observe_draft(double ms) { update(draft, ms); }
    void observe_verify(int n, double ms) {
        if (n >= 1 && n <= 6) update(verify[n], ms);
    }
    int choose(const float* probs, int depth) const {
        depth = std::clamp(depth, 0, 5);
        if (draft <= 0 || cost(1) <= 0) return depth;
        int best_k = 0;
        double best = 1 / (draft + cost(1)), reach = 1, expected = 1;
        for (int k = 1; k <= depth; ++k) {
            reach *= probs[k - 1];
            expected += reach;
            const double rate = expected / (draft + cost(k + 1));
            if (rate > best) { best = rate; best_k = k; }
        }
        return best_k;
    }
};
} // namespace nc_full
