#pragma once

#include <cstdint>

namespace ncx::heat {

// A verify window starts with a committed token. Relax the 0.75 margin
// only for misses shared by that row and a draft, not by drafts alone.
constexpr bool admit_reuse(bool verify, int first_row, int last_row,
                           float margin, double incoming, double outgoing) {
    return verify && first_row == 0 && last_row > 0 && margin == 0.75f &&
           incoming > outgoing * 0.50 && incoming <= outgoing * (double)margin;
}

// One decode group's active hot slots. Scores are indexed by expert, not slot.
struct View {
    int n;
    const char* protect;
    const uint64_t* promo;
    uint64_t generation;
    const uint32_t* cap;
    const int* expert;
    const uint64_t* last;
    const double* scores;
};

struct Batch;
bool avx512_available();
void scan_avx512(const View& v, uint32_t need, Batch& out);

// During a group, only newly protected slots change. Keep a short ordered
// prefix for one exact size. A miss sent to scratch does not consume a slot.
struct Batch {
    struct Candidate {
        double score;
        uint64_t last;
        int slot;
    };
    static constexpr int width = 4;
    Candidate best[width];
    int count = 0, head = 0, limit = 1;
    uint32_t size = 0;
    bool reused = false;

    double threshold() const { return count == limit ? best[count - 1].score : 1e30; }

    void offer(int slot, double score, uint64_t last) {
        if (!(score <= threshold())) return;
        int i = count;
        while (i > 0) {
            const Candidate& prev = best[i - 1];
            if (score > prev.score || (score == prev.score &&
                (last > prev.last || (last == prev.last && slot >= prev.slot)))) break;
            if (i < limit) best[i] = prev;
            --i;
        }
        if (i < limit) {
            best[i] = {score, last, slot};
            if (count < limit) ++count;
        }
    }

    void visit(const View& v, uint32_t need, int s) {
        if (v.cap[s] != need || v.protect[s] || v.promo[s] == v.generation) return;
        const int g = v.expert[s];
        offer(s, g < 0 ? -1.0 : v.scores[g], v.last[s]);
    }

    // -1 delegates to the original picker (including oversized slots).
    int pick(const View& v, uint32_t need, bool batch, bool simd) {
        if (batch && size == need) {
            while (head < count) {
                const int s = best[head].slot;
                if (!v.protect[s] && v.promo[s] != v.generation) {
                    reused = true;
                    return s;
                }
                ++head;
            }
        }
        reused = false;
        head = count = 0;
        size = need;
        limit = batch ? width : 1;
        if (simd) scan_avx512(v, need, *this);
        else for (int s = 0; s < v.n; ++s) visit(v, need, s);
        return count ? best[0].slot : -1;
    }
};

} // namespace ncx::heat
