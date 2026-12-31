// Host-only: a route present only in the tail must keep its original staging slot.
#include "ncx/ncx_pp_routes.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    // FIT controls the reduction width. An explicit wider tile still has
    // to fit when merging is unavailable or leaves an ordinary tail.
    for (int tile : {24, 32}) {
        auto scores = ncx::idx_scores(524288, 4096, 4096, tile, true);
        CHECK(scores.budget == 8388608);
        CHECK(scores.storage == size_t(tile) * 524288);
    }
    auto fit = ncx::idx_scores(1048575, 4096, 4096, 8, true);
    CHECK(fit.budget / 524288 == 16 && fit.storage == 8388608);
    // A borrowed prefill can exceed Tmax. A disabled borrow or an
    // eight-row decode engine must not pay for the wider tile.
    auto borrowed = ncx::idx_scores(131072, 16, 4096, 32, false);
    CHECK(borrowed.budget == 2097152 && borrowed.storage == 4194304);
    CHECK(ncx::idx_scores(131072, 16, 0, 32, false).storage == 2097152);
    CHECK(ncx::idx_scores(131072, 8, 4096, 32, false).storage == 1048576);
    CHECK(ncx::idx_scores(1048576, 4096, 4096, 8, false).storage == 8388608);

    // The persistent staging tables must not occupy even the last score byte.
    alignas(256) uint8_t arena[4096]{};
    CHECK(ncx::pp_r4_space(arena, 4096, 4, 1792, 256) == arena + 2048);
    CHECK(!ncx::pp_r4_space(arena, 4095, 4, 1792, 256));
    CHECK(!ncx::pp_r4_space(arena, 4096, 5, 1792, 256));
    CHECK(!ncx::pp_r4_space(arena, 4096, 4, SIZE_MAX, 256));
    CHECK(!ncx::pp_r4_space(arena, 4096, SIZE_MAX, 1792, 256));
    CHECK(!ncx::pp_r4_space(arena + 1, 4095, 4, 1536, 256));
    CHECK(!ncx::pp_r4_space(nullptr, 4096, 4, 1792, 256));
    ncx::PPRoutes r;
    std::vector<int32_t> first(4096 * 10, 0);
    const int base = 27 * 512;
    const std::vector<int> group{base + 511, base + 12, base, base + 42};
    const std::vector<int> slots{1200, 1201, 1202, 1203};
    for (int rows : {1, 8, 9, 64, 4096}) {
        std::vector<int32_t> tail(rows * 10, 0);
        tail.back() = 511;
        CHECK(r.gather(first.data(), 4096, tail.data(), rows) && r.active == 2);
        CHECK(r.select(27, group, slots) == 2);
        CHECK(r.gs[0] == base + 511 && r.slots[0] == 1200);
        CHECK(r.gs[1] == base && r.slots[1] == 1202);
        CHECK(r.select(27, {base + 12}, {1201}) == 0 && r.active == 2);
        CHECK(r.select(27, {}, {}) == 0);
    }
    std::vector<int> ids(512), all_slots(512);
    for (int i = 0; i < 512; ++i) {
        first[i] = ids[i] = 511 - i;
        all_slots[i] = 2048 + i;
    }
    int32_t one[10] = {};
    CHECK(r.gather(first.data(), 4096, one, 1) && r.active == 512);
    CHECK(r.select(0, ids, all_slots) == 512);
    CHECK(std::equal(ids.begin(), ids.end(), r.gs) && std::equal(all_slots.begin(), all_slots.end(), r.slots));
    CHECK(r.gather(one, 1, one, 1) && r.active == 1);
    CHECK(r.select(0, ids, all_slots) == 1 && r.gs[0] == 0 && r.slots[0] == 2559);
    CHECK(r.select(0, {0}, {}) == -1 && r.select(0, {-1}, {0}) == -1);
    CHECK(r.select(0, {512}, {0}) == -1 && r.select(1, {0}, {0}) == -1);
    CHECK(r.select(0, {0}, {-1}) == -1 && r.select(INT_MAX, {0}, {0}) == -1);
    ids.push_back(0);
    all_slots.push_back(0);
    CHECK(r.select(0, ids, all_slots) == -1);
    CHECK(!r.gather(nullptr, 1, one, 1) && !r.gather(one, 1, nullptr, 1));
    for (int n : {-1, 0, 4097, INT_MAX}) {
        CHECK(!r.gather(one, n, one, 1) && !r.gather(one, 1, one, n));
    }
    for (int id : {-1, 512, INT_MIN, INT_MAX}) {
        one[9] = id;
        CHECK(!r.gather(one, 1, first.data(), 4096));
        CHECK(!r.gather(first.data(), 4096, one, 1));
    }
    std::puts("NCX prefill routes: exact union, slot preservation, reuse and rejection passed");
}
