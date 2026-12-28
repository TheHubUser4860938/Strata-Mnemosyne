// Host only: a layer may borrow the old wide-stream rows, never the active ones.
#include "ncx/ncx_pp_zonce.hpp"
#include <climits>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

constexpr uintptr_t base = 0x10000000, next = 0x20000000;
constexpr size_t bytes = 144u << 20;

int main() {
    struct Chunk { int off, len; };
    using Cuts = std::vector<Chunk>;
    auto fits = [](const Cuts& cuts, int total, int cap = 32768, int width = 4096,
                   uintptr_t old = base, uintptr_t live = next, size_t space = bytes) {
        return ncx::z_once_fits(cuts, total, cap, width, reinterpret_cast<void*>(old),
                                reinterpret_cast<void*>(live), space);
    };
    Cuts full;
    for (int i = 0; i < 8; ++i) full.push_back({4096 * i, 4096});
    CHECK(fits(full, 32768, 32768, 4096, base, next, 98u << 20));
    CHECK(!fits(full, 32768, 32768, 4096, base, next, (98u << 20) - 1));
    CHECK(!fits(full, 32768, 32767));
    CHECK(!fits(full, 32768, 32768, 2048));
    CHECK(!fits(full, INT_MAX));
    CHECK(!fits(full, -1));
    CHECK(!fits(full, 32768, 32768, 4096, base, base));
    CHECK(!fits(full, 32768, 32768, 4096, base, base + (98u << 20) - 16));
    CHECK(!fits(full, 32768, 32768, 4096, next, base));
    CHECK(!fits(full, 32768, 32768, 4096, base + 4));
    CHECK(!fits(full, 32768, 32768, 4096, base, next + 4));
    CHECK(!fits(full, 32768, 32768, 4096, 0));
    CHECK(!fits(full, 32768, 32768, 4096, base, 0));
    CHECK(!fits(full, 32768, 32768, 4096, UINTPTR_MAX - 15));
    CHECK(!fits(full, 32768, 32768, 4096, base, UINTPTR_MAX - 15));
    CHECK(!fits({}, 0));
    CHECK(!fits({{0,4096}}, 4096));
    CHECK(!fits({{0,4096},{4096,1}}, 4097, 4096));
    CHECK(!fits({{0,4097},{4097,1}}, 4098));
    CHECK(!fits({{0,4096},{4095,1}}, 4097));
    CHECK(!fits({{0,4096},{4097,1}}, 4097));
    CHECK(!fits({{0,4096},{4096,0}}, 4096));
    CHECK(!fits({{0,4096},{4096,INT_MAX}}, 4097));
    CHECK(!fits({{0,4096},{4096,1}}, 4098));
    full.back().len = 4095;
    full.push_back({32767,1});
    CHECK(!fits(full, 32768));
    for (int n : {1,31,32,767,768,4095,4096}) {
        CHECK(fits({{0,4096},{4096,n}}, 4096 + n, 4096 + n));
        CHECK(fits({{0,n},{n,4096}}, 4096 + n));
    }
    std::puts("ZONCE workspace, alias and cut bounds OK");
}
