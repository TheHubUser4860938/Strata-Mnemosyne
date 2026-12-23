#include "../nc_ram_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

using namespace strata::nemochonk::ram_cache;

static void check(bool ok, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", why);
        std::exit(1);
    }
}

static Snapshot snap(std::vector<int> tokens, uint8_t id, size_t n = 10) {
    Snapshot s;
    s.tokens = std::move(tokens);
    s.bytes.assign(n, id);
    return s;
}

int main() {
    check(enabled("1", 10, 1, 0, false), "enabled only with RAM");
    for (auto env : {"", "0", "true", "1 ", "01", "2"})
        check(!enabled(env, 10, 1, 0, false), "exact opt-in");
    check(!enabled(nullptr, 10, 1, 0, false) && !enabled("1", 0, 1, 0, false) &&
          !enabled("1", 10, 0, 0, false) && !enabled("1", 10, 1, 1, false) &&
          !enabled("1", 10, 1, 0, true), "disabled, empty, spill and unsupported configurations");

    // With one slot, inserting B first evicts the exact A we are about to use.
    const size_t budget = snap({1}, 1).charge();
    Ring one(budget, 1);
    check(one.park(snap({1}, 1)) && one.used() == budget, "exact fit");
    size_t hits = 0;
    auto accept = [&](const Snapshot& s) {
        ++hits;
        return s.bytes.front() == s.tokens.front();
    };
    Snapshot b = snap({2}, 2);
    check(one.restore({1, 9}, accept) == 1 && one.size() == 0 && one.used() == 0, "consume A first");
    check(one.park(std::move(b)) && one.restore({2, 8}, accept) == 1 && hits == 2, "retain B on A-B-A");
    check(one.park(snap({3}, 3)), "refill");
    check(!one.park(snap({4}, 4, 11)) && one.size() == 1 && one.used() == budget, "oversize cannot evict");
    check(!one.park({}) && one.size() == 1, "empty cannot evict");
    check(one.restore({4}, accept) == 0 && hits == 2, "miss without a restore");
    check(one.park(snap({4}, 4)) && one.evictions() == 1 && one.used() == budget, "FIFO slot pressure");

    Ring multi(8192, 4);
    check(multi.park(snap({1, 2, 3}, 1)) && multi.park(snap({1, 2, 3}, 2)) &&
          multi.park(snap({1, 2}, 3)) && multi.park(snap({1, 2, 9}, 4)), "load candidates");
    const size_t full = multi.used();
    std::vector<int> tried;
    check(!multi.restore({1, 2, 3, 4}, [&](const Snapshot& s) {
        tried.push_back(s.bytes.front());
        return false;
    }), "all rejected");
    check(tried == std::vector<int>({2, 1, 3}) && multi.used() == full && multi.size() == 4,
          "longest valid prefix, newest tie, no charge lost on failure");
    check(multi.restore({1, 2, 3, 4}, accept) == 3 && multi.size() == 3 &&
          multi.used() == full - snap({1, 2, 3}, 1).charge(), "retry after rejected newest");
    check(!multi.restore({1}, accept), "short request cannot read longer entry");

    Ring small(budget * 2, 5);
    check(small.park(snap({1}, 1)) && small.park(snap({2}, 2)) &&
          small.park(snap({3}, 3, 11)) && small.evictions() == 2 && small.size() == 1, "byte pressure");
    check(!Ring(0, 1).park(snap({1}, 1)) && !Ring(budget, 0).park(snap({1}, 1)), "disabled ring");
    std::puts("PASS: RAM cache longest prefix, retry, swap order, empty, slots and budget");
}
