#include "../nc_ram_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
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

static void check_preflight() {
    struct Span { size_t bytes; };
    struct Checkpoint {
        std::vector<int> tokens, mtp_tokens;
        std::shared_ptr<const CheckpointState> state;
    };
    std::vector<Span> spans{{9}, {0}, {15}};
    std::vector<Checkpoint> cps;
    size_t bytes = 0;
    check(measure(64, 0, 0, 0, spans, cps, bytes) && bytes == 64 + 24 + 4,
          "empty tracker still writes header, spans and count");
    auto data = make_state();
    data->gdp = {{{1}, {2, 3}, {4, 5, 6}, {7, 8, 9, 10}}};
    data->saved_last_h = {1, 2, 3};
    cps.push_back({{1, 2}, {3}, data});
    cps.push_back({{}, {}, make_state()});
    // Positions and the physical KV and MTP extents may all differ.
    const size_t expected = 64 + 10 * sizeof(int) + 24 + 4 + 32 + 3 * sizeof(int) + 10 + 6;
    check(measure(64, 2, 5, 3, spans, cps, bytes) && bytes == expected, "literal checkpoint size");
    std::vector<Checkpoint> last{cps.front()};
    check(measure(64, 2, 5, 3, spans, last, bytes, true) && bytes == expected - 16 - 16,
          "compact omits only the final state, not its tokens or header");
    const std::vector<uint8_t> live{1,2,3,4,5,6,7,8,9,10,1,0,2,0,3,0};
    check(measure(64, 2, 5, 3, spans, cps, bytes, true) && bytes == expected - 16 + 8,
          "one 64-bit ticket in place of older state");
    check(matches_live(*data, live.data(), live.size()), "every state byte equal");
    check(!matches_live(*data, live.data(), live.size() - 1) &&
          !matches_live(*data, live.data(), live.size() + 1), "no prefix-only match");
    for (size_t i = 0; i < live.size(); ++i) {
        auto changed = live;
        changed[i] ^= 1;
        check(!matches_live(*data, changed.data(), changed.size()), "single-byte mismatch");
    }
    check(measure(64, 2, 5, 3, spans, cps, bytes), "reset literal estimate");
    Snapshot s;
    s.tokens = {1, 2};
    const size_t total = s.charge() + expected;
    std::string err;
    check(!s.prepare(bytes, total - 1, err) && s.bytes.capacity() == 0, "no allocation over budget");
    check(s.prepare(bytes, total, err) && s.bytes.capacity() >= expected && s.bytes.empty(),
          "exact fit reserves before the first device read");
    s.bytes = {3, 5, 8};
    check(s.prepare(bytes + 20, total + 20, err) && s.bytes == std::vector<uint8_t>({3, 5, 8}),
          "a mismatched checkpoint can grow to literal size without losing live data");
    check(!s.prepare(SIZE_MAX, SIZE_MAX, err), "reject overflow");
    check(!measure(64, SIZE_MAX / sizeof(int) + 1, 0, 0, spans, cps, bytes), "tracker overflow");
    spans.push_back({SIZE_MAX});
    check(!measure(64, 1, 1, 0, spans, cps, bytes), "span overflow");
}

static void check_refs() {
    auto data = make_state();
    data->gdp = {{{1}, {2}, {3}, {4}}};
    data->gdp.front().ssm.reserve(512);
    data->saved_last_h = {5};
    check(data->valid(1, 1, 1, 1, 1, 1) && !data->valid(2, 1, 1, 1, 1, 1) &&
          !data->valid(1, 2, 1, 1, 1, 1) && !data->valid(1, 1, 1, 1, 1, 2), "geometry checked");
    auto a = snap({1}, 1), b = snap({1}, 1);
    const size_t old = a.charge();
    check(!a.retain(nullptr) && !a.ref_count(), "no null states");
    check(a.retain(data) && b.retain(data), "retain older state in each park");
    check(a.charge() >= old + 512 + sizeof(CheckpointState) && b.charge() == a.charge(),
          "charge reserved capacity even for shared buffers");
    check(!a.reference(0, b.ticket(0)) && !b.reference(0, a.ticket(0)) &&
          !a.reference(1, a.ticket(0)), "same tokens do not allow stale or missing references");
    for (int i = 1; i < 7; ++i) check(a.retain(data), "up to seven older checkpoints");
    check(!a.retain(data) && a.ref_count() == 7 && !a.reference(0, a.ticket(1)), "bound and order");
    auto ref = a.reference(0, a.ticket(0));
    check(ref.get() == data.get(), "restore shares the immutable state");
    std::weak_ptr<const CheckpointState> weak = ref;
    data.reset();
    a.clear_refs();
    check(!a.ref_count() && a.charge() == old, "literal fallback releases references");
    Ring ring(b.charge() - 1, 1);
    check(!ring.park(std::move(b)), "cannot bypass the RAM budget with references");
    b.clear_refs();
    check(!weak.expired() && ref->saved_last_h[0] == 5, "reference survives failed insertion");
    ref.reset();
    check(weak.expired(), "no retained state after last owner");
}

int main() {
    struct Options {
        int64_t conv_cache_mib = -1;
        int conv_cache_slots = -1, conv_cache_min_tokens = -1;
        int64_t conv_cache_spill_mib = 0;
    };
    Options opts;
    check(resolve(opts, nullptr, true, false) && opts.conv_cache_mib == 512 &&
          opts.conv_cache_slots == 2 && opts.conv_cache_min_tokens == 16, "Nano sharing defaults");
    for (const char* flag : {"0", "", "true", "11"}) {
        opts = {};
        check(!resolve(opts, flag, true, false) && opts.conv_cache_mib == 0, "do not enable legacy parking");
    }
    opts = {};
    check(!resolve(opts, nullptr, false, false) && opts.conv_cache_mib == 0 &&
          opts.conv_cache_slots == 4 && opts.conv_cache_min_tokens == 1024, "non-Ada defaults");
    opts = {};
    check(!resolve(opts, "1", true, true) && opts.conv_cache_mib == 0, "unsupported cannot auto-park");
    opts = {0, 2, 0};
    check(!resolve(opts, nullptr, true, false) && !opts.conv_cache_mib, "explicit zero budget");
    opts = {-1, 0, 0};
    check(!resolve(opts, nullptr, true, false) && !opts.conv_cache_slots, "explicit zero slots");
    opts = {777, 5, 0};
    check(resolve(opts, nullptr, true, false) && opts.conv_cache_mib == 777 &&
          opts.conv_cache_slots == 5 && opts.conv_cache_min_tokens == 0, "preserve overrides");
    opts = {777, 5, 0, 128};
    check(!resolve(opts, nullptr, true, false) && opts.conv_cache_mib == 777, "preserve spill path");
    opts = {777};
    check(resolve(opts, "1", false, false) && opts.conv_cache_slots == 4, "explicit legacy opt-in");
    check_preflight();
    check_refs();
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
