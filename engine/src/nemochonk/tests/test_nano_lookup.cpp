// Host only. Link engine/src/spec/suffix_drafter.cpp.
#include "nc_nano_lookup.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

using strata::nemochonk::nano::Lookup;

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)

using Ids = std::vector<int32_t>;
constexpr Lookup::Config config{.vocab_size = 256, .max_ctx = 128, .min_match = 3, .v2 = true};
constexpr Lookup::Limits full{.max_drafts = 5, .max_chunk = 6, .output_left = 6};

Ids code(std::string_view text) { return {text.begin(), text.end()}; }
const Ids prompt = code("return abXYZ();\nreturn abcde();\nreturn");

template<class Action>
void rejects(Action action) {
    try { action(); }
    catch (const std::logic_error&) { return; }
    CHECK(false);
}

// Unlike the live request, seed a new index including the pending token
// and use the ordinary propose() call. Caps are specified by the fixtures.
Lookup::Proposal compare(Lookup& request, const Ids& processed, int32_t pending,
                         int cap = 5, Lookup::Limits limits = full) {
    strata::spec::SuffixDrafter cold(3, 32, 16384);
    cold.set_sam_mode(false);
    cold.set_v3(false);
    cold.set_draft_copy(false);
    cold.append(processed.data(), processed.size());
    cold.append(pending);
    std::array<int32_t, 5> expected{};
    const int count = cold.propose(cap, expected.data());
    CHECK(count >= 0 && count <= cap);
    const auto p = request.propose(pending, limits);
    CHECK(request.size() == processed.size());
    CHECK(std::ranges::equal(p.ids(), std::span(expected).first(static_cast<size_t>(count))));
    return p;
}

void check_commits() {
    const Ids continuation = code(" abcde(");
    for (int keep = 0; keep <= 5; ++keep) {
        Lookup request(config);
        request.rebuild(std::span(prompt).first(10));
        request.append(10, std::span(prompt).subspan(10));
        const auto p = compare(request, prompt, ' ');
        CHECK(std::ranges::equal(p.ids(), code("abcde")));
        CHECK(request.stats().steps == 0);
        request.commit(p, keep);
        rejects([&] { request.commit(p, keep); });

        Ids processed = prompt;
        processed.insert(processed.end(), continuation.begin(), continuation.begin() + 1 + keep);
        // A consumer stop can leave the first uncommitted draft pending.
        // With all five committed, the next pending token is the bonus.
        const auto next = compare(request, processed, continuation[static_cast<size_t>(1 + keep)]);
        CHECK(!next.ids().empty());
        request.cancel();
        CHECK(request.size() == processed.size());
        CHECK(request.stats().steps == 1 && request.stats().drafted == 5);
        CHECK(request.stats().accepted == static_cast<uint64_t>(keep));
    }

    Lookup request(config);
    Ids processed;
    const Ids line = code("x = f();\n");
    for (int i = 0; i < 10; ++i) {  // more repeated n-grams than index ways
        request.append(processed.size(), line);
        processed.insert(processed.end(), line.begin(), line.end());
    }
    const auto repeated = compare(request, processed, 'x');
    CHECK(std::ranges::equal(repeated.ids(), code(" = f(")));
    request.commit(repeated, 5);
    processed.insert(processed.end(), line.begin(), line.begin() + 6);
    CHECK(std::ranges::equal(compare(request, processed, ')').ids(), code(";\nx =")));
}

void check_replacement_and_cancel() {
    Lookup request(config);
    request.rebuild(prompt);
    const auto cancelled = compare(request, prompt, ' ');
    request.cancel();
    const auto retry = compare(request, prompt, ' ');
    rejects([&] { request.commit(cancelled, 5); });
    request.commit(retry, 2);
    Ids processed = prompt;
    processed.insert(processed.end(), {' ', 'a', 'b'});
    const auto replacement = compare(request, processed, 'X');
    CHECK(std::ranges::equal(replacement.ids(), code("YZ();")));
    request.commit(replacement, 0);
    processed.push_back('X');
    CHECK(request.stats().steps == 2 && request.stats().drafted == 10 && request.stats().accepted == 2);
    request.append(processed.size(), code("Y"));  // ordinary target-only progress
    processed.push_back('Y');
    CHECK(!compare(request, processed, 'Z').ids().empty());
    request.cancel();
}

void check_rebuilds() {
    Lookup live(config), restarted(config);
    live.rebuild(prompt);
    const auto old = compare(live, prompt, ' ');
    const Ids edit = code("return abXYZ();\nreturn uvwxy();\nreturn");
    CHECK(edit.size() == prompt.size());
    live.rebuild(edit);
    restarted.rebuild(edit);
    const auto fresh = compare(live, edit, ' ');
    const auto other = compare(restarted, edit, ' ');
    CHECK(std::ranges::equal(fresh.ids(), code("uvwxy")));
    CHECK(std::ranges::equal(other.ids(), fresh.ids()));
    rejects([&] { live.commit(old, 1); });
    rejects([&] { live.commit(other, 1); });
    live.commit(fresh, 5);
    restarted.cancel();

    const Ids rewind = code("return abXYZ();\nreturn");
    live.rebuild(rewind);
    CHECK(std::ranges::equal(compare(live, rewind, ' ').ids(), code("abXYZ")));
    live.rebuild(prompt);  // restore, even with a proposal outstanding
    CHECK(std::ranges::equal(compare(live, prompt, ' ').ids(), code("abcde")));
    live.rebuild({});
    CHECK(compare(live, {}, ' ').ids().empty());

    // A fresh request in the same slot can have both the old address and
    // the same proposal number. A late result must not advance its index.
    std::optional<Lookup> slot(config);
    slot->rebuild(prompt);
    const auto stale = compare(*slot, prompt, ' ');
    slot.emplace(config);
    slot->rebuild(edit);
    const auto current = compare(*slot, edit, ' ');
    rejects([&] { slot->commit(stale, 3); });
    slot->commit(current, 3);
    CHECK(slot->size() == edit.size() + 4 && slot->stats().steps == 1);
}

void check_limits() {
    struct Row { int room; Lookup::Limits limits; int expected; };
    const Row cases[] = {
        {0, full, 0}, {1, full, 0}, {2, full, 0}, {3, full, 1}, {6, full, 4}, {7, full, 5},
        {8, {0, 6, 6}, 0}, {8, {2, 6, 6}, 2}, {8, {5, 1, 6}, 0}, {8, {5, 4, 6}, 3},
        {8, {5, 6, 0}, 0}, {8, {5, 6, 1}, 0}, {8, {5, 6, 2}, 1}, {8, {5, 6, 5}, 4},
        {8, {99, 64, std::numeric_limits<int64_t>::max()}, 5}
    };
    for (const auto& row : cases) {
        auto cfg = config;
        cfg.max_ctx = static_cast<int>(prompt.size()) + row.room;
        Lookup request(cfg);
        request.rebuild(prompt);
        const auto p = compare(request, prompt, ' ', row.expected, row.limits);
        CHECK(p.ids().size() == static_cast<size_t>(row.expected));
        rejects([&] { request.commit(p, row.expected ? row.expected + 1 : 0); });
        request.cancel();
        CHECK(request.stats().steps == 0);
    }
    auto off = config;
    off.min_match = 0;
    Lookup disabled(off);
    disabled.rebuild(prompt);
    CHECK(disabled.propose(' ', full).ids().empty() && disabled.size() == 0);
    Lookup request(config);
    const Ids edges{1, 2, 3, 0, 255, 1, 2};
    request.rebuild(edges);
    CHECK(compare(request, edges, 4).ids().empty());
    CHECK(std::ranges::equal(compare(request, edges, 3).ids(), Ids{0, 255, 1, 2, 3}));
}

void check_malformed() {
    const Lookup::Config invalid_configs[] = {
        {0, 128, 3, true}, {256, 0, 3, true}, {256, (1 << 20) + 1, 3, true},
        {256, 128, -1, true}, {256, 128, 33, true}, {256, 128, 3, false}
    };
    for (auto cfg : invalid_configs) {
        rejects([&] { Lookup invalid(cfg); });
    }
    Lookup request(config);
    request.rebuild(prompt);
    rejects([&] { request.rebuild(Ids(129, 1)); });
    rejects([&] { request.append(prompt.size(), Ids(128, 1)); });
    rejects([&] { request.append(0, prompt); });
    for (int32_t bad : {-1, 256}) {
        rejects([&] { request.rebuild(Ids{1, bad}); });
        rejects([&] { request.append(prompt.size(), Ids{1, bad}); });
        rejects([&] { request.propose(bad, full); });
    }
    rejects([&] { request.propose(' ', {-1, 6, 6}); });
    rejects([&] { request.propose(' ', {5, 0, 6}); });
    rejects([&] { request.propose(' ', {5, 6, -1}); });
    const auto p = compare(request, prompt, ' ');
    rejects([&] { request.propose(' ', full); });
    rejects([&] { request.append(prompt.size(), code("x")); });
    rejects([&] { request.commit(p, -1); });
    rejects([&] { request.commit(p, 6); });
    CHECK(request.size() == prompt.size() && request.stats().steps == 0);
    request.commit(p, 0);
    CHECK(request.size() == prompt.size() + 1);
}
}  // namespace

int main() {
    check_commits();
    check_replacement_and_cancel();
    check_rebuilds();
    check_limits();
    check_malformed();
}
