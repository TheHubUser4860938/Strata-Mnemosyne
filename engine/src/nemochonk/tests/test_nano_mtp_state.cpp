// Built-in MTP, host only. Distinct stamps for prefill, draft and verify rows.
#include "nc_nano_mtp_state.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)
using namespace strata::nemochonk::nano;
using Cell = std::uint16_t;
using Row = std::span<const Cell>;
using Ids = std::vector<int>;
constexpr int eos = 2;
constexpr VerifyWindow window{3, 16, 6, 8};

struct Write {
    int pos, token, previous;
    bool speculative, predict;
    bool operator==(const Write&) const = default;
};

// These are physical writes, not predictions. In particular the final write
// on full acceptance uses a target row even if the same ID could be drafted.
const std::vector<Write> chain{
    {2, 30, 103, false, true}, {3, 0, 201, true, true}, {4, 11, 202, true, true},
    {5, 262143, 203, true, true}, {6, 13, 204, true, true}};
const Write tail[]{
    {3, 0, 301, false, false}, {4, 11, 302, false, false}, {5, 262143, 303, false, false},
    {6, 13, 304, false, false}, {7, 14, 305, false, false}};
const Ids tags{10, 20, 30, -2, -13, -262145, -15};
const Ids drafts{0, 11, 262143, 13, 14};

struct Mock {
    using State = MtpState<Cell, Mock>;
    struct Checkpoint { int mtp_pos; Ids mtp_tokens; };
    std::vector<Checkpoint> checkpoints;
    strata::nemochonk::NcPrefixKvTracker tracker;
    int target = 0, cursor = 0, predictions = 0, saves = 0;
    std::array<Cell, hidden> saved{}, scratch{};
    std::array<Cell, 6 * hidden> rows{};
    Ids choices = drafts, rewinds, reads;
    std::vector<Write> writes;
    std::atomic<bool> cancel{false};
    int cancel_at = 0, fail_at = 0;
    bool short_write = false, throw_write = false, fail_save = false, fail_drain = false;
    bool fail_rewind = false, skip_rewind = false, drained = false, bad_row = false;
    State state;

    explicit Mock(int context = 16, int capacity = 16)
        : state(context, capacity, cursor, saved, scratch, *this) {}

    int target_position() const { return target; }
    bool drain() {
        CHECK(!state.ready() && !state.reset());
        drained = !fail_drain;
        return drained;
    }
    bool rewind(int to) {
        CHECK(drained && !state.ready() && to >= 0 && to <= cursor);
        rewinds.push_back(to);
        if (!skip_rewind) cursor = to;
        return !fail_rewind;
    }
    Row verified(int row) {
        CHECK(row >= 0 && row <= 5 && !state.ready());
        reads.push_back(row);
        return Row(rows).subspan(row * hidden, bad_row ? hidden - 1 : hidden);
    }
    bool save(std::span<Cell> dst, Row src) {
        CHECK(!state.ready() && dst.data() == saved.data() && dst.size() == hidden && src.size() == hidden);
        drained = false;
        ++saves;
        std::copy(src.begin(), src.end(), dst.begin());
        return !fail_save;
    }
    bool write(int id, Row prev, bool speculative, std::span<Cell> out, int* prediction) {
        CHECK(!state.ready() && !state.reset() && prev.size() == hidden);
        CHECK(out.data() == scratch.data() && out.size() == hidden);
        CHECK(std::all_of(prev.begin(), prev.end(), [&](Cell x) { return x == prev.front(); }));
        writes.push_back({cursor, id, prev.front(), speculative, prediction != nullptr});
        drained = false;
        tracker.on_mtp_write(cursor, &id, 1, speculative, checkpoints);
        if (!short_write) ++cursor;
        if (throw_write) throw std::runtime_error("leaf");
        if (prediction) {
            CHECK(predictions < int(choices.size()));
            *prediction = choices[predictions++];
            scratch.fill(Cell(200 + predictions));
            if (predictions == cancel_at) cancel = true;
        }
        return int(writes.size()) != fail_at;
    }
    void seed() {
        target = 3;
        const int ids[]{5, 10, 20};
        for (int i = 0; i < 3; ++i) std::fill_n(rows.data() + i * hidden, hidden, Cell(101 + i));
        CHECK(state.prefill([&](DraftCatchup<Cell>& c) {
            return c.begin(0, ids, 3) && c.slice(0, 0, 3, Row(rows).first(3 * hidden),
                [&](const int* tokens, const Cell* prev, int count) {
                    CHECK(count == 2 && tokens[0] == 10 && tokens[1] == 20);
                    CHECK(prev[0] == 101 && prev[hidden] == 102);
                    tracker.on_mtp_write(cursor, tokens, count, false, checkpoints);
                    cursor += count;
                    return true;
                }, [&](auto dst, auto src) { return save(dst, src); });
        }));
        CHECK(state.position() == 3 && cursor == 2 && saved.front() == 103);
        for (int i = 0; i < 6; ++i) std::fill_n(rows.data() + i * hidden, hidden, Cell(301 + i));
    }
    void poisoned() {
        CHECK(state.failed() && !state.ready() && state.position() == -1);
        CHECK(!state.propose(window, 30, 1));
        target = 0;
        fail_rewind = skip_rewind = fail_drain = fail_save = false;
        CHECK(state.reset() && state.position() == 0 && cursor == 0);
        CHECK(!state.propose(window, 30, 1));
        seed();
    }
};

void round(int k, int a) {
    Mock m;
    m.seed();
    const auto p = m.state.propose(window, 30, k);
    CHECK(p && p->ids == Ids(drafts.begin(), drafts.begin() + k));
    CHECK(!m.state.ready() && !m.state.propose(window, 30, 1));
    std::vector<Write> expected(chain.begin(), chain.begin() + k);
    CHECK(m.writes == expected && m.cursor == 2 + k && m.saved.front() == 103);
    Ids target = p->ids;
    target.push_back(80);
    if (a < k) target[a] = 90;
    const auto c = verify_greedy(p->window, p->pending, p->ids, target);
    m.target = 4 + a; // T1 stopped after the last retained input, or target rollback completed.
    CHECK(m.state.commit(p, c));
    CHECK(c.pending == (a == k ? 80 : 90) && c.accepted == a);
    CHECK(m.state.position() == 4 + a && m.cursor == 3 + a && m.saves == 2 && m.drained);
    CHECK(m.saved.front() == 301 + a && m.saved.back() == 301 + a);
    Ids kept(tags.begin(), tags.begin() + 3 + std::min(a, k - 1));
    if (a == k) {
        expected.push_back(tail[k - 1]);
        kept.push_back(drafts[k - 1]);
    }
    CHECK(m.writes == expected && m.predictions == k);
    CHECK(Ids(m.tracker.mtp_kv_tokens.begin(), m.tracker.mtp_kv_tokens.begin() + m.cursor) == kept);
    CHECK(m.rewinds == (a + 1 < k ? Ids{3 + a} : Ids{}));
    CHECK(!m.state.commit(p, c) && !m.state.discard(p));
    CHECK(!m.state.prefill([](auto&) { CHECK(false); return true; }));
    const VerifyWindow next{m.target, 16, 6, 2};
    CHECK(!m.state.propose(next, 31, 1)); // stale pending ID
    m.predictions = 0;
    const auto again = m.state.propose(next, c.pending, 1);
    CHECK((again && m.writes.back() == Write{3 + a, c.pending, 301 + a, false, true}));
    CHECK(m.state.discard(again) && m.cursor == 3 + a && m.saved.front() == 301 + a);
}

void early() {
    enum End { Stop, Cap, MatchedEos, ReplacementEos, BonusEos };
    for (auto how : {Stop, Cap, MatchedEos, ReplacementEos, BonusEos}) {
        for (int a : {0, 2, 4, 5}) {
            if ((a == 5) != (how == BonusEos)) continue;
            Mock m;
            m.seed();
            auto w = window;
            if (how == Cap) w.output_left = a + 1;
            if (how == MatchedEos) m.choices[a] = eos;
            const auto p = m.state.propose(w, 30, 5);
            CHECK(p && m.predictions == 5);
            Ids truth = p->ids;
            truth.push_back(eos);
            if (how == ReplacementEos) truth[a] = eos;
            int offers = 0;
            const auto c = verify_greedy(w, 30, p->ids, truth, [&](int) {
                ++offers;
                return how != Stop || offers <= a;
            });
            CHECK(offers == a + int(how == Stop) && c.accepted == a && c.pending == truth[a]);
            m.target = 4 + a;
            CHECK(m.state.commit(p, c) && m.cursor == 3 + a && m.saved.front() == 301 + a);
            CHECK(int(m.writes.size()) == (a == 5 ? 6 : 5));
            if (c.pending == eos) CHECK(!m.state.propose({m.target, 16, 6, 2}, eos, 1));
        }
    }
    // Actual sequential verify: only two real predictions. No invented
    // suffix logits, GDP rollback, or catch-up of the refused draft.
    Mock m;
    m.seed();
    const auto p = m.state.propose(window, 30, 4);
    CHECK(p);
    const auto c = verify_greedy(window, 30, {0}, {0, 91});
    m.target = 5;
    CHECK(c.rollback_row == -1 && m.state.commit(p, c) && m.cursor == 4 && m.reads == Ids{1});
}

void same_token_new_source() {
    Mock m;
    m.seed();
    const auto p = m.state.propose(window, 30, 3);
    CHECK(p);
    const auto c = verify_greedy(window, 30, p->ids, {0, 11, 262143, 14}, [](int id) { return id != 11; });
    m.target = 5;
    CHECK(m.state.commit(p, c) && c.pending == 11 && m.cursor == 4);
    // The physical suffix still has 11 from a draft hidden. A checkpoint
    // expecting those bytes must not survive a target-hidden write of 11.
    m.checkpoints.push_back({5, {10, 20, 30, -2, -13}});
    CHECK(m.tracker.mtp_kv_tokens == m.checkpoints.front().mtp_tokens);
    const auto next = m.state.propose({5, 16, 6, 6}, 11, 1);
    CHECK((next && m.writes.back() == Write{4, 11, 302, false, true}));
    CHECK((m.checkpoints.empty() && m.tracker.mtp_kv_tokens == Ids{10, 20, 30, -2, 11}));
    CHECK(m.state.discard(next));
}

void cancellation() {
    for (int n = 0; n <= 5; ++n) {
        Mock m;
        m.seed();
        m.cancel_at = n;
        m.cancel = n == 0;
        CHECK(!m.state.propose(window, 30, 5, &m.cancel));
        CHECK(m.predictions == n && m.state.position() == 3 && m.cursor == 2 && m.saved.front() == 103);
        CHECK(m.rewinds == (n ? Ids{2} : Ids{}));
    }
    // A racing cancellation cannot turn a failed leaf or rewind into success.
    for (bool leaf : {false, true}) {
        Mock m;
        m.seed();
        m.cancel_at = 2;
        m.fail_at = leaf ? 2 : 0;
        m.fail_rewind = !leaf;
        CHECK(!m.state.propose(window, 30, 5, &m.cancel) && m.cancel.load());
        m.poisoned();
    }
    Mock m, other;
    m.seed();
    other.seed();
    const auto foreign = other.state.propose(window, 30, 1);
    const auto old = m.state.propose(window, 30, 1);
    CHECK(old && foreign && m.state.discard(old));
    m.target = 0;
    CHECK(m.state.reset());
    m.seed();
    m.predictions = 0;
    const auto p = m.state.propose(window, 30, 1);
    const auto c = verify_greedy(window, 30, {0}, {90, 91});
    CHECK(p && !m.state.discard(old) && !m.state.commit(old, c) && !m.state.discard(foreign));
    CHECK(m.state.discard(p) && other.state.discard(foreign));
}

void malformed() {
    Mock m;
    for (int bad : {-1, 0, INT_MAX}) {
        try { Mock invalid(bad); CHECK(false); } catch (const std::invalid_argument&) {}
    }
    try { Mock invalid(16, 0); CHECK(false); } catch (const std::invalid_argument&) {}
    try { Mock::State alias(16, 16, m.cursor, m.saved, m.saved, m); CHECK(false); }
    catch (const std::invalid_argument&) {}
    CHECK(!m.state.propose({0, 16, 6, 6}, 30, 1));
    m.seed();
    for (int bad : {INT_MIN, -1, 0, 6, INT_MAX}) CHECK(!m.state.propose(window, 30, bad));
    for (int bad : {INT_MIN, -1, eos, 262144, INT_MAX}) CHECK(!m.state.propose(window, bad, 1));
    const VerifyWindow invalid[]{{2,16,6,6}, {INT_MAX,16,6,6}, {3,17,6,6}, {3,16,5,6}, {3,16,6,0}};
    for (auto w : invalid) CHECK(!m.state.propose(w, 30, 5));
    CHECK(m.writes.empty() && m.state.position() == 3);
    m.cursor = 3;
    CHECK(!m.state.propose(window, 30, 1) && m.writes.empty());
    Mock edge(8, 7), short_kv(16, 7);
    edge.seed();
    short_kv.seed();
    CHECK(!edge.state.propose({3,8,6,6}, 30, 5));
    CHECK(!short_kv.state.propose(window, 30, 5)); // fits proposal, not full acceptance
    const auto p = edge.state.propose({3,8,5,5}, 30, 4);
    CHECK(p);
    edge.target = 8;
    CHECK(edge.state.commit(p, verify_greedy(p->window, 30, p->ids, {0,11,262143,13,14})));
    CHECK(edge.cursor == 7 && edge.state.position() == 8);
}

void failures() {
    enum Fault { WriteError, Short, Throw, Invalid, Tail, Save, Drain, Rewind, NoMove,
                 Discard, Cursor, Target, BadIds, BadCount, BadPending, BadHidden };
    for (auto f : {WriteError, Short, Throw, Invalid, Tail, Save, Drain, Rewind, NoMove,
                   Discard, Cursor, Target, BadIds, BadCount, BadPending, BadHidden}) {
        Mock m;
        m.seed();
        if (f == WriteError) m.fail_at = 2;
        if (f == Short) m.short_write = true;
        if (f == Throw) m.throw_write = true;
        if (f == Invalid) m.choices[1] = 262144;
        try {
            const auto p = m.state.propose(window, 30, 3);
            if (f <= Invalid) {
                CHECK(!p && f != Throw && m.predictions <= 2);
            } else {
                CHECK(p);
                if (f == Tail) m.fail_at = 4;
                m.fail_save = f == Save;
                m.fail_drain = f == Drain;
                m.fail_rewind = f == Rewind || f == Discard;
                m.skip_rewind = f == NoMove;
                m.bad_row = f == BadHidden;
                if (f == Cursor) ++m.cursor;
                if (f == Discard) {
                    CHECK(!m.state.discard(p));
                } else {
                    auto c = verify_greedy(window, 30, p->ids, {0, 11, 262143, 90});
                    if (f == Rewind || f == NoMove) c = verify_greedy(window, 30, p->ids, {0, 90, 7, 8});
                    m.target = c.position + int(f == Target);
                    if (f == BadIds) c.accepted_ids[1] = 80;
                    if (f == BadCount) c.accepted = INT_MAX;
                    if (f == BadPending) c.pending = -1;
                    CHECK(!m.state.commit(p, c));
                }
                CHECK(!m.state.discard(p));
            }
        } catch (const std::runtime_error&) { CHECK(f == Throw); }
        m.poisoned();
    }
    Mock m;
    m.seed();
    CHECK(m.state.propose(window, 30, 2));
    m.target = 0;
    m.fail_drain = true;
    CHECK(!m.state.reset() && m.rewinds.empty());
    m.fail_drain = false;
    m.skip_rewind = true;
    CHECK(!m.state.reset() && m.cursor == 4);
    m.poisoned();
    CHECK(!m.state.reset()); // target still at P
    m.poisoned();
}
} // namespace

int main() {
    for (int k = 1; k <= 5; ++k)
        for (int a = 0; a <= k; ++a) round(k, a);
    early();
    same_token_new_source();
    cancellation();
    malformed();
    failures();
}
