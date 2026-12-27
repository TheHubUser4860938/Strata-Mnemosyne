// Host only. Reuse one scratch tile and destroy its contents after each call.
#include "nc_nano_catchup.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)

using Cell = std::uint16_t;
using Catchup = strata::nemochonk::nano::DraftCatchup<Cell>;
using Boundary = Catchup::Boundary;
using strata::nemochonk::nano::vocabulary;
constexpr int width = 3;
using Row = std::array<Cell, width>;
using Pair = std::pair<int, Row>;

Row stamp(int pos) {
    return {Cell(0x8000 + pos), Cell(37 * pos + 1), Cell(0xffff - pos)};
}

// Flat oracle: no knowledge of tile, chunk or callback boundaries.
std::vector<Pair> expected(std::span<const int> ids, int already = -1) {
    std::vector<Pair> pairs;
    for (int i = 1; i < int(ids.size()); ++i)
        if (i != already) pairs.emplace_back(ids[i], stamp(i - 1));
    return pairs;
}

struct Sink {
    int cursor = 0;
    Row saved{};
    std::vector<Pair> pairs;
    std::vector<int> batches;

    bool operator()(const int* ids, const Cell* previous, int count) {
        CHECK(ids && previous && count > 0);
        batches.push_back(count);
        for (int i = 0; i < count; ++i) {
            Row row;
            std::copy_n(previous + i * width, width, row.begin());
            pairs.emplace_back(ids[i], row);
        }
        cursor += count;
        return true;
    }
};

void submit(Catchup& state, Sink& sink, int pos, std::span<const int> ids, int count,
            int tile, Boundary boundary = Boundary::Pair) {
    CHECK(state.begin(pos, ids, count, boundary));
    std::vector<Cell> scratch(tile * width);
    int saves = 0;
    for (int start = 0; start < count; start += tile) {
        const int rows = std::min(tile, count - start);
        for (int r = 0; r < rows; ++r) {
            const Row row = stamp(pos + start + r);
            std::copy(row.begin(), row.end(), scratch.begin() + r * width);
        }
        auto save = [&](std::span<Cell> dst, std::span<const Cell> src) {
            CHECK(start + rows == count && ++saves == 1);
            CHECK(dst.data() == sink.saved.data() && dst.size() == width && src.size() == width);
            std::copy(src.begin(), src.end(), dst.begin());
            return true;
        };
        CHECK(!state.ready() && state.position() == -1);
        CHECK(state.slice(pos, start, rows, std::span(scratch).first(rows * width), sink, save));
        std::fill(scratch.begin(), scratch.end(), Cell(0xdead));
    }
    CHECK(saves == 1 && sink.saved == stamp(pos + count - 1));
    CHECK(state.ready() && state.position() == pos + count && sink.cursor == pos + count - 1);
}

void prefill() {
    constexpr int ids[] = {0, 12, 12, 93, 8, 9, 2, 0, 41, 6, vocabulary - 1};
    const int n = int(std::size(ids));
    for (int chunk = 1; chunk <= n; ++chunk) {
        for (int tile = 1; tile <= n; ++tile) {
            Sink sink;
            Catchup state(n, n - 1, sink.cursor, sink.saved);
            for (int pos = 0; pos < n; pos += chunk) {
                const int count = std::min(chunk, n - pos);
                submit(state, sink, pos, std::span(ids).subspan(pos, count), count, tile);
            }
            CHECK(sink.pairs == expected(ids));
            if (chunk == 6 && tile == 3) CHECK((sink.batches == std::vector<int>{3, 2, 1, 3, 1}));
        }
    }
}

void committed_prefix() {
    for (int accepted = 0; accepted <= 5; ++accepted) {
        for (bool owned : {false, true}) {
            int ids[] = {31, 32, 33, 50, 71, 72, 73, 74, 75, 76};
            constexpr int base = 3;
            const int count = 1 + accepted;  // verified input, not emitted output
            const int end = base + count;
            ids[end] = -1;  // not even a valid input; no hidden row supplied for it
            Sink sink;
            Catchup state(10, 9, sink.cursor, sink.saved);
            submit(state, sink, 0, std::span(ids).first(base), base, 2);
            if (owned) ++sink.cursor;  // DMTP-5 pass 1
            submit(state, sink, base, std::span(ids).subspan(base), count, 2,
                   owned ? Boundary::Dmtp5Committed : Boundary::Pair);
            CHECK(sink.pairs == expected(std::span(ids).first(end), owned ? base : -1));
            ids[end] = 91;  // now the next token really has been processed
            submit(state, sink, end, std::span(ids).subspan(end, 1), 1, 1);
            CHECK(sink.pairs == expected(std::span(ids).first(end + 1), owned ? base : -1));
        }
    }
}

void malformed() {
    int ids[] = {1, 2, 3, 4, 5};
    Sink sink;
    auto invalid_storage = [&](int context, int capacity, std::span<Cell> saved) {
        try {
            Catchup bad(context, capacity, sink.cursor, saved);
            CHECK(false);
        } catch (const std::invalid_argument&) {}
    };
    invalid_storage(0, 5, sink.saved);
    invalid_storage(5, -1, sink.saved);
    invalid_storage(5, 5, {});
    {
        Catchup limited(3, 5, sink.cursor, sink.saved);
        CHECK(!limited.begin(0, ids, 4));  // target context
    }
    Catchup state(5, 3, sink.cursor, sink.saved);
    CHECK(!state.begin(0, ids, 5));    // draft capacity
    CHECK(!state.begin(0, {}, 1) && !state.begin(0, ids, 0) && !state.begin(0, ids, -1));
    CHECK(!state.begin(0, std::span(ids).first(2), 3) && !state.begin(0, ids, INT_MAX));
    CHECK(!state.begin(-1, ids, 1) && !state.begin(INT_MAX, ids, 1));
    CHECK(!state.begin(0, ids, 1, Boundary::Dmtp5Committed));
    for (int bad : {-1, vocabulary}) {
        ids[3] = bad;
        CHECK(!state.begin(0, ids, 4));
    }
    ids[3] = 4;
    sink.cursor = -1;
    CHECK(!state.begin(0, ids, 4));
    sink.cursor = 0;
    std::array<Cell, 2 * width> data{};
    int saves = 0;
    auto save = [&](auto, auto) { ++saves; return true; };
    CHECK(!state.slice(0, 0, 2, data, sink, save));
    CHECK(state.begin(0, ids, 4));
    CHECK(!state.begin(0, ids, 4));
    CHECK(!state.slice(1, 0, 2, data, sink, save));
    CHECK(!state.slice(0, 1, 2, data, sink, save));
    CHECK(!state.slice(0, 0, 0, {}, sink, save));
    CHECK(!state.slice(0, 0, INT_MAX, data, sink, save));
    const std::array<Cell, 5 * width> untrimmed{};
    CHECK(!state.slice(0, 0, 5, untrimmed, sink, save));
    CHECK(!state.slice(0, 0, 2, std::span(data).first(5), sink, save));
    CHECK(!state.slice(0, 0, 1, data, sink, save));
    CHECK(!state.slice(0, 0, 1, sink.saved, sink, save));
    CHECK(sink.batches.empty() && saves == 0);
    CHECK(state.slice(0, 0, 2, data, sink, save));
    CHECK(!state.slice(0, 0, 2, data, sink, save));  // duplicate
    CHECK(!state.slice(0, 3, 2, data, sink, save));
    CHECK(!state.begin(2, ids, 1));
    sink.cursor = 1;
    CHECK(!state.slice(0, 2, 2, data, sink, save));
    CHECK(sink.batches.size() == 1 && saves == 0);
    sink.cursor = 2;
    CHECK(state.slice(0, 2, 2, data, sink, save));
    CHECK(state.ready() && saves == 1 && sink.cursor == 3);
    CHECK(!state.begin(3, ids, 1) && !state.begin(4, ids, 1));

    Sink next;
    Catchup fresh(5, 5, next.cursor, next.saved);
    submit(fresh, next, 0, ids, 2, 1);
    CHECK(!fresh.begin(2, ids, 1, Boundary::Dmtp5Committed));
    ++next.cursor;
    CHECK(!fresh.begin(2, ids, 1));  // never infer ownership from a cursor
}

void failures() {
    enum Fault { First, Second, Short, Save, Throw };
    for (auto fault : {First, Second, Short, Save, Throw}) {
        Sink sink;
        Catchup state(5, 5, sink.cursor, sink.saved);
        const int ids[] = {3, 6, 8};
        submit(state, sink, 0, ids, 1, 1);
        CHECK(state.begin(1, ids, 3));
        int calls = 0, saves = 0;
        const std::array<Cell, 3 * width> data{};
        auto batch = [&](const int* tokens, const Cell* prev, int count) {
            CHECK(!state.reset());
            ++calls;
            if (fault == First || (fault == Second && calls == 2)) return false;
            if (fault == Short && calls == 2) { sink.cursor += count - 1; return true; }
            return sink(tokens, prev, count);
        };
        auto save = [&](auto, auto) {
            ++saves;
            if (fault == Throw) throw std::runtime_error("save");
            return false;
        };
        try {
            CHECK(!state.slice(1, 0, 3, data, batch, save));
            CHECK(fault != Throw);
        } catch (const std::runtime_error&) { CHECK(fault == Throw); }
        CHECK(state.failed() && !state.ready() && state.position() == -1);
        CHECK(calls == (fault == First ? 1 : 2) && saves == int(fault == Save || fault == Throw));
        if (sink.cursor) CHECK(!state.reset());
        sink.cursor = 0;
        CHECK(!state.slice(1, 0, 3, data, batch, save) && !state.begin(0, ids, 1));
        CHECK(state.reset() && !state.failed());
        sink.pairs.clear();
        submit(state, sink, 0, ids, 3, 1);
        CHECK(sink.pairs == expected(ids));
    }
}
}  // namespace

int main() {
    prefill();
    committed_prefix();
    malformed();
    failures();
}
