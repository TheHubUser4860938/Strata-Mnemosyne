// Host oracle for the DFlash2 copy schedule. BF16 payloads are opaque bits.
#include "nc_nano_df_taps.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)
using strata::nemochonk::nano::Action;
using Bits = std::uint16_t;
using Pack = strata::nemochonk::nano::DfTaps<Bits>;
using Mode = Pack::Mode;
using Matrix = Pack::Matrix;
static_assert(!std::is_copy_constructible_v<Pack> && !std::is_move_constructible_v<Pack>);

constexpr int blocks[] = {0, 10, 19, 29, 39}; // native target_layers, not sublayer IDs
constexpr int h = 3072;
constexpr size_t width = h * sizeof(Bits), packed_row = 5 * width;

void exercise(int pos, int rows, int pad, std::optional<int> accepted) {
    const int stride = h + pad;
    const size_t extent = (rows - 1) * stride + h; // no padding required after the last row
    std::vector<Bits> scratch(extent + 2, 0xdead);
    std::vector<Bits> output(rows * 5 * h + 19, 0xa55a);
    auto expected = output;
    auto* dst = output.data() + 1;
    auto* src = scratch.data() + 1;
    Matrix input{src, rows, h, stride * sizeof(Bits), extent * sizeof(Bits)};
    Pack pack(dst, rows * packed_row, pos + rows, pos);
    CHECK(pack.begin(pos, rows, accepted ? Mode::Verify : Mode::Ordinary));

    int copies = 0;
    auto copy = [&](void* d, size_t dp, const void* s, size_t sp, size_t bytes, size_t n) {
        CHECK(copies < 5 && d == dst + copies * h && dp == packed_row);
        CHECK(s == src && sp == stride * sizeof(Bits) && bytes == width && n == size_t(rows));
        for (size_t r = 0; r < n; ++r)
            std::memcpy(static_cast<unsigned char*>(d) + r * dp,
                        static_cast<const unsigned char*>(s) + r * sp, bytes);
        ++copies;
        return true;
    };
    int seen = 0;
    for (int i = 0; i <= 40; ++i) {
        const bool selected = seen < 5 && i == blocks[seen] + 1;
        if (selected) {
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < h; ++c) {
                    const Bits bits = Bits(1229 * i + 3079 * r + 17 * c);
                    src[r * stride + c] = bits;
                    expected[1 + (r * 5 + seen) * h + c] = bits;
                }
            ++seen;
        }
        CHECK(pack.capture(i, i == 40 ? Action::Readout : Action::Norm, pos, input, copy));
        CHECK(copies == seen);
        if (selected) {
            CHECK(output == expected); // guards and as-yet uncopied columns stay untouched
            std::fill(scratch.begin(), scratch.end(), 0xdead); // norm_ is reused immediately
        }
    }
    CHECK(copies == 5);
    const int committed = accepted ? 1 + *accepted : rows;
    int ingests = 0;
    auto ingest = [&](int n, int start, const Bits* data) {
        ++ingests;
        CHECK(n == committed && start == pos && data == dst);
        return std::memcmp(data, expected.data() + 1, n * packed_row) == 0;
    };
    CHECK(pack.commit(pos, pos + committed, accepted, ingest));
    CHECK(!pack.commit(pos, pos + committed, accepted, ingest));
    CHECK(ingests == 1 && output == expected);
}

void boundaries() {
    constexpr int pos = 17, rows = 6, end = pos + rows;
    constexpr size_t bytes = rows * packed_row;
    std::vector<Bits> packed(rows * 5 * h), input(rows * h);
    const Matrix src{input.data(), rows, h, width, rows * width};
    auto make = [&] { return Pack(packed.data(), bytes, end + rows, pos); };
    auto never = [](auto...) { CHECK(false); return false; };
    auto ok = [](auto...) { return true; };
    auto fill = [&](Pack& pack, int count, int offset = 0) {
        for (int j = 0; j < count; ++j)
            CHECK(pack.capture(blocks[j] + 1, j == 4 ? Action::Readout : Action::Norm, pos + offset, src, ok));
    };

    CHECK(!Pack(nullptr, bytes, end, pos).begin(pos, rows, Mode::Ordinary));
    CHECK(!Pack(packed.data(), bytes - 1, end, pos).begin(pos, rows, Mode::Verify));
    CHECK(!Pack(packed.data(), SIZE_MAX, end, pos).begin(pos, rows, Mode::Ordinary));
    CHECK(!Pack(packed.data(), bytes, end - 1, pos).begin(pos, rows, Mode::Verify));
    CHECK(!Pack(packed.data(), bytes, end, -1).begin(-1, rows, Mode::Ordinary));
    CHECK(!Pack(packed.data(), bytes, end, 0).begin(0, rows, Mode::Verify));
    CHECK(!Pack(packed.data(), bytes, 1 << 20, 1 << 20).begin(1 << 20, 1, Mode::Ordinary));
    CHECK(!make().begin(pos - 1, rows, Mode::Verify));
    CHECK(!make().begin(pos + 1, rows, Mode::Verify));
    CHECK(!make().begin(pos, 0, Mode::Ordinary));
    CHECK(!make().begin(pos, -1, Mode::Ordinary));
    CHECK(!make().begin(pos, rows, static_cast<Mode>(99)));
    std::vector<Bits> large(32 * 5 * h);
    CHECK(!Pack(large.data(), 32 * packed_row, 64, pos).begin(pos, 32, Mode::Ordinary));
    CHECK(!Pack(large.data(), 32 * packed_row, 64, pos).begin(pos, 7, Mode::Verify));
    CHECK(!make().capture(1, Action::Norm, pos, src, never));
    auto pending = make();
    CHECK(pending.begin(pos, rows, Mode::Verify));
    fill(pending, 5);
    CHECK(!pending.begin(pos, rows, Mode::Ordinary));
    CHECK(!pending.commit(pos, end, 5, never));

    auto bad_source = [&](Matrix bad) {
        auto pack = make();
        CHECK(pack.begin(pos, rows, Mode::Verify));
        CHECK(!pack.capture(1, Action::Norm, pos, bad, never));
        CHECK(!pack.capture(1, Action::Norm, pos, src, never));
    };
    bad_source({nullptr, rows, h, width, src.bytes});
    bad_source({src.data, rows - 1, h, width, src.bytes});
    bad_source({src.data, rows, h - 1, width, src.bytes});
    bad_source({src.data, rows, h, width - 2, src.bytes});
    bad_source({src.data, rows, h, width + 1, src.bytes + rows});
    bad_source({src.data, rows, h, width, src.bytes - 1});
    bad_source({src.data, rows, h, SIZE_MAX - 1, src.bytes});
    bad_source({src.data, rows, h, width, SIZE_MAX});
    bad_source({packed.data() + h, rows, h, width, src.bytes});
    auto* odd = reinterpret_cast<Bits*>(reinterpret_cast<unsigned char*>(large.data()) + 1);
    CHECK(!Pack(odd, bytes, end, pos).begin(pos, rows, Mode::Ordinary));
    bad_source({odd, rows, h, width, src.bytes});

    auto bad_site = [&](int count, int ordinal, Action op, int start) {
        auto pack = make();
        CHECK(pack.begin(pos, rows, Mode::Verify));
        fill(pack, count);
        CHECK(!pack.capture(ordinal, op, start, src, never));
        CHECK(!pack.commit(pos, end, 5, never));
    };
    bad_site(0, 1, Action::Shortcut, pos);
    bad_site(1, 1, Action::Norm, pos);
    bad_site(1, 11, Action::Ffn, pos);
    bad_site(1, 11, Action::Norm, pos - 1);
    bad_site(1, 20, Action::Norm, pos);
    bad_site(2, 10, Action::Norm, pos);
    bad_site(4, 40, Action::Norm, pos);
    bad_site(5, 40, Action::Readout, pos);

    auto bad_commit = [&](Mode mode, int count, int draft, int target, std::optional<int> accepted) {
        auto pack = make();
        CHECK(pack.begin(pos, rows, mode));
        fill(pack, count);
        CHECK(!pack.commit(draft, target, accepted, never));
    };
    for (int n = 0; n < 5; ++n) bad_commit(Mode::Verify, n, pos, end, 5);
    bad_commit(Mode::Ordinary, 4, pos, end, std::nullopt); // prefix without Readout
    bad_commit(Mode::Ordinary, 5, pos, end - 1, std::nullopt);
    bad_commit(Mode::Ordinary, 5, pos, end, 5);
    bad_commit(Mode::Verify, 5, pos, end, std::nullopt);
    bad_commit(Mode::Verify, 5, pos, pos, -1);
    bad_commit(Mode::Verify, 5, pos, end + 1, rows);
    bad_commit(Mode::Verify, 5, pos, end, std::numeric_limits<int>::max());
    bad_commit(Mode::Verify, 5, pos + 1, pos + 3, 2);
    bad_commit(Mode::Verify, 5, pos, end, 2);

    struct Failure {};
    for (bool throws : {false, true}) {
        auto fail = [throws](auto...) -> bool { if (throws) throw Failure{}; return false; };
        auto pack = make();
        CHECK(pack.begin(pos, rows, Mode::Verify));
        fill(pack, 4);
        try { CHECK(!pack.capture(40, Action::Readout, pos, src, fail) && !throws); }
        catch (const Failure&) { CHECK(throws); }
        CHECK(!pack.capture(40, Action::Readout, pos, src, never));
        CHECK(!pack.commit(pos, end, 5, never));

        auto complete = make();
        CHECK(complete.begin(pos, rows, Mode::Ordinary));
        fill(complete, 5);
        try { CHECK(!complete.commit(pos, end, std::nullopt, fail) && !throws); }
        catch (const Failure&) { CHECK(throws); }
        CHECK(!complete.commit(pos, end, std::nullopt, never));
        CHECK(!complete.begin(end, rows, Mode::Ordinary));
    }

    auto pack = make();
    CHECK(pack.begin(pos, rows, Mode::Verify));
    fill(pack, 5);
    CHECK(pack.commit(pos, pos + 2, 1, ok));
    CHECK(pack.begin(pos + 2, rows, Mode::Ordinary)); // resume at the rejected suffix
    fill(pack, 5, 2);
    CHECK(pack.commit(pos + 2, end + 2, std::nullopt, ok));
    CHECK(!pack.begin(pos + 2, rows, Mode::Ordinary));
}
} // namespace

int main() {
    exercise(0, 31, 13, std::nullopt);
    exercise((1 << 20) - 1, 1, 0, std::nullopt);
    exercise(17, 6, 0, std::nullopt);
    exercise(17, 1, 9, 0);
    for (int accepted = 0; accepted <= 5; ++accepted) exercise(4094, 6, 7, accepted);
    boundaries();
}
