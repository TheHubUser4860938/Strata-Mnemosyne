// Host-only: check both transfer directions against independent byte offsets.
#include "nc_nano_payload.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

using namespace strata::nemochonk::nano::image;

namespace {
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

struct Extent {
    Plane plane;
    uint32_t state;
    size_t offset, length;
};

void put(std::span<uint8_t> data, size_t off, auto bits) {
    CHECK(off <= data.size() && sizeof(bits) <= data.size() - off);
    std::memcpy(data.data() + off, &bits, sizeof(bits));
}

void exercise(uint32_t stride) {
    constexpr size_t rows = 9, gdp = 32 * 887808, index = rows * 256;
    const Pin pin{1, 2, stride, 64};
    const size_t kv = rows * stride, dsa = 2 * kv + index;
    std::array<Extent, 89> expected{};
    for (uint32_t i = 0; i < 32; ++i) {
        expected[2*i] = {Plane::History, i, i * 887808, 101376};
        expected[2*i+1] = {Plane::Ssm, i, i * 887808 + 101376, 786432};
    }
    for (uint32_t i = 0; i < 8; ++i) {
        const size_t off = gdp + i * dsa;
        expected[64+3*i] = {Plane::K, i, off, kv};
        expected[65+3*i] = {Plane::V, i, off + kv, kv};
        expected[66+3*i] = {Plane::Index, i, off + 2 * kv, index};
    }
    expected.back() = {Plane::Logits, 0, gdp + 8 * dsa, 1048576};
    const size_t n = expected.back().offset + expected.back().length;
    std::vector<uint8_t> storage(n + 2, 0xcc);
    auto payload = std::span(storage).subspan(1, n); // deliberately unaligned
    const auto refuse = [](Plane, uint32_t, auto) { CHECK(false); return false; };
    const auto bad_geometry = [&](Pin p, size_t count, std::span<uint8_t> bytes) {
        CHECK(!capture_payload(p, count, bytes, refuse));
        CHECK(!restore_payload(p, count, bytes, refuse));
    };
    bad_geometry(pin, rows, payload.first(n - 1));
    bad_geometry(pin, rows, std::span(storage).subspan(1));
    bad_geometry(pin, rows + 1, payload);
    bad_geometry(pin, SIZE_MAX, payload);
    bad_geometry({1, 2, stride, 8}, rows, payload);
    bad_geometry({1, 2, 273, 64}, rows, payload);

    size_t calls = 0;
    const auto check = [&](Plane p, uint32_t state, auto part) {
        const auto& e = expected.at(calls++);
        CHECK(e.plane == p && e.state == state && e.length == part.size());
        CHECK(part.data() == payload.data() + e.offset);
    };
    const auto write = [&](Plane p, uint32_t state, std::span<uint8_t> part) {
        check(p, state, part);
        std::memset(part.data(), 0, part.size());
        part.front() = part.back() = uint8_t(calls);
        if (p == Plane::Ssm || p == Plane::Logits) {
            put(part, 4, uint32_t{0xff7fffff}); // largest finite magnitude
        } else if ((p == Plane::K || p == Plane::V) && stride == 272) {
            // Underflow rounds the scale to +0 after the quants were computed.
            part[34 + 2] = 0x81;
            part[34 + 33] = 0x7f;
            put(part, 68, uint16_t{0x0080}); // scale byte, not a -128 quant
            put(part, 102, uint16_t{0x7bff});
        } else {
            put(part, 2, uint16_t{0xff7f});
        }
        return true;
    };
    CHECK(capture_payload(pin, rows, payload, write) == n && calls == expected.size());
    calls = 0;
    const auto read = [&](Plane p, uint32_t state, auto part) {
        static_assert(std::is_same_v<decltype(part), std::span<const uint8_t>>);
        check(p, state, part);
        CHECK(part.front() == calls && part.back() == calls);
        return true;
    };
    CHECK(restore_payload(pin, rows, payload, read) && calls == expected.size());

    const auto corrupt = [&](size_t i, size_t off, auto bits) {
        const auto& e = expected.at(i);
        auto part = payload.subspan(e.offset, e.length);
        decltype(bits) old;
        std::memcpy(&old, part.data() + off, sizeof(old));
        calls = 0;
        const auto poison = [&](Plane, uint32_t, std::span<uint8_t> dst) {
            if (calls++ == i) put(dst, off, bits);
            return true;
        };
        CHECK(!capture_payload(pin, rows, payload, poison) && calls == i + 1);
        CHECK(!restore_payload(pin, rows, payload, refuse)); // not even the first write
        CHECK(!std::memcmp(part.data() + off, &bits, sizeof(bits)));
        put(part, off, old);
    };
    corrupt(0, 0, uint16_t{0x7f80});
    corrupt(63, 786432 - 4, uint32_t{0xff800000});
    if (stride == 272) {
        corrupt(64, 0, uint16_t{0xbc00});
        corrupt(64, 34, uint16_t{0x7c00});
        corrupt(64, 2, uint8_t{0x80});
        corrupt(86, kv - 34, uint16_t{0x7e00});
        corrupt(86, kv - 1, uint8_t{0x80});
    } else {
        corrupt(64, 0, uint16_t{0xff80});
        corrupt(86, kv - 2, uint16_t{0x7fc1});
    }
    corrupt(87, index - 2, uint16_t{0xffff});
    corrupt(88, 1048576 - 4, uint32_t{0x7f800001});

    const auto fail = [&](Plane, uint32_t, auto) { return ++calls != 88; };
    calls = 0;
    CHECK(!capture_payload(pin, rows, payload, fail) && calls == 88);
    calls = 0;
    CHECK(!restore_payload(pin, rows, payload, fail) && calls == 88);
    CHECK(storage.front() == 0xcc && storage.back() == 0xcc);
}
} // namespace

int main() {
    exercise(272);
    exercise(512);
    std::puts("PASS Nano image payload: exact planes, validation before restore and fail-stop transfers");
}
