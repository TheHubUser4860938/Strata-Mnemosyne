// Host-only target prefill images. Never allocate the long-context fixtures.
#include "nc_nano_image.hpp"
#include "nc_ram_cache.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace strata::nemochonk;
namespace image = nano::image;

namespace {
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

constexpr image::Pin pin{0x123456789abcdef0ULL, 0xfedcba9876543210ULL, 272, 64};

void roundtrip(image::Pin p, size_t rows, std::vector<uint8_t> widths) {
    ram_cache::Snapshot snapshot;
    auto& ids = snapshot.tokens;
    auto& bytes = snapshot.bytes;
    ids.resize(rows);
    ids.back() = nano::vocabulary - 1;
    const size_t offset = 64 + 4 * rows + widths.size();
    const size_t payload = 32 * (101376 + 786432) + 8 * rows * (2 * p.kv_row_bytes + 256) + 1048576;
    const size_t total = offset + payload + 8;
    const auto layout = image::layout(p, rows);
    CHECK(layout && layout->encoded_bytes == total && layout->payload_bytes == payload);
    CHECK(layout->kv_bytes == rows * p.kv_row_bytes && layout->index_bytes == 256 * rows);
    int calls = 0;
    const auto fill = [&](std::span<uint8_t> data) {
        ++calls;
        CHECK(data.data() == bytes.data() + offset && data.size() == payload);
        std::memset(data.data(), 0x5a, data.size());
        data.back() = 0xab;
        return data.size();
    };
    CHECK(!image::encode(p, ids, widths, total - 1, bytes, fill));
    ids.front() = -1;
    CHECK(!image::encode(p, ids, widths, total, bytes, fill));
    ids.front() = 0;
    --widths.back();
    CHECK(!image::encode(p, ids, widths, total, bytes, fill));
    ++widths.back();
    CHECK(!calls && !bytes.capacity());

    bytes.reserve(total + 1); // also fit the trailing-byte mutation
    CHECK(image::encode(p, ids, widths, total, bytes, fill));
    CHECK(calls == 1 && bytes.size() == total && !snapshot.ref_count());
    const auto view = image::decode(p, bytes, total);
    CHECK(view && view->ids == ids && view->widths == widths);
    CHECK(view->payload.data() == bytes.data() + offset && view->payload.size() == payload);
    CHECK(view->payload.front() == 0x5a && view->payload.back() == 0xab);
    CHECK(!image::decode(p, bytes, total - 1));
    if (rows == 9) return;

    auto alien = p;
    alien.model ^= 1ULL << 63;
    CHECK(!image::decode(alien, bytes, total));
    alien = p;
    alien.contract ^= 1ULL << 63;
    CHECK(!image::decode(alien, bytes, total));
    alien = p;
    alien.kv_row_bytes = 512;
    CHECK(!image::decode(alien, bytes, total));
    alien = p;
    ++alien.context;
    CHECK(!image::decode(alien, bytes, total));
    CHECK(!image::decode(p, std::span(bytes).first(63), total));
    for (size_t i : {size_t(64), offset, total - 9, total - 1}) {
        bytes[i] ^= 1; // even an otherwise valid ID change must break integrity
        CHECK(!image::decode(p, bytes, total));
        bytes[i] ^= 1;
    }
    const auto reseal = [&] {
        const uint64_t sum = XXH64(bytes.data(), bytes.size() - 8, 0);
        std::memcpy(bytes.data() + bytes.size() - 8, &sum, 8);
    };
    reseal();
    CHECK(image::decode(p, bytes, total));
    const auto refuse = [&] {
        reseal();
        CHECK(!image::decode(p, bytes, bytes.size()));
    };
    // Magic, version, rows, frames, GDP/DSA counts, index width, vocab, payload.
    for (int i : {0, 4, 32, 36, 40, 44, 48, 52, 56, 63}) {
        bytes[i] ^= 1;
        refuse();
        bytes[i] ^= 1;
    }
    for (int bad : {-1, nano::vocabulary}) {
        std::memcpy(bytes.data() + 64, &bad, 4);
        refuse();
    }
    std::memset(bytes.data() + 64, 0, 4);
    for (uint8_t last : {10, 1}) { // same sum, wrong cut; then a forbidden T1
        bytes[offset - 2] = 32 - last;
        bytes[offset - 1] = last;
        refuse();
    }
    std::memcpy(bytes.data() + offset - widths.size(), widths.data(), widths.size());
    bytes.push_back(0);
    refuse();
    bytes.resize(total - 1);
    refuse();

    const auto short_write = [](std::span<uint8_t> data) { return data.size() - 1; };
    CHECK(!image::encode(p, ids, widths, total, bytes, short_write) && bytes.empty());
}
} // namespace

int main() {
    CHECK(!image::layout(pin, 8) && !image::layout(pin, 65) && !image::layout(pin, SIZE_MAX));
    CHECK(!image::layout({1, 2, 271, 9}, 9) && !image::layout({1, 2, 512, 1048577}, 9));
    const auto q8 = image::layout({1, 2, 272, 1048576}, 1048576);
    const auto bf = image::layout({1, 2, 512, 1048576}, 1048576);
    CHECK(q8 && q8->encoded_bytes == 6744573034ULL);
    CHECK(bf && bf->encoded_bytes == 10771104874ULL);
    roundtrip({1, 2, 512, 9}, 9, {9});
    roundtrip(pin, 63, {31, 23, 9});
    std::puts("PASS Nano prefill image: layout, direct capture, integrity and rejection");
}
