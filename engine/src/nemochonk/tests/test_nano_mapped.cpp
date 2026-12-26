// Host only. Check the original bytes, not just agreement between two readers.
#include "../nc_nano_mapped.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

using namespace strata::nemochonk;
using namespace strata::nemochonk::nano;

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)

// Independent 4096 x 768 byte counts; don't derive the fixture from slab_info.
struct Encoding { WeightCodec codec; uint32_t values, scales; };
constexpr Encoding e8p{WeightCodec::S2_E8P, 860160, 0};
constexpr Encoding s3{WeightCodec::S3_K, 1253376, 0};
constexpr Encoding mx{WeightCodec::MXFP4_OCP, 1572864, 98304};

std::vector<uint8_t> pattern(size_t n) {
    std::vector<uint8_t> data(n);
    for (size_t i = 0; i < n; ++i) data[i] = uint8_t((i * 53) ^ (i >> 8) ^ (i >> 16) ^ 0xa5);
    return data;
}

struct Shard final : WeightSource {
    const std::vector<uint8_t> data;
    const bool mapped;
    mutable int reads = 0;

    explicit Shard(const std::vector<uint8_t>& bytes, bool map = true) : data(bytes), mapped(map) {}
    uint64_t size() const override { return data.size(); }
    const uint8_t* base() const override { return mapped ? data.data() : nullptr; }
    bool read_at(uint64_t off, void* dst, size_t n) const override {
        ++reads;
        CHECK(!mapped && off <= size() && n <= size() - off);
        std::memcpy(dst, data.data() + off, n);
        return true;
    }
};

TensorView side(const std::shared_ptr<const WeightSource>& file, uint64_t off, Encoding c,
                int rows, int cols, uint32_t pad = 0) {
    TensorView t{c.codec, {rows,cols}, {file,off,c.values}, {}, {}, false};
    if (c.scales) t.scales = {file,off + c.values,c.scales};
    if (pad) t.tail = {file,off + c.values + c.scales,pad};
    return t;
}

void exact(Encoding a, Encoding b, uint32_t pad1, uint32_t pad2, uint16_t raw) {
    const uint32_t first = a.values + a.scales + pad1;
    const uint32_t total = first + b.values + b.scales + pad2;
    const size_t start = pad1 ? 3 : 0; // unaligned host source, or exact end of file
    const auto oracle = pattern(start + total + (pad1 ? 7 : 0));
    std::weak_ptr<Shard> owner;
    std::optional<WeightSpan> kept;
    {
        auto file = std::make_shared<Shard>(oracle);
        owner = file;
        const ExpertView x{side(file,start,a,4096,768,pad1),
                           side(file,start+first,b,768,4096,pad2), raw};
        kept = mapped_expert(x);
        CHECK(kept && kept->source == file && kept->offset == start && kept->bytes == total);
        CHECK(kept->ptr() == file->base() + start);
        if (start) CHECK(kept->alignment() == 1);
        const unsigned flags = raw & ((a.scales ? 0u : 1u) | (b.scales ? 0u : 2u));
        CHECK(x.raw_flags == raw && x.effective_flags() == flags);
        const auto staged = prepare_expert(x);
        CHECK(staged && staged->info.w1 == a.codec && staged->info.w2 == b.codec);
        CHECK(staged->info.flags == flags && staged->info.w2off == first && staged->info.bytes == total);
        CHECK(staged->data.size() == total && !std::memcmp(kept->ptr(), staged->data.data(), total));
        CHECK(!file->reads);
    }
    CHECK(!owner.expired() && !std::memcmp(kept->ptr(), oracle.data() + start, total));
    kept.reset();
    CHECK(owner.expired());
}

void fallback_and_rejection() {
    constexpr uint32_t n = mx.values + mx.scales;
    const auto bytes = pattern(2*n + 16384);
    auto file = std::make_shared<Shard>(bytes);
    auto other = std::make_shared<Shard>(bytes);
    auto handle = std::make_shared<Shard>(bytes, false);
    const ExpertView good{side(file,0,mx,4096,768), side(file,n,mx,768,4096), 0};
    const auto fallback = [](const ExpertView& x) {
        CHECK(slab_info(x) && !mapped_expert(x) && prepare_expert(x));
    };
    fallback({good.w1, side(other,n,mx,768,4096), 0}); // split despite adjacent offsets
    fallback({good.w1, side(file,n+16,mx,768,4096), 0}); // undeclared gap
    fallback({side(file,n,mx,4096,768), side(file,0,mx,768,4096), 0}); // reversed
    auto x = good;
    x.w2.scales.source = other;
    fallback(x);
    x = good;
    ++x.w2.scales.offset;
    fallback(x);

    x = {side(handle,0,mx,4096,768), side(handle,n,mx,768,4096), 0};
    CHECK(slab_info(x) && !mapped_expert(x) && !handle->reads);
    const auto staged = prepare_expert(x);
    CHECK(staged && handle->reads == 4 && staged->data.size() == 2*n);
    CHECK(!std::memcmp(staged->data.data(), bytes.data(), 2*n));

    // Pointer equality alone neither proves common ownership nor pins a source.
    x = good;
    x.w2.scales.source = std::shared_ptr<const WeightSource>(other, file.get());
    CHECK(slab_info(x) && !mapped_expert(x));
    const std::shared_ptr<const WeightSource> borrowed(std::shared_ptr<Shard>{}, file.get());
    x = {side(borrowed,0,mx,4096,768), side(borrowed,n,mx,768,4096), 0};
    CHECK(slab_info(x) && !mapped_expert(x));

    x = good;
    const auto reject = [&](auto& field, auto value) {
        auto old = std::exchange(field, value);
        const bool refused = !slab_info(x) && !mapped_expert(x);
        field = std::move(old);
        return refused;
    };
    CHECK(reject(x.raw_flags, uint16_t(4)));
    CHECK(reject(x.w1.fwht128, true));
    CHECK(reject(x.w2.codec, WeightCodec::MXFP4_BLK));
    CHECK(reject(x.w1.shape, x.w2.shape));
    CHECK(reject(x.w1.scales.bytes, mx.scales - 1));
    CHECK(reject(x.w2.values.offset, n - 1));
    CHECK(reject(x.w2.scales.offset, UINT64_MAX));
    CHECK(reject(x.w1.tail, WeightSpan{file,n,16})); // overlaps W2
    CHECK(reject(x.w2.tail, WeightSpan{file,2*n+1,16}));
    CHECK(reject(x.w2.tail, WeightSpan{file,2*n,15}));
    CHECK(reject(x.w2.tail, WeightSpan{file,2*n,16384}));
}

void overflow() {
    // Metadata only. Neither form a pointer into this fictitious range nor read it.
    struct Huge final : WeightSource {
        uint8_t byte = 0;
        uint64_t size() const override { return UINT64_MAX; }
        const uint8_t* base() const override { return &byte; }
        bool read_at(uint64_t, void*, size_t) const override { std::abort(); }
    };
    auto file = std::make_shared<Huge>();
    const auto ending_at = [&](uint64_t end) {
        return ExpertView{side(file,end-s3.values-e8p.values,e8p,4096,768),
                          side(file,end-s3.values,s3,768,4096), 3};
    };
    const auto wrap = ending_at(UINTPTR_MAX - reinterpret_cast<uintptr_t>(file->base()) + 1);
    CHECK(slab_info(wrap) && !mapped_expert(wrap)); // only the one-past address wraps
    auto x = ending_at(UINT64_MAX);
    CHECK(slab_info(x) && !mapped_expert(x));
    ++x.w2.values.offset;
    CHECK(!slab_info(x) && !mapped_expert(x));
}
} // namespace

int main() {
    for (auto a : {e8p,s3,mx}) for (auto b : {e8p,s3,mx}) {
        exact(a,b,0,0,0);
        exact(a,b,16,16368,3);
    }
    exact(s3,mx,0,32,1);
    exact(mx,e8p,64,0,2);
    fallback_and_rejection();
    overflow();
    std::puts("PASS Nano mapped expert slabs");
}
