// Host-only tests. Keep the checks active in Release builds, too.
#include "../nc_weight_view.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace strata::nemochonk;

#define REQUIRE(test) do { if (!(test)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #test); return 1; } } while (0)

namespace {
struct FixtureStorage final : WeightSource {
    alignas(64) std::array<uint8_t, 4096> data{};
    bool mapped;
    explicit FixtureStorage(bool m) : mapped(m) {
        for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i);
    }
    uint64_t size() const override { return data.size(); }
    const uint8_t* base() const override { return mapped ? data.data() : nullptr; }
    bool read_at(uint64_t offset, void* dst, size_t bytes) const override {
        if (offset >= 4000) return false;  // simulated I/O failure
        std::memcpy(dst, data.data() + offset, bytes);
        return true;
    }
};
}

int main() {
    std::weak_ptr<const WeightSource> owner;
    WeightSpan retained;
    {
        auto backing = std::make_shared<FixtureStorage>(true);
        owner = backing;
        WeightSpan whole{backing, 0, 4096};
        REQUIRE(whole.valid());
        REQUIRE(whole.alignment() >= 64);
        retained = whole.slice(3, 9);
        REQUIRE(retained.alignment() == 1 && retained.ptr() == backing->data.data() + 3);
        REQUIRE(whole.slice(4080, 16).valid());
        REQUIRE(!whole.slice(4080, 17).valid());
        REQUIRE(!whole.slice(UINT64_MAX, 2).valid());
        REQUIRE(!whole.slice(8, UINT64_MAX).valid());
        REQUIRE(!retained.slice(8, 2).valid());
        REQUIRE(!(WeightSpan{backing, UINT64_MAX - 1, 4}.valid()));
        REQUIRE(!(WeightSpan{nullptr, 0, 1}.valid()));
    }
    REQUIRE(!owner.expired());
    std::array<uint8_t, 9> out{};
    REQUIRE(retained.read(out.data(), out.size()));
    REQUIRE(out.front() == 3 && out.back() == 11);
    REQUIRE(!retained.read(out.data(), out.size() - 1));
    REQUIRE(!retained.read(nullptr, out.size()));
    retained = {};
    REQUIRE(owner.expired());

    auto file = std::make_shared<FixtureStorage>(false);
    WeightSpan raw{file, 0, file->size()};
    REQUIRE(raw.ptr() == nullptr && raw.alignment() == 0);
    REQUIRE(raw.slice(64, 9).read(out.data(), out.size()));
    REQUIRE(out.front() == 64 && out.back() == 72);
    REQUIRE(!raw.slice(4000, 9).read(out.data(), out.size()));

    auto scale_file = std::make_shared<FixtureStorage>(true);
    TensorView mx;
    mx.codec = WeightCodec::MXFP4_OCP;
    mx.shape = {4, 256};
    mx.values = raw.slice(1024, 512);
    mx.scales = {scale_file, 5, 32};
    REQUIRE(mx.valid() && mx.row_bytes() == 128 && mx.scale_row_bytes() == 8);
    REQUIRE(mx.row(3).offset == 1408 && mx.scale_row(3).offset == 29);
    REQUIRE(!mx.row(4).valid() && !mx.scale_row(UINT64_MAX).valid());
    TensorView changed = mx;
    changed.scales = {};
    REQUIRE(!changed.valid());
    changed.scales = raw.slice(1536, 31);
    REQUIRE(!changed.valid());
    changed.scales = raw.slice(1536, 32);
    REQUIRE(changed.valid());
    changed.shape = {8, 128};
    REQUIRE(changed.valid() && changed.row_bytes() == 64);
    changed.codec = WeightCodec::MXFP4_BLK;
    REQUIRE(!changed.valid());
    changed.scales = {};
    changed.values = raw.slice(1024, 544);
    REQUIRE(changed.valid() && changed.row_bytes() == 68 && !changed.scale_row(0).valid());
    changed.shape = {32, 31};
    REQUIRE(!changed.valid());
    changed.shape = {INT64_MAX, INT64_MAX, 32};
    REQUIRE(!changed.valid() && !changed.row(1).valid());
    changed.shape = {1, -2};
    REQUIRE(!changed.valid());
    changed.shape = {0, 32};
    REQUIRE(!changed.valid());
    changed.shape = {};
    REQUIRE(!changed.valid());
    changed.shape = {2, 2, 4, 8};
    changed.codec = WeightCodec::BF16;
    changed.values = raw.slice(0, 256);
    REQUIRE(changed.valid() && changed.row(15).offset == 240);
    REQUIRE(!changed.row(16).valid());
    changed.codec = WeightCodec::Unknown;
    REQUIRE(!changed.valid());

    // IQ1_S has an inline half scale. IQ1_M stores a different block.
    TensorView iq;
    iq.codec = WeightCodec::IQ1_S;
    iq.shape = {2, 768};
    iq.values = raw.slice(0, 300);
    REQUIRE(iq.valid() && iq.row_bytes() == 150 && iq.row(1).offset == 150);
    REQUIRE(weight_block(iq.codec).scale_prefix == 2 && !iq.scale_row_bytes());
    iq.shape = {2, 767};
    REQUIRE(!iq.valid());
    iq.shape = {2, 768};
    iq.codec = WeightCodec::IQ1_M;
    REQUIRE(!iq.valid() && iq.row_bytes() == 168);

    TensorView s3;
    s3.codec = WeightCodec::S3_K;
    s3.shape = {4, 256};
    s3.values = raw.slice(8, 408);
    REQUIRE(s3.valid() && s3.row_bytes() == 102);
    REQUIRE(!s3.scales.valid() && !s3.scale_row(0).valid());
    s3.values = raw.slice(8, 409);
    REQUIRE(!s3.valid());
    s3.values = raw.slice(8, 408);
    s3.tail = raw.slice(416, 8);
    REQUIRE(s3.valid() && s3.row(3).bytes == 102);
    s3.tail = raw.slice(417, 8);
    REQUIRE(!s3.valid());
    s3.tail = {};
    mx.tail = {scale_file, 37, 13};
    REQUIRE(mx.valid());
    ExpertView expert;
    expert.w1 = mx;
    expert.w2 = s3;
    expert.raw_flags = 7;
    REQUIRE(expert.effective_flags() == 6);
    expert.w1 = s3;
    expert.w2 = mx;
    REQUIRE(expert.effective_flags() == 5);
    expert.w1 = mx;
    REQUIRE(expert.effective_flags() == 4);
    expert.raw_flags = 0;
    REQUIRE(expert.effective_flags() == 0);
    std::puts("PASS weight spans, rows, scales, tails, transforms and lifetime");
    return 0;
}
