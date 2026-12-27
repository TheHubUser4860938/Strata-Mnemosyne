// Host only. Identical views in a mapping and a differently laid out shard.
#include "nc_nano_identity.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>

using namespace strata::nemochonk;
using nano::model_identity;

namespace {
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

constexpr size_t chunk = 64 * 1024, large = 2 * chunk + 1;

struct Source final : WeightSource {
    const uint64_t start;
    std::vector<uint8_t> data;
    uint64_t fail_at = UINT64_MAX;
    mutable size_t read = 0;

    explicit Source(bool mapped) : start(mapped ? 0 : (1ULL << 32) + 7), data(large + 1024) {}
    uint64_t size() const override { return start + data.size(); }
    const uint8_t* base() const override { return start ? nullptr : data.data(); }
    bool read_at(uint64_t off, void* dst, size_t n) const override {
        CHECK(!base() && off >= start && off <= size() && n && n <= chunk && n <= size() - off);
        if (fail_at >= off && fail_at - off < n) return false;
        std::memcpy(dst, data.data() + (off - start), n);
        read += n;
        return true;
    }
};

ModelPlan fixture(const std::shared_ptr<Source>& src) {
    ModelPlan p;
    p.layer_ids = {0,1,2,3};
    p.moe_ids = {1,3};
    p.experts_per_layer = 2;
    p.routing_prior = {.25f,.75f,.5f,.5f};
    size_t pos = src->base() ? 3 : 11;
    const auto plane = [&](size_t n, int seed) {
        const WeightSpan span{src,src->start + pos,n};
        for (size_t i = 0; i < n; ++i) src->data.at(pos++) = uint8_t(seed + i + i / chunk);
        return span;
    };
    const auto mx = [&](int seed) {
        return TensorView{WeightCodec::MXFP4_OCP,{1,128},plane(64,seed),plane(4,seed+1),plane(2,seed+2)};
    };
    const auto small = [&] {
        p.tensors.emplace("a",mx(1));
        src->data.at(pos++) = 'y';  // gap for the framing check
    };
    if (src->base()) small();
    p.tensors.emplace("yz",TensorView{WeightCodec::U8,{large},plane(large,5),{},{}});
    if (!src->base()) small();
    for (int i = 0; i < 4; ++i) {
        TensorView w2{WeightCodec::S2_K,{1,256},plane(70,20+i),{},plane(2,30+i)};
        p.experts.push_back({mx(10+i),w2,3});
    }
    return p;
}

uint64_t identity(const ModelPlan& p) {
    const auto result = model_identity(p);
    CHECK(result);
    return *result;
}
} // namespace

int main() {
    auto mapped = std::make_shared<Source>(true);
    auto file = std::make_shared<Source>(false);
    const auto p = fixture(mapped), q = fixture(file);
    const auto expected = identity(p);
    CHECK(identity(q) == expected && file->read == large + 70 + 4 * (70 + 72));
    for (const auto* t : {&p.tensors.at("a"),&p.tensors.at("yz"),&p.experts.back().w1,&p.experts.back().w2}) {
        for (const auto* s : {&t->values,&t->scales,&t->tail}) {
            if (s->absent()) continue;
            auto& last = mapped->data.at(s->offset + s->bytes - 1);
            last ^= 1;
            CHECK(identity(p) != expected);
            last ^= 1;
        }
    }
    const auto different = [&](auto edit) {
        auto other = p;
        edit(other);
        CHECK(identity(other) != expected);
    };
    different([](auto& m) { std::swap(m.layer_ids[0],m.layer_ids[2]); });
    different([](auto& m) { std::swap(m.moe_ids[0],m.moe_ids[1]); });
    different([](auto& m) { ++m.experts_per_layer; });
    different([](auto& m) { std::swap(m.experts[0],m.experts[1]); });
    different([](auto& m) { std::swap(m.experts[0].w1,m.experts[0].w2); });
    different([](auto& m) { m.experts[0].raw_flags ^= 1; }); // cleared by MXFP4, still source identity
    different([](auto& m) { m.experts[0].raw_flags ^= 2; });
    different([](auto& m) { m.experts[0].w2.codec = WeightCodec::S2_E8P; });
    different([](auto& m) { m.tensors.at("a").shape = {2,64}; });
    different([](auto& m) { m.tensors.at("a").fwht128 = true; });
    different([](auto& m) { m.routing_prior.back() = .50000006f; });
    different([](auto& m) { m.routing_prior.clear(); });
    different([](auto& m) {
        auto node = m.tensors.extract("yz");
        node.key() = "xz";
        m.tensors.insert(std::move(node));
    });
    different([](auto& m) {
        // Same unframed bytes: move 'y' from the second name to the first tail.
        ++m.tensors.at("a").tail.bytes;
        auto node = m.tensors.extract("yz");
        node.key() = "z";
        m.tensors.insert(std::move(node));
    });

    const auto reject = [&](auto edit) {
        auto bad = p;
        edit(bad);
        CHECK(!model_identity(bad));
    };
    reject([](auto& m) { m.tensors.at("a").values = {}; });
    reject([](auto& m) { m.tensors.at("yz").tail.offset = 1; });
    reject([](auto& m) { m.experts.back().w1.scales.source.reset(); });
    reject([](auto& m) { m.experts.back().w2.tail.offset = UINT64_MAX; });
    file->fail_at = q.tensors.at("yz").values.offset + large - 1;
    CHECK(!model_identity(q));
    file->fail_at = q.experts.back().w1.scales.offset;
    CHECK(!model_identity(q));
    file->fail_at = UINT64_MAX;
    CHECK(identity(q) == expected);
    std::puts("PASS Nano model identity: weights, framing, order, bounded reads and refusals");
}
