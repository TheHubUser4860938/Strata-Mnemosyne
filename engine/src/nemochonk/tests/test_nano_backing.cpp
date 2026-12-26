// Host only. Share source views, but check every byte of a real-sized cold
// expert in each MoE layer, after the source and placement are gone.
#include "nc_nano_backing.hpp"
#include "nc_nano_cold.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <type_traits>
#include <utility>

using namespace strata::nemochonk;
using namespace strata::nemochonk::nano;

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)

constexpr uint32_t packed = 1572864, scales = 98304, side = packed + scales, slab = 2 * side;
constexpr uint64_t payload = 28ULL * slab, start = (1ULL << 32) + 3;
// Source order: W2, W1, S2, S1 with gaps, not the destination order.
constexpr uint32_t v2 = 0, v1 = packed + 13, s2 = v1 + packed + 17, s1 = s2 + scales + 5;

struct Shard final : WeightSource {
    const std::vector<uint8_t> data;
    mutable int reads = 0;
    int fail_at = 0;

    explicit Shard(const std::vector<uint8_t>& src) : data(src) {}
    uint64_t size() const override { return start + data.size(); }
    const uint8_t* base() const override { return nullptr; }
    bool read_at(uint64_t offset, void* dst, size_t n) const override {
        // All resident views point below start. Never fetch them.
        CHECK(offset >= start && offset <= size() && n <= size() - offset);
        const bool fail = ++reads == fail_at;
        std::memcpy(dst, data.data() + (offset - start), fail ? n / 2 : n);
        return !fail;
    }
};

ExpertView view(const std::shared_ptr<Shard>& file, uint64_t pos) {
    return {{WeightCodec::MXFP4_OCP, {4096,768}, {file,pos+v1,packed}, {file,pos+s1,scales}, {}, false},
            {WeightCodec::MXFP4_OCP, {768,4096}, {file,pos+v2,packed}, {file,pos+s2,scales}, {}, false},
            0};
}

int cold_id(int layer) { return layer == 27 ? 511 : (layer % 5) * 97; }

// The same CPU descriptor must point into the immutable payload, even
// after a second request. The ninth token starts a second group.
struct Cpu {
    const uint8_t* data;
    int workers;
    int calls = 0;
    int num_threads() const { return workers; }
    auto reduction() const { return CpuMxfp4Pool::Reduction::Ordered; }
    void run_groups(const CpuExpertGroup* g, int count, const float* in, float* out,
                    int rows, int width, int inner, float clamp) {
        ++calls;
        CHECK(width == 768 && inner == 4096 && clamp == 16.f);
        CHECK((rows == 1 && count == 1) || (rows == 9 && count == 2));
        for (int i = 0; i < rows; ++i) {
            const auto& a = g[i/8];
            CHECK(a.count == (rows == 9 && i < 8 ? 8 : 1));
            CHECK(a.w1_packed == data && a.w1_scale == data + packed);
            CHECK(a.w2_packed == data + side && a.w2_scale == data + side + packed);
            CHECK(a.token_idx[i%8] == i && a.weight[i%8] == float(i+1)/16.f);
            CHECK(in[i*width] == 1.f && out[i*width] == 0.f);
            out[i*width] = float(i+1);
        }
    }
};

void submit(const ModelPlan& model, const Placement& p, const ColdBacking& backing, Shard& file) {
    const auto* last = backing.lookup(27,511);
    CHECK(last && file.reads == 112);
    file.fail_at = 113;
    for (int rows : {1,9}) {
        std::vector<int32_t> ids;
        std::vector<float> weights;
        for (int i = 0; i < rows; ++i)
            for (int rank = 0; rank < 10; ++rank) {
                ids.push_back(rank == 4 ? 511 : rank);
                weights.push_back(rank == 4 ? float(i+1)/16.f : .125f);
            }
        const auto work = ExpertWork::make(p.layers[27],27,rows,ids,weights,true);
        CHECK(work);
        const std::vector<uint16_t> z(rows*768,0x3f80);
        for (int n : {1,7,8}) {
            Cpu cpu{last->data.data(),n};
            for (int i=0; i<2; ++i) {
                auto part = run_cold(cpu,backing,*work,z);
                CHECK(part && part->tasks == rows && part->bytes == slab && cpu.calls == i+1);
                CHECK(part->sum[(rows-1)*768] == float(rows) && file.reads == 112);
            }
            // A stale map must not trigger either a file read or a contribution.
            auto crossed = p.layers[27];
            std::swap(crossed.slots[511],crossed.slots[0]);
            const auto stale = ExpertWork::make(crossed,27,rows,ids,weights,true);
            CHECK(stale && !run_cold(cpu,backing,*stale,z) && cpu.calls == 2);
            auto hot_ids = ids;
            std::replace(hot_ids.begin(),hot_ids.end(),511,4);
            const auto hot = ExpertWork::make(p.layers[27],27,rows,hot_ids,weights,true);
            CHECK(hot);
            const auto idle = run_cold(cpu,backing,*hot,z);
            CHECK(idle && !idle->tasks && !idle->bytes && cpu.calls == 2 && file.reads == 112);
        }
        if (rows == 9) {
            Cpu cpu{last->data.data(),1};
            CHECK(!run_cold(cpu,model,*work,z) && !cpu.calls && file.reads == 113);
        }
    }
}

std::optional<ColdBacking> load(const std::vector<uint8_t>& src, std::weak_ptr<Shard>& lifetime) {
    auto file = std::make_shared<Shard>(src);
    lifetime = file;
    ModelPlan model;
    for (int i = 0; target_layers[i]; ++i)
        if (target_layers[i+1] == 'E') model.moe_ids.push_back(i);
    model.experts_per_layer = 512;
    model.experts.assign(28 * 512, view(file, 0));
    const std::vector<uint32_t> sizes(28 * 512, slab);
    auto split = [&](int n) {
        return place_experts({RoutePolicy::Split, n, 0, UINT64_MAX}, sizes, {});
    };
    auto p = split(511);
    CHECK(p);
    for (int layer = 0; layer < 28; ++layer) {
        const int id = cold_id(layer);
        if (id != 511) {
            auto& map = p->layers[layer].slots;
            std::swap(map[id], map[511]);
            p->pool[layer * 511 + id].occupant = layer * 512 + 511;
        }
        model.experts[layer * 512 + id] = view(file, start + layer);
    }
    model.experts.back().raw_flags = 3; // both planar sides clear their transform

    const auto refused = [&](const Placement& layout, uint64_t limit = UINT64_MAX) {
        return !ColdBacking::make(model, layout, limit) && file->reads == 0;
    };
    CHECK(refused(*p, 0) && refused(*p, payload - 1));
    auto empty = split(0);
    CHECK(empty && refused(*empty, 47915728896ULL - 1)); // all cold, above 32 bits
    auto full = split(512);
    CHECK(full);
    auto none = ColdBacking::make(model, *full, 0);
    CHECK(none && !none->bytes() && !none->lookup(27, 511) && !file->reads);

    const auto reject = [&](auto& field, auto value) {
        auto old = std::exchange(field, value);
        const bool ok = refused(*p);
        field = std::move(old);
        return ok;
    };
    auto& last = p->layers.back();
    CHECK(reject(last.scratch, 2));
    last.scratch = 2;
    CHECK(reject(last.policy, RoutePolicy::Paged)); // otherwise valid as a paged RouteLayout
    last.scratch = 0;
    CHECK(reject(last.resident, 512));
    CHECK(reject(last.slots[510], -1)); // orphaned resident, though the remaining slots are unique
    for (int bad : {-2, 0, 511}) CHECK(reject(last.slots[511], bad));
    std::swap(last.slots[0], last.slots[1]);
    CHECK(refused(*p)); // same membership, wrong inverse
    std::swap(last.slots[0], last.slots[1]);
    CHECK(reject(p->pool.back().occupant, 26 * 512 + 510));
    CHECK(reject(p->pool.back().capacity, slab - 16));
    CHECK(reject(p->pool.back().offset, UINT64_MAX));
    CHECK(reject(p->bytes, p->bytes - 1));
    auto short_pool = *p;
    short_pool.pool.pop_back();
    CHECK(refused(short_pool));

    CHECK(reject(model.experts_per_layer, 511));
    CHECK(reject(model.moe_ids, std::vector<int>(27)));
    auto tail = std::move(model.experts.back());
    model.experts.pop_back();
    CHECK(refused(*p));
    model.experts.push_back(std::move(tail));
    CHECK(reject(model.experts[1].w2.fwht128, true)); // validate residents too
    auto& x = model.experts.back();
    CHECK(reject(x.raw_flags, uint16_t(4)));
    CHECK(reject(x.w1.codec, WeightCodec::MXFP4_BLK));
    CHECK(reject(x.w2.values.offset, UINT64_MAX));
    CHECK(reject(x.w2.scales.bytes, scales - 1));
    CHECK(reject(x.w2.scales, x.w1.scales));
    CHECK(reject(x.w1.tail, WeightSpan{file, x.w1.scales.offset + scales, 16}));

    // Fail partway through the second expert, then reload from scratch.
    file->fail_at = 8;
    CHECK(!ColdBacking::make(model, *p, payload) && file->reads == 8);
    file->reads = file->fail_at = 0;
    auto backing = ColdBacking::make(model, *p, payload);
    CHECK(backing && backing->bytes() == payload && file->reads == 28 * 4);
    const auto* first = backing->lookup(0, 0);
    CHECK(first && first == backing->lookup(0, 0) && file->reads == 28 * 4);
    submit(model,*p,*backing,*file);
    return backing;
}
} // namespace

int main() {
    std::vector<uint8_t> src(s1 + scales + 27 + 16);
    for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i * 53 ^ (i >> 8) ^ (i >> 16));
    std::weak_ptr<Shard> lifetime;
    const auto backing = load(src, lifetime);
    CHECK(lifetime.expired() && backing && backing->bytes() == payload);
    static_assert(std::is_same_v<decltype(backing->lookup(0, 0)), const ExpertSlab*>);
    CHECK(!backing->lookup(-1, 0) && !backing->lookup(28, 0));
    CHECK(!backing->lookup(1, -1) && !backing->lookup(1, -512) && !backing->lookup(4, 512));
    for (int layer = 0; layer < 28; ++layer) {
        for (int id = 0; id < 512; ++id) {
            const auto* x = backing->lookup(layer, id);
            CHECK(bool(x) == (id == cold_id(layer)));
            if (!x) continue;
            CHECK(x->info.w1 == WeightCodec::MXFP4_OCP && x->info.w2 == WeightCodec::MXFP4_OCP);
            CHECK(!x->info.flags && x->info.w2off == side && x->info.bytes == slab && x->data.size() == slab);
            const auto* dst = x->data.data();
            const auto* ref = src.data() + layer;
            CHECK(!std::memcmp(dst, ref + v1, packed));
            CHECK(!std::memcmp(dst + packed, ref + s1, scales));
            CHECK(!std::memcmp(dst + side, ref + v2, packed));
            CHECK(!std::memcmp(dst + side + packed, ref + s2, scales));
        }
    }
    std::puts("PASS Nano fixed Split cold backing");
}
