// Host only. Defer every descriptor and payload read until wait, including
// during unwinding. No timing assumptions or background threads.
#include "nc_nano_overlap.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace strata::nemochonk;
using namespace strata::nemochonk::nano;

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr,"%d: %s\n",__LINE__,#ok); std::exit(1); } } while (0)

constexpr size_t packed = latent*intermediate/2, scales = latent*intermediate/32;
constexpr size_t side = packed+scales, slab = 2*side;

struct Planes final : WeightSource {
    mutable std::array<const uint8_t*,routes> loaded{};
    bool fail = false;
    uint64_t size() const override { return routes*slab; }
    const uint8_t* base() const override { return nullptr; }
    bool read_at(uint64_t offset,void* dst,size_t n) const override {
        if (fail) return false;
        const auto id = offset/slab;
        if (offset%slab==0) loaded.at(id) = static_cast<const uint8_t*>(dst);
        std::memset(dst,int(id+1),n);
        return true;
    }
};

// Exercise run_cold's shorter-lived storage (per-call slabs), not a
// prebuilt backing that could mask a wait after run_cold returns.
struct HostPool {
    std::shared_ptr<Planes> src = std::make_shared<Planes>();
    ModelPlan model;
    HostPool() {
        model.moe_ids.resize(28);
        model.experts_per_layer = experts;
        model.experts.resize(28*experts);
        for (int id=0; id<routes; ++id) {
            const size_t p = id*slab;
            model.experts[id] = {
                {WeightCodec::MXFP4_OCP,{intermediate,latent},{src,p,packed},{src,p+packed,scales},{},false},
                {WeightCodec::MXFP4_OCP,{latent,intermediate},{src,p+side,packed},{src,p+side+packed,scales},{},false},
                0};
        }
    }
    template<class Cpu>
    auto submit_cold(Cpu& cpu,const ExpertWork& work,const std::vector<uint16_t>& input) const {
        return run_cold(cpu,model,work,input);
    }
};

ExpertWork batch(int rows,int hot,RoutePolicy policy=RoutePolicy::Split,int capacity=31) {
    RouteLayout layout{policy,hot,policy==RoutePolicy::Split ? 0 : 2,{}};
    layout.slots.fill(-1);
    for (int i=0; i<hot; ++i) layout.slots[i] = i;
    std::vector<int32_t> ids;
    std::vector<float> weights;
    for (int j=0; j<rows*routes; ++j) {
        ids.push_back(routes-1-j%routes);
        weights.push_back(float(j+1)/128.f);
    }
    auto work = ExpertWork::make(layout,0,rows,ids,weights,true,capacity);
    CHECK(work);
    return std::move(*work);
}

enum class Failure { Start, Resident };
using Reduction = CpuMxfp4Pool::Reduction;

struct Deferred {
    const Planes& src;
    int workers = 7;
    Reduction mode = Reduction::Ordered;
    bool fail_start = false, bad_sum = false;
    std::string events{};
    const CpuExpertGroup* groups = nullptr;
    const float* input = nullptr;
    float* output = nullptr;
    int count = 0, rows = 0;
    int expected_rows = 9, cold_ranks = 1;

    int num_threads() const { return workers; }
    Reduction reduction() const { return mode; }
    void start_groups_async(const CpuExpertGroup* g,int n,const float* in,float* out,
                            int tokens,int width,int inner,float clamp,
                            volatile uint32_t* signal=nullptr,uint32_t value=0) {
        CHECK(events.empty() && !signal && !value);
        CHECK(width==latent && inner==intermediate && clamp==16.f);
        CHECK(tokens==expected_rows && n==cold_ranks*((tokens+7)/8));
        groups = g;
        input = in;
        output = out;
        count = n;
        rows = tokens;
        events += 'S';
        // A premature finiteness check must fail the success case and
        // miss the bad result, which is published only at completion.
        CHECK(output[rows*latent-1]==0.f);
        if (!bad_sum) output[rows*latent-1] = std::numeric_limits<float>::quiet_NaN();
        if (fail_start) throw Failure::Start; // after publishing the job
    }
    void wait_groups_async() noexcept {
        CHECK(events==(fail_start ? "S" : "SR"));
        const int chunks = (rows+7)/8;
        for (int i=0; i<count; ++i) {
            const int rank = i/chunks;
            const int first = (i%chunks)*8;
            const int id = routes-1-rank;
            const auto& g = groups[i];
            CHECK(g.fmt==ExpertFmt::MXFP4 && g.count==std::min(8,rows-first));
            CHECK(g.w1_packed && g.w1_packed==src.loaded[id]);
            CHECK(g.w1_scale==g.w1_packed+packed && g.w2_packed==g.w1_packed+side);
            CHECK(g.w2_scale==g.w2_packed+packed);
            CHECK(g.w1_packed[0]==id+1 && g.w2_scale[scales-1]==id+1);
            for (int j=0; j<g.count; ++j) {
                const int row = first+j;
                CHECK(g.token_idx[j]==row && g.weight[j]==float(row*routes+rank+1)/128.f);
            }
        }
        CHECK(input[0]==1.f && input[rows*latent-1]==-2.f);
        output[rows*latent-1] = bad_sum ? std::numeric_limits<float>::infinity() : float(count);
        events += 'W';
    }
};
} // namespace

int main() {
    HostPool pool;
    Deferred cpu{*pool.src};
    const auto caller = std::this_thread::get_id();
    const auto issue = [&] {
        CHECK(std::this_thread::get_id()==caller);
        cpu.events += 'R';
    };
    const auto mixed = batch(9,9), hot = batch(9,10);
    std::vector<uint16_t> z(9*latent,0x3f80);
    z.back() = 0x7f80;
    CHECK(!submit_cold_overlap(pool,cpu,hot,z,issue));
    z.back() = 0xc000;
    CHECK(!submit_cold_overlap(pool,cpu,batch(9,9,RoutePolicy::Paged),z,issue));
    pool.src->fail = true;
    CHECK(!submit_cold_overlap(pool,cpu,mixed,z,issue));
    pool.src->fail = false;
    cpu.mode = Reduction::Dynamic;
    CHECK(!submit_cold_overlap(pool,cpu,mixed,z,issue));
    cpu.mode = Reduction::Ordered;
    cpu.workers = 6;
    CHECK(!submit_cold_overlap(pool,cpu,mixed,z,issue) && cpu.events.empty());

    for (int n : {7,8}) {
        cpu.workers = n;
        const auto part = submit_cold_overlap(pool,cpu,mixed,z,issue);
        CHECK(part && cpu.events=="SRW" && part->tasks==9 && part->groups==2 && part->bytes==slab);
        CHECK(part->input.data()==cpu.input && part->sum.data()==cpu.output && part->sum.back()==2.f);
        cpu.events.clear();
    }
    cpu.bad_sum = true;
    CHECK(!submit_cold_overlap(pool,cpu,mixed,z,issue) && cpu.events=="SRW");
    cpu.bad_sum = false;
    cpu.events.clear();
    for (auto fault : {Failure::Start,Failure::Resident}) {
        cpu.fail_start = fault==Failure::Start;
        try {
            (void)submit_cold_overlap(pool,cpu,mixed,z,[&] { issue(); throw Failure::Resident; });
            CHECK(false);
        } catch (Failure e) {
            CHECK(e==fault && cpu.events==(cpu.fail_start ? "SW" : "SRW"));
        }
        cpu.events.clear();
    }
    cpu.fail_start = false;
    const auto idle = submit_cold_overlap(pool,cpu,hot,z,issue);
    CHECK(idle && cpu.events=="R" && !idle->tasks && !idle->groups && !idle->bytes);
    CHECK(idle->sum==std::vector<float>(z.size()) && idle->input.back()==-2.f);
    cpu.events.clear();
    for (int rows : {31,32,33,63,64}) {
        const int capacity = rows<=32 ? rows : 64;
        cpu.expected_rows = rows;
        cpu.cold_ranks = rows==64 ? routes : 2;
        const auto work = batch(rows,routes-cpu.cold_ranks,RoutePolicy::Split,capacity);
        std::vector<uint16_t> input(rows*latent-1,0x3f80);
        CHECK(!submit_cold_overlap(pool,cpu,work,input,issue) && cpu.events.empty());
        input.push_back(0xc000);
        const auto part = submit_cold_overlap(pool,cpu,work,input,issue);
        CHECK(part && cpu.events=="SRW" && part->tasks==rows*cpu.cold_ranks);
        CHECK(part->groups==((rows+7)/8)*cpu.cold_ranks && part->bytes==slab*cpu.cold_ranks);
        CHECK(part->sum.size()==input.size() && part->sum.back()==float(part->groups));
        cpu.events.clear();
    }
    cpu.expected_rows = 1;
    cpu.cold_ranks = routes;
    cpu.workers = 1;
    cpu.mode = Reduction::Dynamic;
    z.resize(latent);
    z.back() = 0xc000;
    const auto cold = submit_cold_overlap(pool,cpu,batch(1,0),z,issue);
    CHECK(cold && cpu.events=="SRW" && cold->tasks==routes && cold->groups==routes);
    CHECK(cold->bytes==routes*slab && cold->sum.back()==float(routes));
    std::puts("PASS Nano scoped Split overlap");
}
