// Host-only: the real source adapters and request owner with a recording
// backend. A dependency on a legacy model loop cannot link into this test.
#include "nc_load_plan.hpp"
#include "nc_nano_forward.hpp"
#include "nc_nano_request.hpp"
#include "nc_nano_guarded.hpp"
#include "nc_nano_placement.hpp"
#include "nc_nano_slab.hpp"
#include "nc_nano_prepare.hpp"
#include "nc_nano_cold.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <random>
#include <sstream>
#include <utility>

using namespace strata::nemochonk;
using namespace strata::nemochonk::nano;

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)
using A = Action;
using Trace = std::vector<std::pair<int, A>>;

// Independent block-ordinal oracle, not a second parse of target_layers.
Trace expected(Scope scope) {
    Trace trace{{-1, A::Expand}};
    for (int i = 0; i < 40; ++i) {
        auto add = [&](std::initializer_list<A> ops) {
            for (A op : ops) trace.emplace_back(i, op);
        };
        const bool dsa = i == 3 || i == 7 || i == 12 || i == 17 || i == 22 ||
                         i == 27 || i == 32 || i == 36;
        const bool dense_block = i < 2 || i >= 38;
        const bool moe = !dense_block && i != 2 && i != 6 && i != 11 && i != 16 &&
                         i != 21 && i != 26 && i != 31 && i != 35;
        if (moe) add({A::Shortcut, A::Router, A::Latent});
        add({A::Norm});
        if (dsa) add({A::Dsa});
        else add({A::GdpInput, A::Gdp});
        add({A::Output, A::WriteMixer});
        if (dense_block) add({A::Ffn, A::DenseUp, A::Activate, A::DenseDown, A::WriteDense});
        if (moe) {
            add({A::Ffn, A::Shared});
            if (scope == Scope::FirstShared) break;
            add({A::Experts, A::Normalize, A::Tail, A::WriteMoe});
        }
    }
    if (scope == Scope::Logits) {
        trace.emplace_back(40, A::Readout);
        trace.emplace_back(40, A::Logits);
    }
    trace.emplace_back(-1, A::Fence);
    return trace;
}

struct Recorder final : RequestSlot {
    const Target& target;
    ForwardShape config;
    Trace seen;
    int start = 0;
    bool admitted = true;
    size_t stop = 0;
    enum Fault { Fail, Cancel, Throw } fault = Fail;
    std::atomic<bool> cancel{false};

    Recorder(const Target& t, ForwardShape s) : target(t), config(s) {}
    ForwardShape shape() const { return config; }
    const auto& blocks() const { return target.blocks; }
    bool accepts() const { return admitted; }
    bool reset() {
        start = 0;
        seen.clear();
        cancel = false;
        return true;
    }
    bool begin(const int*, int rows, int pos) {
        CHECK(pos == start);
        start += rows;
        seen.clear();
        return true;
    }
    bool issue(int i, A action) {
        seen.emplace_back(i, action);
        if (seen.size() != stop) return true;
        if (fault == Throw) throw std::runtime_error("injected leaf failure");
        if (fault == Cancel) cancel = true;
        return fault != Fail;
    }
};

Trace exercise(const Target& t, ForwardShape shape) {
    const auto want = expected(shape.scope);
    CHECK(want.size() == (shape.scope == Scope::Logits ? 468 : 36));
    Recorder device(t, shape);
    ShortForward request(device);
    int input[32] = {0, 1, 262143};
    CHECK(!request.append(input, 9) && request.reset());
    try { ShortForward duplicate(device); CHECK(false); }
    catch (const std::logic_error&) {}
    CHECK(!request.append(input, 8) && !request.append(input, 32));
    device.cancel = true;
    CHECK(!request.append(input, 9, &device.cancel));
    device.cancel = false;
    input[8] = vocabulary;
    CHECK(!request.append(input, 9) && request.ready() && device.seen.empty());
    input[8] = 0;
    CHECK(request.append(input, 9) && device.seen == want && request.position() == 9);
    CHECK(request.append(input, 31) && device.seen == want && request.position() == 40);
    CHECK(!request.append(input, 9) && request.ready() && request.position() == 40);
    CHECK(request.reset() && request.append(input, 9));
    device.config.context = 41;
    CHECK(!request.append(input, 9) && !request.ready() && device.start == 9);
    device.config = shape;
    for (auto fault : {Recorder::Fail, Recorder::Cancel, Recorder::Throw}) {
        device.fault = fault;
        for (size_t step = 1; step <= want.size(); ++step) {
            device.stop = 0;
            CHECK(request.reset() && request.append(input, 9));
            device.stop = step;
            bool ok = false, threw = false;
            try { ok = request.append(input, 11, &device.cancel); }
            catch (const std::runtime_error&) { threw = true; }
            CHECK(!ok && threw == (fault == Recorder::Throw));
            CHECK(!request.ready() && request.position() == 9 && !request.append(input, 9));
            CHECK(device.seen.size() == device.stop &&
                  std::equal(device.seen.begin(), device.seen.end(), want.begin()));
        }
    }
    device.stop = 0;
    CHECK(request.reset() && request.append(input, 12) && device.seen == want);
    return device.seen;
}

// The two files place the same slab bytes in different source ranges.
// A fixed footprint admits exactly IDs 0..2 at all 28 layers in either
// policy. The other seven experts must neither alias a resident nor drop
// a rank at the eight-row native limit or a paged scratch wave boundary.
void check_routes(const ModelPlan& model) {
    constexpr uint32_t bytes = 3342336;
    std::vector<uint32_t> sizes;
    for (const auto& x : model.experts) {
        auto s = slab_info(x);
        CHECK(s && s->bytes == bytes && s->w2off == bytes / 2 && s->flags == 0);
        sizes.push_back(s->bytes);
    }
    auto last = prepare_expert(model.experts.back());
    CHECK(last && last->data.size() == bytes &&
          std::all_of(last->data.begin(), last->data.end(), [](uint8_t b) { return b == 0; }));
    using P = RoutePolicy;
    CHECK(!place_experts({P::Split, 3, 0, 84ULL * bytes - 1}, sizes, {}));
    CHECK(!place_experts({P::Paged, 0, 4, 8ULL * bytes - 1}, sizes, {}));

    constexpr int rank_ids[] = {8, 2, 7, 0, 9, 6, 1, 5, 4, 3};
    constexpr int split_order[] = {2, 0, 1, 8, 7, 9, 6, 5, 4, 3};
    for (bool split : {false, true}) {
        SlotLimits limits = split ? SlotLimits{P::Split, 3, 0, 84ULL * bytes}
                                  : SlotLimits{P::Paged, 0, 4, 88ULL * bytes};
        auto p = place_experts(limits, sizes, model.routing_prior);
        CHECK(p && p->bytes == limits.budget);
        for (int rows : {9, 31}) {
            std::vector<int32_t> ids;
            for (int i = 0; i < rows; ++i)
                ids.insert(ids.end(), std::begin(rank_ids), std::end(rank_ids));
            std::vector<float> weights(ids.size(), 0.1f);
            auto plan = [&](const RouteLayout& m) {
                return plan_routes(m, rows, ids.data(), ids.size(), weights.data(), weights.size());
            };
            for (int layer = 0; layer < 28; ++layer) {
                auto work = plan(p->layers[layer]);
                CHECK(work && work->pairs.size() == ids.size());
                size_t group = 0;
                for (int n = 0; n < 10; ++n) {
                    const int e = split ? split_order[n] : n;
                    const int rank = int(std::find(rank_ids, rank_ids + 10, e) - rank_ids);
                    const int step = split ? 8 : rows;
                    for (int r = 0; r < rows; r += step) {
                        CHECK(group < work->groups.size());
                        const auto& g = work->groups[group++];
                        CHECK(g.expert == e && g.begin == n * rows + r && g.count == std::min(step, rows - r));
                        for (int j = 0; j < g.count; ++j)
                            CHECK(work->pairs[g.begin + j] == (r + j) * 10 + rank);
                        const auto* slot = p->resolve(layer, g.slot);
                        if (e < 3) {
                            CHECK(g.side == RouteSide::Resident && g.wave == -1);
                            CHECK(slot && slot->occupant == layer * 512 + e);
                        } else if (split) {
                            CHECK(g.side == RouteSide::Cpu && g.wave == -1 && g.slot == -1 && !slot);
                        } else {
                            CHECK(g.side == RouteSide::Scratch && g.wave == (e - 3) / 2);
                            CHECK(slot && slot->occupant == -1 && slot->offset == (e - 3) % 4 * bytes);
                        }
                    }
                }
                CHECK(group == work->groups.size());
            }
            auto layout = p->layers[0];
            ids[0] = ids[1];
            CHECK(!plan(layout));
            ids[0] = rank_ids[0];
            weights.back() = std::numeric_limits<float>::infinity();
            CHECK(!plan(layout));
            weights.back() = 0.1f;
            layout.slots[1] = layout.slots[0];
            CHECK(!plan(layout));
            CHECK(!plan_routes(p->layers[0], 8, ids.data(), 80, weights.data(), 80));
        }
    }
}

struct TestPool {
    using Reduction = CpuMxfp4Pool::Reduction;
    int workers = 1;
    Reduction mode = Reduction::Dynamic;
    int calls = 0;
    int num_threads() const { return workers; }
    Reduction reduction() const { return mode; }
};

// One cold rank per row at the last layer. Its nine contributions must
// use a single slab and two groups, including the final one-row tail.
struct ColdRecorder : TestPool {
    void run_groups(const CpuExpertGroup* groups, int count, const float* in, float* out,
                    int rows, int width, int inner, float clamp) {
        ++calls;
        CHECK(count == 2 && rows == 9 && width == 768 && inner == 4096 && clamp == 16.f);
        CHECK(groups[0].count == 8 && groups[1].count == 1);
        CHECK(groups[0].w1_packed == groups[1].w1_packed);
        for (int i = 0; i < rows; ++i) {
            const auto& g = groups[i / 8];
            CHECK(g.fmt == ExpertFmt::MXFP4 && g.token_idx[i % 8] == i);
            CHECK(g.weight[i % 8] == float(i * 10 + 9) / 128.f);
            CHECK(g.w1_packed && g.w1_scale && g.w2_packed && g.w2_scale);
            CHECK(in[i * width] == 1.f && out[i * width] == 0.f);
            out[i * width] = float(i + 1);
        }
    }
};

struct SingleCold : TestPool {
    void run_groups(const CpuExpertGroup* g, int count, const float* in, float* out,
                    int rows, int width, int inner, float clamp) {
        ++calls;
        CHECK(count==3 && rows==1 && width==768 && inner==4096 && clamp==16.f);
        CHECK(in[0]==1.f && in[767]==-2.f && out[767]==0.f);
        for (int i=0;i<3;++i) {
            CHECK(g[i].count==1 && g[i].token_idx[0]==0 && g[i].fmt==ExpertFmt::MXFP4);
            CHECK(g[i].weight[0]==float(2*i+1)/16.f);
            CHECK(g[i].w1_packed && g[i].w1_scale && g[i].w2_packed && g[i].w2_scale);
            if (i) CHECK(g[i].w1_packed!=g[i-1].w1_packed);
        }
        out[767]=3.f;
    }
};

void check_single_split(const Target& t) {
    RouteLayout m{RoutePolicy::Split,7,0,{}};
    m.slots.fill(-1);
    for (int i=0;i<7;++i) m.slots[i] = 6-i;
    std::vector<int32_t> ids{5,8,6,7,3,9,0,4,2,1};
    std::vector<float> weights;
    for (int r=0;r<10;++r) weights.push_back(float(r)/16.f);
    CHECK(!ExpertWork::make(m,27,1,ids,weights));
    auto work = ExpertWork::make(m,27,1,ids,weights,true);
    CHECK(work && work->plan().groups.size()==10 && work->rows()==1);
    const std::vector<int32_t> ranks{0,2,4,6,7,8,9,1,3,5};
    CHECK(work->plan().pairs==ranks);
    for (int k=0;k<10;++k) {
        const auto& g=work->plan().groups[k];
        CHECK(g.count==1 && g.begin==k && g.wave==-1 && g.expert==ids[ranks[k]]);
        CHECK(g.side==(k<7 ? RouteSide::Resident : RouteSide::Cpu));
        CHECK(g.slot==m.slots[g.expert]);
    }
    m.policy=RoutePolicy::Paged;
    m.scratch=2;
    CHECK(!ExpertWork::make(m,27,1,ids,weights,true));
    std::fill(ids.begin(),ids.end(),-1);
    std::fill(weights.begin(),weights.end(),0.f);
    SingleCold pool;
    std::vector<uint16_t> z(latent,0x3f80);
    z.back()=0xc000;
    auto partial=run_cold(pool,*t.weights,*work,z);
    CHECK(partial && pool.calls==1 && partial->tasks==3 && partial->groups==3);
    CHECK(partial->bytes==3*3342336 && partial->sum.back()==3.f);
    for (int n : {7, 8}) {
        SingleCold team;
        team.workers = n;
        CHECK(!run_cold(team,*t.weights,*work,z) && team.calls==0);
        team.mode = TestPool::Reduction::Ordered;
        const auto ordered = run_cold(team,*t.weights,*work,z);
        CHECK(ordered && team.calls==1);
        CHECK(ordered->tasks==3 && ordered->groups==3 && ordered->bytes==partial->bytes);
        CHECK(ordered->sum==partial->sum && ordered->input==partial->input);
    }
}

void check_staging(const Target& t) {
    const auto& parts = std::get<Gdp>(t.blocks.front().mixer).in;
    auto rows = prepare_matrix(parts.data(), parts.size(), 18528, 3072);
    CHECK(rows && rows->bits.size() == 18528 * 3072 && rows->packed.empty());
    CHECK(!prepare_matrix(parts.data(), parts.size() - 1, 18528, 3072));
    auto norm = prepare_vector<uint16_t>(t.norm, 3072);
    CHECK(norm && norm->size() == 3072 && !prepare_vector<uint16_t>(t.norm, 3071));

    RouteLayout m{RoutePolicy::Split, 9, 0, {}};
    m.slots.fill(-1);
    for (int i = 0; i < 9; ++i) m.slots[i] = i;
    std::vector<int32_t> ids;
    std::vector<float> weights;
    for (int j = 0; j < 90; ++j) {
        ids.push_back(j % 10);
        weights.push_back(float(j) / 128.f);
    }
    auto split = ExpertWork::make(m, 27, 9, ids, weights);
    auto hot = m;
    hot.resident = 10;
    hot.slots[9] = 9;
    auto resident = ExpertWork::make(hot, 27, 9, ids, weights);
    m.policy = RoutePolicy::Paged;
    m.scratch = 2;
    auto paged = ExpertWork::make(m, 27, 9, ids, weights);
    CHECK(split && paged && resident);
    ids.assign(90, 0);
    weights.assign(90, 0.f);
    ColdRecorder pool;
    std::vector<uint16_t> z(9 * 768, 0x3f80);
    CHECK(!run_cold(pool, *t.weights, *paged, z) && pool.calls == 0);
    auto result = run_cold(pool, *t.weights, *split, z);
    CHECK(result && pool.calls == 1 && result->tasks == 9 && result->bytes == 3342336);
    CHECK(result->sum.size() == z.size() && result->sum[8 * 768] == 9.f);
    for (int n : {-1,0,2,6,7,8,9,24}) {
        ColdRecorder team;
        team.workers = n;
        CHECK(!run_cold(team,*t.weights,*split,z) && team.calls==0);
        team.mode = TestPool::Reduction::Ordered;
        CHECK(!run_cold(team,*t.weights,*paged,z) && team.calls==0);
        auto ordered = run_cold(team,*t.weights,*split,z);
        if (n!=7 && n!=8) {
            CHECK(!ordered && team.calls==0);
            continue;
        }
        CHECK(ordered && team.calls==1);
        CHECK(ordered->tasks==9 && ordered->groups==2 && ordered->bytes==result->bytes);
        CHECK(ordered->sum==result->sum && ordered->input==result->input);
        auto idle = run_cold(team,*t.weights,*resident,z);
        CHECK(idle && team.calls==1 && !idle->bytes && !idle->groups && !idle->tasks);
        CHECK(idle->sum==std::vector<float>(z.size()) && idle->input==result->input);
    }
}

Trace continuation(const Target& t, Recurrence math) {
    const auto want = expected(Scope::Logits);
    int input[11]{};
    ForwardShape s{89,13,math,Scope::Logits};
    Recorder disabled(t,s);
    ShortForward off(disabled);
    CHECK(off.reset() && off.append(input,11) && !off.append(input,1) && off.ready());
    s.single = true;
    Recorder d(t,s);
    ShortForward r(d);
    CHECK(r.reset() && !r.append(input,1) && r.position()==0 && d.seen.empty());
    CHECK(r.append(input,11));
    CHECK(!r.append(input,2) && !r.append(input,8) && r.position()==11);
    for (int pos : {12,13})
        CHECK(r.append(input,1) && d.seen==want && r.position()==pos);
    CHECK(!r.append(input,1) && r.ready() && r.position()==13);
    for (size_t step=1; step<=want.size(); ++step) {
        d.stop = 0;
        CHECK(r.reset() && r.append(input,9));
        d.stop = step;
        d.fault = Recorder::Cancel;
        CHECK(!r.append(input,1,&d.cancel) && d.seen.size()==step && !r.ready());
        CHECK(r.position()==9 && !r.append(input,1));
    }
    d.stop = 0;
    CHECK(r.reset() && r.append(input,11));
    d.config.single = false;
    CHECK(!r.append(input,1) && !r.ready() && d.start==11);
    d.config = s;
    CHECK(r.reset() && r.append(input,11) && r.append(input,1) && d.seen==want);
    s.scope = Scope::FirstShared;
    Recorder partial(t,s);
    ShortForward early(partial);
    CHECK(!early.reset());
    return d.seen;
}

Trace chunked(const Target& t, Recurrence math) {
    const auto projected = expected(Scope::Logits);
    auto trunk = projected;
    trunk.erase(trunk.end() - 3, trunk.end() - 1);
    CHECK(trunk.size() == 466 && trunk.back().second == A::Fence);
    int input[32]{};
    Recorder d(t, {89, 41, math, Scope::Logits, true});
    ShortForward r(d);
    CHECK(!r.append_prefix(input, 31) && r.reset());
    CHECK(!r.append_prefix(nullptr, 9) && !r.append_prefix(input, 8) &&
          !r.append_prefix(input, 32) && !r.append_prefix(input, 1));
    input[30] = vocabulary;
    CHECK(!r.append_prefix(input, 31) && d.seen.empty());
    input[30] = 0;
    CHECK(r.append_prefix(input, 31) && d.seen == trunk && r.position() == 31);
    CHECK(!r.append(input, 1) && !r.append_prefix(input, 9) && r.ready() &&
          d.start == 31 && !r.append(input, 1));
    CHECK(r.append(input, 9) && d.seen == projected && r.position() == 40);
    CHECK(r.append(input, 1) && d.seen == projected && r.position() == 41);
    CHECK(r.reset() && r.append_prefix(input, 9) && r.append_prefix(input, 9));
    CHECK(!r.append_prefix(input, 15) && r.append_prefix(input, 14));
    CHECK(r.position() == 32 && d.seen == trunk && r.append(input, 9));
    CHECK(d.seen == projected && r.position() == 41);
    CHECK(r.reset() && r.append_prefix(input, 9) && r.reset());
    CHECK(r.append(input, 11) && r.append(input, 1) && d.seen == projected);
    d.cancel = true;
    CHECK(!r.append_prefix(input, 9, &d.cancel) && r.ready() && r.position() == 12);
    d.cancel = false;
    CHECK(r.append(input, 1) && d.seen == projected);

    for (auto fault : {Recorder::Fail, Recorder::Cancel, Recorder::Throw}) {
        d.fault = fault;
        for (size_t step = 1; step <= trunk.size(); ++step) {
            d.stop = 0;
            CHECK(r.reset() && r.append(input, 12));
            d.stop = step;
            bool ok = false, threw = false;
            try { ok = r.append_prefix(input, 9, &d.cancel); }
            catch (const std::runtime_error&) { threw = true; }
            CHECK(!ok && threw == (fault == Recorder::Throw));
            CHECK(!r.ready() && r.position() == 12 && !r.append_prefix(input, 9) &&
                  !r.append(input, 9) && !r.append(input, 1));
            CHECK(d.seen.size() == step && std::equal(d.seen.begin(), d.seen.end(), trunk.begin()));
        }
    }
    d.stop = 0;
    CHECK(r.reset() && r.append_prefix(input, 31) && r.append(input, 9));
    Recorder partial(t, {89, 41, math, Scope::FirstShared});
    ShortForward p(partial);
    CHECK(p.reset() && !p.append_prefix(input, 9) && p.ready() && partial.seen.empty());
    Recorder prefill(t, {89, 18, math, Scope::Logits});
    ShortForward q(prefill);
    CHECK(q.reset() && q.append_prefix(input, 9) && prefill.seen == trunk);
    CHECK(q.append(input, 9) && prefill.seen == projected);

    for (auto scope : {Scope::FirstShared, Scope::Logits}) {
        Recorder limited(t, {89, 2048, math, scope});
        CHECK(ShortForward(limited).reset());
        limited.config.context = 2049;
        CHECK(!ShortForward(limited).reset());  // no single-row support
    }

    // Recorder keeps only the current frame. Cancel the crossing at its
    // fence: no position advance, no continuation until a fresh reset.
    Recorder wide(t, {89, 32769, math, Scope::Logits, true});
    ShortForward tail(wide);
    wide.admitted = false;
    CHECK(!tail.reset());
    wide.admitted = true;
    CHECK(tail.reset());
    for (int i = 0; i < 1056; ++i) CHECK(tail.append_prefix(input, 31) && wide.seen == trunk);
    CHECK(tail.position() == 32736 && !tail.append_prefix(input, 25) && tail.ready());
    CHECK(tail.append_prefix(input, 24) && !tail.append(input, 1));
    wide.stop = projected.size();
    wide.fault = Recorder::Cancel;
    CHECK(!tail.append(input, 9, &wide.cancel) && wide.cancel && wide.seen == projected);
    CHECK(tail.position() == 32760 && !tail.ready() && !tail.append(input, 9));
    wide.stop = 0;
    CHECK(tail.reset() && tail.position() == 0 && tail.append(input, 9) && tail.append(input, 1));
    wide.admitted = false;
    CHECK(!tail.append(input, 1) && !tail.ready() && wide.start == 10);
    return d.seen;
}

// Synthetic scores and residency. Drive the actual request, scheduler,
// reset and target sampler with both operand layouts.
struct ScoringBackend final : RequestSlot {
    const Target& target;
    ForwardShape config;
    std::vector<int> inputs, widths;
    enum Fault { None, Abort, Fail, FailStop, ThrowStop, NoScores, Partial, Infinite, Nan, Stale,
                 MissingRoute, ExtraHit } fault = None;
    int resets = 0, fences = 0, heads = 0, reads = 0, eos_at = 3;
    std::pair<std::uint64_t, std::uint64_t> counts{1ULL << 33, 1ULL << 35};
    std::atomic<bool> stop{false};
    bool projected = false, distinct_scores = false, frame_scores = false;

    ScoringBackend(const Target& t, Recurrence math) : target(t), config{89,2048,math,Scope::Logits,true} {}
    ForwardShape shape() const { return config; }
    auto expert_counts() const { return counts; }
    void lose_state() { invalidate(); }
    const auto& blocks() const { return target.blocks; }
    bool accepts() const { return true; }
    bool reset() {
        ++resets;
        inputs.clear(); widths.clear();
        fences = heads = reads = 0;
        projected = false;
        return true;
    }
    bool begin(const int* ids, int n, int pos) {
        CHECK(!committed() && pos == int(inputs.size()));
        widths.push_back(n);
        inputs.insert(inputs.end(),ids,ids+n);
        projected = false;
        return true;
    }
    bool issue(int, A op) {
        CHECK(!committed());
        if (op == A::Readout) ++reads;
        if (op == A::Logits) { ++heads; projected = true; }
        if (op == A::Experts) {
            counts.first += widths.back() == 1 ? 1 : 3 * widths.back();
            counts.second += 10 * widths.back();
        }
        if (op == A::Fence) {
            ++fences;
            if (fault == MissingRoute) --counts.second;
            if (fault == ExtraHit) counts.first += 280 * widths.back();
            if (fault == FailStop) { stop = true; return false; }
            if (fault == ThrowStop && heads == 2) {
                stop = true;
                throw std::invalid_argument("injected backend error");
            }
        }
        if (op == A::Gdp && fault == Abort) stop = true;
        return op != A::Fence || fault != Fail;
    }
    std::vector<float> logits() const {
        if (!committed() || (!projected && fault != Stale) || fault == NoScores) return {};
        std::vector<float> scores(vocabulary,-1.f);
        // Untie a non-EOS prediction from the emitted count, and check
        // the sampler chooses the first ID on an exact tie.
        scores[heads == eos_at ? 2 : heads == 1 ? 71 : 5] = scores[99] = 1.f;
        if (frame_scores) {
            // Readout does not change the trunk. Its result depends on both
            // the IDs and their grouping, not the number of prior readouts.
            std::uint32_t key = 1;
            for (int id : inputs) key = key * 33 + id;
            for (int n : widths) key = key * 33 + n;
            const int best = 3 + int(key % (vocabulary - 4));
            std::fill(scores.begin(), scores.end(), -1.f);
            scores[best] = 1.f;
            scores[best + 1] = .875f;
        }
        if (distinct_scores) {
            // At T=.25 the default min_p keeps exactly these three ranks.
            scores[99] = .875f;
            scores[vocabulary - 1] = .75f;
        }
        if (fault == Partial) scores.pop_back();
        if (fault == Infinite) scores[24] = -std::numeric_limits<float>::infinity();
        if (fault == Nan) scores.back() = std::numeric_limits<float>::quiet_NaN();
        return scores;
    }
};

void check_guarded(const Target& t, Recurrence math) {
    using B = ScoringBackend;
    std::vector<int> prompt(31, 55);
    prompt[30] = vocabulary-1;
    const std::string ready = "LOADED\n", warm = ready + "WARM 10 20 4 31\n";
    const auto check = [&](std::string commands, B::Fault fault, int resets,
                           const std::string& wire, bool allowed) {
        B device(t,math);
        device.fault = fault;
        std::istringstream in(commands);
        std::ostringstream out;
        int clocks = 0;
        auto now = [&] {
            CHECK(device.resets == clocks*4 && out.str() == ready);
            return ++clocks*10LL;
        };
        bool passed = false;
        try {
            guarded_warmup(device,prompt,in,out,now);
            passed = true;
        } catch (const std::runtime_error&) {}
        CHECK(passed == allowed && out.str() == wire && device.resets == resets);
        if (resets == 4) {
            CHECK(device.inputs == prompt && device.widths == std::vector<int>{31});
            CHECK(clocks == 2 && device.heads == 1 && device.fences == 1);
        }
        if (!passed) return;
        CHECK(in.peek() == 'B');  // leave the drain handshake untouched
        int frames = 0;
        const auto result = run_short(device,std::vector<int>(9,5),2,
            [&](int pos,int n,const auto& scores,int id) {
                CHECK(device.resets == 5 && out.str() == warm);
                CHECK(pos == (frames ? 9 : 0) && n == (frames ? 1 : 9));
                CHECK(scores.size() == vocabulary && id == (frames ? 5 : 71));
                return ++frames <= 2;
            });
        CHECK(frames == 2 && result.processed == 10 && result.tokens == std::vector<int>({71,5}));
    };
    check("",B::None,0,ready,false);
    check("START\r\n",B::None,0,ready,false);
    check("START\nGO\n",B::Fail,1,ready,false);
    check("START\nGO\n",B::Partial,1,ready,false);
    check("START\nG",B::None,4,warm,false);
    check("START\nGO \n",B::None,4,warm,false);
    check("START\nGO\nBYE\n",B::None,4,warm,true);
    for (int n : {30,31,32}) {
        B device(t,math);
        std::istringstream in("START\nGO\n");
        std::ostringstream out;
        bool failed = false;
        try {
            guarded_warmup(device,std::vector<int>(n,1),in,out,[] { return 10LL; });
        } catch (const std::exception&) { failed = true; }
        CHECK(failed && device.resets == (n==31 ? 4 : 0));
        CHECK(out.str() == (n==31 ? ready : ""));
    }
}

void check_greedy() {
    const std::string csv = "1,2,3,4,5,6,7,8,9";
    const auto request = parse_greedy("GEN 2 min_p=0.005 seed=42 1,2,3,4,5,6,7,8,9", 10);
    CHECK(request.generate == 2 && request.prompt == std::vector<int>({1,2,3,4,5,6,7,8,9}));
    const auto one = parse_greedy("GEN 1 temperature=0 top_p=0.95 min_p=0 top_k=40 "
                                  "seed=18446744073709551615 0,2,3,4,5,6,7,8,262143", 9);
    CHECK(one.generate == 1 && one.prompt == std::vector<int>({0,2,3,4,5,6,7,8,262143}));
    const auto prefill = parse_greedy("GEN 0 prefill=1 temp=0.0 top_k=0 " + csv, 9);
    CHECK(prefill.generate == 0 && prefill.prompt == request.prompt);
    CHECK(parse_greedy("GEN 0 " + csv, 9).generate == 0);
    CHECK(parse_greedy("GEN 2040 temp=0 " + csv, 2048).generate == 2040);

    const auto reject = [](const std::string& line, const char* reason, int context = 2048,
                           bool allow_sampling = false) {
        try { (void)parse_greedy(line, context, allow_sampling); CHECK(false); }
        catch (const std::invalid_argument& e) { CHECK(std::string(e.what()) == reason); }
    };
    reject("GEN 1 " + csv, "invalid_context", 8);
    reject("GEN 1 " + csv, "invalid_context", 1048577);
    reject("GEN 1 " + csv, "invalid_context", std::numeric_limits<int>::max());
    reject("GEN 2 " + csv, "output_exceeds_ctx", 9);
    reject("GEN 2041 " + csv, "output_exceeds_ctx");
    reject("GEN 2147483647 " + csv, "output_exceeds_ctx");
    for (int context : {9, 2047, 2048, 2049, 32767, 32768, 32769, 1048576}) {
        const size_t limit = std::max(16384, 7 * context + 2048);
        std::string line = "GEN 1 262143";
        line.reserve(limit + 1);
        for (int i = 1; i < context; ++i) line += ",262143";
        try {
            const auto full = parse_greedy(line, context);
            CHECK(full.generate == 1 && full.prompt == std::vector<int>(context, 262143));
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "valid GEN at context %d rejected: %s\n", context, e.what());
            CHECK(false);
        }
        line[4] = '2';
        reject(line, "output_exceeds_ctx", context);
        line[4] = '0';
        reject(line + ",0", "prompt_exceeds_ctx", context);

        // The pipe strips CRLF. Pad the decimal count without changing
        // the request, so only the byte limit can reject the extra zero.
        line.insert(4, limit - line.size(), '0');
        CHECK(parse_greedy(line, context).prompt.size() == size_t(context));
        line.insert(4, 1, '0');
        reject(line, "invalid_command", context);
    }
    CHECK(parse_greedy("GEN 1048568 " + csv, 1048576).generate == 1048568);
    reject("GEN 1048569 " + csv, "output_exceeds_ctx", 1048576);

    reject("GENX 1 " + csv, "invalid_command");
    for (const char* count : {"-1", "1.0", "2x", "2147483648", "18446744073709551616"})
        reject(std::string("GEN ") + count + " " + csv, "invalid_max_new");
    for (const char* value : {"", "1", "-0.1", "1e-45", "1e-999", "nan", "inf", "0x0", "0junk"})
        reject(std::string("GEN 1 temperature=") + value + " " + csv, "invalid_temperature");
    reject("GEN 0 temp=0.5 " + csv, "invalid_temperature");
    for (const char* option : {"temp=0 temperature=0", "seed=1 seed=1", "min_p=0 min_p=1",
                               "top_k=0 top_k=1", "top_p=1 top_p=1", "prefill=1 prefill=1"})
        reject(std::string("GEN 0 ") + option + " " + csv, "duplicate_option");
    for (const char* option : {"min_p=-1", "min_p=nan", "top_p=1.1", "top_p=0.2x", "top_k=-1",
                               "top_k=2147483648", "seed=-1", "seed=18446744073709551616",
                               "seed==1", "seed=", "prefill=1", "prefill=2"})
        reject(std::string("GEN 1 ") + option + " " + csv, "invalid_option");
    for (const char* option : {"image=path", "hold=2,3", "prediction=1,2", "unknown=0"})
        reject(std::string("GEN 1 ") + option + " " + csv, "unsupported_option");
    reject("GEN 1", "invalid_prompt");
    reject("GEN 1 1,2,3,4,5,6,7,8", "invalid_prompt");
    reject("GEN 1 ," + csv, "invalid_prompt");
    for (const char* suffix : {",", ",,0", ",-1", ",+1", ",262144", ",4294967296", ",1x", "\r", "\n", " seed=1"})
        reject("GEN 1 " + csv + suffix, "invalid_prompt");
    reject("GEN 1 " + csv + '\0' + ",0", "invalid_prompt");
    reject("GEN 1 " + csv + " " + csv, "invalid_prompt");

    const auto defaults = parse_greedy("GEN 1 " + csv, 9, true);
    CHECK(defaults.sampling.temp == 0.f && defaults.sampling.top_p == 1.f &&
          defaults.sampling.min_p == .005f && defaults.sampling.top_k == 0 && !defaults.seed);
    const auto zero = parse_greedy("GEN 1 temperature=2.5e-1 top_p=0 min_p=1 top_k=0 seed=0 " + csv, 9, true);
    CHECK(zero.sampling.temp == .25f && zero.sampling.top_p == 0.f &&
          zero.sampling.min_p == 1.f && zero.sampling.top_k == 0 && zero.seed == 0);
    const auto high = parse_greedy("GEN 1 temp=.5 top_p=1 min_p=0 top_k=262144 "
                                   "seed=18446744073709551615 " + csv, 9, true);
    CHECK(high.sampling.temp == .5f && high.sampling.top_p == 1.f && high.sampling.min_p == 0.f &&
          high.sampling.top_k == vocabulary && high.seed == UINT64_MAX);
    CHECK(!parse_greedy("GEN 1 temp=1 " + csv, 9, true).seed);
    CHECK(parse_greedy("GEN 1 temp=0e-9 " + csv, 9).sampling.temp == 0.f);
    reject("GEN 2 temp=1 " + csv, "output_exceeds_ctx", 9, true);
    for (const char* value : {"", "-1", "+1", "nan", "inf", "1e39", "1e-39", "1e-45", "1e-999", ".5x"}) {
        reject(std::string("GEN 1 temp=") + value + " " + csv, "invalid_temperature", 9, true);
        for (const char* key : {"top_p=", "min_p="})
            reject(std::string("GEN 1 temp=.5 ") + key + value + " " + csv, "invalid_option", 9, true);
    }
    for (const char* option : {"temp=.5 temperature=0", "temperature=0 temp=.5", "seed=0 seed=1",
                               "min_p=0 min_p=.5", "top_p=1 top_p=1", "top_k=1 top_k=2"})
        reject(std::string("GEN 1 ") + option + " " + csv, "duplicate_option", 9, true);
    for (const char* option : {"top_p=1.01", "min_p=1.01", "top_k=-1", "top_k=1.5", "top_k=262145",
                               "top_k=2147483648", "seed=-1", "seed=18446744073709551616", "prefill=1"})
        reject(std::string("GEN 1 temp=1 ") + option + " " + csv, "invalid_option", 9, true);
    reject("GEN 1 temp=1 predict=2,3 " + csv, "unsupported_option", 9, true);
}

void check_serve(const Target& t, Recurrence math) {
    using B = ScoringBackend;
    B d(t, math);
    d.config.context = 43;
    // Storage includes four extra dense FFN IDs. INFO counts the 32 GDP
    // and eight DSA blocks actually visited by the shared forward pass.
    for (bool split : {false, true}) {
        std::ostringstream ready;
        serve_ready(d, split, {3528, split ? 0 : 128}, 18000000000ULL, ready);
        CHECK(ready.str() ==
              std::string("INFO engine=strata-nano-shared-0 arch=nemochonk backend=cuda gpus=1 blocks=40"
                          " vocab=262144 chunk=31 vram_experts=3528/14336 expert_slots=3528 experts=14336"
                          " scratch_slots=") + (split ? "0" : "128") +
              " arena_bytes=18000000000 placement=" + (split ? "split" : "paged") +
              " mtp=0 images=0 prefix_cache=0 conversation_cache_mib=0\nREADY 43 stop\n");
    }
    // Each flush must publish exactly one complete line. Strip only the
    // variable clock fields before comparing the literal protocol.
    struct Wire : std::stringbuf {
        B& device;
        std::string& reply;
        int cancel, fail, lines = 0;
        double last_pp = 0;
        Wire(B& d, std::string& r, int c, int f) : device(d), reply(r), cancel(c), fail(f) {}
        int sync() override {
            auto s = str();
            str("");
            CHECK(!s.empty() && s.find('\n') == s.size() - 1);
            if (++lines == cancel) device.stop = true;
            if (lines == fail) return -1;
            if (s.starts_with("PP ") || s.starts_with("DONE ")) {
                std::istringstream row(s);
                std::string tag, n, total, tail;
                double ms, rate_or_tg;
                CHECK(row >> tag >> n >> total >> ms >> rate_or_tg);
                CHECK(std::isfinite(ms) && ms >= last_pp && std::isfinite(rate_or_tg) && rate_or_tg >= 0);
                if (tag == "PP") {
                    CHECK(ms == 0 || rate_or_tg > 0);
                    last_pp = ms;
                } else if (n == "0") CHECK(rate_or_tg == 0);
                std::getline(row, tail);
                s = tag + " " + n + " " + total + tail + "\n";
            }
            reply += s;
            return 0;
        }
    };
    std::string reply;
    const auto ask = [&](const std::string& line, int cancel = 0, int fail = 0, bool allow_sampling = false) {
        reply.clear();
        Wire wire(d, reply, cancel, fail);
        std::ostream out(&wire);
        if (allow_sampling) serve_greedy(d, line, d.stop, out, true);
        else serve_greedy(d, line, d.stop, out);
        CHECK(wire.str().empty() && d.logits().empty());
        return reply;
    };
    const std::string a = "GEN 4 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,"
                          "21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40";
    const std::string b = "GEN 2 temp=0 9,8,7,6,5,4,3,2,1";
    const std::string eos = "PP 31 40\nPP 40 40\nT 71\nT 5\nT 2\nDONE 3 40 stop 0 0 0 3416 11760\n";
    CHECK(ask("GEN 1 temp=0.5 1,2,3,4,5,6,7,8,9") == "ERR invalid_temperature\n");
    CHECK(ask("GEN 36 1,2,3,4,5,6,7,8,9") == "ERR output_exceeds_ctx\n");
    d.stop = true;
    CHECK(ask(b) == "DONE 0 9 stopped 0 0 0 0 0\n" && d.resets == 0);
    d.stop = false;
    CHECK(ask(a) == eos && d.widths == std::vector<int>({31,9,1,1}));
    CHECK(ask(b) == "PP 9 9\nT 71\nT 5\nDONE 2 9 length 0 0 0 784 2800\n");
    CHECK(d.inputs == std::vector<int>({9,8,7,6,5,4,3,2,1,71}));
    CHECK(ask(a) == eos && d.resets == 3);
    CHECK(ask("GEN 0 prefill=1 1,2,3,4,5,6,7,8,9") == "PP 9 9\nDONE 0 9 length 0 0 0 756 2520\n");

    CHECK(ask(a, 1) == "PP 31 40\nDONE 0 40 stopped 0 0 0 2604 8680\n" && d.fences == 1);
    d.stop = false;
    d.fault = B::Abort;
    CHECK(ask(b) == "PP 9 9\nDONE 0 9 stopped 0 0 0 756 2520\n");
    d.stop = false;
    d.fault = B::None;
    CHECK(ask(b, 2) == "PP 9 9\nT 71\nDONE 1 9 stopped 0 0 0 756 2520\n" && d.fences == 1);
    d.stop = false;
    try { ask(b, 2, 2); CHECK(false); }
    catch (const std::ios_base::failure&) {}
    CHECK(reply == "PP 9 9\n" && d.fences == 1 && d.stop);
    for (auto fault : {B::Fail, B::FailStop, B::Partial, B::MissingRoute, B::ExtraHit}) {
        d.stop = false;
        d.fault = fault;
        try { ask(b); CHECK(false); }
        catch (const std::runtime_error&) {}
        CHECK(reply.empty() && d.fences == 1);
    }
    d.fault = B::ThrowStop;
    try { ask(b); CHECK(false); }
    catch (const std::invalid_argument& e) { CHECK(std::string(e.what()) == "injected backend error"); }
    CHECK(reply == "PP 9 9\nT 71\n" && d.stop);

    d.stop = false;
    d.fault = B::None;
    d.distinct_scores = true;
    const std::string csv = a.substr(6);
    const std::string pp = "PP 31 40\nPP 40 40\n";
    std::vector<int> prompt;
    for (int i = 1; i <= 40; ++i) prompt.push_back(i);
    CHECK(ask("GEN 4 temp=0 seed=0 " + csv, 0, 0, true) == eos);
    CHECK(ask("GEN 4 temp=.25 top_k=1 " + csv, 0, 0, true) == eos);
    CHECK(d.widths == std::vector<int>({31,9,1,1}) && d.inputs.back() == 5);
    CHECK(ask("GEN 0 prefill=1 temp=.25 " + csv, 0, 0, true) ==
          pp + "DONE 0 40 length 0 0 0 3360 11200\n");
    CHECK(d.heads == 1 && d.inputs == prompt);

    const int before = d.resets;
    for (const auto sp : {NcSamplingParams{std::numeric_limits<float>::quiet_NaN()},
                          NcSamplingParams{-.5f}, NcSamplingParams{.25f, 1.1f},
                          NcSamplingParams{.25f, 1.f, -.1f}, NcSamplingParams{.25f, 1.f, 0.f, vocabulary + 1}}) {
        try {
            run_short(d, prompt, 4, [](int, int, const auto&, int) { return true; }, &d.stop, sp, 0);
            CHECK(false);
        } catch (const std::invalid_argument&) {}
        CHECK(d.resets == before);
    }

    // A prefix and four predictions exactly fill 43 rows. Compare each
    // sink event to the production sampler with an independent RNG, then
    // replay through the wire parser on the same backend.
    d.eos_at = 0;
    const auto sampled = [&](const std::string& options, NcSamplingParams sp, int support,
                             std::uint64_t seed = 0) {
        std::mt19937_64 oracle(seed);
        std::vector<int> tokens;
        std::string wire = pp;
        const auto sink = [&](int pos, int n, const auto& scores, int id) {
            if (pos == 0) {
                CHECK(n == 31 && scores.empty() && id == -1);
                return true;
            }
            CHECK(pos + n == 40 + int(tokens.size()) && n == (tokens.empty() ? 9 : 1));
            CHECK(scores.size() == vocabulary);
            CHECK(id == nc_sample_logits(scores.data(), vocabulary, sp, oracle));
            CHECK(id == nc_argmax_logits(scores.data(), vocabulary) ||
                  (support >= 2 && id == 99) || (support == 3 && id == vocabulary - 1));
            tokens.push_back(id);
            wire += "T " + std::to_string(id) + "\n";
            return true;
        };
        const auto result = run_short(d, prompt, 4, sink, &d.stop, sp, seed);
        CHECK(tokens.size() == 4 && result.tokens == tokens && !result.eos && result.processed == 43);
        // Seed zero must hit the lowest retained rank, not just argmax.
        const int last_rank = support == 2 ? 99 : vocabulary - 1;
        if (!seed) CHECK(std::find(tokens.begin(), tokens.end(), last_rank) != tokens.end());
        auto fed = prompt;
        fed.insert(fed.end(), tokens.begin(), tokens.end() - 1);
        CHECK(d.inputs == fed && d.widths == std::vector<int>({31,9,1,1,1}));
        const auto line = "GEN 4 " + options + " seed=" + std::to_string(seed) + " " + csv;
        CHECK(ask(line, 0, 0, true) == wire + "DONE 4 40 length 0 0 0 3444 12040\n");
        CHECK(d.inputs == fed && d.widths == std::vector<int>({31,9,1,1,1}));
        return tokens;
    };
    const auto first = sampled("temp=.25", {.25f}, 3);
    sampled("temperature=.25 top_k=2", {.25f, 1.f, .005f, 2}, 2);
    sampled("temp=.25 min_p=.5 top_k=0", {.25f, 1.f, .5f, 0}, 2);
    sampled("temp=.25 top_p=.75", {.25f, .75f}, 2);
    sampled("temp=.25 top_k=262144", {.25f, 1.f, .005f, vocabulary}, 3, UINT64_MAX);

    const auto cmd = "GEN 4 temp=.25 seed=0 " + csv;
    const auto first_line = pp + "T " + std::to_string(first[0]) + "\n";
    CHECK(ask(cmd, 2, 0, true) == pp + "DONE 0 40 stopped 0 0 0 3360 11200\n");
    d.stop = false;
    CHECK(ask(cmd, 3, 0, true) == first_line + "DONE 1 40 stopped 0 0 0 3360 11200\n");
    CHECK(d.inputs == prompt);
    d.stop = false;
    try { ask(cmd, 0, 4, true); CHECK(false); }
    catch (const std::ios_base::failure&) {}
    CHECK(reply == first_line && d.inputs.size() == 41 && d.inputs.back() == first[0]);
    for (auto fault : {B::Infinite, B::Nan}) {
        d.fault = fault;
        try { ask(cmd, 0, 0, true); CHECK(false); }
        catch (const std::runtime_error&) {}
        CHECK(reply == "PP 31 40\n" && d.heads == 1);
    }
    d.fault = B::None;
    d.eos_at = 2;  // The second draw skips the greedy EOS; continue with the sampled ID.
    CHECK(sampled("temp=.25", {.25f}, 3) == first);
}

void check_request(const Target& t, Recurrence math) {
    using B = ScoringBackend;
    B d(t,math);
    auto prompt=[](int n) {
        std::vector<int> ids(n);
        for (int i=0; i<n; ++i) ids[i]=(37*i+29)%vocabulary;
        if (n) ids.back()=vocabulary-1;
        return ids;
    };
    auto success=[&](int n, int count, std::vector<int> chunks, std::vector<int> tokens, bool eos) {
        auto ids=prompt(n), expected=ids;
        const int projections=std::max(1,int(tokens.size()));
        if (!tokens.empty()) expected.insert(expected.end(),tokens.begin(),tokens.end()-1);
        const int prefixes=int(chunks.size())-1;
        chunks.insert(chunks.end(),projections-1,1);
        int frame=0, position=0, before=d.resets;
        const auto lookups = d.counts.second;
        auto collect=[&](int start,int rows,const std::vector<float>& logits,int id) {
            CHECK(start==position && rows==chunks.at(frame) && !d.stop);
            CHECK(int(logits.size())==(frame<prefixes ? 0 : vocabulary));
            CHECK(id==(frame<prefixes || !count ? -1 : tokens.at(frame-prefixes)));
            if (id>=0) CHECK(logits[id]==1.f);
            ++frame;
            position+=rows;
            return true;
        };
        const auto r=run_short(d,ids,count,collect,&d.stop);
        CHECK(r.tokens==tokens && r.processed==int(expected.size()) && r.eos==eos);
        CHECK(frame==int(chunks.size()) && position==r.processed && d.resets==before+1);
        CHECK(d.widths==chunks && d.inputs==expected && ids==prompt(n));
        CHECK(d.fences==frame && d.reads==projections && d.heads==projections);
        CHECK(d.counts.second - lookups == std::uint64_t(r.processed) * 28 * 10);
        CHECK(d.logits().empty());  // borrowing request ended
    };
    success(9,0,{9},{},false);
    success(31,1,{31},{71},false);
    success(32,2,{23,9},{71,5},false);
    success(39,3,{30,9},{71,5,2},true);
    success(40,8,{31,9},{71,5,2},true);
    success(62,1,{31,31},{71},false);
    success(63,2,{31,23,9},{71,5},false);
    d.eos_at=1;
    success(13,4,{13},{2},true);
    d.eos_at=3;
    d.config.context=41;
    success(40,2,{31,9},{71,5},false);
    enum Sink { Accept, Stop, Throw, Cancel };
    auto bad=[&](std::vector<int> ids,int count,bool before_reset,Sink how=Accept) {
        int resets=d.resets, events=0;
        auto sink=[&](int,int,const std::vector<float>&,int) {
            ++events;
            if (how==Throw) throw std::runtime_error("broken sink");
            if (how==Cancel) d.stop=true;
            return how!=Stop;
        };
        bool refused=false;
        try { (void) run_short(d,ids,count,sink,&d.stop); }
        catch (const std::runtime_error&) { refused=true; }
        catch (const std::invalid_argument&) { refused=true; }
        CHECK(refused && d.logits().empty() && d.resets==resets+!before_reset);
        CHECK(events==(how==Accept ? 0 : 1));
    };
    for (int n : {0,1,8,42,2049}) bad(prompt(n),1,true);
    for (int count : {-1,3,std::numeric_limits<int>::max()}) bad(prompt(40),count,true);
    for (int id : {-1,vocabulary}) {
        auto v=prompt(40); v.back()=id;
        bad(v,2,true);
    }
    d.config.single=false; bad(prompt(12),1,true); d.config.single=true;
    d.config.scope=Scope::FirstShared; bad(prompt(12),1,true); d.config.scope=Scope::Logits;
    d.stop=true; bad(prompt(12),1,true); d.stop=false;
    for (auto f : {B::Abort,B::Fail,B::NoScores,B::Partial,B::Infinite,B::Nan,B::Stale}) {
        d.fault=f;
        bad(prompt(f==B::Stale ? 40 : 12),2,false);
        d.fault=B::None; d.stop=false;
        success(12,2,{12},{71,5},false);
    }
    for (auto how : {Stop,Throw,Cancel}) {
        bad(prompt(40),2,false,how);
        CHECK(d.fences==1 && !d.heads);
        d.stop=false;
        bad(prompt(12),2,false,how);
        CHECK(d.fences==1 && d.heads==1);
        d.stop=false;
        success(40,2,{31,9},{71,5},false);
    }

    // A full prompt can predict once. One extra row admits exactly one
    // feedback step. Pin the prefill cuts independently of the scheduler.
    const auto at_limit = [&](int n, int whole, std::initializer_list<int> tail) {
        std::vector<int> chunks(whole, 31);
        chunks.insert(chunks.end(), tail);
        d.config.context = n;
        success(n, 1, chunks, {71}, false);
        bad(prompt(n), 2, true);
        ++d.config.context;
        success(n, 2, chunks, {71, 5}, false);
    };
    at_limit(2047, 65, {23, 9});
    at_limit(2048, 65, {24, 9});
    at_limit(2049, 65, {25, 9});
    at_limit(32767, 1057, {});
    at_limit(32768, 1056, {23, 9});
    at_limit(32769, 1056, {24, 9});
    d.config.context = 1048576;
    success(9, 2, {9}, {71, 5}, false);
    d.config.context = 1048577;
    CHECK(!ShortForward(d).reset());
    bad(prompt(9), 1, true);
}

void check_prefix(const Target& t, Recurrence math) {
    using B = ScoringBackend;
    B d(t, math), cold(t, math);
    d.frame_scores = cold.frame_scores = true;
    d.config.context = cold.config.context = 80;
    std::vector<int> a(31);
    for (int i = 0; i < 31; ++i) a[i] = i + 10;
    const auto accept = [](int, int, const auto&, int) { return true; };
    {
        ShortPrefix first(d);
        CHECK(run_short(d, a, 0, accept, nullptr, {}, {}, &first).processed == 31);
        CHECK(!d.logits().empty());
    }
    CHECK(d.logits().empty());  // a new owner cannot inherit a previous attachment
    ShortPrefix live(d);
    const auto check = [&](const std::vector<int>& ids, int generate, int reused,
                           NcSamplingParams sampling = {}) {
        std::vector<std::vector<float>> projected;
        const auto ref = run_short(cold, ids, generate, [&](int, int, const auto& scores, int) {
            if (!scores.empty()) projected.push_back(scores);
            return true;
        }, nullptr, sampling, 2);
        const int resets = d.resets;
        auto [hits, lookups] = d.expert_counts();
        int pos = reused, head = 0;
        const auto collect = [&](int start, int rows, const auto& scores, int id) {
            CHECK(start == pos);
            CHECK((rows == 0) == (head == 0 && start == int(ids.size())));
            const auto [h, l] = d.expert_counts();
            CHECK(l - lookups == std::uint64_t(rows) * 28 * 10);
            CHECK(h - hits == std::uint64_t(rows) * 28 * (rows == 1 ? 1 : 3));
            hits = h;
            lookups = l;
            pos += rows;
            if (pos < int(ids.size())) CHECK(scores.empty() && id == -1);
            else {
                CHECK(scores == projected.at(head));
                CHECK(id == (generate ? ref.tokens.at(head) : -1));
                ++head;
            }
            return true;
        };
        const auto r = run_short(d, ids, generate, collect, &d.stop, sampling, 2, &live);
        CHECK(r.tokens == ref.tokens && r.eos == ref.eos && r.processed == ref.processed);
        CHECK(pos == r.processed && head == int(projected.size()));
        CHECK(d.inputs == cold.inputs && d.widths == cold.widths && d.resets == resets + !reused);
        return r;
    };

    auto edited = a;
    check(edited, 0, 0);
    try { ShortForward duplicate(d); CHECK(false); }
    catch (const std::logic_error&) {}
    ++edited[17];  // mutate the original storage, leaving both ends identical
    check(edited, 0, 0);
    check(a, 0, 0);
    check(a, 0, 31);
    check(a, 1, 31, {.25f});
    const int pending = check(a, 1, 31).tokens.front();
    auto b = a;
    b.resize(40, pending);
    check(b, 1, 31);  // the pending prediction is the first NEW row
    check(b, 0, 40);
    ++b.back();
    check(b, 0, 0);   // no rewind to the still-matching first frame
    b.resize(49, 7);
    check(b, 0, 0);   // [31,9] -> [31,18], even with nine new rows
    b.resize(62, 8);
    check(b, 0, 0);
    b.resize(71, 9);
    check(b, 1, 62);
    check(a, 0, 0);   // truncate
    auto tail = a;
    tail.push_back(pending);
    check(tail, 0, 0);  // [31] -> [23,9]
    check(std::vector<int>(a.begin(), a.begin() + 23), 0, 0);
    check(tail, 1, 23);

    check(a, 0, 0);
    const auto decoded = check(a, 10, 31);
    auto fed = a;
    fed.insert(fed.end(), decoded.tokens.begin(), decoded.tokens.end() - 1);
    CHECK(d.inputs == fed && fed.size() == 40);
    check(fed, 1, 0);  // same IDs and position, [31,1 x 9] is NOT [31,9]
    check(a, 0, 0);
    live.reset();
    CHECK(d.logits().empty());
    check(a, 0, 0);
    d.lose_state();
    check(a, 0, 0);

    // Every failed attempt starts with a usable prefix. Even a rejection
    // before the first submission must leave the next identical call cold.
    const auto fails = [&](auto attempt) {
        try { attempt(); CHECK(false); }
        catch (const std::runtime_error&) {}
        catch (const std::invalid_argument&) {}
        CHECK(d.logits().empty());
        d.stop = false;
        d.fault = B::None;
        check(a, 0, 0);
    };
    auto bad = b;
    bad.back() = vocabulary;
    fails([&] { run_short(d, bad, 0, accept, nullptr, {}, {}, &live); });
    fails([&] { run_short(d, a, 51, accept, nullptr, {}, {}, &live); });
    fails([&] { run_short(d, a, 1, accept, nullptr, {-.5f}, {}, &live); });
    fails([&] { run_short(cold, a, 1, accept, nullptr, {}, {}, &live); });
    d.stop = true;
    fails([&] { run_short(d, a, 1, accept, &d.stop, {}, {}, &live); });
    fails([&] {
        run_short(d, a, 1, [](int, int, const auto&, int) { return false; }, nullptr, {}, {}, &live);
    });
    fails([&] {
        run_short(d, b, 1, [&](int pos, int rows, const auto&, int) {
            CHECK(pos == 31 && rows == 31);
            d.stop = true;
            return true;
        }, &d.stop, {}, {}, &live);
    });
    fails([&] {
        run_short(d, b, 1, [](int, int, const auto&, int) -> bool {
            throw std::runtime_error("broken prefix sink");
        }, nullptr, {}, {}, &live);
    });
    for (auto f : {B::Abort, B::Fail, B::ThrowStop, B::MissingRoute, B::ExtraHit, B::Partial, B::Nan}) {
        d.fault = f;
        fails([&] { run_short(d, f == B::Partial || f == B::Nan ? a : b, 1, accept, &d.stop, {}, {}, &live); });
    }
}

Target load(const char* path, bool fused) {
    std::string error;
    auto p = load_model_plan(path, error);
    if (!p) std::fprintf(stderr, "%s\n", error.c_str());
    CHECK(p && p->experts.size() == 28 * 512);
    CHECK(bool(p->find("layers.0.attention.w_gdp_in.weight")) == fused);
    CHECK(bool(p->find("layers.0.attention.wq.weight")) != fused);
    CHECK(!bind_target(p, LatentNorm::Unit, error));
    auto t = bind_target(p, LatentNorm::Learned, error);
    if (!t) std::fprintf(stderr, "%s\n", error.c_str());
    CHECK(t && t->blocks.size() == 40);
    return std::move(*t);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    check_greedy();
    auto split = load(argv[1], false);
    auto fused = load(argv[2], true);
    check_routes(*split.weights);
    check_routes(*fused.weights);
    check_staging(split);
    check_staging(fused);
    check_single_split(split);
    check_single_split(fused);
    for (auto math : {Recurrence::Serial, Recurrence::Scan}) {
        check_guarded(split,math);
        check_guarded(fused,math);
        check_serve(split,math);
        check_serve(fused,math);
        check_request(split,math);
        check_request(fused,math);
        check_prefix(split,math);
        check_prefix(fused,math);
        CHECK(continuation(split,math)==continuation(fused,math));
        CHECK(chunked(split,math)==chunked(fused,math));
        for (auto scope : {Scope::FirstShared, Scope::Logits}) {
            ForwardShape s{89, 40, math, scope};
            CHECK(exercise(split, s) == exercise(fused, s));
        }
    }
    std::puts("PASS Nano host schedule: paired readers, reset, interruptions and recovery");
}
