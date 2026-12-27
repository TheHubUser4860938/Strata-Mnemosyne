// CPU-only. Exercise slot pressure without requiring a model or CUDA.
#include "nc_nano_slots.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::nemochonk::nano;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"%d: %s\n",__LINE__,#x); std::exit(1); } } while (0)

namespace {
using P = RoutePolicy;
constexpr uint64_t MiB = 1ULL<<20, GiB = 1ULL<<30;
constexpr uint32_t slab = 3342336;

void check_budget() {
    const SlotLimits automatic{P::Split,0,0,0}, paged_request{P::Paged,0,0,0};
    const SlotLimits fixed{P::Split,74,0,74ULL*28*slab};
    for (int workers : {7,8}) {
        CHECK(automatic.supports_team(workers,true));
        CHECK(fixed.supports_team(workers,false));
        CHECK(!automatic.supports_team(workers,false));
        CHECK(!fixed.supports_team(workers,true));
        CHECK(!paged_request.supports_team(workers,true));
        auto wrong = fixed;
        --wrong.per_layer;
        CHECK(!wrong.supports_team(workers,false));
        wrong = fixed;
        --wrong.budget;
        CHECK(!wrong.supports_team(workers,false));
        wrong = automatic;
        ++wrong.scratch;
        CHECK(!wrong.supports_team(workers,true));
    }
    for (int workers : {-1,0,1,6,9}) {
        CHECK(!automatic.supports_team(workers,true));
        CHECK(!fixed.supports_team(workers,false));
    }
    // 12 GiB used includes the 10 GiB requested. The launcher's 20.5 GiB
    // cap already includes its deduction; do not charge either cost again.
    PoolBudget b{24564*MiB,12276*MiB,10*GiB,20*GiB,20992*MiB,0};
    CHECK(b.growth==0);
    auto paged = auto_slots(P::Paged,b,slab);
    CHECK(paged && paged->policy==P::Paged && !paged->per_layer &&
          paged->scratch==128 && paged->budget==8704*MiB);
    auto split = auto_slots(P::Split,b,slab);
    CHECK(split && split->policy==P::Split && !split->scratch &&
          split->per_layer==97 && split->budget==9077784576ULL);
    b.reserve = b.total-b.cap;
    b.cap = 0;
    auto same = auto_slots(P::Paged,b,slab);
    CHECK(same && same->budget==paged->budget);
    b.reserve = 1792*MiB;  // Now the existing owner arena binds first.
    paged = auto_slots(P::Paged,b,slab);
    split = auto_slots(P::Split,b,slab);
    CHECK(paged && paged->budget==10*GiB);
    CHECK(split && split->per_layer==114 && split->budget==10668736512ULL);

    b = {24*GiB,8*GiB,12*GiB,20*GiB,24*GiB,0};
    paged = auto_slots(P::Paged,b,slab);
    CHECK(paged && paged->budget==7808*MiB);  // Live free minus 384 MiB.
    b.cap = 0;
    b.reserve = 128*MiB;
    paged = auto_slots(P::Paged,b,slab);
    CHECK(paged && paged->budget==8064*MiB);
    CHECK(!auto_slots(static_cast<P>(99),b,slab));
    CHECK(!auto_slots(P::Split,b,slab-16));
    CHECK(!auto_slots(P::Paged,b,0));
    CHECK(!auto_slots(P::Paged,b,slab-1));

    const auto reject = [](PoolBudget bad) {
        CHECK(!auto_slots(P::Split,bad,slab));
        CHECK(!auto_slots(P::Paged,bad,slab));
    };
    reject({});
    reject({24*GiB,8*GiB,12*GiB,20*GiB,0,0});
    reject({24*GiB,8*GiB,12*GiB,20*GiB,20*GiB,GiB});
    reject({24*GiB,24*GiB+1,0,20*GiB,0,GiB});
    reject({24*GiB,8*GiB,16*GiB+1,20*GiB,0,GiB});
    reject({24*GiB,8*GiB,12*GiB,12*GiB-1,0,GiB});
    reject({24*GiB,8*GiB,12*GiB,20*GiB,16*GiB-1,0});
    reject({24*GiB,8*GiB,12*GiB,20*GiB,0,UINT64_MAX});
    reject({24*GiB,384*MiB,12*GiB,20*GiB,24*GiB,0});

    // Growth cannot repair an inconsistent snapshot, overdraw any bound,
    // or wrap the live and owner byte counts.
    reject({24*GiB,8*GiB,16*GiB+1,20*GiB,0,GiB,GiB});
    reject({24*GiB,8*GiB,12*GiB,24*GiB,24*GiB,0,8*GiB+1});
    reject({24*GiB,8*GiB,12*GiB,13*GiB,24*GiB,0,GiB+1});
    reject({24*GiB,8*GiB,12*GiB,20*GiB,17*GiB,0,GiB+1});
    reject({24*GiB,8*GiB,12*GiB,20*GiB,0,7*GiB,GiB+1});
    reject({24*GiB,8*GiB,12*GiB,20*GiB,24*GiB,0,8*GiB-384*MiB+1});
    reject({UINT64_MAX,GiB,0,UINT64_MAX,UINT64_MAX,0,GiB+1});
    reject({24*GiB,8*GiB,12*GiB,20*GiB,0,GiB,UINT64_MAX});
}

void check_growth() {
    // Build each bound backwards from 56 slabs. One more byte of growth
    // costs a whole Split set or one 16 KiB Paged quantum (55 slabs, still 16 scratch).
    constexpr uint64_t set = 28ULL*slab, room = 2*set, cap = 17*GiB+room;
    const auto edge = [](PoolBudget b,int sets=2) {
        auto split = auto_slots(P::Split,b,slab);
        auto paged = auto_slots(P::Paged,b,slab);
        CHECK(split && split->per_layer==sets && split->budget==sets*set);
        CHECK(paged && paged->scratch==16 && paged->budget==room);
        ++b.growth;
        split = auto_slots(P::Split,b,slab);
        paged = auto_slots(P::Paged,b,slab);
        if (sets==1) CHECK(!split);
        else CHECK(split && split->per_layer==1 && split->budget==set);
        CHECK(paged && paged->scratch==16 && paged->budget==room-16384);
    };

    // Same final 17 GiB live, 13 GiB owned: outstanding, nearly mapped,
    // fully mapped. Do not charge mapped bytes or the launcher reserve again.
    edge({24*GiB,8*GiB,12*GiB,20*GiB,cap,0,GiB});
    edge({24*GiB,7*GiB+1,13*GiB-1,20*GiB,cap,0,1});
    edge({24*GiB,7*GiB,13*GiB,20*GiB,cap,0});
    edge({24*GiB,8*GiB,12*GiB,20*GiB,0,7*GiB-room,GiB});
    edge({24*GiB,8*GiB,12*GiB,13*GiB+room,24*GiB,0,GiB});  // owner arena
    edge({24*GiB,8*GiB,12*GiB,20*GiB,24*GiB,0,8*GiB-384*MiB-room});
    edge({24*GiB,8*GiB,12*GiB,20*GiB,0,128*MiB,8*GiB-128*MiB-room});  // no cap floor

    // Other users account for 768 MiB less one set. Only Split's analytic
    // allowance takes that last set away from the two left by the live cap.
    edge({24*GiB,8*GiB,16*GiB-768*MiB+set,20*GiB,cap,0,GiB},1);
    edge({24*GiB,8*GiB,16*GiB-768*MiB+set,20*GiB,0,24*GiB-cap,GiB},1);

    PoolBudget b{24*GiB,8*GiB,12*GiB,20*GiB,17*GiB+12ULL*slab,0,GiB};
    auto paged = auto_slots(P::Paged,b,slab);
    CHECK(paged && paged->scratch==6 && paged->budget==12ULL*slab);
    ++b.growth;
    CHECK(!auto_slots(P::Paged,b,slab));  // 11 equivalents: odd scratch

    // The mapping fits, but adding Split's allowance would overflow.
    b = {UINT64_MAX,UINT64_MAX,0,UINT64_MAX,UINT64_MAX,0,UINT64_MAX-512*MiB};
    CHECK(!auto_slots(P::Split,b,slab));
    paged = auto_slots(P::Paged,b,slab);
    CHECK(paged && paged->scratch==16 && paged->budget==128*MiB);
}

void check_split() {
    // The analytic bound leaves one complete 28-layer set, to the byte.
    PoolBudget b{12*GiB,4*GiB,8*GiB,20*GiB,8*GiB+768*MiB+93585408,0};
    auto one = auto_slots(P::Split,b,slab);
    CHECK(one && one->per_layer==1 && one->budget==93585408);
    std::vector<uint32_t> sizes(28*experts,slab);
    auto p = place_experts(*one,sizes,{});
    CHECK(p && p->bytes==one->budget && p->pool.size()==28);
    for (const auto& m : p->layers) CHECK(m.resident==1 && m.slots[0]==0 && m.slots[1]==-1);
    sizes.back() -= 16;  // Same maximum, but even a cold split slab must match.
    CHECK(!place_experts(*one,sizes,{}));
    --b.cap;
    CHECK(!auto_slots(P::Split,b,slab));
    b.reserve = b.total-b.cap;
    b.cap = 0;
    CHECK(!auto_slots(P::Split,b,slab));
    --b.reserve;
    one = auto_slots(P::Split,b,slab);
    CHECK(one && one->budget==93585408);

    // requested + allowance would wrap. Clamp large quotients before narrowing.
    b = {UINT64_MAX,512*MiB,UINT64_MAX-512*MiB,UINT64_MAX,UINT64_MAX,0};
    CHECK(!auto_slots(P::Split,b,slab));
    b = {UINT64_MAX,UINT64_MAX,0,UINT64_MAX,UINT64_MAX,0};
    auto all = auto_slots(P::Split,b,slab);
    CHECK(all && all->per_layer==512 && all->budget==47915728896ULL);
}

void check_paged() {
    const auto plan = [](uint64_t room) {
        return auto_slots(P::Paged,{24*GiB,14*GiB,9*GiB,20*GiB,10*GiB+room,0},slab);
    };
    CHECK(!plan(9ULL*slab));  // Even scratch but too few simultaneous destinations.
    CHECK(!plan(40108031));   // 11 equivalents would require odd scratch.
    auto small = plan(40108032);
    CHECK(small && small->scratch==6 && small->budget==40108032);
    std::vector<uint32_t> sizes(28*experts,slab);
    auto state = SlotState::make(*small,sizes,{});
    CHECK(state);
    auto miss = state->decode(27,{0,1,2,3,4,5,6,7,8,9},std::vector<float>(routes,0.1f));
    CHECK(miss && miss->groups.size()==10 && miss->groups[5].side==RouteSide::Admit &&
          miss->groups[6].side==RouteSide::Scratch && miss->groups[9].slot==9);
    CHECK(!plan(136ULL*slab));  // 17 scratch: no equal halves.
    auto mid = plan(144ULL*slab);
    CHECK(mid && mid->scratch==18);

    // 16 scratch + 16 full-capacity hot slots leave 6 MiB. Density ranks
    // three smaller slabs ahead of the larger expert with a higher prior.
    std::vector<float> prior(sizes.size());
    std::fill_n(prior.begin(),16,1.f);
    prior[16] = 0.5f;
    for (int i=17; i<=19; ++i) { prior[i] = 0.4f; sizes[i] = 2*MiB; }
    auto lim = plan(108*MiB+16383);
    CHECK(lim && lim->scratch==16 && lim->budget==108*MiB);
    auto p = place_experts(*lim,sizes,prior);
    CHECK(p && p->bytes==lim->budget && p->layers[0].resident==19);
    CHECK(p->layers[0].slots[16]==-1 && p->layers[0].slots[19]==18);
    lim = plan(108*MiB-1);
    CHECK(lim && lim->budget==108*MiB-16384);
    p = place_experts(*lim,sizes,prior);
    CHECK(p && p->bytes==106*MiB && p->layers[0].resident==18);
}

void check_prefill(P policy) {
    const bool split = policy==P::Split;
    const int scratch = split ? 0 : 4;
    constexpr int hot = 9;
    auto state = SlotState::make({policy,split ? hot : 0,scratch,(28*hot+uint64_t(scratch))*32},
                                 std::vector<uint32_t>(28*experts,32),{});
    CHECK(state);
    for (int rows : {31,32,33,63,64}) {
        const int capacity = rows<=32 ? rows : 64;
        std::vector<int32_t> ids;
        std::array<std::vector<int>,15> ranks;
        // First touches descend. Displace expert 2 in the last five rows:
        // six misses reuse both scratch halves, nine hits can cover >512 pairs.
        for (int r=0;r<rows;++r) {
            for (int j=0;j<routes;++j) {
                int e = (r+routes-1-j)%routes;
                if (e==2 && r>=rows-5) e = 10+r-(rows-5);
                ranks[e].push_back(int(ids.size()));
                ids.push_back(e);
            }
        }
        std::vector<float> weights(ids.size(),0.1f);
        weights.back() = 0.f; // still a rank
        std::vector<int> contributions(rows);
        for (int layer=0;layer<28;++layer) {
            const auto& m = state->view().layers[layer];
            const auto plan = plan_routes(m,rows,ids.data(),ids.size(),weights.data(),weights.size(),
                                          false,capacity);
            CHECK(plan && plan->pairs.size()==ids.size());
            const auto clock = state->clock();
            if (!split) {
                CHECK(state->prefill(layer,ids) && state->clock()==clock+hot);
                for (int e=0;e<hot;++e) CHECK(state->last().at(m.slots[e])==clock+e);
            }
            constexpr int split_order[] = {8,7,6,5,4,3,1,0,2,9,10,11,12,13,14};
            int cursor = 0;
            size_t group = 0;
            for (int k=0;k<15;++k) {
                const int e = split ? split_order[k] : k;
                if (k==hot && rows>=63) CHECK(cursor>512);
                const int n = int(ranks[e].size());
                for (int start=0;start<n;) {
                    CHECK(group<plan->groups.size());
                    const auto& g = plan->groups[group++];
                    CHECK(g.expert==e && g.begin==cursor && g.count==(split ? std::min(8,n-start) : n));
                    const auto* slot = state->view().resolve(layer,g.slot);
                    if (e<hot) {
                        CHECK(g.side==RouteSide::Resident && g.wave==-1 && g.slot==m.slots[e]);
                        CHECK(slot && slot->occupant==layer*experts+e);
                    } else if (split) {
                        CHECK(g.side==RouteSide::Cpu && g.wave==-1 && g.slot==-1 && !slot);
                    } else {
                        CHECK(g.side==RouteSide::Scratch && g.wave==(e-hot)/2);
                        CHECK(g.slot==m.resident+(e-hot)%4 && slot && slot->occupant==-1);
                    }
                    for (int j=0;j<g.count;++j) {
                        const int p = plan->pairs[cursor++];
                        CHECK(p==ranks[e][start+j]);
                        ++contributions[p/routes];
                    }
                    start += g.count;
                }
            }
            CHECK(group==plan->groups.size() && cursor==rows*routes);
        }
        for (int n : contributions) CHECK(n==280);
        const auto clock = state->clock();
        const auto last = state->last();
        ids.back() = ids[ids.size()-routes];
        CHECK(!plan_routes(state->view().layers[0],rows,ids.data(),ids.size(),weights.data(),
                           weights.size(),false,capacity));
        CHECK(!state->prefill(0,ids) && state->clock()==clock && state->last()==last);
    }
}
} // namespace

int main() {
    check_budget();
    check_growth();
    check_split();
    check_paged();
    check_prefill(P::Split);
    check_prefill(P::Paged);
    const std::vector<uint32_t> sizes(28*experts,32);
    std::vector<int32_t> ids{9,8,7,6,5,4,3,2,1,0};
    std::vector<float> weights(routes,0.316f);
    auto split = SlotState::make({RoutePolicy::Split,1,0,28*32},sizes,{});
    CHECK(split && !split->decode(0,ids,weights));
    CHECK(split->view().layers[0].slots[0]==0 && split->view().pool.size()==28);
    CHECK(split->promoted_by_seed()==0);
    std::vector<uint64_t> counts(28*experts);
    counts[511] = 7;
    counts[510] = 7;
    counts[27*experts+6] = UINT64_MAX;
    counts[27*experts+1] = UINT64_MAX-1;
    const SlotLimits one{P::Split,1,0,28*32};
    auto ranked = SlotState::make(one,sizes,{},counts);
    CHECK(ranked && ranked->promoted_by_seed()==2 && ranked->view().bytes==28*32);
    CHECK(ranked->view().layers[0].slots[510]==0 && ranked->view().layers[0].slots[0]==-1);
    CHECK(ranked->view().layers[0].slots[511]==-1 && ranked->view().resolve(0,0)->occupant==510);
    CHECK(ranked->view().resolve(1,0)->occupant==experts);
    CHECK(ranked->view().resolve(27,0)->occupant==27*experts+6);
    CHECK(!SlotState::make({P::Paged,0,2,10*32},sizes,{},counts));
    counts.pop_back();
    CHECK(!SlotState::make(one,sizes,{},counts));
    CHECK(!SlotState::make({RoutePolicy::Paged,0,2,7*32},sizes,{}));

    // Uniform round-robin: slot i initially holds expert 0 in layer i.
    // Six residents plus two scratch cannot satisfy ten simultaneous reads.
    auto small = SlotState::make({RoutePolicy::Paged,0,2,8*32},sizes,{});
    CHECK(small && !small->decode(0,ids,weights));
    CHECK(small->clock()==8);
    for (int i=0;i<6;++i) CHECK(small->view().pool[i].occupant==i*experts);

    auto s = SlotState::make({RoutePolicy::Paged,0,2,10*32},sizes,{});
    CHECK(s && s->clock()==10 && s->last()[0]==8 && s->last()[7]==1);
    auto input = ids;
    for (int j=1;j<9;++j) input.insert(input.end(),ids.begin(),ids.end());
    CHECK(s->prefill(7,input) && s->clock()==11 && s->last()[7]==10);
    input.back()=1;
    CHECK(!s->prefill(0,input));
    input.pop_back();
    CHECK(!s->prefill(0,input));
    CHECK(!s->prefill(-1,ids) && !s->prefill(28,ids));
    CHECK(!s->decode(-1,ids,weights) && !s->decode(28,ids,weights));
    CHECK(!s->decode(0,input,weights) && !s->decode(0,ids,{}));
    for (int bad : {-1,512,5}) {
        auto invalid = ids;
        invalid.back() = bad;
        CHECK(!s->decode(0,invalid,weights));
    }
    for (float bad : {-1.f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        auto invalid = weights;
        invalid.back() = bad;
        CHECK(!s->decode(0,ids,invalid));
    }
    CHECK(s->clock()==11 && s->last()[0]==8);

    auto plan = s->decode(0,ids,weights);
    CHECK(plan && plan->pairs.size()==10 && plan->groups.size()==10);
    // Only slot 0 is a hit. The touch made layer 7 more recent than 6.
    const int expected[]{0,6,5,4,3,2,1,7,8,9};
    for (int i=0;i<10;++i) {
        const auto& g = plan->groups[i];
        CHECK(g.expert==i && g.begin==i && g.count==1 && g.slot==expected[i]);
        CHECK(plan->pairs[i]==9-i);
        CHECK(g.side==(i==0 ? RouteSide::Resident : i<8 ? RouteSide::Admit : RouteSide::Scratch));
        CHECK(s->view().pool[g.slot].occupant==(i<8 ? i : -1));
        CHECK(s->view().layers[0].slots[i]==(i<8 ? g.slot : -1));
        if (i>0 && i<8) CHECK(s->view().layers[i].slots[0]==-1);
    }
    CHECK(s->clock()==19 && s->last()[0]==11 && s->last()[7]==18);
    plan = s->decode(0,ids,weights);
    CHECK(plan && s->clock()==27);
    for (int i=0;i<10;++i)
        CHECK(plan->groups[i].side==(i<8 ? RouteSide::Resident : RouteSide::Scratch));
    CHECK(s->decode(27,ids,weights) && s->clock()==35);
    std::puts("PASS slot pressure, prefill touches, refusals, split and reuse");
}
