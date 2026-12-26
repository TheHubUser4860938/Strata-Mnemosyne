// CPU-only. Exercise slot pressure without requiring a model or CUDA.
#include "nc_nano_slots.hpp"
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::nemochonk::nano;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"%d: %s\n",__LINE__,#x); std::exit(1); } } while (0)

int main() {
    const std::vector<uint32_t> sizes(28*experts,32);
    std::vector<int32_t> ids{9,8,7,6,5,4,3,2,1,0};
    std::vector<float> weights(routes,0.316f);
    auto split = SlotState::make({RoutePolicy::Split,1,0,28*32},sizes,{});
    CHECK(split && !split->decode(0,ids,weights));
    CHECK(split->view().layers[0].slots[0]==0 && split->view().pool.size()==28);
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
