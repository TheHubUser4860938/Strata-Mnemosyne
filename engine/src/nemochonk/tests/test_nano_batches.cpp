// Host only. All fixtures pass through ExpertWork::make and plan_routes.
#include "nc_nano_batches.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <utility>
#include <vector>

using namespace strata::nemochonk::nano;

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr,"%d: %s\n",__LINE__,#ok); std::exit(1); } } while (0)

std::vector<int32_t> distinct(int rows) {
    std::vector<int32_t> ids(rows*routes);
    std::iota(ids.begin(),ids.end(),experts-int(ids.size()));
    return ids;
}

ExpertWork make_work(const std::vector<int32_t>& ids,int hot,RoutePolicy policy=RoutePolicy::Split) {
    RouteLayout layout{policy,hot,policy==RoutePolicy::Split ? 0 : 2,{}};
    layout.slots.fill(-1);
    for (int i=0;i<hot;++i) layout.slots[i] = hot-1-i;
    std::vector<float> weights(ids.size());
    for (int i=0;i<int(ids.size());++i) weights[i] = float(i)/512.f; // include a zero-weight task
    auto w = ExpertWork::make(layout,27,int(ids.size())/routes,ids,weights,true);
    CHECK(w);
    return std::move(*w);
}

ResidentBatches verify(const ExpertWork& work) {
    const auto plan = work.plan();
    const auto weights = work.weights();
    std::vector<std::vector<int>> serial(work.rows()), replay(work.rows());
    std::vector<uint32_t> masks;
    int largest = 0;
    for (const auto& g : plan.groups) {
        if (g.side==RouteSide::Cpu) continue;
        CHECK(g.side==RouteSide::Resident);
        largest = std::max(largest,g.count);
        uint32_t mask = 0;
        for (int j=0;j<g.count;++j) {
            const int rank = plan.pairs[g.begin+j];
            const uint32_t bit = uint32_t{1} << (rank/routes);
            CHECK(!(mask & bit));
            mask |= bit;
            serial[rank/routes].push_back(rank);
        }
        masks.push_back(mask);
    }

    const auto s = resident_batches(work);
    const int n = int(masks.size());
    CHECK(s && s->num_groups==n && s->largest==largest);
    CHECK(s->num_batches>=0 && s->num_batches<=n);
    CHECK(work.plan().pairs==plan.pairs && work.weights()==weights);
    std::vector<int> placed(n,-1);
    int cursor = 0;
    for (int i=0;i<s->num_batches;++i) {
        const auto& b = s->batches[i];
        CHECK(b.begin==cursor && b.count>0 && b.count<=n-cursor);
        uint32_t written = 0;
        int tasks = 0, previous = -1;
        for (int j=0;j<b.count;++j) {
            const int k = s->order[cursor++];
            CHECK(k>previous && k<n && placed[k]==-1);
            previous = k;
            placed[k] = i;
            CHECK(!(written & masks[k]));
            written |= masks[k];
            const auto& g = work.plan().groups[k];
            CHECK(g.begin==plan.groups[k].begin && g.count==plan.groups[k].count);
            tasks += g.count;
            for (int t=0;t<g.count;++t) {
                const int rank = work.plan().pairs[g.begin+t];
                replay[rank/routes].push_back(rank);
            }
        }
        CHECK(b.tasks==tasks && tasks<=work.rows());
    }
    CHECK(cursor==n && serial==replay);
    // Independent oracle: every earlier intersecting group is a predecessor.
    for (int i=0;i<n;++i) {
        int earliest = 0;
        for (int j=0;j<i;++j)
            if (masks[i] & masks[j]) earliest = std::max(earliest,placed[j]+1);
        CHECK(placed[i]==earliest);
    }
    return *s;
}

void chain() {
    // {0,1}, {1,2}, ..., {29,30}: disjoint from the first is not enough.
    // Late singletons must backfill on row 0 but extend the chain on row 30.
    auto ids = distinct(31);
    for (int i=0;i<30;++i) {
        ids[i*routes+1] = i;
        ids[(i+1)*routes] = i;
    }
    ids[0] = 30;
    for (int j=1;j<routes;++j) ids[30*routes+j] = 30+j;
    const auto s = verify(make_work(ids,40));
    CHECK(s.num_groups==40 && s.num_batches==39 && s.largest==2);
    CHECK(s.order[0]==0 && s.order[1]==1 && s.order[2]==30 && s.order[3]==2);
}

void separated() {
    // Expert 1's first eight rows depend on expert 0, but its seven-row
    // tail can launch before them. The last launch is a singleton.
    auto ids = distinct(31);
    for (int i=0;i<=16;++i) ids[i*routes] = 0;
    for (int i=9;i<=23;++i) ids[i*routes+1] = 1;
    for (int i=24;i<=30;++i) ids[i*routes] = 2;
    ids[30*routes+1] = 3;
    ids[30*routes+2] = 4;
    const auto s = verify(make_work(ids,5));
    const int want[] = {0,1,2,4,5,3,6,7};
    CHECK(s.num_groups==8 && s.num_batches==3 && s.largest==8);
    CHECK(std::equal(want,want+8,s.order.begin()));
    CHECK(s.batches[0].tasks==31 && s.batches[1].tasks==9 && s.batches[2].tasks==1);
}
} // namespace

int main() {
    CHECK(!resident_batches(make_work(distinct(1),experts)));
    CHECK(!resident_batches(make_work(distinct(9),experts,RoutePolicy::Paged)));
    const auto cold = verify(make_work(distinct(31),0));
    CHECK(!cold.num_groups && !cold.num_batches && !cold.largest);
    chain();
    separated();
    for (int rows=9;rows<=31;++rows) {
        auto ids = distinct(rows);
        const auto wide = verify(make_work(ids,experts));
        CHECK(wide.num_groups==rows*routes && wide.num_batches==routes && wide.largest==1);
        for (int span : {routes,17,43,experts}) {
            // Coprime stride: distinct ranks, from maximally skewed to sparse.
            for (int r=0;r<rows;++r)
                for (int j=0;j<routes;++j) ids[r*routes+j] = (r*(r+3)+13*j)%span;
            verify(make_work(ids,span/2));
            const auto all = verify(make_work(ids,span));
            if (span==routes) CHECK(all.num_batches==routes && all.num_groups==((rows+7)/8)*routes);
        }
    }
}
