#include "../nc_nano_index.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"check failed %d: %s\n",__LINE__,#x); std::exit(1); } } while (0)

namespace {
using namespace strata::nemochonk::nano::indexing;
constexpr auto internal = Policy::Internal, ordered = Policy::Deterministic;
constexpr auto ordered_internal = Policy::OrderedInternal;
constexpr int limit = 1 << 20;

void boundaries() {
    Plan p;
    Buffers<uint16_t> empty{};
    for (auto policy : {internal,ordered,ordered_internal}) {
        CHECK(validate({policy,0,9,9,89},empty,p) && !p.count);
        CHECK(validate({policy,2047,1,limit,89},empty,p) && !p.count);
        CHECK(validate({policy,2017,31,limit,89},empty,p) && !p.count);
        CHECK(!validate({policy,2048,1,limit,89},empty,p));
        CHECK(plan({policy,2018,31,2049,89},31*2049,p));
        CHECK(p.count==1 && p.tiles[0].pos==2018 && p.tiles[0].rows==31 &&
              p.tiles[0].stride()==2049 && p.score_floats==31*2049 && !p.scratch_words);
        CHECK(!plan({policy,2018,31,2049,89},31*2049-1,p));
        for (int t : {INT_MIN,-1,0,2,8,32,INT_MAX})
            CHECK(!plan({policy,0,t,limit,89},SIZE_MAX,p));
        for (int pos : {INT_MIN,-1,limit-8,INT_MAX})
            CHECK(!plan({policy,pos,9,limit,89},SIZE_MAX,p));
        for (int ctx : {INT_MIN,0,8,limit+1,INT_MAX})
            CHECK(!plan({policy,0,9,ctx,89},SIZE_MAX,p));
        CHECK(!plan({policy,0,9,limit,90},SIZE_MAX,p));
    }
    CHECK(!plan({static_cast<Policy>(0),0,9,limit,89},SIZE_MAX,p));
    CHECK(!plan({static_cast<Policy>(3),0,9,limit,89},SIZE_MAX,p));
    CHECK(p.count==1 && p.tiles[0].stride()==2049); // rejection never publishes a partial plan
}

void sizing() {
    for (int context : {9,2049,limit}) {
        CHECK(!workspace(static_cast<Policy>(0),context));
        CHECK(!workspace(static_cast<Policy>(3),context));
    }
    constexpr int lengths[] = {
        9,31,2047,2048,2049,8191,8192,8193,16383,16384,16385,32767,32768,32769,
        262143,262144,262145,524287,524288,524289,limit-1,limit
    };
    for (auto policy : {internal,ordered,ordered_internal}) {
        for (int context : {INT_MIN,-1,0,1,8,limit+1,INT_MAX})
            CHECK(!workspace(policy,context));
        for (int context : lengths) {
            const auto w = workspace(policy,context);
            CHECK(w);
            const size_t width = policy!=ordered || context<262144 ? 31 : context<524288 ? 16 : 8;
            const size_t words = policy==internal && context>8192 ? 2052+context :
                                 policy==ordered && context>16384 ? 2568 : 0;
            CHECK(w->score_floats==(context>2048 ? width*context : 0));
            CHECK(w->scratch_words==words && w->id_count==(context>2048 ? 31u*2048 : 0));

            // Reuse the configured capacity for partial fills and full windows.
            // At 1M the NCX tile drops from 16 to 15 just past 524288.
            for (int end : lengths) {
                if (end>context) break;
                for (int rows=1;rows<=31 && rows<=end;++rows) {
                    if (rows>1 && rows<9) continue;
                    Plan p;
                    CHECK(plan({policy,end-rows,rows,context,89},w->score_floats,p));
                    CHECK(p.score_floats<=w->score_floats && p.scratch_words<=w->scratch_words);
                    if (rows==1 && end==context) CHECK(p.scratch_words==w->scratch_words);
                    CHECK((p.count!=0)==(end>2048));
                    if (!p.count) continue;
                    CHECK(size_t(rows)*2048<=w->id_count);
                    CHECK(p.tiles[0].rows==std::min(rows,int(w->score_floats/end)));
                    CHECK(p.tiles[p.count-1].stride()==end);
                    if (policy==ordered_internal) {
                        // Even at NCX's narrowest base, keep the full native scorer tile or fail.
                        CHECK(p.count==1 && p.tiles[0].first==0 && p.tiles[0].pos==end-rows &&
                              p.tiles[0].rows==rows && p.score_floats==size_t(rows)*end && !p.scratch_words);
                        CHECK(!plan({policy,end-rows,rows,context,89},size_t(rows)*end-1,p));
                    }
                }
            }
        }
    }
}

void tiles() {
    Plan p;
    // The base depends on configured capacity, not fill. Even a whole
    // tile below the cutoff still needs identity/-1 rows on a crossing.
    CHECK(!plan({ordered,2018,31,262143,89},16*2049,p));
    CHECK(plan({ordered,2018,31,262144,89},16*2049,p));
    CHECK(p.count==2 && p.tiles[0].stride()==2034 && p.tiles[1].first==16 &&
          p.tiles[1].pos==2034 && p.tiles[1].rows==15 && p.tiles[1].stride()==2049);
    CHECK(!plan({ordered,2018,31,524287,89},8*2049,p));
    CHECK(plan({ordered,2018,31,524288,89},8*2049,p) && p.count==4);

    const Request r{ordered,limit-31,31,limit,89};
    CHECK(plan(r,13*limit,p) && p.count==3 && p.tiles[0].rows==13);
    CHECK(p.tiles[1].stride()==limit-5 && p.tiles[2].rows==5 && !p.scratch_words);
    CHECK(plan(r,SIZE_MAX,p) && p.count==1 && p.score_floats==31*limit);
    // The third tile, not the first or the tail, sets the high-water mark.
    constexpr size_t need = 8*(limit-7);
    CHECK(plan(r,need,p) && p.count==4 && p.score_floats==need && !p.scratch_words);
    for (int i=0;i<4;++i) {
        const auto& t = p.tiles[i];
        CHECK(t.first==8*i && t.pos==r.pos+t.first && t.rows==(i==3 ? 7 : 8));
        CHECK(t.stride()==t.pos+t.rows);
    }
    CHECK(!plan(r,need-1,p) && p.count==4 && p.tiles[3].stride()==limit);
    CHECK(!plan({internal,r.pos,31,limit,89},31*limit-1,p));
    CHECK(plan({internal,r.pos,31,limit,89},31*limit,p) && p.count==1 &&
          p.scratch_words==2052+limit);
    CHECK(plan({internal,8191,1,limit,89},8192,p) && !p.scratch_words);
    CHECK(plan({internal,8192,1,limit,89},8193,p) && p.scratch_words==2052+8193);
    CHECK(plan({internal,32758,9,limit,89},9*32767,p) && !p.scratch_words);
    CHECK(plan({internal,32759,9,limit,89},9*32768,p) && p.scratch_words==2052+32768);
    CHECK(plan({ordered,16383,1,limit,89},16384,p) && !p.scratch_words);
    CHECK(plan({ordered,limit-1,1,limit,89},limit,p) && p.scratch_words==2568);
}

void storage() {
    constexpr int end = 16385;
    alignas(16) static uint16_t q[31*512], w[31*4], k[end*128];
    alignas(16) static float scores[end];
    alignas(16) static int32_t ids[31*2048];
    alignas(16) static uint32_t scratch[2052+end];
    scores[0]=7; ids[0]=-77; scratch[0]=99;
    // Only scores are tiled. All query and winner rows must fit up front.
    const Request crossing{ordered,2018,31,limit,89};
    Buffers<uint16_t> batch{{q,31*512},{w,31*4},{k,2049*128},
                            {scores,8*(2049-7)},{ids,31*2048},{}};
    Plan prior;
    CHECK(validate(crossing,batch,prior) && prior.count==4 && !prior.scratch_words);
    --batch.ids.size;
    CHECK(!validate(crossing,batch,prior) && prior.count==4);
    ++batch.ids.size;
    --batch.query.size;
    CHECK(!validate(crossing,batch,prior) && prior.count==4);

    for (auto policy : {internal,ordered,ordered_internal}) {
        const Request r{policy,end-1,1,limit,89};
        const size_t words = policy==internal ? 2052+end : policy==ordered ? 2568 : 0;
        const Buffers<uint16_t> good{{q,512},{w,4},{k,end*128},
                                     {scores,end},{ids,2048},{words ? scratch : nullptr,words}};
        Plan p;
        CHECK(validate(r,good,p) && p.scratch_words==words);
        auto bad = [&](auto b) {
            CHECK(!validate(r,b,p));
            CHECK(p.count==1 && p.scratch_words==words && p.tiles[0].stride()==end);
        };
        auto b=good; --b.query.size; bad(b);
        b=good; --b.weights.size; bad(b);
        b=good; --b.cache.size; bad(b);
        b=good; --b.scores.size; bad(b);
        b=good; --b.ids.size; bad(b);
        if (words) {
            b=good; --b.scratch.size; bad(b);
            b=good; b.scratch.data=nullptr; bad(b);
        }
        b=good; b.ids.data=nullptr; bad(b);
        b=good; ++b.query.data; bad(b);
        b=good; ++b.cache.data; bad(b);
        b=good; b.scores.size=SIZE_MAX; bad(b);
        b=good; b.ids.data=reinterpret_cast<int32_t*>(scores+1); bad(b);
        if (policy==internal) { b=good; ++b.scratch.data; bad(b); }
        CHECK(validate({policy,2047,1,limit,89},good,p) && !p.count);
        CHECK(scores[0]==7 && ids[0]==-77 && scratch[0]==99);
    }
}
} // namespace

int main() {
    boundaries();
    sizing();
    tiles();
    storage();
}
