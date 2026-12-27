// Host contract only. The callbacks stand in for submission, not for a model.
#include "nc_nano_dflash.hpp"
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

using namespace strata::nemochonk::nano;
using dflash::State;
static_assert(!std::is_copy_constructible_v<DFlash> && !std::is_move_constructible_v<DFlash>);
static_assert(DFlash::mask_id == 999 && DFlash::max_depth == 5);

namespace {
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"%d: %s\n",__LINE__,#x); std::exit(1); } } while (0)
int tags[2];
const auto stream = reinterpret_cast<CUstream_st*>(&tags[0]);
const auto other = reinterpret_cast<CUstream_st*>(&tags[1]);
constexpr size_t inputs = 16 * 3072, scores = 5 * 262144;
uint16_t x[inputs];
float logits[scores];
DFlash::Tokens block;

template<class Op> bool rejected(Op op) {
    try { op(); } catch (const std::runtime_error&) { return true; }
    return false;
}
void seed(State& s) {
    s.ingest(0,31,stream,0,[]{ return 31; });
    CHECK(s.kv_len()==31);
}
void body(State& s) {
    s.body(31,block,5,x,inputs,stream,31,[]{});
}
void fail() { throw std::runtime_error("submission failed"); }
} // namespace

int main() {
    block.fill(DFlash::mask_id);
    block[0] = 262143;
    for (int n : {0,-1,1048577,INT_MAX}) CHECK(rejected([&]{ State s(n,31,stream); }));
    for (int n : {0,-1,2049,INT_MAX}) CHECK(rejected([&]{ State s(37,n,stream); }));
    CHECK(rejected([]{ State s(37,31,nullptr); }));
    CHECK(dflash::contains(128,64,144,48));
    CHECK(!dflash::contains(128,64,144,49));
    CHECK(!dflash::contains(128,64,124,4));
    CHECK(!dflash::contains(128,64,128,SIZE_MAX));
    State s(37,31,stream);
    CHECK(s.tap_bytes(512)==31*5*3072*2);
    CHECK(rejected([&]{ (void)s.tap_bytes(30); }));
    for (int depth=1;depth<=5;++depth) {
        seed(s);
        s.body(31,block,depth,x,inputs,stream,31,[]{});
        const std::vector<int> ids(depth,2); // EOS is legal as a proposal, not an anchor
        CHECK(s.select(block[0],depth,logits,depth*262144,stream,31,[&]{ return ids; })==ids);
        CHECK(s.kv_len()==31); // only the next committed ingest can advance
        s.ingest(31,6,stream,31,[]{ return 37; });
        s.reset([]{});
        CHECK(s.kv_len()==0);
    }
    for (int n : {0,-1,32,INT_MAX}) {
        State a(37,31,stream);
        CHECK(rejected([&]{ a.ingest(0,n,stream,0,[]{ CHECK(false); return 0; }); }));
        CHECK(a.kv_len()==-1);
    }
    auto refuse_body = [](int pos,int depth,DFlash::Tokens ids,const void* ptr,size_t count,
                          CUstream_st* st,int kv,int context=37) {
        State a(context,31,stream);
        seed(a);
        CHECK(rejected([&]{ a.body(pos,ids,depth,ptr,count,st,kv,[]{ CHECK(false); }); }));
        CHECK(a.kv_len()==-1);
    };
    for (int id : {-1,2,999,262144}) {
        auto bad = block;
        bad[0] = id;
        refuse_body(31,5,bad,x,inputs,stream,31);
    }
    auto bad = block;
    bad[15] = 0;
    refuse_body(31,5,bad,x,inputs,stream,31);
    for (int d : {-1,0,6,INT_MAX}) refuse_body(31,d,block,x,inputs,stream,31);
    for (int pos : {-1,0,30,32,INT_MAX}) refuse_body(pos,5,block,x,inputs,stream,31);
    refuse_body(31,5,block,x,inputs,other,31);
    refuse_body(31,5,block,x,inputs,stream,30);
    refuse_body(31,5,block,x,inputs,stream,31,36);
    refuse_body(31,5,block,nullptr,inputs,stream,31);
    refuse_body(31,5,block,x,inputs-1,stream,31);
    refuse_body(31,5,block,x,SIZE_MAX,stream,31);
    refuse_body(31,5,block,reinterpret_cast<char*>(x)+1,inputs,stream,31);

    auto refuse_select = [](auto prepare,int id=block[0],int depth=5,const float* ptr=logits,
                            size_t count=scores,CUstream_st* st=stream,int kv=31) {
        State a(37,31,stream);
        seed(a);
        prepare(a);
        CHECK(rejected([&]{ (void)a.select(id,depth,ptr,count,st,kv,[]{
            CHECK(false); return std::vector<int>{};
        }); }));
        CHECK(a.kv_len()==-1);
    };
    refuse_select([](State&){}); // no body
    refuse_select([](State& a){ CHECK(rejected([&]{ a.body(31,block,5,x,inputs,stream,31,fail); })); });
    refuse_select([](State& a){ body(a); a.reset([]{}); seed(a); }); // same position, new sequence
    refuse_select([](State& a){ body(a); CHECK(rejected([&]{ body(a); })); });
    refuse_select([](State& a){
        body(a);
        (void)a.select(block[0],5,logits,scores,stream,31,[]{ return std::vector<int>(5,0); });
    });
    refuse_select([](State& a){
        body(a);
        CHECK(rejected([&]{ (void)a.select(block[0],5,logits,scores,stream,31,
            []() -> std::vector<int> { throw std::runtime_error("readback failed"); }); }));
    });
    refuse_select(body,0);
    refuse_select(body,block[0],4);
    refuse_select(body,block[0],5,nullptr);
    refuse_select(body,block[0],5,logits,scores-1);
    refuse_select(body,block[0],5,logits,scores,other);
    refuse_select(body,block[0],5,logits,scores,stream,32);
    for (int id : {-1,999,262144}) {
        State a(37,31,stream);
        seed(a);
        body(a);
        CHECK(rejected([&]{ (void)a.select(block[0],5,logits,scores,stream,31,
                                           [&]{ return std::vector<int>{0,1,2,3,id}; }); }));
        CHECK(a.kv_len()==-1);
    }
    seed(s);
    CHECK(rejected([&]{ s.ingest(31,7,stream,31,[]{ CHECK(false); return 38; }); }));
    CHECK(rejected([&]{ seed(s); }));
    State partial(1048576,2048,stream);
    CHECK(rejected([&]{ partial.ingest(0,2048,stream,0,[]{ return 2047; }); }));
    CHECK(partial.kv_len()==-1);
    CHECK(rejected([&]{ partial.reset([]{ CHECK(false); }); }));
}
