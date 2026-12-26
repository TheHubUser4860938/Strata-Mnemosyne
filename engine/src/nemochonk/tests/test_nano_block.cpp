#include "nc_nano_block.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::nemochonk;
using namespace strata::nemochonk::nano;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"failed %d: %s\n",__LINE__,#x); std::abort(); } } while (0)

namespace {
struct Marker : WeightSource {
    bool readable = true;
    mutable uint64_t calls = 0;
    uint64_t size() const override { return 1ull<<40; }
    const uint8_t* base() const override { return nullptr; }
    bool read_at(uint64_t off, void* dst, size_t n) const override {
        ++calls;
        if (!readable || off>size() || n>size()-off) return false;
        auto* p = static_cast<uint8_t*>(dst);
        for (size_t i=0; i<n; ++i) p[i]=uint8_t(((off+i)>>11) ^ ((off+i)>>5) ^ (off+i));
        return true;
    }
};

using C = WeightCodec;
const std::string a="layers.0.attention.", f="layers.1.ffn.ffn.";
const std::string keys[]={"wq","wk","wv","wo_gate","w_decay","w_beta"};
const int lanes[]={3072,9216,4608,1536,24,72};
const int starts[]={0,3072,12288,16896,18432,18456};
const std::string conv[]={"q_conv1d","k_conv1d","v_conv1d"};

ModelPlan fixture(const std::shared_ptr<Marker>& source, bool fused, bool compressed) {
    ModelPlan p;
    p.layer_ids={0,1,5};
    p.moe_ids={5};
    uint64_t offset = 7;
    auto put=[&](const std::string& key, C code, int rows, int columns=0) {
        TensorView t;
        t.codec=code;
        t.fwht128=code==C::S8_K;
        t.shape={rows};
        if (columns) t.shape.push_back(columns);
        const uint64_t count=uint64_t(rows)*(columns?columns:1);
        const auto bytes=code==C::S8_K ? count/256*262 : count*(code==C::F32 ? 4 : 2);
        t.values={source,offset,bytes};
        CHECK(t.valid() && p.tensors.emplace(key,t).second);
        offset+=bytes+13;
    };
    C matrix=compressed?C::S8_K:C::BF16;
    C small=compressed?C::F32:C::BF16;
    put("tok_embeddings.weight",matrix,262144,3072);
    for (std::string prefix: {"layers.0.attention","layers.1.ffn"}) {
        put(prefix+"_norm.weight",small,3072);
        put(prefix+"_connection.reader.read_logit",small,3);
        put(prefix+"_connection.writer.write_logit",small,3);
        put(prefix+"_connection.writer.discount.retention_logit",small,3);
    }
    if (fused) {
        put(a+"w_gdp_in.weight",matrix,18528,3072);
        put(a+"w_conv1d.weight",C::BF16,16896,4);
    } else {
        for (int i=0;i<6;++i) put(a+keys[i]+".weight",matrix,lanes[i],3072);
        for (int i=0;i<3;++i) put(a+conv[i]+".weight",C::BF16,lanes[i],4);
    }
    put(a+"decay.A_log",small,24);
    put(a+"decay.dt_bias",small,24);
    put(a+"o_norm.weight",small,1536);
    put(a+"wo.weight",matrix,3072,1536);
    put(f+"w1.weight",matrix,12288,3072);
    put(f+"w2.weight",matrix,3072,12288);
    if (!compressed) {
        put(f+"w1.qscale_weight",C::F32,12288,96);
        put(f+"w2.qscale_weight",C::F32,3072,384);
    }
    return p;
}

void test_valid(bool fused, bool compressed) {
    auto owner=std::make_shared<Marker>();
    auto p=fixture(owner,fused,compressed);
    std::string err="stale";
    auto b=bind_gdp_dense(p,0,err);
    CHECK(b && err.empty() && b->mixer_id==0 && b->ffn_id==1);
    auto same=[&](const TensorView& t,const std::string& name){
        const auto& r=p.tensors.at(name);
        CHECK(t.valid() && t.values.source==owner && t.values.offset==r.values.offset &&
              t.values.bytes==r.values.bytes && t.shape==r.shape && t.codec==r.codec && t.fwht128==r.fwht128);
    };
    for (int i=0;i<2;++i) {
        const auto& w=i?b->ffn:b->mixer;
        const std::string name=i?"layers.1.ffn":"layers.0.attention";
        same(w.norm,name+"_norm.weight");
        same(w.read,name+"_connection.reader.read_logit");
        same(w.write,name+"_connection.writer.write_logit");
        same(w.retention,name+"_connection.writer.discount.retention_logit");
    }
    for (int i=0;i<6;++i) {
        const auto& t=b->gdp.in[i].weight;
        CHECK(!b->gdp.in[i].qscale);
        const auto& src=p.tensors.at(a+(fused?"w_gdp_in":keys[i])+".weight");
        const uint64_t stride=compressed?3144:6144;
        CHECK(t.valid() && t.codec==src.codec && t.values.source==owner && t.fwht128==compressed &&
              t.values.offset==src.values.offset+(fused?starts[i]*stride:0) &&
              t.values.bytes==lanes[i]*stride && t.shape==std::vector<int64_t>({lanes[i],3072}));
        if (i<3) {
            const auto& c=b->gdp.conv[i];
            const auto& raw=p.tensors.at(a+(fused?"w_conv1d":conv[i])+".weight");
            CHECK(c.valid() && c.codec==C::BF16 && c.shape==std::vector<int64_t>({lanes[i],4}) &&
                  c.values.source==owner && c.values.offset==raw.values.offset+(fused?starts[i]*8:0) &&
                  c.values.bytes==uint64_t(lanes[i])*8);
        }
    }
    same(b->gdp.out.weight,a+"wo.weight");
    same(b->gdp.o_norm,a+"o_norm.weight");
    same(b->gdp.a_log,a+"decay.A_log");
    same(b->gdp.dt_bias,a+"decay.dt_bias");
    same(b->w1.weight,f+"w1.weight");
    same(b->w2.weight,f+"w2.weight");
    CHECK(bool(b->w1.qscale)==!compressed && bool(b->w2.qscale)==!compressed);
    if (!compressed) {
        same(*b->w1.qscale,f+"w1.qscale_weight");
        same(*b->w2.qscale,f+"w2.qscale_weight");
    }
    auto table=bind_embeddings(p,err);
    CHECK(table && err.empty() && owner->calls==0);
    same(*table,"tok_embeddings.weight");
    p={};
    const int ids[]={0,1,127,128,4095,32768,65535,131071,262143,1,0};
    const size_t stride=compressed?3144:6144;
    std::vector<uint8_t> dest(11*stride+2,0x5a);
    auto gather=[&](const int* tokens, size_t n,size_t bytes){
        err="stale";
        bool ok=gather_embeddings(*table,tokens,n,dest.data()+1,bytes,err);
        CHECK(ok==err.empty());
        return ok;
    };
    for (int bad:{-1,262144,std::numeric_limits<int>::max()}) {
        int input[]={0,bad};
        CHECK(!gather(input,2,2*stride));
    }
    CHECK(!gather(nullptr,1,stride) && !gather(ids,0,0) && !gather(ids,1,stride+1) &&
          !gather(ids,1,stride-1) && !gather(ids,SIZE_MAX,0) && owner->calls==0);
    CHECK(!gather_embeddings(*table,ids,1,nullptr,stride,err) && !err.empty() && owner->calls==0);
    CHECK(std::all_of(dest.begin(),dest.end(),[](int v){return v==0x5a;}));
    owner->readable=false;
    CHECK(!gather(ids,1,stride) && owner->calls==1);
    owner->readable=true;
    CHECK(gather(ids,11,11*stride) && owner->calls==12);
    CHECK(dest.front()==0x5a && dest.back()==0x5a);
    for (int row=0;row<11;++row) for (size_t j=0;j<stride;++j) {
        uint64_t pos=7+stride*ids[row]+j;
        CHECK(dest[1+stride*row+j]==uint8_t((pos>>11)^(pos>>5)^pos));
    }
    std::weak_ptr<Marker> weak=owner;
    owner.reset();
    table.reset();
    CHECK(!weak.expired());
    b.reset();
    CHECK(weak.expired());
}

void test_invalid() {
    auto marker=std::make_shared<Marker>();
    auto split=fixture(marker,false,false), packed=fixture(marker,true,true);
    std::string err;
    auto reject=[&](const ModelPlan& p, size_t index=0) {
        err.clear();
        CHECK(!bind_gdp_dense(p,index,err) && !err.empty() && marker->calls==0);
    };
    reject(packed,SIZE_MAX); reject(split,1); reject(packed,2);
    auto p=split;
    p.layer_ids.clear(); reject(p);
    p=split; p.moe_ids={0}; reject(p);
    p=split; p.moe_ids={1}; reject(p);
    p=split; p.layer_ids={0,0}; reject(p);
    for (const auto* layout:{&split,&packed}) {
        for (const auto& kv:layout->tensors) {
            auto key=kv.first;
            if (key=="tok_embeddings.weight" || key.find(".qscale_weight")!=std::string::npos) continue;
            p=*layout; p.tensors.erase(key); reject(p);
            p=*layout; p.tensors.at(key).values.bytes--; reject(p);
        }
    }
    p=packed; p.tensors[a+"wq.weight"]=split.tensors.at(a+"wq.weight"); reject(p);
    p=packed; p.tensors[a+"v_conv1d.weight"]=split.tensors.at(a+"v_conv1d.weight"); reject(p);
    p=packed; p.tensors[f+"w1.qscale_weight"]=split.tensors.at(f+"w1.qscale_weight"); reject(p);
    p=split; p.tensors[f+"w2.qscale_weight"].shape={384,3072}; reject(p);
    p=split; p.tensors[a+"wo.weight"].shape={1536,3072}; reject(p);
    p=split; p.tensors[a+"wk.weight"].fwht128=true; reject(p);
    p=split; p.tensors[f+"w1.weight"].codec=C::F16; reject(p);
    p=packed; p.tensors[a+"w_gdp_in.weight"].fwht128=false;
    auto b=bind_gdp_dense(p,0,err); CHECK(b && !b->gdp.in[5].weight.fwht128);
    p=packed;
    auto& mat=p.tensors.at(f+"w1.weight");
    mat.tail={marker,mat.values.offset+mat.values.bytes,1};
    CHECK(mat.valid()); reject(p);
    p=split; p.tensors.erase("tok_embeddings.weight"); CHECK(!bind_embeddings(p,err) && !err.empty());
    for (int bad=0;bad<4;++bad) {
        p=split;
        auto& t=p.tensors.at("tok_embeddings.weight");
        if (bad==0) t.shape={3072,262144};
        if (bad==1) t.codec=C::F16;
        if (bad==2) t.fwht128=true;
        if (bad==3) t.values.bytes--;
        CHECK(!bind_embeddings(p,err) && !err.empty());
        uint8_t tmp[6144]; int id=1;
        CHECK(!gather_embeddings(t,&id,1,tmp,sizeof(tmp),err) && !err.empty() && !marker->calls);
    }
}
}  // namespace

int main() {
    test_valid(false,false); test_valid(true,true); test_valid(true,false); test_valid(false,true);
    std::puts("PASS split/fused x BF16/S8_K, owner and exact gathered rows");
    test_invalid();
    std::puts("PASS projection, connection, scale, shape and token refusals");
}
