// Metadata only. Bind a complete target first, then a separate built-in head.
#include "nc_nano_mtp_plan.hpp"
#include "nc_nano_forward.hpp"
#include "nc_st_plan.hpp"
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <utility>

using namespace strata::nemochonk;
using namespace strata::nemochonk::nano;

namespace {
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::abort(); } } while (0)
using C = WeightCodec;
const std::string layer = "mtp_layers.0.", attn = layer+"attention.", idx = attn+"indexer.";
const std::string shortcut = layer+"shortcut_moe_pre_norm.weight", bias = layer+"router_biases";

struct Shard final : WeightSource {
    uint64_t size() const override { return 1ULL << 40; }
    const uint8_t* base() const override { return nullptr; }
    bool read_at(uint64_t, void*, size_t) const override { std::abort(); }
};

struct Fixture {
    std::shared_ptr<Shard> shards[2]{std::make_shared<Shard>(), std::make_shared<Shard>()};
    uint64_t next[2]{(1ULL << 32)+7, (1ULL << 32)+7};
    std::shared_ptr<ModelPlan> p = std::make_shared<ModelPlan>();
    NcConfig cfg;
    Target target;

    void put(const std::string& key, int rows, int cols=0, C codec=C::BF16, int shard=0) {
        TensorView t;
        t.codec = codec;
        t.shape = {rows};
        if (cols) t.shape.push_back(cols);
        const auto bytes = uint64_t(rows)*(cols ? cols : 1)*(codec==C::U8 ? 1 : codec==C::BF16 ? 2 : 4);
        t.values = {shards[shard], next[shard], bytes};
        next[shard] += bytes;
        CHECK(t.valid() && p->tensors.emplace(key, std::move(t)).second);
    }
    void connection(const std::string& base) {
        put(base+"_norm.weight", 3072);
        put(base+"_connection.reader.read_logit", 3);
        put(base+"_connection.writer.write_logit", 3);
        put(base+"_connection.writer.discount.retention_logit", 3);
    }
    void dsa(const std::string& a) {
        put(a+"wq.weight", 4096, 3072);
        put(a+"wk.weight", 256, 3072);
        put(a+"wv.weight", 256, 3072);
        put(a+"wo.weight", 3072, 4096);
        put(a+"indexer.wq_b.weight", 512, 3072);
        put(a+"indexer.wk.weight", 128, 3072);
        put(a+"indexer.weights_proj.weight", 4, 3072);
        put(a+"indexer.q_input_norm.weight", 3072);
        put(a+"indexer.q_input_norm.bias", 3072);
        put(a+"indexer.k_norm.weight", 128);
        put(a+"indexer.k_norm.bias", 128);
    }
    void moe(const std::string& base, bool draft) {
        if (!draft) put(base+"shortcut_moe_reader.read_logit", 3);
        put(base+"shortcut_moe_pre_norm.weight", 3072);
        put(base+"gate.weight", 512, 3072);
        put(base+"router_biases", 512, 0, C::F32);
        put(base+"shared_experts.w1.weight", 4096, 3072);
        put(base+"shared_experts.w2.weight", 3072, 4096);
        put(base+"routed_expert_down_proj.weight", 768, 3072);
        put(base+"routed_expert_norm.weight", 768);
        put(base+"routed_expert_up_proj.weight", 3072, 768);
        for (int i=0; i<512; ++i) {
            const auto e = base+"experts."+std::to_string(i);
            // Out of slab order. Both sides can straddle physical shards.
            put(e+".w2.weight", 768, 2048, C::U8, 1);
            put(e+".w1.weight_scale", 4096, 24, C::U8, 1);
            put(e+".w2.weight_scale", 768, 128, C::U8);
            put(e+".w1.weight", 4096, 384, C::U8);
            if (!draft) {
                auto& x = p->experts.emplace_back();
                CHECK(st_plan::planar_side(*p, e+".w1.weight", 4096, 768, x.w1));
                CHECK(st_plan::planar_side(*p, e+".w2.weight", 768, 4096, x.w2));
            }
        }
    }
    Fixture() {
        cfg.has_mtp = cfg.mtp_shortcut_moe = cfg.use_load_balancing_bias = true;
        cfg.router_bias_in_score_space = true;
        cfg.hybrid_layer_pattern = target_layers;
        p->experts_per_layer = 512;
        put("tok_embeddings.weight", 262144, 3072);
        for (int id=0; target_layers[id]; ++id) {
            if (target_layers[id]=='E') continue;
            p->layer_ids.push_back(id);
            const auto base = "layers."+std::to_string(id)+".";
            if (target_layers[id]=='-') {
                connection(base+"ffn");
                put(base+"ffn.ffn.w1.weight", 12288, 3072);
                put(base+"ffn.ffn.w2.weight", 3072, 12288);
                continue;
            }
            connection(base+"attention");
            const auto a = base+"attention.";
            if (target_layers[id]=='*') dsa(a);
            else {
                const char* names[]{"wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"};
                for (size_t i=0; i<6; ++i) put(a+names[i]+".weight", projection_rows[i], 3072);
                put(a+"q_conv1d.weight", 3072, 4);
                put(a+"k_conv1d.weight", 9216, 4);
                put(a+"v_conv1d.weight", 4608, 4);
                put(a+"decay.A_log", 24);
                put(a+"decay.dt_bias", 24);
                put(a+"o_norm.weight", 1536);
                put(a+"wo.weight", 3072, 1536);
            }
            if (target_layers[id+1]=='E') {
                p->moe_ids.push_back(id);
                connection(base+"ffn");
                moe(base, false);
            }
        }
        put("wide_residual_readout.read_logit", 3);
        put("norm.weight", 3072);
        put("output.weight", 262144, 3072);
        p->routing_prior.assign(28*512, .125f);
        std::string err;
        {
            auto plain = bind_target(p, LatentNorm::Learned, err);
            CHECK(plain && err.empty());
            CHECK(!bind_mtp(*plain, cfg, err) && !err.empty());
        }
        put("mtp_norm_e.weight", 3072);
        put("mtp_norm_h.weight", 3072, 0, C::F32);
        put("mtp_linear.weight", 3072, 6144);
        put("mtp_linear.qscale_weight", 3072, 192, C::F32);
        put("mtp_norm.weight", 3072);
        put(layer+"attention_norm.weight", 3072);
        put(layer+"ffn_norm.weight", 3072);
        dsa(attn);
        put(idx+"wq_b.qscale_weight", 512, 96, C::F32);
        moe(layer, true);
        put(layer+"shared_experts.w2.qscale_weight", 3072, 128, C::F32);
        auto t = bind_target(p, LatentNorm::Learned, err);
        CHECK(t && err.empty() && ordered_blocks(t->blocks));
        target = std::move(*t);
    }
};

void same(const WeightSpan& a, const WeightSpan& b) {
    CHECK(a.valid() && a.source==b.source && a.offset==b.offset && a.bytes==b.bytes);
}

void verify(const MtpPlan& m) {
    const auto& raw = m.weights->tensors;
    const auto check = [&](const TensorView& t, const std::string& key) {
        const auto& src = raw.at(key);
        CHECK(t.valid() && t.shape==src.shape && t.codec==src.codec && !t.fwht128 && t.tail.absent());
        same(t.values, src.values);
    };
    const auto linear = [&](const Linear& w, const std::string& key) {
        check(w.weight, key+".weight");
        CHECK(bool(w.qscale)==bool(raw.count(key+".qscale_weight")));
        if (w.qscale) check(*w.qscale, key+".qscale_weight");
    };
    check(m.embeddings, "tok_embeddings.weight");
    linear(m.head, "output");
    check(m.norm_e, "mtp_norm_e.weight");
    check(m.norm_h, "mtp_norm_h.weight");
    linear(m.linear, "mtp_linear");
    check(m.final_norm, "mtp_norm.weight");
    check(m.attn_norm, layer+"attention_norm.weight");
    check(m.ffn_norm, layer+"ffn_norm.weight");
    linear(m.dsa.q, attn+"wq");
    linear(m.dsa.k, attn+"wk");
    linear(m.dsa.v, attn+"wv");
    linear(m.dsa.out, attn+"wo");
    linear(m.dsa.index_q, idx+"wq_b");
    linear(m.dsa.index_k, idx+"wk");
    linear(m.dsa.index_weights, idx+"weights_proj");
    check(m.dsa.q_norm, idx+"q_input_norm.weight");
    check(m.dsa.q_bias, idx+"q_input_norm.bias");
    check(m.dsa.k_norm, idx+"k_norm.weight");
    check(m.dsa.k_bias, idx+"k_norm.bias");
    CHECK(m.shortcut_norm && m.bias && m.router_bias_in_score_space);
    check(*m.shortcut_norm, shortcut);
    check(*m.bias, bias);
    linear(m.gate, layer+"gate");
    linear(m.shared1, layer+"shared_experts.w1");
    linear(m.shared2, layer+"shared_experts.w2");
    linear(m.down, layer+"routed_expert_down_proj");
    check(m.latent_norm, layer+"routed_expert_norm.weight");
    linear(m.up, layer+"routed_expert_up_proj");
    CHECK(m.experts.size()==512);
    for (size_t i=0; i<512; ++i) {
        const auto& x = m.experts[i];
        const auto info = slab_info(x);
        CHECK(info && !x.raw_flags && !info->flags && info->w1==C::MXFP4_OCP && info->w2==info->w1);
        CHECK(info->w2off==1671168 && info->bytes==3342336);
        const auto e = layer+"experts."+std::to_string(i);
        same(x.w1.values, raw.at(e+".w1.weight").values);
        same(x.w1.scales, raw.at(e+".w1.weight_scale").values);
        same(x.w2.values, raw.at(e+".w2.weight").values);
        same(x.w2.scales, raw.at(e+".w2.weight_scale").values);
    }
}

void mutations(Fixture& f) {
    auto& t = f.target;
    auto& cfg = f.cfg;
    auto& raw = f.p->tensors;
    std::string err;
    const auto refuse = [&] {
        err.clear();
        CHECK(!bind_mtp(t, cfg, err) && !err.empty());
    };
    const auto bad = [&](auto& field, auto replacement) {
        auto old = std::exchange(field, std::move(replacement));
        refuse();
        field = std::move(old);
    };
    bad(t.weights, std::shared_ptr<const ModelPlan>{});
    bad(t.weights, std::shared_ptr<const ModelPlan>(std::shared_ptr<ModelPlan>{}, f.p.get()));
    bad(t.head.weight, TensorView{});
    bad(t.head.qscale, std::optional<TensorView>{raw.at("mtp_linear.qscale_weight")});
    bad(t.embeddings, t.head.weight);
    bad(t.head.weight.values.source, std::shared_ptr<const WeightSource>(f.shards[1], f.shards[0].get()));
    bad(cfg.is_gguf, true);
    bad(cfg.has_mtp, false);
    bad(cfg.mtp_n_layers, 2);
    bad(cfg.mtp_is_moe, false);
    bad(cfg.dim, 6144);
    bad(cfg.n_kv_heads, 2);
    bad(cfg.dsa_n_heads, 8);
    bad(cfg.mtp_dsa_head_dim, 64);
    bad(cfg.mtp_dsa_topk, 1024);
    bad(cfg.num_experts, 511);
    bad(cfg.num_experts_per_tok, 9);
    bad(cfg.expert_latent_dim, 1536);
    bad(f.p->experts_per_layer, 511);
    bad(f.p->experts.back().raw_flags, uint16_t(3));
    const auto last = layer+"experts.511.w2.weight", first = layer+"experts.0.w1.weight";
    for (const auto& key : {std::string("output.weight"), std::string("mtp_linear.weight"),
                            layer+"routed_expert_norm.weight", idx+"k_norm.bias", shortcut, bias,
                            first, first+"_scale", last, last+"_scale"}) {
        auto node = raw.extract(key);
        CHECK(node);
        refuse();
        CHECK(raw.insert(std::move(node)).inserted);
    }
    // Same plane count, but one valid ordinal has been replaced by an alias.
    auto renamed = raw.extract(last);
    renamed.key() = layer+"experts.0511.w2.weight";
    CHECK(raw.insert(std::move(renamed)).inserted);
    refuse();
    renamed = raw.extract(layer+"experts.0511.w2.weight");
    renamed.key() = last;
    CHECK(raw.insert(std::move(renamed)).inserted);
    for (const auto& key : {layer+"experts.512.w1.weight", layer+"experts.00.w1.weight",
                            layer+"shortcut_moe_reader.read_logit", layer+"ffn_connection.reader.read_logit",
                            std::string("mtp_layers.1.ffn_norm.weight")}) {
        f.put(key, 3);
        refuse();
        raw.erase(key);
    }
    bad(raw.at("mtp_linear.weight").shape, std::vector<int64_t>{6144,3072});
    bad(raw.at(layer+"gate.weight").values.offset, UINT64_MAX);
    bad(raw.at(attn+"wk.weight").codec, C::F16);
    auto packed = raw.at(attn+"wq.weight");
    packed.codec = C::S8_K;
    packed.values.bytes = uint64_t(4096)*3072/256*262;
    CHECK(packed.valid());
    bad(raw.at(attn+"wq.weight"), packed);
    bad(raw.at("mtp_linear.qscale_weight").shape, std::vector<int64_t>{192,3072});
    bad(raw.at(idx+"wq_b.qscale_weight").codec, C::I32);
    bad(raw.at(first).shape, std::vector<int64_t>{768,2048});
    bad(raw.at(last).fwht128, true);
    bad(raw.at(last+"_scale").codec, C::BF16);
    bad(raw.at(last+"_scale").shape, std::vector<int64_t>{4096,24});
    bad(raw.at(last+"_scale").values.bytes, 98303);
    bad(raw.at(first).values.offset, f.shards[0]->size()-1572863);
    bad(raw.at(first).values.source, std::shared_ptr<const WeightSource>(std::shared_ptr<Shard>{}, f.shards[0].get()));
    bad(raw.at(first).values.source, std::shared_ptr<const WeightSource>(f.shards[1], f.shards[0].get()));
    bad(raw.at(first).tail, WeightSpan{f.shards[0], raw.at(first).values.offset+1572864, 16});
    bad(raw.at(first+"_scale").values, raw.at(first).values.slice(1,98304));
    bad(raw.at(first).values, raw.at(layer+"experts.0.w2.weight").values);
    bad(raw.at(first).values, raw.at(last).values);
    bad(raw.at(last+"_scale").values, raw.at(first+"_scale").values);
    bad(raw.at(last).values, f.p->experts.front().w1.values);
    bad(raw.at("mtp_norm.weight").values, t.embeddings.values.slice(1,6144));
    bad(raw.at(attn+"wk.weight").values, raw.at(attn+"wv.weight").values);

    // Presence is not activation. Missing operands are legal only when disabled.
    cfg.mtp_shortcut_moe = false;
    cfg.router_bias_in_score_space = false;
    auto m = bind_mtp(t, cfg, err);
    CHECK(m && !m->shortcut_norm && m->bias && !m->router_bias_in_score_space && err.empty());
    cfg.router_bias_in_score_space = true;
    cfg.mtp_shortcut_moe = true;
    cfg.use_load_balancing_bias = false;
    m = bind_mtp(t, cfg, err);
    CHECK(m && m->shortcut_norm && !m->bias && err.empty());
    m.reset();
    cfg.mtp_shortcut_moe = false;
    auto sc = raw.extract(shortcut), rb = raw.extract(bias);
    m = bind_mtp(t, cfg, err);
    CHECK(m && !m->shortcut_norm && !m->bias && err.empty());
    m.reset();
    CHECK(raw.insert(std::move(sc)).inserted && raw.insert(std::move(rb)).inserted);
    cfg.mtp_shortcut_moe = cfg.use_load_balancing_bias = true;
}
} // namespace

int main() {
    std::weak_ptr<const ModelPlan> owner;
    std::weak_ptr<Shard> a, b;
    std::shared_ptr<const MtpPlan> m;
    {
        Fixture f;
        owner = f.p;
        a = f.shards[0];
        b = f.shards[1];
        const auto ids = f.p->moe_ids, layers = f.p->layer_ids;
        const auto prior = f.p->routing_prior;
        const auto* table = f.p->experts.data();
        const auto count = f.p->tensors.size();
        mutations(f);
        std::string err = "stale";
        auto result = bind_mtp(f.target, f.cfg, err);
        static_assert(std::is_const_v<std::remove_reference_t<decltype(*result)>>);
        CHECK(result && result->weights==f.p && err.empty());
        CHECK(f.p->moe_ids==ids && ids.size()==28 && f.p->layer_ids==layers && f.p->routing_prior==prior);
        CHECK(f.p->experts.size()==28*512 && f.p->experts.data()==table && !f.p->expert(28,0));
        CHECK(f.p->tensors.size()==count && ordered_blocks(f.target.blocks));
        same(result->embeddings.values, f.target.embeddings.values);
        same(result->head.weight.values, f.target.head.weight.values);
        m = std::move(result);
    }
    CHECK(!owner.expired() && !a.expired() && !b.expired());
    verify(*m);
    m.reset();
    CHECK(owner.expired() && a.expired() && b.expired());
    std::puts("PASS Nano built-in MTP views, metadata, 512 pairs, refusals and lifetime");
}
