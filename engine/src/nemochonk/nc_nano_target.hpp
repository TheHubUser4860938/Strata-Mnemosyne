// Immutable Nano target operands in execution order. No device placement,
// mutable state, or knowledge of the file that supplied each view.
#pragma once

#include "nc_nano_block.hpp"
#include <cmath>
#include <variant>

namespace strata::nemochonk::nano {

constexpr int attention_heads = 16, attention_dim = 256;
constexpr int index_heads = 4, index_dim = 128;
constexpr int experts = 512, routes = 10, latent = 768, intermediate = 4096;

// Unit normalization must be specified explicitly. A missing learned
// vector is not permission to replace it with ones.
enum class LatentNorm { Learned, Unit };

struct Dsa {
    Linear q, k, v, out;
    Linear index_q, index_k, index_weights;
    TensorView q_norm, q_bias, k_norm, k_bias;
};

struct Dense {
    int id;
    WideConnection connection;
    Linear w1, w2;
};

struct Moe {
    int slot;  // ordinal in ModelPlan::moe_ids, not a block or layer ID
    WideConnection connection;
    TensorView shortcut_read, shortcut_norm, bias;
    Linear gate, down, up, shared1, shared2;
    std::optional<TensorView> latent_norm;
};

struct Block {
    int id, state;  // sublayer ID, ordinal within the mixer's own state pool
    WideConnection connection;
    std::variant<Gdp,Dsa> mixer;
    std::variant<std::monostate,Dense,Moe> ffn;
};

struct Target {
    std::shared_ptr<const ModelPlan> weights;
    TensorView embeddings, readout, norm;
    std::vector<Block> blocks;
    Linear head;
};

namespace binding {

inline bool dsa(Binder& b, Dsa& x, const std::string& a) {
    const auto j = a + "indexer.";
    if (b.plan.find(a+"w_gdp_in.weight") || b.plan.find(a+"decay.A_log") ||
        b.plan.find(a+"w_conv1d.weight") || b.plan.find(a+"q_conv1d.weight"))
        return b.fail(a);
    return b.linear(x.q, a+"wq", attention_heads*attention_dim, hidden) &&
           b.linear(x.k, a+"wk", attention_dim, hidden) &&
           b.linear(x.v, a+"wv", attention_dim, hidden) &&
           b.linear(x.out, a+"wo", hidden, attention_heads*attention_dim) &&
           b.linear(x.index_q, j+"wq_b", index_heads*index_dim, hidden) &&
           b.linear(x.index_k, j+"wk", index_dim, hidden) &&
           b.linear(x.index_weights, j+"weights_proj", index_heads, hidden) &&
           b.vector(x.q_norm, j+"q_input_norm.weight", hidden) &&
           b.vector(x.q_bias, j+"q_input_norm.bias", hidden) &&
           b.vector(x.k_norm, j+"k_norm.weight", index_dim) &&
           b.vector(x.k_bias, j+"k_norm.bias", index_dim);
}

inline bool gdp(Binder& b, Gdp& x, const std::string& a) {
    if (b.plan.find(a+"indexer.wk.weight") || b.plan.find(a+"indexer.wq_b.weight"))
        return b.fail(a);
    return b.projections(x, a) &&
           b.vector(x.a_log, a+"decay.A_log", heads) &&
           b.vector(x.dt_bias, a+"decay.dt_bias", heads) &&
           b.vector(x.o_norm, a+"o_norm.weight", dg) &&
           b.linear(x.out, a+"wo", hidden, dg);
}

inline bool moe(Binder& b, Moe& x, const std::string& p, LatentNorm mode) {
    const auto norm = p+"routed_expert_norm.weight";
    if (mode == LatentNorm::Learned) {
        if (!b.vector(x.latent_norm.emplace(), norm, latent)) return false;
    } else if (mode != LatentNorm::Unit || b.plan.find(norm)) {
        return b.fail(norm);
    }
    return b.connection(x.connection, p+"ffn") &&
           b.vector(x.shortcut_read, p+"shortcut_moe_reader.read_logit", residuals) &&
           b.vector(x.shortcut_norm, p+"shortcut_moe_pre_norm.weight", hidden) &&
           b.vector(x.bias, p+"router_biases", experts) &&
           b.linear(x.gate, p+"gate", experts, hidden) &&
           b.linear(x.down, p+"routed_expert_down_proj", latent, hidden) &&
           b.linear(x.up, p+"routed_expert_up_proj", hidden, latent) &&
           b.linear(x.shared1, p+"shared_experts.w1", intermediate, hidden) &&
           b.linear(x.shared2, p+"shared_experts.w2", hidden, intermediate);
}

inline bool expert_side(const TensorView& t, int n, int k) {
    if (t.fwht128 || t.shape.size()!=2 || t.shape[0]!=n || t.shape[1]!=k || !t.valid())
        return false;
    switch (t.codec) {
        case WeightCodec::MXFP4_OCP:
        case WeightCodec::S3_K:
        case WeightCodec::S2_E8P: return true;
        default: return false;
    }
}

inline bool expert_table(Binder& b) {
    const auto& p = b.plan;
    const auto& prior = p.routing_prior;
    if (p.experts_per_layer != experts || p.experts.size()!=28*experts ||
        (!prior.empty() && prior.size()!=p.experts.size())) return b.fail("expert table");
    bool e8p = false;
    for (size_t i=0; i<p.experts.size(); ++i) {
        const auto& x = p.experts[i];
        if (x.raw_flags>3 || (!prior.empty() && !std::isfinite(prior[i])) ||
            !expert_side(x.w1, intermediate, latent) || !expert_side(x.w2, latent, intermediate))
            return b.fail("expert ordinal "+std::to_string(i));
        e8p |= x.w1.codec==WeightCodec::S2_E8P || x.w2.codec==WeightCodec::S2_E8P;
    }
    if (e8p) {
        const auto* t = p.find("sq.e8p_tables");
        if (!t || t->codec!=WeightCodec::U8 || t->shape!=std::vector<int64_t>{256,8} ||
            t->fwht128 || !t->tail.absent() || !t->valid()) return b.fail("sq.e8p_tables");
    }
    return true;
}

}  // namespace binding

// Supported 95B topology. A dense '-' has a separate storage ID, but
// an 'E' shares the preceding mixer's ID and leaves a gap in storage.
constexpr char target_layers[] =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
static_assert(sizeof(target_layers)==73);

inline std::optional<Target> bind_target(std::shared_ptr<const ModelPlan> weights,
                                         LatentNorm mode, std::string& err) {
    if (!weights || weights->layer_ids.size()!=44 || weights->moe_ids.size()!=28) {
        err = "expected Nano target sublayers and MoE slots";
        return std::nullopt;
    }
    Target t;
    t.weights = std::move(weights);
    const auto& p = *t.weights;
    binding::Binder bind{p,err};
    auto embeddings = bind_embeddings(p,err);
    if (!embeddings) return std::nullopt;
    if (p.find("tok_embeddings.qscale_weight")) {
        bind.fail("tok_embeddings.qscale_weight");
        return std::nullopt;
    }
    t.embeddings = *embeddings;
    t.blocks.reserve(40);
    int gdp = 0, dsa = 0, slot = 0;
    size_t layer = 0;
    for (int id=0; target_layers[id]; ++id) {
        const auto base = "layers."+std::to_string(id)+".";
        const bool dense_layer = target_layers[id]=='-';
        const bool routed = target_layers[id+1]=='E';
        if (layer >= p.layer_ids.size() || p.layer_ids[layer++] != id ||
            bool(p.find(base+"attention_norm.weight")) == dense_layer ||
            bool(p.find(base+"ffn_norm.weight")) != (dense_layer || routed) ||
            bool(p.find(base+"gate.weight")) != routed ||
            bool(p.find(base+"ffn.ffn.w1.weight")) != dense_layer) {
            bind.fail(base+"layout");
            return std::nullopt;
        }
        if (dense_layer) {
            auto& f = t.blocks.back().ffn.emplace<Dense>();
            f.id = id;
            if (!bind.connection(f.connection, base+"ffn") ||
                !bind.linear(f.w1, base+"ffn.ffn.w1", dense, hidden) ||
                !bind.linear(f.w2, base+"ffn.ffn.w2", hidden, dense)) return std::nullopt;
            continue;
        }
        auto& b = t.blocks.emplace_back();
        b.id = id;
        if (!bind.connection(b.connection, base+"attention")) return std::nullopt;
        const auto a = base+"attention.";
        if (target_layers[id]=='M') {
            b.state = gdp++;
            if (!binding::gdp(bind, std::get<Gdp>(b.mixer), a)) return std::nullopt;
        } else {
            b.state = dsa++;
            if (!binding::dsa(bind, b.mixer.emplace<Dsa>(), a)) return std::nullopt;
        }
        if (routed) {
            if (size_t(slot) >= p.moe_ids.size() || p.moe_ids[slot] != id) {
                bind.fail(base+"MoE order");
                return std::nullopt;
            }
            auto& x = b.ffn.emplace<Moe>();
            x.slot = slot++;
            if (!binding::moe(bind, x, base, mode)) return std::nullopt;
            ++id;
        }
    }
    if (!bind.vector(t.readout, "wide_residual_readout.read_logit", residuals) ||
        !bind.vector(t.norm, "norm.weight", hidden) ||
        !bind.linear(t.head, "output", vocabulary, hidden) ||
        !binding::expert_table(bind)) return std::nullopt;
    err.clear();
    return t;
}

}  // namespace strata::nemochonk::nano
