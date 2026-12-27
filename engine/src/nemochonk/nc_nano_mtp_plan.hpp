// Built-in Nano safetensors MTP operands. No wide residual, target MoE slot,
// placement or sequence state. The target itself need not outlive this plan.
#pragma once

#include "nc_nano_forward.hpp"
#include "nc_nano_slab.hpp"
#include "nc_st_plan.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace strata::nemochonk::nano {

struct MtpPlan {
    std::shared_ptr<const ModelPlan> weights;
    TensorView embeddings;
    Linear head;

    TensorView norm_e, norm_h;
    Linear linear;
    TensorView final_norm, attn_norm, ffn_norm;
    Dsa dsa;
    std::optional<TensorView> shortcut_norm, bias;
    bool router_bias_in_score_space;
    Linear gate, shared1, shared2, down, up;
    TensorView latent_norm;
    std::array<ExpertView, nano::experts> experts;
};

namespace binding {

// Native load_dsa and run_dsa_mixer use the target dimensions, not a
// separately shaped MTP indexer. Proposal depth is not a layer count.
inline bool mtp_layout(const NcConfig& c) {
    return !c.is_gguf && c.gguf_mtp_block==-1 && c.has_mtp && c.mtp_n_layers==1 && c.mtp_is_moe &&
           c.dim==hidden && c.vocab_size==vocabulary && !c.tied_embeddings &&
           c.n_heads==attention_heads && c.n_kv_heads==1 && c.head_dim==attention_dim &&
           c.dsa_n_heads==index_heads && c.dsa_head_dim==index_dim && c.dsa_topk==2048 &&
           c.mtp_dsa_n_heads==c.dsa_n_heads && c.mtp_dsa_head_dim==c.dsa_head_dim &&
           c.mtp_dsa_topk==c.dsa_topk && c.mtp_dsa_norm_eps==c.dsa_norm_eps &&
           c.num_experts==experts && c.num_experts_per_tok==routes && c.num_shared_experts==1 &&
           c.expert_latent_dim==latent && c.expert_hidden_dim==intermediate;
}

inline bool mtp_target(Binder& b, const Target& t) {
    const auto& p = b.plan;
    if (!ordered_blocks(t.blocks) || p.layer_ids.size()!=44 || p.moe_ids.size()!=28 ||
        p.experts_per_layer!=experts || p.experts.size()!=28*experts)
        return b.fail("MTP target roster");
    for (const auto& x : p.experts) {
        if (x.raw_flags || x.w1.codec!=WeightCodec::MXFP4_OCP || x.w2.codec!=WeightCodec::MXFP4_OCP)
            return b.fail("MTP target expert encoding");
    }
    // Only borrow the already-bound native inputs, never a lookalike from
    // another target. The shared OutputHead does not support a head qscale.
    const auto matches = [&](const TensorView& v, const char* name) {
        const auto* src = p.find(name);
        if (!src || v.codec!=WeightCodec::BF16 || v.codec!=src->codec || v.shape!=src->shape ||
            !v.values.source.use_count() || !matrix(v, vocabulary, hidden)) return false;
        const auto& a = v.values;
        const auto& s = src->values;
        return a.source==s.source && !a.source.owner_before(s.source) && !s.source.owner_before(a.source) &&
               a.offset==s.offset && a.bytes==s.bytes;
    };
    if (!matches(t.embeddings, "tok_embeddings.weight") || p.find("tok_embeddings.qscale_weight"))
        return b.fail("MTP target embeddings");
    if (!matches(t.head.weight, "output.weight") || t.head.qscale || p.find("output.qscale_weight"))
        return b.fail("MTP target head");
    return true;
}

// make_st_plan keeps each raw plane exactly once in tensors, including the
// target experts. Check that inventory, not the derived views a second time:
// slab_info alone cannot see overlap across ordinals or with the trunk.
inline bool mtp_storage(Binder& b, size_t& count) {
    if (!b.plan.find("mtp_linear.weight")) return b.fail("mtp_linear.weight");
    using Entry = decltype(b.plan.tensors)::value_type;
    std::vector<const Entry*> raw;
    raw.reserve(b.plan.tensors.size());
    count = 0;
    for (const auto& e : b.plan.tensors) {
        const auto& v = e.second;
        if (e.first.compare(0,4,"mtp_")==0) ++count;
        if ((v.codec!=WeightCodec::BF16 && v.codec!=WeightCodec::F32 && v.codec!=WeightCodec::U8) ||
            !v.values.source.use_count() || v.fwht128 || !v.tail.absent() || !v.valid())
            return b.fail(e.first);
        raw.push_back(&e);
    }
    std::sort(raw.begin(), raw.end(), [](const Entry* x, const Entry* y) {
        const auto& a = x->second.values;
        const auto& s = y->second.values;
        return a.source==s.source ? a.offset<s.offset : a.source<s.source;
    });
    for (size_t i=1; i<raw.size(); ++i) {
        const auto& a = raw[i-1]->second.values;
        const auto& s = raw[i]->second.values;
        if (a.source==s.source && (a.offset+a.bytes>s.offset ||
            a.source.owner_before(s.source) || s.source.owner_before(a.source)))
            return b.fail("MTP storage alias: "+raw[i-1]->first+" / "+raw[i]->first);
    }
    return true;
}

} // namespace binding

// Pass the validated effective configuration for this very target. NcConfig
// alone cannot distinguish a parser default from an explicitly supplied flag.
// Neither a stored shortcut norm nor stored biases enable their operation.
[[nodiscard]] inline std::shared_ptr<const MtpPlan> bind_mtp(const Target& target,
                                                            const NcConfig& cfg, std::string& err) {
    if (!target.weights || !target.weights.use_count() || !binding::mtp_layout(cfg)) {
        err = "expected a Nano safetensors target with one built-in MTP MoE layer";
        return {};
    }
    binding::Binder b{*target.weights, err};
    // Check ownership before any new operand asks its source for a size.
    size_t stored = 0;
    if (!binding::mtp_target(b, target) || !binding::mtp_storage(b, stored)) return {};
    auto plan = std::make_shared<MtpPlan>();
    auto& m = *plan;
    m.weights = target.weights;
    m.embeddings = target.embeddings;
    m.head = target.head;
    m.router_bias_in_score_space = cfg.router_bias_in_score_space;

    const std::string p = "mtp_layers.0.";
    if (!b.vector(m.norm_e, "mtp_norm_e.weight", hidden) ||
        !b.vector(m.norm_h, "mtp_norm_h.weight", hidden) ||
        !b.linear(m.linear, "mtp_linear", hidden, 2*hidden) ||
        !b.vector(m.final_norm, "mtp_norm.weight", hidden) ||
        !b.vector(m.attn_norm, p+"attention_norm.weight", hidden) ||
        !binding::dsa(b, m.dsa, p+"attention.") ||
        !b.vector(m.ffn_norm, p+"ffn_norm.weight", hidden) ||
        !b.linear(m.gate, p+"gate", experts, hidden) ||
        !b.linear(m.shared1, p+"shared_experts.w1", intermediate, hidden) ||
        !b.linear(m.shared2, p+"shared_experts.w2", hidden, intermediate) ||
        !b.linear(m.down, p+"routed_expert_down_proj", latent, hidden) ||
        !b.vector(m.latent_norm, p+"routed_expert_norm.weight", latent) ||
        !b.linear(m.up, p+"routed_expert_up_proj", hidden, latent)) return {};

    // Ten required vectors (including the four indexer parameters), one
    // weight per linear plus its actual qscale, and four planes per expert.
    // Exact named lookups plus cardinality exclude extra layers/IDs/aliases.
    size_t expected = 10 + 4*experts;
    for (const auto* w : {&m.linear, &m.dsa.q, &m.dsa.k, &m.dsa.v, &m.dsa.out, &m.dsa.index_q,
                          &m.dsa.index_k, &m.dsa.index_weights, &m.gate, &m.shared1, &m.shared2,
                          &m.down, &m.up})
        expected += 1 + w->qscale.has_value();
    const auto optional = [&](std::optional<TensorView>& out, bool enabled, const std::string& key, int n) {
        if (!enabled && !b.plan.find(key)) return true;
        ++expected;
        TensorView unused;
        return b.vector(enabled ? out.emplace() : unused, key, n);
    };
    if (!optional(m.shortcut_norm, cfg.mtp_shortcut_moe, p+"shortcut_moe_pre_norm.weight", hidden) ||
        !optional(m.bias, cfg.use_load_balancing_bias, p+"router_biases", experts)) return {};
    if (stored!=expected) {
        b.fail("MTP tensor roster");
        return {};
    }

    for (int i=0; i<experts; ++i) {
        const auto key = p+"experts."+std::to_string(i);
        auto& x = m.experts[i];
        if (!st_plan::planar_side(b.plan, key+".w1.weight", intermediate, latent, x.w1) ||
            !st_plan::planar_side(b.plan, key+".w2.weight", latent, intermediate, x.w2) ||
            !slab_info(x)) {
            b.fail(key);
            return {};
        }
    }
    err.clear();
    return plan;
}

} // namespace strata::nemochonk::nano
