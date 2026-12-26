#pragma once

#include "nc_model_plan.hpp"
#include "ncx/ncx_pack.hpp"
#include <algorithm>
#include <utility>

namespace strata::nemochonk {
namespace pack_plan {

// The reader, not the caller, owns the mapping and any synthesized GGUF arrays.
class Storage final : public WeightSource {
    std::shared_ptr<const ncx::Pack> pack_;
    int synth_;
public:
    Storage(std::shared_ptr<const ncx::Pack> pack, int synth)
        : pack_(std::move(pack)), synth_(synth) {}
    uint64_t size() const override {
        return synth_ < 0 ? pack_->size : pack_->synth_bufs[size_t(synth_)].size();
    }
    const uint8_t* base() const override {
        return synth_ < 0 ? pack_->map : pack_->synth_bufs[size_t(synth_)].data();
    }
    bool read_at(uint64_t off, void* dst, size_t n) const override {
        if (!dst || !base() || off > size() || n > size() - off) return false;
        std::memcpy(dst, base() + off, n);
        return true;
    }
};

inline WeightCodec codec(int code) {
    switch (code) {
        case ncx::C_BF16:    return WeightCodec::BF16;
        case ncx::C_F32:     return WeightCodec::F32;
        case ncx::C_U8:      return WeightCodec::U8;
        case ncx::C_U16:     return WeightCodec::U16;
        case ncx::C_I16:     return WeightCodec::I16;
        case ncx::C_I32:     return WeightCodec::I32;
        case ncx::C_MXFP4:   return WeightCodec::MXFP4_OCP;
        case ncx::C_S2_E8P:  return WeightCodec::S2_E8P;
        case ncx::C_S2_K:    return WeightCodec::S2_K;
        case ncx::C_S3_K:    return WeightCodec::S3_K;
        case ncx::C_S4_K:    return WeightCodec::S4_K;
        case ncx::C_S5_K:    return WeightCodec::S5_K;
        case ncx::C_S6_K:    return WeightCodec::S6_K;
        case ncx::C_S8_K:    return WeightCodec::S8_K;
        case ncx::C_IQ1_S:   return WeightCodec::IQ1_S;
        case ncx::C_IQ1_M:   return WeightCodec::IQ1_M;
        case ncx::C_IQ2_XXS: return WeightCodec::IQ2_XXS;
        case ncx::C_IQ2_XS:  return WeightCodec::IQ2_XS;
        case ncx::C_IQ2_S:   return WeightCodec::IQ2_S;
        case ncx::C_IQ3_XXS: return WeightCodec::IQ3_XXS;
        case ncx::C_IQ3_S:   return WeightCodec::IQ3_S;
        case ncx::C_IQ4_XS:  return WeightCodec::IQ4_XS;
        case ncx::C_Q4_K:    return WeightCodec::Q4_K;
        case ncx::C_Q8_0:    return WeightCodec::Q8_0;
        default:             return WeightCodec::Unknown;
    }
}

inline bool side(TensorView& t, int code, int rows, int cols, const WeightSpan& stored, bool split) {
    t.codec = codec(code);
    if (weight_block(t.codec).elements <= 1) return false;
    t.shape = {rows, cols};
    const uint64_t packed = uint64_t(rows) * t.row_bytes();
    const uint64_t scales = uint64_t(rows) * t.scale_row_bytes();
    const uint64_t encoded = packed + scales;
    if (!stored.valid() || encoded != ncx::matrix_bytes(code, rows, cols) ||
        encoded > stored.bytes || (split && encoded != stored.bytes)) return false;
    t.values = stored.slice(0, packed);
    if (scales) t.scales = stored.slice(packed, scales);
    // Preserve the original tail, not the alignment of a future staging allocation.
    if (encoded < stored.bytes) t.tail = stored.slice(encoded, stored.bytes - encoded);
    return t.valid();
}

}  // namespace pack_plan

inline std::shared_ptr<const ModelPlan> make_pack_plan(std::unique_ptr<ncx::Pack> input, std::string& err) {
    err.clear();
    auto fail = [&](std::string reason) {
        err = std::move(reason);
        return std::shared_ptr<const ModelPlan>{};
    };
    if (!input || !input->map) return fail("pack not mapped");
    std::shared_ptr<const ncx::Pack> p = std::move(input);
    if (!p->is_gguf) {
        const auto* arch = p->manifest.get("architecture");
        if (!arch || arch->str != "nemochonk_mistral5_nano_95b_a7b") return fail("not a Nano target pack");
    }
    if (p->layer_ids.empty() || p->moe_ids.empty() || p->n_experts <= 0 ||
        p->experts.size() / size_t(p->n_experts) != p->moe_ids.size() ||
        p->experts.size() % size_t(p->n_experts)) return fail("incomplete expert directory");
    size_t slot = 0;
    for (size_t i = 0; i < p->layer_ids.size(); ++i) {
        const int id = p->layer_ids[i];
        if (id < 0 || std::find(p->layer_ids.begin(), p->layer_ids.begin()+i, id) != p->layer_ids.begin()+i)
            return fail("invalid layer id");
        if (slot < p->moe_ids.size() && p->moe_ids[slot] == id) ++slot;
    }
    if (slot != p->moe_ids.size()) return fail("inconsistent expert layer order");

    auto plan = std::make_shared<ModelPlan>();
    plan->layer_ids = p->layer_ids;
    plan->moe_ids = p->moe_ids;
    plan->experts_per_layer = p->n_experts;
    const WeightSpan file{std::make_shared<pack_plan::Storage>(p, -1), 0, p->size};
    plan->tensors.reserve(p->tensors.size());
    for (const auto& r : p->tensors) {
        TensorView t;
        t.codec = pack_plan::codec(r.code);
        t.shape = r.shape;
        t.fwht128 = r.fwht;
        if (r.synth_idx >= 0) {
            if (size_t(r.synth_idx) >= p->synth_bufs.size() ||
                p->synth_bufs[size_t(r.synth_idx)].size() != r.bytes) return fail("invalid synthesized tensor");
            t.values = {std::make_shared<pack_plan::Storage>(p, r.synth_idx), 0, r.bytes};
        } else {
            t.values = file.slice(r.off, r.bytes);
        }
        if (!t.valid() || r.name.empty()) return fail("unsupported tensor: " + r.name);
        if (!plan->tensors.emplace(r.name, std::move(t)).second) return fail("duplicate tensor: " + r.name);
    }
    if (plan->tensors.empty()) return fail("empty trunk");
    plan->experts.reserve(p->experts.size());
    plan->routing_prior.reserve(p->experts.size());
    bool needs_table = false;
    for (const auto& r : p->experts) {
        ExpertView x;
        x.raw_flags = r.flags;
        // GGUF source offsets can even be reversed. Its w2off is a destination
        // offset only; it must never be added to the W1 file address.
        if (!pack_plan::side(x.w1, r.c1, 4096, 768, file.slice(r.off, r.w1_raw_bytes), p->is_gguf) ||
            !pack_plan::side(x.w2, r.c2, 768, 4096, file.slice(r.w2_file_off, r.w2_raw_bytes), p->is_gguf))
            return fail("unsupported expert side at ordinal " + std::to_string(plan->experts.size()));
        needs_table |= r.c1 == ncx::C_S2_E8P || r.c2 == ncx::C_S2_E8P;
        plan->experts.push_back(std::move(x));
        plan->routing_prior.push_back(r.p_hit);
    }
    const auto* table = plan->find("sq.e8p_tables");
    if (needs_table && (!p->have_e8p || !table || table->codec != WeightCodec::U8 ||
                        table->values.bytes != sizeof(p->e8p))) return fail("missing E8P table");
    return plan;
}

}  // namespace strata::nemochonk
