#pragma once

#include "nc_config.hpp"
#include "nc_gguf_codec.hpp"
#include "nc_model_plan.hpp"
#include <utility>

namespace strata::nemochonk {
namespace gguf_plan {

// GGUF exposes exact reads by name, not a public read-anywhere file handle.
// Keep absolute offsets in the views and translate only at the read boundary.
class Source final : public WeightSource {
    std::shared_ptr<const NcGgufDir> dir_;
    std::string name_;
    int shard_;
    uint64_t start_, end_;
public:
    Source(std::shared_ptr<const NcGgufDir> dir, const std::string& name, const GgufTensorInfo& r)
        : dir_(std::move(dir)), name_(name), shard_(r.shard_idx),
          start_(r.file_offset), end_(r.file_offset + r.nbytes) {}
    int shard() const { return shard_; }
    uint64_t size() const override { return end_; }
    const uint8_t* base() const override { return nullptr; }
    bool read_at(uint64_t offset, void* dst, size_t n) const override {
        if (!dst || offset < start_ || offset > end_ || n > end_ - offset) return false;
        std::string err;
        return dir_->read_slice(name_, offset - start_, dst, n, err);
    }
};

inline TensorView expert_side(const TensorView& all, int index) {
    // Called only after validating all three dimensions and expert count.
    const auto bytes = all.values.bytes / uint64_t(all.shape[0]);
    TensorView t;
    t.codec = all.codec;
    t.shape = {all.shape[1], all.shape[2]};
    t.values = all.values.slice(bytes * uint64_t(index), bytes);
    return t;
}

}  // namespace gguf_plan

inline std::shared_ptr<const ModelPlan> make_gguf_plan(std::shared_ptr<const NcGgufDir> dir, std::string& err) {
    err.clear();
    auto fail = [&](std::string reason) {
        err = std::move(reason);
        return std::shared_ptr<const ModelPlan>{};
    };
    NcConfig cfg;
    if (!parse_nc_config_from_gguf(*dir, cfg, err)) return {};
    if (cfg.num_moe_layers <= 0 || cfg.num_experts <= 0 || cfg.expert_hidden_dim <= 0 ||
        cfg.expert_latent_dim <= 0) return fail("missing GGUF expert geometry");

    auto plan = std::make_shared<ModelPlan>();
    plan->experts_per_layer = cfg.num_experts;
    plan->tensors.reserve(dir->tensors().size());
    for (const auto& entry : dir->tensors()) {
        const auto& name = entry.first;
        const auto& r = entry.second;
        if (r.shard_idx < 0 || size_t(r.shard_idx) >= dir->shard_paths().size() ||
            r.file_offset > UINT64_MAX - r.nbytes) return fail("invalid GGUF span: " + name);
        TensorView t;
        t.codec = gguf_plan::codec(r.qtype);
        t.shape.assign(r.dims.rbegin(), r.dims.rend());
        t.values = {std::make_shared<gguf_plan::Source>(dir, name, r), r.file_offset, r.nbytes};
        if (!t.valid()) return fail("unsupported GGUF tensor: " + name);
        plan->tensors.emplace(name, std::move(t));
    }
    for (const auto& b : cfg.blocks) {
        plan->layer_ids.push_back(b.block_idx);
        if (b.ffn != FfnKind::MOE) continue;
        plan->moe_ids.push_back(b.block_idx);
        const auto prefix = "blk." + std::to_string(b.block_idx);
        const auto up = prefix + ".ffn_up_exps.weight";
        const auto down = prefix + ".ffn_down_exps.weight";
        const auto* w1 = plan->find(up);
        const auto* w2 = plan->find(down);
        const int e = cfg.num_experts, h = cfg.expert_hidden_dim, l = cfg.expert_latent_dim;
        if (!w1 || !w2 || w1->shape != std::vector<int64_t>{e,h,l} ||
            w2->shape != std::vector<int64_t>{e,l,h}) return fail("wrong GGUF expert shape: " + prefix);
        // Mirror native pair eligibility, without its load-time MXFP4 conversion.
        const auto a = dir->find(up)->qtype, z = dir->find(down)->qtype;
        if (!(a == NcQuantType::MXFP4_BLK && z == NcQuantType::MXFP4_BLK) &&
            !(nc_qtype_is_kquant(a) && nc_qtype_is_kquant(z)))
            return fail("unsupported GGUF expert quant pair: " + prefix);
        for (int i = 0; i < e; ++i) {
            ExpertView x;
            x.w1 = gguf_plan::expert_side(*w1, i);
            x.w2 = gguf_plan::expert_side(*w2, i);
            if (!x.w1.valid() || !x.w2.valid()) return fail("invalid GGUF expert: " + prefix);
            plan->experts.push_back(std::move(x));
        }
    }
    return plan;
}

}  // namespace strata::nemochonk
