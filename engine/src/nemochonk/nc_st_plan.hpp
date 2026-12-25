#pragma once

#include "nc_config.hpp"
#include "nc_model_plan.hpp"
#include "nc_safetensors.hpp"
#include <utility>

namespace strata::nemochonk {
namespace st_plan {

// One shared backing per physical shard. Keep the directory and its native
// open file handles alive; never copy the weight payloads into the plan.
class Shard final : public WeightSource {
    std::shared_ptr<const SafetensorsDir> dir_;
    int index_;
public:
    Shard(std::shared_ptr<const SafetensorsDir> dir, int index)
        : dir_(std::move(dir)), index_(index) {}
    int index() const { return index_; }
    uint64_t size() const override { return dir_->shard_sizes[size_t(index_)]; }
    const uint8_t* base() const override { return nullptr; }
    bool read_at(uint64_t offset, void* dst, size_t n) const override {
        if (!dst || offset > size() || n > size() - offset) return false;
        TensorLoc loc;
        loc.shard_idx = index_;
        loc.abs_offset = offset;
        loc.nbytes = n;
        std::string err;
        return dir_->read_into(loc, dst, n, err);
    }
};

inline WeightCodec codec(const std::string& dtype) {
    if (dtype == "BF16") return WeightCodec::BF16;
    if (dtype == "F32") return WeightCodec::F32;
    if (dtype == "U8") return WeightCodec::U8;
    return WeightCodec::Unknown;
}

inline bool planar_side(const ModelPlan& plan, const std::string& key, int rows, int cols, TensorView& t) {
    const auto* values = plan.find(key);
    const auto* scales = plan.find(key + "_scale");
    if (!values || !scales || values->codec != WeightCodec::U8 || scales->codec != WeightCodec::U8 ||
        values->shape != std::vector<int64_t>{rows,cols/2} ||
        scales->shape != std::vector<int64_t>{rows,cols/32}) return false;
    t.codec = WeightCodec::MXFP4_OCP;
    t.shape = {rows,cols};
    t.values = values->values;
    t.scales = scales->values;
    return t.valid();
}

}  // namespace st_plan

inline std::shared_ptr<const ModelPlan> make_st_plan(std::unique_ptr<SafetensorsDir> input,
                                                     const NcConfig& cfg, std::string& err) {
    err.clear();
    auto fail = [&](std::string reason) {
        err = std::move(reason);
        return std::shared_ptr<const ModelPlan>{};
    };
    if (!input || input->shard_sizes.empty() || input->shard_sizes.size() != input->shard_paths.size() ||
        cfg.is_gguf || cfg.blocks.empty() || cfg.num_moe_layers <= 0 ||
        cfg.num_experts <= 0 || cfg.expert_hidden_dim <= 0 || cfg.expert_latent_dim <= 0 ||
        cfg.expert_hidden_dim % 32 || cfg.expert_latent_dim % 32) return fail("invalid native model layout");

    auto plan = std::make_shared<ModelPlan>();
    plan->experts_per_layer = cfg.num_experts;
    for (const auto& b : cfg.blocks) {
        if (b.mixer_sublayer < 0 || b.mixer_sublayer >= cfg.n_sublayers ||
            (!plan->layer_ids.empty() && b.mixer_sublayer <= plan->layer_ids.back()))
            return fail("invalid mixer order");
        plan->layer_ids.push_back(b.mixer_sublayer);
        if (b.ffn == FfnKind::DENSE) {
            if (b.ffn_sublayer <= b.mixer_sublayer || b.ffn_sublayer >= cfg.n_sublayers)
                return fail("invalid dense layer order");
            plan->layer_ids.push_back(b.ffn_sublayer);
        } else if (b.ffn == FfnKind::MOE) {
            if (b.ffn_sublayer != b.mixer_sublayer || b.moe_idx != int(plan->moe_ids.size()))
                return fail("invalid expert layer order");
            plan->moe_ids.push_back(b.mixer_sublayer);
        }
    }
    if (plan->moe_ids.size() != size_t(cfg.num_moe_layers)) return fail("inconsistent MoE count");

    std::shared_ptr<const SafetensorsDir> dir = std::move(input);
    std::vector<std::shared_ptr<const WeightSource>> shards;
    for (size_t i = 0; i < dir->shard_sizes.size(); ++i)
        shards.push_back(std::make_shared<st_plan::Shard>(dir, int(i)));
    plan->tensors.reserve(dir->tensors.size());
    size_t target_planes = 0;
    for (const auto& entry : dir->tensors) {
        const auto& name = entry.first;
        const auto& r = entry.second;
        if (r.shard_idx < 0 || size_t(r.shard_idx) >= shards.size()) return fail("invalid shard: " + name);
        TensorView t;
        t.shape = r.shape;
        t.codec = st_plan::codec(r.dtype);
        t.values = {shards[size_t(r.shard_idx)], r.abs_offset, r.nbytes};
        if (!t.valid() || name.empty()) return fail("unsupported tensor: " + name);
        plan->tensors.emplace(name, std::move(t));
        // mtp_layers.* and vision tensors remain addressable by their own names.
        if (name.compare(0,7,"layers.") == 0 && name.find(".experts.") != std::string::npos) ++target_planes;
    }
    if (target_planes % 4 || target_planes / 4 % size_t(cfg.num_experts) ||
        target_planes / 4 / size_t(cfg.num_experts) != plan->moe_ids.size())
        return fail("incomplete native expert planes");
    plan->experts.reserve(target_planes / 4);
    for (const int layer : plan->moe_ids) {
        for (int e = 0; e < cfg.num_experts; ++e) {
            const auto prefix = "layers." + std::to_string(layer) + ".experts." + std::to_string(e);
            ExpertView x;
            if (!st_plan::planar_side(*plan, prefix + ".w1.weight", cfg.expert_hidden_dim, cfg.expert_latent_dim, x.w1) ||
                !st_plan::planar_side(*plan, prefix + ".w2.weight", cfg.expert_latent_dim, cfg.expert_hidden_dim, x.w2))
                return fail("invalid expert: " + prefix);
            plan->experts.push_back(std::move(x));
        }
    }
    return plan;
}

}  // namespace strata::nemochonk
