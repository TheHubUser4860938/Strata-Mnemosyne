#pragma once

#include "nc_cpu_mxfp4.hpp"
#include "nc_host_qscale.hpp"
#include "nc_nano_backing.hpp"
#include "nc_nano_routes.hpp"
#include "nc_nano_slab.hpp"
#include <type_traits>

namespace strata::nemochonk::nano {

namespace prefill { class DevicePool; }

// A single validated partition owns the rank/weight arrays for both sides
// of a submission. The GPU and CPU must not regroup the routes separately.
class ExpertWork {
    friend class prefill::DevicePool;
    RoutePolicy policy_;
    int layer_, rows_, capacity_;
    std::vector<int32_t> ids_;
    std::vector<float> weights_;
    RoutePlan plan_;

    ExpertWork(RoutePolicy policy,int layer,int rows,const std::vector<int32_t>& ids,
               const std::vector<float>& weights,RoutePlan plan,int capacity)
        : policy_(policy), layer_(layer), rows_(rows), capacity_(capacity), ids_(ids), weights_(weights),
          plan_(std::move(plan)) {}

public:
    static std::optional<ExpertWork> make(const RouteLayout& layout,int layer,int rows,
                                          const std::vector<int32_t>& ids,
                                          const std::vector<float>& weights,
                                          bool allow_single_split=false,
                                          int capacity=default_expert_capacity) {
        if (layer < 0 || layer >= 28) return std::nullopt;
        auto plan = plan_routes(layout,rows,ids.data(),ids.size(),weights.data(),weights.size(),
                                allow_single_split,capacity);
        if (!plan) return std::nullopt;
        return ExpertWork(layout.policy,layer,rows,ids,weights,std::move(*plan),capacity);
    }
    RoutePolicy policy() const { return policy_; }
    int layer() const { return layer_; }
    int rows() const { return rows_; }
    int capacity() const { return capacity_; }
    bool valid_shape(bool single=false) const {
        if (!valid_expert_rows(rows_,capacity_,single)) return false;
        const auto n = size_t(rows_*routes);
        return ids_.size()==n && weights_.size()==n && plan_.pairs.size()==n &&
               !plan_.groups.empty() && plan_.groups.size()<=n;
    }
    const auto& plan() const { return plan_; }
    const auto& ids() const { return ids_; }
    const auto& weights() const { return weights_; }
};

struct CpuPartial {
    std::vector<float> input, sum;
    int groups = 0, tasks = 0;
    uint64_t bytes = 0; // distinct cold payload used, not bytes read from files
};

// Only the tested fixed-owner teams preserve serial W2 group order here.
// Slabs and descriptors stay alive until the synchronous submission returns.
template<class Pool, class Source>
std::optional<CpuPartial> run_cold(Pool& pool,const Source& source,const ExpertWork& work,
                                   const std::vector<uint16_t>& z) {
    constexpr bool backed = std::is_same_v<Source,ColdBacking>;
    if constexpr (!backed) {
        static_assert(std::is_same_v<Source,ModelPlan>);
        if (source.experts_per_layer != experts || source.moe_ids.size() != 28 ||
            source.experts.size() != 28*experts) return std::nullopt;
    }
    const int workers = pool.num_threads();
    const bool fixed = (workers == 7 || workers == 8) &&
                       pool.reduction() == CpuMxfp4Pool::Reduction::Ordered;
    if (work.policy() != RoutePolicy::Split || (workers != 1 && !fixed) ||
        !work.valid_shape(true) ||
        z.size() != size_t(work.rows()*latent)) return std::nullopt;
    CpuPartial out;
    out.input.reserve(z.size());
    out.sum.resize(z.size());
    for (uint16_t x : z) {
        const float value = host_bf16_to_f32(x);
        if (!std::isfinite(value)) return std::nullopt;
        out.input.push_back(value);
    }

    std::vector<ExpertSlab> slabs;
    std::vector<CpuExpertGroup> groups;
    const auto& plan = work.plan();
    if constexpr (!backed) slabs.reserve(plan.groups.size());
    groups.reserve(plan.groups.size());
    int previous = -1;
    const ExpertSlab* slab = nullptr;
    for (const auto& g : plan.groups) {
        if (g.side == RouteSide::Resident) {
            if constexpr (backed)
                if (source.lookup(work.layer(),g.expert)) return std::nullopt;
            continue;
        }
        if (g.side != RouteSide::Cpu || g.count < 1 || g.count > 8) return std::nullopt;
        if (previous != g.expert) {
            if constexpr (backed) {
                slab = source.lookup(work.layer(),g.expert);
                if (!slab) return std::nullopt; // never reread a missing entry
            } else {
                const auto* x = source.expert(work.layer(),g.expert);
                if (!x || x->w1.codec != WeightCodec::MXFP4_OCP ||
                    x->w2.codec != WeightCodec::MXFP4_OCP) return std::nullopt;
                auto data = prepare_expert(*x);
                if (!data) return std::nullopt;
                slab = &slabs.emplace_back(std::move(*data));
            }
            out.bytes += slab->data.size();
            previous = g.expert;
        }
        auto& dst = groups.emplace_back();
        constexpr size_t values = size_t(latent)*intermediate/2;
        dst.w1_packed = slab->data.data();
        dst.w1_scale = dst.w1_packed + values;
        dst.w2_packed = dst.w1_packed + slab->info.w2off;
        dst.w2_scale = dst.w2_packed + values;
        dst.count = g.count;
        for (int j=0; j<g.count; ++j) {
            const int index = plan.pairs[g.begin+j];
            dst.token_idx[j] = index/routes;
            dst.weight[j] = work.weights()[index];
        }
        out.tasks += g.count;
    }
    out.groups = int(groups.size());
    if (out.groups) {
        pool.run_groups(groups.data(),out.groups,out.input.data(),out.sum.data(),
                        work.rows(),latent,intermediate,16.f);
        for (float x : out.sum) if (!std::isfinite(x)) return std::nullopt;
    }
    return out;
}

} // namespace strata::nemochonk::nano
