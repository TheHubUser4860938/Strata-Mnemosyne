#pragma once

#include "nc_nano_cold.hpp"
#include "nc_nano_placement.hpp"
#include "nc_nano_runtime.hpp"

namespace strata::nemochonk::nano::prefill {

struct LiveExpert {
    RouteGroup route;
    SlabInfo info;
    const uint8_t* data;
};
using ExpertBatch = std::vector<LiveExpert>;

// Both the arena and the immutable model outlive this pool. All consumers
// must submit on the arena's stream before returning from the callback.
// A scratch pointer is not a persistent resident or a promise of a hit.
class DevicePool {
    Resources& mem_;
    const ModelPlan& model_;
    const Placement layout_;
    uint8_t* data_ = nullptr;
    bool active_ = false;

    static Placement layout(const ModelPlan& model,SlotLimits limits) {
        require(model.moe_ids.size()==28 && model.experts_per_layer==experts &&
                model.experts.size()==28*experts,"invalid expert roster");
        std::vector<uint32_t> sizes;
        sizes.reserve(model.experts.size());
        for (const auto& x : model.experts) {
            auto g = slab_info(x);
            require(g.has_value(),"unusable expert");
            if (limits.policy == RoutePolicy::Split)
                require(g->w1==WeightCodec::MXFP4_OCP && g->w2==g->w1 && !g->flags &&
                        g->w2off==1671168 && g->bytes==3342336,"split requires planar MXFP4");
            sizes.push_back(g->bytes);
        }
        auto p = place_experts(limits,sizes,model.routing_prior);
        require(p.has_value(),"invalid fixed placement");
        return std::move(*p);
    }

    void load(const PoolSlot& slot,int global) {
        auto image = prepare_expert(model_.experts.at(global));
        require(image && image->data.size()<=slot.capacity,"invalid expert refill");
        mem_.store(data_+slot.offset,image->data.data(),image->data.size());
    }

    void validate(const ExpertWork& w) const {
        const auto& m = layout_.layers.at(w.layer());
        const auto n = size_t(w.rows()*routes);
        require(m.policy==w.policy() && w.ids().size()==n && w.weights().size()==n &&
                w.plan().pairs.size()==n && !w.plan().groups.empty(),"stale route batch");
        int misses = 0;
        for (const auto& g : w.plan().groups) {
            const int hit = m.slots.at(g.expert);
            if (hit>=0) {
                require(g.side==RouteSide::Resident && g.slot==hit,"resident mismatch");
            } else if (m.policy==RoutePolicy::Split) {
                require(g.side==RouteSide::Cpu,"CPU ownership mismatch");
            } else {
                require(g.side==RouteSide::Scratch && g.slot==m.resident+misses%m.scratch &&
                        g.wave==misses/(m.scratch/2),"scratch mismatch");
                ++misses;
            }
        }
    }

public:
    DevicePool(Resources& mem,const ModelPlan& model,SlotLimits limits)
        : mem_(mem),model_(model),layout_(layout(model,limits)) {
        require(mem_.open && mem_.blas,"pool requires a live arena");
        if (layout_.bytes) data_ = mem_.allocate<uint8_t>(layout_.bytes);
        for (const auto& s : layout_.pool)
            if (s.occupant>=0) load(s,s.occupant);
    }
    DevicePool(const DevicePool&) = delete;
    DevicePool& operator=(const DevicePool&) = delete;

    std::optional<ExpertWork> plan(int layer,int rows,const std::vector<int32_t>& ids,
                                   const std::vector<float>& weights) const {
        if (!mem_.open || layer<0 || layer>=int(layout_.layers.size())) return std::nullopt;
        return ExpertWork::make(layout_.layers[layer],layer,rows,ids,weights);
    }

    template<class F>
    void visit(const ExpertWork& work,F&& consume) {
        require(mem_.open && !active_,"invalid pool visit");
        validate(work);
        struct Visit {
            bool& flag;
            ~Visit() { flag = false; }
        } guard{active_};
        active_ = true;
        ExpertBatch batch;
        batch.reserve(work.plan().groups.size());
        const auto flush = [&] {
            if (batch.empty()) return;
            consume(std::as_const(batch));
            require(mem_.open,"arena closed during visit");
            batch.clear();
        };
        for (const auto& g : work.plan().groups) {
            if (g.side==RouteSide::Cpu) continue;
            if (!batch.empty() && batch.front().route.wave!=g.wave) flush();
            const auto* dest = layout_.resolve(work.layer(),g.slot);
            const int global = work.layer()*experts+g.expert;
            const bool scratch = g.side==RouteSide::Scratch;
            require(dest && dest->occupant==(scratch ? -1 : global),"wrong occupant");
            auto info = slab_info(model_.experts.at(global));
            require(info && info->bytes<=dest->capacity,"invalid slot extent");
            if (scratch) load(*dest,global);
            batch.push_back({g,*info,data_+dest->offset});
        }
        flush();
    }
};

} // namespace strata::nemochonk::nano::prefill
