#pragma once

#include "nc_nano_cold.hpp"
#include "nc_nano_mapped.hpp"
#include "nc_nano_slots.hpp"
#include "nc_nano_runtime.hpp"
#include <algorithm>
#include <utility>

namespace strata::nemochonk::nano::prefill {

inline int checked_expert_capacity(int capacity) {
    require(valid_expert_capacity(capacity),"unsupported expert capacity");
    return capacity;
}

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
    const int capacity_;
    SlotState slots_;
    std::optional<ColdBacking> cold_;
    const bool single_, mapped_upload_;
    uint64_t direct_ = 0, staged_ = 0;
    uint8_t* data_ = nullptr;
    bool active_ = false, valid_ = true;

    static SlotState layout(const ModelPlan& model,SlotLimits limits,const std::optional<PoolBudget>& live,
                            const std::vector<uint64_t>& seed) {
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
        if (live) {
            const auto largest = *std::max_element(sizes.begin(),sizes.end());
            auto chosen = auto_slots(limits.policy,*live,largest);
            require(chosen.has_value(),"invalid automatic pool budget");
            limits = *chosen;
        }
        auto p = SlotState::make(limits,std::move(sizes),model.routing_prior,seed);
        require(p.has_value(),live ? "invalid automatic placement" : "invalid fixed placement");
        return std::move(*p);
    }

    void load(const PoolSlot& slot,int global) {
        const auto& expert = model_.experts.at(global);
        if (mapped_upload_) {
            if (const auto span = mapped_expert(expert)) {
                // The borrowed span pins the complete device image until
                // store has synchronized the H2D and any previous use.
                require(span->bytes<=slot.capacity,"oversize mapped expert");
                mem_.store(data_+slot.offset,span->ptr(),span->bytes);
                ++direct_;
                return;
            }
        }
        auto image = prepare_expert(expert);
        require(image && image->data.size()<=slot.capacity,"invalid expert refill");
        mem_.store(data_+slot.offset,image->data.data(),image->data.size());
        if (mapped_upload_) ++staged_;
    }

public:
    // Check a leaf's allocation against the pool and the plan before any
    // transfer, CPU publication or device submission, including short tails.
    void validate(const ExpertWork& w,int capacity) const {
        require(mem_.open && !active_ && valid_ && capacity==capacity_ &&
                w.capacity()==capacity_ && w.valid_shape(single_),"invalid expert submission");
        const auto& m = slots_.view().layers.at(w.layer());
        require(m.policy==w.policy(),"stale route batch");
        int misses = 0;
        for (const auto& g : w.plan().groups) {
            const int hit = m.slots.at(g.expert);
            if (hit>=0) {
                const bool admission = single_ && w.rows()==1 && g.side==RouteSide::Admit;
                require((g.side==RouteSide::Resident || admission) && g.slot==hit,"resident mismatch");
            } else if (m.policy==RoutePolicy::Split) {
                require(g.side==RouteSide::Cpu,"CPU ownership mismatch");
            } else {
                const int wave = w.rows()==1 ? 0 : misses/(m.scratch/2);
                require(g.side==RouteSide::Scratch && g.slot==m.resident+misses%m.scratch &&
                        g.wave==wave,"scratch mismatch");
                ++misses;
            }
        }
    }

    DevicePool(Resources& mem,const ModelPlan& model,SlotLimits limits,bool single=false,
               std::optional<PoolBudget> live=std::nullopt,uint64_t cold_limit=0,
               const std::vector<uint64_t>& seed={},bool mapped_upload=false,
               int capacity=default_expert_capacity)
        : mem_(mem),model_(model),capacity_(checked_expert_capacity(capacity)),
          slots_(layout(model,limits,live,seed)),
          single_(single),mapped_upload_(mapped_upload) {
        require(mem_.open && mem_.blas,"pool requires a live arena");
        if (cold_limit) {
            // Split never admits or evicts. Bind the CPU complement to
            // exactly the same placement that supplies the device uploads.
            cold_ = ColdBacking::make(model,slots_.view(),cold_limit);
            require(cold_.has_value(),"cannot load CPU experts within --ram-gib");
        }
        if (slots_.view().bytes) data_ = mem_.allocate<uint8_t>(slots_.view().bytes);
        for (const auto& s : slots_.view().pool)
            if (s.occupant>=0) load(s,s.occupant);
    }
    DevicePool(const DevicePool&) = delete;
    DevicePool& operator=(const DevicePool&) = delete;

    bool valid() const { return valid_; }
    uint64_t cold_bytes() const { return cold_ ? cold_->bytes() : 0; }
    int promoted_by_seed() const { return slots_.promoted_by_seed(); }
    std::pair<uint64_t,uint64_t> uploads() const { return {direct_,staged_}; }

    template<class Pool>
    std::optional<CpuPartial> submit_cold(Pool& cpu,const ExpertWork& work,
                                          const std::vector<uint16_t>& z) const {
        validate(work,capacity_);
        return cold_ ? run_cold(cpu,*cold_,work,z) : run_cold(cpu,model_,work,z);
    }

    std::pair<int,int> counts() const {
        // Split stores all layers consecutively; paged shares one scratch suffix.
        const auto& layout = slots_.view();
        const int scratch = layout.layers.front().scratch;
        return {int(layout.pool.size())-scratch,scratch};
    }

    void snapshot(Observer& sink,int block,const char* name) const {
        std::vector<int32_t> occupants;
        for (const auto& s : slots_.view().pool) occupants.push_back(s.occupant);
        sink.tap(block,name,'i',1,int(occupants.size()),occupants.data());
    }

    std::optional<ExpertWork> plan(int layer,int rows,const std::vector<int32_t>& ids,
                                   const std::vector<float>& weights) {
        if (!mem_.open || active_ || !valid_ || !valid_expert_rows(rows,capacity_,single_) ||
            layer<0 || layer>=int(slots_.view().layers.size()))
            return std::nullopt;
        const auto& mapping = slots_.view().layers[layer];
        // Only a paged pool has ages, admissions or replaceable slots.
        if (mapping.policy==RoutePolicy::Split || rows!=1 || !single_) {
            auto work = ExpertWork::make(mapping,layer,rows,ids,weights,single_,capacity_);
            if (work && single_ && mapping.policy==RoutePolicy::Paged && !slots_.prefill(layer,ids))
                return std::nullopt;
            return work;
        }
        auto plan = slots_.decode(layer,ids,weights);
        if (!plan) return std::nullopt;
        // Publish no partially loaded resident map, even across request
        // reset. The single stream orders each refill after prior readers.
        valid_ = false;
        for (const auto& g : plan->groups)
            if (g.side==RouteSide::Admit)
                load(slots_.view().pool.at(g.slot),layer*experts+g.expert);
        valid_ = true;
        return ExpertWork(RoutePolicy::Paged,layer,rows,ids,weights,std::move(*plan),capacity_);
    }

    template<class F>
    void visit(const ExpertWork& work,F&& consume) {
        validate(work,capacity_);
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
            const auto* dest = slots_.view().resolve(work.layer(),g.slot);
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
