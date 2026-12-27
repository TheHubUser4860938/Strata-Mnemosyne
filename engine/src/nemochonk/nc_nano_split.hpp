#pragma once

#include "nc_nano_batches.hpp"
#include "nc_nano_overlap.hpp"
#include "nc_nano_pool.hpp"
#include "nc_kernels.cuh"

namespace strata::nemochonk::nano::prefill {

struct SplitCounts {
    uint64_t launches = 0, groups = 0, tasks = 0, singles = 0;
    uint64_t published = 0, mixed = 0, cold_tasks = 0;
};

// Short prefill defaults to one MXFP4 group per launch. Ordered batches
// may share a launch only among groups that write disjoint token rows.
// The host worker has a separate FP32 partial. It is added once, last.
class SplitLeaf {
    Resources& mem_;
    const int capacity_;
    GpuExpertGroup* groups_;
    int32_t* tokens_;
    float *weights_, *sum_, *cpu_;
    BF* inter_;
    const uint8_t** pointers_;
    float* partials_;
    SplitCounts counts_;

    // T=1 has one task per selected expert. Keep the resident subsequence
    // in router order. Non-null partials requests the existing fixed-order
    // W2 reduction instead of a race between additions to the same row.
    void step(const ExpertBatch& batch,const ExpertWork& work,const BF* z) {
        require(!batch.empty() && batch.size()<=routes,"invalid resident task count");
        const int n = int(batch.size());
        constexpr size_t plane = size_t(latent)*intermediate/2;
        std::array<const uint8_t*,4*routes> ptrs{};
        std::array<int32_t,routes> tokens{};
        std::array<float,routes> weights{};
        for (int j=0;j<n;++j) {
            const auto& v = batch[j];
            const auto& g = v.route;
            require(g.side==RouteSide::Resident && g.begin==j && g.count==1,
                    "invalid resident task");
            ptrs[j] = v.data;
            ptrs[n+j] = v.data+plane;
            ptrs[2*n+j] = v.data+v.info.w2off;
            ptrs[3*n+j] = ptrs[2*n+j]+plane;
            weights[j] = work.weights()[work.plan().pairs[j]];
        }
        mem_.store(pointers_,ptrs.data(),4*n*sizeof(ptrs[0]));
        mem_.store(tokens_,tokens.data(),n*sizeof(tokens[0]));
        mem_.store(weights_,weights.data(),n*sizeof(weights[0]));
        nc_mxfp4_experts_gpu_batched(z,pointers_,pointers_+n,pointers_+2*n,pointers_+3*n,
                                      tokens_,weights_,inter_,sum_,n,latent,intermediate,
                                      16.f,mem_.stream,partials_,1);
        check(cudaGetLastError());
    }

    void copies(const std::vector<GpuExpertGroup>& groups,const std::vector<int32_t>& tokens,
                const std::vector<float>& weights) {
        mem_.store(groups_,groups.data(),groups.size()*sizeof(GpuExpertGroup));
        mem_.store(tokens_,tokens.data(),tokens.size()*sizeof(int32_t));
        mem_.store(weights_,weights.data(),weights.size()*sizeof(float));
    }

public:
    SplitCounts counts() const { return counts_; }

    explicit SplitLeaf(Resources& mem,bool single=false,int capacity=default_expert_capacity)
        : mem_(mem), capacity_(checked_expert_capacity(capacity)),
          groups_(mem.allocate<GpuExpertGroup>(capacity_*routes)),
          tokens_(mem.allocate<int32_t>(capacity_*routes)), weights_(mem.allocate<float>(capacity_*routes)),
          sum_(mem.allocate<float>(capacity_*latent)), cpu_(mem.allocate<float>(capacity_*latent)),
          inter_(mem.allocate<BF>(capacity_*routes*intermediate)),
          pointers_(single ? mem.allocate<const uint8_t*>(4*routes) : nullptr),
          partials_(single ? mem.allocate<float>(routes*latent) : nullptr) {}
    SplitLeaf(const SplitLeaf&) = delete;
    SplitLeaf& operator=(const SplitLeaf&) = delete;

    // Borrow an idle CPU team exclusively through return. Only the caller
    // uses the arena and visits the resident partition, even during overlap.
    template<class Pool>
    const float* submit(DevicePool& pool,Pool& cpu,const ExpertWork& work,
                        const BF* z,int block,Observer* observer,
                        bool ordered_batches=false,bool overlap=false) {
        require(mem_.open && work.policy()==RoutePolicy::Split,"split leaf unavailable");
        pool.validate(work,capacity_);
        const int rows = work.rows();
        require(rows!=1 || (pointers_ && partials_),"split continuation disabled");
        std::vector<uint16_t> input(rows*latent);
        mem_.download(input.data(),z,input.size()*sizeof(uint16_t));
        const size_t bytes = input.size()*sizeof(float);

        // Keep observers out of the borrowed CPU job and preserve CPU-first
        // traces. Only an observed overlap needs to save launch metadata.
        struct GpuOp { const char* leaf; int n, k; };
        std::vector<GpuOp> deferred;
        const auto gpu_op = [&](const char* leaf,int n,int k) {
            if (!observer) return;
            if (overlap) deferred.push_back({leaf,n,k});
            else observer->op(block,"gpu",leaf,rows,n,k,false);
        };
        int hot = 0;
        const auto consume = [&](const ExpertBatch& batch,const auto& schedule) {
            if (rows==1) {
                require(!hot,"unexpected second resident batch");
                step(batch,work,z);
                hot = int(batch.size());
                if (ordered_batches) counts_.singles += hot;
                gpu_op("nc_mxfp4_experts_gpu_batched",hot,1);
                return;
            }
            std::vector<int32_t> tokens;
            std::vector<float> weights;
            int largest = 0;
            for (const auto& v : batch) {
                const auto& g = v.route;
                require(g.side==RouteSide::Resident && g.begin==hot && g.count>0 && g.count<=8,
                        "invalid resident group");
                largest = std::max(largest,g.count);
                for (int j=0;j<g.count;++j) {
                    const int rank = work.plan().pairs[hot++];
                    tokens.push_back(rank/routes);
                    weights.push_back(work.weights()[rank]);
                }
            }

            // Only descriptors move. Both non-TC kernels address the full
            // intermediate by global pair offset, even for nonadjacent groups.
            const int n = int(batch.size());
            require(!ordered_batches || (schedule && schedule->num_groups==n && schedule->largest==largest),
                    "resident batch mismatch");
            std::vector<GpuExpertGroup> groups;
            groups.reserve(n);
            constexpr size_t plane = size_t(latent)*intermediate/2;
            for (int j=0;j<n;++j) {
                const auto& v = batch[schedule ? schedule->order[j] : j];
                const auto& g = v.route;
                const auto* w2 = v.data+v.info.w2off;
                groups.push_back({v.data,v.data+plane,w2,w2+plane,g.begin,g.count});
            }
            copies(groups,tokens,weights);
            const auto launch = [&](int begin,int count,int tasks) {
                nc_mxfp4_experts_gpu_grouped(z,groups_+begin,count,tokens_,weights_,inter_,sum_,
                                             latent,intermediate,16.f,mem_.stream,false,
                                             rows,tasks,largest,0,false);
                check(cudaGetLastError());
            };
            if (schedule) {
                // Stream order preserves the original W2 additions for each row.
                int submitted = 0;
                for (int j=0;j<schedule->num_batches;++j) {
                    const auto& b = schedule->batches[j];
                    launch(b.begin,b.count,b.tasks);
                    ++counts_.launches;
                    counts_.groups += b.count;
                    counts_.tasks += b.tasks;
                    submitted += b.tasks;
                    gpu_op("nc_mxfp4_experts_gpu_grouped.ordered",b.tasks,b.count);
                }
                require(submitted==hot,"incomplete resident batches");
                return;
            }
            for (int j=0;j<n;++j) {
                launch(j,1,groups[j].count);
                gpu_op("nc_mxfp4_experts_gpu_grouped",groups[j].count,largest);
            }
        };
        const auto issue = [&] {
            check(cudaMemsetAsync(sum_,0,bytes,mem_.stream));
            pool.visit(work,[&](const ExpertBatch& batch) {
                if (!ordered_batches || rows==1) consume(batch,std::optional<ResidentBatches>{});
                else if (capacity_==32) consume(batch,resident_batches<32>(work));
                else if (capacity_==64) consume(batch,resident_batches<64>(work));
                else consume(batch,resident_batches(work));
            });
        };

        std::optional<CpuPartial> part;
        try {
            part = overlap ? submit_cold_overlap(pool,cpu,work,input,issue)
                           : pool.submit_cold(cpu,work,input);
            require(part.has_value(),"failed CPU contribution");
            if (observer) {
                if (part->tasks) {
                    const int n = cpu.num_threads();
                    const char* leaf = n==7 ? "run_groups_ordered_7" :
                                       n==8 ? "run_groups_ordered_8" : "run_groups";
                    observer->op(block,"cpu",leaf,rows,part->tasks,part->groups,false);
                }
                observer->tap(block,"cpuin",'f',rows,latent,part->input.data());
                observer->tap(block,"cpu",'f',rows,latent,part->sum.data());
                for (const auto& op : deferred)
                    observer->op(block,"gpu",op.leaf,rows,op.n,op.k,false);
            }
            if (!overlap) issue();
            require(hot+part->tasks==rows*routes,"incomplete expert coverage");
            // The async publisher ran once for a nonempty CPU partition.
            // A mixed issue is not a measurement of simultaneous execution.
            if (overlap && part->groups) {
                ++counts_.published;
                counts_.mixed += hot != 0;
                counts_.cold_tasks += part->tasks;
            }
        } catch (...) {
            // The helper has drained the CPU team. A failed visit, rejected
            // partial or observer exception can leave resident work queued.
            if (overlap) check(cudaStreamSynchronize(mem_.stream));
            throw;
        }
        const auto trace = [&](const char* name) {
            if (!observer) return;
            std::vector<float> host(input.size());
            mem_.download(host.data(),sum_,bytes);
            observer->tap(block,name,'f',rows,latent,host.data());
        };
        trace("gpu");
        if (part->tasks) {
            mem_.store(cpu_,part->sum.data(),bytes);
            nc_add_f32(sum_,cpu_,rows*latent,mem_.stream);
            check(cudaGetLastError());
            if (observer) observer->op(block,"merged","nc_add_f32",rows,latent,0,false);
        }
        trace("merged");
        return sum_;
    }
};

} // namespace strata::nemochonk::nano::prefill
