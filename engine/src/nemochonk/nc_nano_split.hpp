#pragma once

#include "nc_nano_batches.hpp"
#include "nc_nano_pool.hpp"
#include "nc_kernels.cuh"

namespace strata::nemochonk::nano::prefill {

// Short prefill defaults to one MXFP4 group per launch. Ordered batches
// may share a launch only among groups that write disjoint token rows.
// The host worker has a separate FP32 partial. It is added once, last.
class SplitLeaf {
    static constexpr int max_rows = 31;
    static constexpr int max_tasks = max_rows*routes;
    Resources& mem_;
    GpuExpertGroup* groups_;
    int32_t* tokens_;
    float *weights_, *sum_, *cpu_;
    BF* inter_;
    const uint8_t** pointers_;
    float* partials_;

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
    explicit SplitLeaf(Resources& mem,bool single=false)
        : mem_(mem), groups_(mem.allocate<GpuExpertGroup>(max_tasks)),
          tokens_(mem.allocate<int32_t>(max_tasks)), weights_(mem.allocate<float>(max_tasks)),
          sum_(mem.allocate<float>(max_rows*latent)), cpu_(mem.allocate<float>(max_rows*latent)),
          inter_(mem.allocate<BF>(max_tasks*intermediate)),
          pointers_(single ? mem.allocate<const uint8_t*>(4*routes) : nullptr),
          partials_(single ? mem.allocate<float>(routes*latent) : nullptr) {}
    SplitLeaf(const SplitLeaf&) = delete;
    SplitLeaf& operator=(const SplitLeaf&) = delete;

    template<class Pool>
    const float* submit(DevicePool& pool,Pool& cpu,const ExpertWork& work,
                        const BF* z,int block,Observer* observer,bool ordered_batches=false) {
        require(mem_.open && work.policy()==RoutePolicy::Split,"split leaf unavailable");
        const int rows = work.rows();
        require(rows!=1 || (pointers_ && partials_),"split continuation disabled");
        std::vector<uint16_t> input(rows*latent);
        mem_.download(input.data(),z,input.size()*sizeof(uint16_t));
        auto part = pool.submit_cold(cpu,work,input);
        require(part.has_value(),"failed CPU contribution");
        const size_t bytes = input.size()*sizeof(float);
        if (observer) {
            if (part->tasks) {
                const int n = cpu.num_threads();
                const char* leaf = n==7 ? "run_groups_ordered_7" :
                                   n==8 ? "run_groups_ordered_8" : "run_groups";
                observer->op(block,"cpu",leaf,rows,part->tasks,part->groups,false);
            }
            observer->tap(block,"cpuin",'f',rows,latent,part->input.data());
            observer->tap(block,"cpu",'f',rows,latent,part->sum.data());
        }
        check(cudaMemsetAsync(sum_,0,bytes,mem_.stream));
        int hot = 0;
        pool.visit(work,[&](const ExpertBatch& batch) {
            if (rows==1) {
                require(!hot,"unexpected second resident batch");
                step(batch,work,z);
                hot = int(batch.size());
                if (observer) observer->op(block,"gpu","nc_mxfp4_experts_gpu_batched",1,hot,1,false);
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
            const auto schedule = ordered_batches ? resident_batches(work) : std::nullopt;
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
                    submitted += b.tasks;
                    if (observer) observer->op(block,"gpu","nc_mxfp4_experts_gpu_grouped.ordered",rows,
                                                b.tasks,b.count,false);
                }
                require(submitted==hot,"incomplete resident batches");
                return;
            }
            for (int j=0;j<n;++j) {
                launch(j,1,groups[j].count);
                if (observer) observer->op(block,"gpu","nc_mxfp4_experts_gpu_grouped",rows,
                                            groups[j].count,largest,false);
            }
        });
        require(hot+part->tasks==rows*routes,"incomplete expert coverage");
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
