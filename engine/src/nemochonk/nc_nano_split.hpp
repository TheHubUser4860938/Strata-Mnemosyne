#pragma once

#include "nc_nano_pool.hpp"
#include "nc_kernels.cuh"

namespace strata::nemochonk::nano::prefill {

// Ordered short diagnostic: one MXFP4 group per launch, with the same
// global token offsets, maximum bucket size, and scratch as a full batch.
// The host worker has a separate FP32 partial. It is added once, last.
class SplitLeaf {
    static constexpr int max_rows = 31;
    static constexpr int max_tasks = max_rows*routes;
    Resources& mem_;
    GpuExpertGroup* groups_;
    int32_t* tokens_;
    float *weights_, *sum_, *cpu_;
    BF* inter_;

    void copies(const std::vector<GpuExpertGroup>& groups,const std::vector<int32_t>& tokens,
                const std::vector<float>& weights) {
        mem_.store(groups_,groups.data(),groups.size()*sizeof(GpuExpertGroup));
        mem_.store(tokens_,tokens.data(),tokens.size()*sizeof(int32_t));
        mem_.store(weights_,weights.data(),weights.size()*sizeof(float));
    }

public:
    explicit SplitLeaf(Resources& mem)
        : mem_(mem), groups_(mem.allocate<GpuExpertGroup>(max_tasks)),
          tokens_(mem.allocate<int32_t>(max_tasks)), weights_(mem.allocate<float>(max_tasks)),
          sum_(mem.allocate<float>(max_rows*latent)), cpu_(mem.allocate<float>(max_rows*latent)),
          inter_(mem.allocate<BF>(max_tasks*intermediate)) {}
    SplitLeaf(const SplitLeaf&) = delete;
    SplitLeaf& operator=(const SplitLeaf&) = delete;

    template<class Pool>
    const float* submit(DevicePool& pool,const ModelPlan& model,Pool& cpu,const ExpertWork& work,
                        const BF* z,int block,Observer* observer) {
        require(mem_.open && work.policy()==RoutePolicy::Split,"split leaf unavailable");
        const int rows = work.rows();
        std::vector<uint16_t> input(rows*latent);
        mem_.download(input.data(),z,input.size()*sizeof(uint16_t));
        auto part = run_cold(cpu,model,work,input);
        require(part.has_value(),"failed CPU contribution");
        const size_t bytes = input.size()*sizeof(float);
        if (observer) {
            if (part->tasks)
                observer->op(block,"cpu","run_groups",rows,part->tasks,part->groups,false);
            observer->tap(block,"cpuin",'f',rows,latent,part->input.data());
            observer->tap(block,"cpu",'f',rows,latent,part->sum.data());
        }
        check(cudaMemsetAsync(sum_,0,bytes,mem_.stream));
        int hot = 0;
        pool.visit(work,[&](const ExpertBatch& batch) {
            std::vector<GpuExpertGroup> groups;
            std::vector<int32_t> tokens;
            std::vector<float> weights;
            int largest = 0;
            constexpr size_t plane = size_t(latent)*intermediate/2;
            for (const auto& v : batch) {
                const auto& g = v.route;
                require(g.side==RouteSide::Resident && g.begin==hot && g.count>0 && g.count<=8,
                        "invalid resident group");
                const auto* w2 = v.data+v.info.w2off;
                groups.push_back({v.data,v.data+plane,w2,w2+plane,g.begin,g.count});
                largest = std::max(largest,g.count);
                for (int j=0;j<g.count;++j) {
                    const int rank = work.plan().pairs[hot++];
                    tokens.push_back(rank/routes);
                    weights.push_back(work.weights()[rank]);
                }
            }
            copies(groups,tokens,weights);
            for (size_t j=0;j<groups.size();++j) {
                nc_mxfp4_experts_gpu_grouped(z,groups_+j,1,tokens_,weights_,inter_,sum_,
                                             latent,intermediate,16.f,mem_.stream,false,
                                             rows,groups[j].count,largest,0,false);
                check(cudaGetLastError());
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
