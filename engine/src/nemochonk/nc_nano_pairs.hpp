#pragma once

#include "nc_nano_pool.hpp"
#include "ncx/ncx_kernels.hpp"
#include "ncx/ncx_pack.hpp"

namespace strata::nemochonk::nano::prefill {

// Use the sm89 single-plane INT8 path and preserve the original FP32
// result per route rank, independent of capacity and scratch wave size.
class PairLeaf {
    Resources& mem_;
    const int capacity_;
    const uint8_t* table_;
    ncx::ExpDesc* desc_;
    int *ids_, *list_;
    float* weights_;
    BF* sum_;
    ncx::ExpertScratch scratch_;

    static uint8_t code(WeightCodec codec) {
        switch (codec) {
            case WeightCodec::MXFP4_OCP: return ncx::C_MXFP4;
            case WeightCodec::S3_K: return ncx::C_S3_K;
            case WeightCodec::S2_E8P: return ncx::C_S2_E8P;
            default: throw std::runtime_error("invalid expert pair codec");
        }
    }
    static const uint8_t* table(Resources& mem,const ModelPlan& model) {
        const auto* t = model.find("sq.e8p_tables");
        std::vector<uint8_t> raw(2048);
        require(t && t->codec==WeightCodec::U8 && t->valid() && t->shape.size()==2 &&
                t->shape[0]==256 && t->shape[1]==8 && t->tail.absent() &&
                t->values.read(raw.data(),raw.size()),"invalid E8P table");
        return mem.upload<uint8_t>(raw);
    }

    // Private standalone process only. No concurrent use of NCX globals.
    struct Mode {
        explicit Mode(int rows) {
            require(!ncx::g_probe && !ncx::g_expert_i8 && !ncx::g_expert_mode &&
                    !std::getenv("NCX_X_SKIP"),"invalid pair mode");
            if (rows>=32) {
                // NCX_GROUPED_MIN_T gates on the true forward width, not
                // the pair count. DP4A can bypass the grouped-prefill flag;
                // the old FP16 launcher also has its own enable.
                ncx::set_grouped_dp4a(0);
                ncx::set_grouped_prefill(false);
                ncx::set_grouped_f16(false);
            }
            ncx::set_gguf_iq_experts(false);
            ncx::g_expert_i8 = 1;
        }
        ~Mode() {
            ncx::set_expert_rows(0);
            ncx::g_expert_i8 = 0;
        }
    };

public:
    PairLeaf(Resources& mem,const ModelPlan& model,int capacity=default_expert_capacity)
        : mem_(mem), capacity_(checked_expert_capacity(capacity)),
          table_(table(mem,model)), desc_(mem.allocate<ncx::ExpDesc>(experts)),
          ids_(mem.allocate<int>(capacity_*routes)), list_(mem.allocate<int>(capacity_*routes)),
          weights_(mem.allocate<float>(capacity_*routes)), sum_(mem.allocate<BF>(capacity_*latent)) {
        const int max_pairs = capacity_*routes;
        scratch_.aq = mem.allocate<int8_t>(max_pairs*intermediate);
        scratch_.as = mem.allocate<float>(max_pairs*(intermediate/128));
        scratch_.y = mem.allocate<float>(max_pairs*latent);
    }
    PairLeaf(const PairLeaf&) = delete;
    PairLeaf& operator=(const PairLeaf&) = delete;

    const BF* submit(DevicePool& pool,const ExpertWork& work,const BF* z,int block,Observer* observer) {
        static_assert(sizeof(int)==sizeof(int32_t));
        require(mem_.open && work.policy()==RoutePolicy::Paged,"pair leaf unavailable");
        pool.validate(work,capacity_);
        const int t = work.rows(), n = t*routes;
        Mode mode(t);
        std::vector<uint16_t> latent_rows(t*latent);
        mem_.download(latent_rows.data(),z,latent_rows.size()*sizeof(uint16_t));
        for (uint16_t u : latent_rows) require((u&0x7f80u)!=0x7f80u,"nonfinite latent input");
        mem_.store(ids_,work.ids().data(),n*sizeof(int));
        mem_.store(weights_,work.weights().data(),n*sizeof(float));
        ncx::launch_expert_prep(z,t,scratch_,mem_.stream);
        check(cudaGetLastError());
        int completed = 0;
        pool.visit(work,[&](const ExpertBatch& batch) {
            std::array<ncx::ExpDesc,experts> desc{};
            const int start = completed;
            for (const auto& v : batch) {
                const auto& g = v.route;
                const auto& s = v.info;
                require(g.begin==completed && !desc[g.expert].base,"invalid pair wave");
                desc[g.expert] = {v.data,s.w2off,code(s.w1),code(s.w2),s.flags};
                completed += g.count;
            }
            const int count = completed-start;
            require(count>0 && completed<=n,"pair extent");
            mem_.store(desc_,desc.data(),desc.size()*sizeof(ncx::ExpDesc));
            mem_.store(list_,work.plan().pairs.data()+start,count*sizeof(int));
            ncx::set_expert_rows(t);
            ncx::launch_expert_pairs(desc_,ids_,list_,count,routes,16.f,table_,scratch_,mem_.stream);
            check(cudaGetLastError());
            if (observer) observer->op(block,"pairs","launch_expert_pairs",t,count,routes,false);
        });
        require(completed==n,"missing pair outputs");
        ncx::launch_expert_combine(scratch_.y,weights_,t,routes,sum_,mem_.stream);
        check(cudaGetLastError());
        if (observer) {
            observer->op(block,"combine","launch_expert_combine",t,latent,routes,false);
            std::vector<float> pairs(n*latent);
            mem_.download(pairs.data(),scratch_.y,pairs.size()*sizeof(float));
            observer->tap(block,"pairs",'f',n,latent,pairs.data());
            mem_.download(latent_rows.data(),sum_,latent_rows.size()*sizeof(uint16_t));
            observer->tap(block,"combine",'b',t,latent,latent_rows.data());
        }
        return sum_;
    }
};

} // namespace strata::nemochonk::nano::prefill
