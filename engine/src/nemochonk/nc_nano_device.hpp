// Opt-in Nano target backend. Uses the existing CUDA launchers only.
#pragma once

#include "nc_nano_forward.hpp"
#include "nc_nano_split.hpp"
#include "nc_nano_pairs.hpp"
#include "nc_nano_head.hpp"
#include "nc_nano_index.hpp"
#include "nc_nano_kv.hpp"
#include "nc_elastic.hpp"

namespace strata::nemochonk::nano {

// The same whole-row source is compiled twice. On sm_89 the fast build
// uses approximate division and flushes subnormals; the standard build
// rounds division to nearest. Select the numerical contract, not a reader.
enum class MqaMath { Fast, Standard };

struct IndexCounts {
    // One submission per DSA layer. Crossing frames include dense causal
    // rows, whose spare ID slots are filled with -1 by the selector.
    uint64_t prefill_rows = 0, decode_rows = 0, tiles = 0, parallel = 0, native_ordered = 0;
};

struct KvCounts {
    uint64_t appended = 0, prefill = 0, decode = 0;
};

struct KvPages {
    uint64_t reserved_growth = 0;  // charged to placement, not an allocation
    uint64_t device = 0, index = 0, host = 0;  // physical bytes at peak rows
    int rows = 0, trims = 0;
};

struct FullLimits {
    SlotLimits experts;
    size_t arena;  // includes the expert pool; excludes library scratch
    int ordered_workers = 0;  // default: serial split or no CPU pool for paged work
    uint64_t cap = 0, reserve = 0;  // bytes; both zero retain fixed placement
    uint64_t cold_limit = 0; // optional host payload, separate from the device arena
    std::vector<uint64_t> seed{}; // initial counts only, not retained by the device
    bool mapped_upload = false;
    bool ordered_batches = false;
    bool overlap = false;
    bool q8_kv = false;
    int kv_resident = 0;
    bool ordered_index = false;

    bool automatic() const { return cap || reserve; }
};

namespace prefill {
struct Connection {
    BF* norm;
    float *read, *write, *retention;
};
struct Matrix {
    int n, k;
    bool rotate;
    BF* bf = nullptr;
    int8_t* q = nullptr;
    float* scale = nullptr;
};
struct DeviceBlock {
    Connection mixer, ffn;
    Matrix in, out, w1, w2;
    // One mixer state is live. An absent operand is never a fallback.
    BF *conv, *o_norm, *history;
    float *a_log, *bias, *ssm;
    Matrix key, value, index, index_query, index_weights;
    BF *k_norm, *k_bias, *ikc, *q_norm, *q_bias;
    void *kc, *vc;  // BF16 or packed Q8_0; the index is always BF16
    BF *shortcut_norm;
    float *shortcut_read, *router_bias;
    Matrix gate, down, up;
    const BF* latent_norm;
};
}  // namespace prefill

class CudaTarget : private RequestSlot {
    using BF = prefill::BF;
    using Matrix = prefill::Matrix;
    using Connection = prefill::Connection;
    using DeviceBlock = prefill::DeviceBlock;
    using R = Recurrence;
    static constexpr int capacity = 31;
    static constexpr int q_width = attention_heads*attention_dim;
    static constexpr int iq_width = index_heads*index_dim;
    static constexpr int dsa_rows = q_width + 2*attention_dim + index_dim + index_heads;
    static constexpr int state_width = qk_dim * v_dim, hist = taps - 1;
    static constexpr float eps = 1e-5f, lower = -1e30f, clamp = 16.0f, forget = 0.1f;
    // Destruction order matters on cancellation: Resources fences the stream
    // before the bank releases any physical pages, including on unwind.
    std::optional<KvBank<NcVmmRange,nc_vmm_chunk_free>> bank_;
    KvPages pages_;
    prefill::Resources mem_;
    const Target target_;
    const ForwardShape shape_;
    const MqaMath mqa_math_;
    const bool ordered_index_;
    const NcKvType kv_type_;
    const size_t kv_stride_ = nc_kv_row_bytes(attention_dim,kv_type_);
    KvCounts kv_counts_;
    std::vector<DeviceBlock> blocks_;
    std::optional<prefill::DevicePool> pool_;
    std::optional<prefill::SplitLeaf> split_leaf_;
    bool ordered_batches_ = false, overlap_ = false;
    std::optional<prefill::PairLeaf> pair_leaf_;
    std::optional<CpuMxfp4Pool> cpu_;
    std::optional<prefill::OutputHead> head_;
    const BF* unit_ = nullptr;
    const BF* readout_norm_ = nullptr;
    const float* readout_ = nullptr;
    BF *znorm_ = nullptr, *final_ = nullptr;
    std::variant<std::monostate,const float*,const BF*> sum_;
    std::vector<float> output_;
    Observer* observer_ = nullptr;
    uint64_t hits_ = 0, lookups_ = 0;
    int rows_ = 0, pos_ = 0;
    std::vector<uint8_t> raw_, sample_;
    uint8_t *encoded_ = nullptr, *stage_ = nullptr;
    float* streams_ = nullptr;
    BF *emb_ = nullptr, *norm_ = nullptr, *fused_ = nullptr, *rec_ = nullptr;
    BF *gated_ = nullptr, *update_ = nullptr, *inter_ = nullptr;
    BF *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *ik_ = nullptr;
    BF *iw_ = nullptr, *kn_ = nullptr, *mqa_ = nullptr;
    BF *iq_in_ = nullptr, *iq_ = nullptr;
    indexing::Buffer<float> scores_;
    indexing::Buffer<int32_t> winners_;
    indexing::Buffer<uint32_t> selector_;
    IndexCounts indexed_;
    float *split_out_ = nullptr, *split_ml_ = nullptr;
    BF *shortcut_ = nullptr, *latent_ = nullptr, *shared_ = nullptr;
    float *router_ = nullptr, *weights_ = nullptr;
    int32_t* ids_ = nullptr;
    std::array<BF*,6> split_{};
    std::array<BF*,3> conv_{};
    cudaStream_t stream() const { return mem_.stream; }
    indexing::Policy index_policy() const {
        if (ordered_index_) return indexing::Policy::OrderedInternal;
        return mqa_math_==MqaMath::Fast ? indexing::Policy::Internal : indexing::Policy::Deterministic;
    }
    bool scan_step() const { return rows_==1 && shape_.recurrence==R::Scan; }

    template<class T>
    T* vector(const TensorView& t, size_t n) {
        using Storage = std::conditional_t<std::is_same_v<T,BF>,uint16_t,float>;
        auto host = prepare_vector<Storage>(t,n);
        prefill::require(host.has_value(), "invalid vector");
        return mem_.upload<T>(*host);
    }

    Connection connection(const WideConnection& c) {
        return {vector<BF>(c.norm,hidden), vector<float>(c.read,residuals),
                vector<float>(c.write,residuals), vector<float>(c.retention,residuals)};
    }

    Matrix matrix(const Linear* parts, size_t count, int n, int k) {
        auto data = prepare_matrix(parts,count,n,k);
        prefill::require(data.has_value(), "invalid projection stack");
        Matrix w{n,k,data->fwht128};
        if (data->codec == WeightCodec::BF16) {
            w.bf = mem_.upload<BF>(data->bits);
        } else {
            constexpr size_t stage_bytes = size_t(input_rows) * (hidden / 256) * 262;
            prefill::require(data->codec == WeightCodec::S8_K && data->packed.size() <= stage_bytes,
                             "unsupported trunk layout");
            if (!stage_) stage_ = mem_.allocate<uint8_t>(stage_bytes);
            const size_t elems = size_t(n) * k;
            w.q = mem_.allocate<int8_t>(elems);
            w.scale = mem_.allocate<float>(elems / 64);
            mem_.store(stage_,data->packed.data(),data->packed.size());
            ncx::launch_relayout_s8(stage_,elems/256,w.q,w.scale,stream());
            prefill::check(cudaGetLastError());
            prefill::check(cudaStreamSynchronize(stream()));
        }
        return w;
    }

    void upload_gdp(const Gdp& g, DeviceBlock& p) {
        Linear filters[3];
        for (size_t i=0;i<3;++i) filters[i].weight = g.conv[i];
        auto conv = prepare_matrix(filters,3,conv_rows,taps);
        prefill::require(conv && conv->codec == WeightCodec::BF16, "invalid conv1d");
        p.in = matrix(g.in.data(),g.in.size(),input_rows,hidden);
        p.out = matrix(&g.out,1,hidden,dg);
        p.conv = mem_.upload<BF>(conv->bits);
        p.o_norm = vector<BF>(g.o_norm,dg);
        p.history = mem_.allocate<BF>(hist*conv_rows);
        p.a_log = vector<float>(g.a_log,heads);
        p.bias = vector<float>(g.dt_bias,heads);
        p.ssm = mem_.allocate<float>(heads*state_width);
    }

    static void bf16(const Linear& w) {
        prefill::require(w.weight.codec == WeightCodec::BF16, "BF16 projection required");
    }

    void upload_dsa(const Dsa& d, DeviceBlock& p, int state) {
        bf16(d.k); bf16(d.v); bf16(d.index_k); bf16(d.index_weights);
        if (d.q.weight.codec == WeightCodec::BF16) {
            const Linear parts[] = {d.q,d.k,d.v,d.index_k,d.index_weights};
            p.in = matrix(parts,5,dsa_rows,hidden);
        } else {
            p.in = matrix(&d.q,1,q_width,hidden);
            p.key = matrix(&d.k,1,attention_dim,hidden);
            p.value = matrix(&d.v,1,attention_dim,hidden);
            p.index = matrix(&d.index_k,1,index_dim,hidden);
        }
        p.out = matrix(&d.out,1,hidden,q_width);
        p.k_norm = vector<BF>(d.k_norm,index_dim);
        p.k_bias = vector<BF>(d.k_bias,index_dim);
        if (shape_.context > indexing::top) {
            bf16(d.index_q);
            p.index_query = matrix(&d.index_q,1,iq_width,hidden);
            p.q_norm = vector<BF>(d.q_norm,hidden);
            p.q_bias = vector<BF>(d.q_bias,hidden);
            if (p.in.n != dsa_rows)
                p.index_weights = matrix(&d.index_weights,1,index_heads,hidden);
        }
        if (bank_) {
            // Only the VA is permanent. begin() must back every layer before
            // the first append; never address a block by its sublayer ID.
            const auto b = bank_->bases(state,0,0);
            prefill::require(b.has_value(),"invalid KV state index");
            p.kc = b->k;
            p.vc = b->v;
            p.ikc = reinterpret_cast<BF*>(b->index);
        } else {
            p.kc = mem_.allocate<uint8_t>(shape_.context*kv_stride_);
            p.vc = mem_.allocate<uint8_t>(shape_.context*kv_stride_);
            p.ikc = mem_.allocate<BF>(shape_.context*index_dim);
        }
    }

    DeviceBlock upload(const Block& b) {
        DeviceBlock p{};
        p.mixer = connection(b.connection);
        if (const auto* g = std::get_if<Gdp>(&b.mixer)) upload_gdp(*g,p);
        else upload_dsa(std::get<Dsa>(b.mixer),p,b.state);
        if (const auto* f = std::get_if<Dense>(&b.ffn)) {
            p.ffn = connection(f->connection);
            p.w1 = matrix(&f->w1,1,dense,hidden);
            p.w2 = matrix(&f->w2,1,hidden,dense);
        } else if (const auto* m = std::get_if<Moe>(&b.ffn)) {
            bf16(m->gate); bf16(m->down);
            p.ffn = connection(m->connection);
            p.shortcut_read = vector<float>(m->shortcut_read,residuals);
            p.shortcut_norm = vector<BF>(m->shortcut_norm,hidden);
            p.router_bias = vector<float>(m->bias,experts);
            p.gate = matrix(&m->gate,1,experts,hidden);
            p.down = matrix(&m->down,1,latent,hidden);
            p.w1 = matrix(&m->shared1,1,intermediate,hidden);
            p.w2 = matrix(&m->shared2,1,hidden,intermediate);
            if (shape_.scope==Scope::Logits) {
                bf16(m->up);
                p.up = matrix(&m->up,1,hidden,latent);
                p.latent_norm = m->latent_norm ? vector<BF>(*m->latent_norm,latent) : unit_;
                prefill::require(p.latent_norm,"missing latent normalization");
            }
        }
        return p;
    }

    void op(int i, const char* name, const char* leaf, int n, int k=0, bool rotate=false) {
        prefill::check(cudaGetLastError());
        if (observer_) observer_->op(i,name,leaf,rows_,n,k,rotate);
    }

    template<class T>
    void tap(int i, const char* name, const T* p, int n, int k) {
        static_assert(std::is_same_v<T,float> || std::is_same_v<T,BF> ||
                      std::is_same_v<T,int32_t> || std::is_same_v<T,uint8_t>);
        if (!observer_) return;
        sample_.resize(size_t(n)*k*sizeof(T));
        mem_.download(sample_.data(),p,sample_.size());
        constexpr char type = std::is_same_v<T,float> ? 'f' : std::is_same_v<T,BF> ? 'b'
                            : std::is_same_v<T,uint8_t> ? 'u' : 'i';
        observer_->tap(i,name,type,n,k,sample_.data());
    }

    void tap_kv(int i, const char* name, const void* p, int rows) {
        if (kv_type_ == NcKvType::Q8_0)
            tap(i,name,static_cast<const uint8_t*>(p),rows,int(kv_stride_));
        else
            tap(i,name,static_cast<const BF*>(p),rows,attention_dim);
    }

    void linear(int i, const char* name, const Matrix& w, const BF* x, BF* y, bool act=false) {
        if (w.bf) {
            prefill::require(!act, "unexpected fused activation");
            nc_bf16_linear(mem_.blas,x,w.bf,y,rows_,w.n,w.k,stream());
            op(i,name,"nc_bf16_linear",w.n,w.k);
        } else if (rows_==1) {
            {
                prefill::TrunkMode mode;
                prefill::require(w.q && w.scale && ncx::gemv_dm_supported(w.k),"S8_K GEMV unavailable");
                ncx::launch_gemv_dm_bf16(w.q,w.scale,x,1,w.n,w.k,w.rotate,act,clamp,y,stream());
            }
            op(i,name,act ? "launch_gemv_dm_bf16.act" : "launch_gemv_dm_bf16",w.n,w.k,w.rotate);
        } else {
            prefill::require(w.q && w.scale && ncx::pp_trunk_ready(rows_,w.k), "S8_K PP unavailable");
            ncx::launch_pp_gemm_bf16(w.q,w.scale,x,rows_,w.n,w.k,w.rotate,act,clamp,y,stream());
            op(i,name,act ? "launch_pp_gemm_bf16.act" : "launch_pp_gemm_bf16",w.n,w.k,w.rotate);
        }
        tap(i,name,y,rows_,w.n);
    }

    friend class ShortForward<CudaTarget>;
    bool accepts() const {
        return mem_.open && (shape_.scope==Scope::FirstShared || (head_ && pool_ && pool_->valid()));
    }
    ForwardShape shape() const { return shape_; }
    const std::vector<Block>& blocks() const { return target_.blocks; }
    bool reset() {
        if (!mem_.open) return false;
        output_.clear();
        sum_.emplace<std::monostate>();
        prefill::check(cudaStreamSynchronize(stream()));
        if (bank_) {
            if (bank_->mapped_rows()) ++pages_.trims;
            prefill::require(bank_->rewind(0),"cannot reset mapped KV");
        }
        for (const auto& p : blocks_) {
            if (p.history) {
                prefill::check(cudaMemsetAsync(p.history,0,hist*conv_rows*sizeof(BF),stream()));
                prefill::check(cudaMemsetAsync(p.ssm,0,heads*state_width*sizeof(float),stream()));
            } else if (!bank_) {
                const size_t bytes = shape_.context*kv_stride_;
                prefill::check(cudaMemsetAsync(p.kc,0,bytes,stream()));
                prefill::check(cudaMemsetAsync(p.vc,0,bytes,stream()));
                prefill::check(cudaMemsetAsync(p.ikc,0,shape_.context*index_dim*sizeof(BF),stream()));
            }
        }
        return finish();
    }
    bool begin(const int* ids, int t, int pos) {
        if (!mem_.open) return false;
        output_.clear();
        if (bank_) {
            // ShortForward fenced the previous frame (or reset). No leaf
            // may run if even one of the eight layers failed to grow.
            const int end = pos+t;
            prefill::require(bank_->mapped_rows()==pos && bank_->ensure(end),"cannot grow mapped KV");
            const auto f = bank_->footprint(end);
            prefill::require(f && f->device==bank_->device_bytes() && f->host==bank_->host_bytes() &&
                             f->device<=pages_.reserved_growth,"mapped KV accounting mismatch");
            if (pages_.rows < end) {
                pages_.rows = end;
                pages_.device = f->device;
                pages_.host = f->host;
                pages_.index = f->index;
            }
        }
        rows_ = t;
        pos_ = pos;
        if (observer_ && t==1) pool_->snapshot(*observer_,-1,"initial");
        const auto& table = target_.embeddings;
        raw_.resize(t*table.row_bytes());
        std::string err;
        if (!gather_embeddings(table,ids,t,raw_.data(),raw_.size(),err)) throw std::runtime_error(err);
        if (encoded_) {
            mem_.store(encoded_,raw_.data(),raw_.size());
            ncx::launch_decode_bf16(ncx::C_S8_K,encoded_,t,hidden,table.fwht128,nullptr,emb_,stream());
            op(-1,"embed","launch_decode_bf16",hidden,0,table.fwht128);
        } else {
            for (size_t j=0;j<raw_.size();j+=2) {
                uint16_t bits;
                std::memcpy(&bits, raw_.data()+j, 2);
                prefill::require(finite_bf16(bits),"nonfinite embedding");
            }
            mem_.store(emb_,raw_.data(),raw_.size());
            op(-1,"embed","copy_bf16",hidden);
        }
        tap(-1,"embed",emb_,t,hidden);
        return true;
    }
    bool expand() {
        nc_embed_to_wide_streams(emb_,streams_,rows_,hidden,residuals,stream());
        op(-1,"wide","nc_embed_to_wide_streams",residuals*hidden);
        tap(-1,"wide",streams_,rows_,residuals*hidden);
        return true;
    }
    bool read(int i, const char* name, const float* a, const BF* w, BF* dst) {
        if (scan_step()) {
            // Read the already committed residual. Do not carry a deferred
            // write across a cancellation point or over a diagnostic tap.
            ncx::launch_wide_step(streams_,nullptr,nullptr,nullptr,nullptr,forget,
                                  a,w,dst,nullptr,nullptr,nullptr,1,hidden,eps,stream());
            op(i,name,"launch_wide_step.read",hidden);
        } else {
            nc_wide_read_rmsnorm(streams_,a,w,dst,rows_,hidden,residuals,eps,stream());
            op(i,name,"nc_wide_read_rmsnorm",hidden);
        }
        tap(i,name,dst,rows_,hidden);
        return true;
    }
    bool gdp(size_t index, R contract) {
        const int i = int(index);
        const auto& p = blocks_.at(index);
        BF *hq = p.history, *hk = hq + hist*dq, *hv = hk + hist*dk;
        const auto& x = split_;
        if (contract != shape_.recurrence) return false;
        if (contract == R::Serial) {
            nc_split_6_bf16(fused_,x[0],dq,x[1],dk,x[2],dv,x[3],dg,x[4],dd,x[5],db,rows_,stream());
            op(i,"split","nc_split_6_bf16",input_rows);
            constexpr const char* names[] = {"q","k","v","gate","decay","beta"};
            for (size_t j=0;j<x.size();++j) tap(i,names[j],x[j],rows_,projection_rows[j]);
        }
        tap(i,"ssm0",p.ssm,heads,state_width);
        tap(i,"histq0",hq,hist,dq);
        tap(i,"histk0",hk,hist,dk);
        tap(i,"histv0",hv,hist,dv);
        if (scan_step()) {
            // One row has contiguous Q,K,V,gate,decay,beta subranges.
            // The fused leaf updates all four state planes in place and
            // produces the gated output, not a separate recurrence tap.
            const BF *q=fused_, *k=q+dq, *v=k+dk, *gate=v+dv, *decay=gate+dg, *beta=decay+dd;
            static_assert(qk_dim==128 && v_dim==64 && reflections==3 && taps==4);
            prefill::require(reinterpret_cast<uintptr_t>(p.ssm)%16==0,"unaligned GDP state");
            for (const BF* a : {q,k,v,gate,decay,beta,static_cast<const BF*>(gated_)})
                prefill::require(reinterpret_cast<uintptr_t>(a)%4==0,"unaligned GDP row");
            nc_gdp_t1_fused(q,hq,p.conv,k,hk,p.conv+dq*taps,v,hv,p.conv+(dq+dk)*taps,
                            decay,beta,p.a_log,p.bias,p.ssm,gate,p.o_norm,gated_,heads,lower,eps,stream());
            op(i,"gdp","nc_gdp_t1_fused",dg);
        } else if (contract == R::Serial) {
            const auto& c = conv_;
            nc_gdp_conv1d_silu_qkv(x[0],c[0],hq,p.conv,dq,x[1],c[1],hk,p.conv+dq*taps,dk,
                                   x[2],c[2],hv,p.conv+(dq+dk)*taps,dv,rows_,stream());
            op(i,"conv","nc_gdp_conv1d_silu_qkv",conv_rows);
            tap(i,"cq",c[0],rows_,dq);
            tap(i,"ck",c[1],rows_,dk);
            tap(i,"cv",c[2],rows_,dv);
            nc_gdp_recurrence(c[0],c[1],c[2],x[4],x[5],p.a_log,p.bias,p.ssm,rec_,rows_,
                              heads,qk_dim,v_dim,reflections,lower,stream());
            op(i,"gdp","nc_gdp_recurrence",dg);
            nc_gdp_o_norm_gated(rec_,x[3],p.o_norm,gated_,rows_,heads,v_dim,eps,stream());
            op(i,"gate","nc_gdp_o_norm_gated",dg);
        } else {
            ncx::launch_gdp_prefill_fused(fused_,hq,hk,hv,p.conv,p.a_log,p.bias,p.ssm,
                                          p.o_norm,rec_,gated_,nullptr,0,rows_,heads,lower,eps,stream());
            op(i,"gdp","launch_gdp_prefill_fused",dg);
        }
        if (!scan_step()) tap(i,"rec",rec_,rows_,dg);
        tap(i,"ssm",p.ssm,heads,state_width);
        tap(i,"histq",hq,hist,dq);
        tap(i,"histk",hk,hist,dk);
        tap(i,"histv",hv,hist,dv);
        tap(i,"gated",gated_,rows_,dg);
        return true;
    }
    const int32_t* select_keys(int i, const DeviceBlock& p) {
        const int end = pos_ + rows_;
        if (end <= indexing::top) return nullptr;
        // The fused projection already wrote the four weights. The query
        // uses a separate layer-normalized input, not the attention query.
        if (p.in.n != dsa_rows) linear(i,"iw",p.index_weights,norm_,iw_);
        else tap(i,"iw",iw_,rows_,index_heads);
        nc_layernorm_bf16(norm_,p.q_norm,p.q_bias,iq_in_,rows_,hidden,1e-6f,stream());
        op(i,"iq_in","nc_layernorm_bf16",hidden);
        linear(i,"iq",p.index_query,iq_in_,iq_);
        const indexing::Buffers<BF> buffers{{iq_,size_t(rows_)*iq_width},
            {iw_,size_t(rows_)*index_heads},{p.ikc,size_t(end)*index_dim},scores_,winners_,selector_};
        indexing::Dispatch submitted;
        prefill::check(indexing::submit({index_policy(),pos_,rows_,shape_.context,shape_.sm},
                                        buffers,stream(),submitted));
        prefill::require(submitted.sparse && submitted.plan.count,"missing sparse selection");
        if (observer_) for (int j=0; j<submitted.plan.count; ++j) {
            const auto& t = submitted.plan.tiles[j];
            const auto& leaf = submitted.leaves[j];
            observer_->op(i,"scores",leaf.scores,t.rows,t.stride(),index_dim,false);
            if (leaf.selection)
                observer_->op(i,"select",leaf.selection,t.rows,indexing::top,t.stride(),false);
        }
        indexed_.tiles += submitted.plan.count;
        indexed_.parallel += submitted.parallel;
        indexed_.native_ordered += submitted.native_ordered;
        (rows_==1 ? indexed_.decode_rows : indexed_.prefill_rows) += rows_;
        tap(i,"idx_topk",submitted.sparse,rows_,indexing::top);
        return submitted.sparse;
    }
    bool attention(int i, const DeviceBlock& p) {
        if (p.in.n == dsa_rows) {
            linear(i,"qkv",p.in,norm_,fused_);
            nc_split_5_bf16(fused_,q_,q_width,k_,attention_dim,v_,attention_dim,
                            ik_,index_dim,iw_,index_heads,rows_,stream());
            op(i,"split","nc_split_5_bf16",dsa_rows);
            tap(i,"q",q_,rows_,q_width);
            tap(i,"k",k_,rows_,attention_dim);
            tap(i,"v",v_,rows_,attention_dim);
            tap(i,"ik",ik_,rows_,index_dim);
        } else {
            linear(i,"q",p.in,norm_,q_);
            linear(i,"k",p.key,norm_,k_);
            linear(i,"v",p.value,norm_,v_);
            linear(i,"ik",p.index,norm_,ik_);
        }
        // The index must advance even when every preceding row is visible.
        const int end = pos_ + rows_;
        if (rows_==1) {
            tap_kv(i,"kc0",p.kc,pos_);
            tap_kv(i,"vc0",p.vc,pos_);
            tap(i,"ikc0",p.ikc,pos_,index_dim);
        }
        const bool q8 = kv_type_ == NcKvType::Q8_0;
        nc_kv_cache_append(k_,v_,p.kc,p.vc,pos_,rows_,attention_dim,stream(),kv_type_);
        op(i,"kv",q8 ? "nc_kv_cache_append.q8_0" : "nc_kv_cache_append",attention_dim);
        kv_counts_.appended += rows_;
        nc_layernorm_bf16(ik_,p.k_norm,p.k_bias,kn_,rows_,index_dim,1e-6f,stream());
        op(i,"kn","nc_layernorm_bf16",index_dim);
        nc_idx_k_cache_append(kn_,p.ikc,pos_,rows_,index_dim,stream());
        op(i,"ikc","nc_idx_k_cache_append",index_dim);
        tap_kv(i,"kc",p.kc,end);
        tap_kv(i,"vc",p.vc,end);
        tap(i,"ikc",p.ikc,end,index_dim);
        const auto* sparse = select_keys(i,p);
        if (rows_==1 || q8) {
            nc_mqa_attention(q_,p.kc,p.vc,sparse,indexing::top,mqa_,split_out_,split_ml_,pos_,rows_,
                             attention_heads,attention_dim,stream(),nullptr,kv_type_,true);
            op(i,"mqa",q8 ? "nc_mqa_attention.q8_0" : "nc_mqa_attention",q_width);
        } else {
            const bool fast = mqa_math_ == MqaMath::Fast;
            const auto* k = static_cast<const BF*>(p.kc);
            const auto* v = static_cast<const BF*>(p.vc);
            const bool submitted = fast
                ? nc_mqa_prefill_whole_row(q_,k,v,sparse,indexing::top,mqa_,pos_,rows_,
                                           attention_heads,attention_dim,shape_.sm,stream())
                : ncx::launch_mqa_prefill_whole_row(q_,k,v,sparse,indexing::top,mqa_,pos_,rows_,
                                                    attention_heads,shape_.sm,stream());
            prefill::require(submitted,"whole-row MQA unavailable");
            op(i,"mqa",fast ? "nc_mqa_prefill_whole_row" : "launch_mqa_prefill_whole_row",q_width);
        }
        (rows_==1 ? kv_counts_.decode : kv_counts_.prefill) += rows_;
        tap(i,"mqa",mqa_,rows_,q_width);
        return true;
    }
    bool route(int i, const DeviceBlock& p) {
        nc_bf16_linear_f32(mem_.blas,shortcut_,p.gate.bf,router_,rows_,experts,hidden,stream());
        op(i,"router","nc_bf16_linear_f32",experts,hidden);
        tap(i,"router",router_,rows_,experts);
        nc_moe_router_topk(router_,p.router_bias,ids_,weights_,rows_,experts,routes,3.16f,true,stream());
        op(i,"route","nc_moe_router_topk",routes,experts);
        tap(i,"ids",ids_,rows_,routes);
        tap(i,"weights",weights_,rows_,routes);
        return true;
    }
    bool submit(int i) {
        const auto& m = std::get<Moe>(target_.blocks.at(i).ffn);
        std::vector<int32_t> ids(rows_*routes);
        std::vector<float> weights(rows_*routes);
        mem_.download(ids.data(),ids_,ids.size()*sizeof(int32_t));
        mem_.download(weights.data(),weights_,weights.size()*sizeof(float));
        auto work = pool_->plan(m.slot,rows_,ids,weights);
        prefill::require(work.has_value(),"invalid expert routes");
        if (observer_ && rows_==1) {
            // Present the actual submission in router rank order, not in
            // the resident/miss order used to issue the pair batches.
            std::array<int32_t,4*routes> ledger{};
            for (const auto& g : work->plan().groups) {
                const int rank = work->plan().pairs.at(g.begin);
                const auto info = slab_info(target_.weights->experts.at(m.slot*experts+g.expert));
                prefill::require(info && info->bytes<=INT32_MAX && ids.at(rank)==g.expert,"route ledger");
                ledger.at(4*rank) = g.expert;
                ledger.at(4*rank+1) = g.side==RouteSide::Resident ? g.slot : -1;
                ledger.at(4*rank+2) = g.slot;
                ledger.at(4*rank+3) = int32_t(info->bytes);
            }
            observer_->tap(i,"route",'i',routes,4,ledger.data());
        }
        if (split_leaf_) {
            sum_ = split_leaf_->submit(*pool_,*cpu_,*work,latent_,i,observer_,ordered_batches_,overlap_);
        } else {
            sum_ = pair_leaf_->submit(*pool_,*work,latent_,i,observer_);
        }
        // Count submitted pairs, not distinct experts. An admission was a
        // miss even though its destination is now in the resident map.
        for (const auto& g : work->plan().groups)
            if (g.side==RouteSide::Resident) hits_ += g.count;
        lookups_ += work->plan().pairs.size();
        return true;
    }
    bool normalize(int i,const DeviceBlock& p) {
        // Never narrow the native CPU + GPU accumulator before RMSNorm.
        if (auto src = std::get_if<const float*>(&sum_)) {
            nc_rmsnorm_f32_to_bf16(*src,p.latent_norm,znorm_,rows_,latent,eps,stream());
            op(i,"znorm","nc_rmsnorm_f32_to_bf16",latent);
        } else if (auto src = std::get_if<const BF*>(&sum_)) {
            nc_rmsnorm_bf16(*src,p.latent_norm,znorm_,rows_,latent,eps,stream());
            op(i,"znorm","nc_rmsnorm_bf16",latent);
        } else return false;
        sum_.emplace<std::monostate>();
        tap(i,"znorm",znorm_,rows_,latent);
        return true;
    }
    bool write(int i, const Connection& c, const char* name, const BF* extra=nullptr) {
        if (scan_step()) {
            ncx::launch_wide_step(streams_,update_,extra,c.write,c.retention,forget,
                                  nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,1,hidden,eps,stream());
            op(i,name,"launch_wide_step.write",residuals*hidden);
        } else {
            nc_wide_write(streams_,update_,extra,c.write,c.retention,forget,rows_,hidden,residuals,stream());
            op(i,name,"nc_wide_write",residuals*hidden);
        }
        tap(i,name,streams_,rows_,residuals*hidden);
        return true;
    }
    void activate(int i, int width) {
        nc_clamped_relu2_inplace(inter_,int64_t(rows_)*width,clamp,stream(),nullptr,width);
        op(i,"act","nc_clamped_relu2_inplace",width);
        tap(i,"act",inter_,rows_,width);
    }
    bool finish() {
        prefill::check(cudaEventRecord(mem_.done,stream()));
        prefill::check(cudaEventSynchronize(mem_.done));
        return true;
    }

    bool issue(int i, Action action) {
        using A = Action;
        if (!mem_.open) return false;
        if (action == A::Expand) return expand();
        if (action == A::Fence) return finish();
        if (action == A::Readout) return read(i,"readout",readout_,readout_norm_,final_);
        if (action == A::Logits) {
            output_ = head_->project(final_,rows_);
            if (observer_) {
                const char* leaf = head_->packed() ? "launch_gemv_dm_f32" : "nc_bf16_linear_f32";
                observer_->op(i,"logits",leaf,1,vocabulary,hidden,head_->rotates());
                observer_->tap(i,"logits",'f',1,vocabulary,output_.data());
                if (rows_==1) pool_->snapshot(*observer_,i,"slots");
            }
            return true;
        }
        const auto& p = blocks_.at(i);
        switch (action) {
            case A::Shortcut: return read(i,"shortcut",p.shortcut_read,p.shortcut_norm,shortcut_);
            case A::Router: return route(i,p);
            case A::Latent: linear(i,"latent",p.down,shortcut_,latent_); break;
            case A::Norm: return read(i,"norm",p.mixer.read,p.mixer.norm,norm_);
            case A::GdpInput: linear(i,"fused",p.in,norm_,fused_); break;
            case A::Gdp: return gdp(i,shape_.recurrence);
            case A::Dsa: return attention(i,p);
            case A::Output: linear(i,"mixer",p.out,p.ssm ? gated_ : mqa_,update_); break;
            case A::WriteMixer:
                write(i,p.mixer,"postattn");
                if (std::holds_alternative<std::monostate>(target_.blocks[i].ffn))
                    tap(i,"post",streams_,rows_,residuals*hidden);
                break;
            case A::Ffn: return read(i,"ffn",p.ffn.read,p.ffn.norm,norm_);
            case A::DenseUp: linear(i,"dense1",p.w1,norm_,inter_); break;
            // For one row the S8_K down projection activates on load.
            case A::Activate: if (rows_!=1 || p.w2.bf) activate(i,dense); break;
            case A::DenseDown: linear(i,"dense2",p.w2,inter_,update_,rows_==1 && !p.w2.bf); break;
            case A::WriteDense: return write(i,p.ffn,"post");
            case A::Shared:
                linear(i,"shared1",p.w1,norm_,inter_);
                if (p.w2.bf) activate(i,intermediate);
                linear(i,"shared",p.w2,inter_,shared_,!p.w2.bf);
                break;
            case A::Experts: return submit(i);
            case A::Normalize: return normalize(i,p);
            case A::Tail: linear(i,"tail",p.up,znorm_,update_); break;
            case A::WriteMoe: return write(i,p.ffn,"post",shared_);
            default: return false;
        }
        return true;
    }

    static Target bind(std::shared_ptr<const ModelPlan> plan, LatentNorm mode, ForwardShape s,
                       const std::optional<FullLimits>& limits) {
        prefill::require(s.sm == 89 && s.context >= 9 && s.context <= max_greedy_context &&
                         (s.context <= indexing::top || (s.single && limits && limits->automatic())) &&
                         (limits ? s.scope==Scope::Logits : s.scope==Scope::FirstShared) &&
                         (s.recurrence == R::Serial || s.recurrence == R::Scan), "unsupported scope");
        if (limits) prefill::require(limits->experts.budget<=limits->arena,"invalid pool budget");
        if (limits && limits->q8_kv)
            prefill::require(limits->automatic() && s.single,"Q8_0 requires automatic placement");
        if (limits && limits->kv_resident)
            prefill::require(limits->q8_kv && s.context>indexing::top &&
                             limits->kv_resident>0 && limits->kv_resident<=s.context,
                             "mapped KV needs Q8_0 and a valid device prefix");
        if (limits && limits->ordered_index)
            prefill::require(limits->automatic() && s.context>indexing::top &&
                             limits->experts.policy==RoutePolicy::Split && s.recurrence==R::Serial,
                             "--ordered-index needs automatic split placement and context > 2048");
        if (limits && limits->mapped_upload)
            prefill::require(limits->automatic(),"mapped upload requires automatic placement");
        if (limits && (limits->ordered_batches || limits->overlap))
            prefill::require(limits->automatic() && limits->experts.policy==RoutePolicy::Split,
                             "ordered batches and overlap require automatic split placement");
        if (limits && limits->cold_limit)
            prefill::require(limits->automatic() && limits->experts.policy==RoutePolicy::Split,
                             "positive --ram-gib requires automatic split placement");
        if (limits && !limits->seed.empty())
            prefill::require(limits->automatic() && limits->experts.policy==RoutePolicy::Split &&
                             limits->seed.size()==28*experts,"invalid split expert profile");
        if (limits && limits->automatic()) {
            const auto& slots = limits->experts;
            prefill::require(s.single && !(limits->cap && limits->reserve) &&
                             !slots.per_layer && !slots.scratch && !slots.budget,
                             "invalid automatic pool limits");
        }
        if (limits && limits->ordered_workers) {
            const auto& slots = limits->experts;
            prefill::require(s.single && s.recurrence==R::Serial && mode==LatentNorm::Learned &&
                             slots.supports_team(limits->ordered_workers,limits->automatic()),
                             "unsupported ordered CPU team");
        }
        std::string error;
        auto target = bind_target(std::move(plan),mode,error);
        if (!target) throw std::runtime_error(error);
        prefill::require(ordered_blocks(target->blocks), "invalid target order");
        if (s.single) {
            // Do not mix the two continuation contracts. In particular a
            // packed head owns DM scratch for K=12288; BF16 uses no DM.
            const bool scan = s.recurrence==R::Scan;
            const auto codec = scan ? WeightCodec::S8_K : WeightCodec::BF16;
            const auto matches = [codec](const Linear& w) { return w.weight.codec==codec; };
            prefill::require(limits && (scan
                             ? limits->experts.policy==RoutePolicy::Paged && mode==LatentNorm::Unit
                             : limits->experts.policy==RoutePolicy::Split &&
                               (limits->automatic() || limits->experts.per_layer>0) &&
                               mode==LatentNorm::Learned) &&
                             target->embeddings.codec==codec && matches(target->head),
                             "unsupported single-row contract");
            for (const auto& b : target->blocks) {
                if (auto* g = std::get_if<Gdp>(&b.mixer))
                    prefill::require(std::all_of(g->in.begin(),g->in.end(),matches) && matches(g->out),
                                     "mismatched GDP");
                else {
                    const auto& d = std::get<Dsa>(b.mixer);
                    prefill::require(matches(d.q) && matches(d.out),"mismatched attention");
                }
                if (auto* f = std::get_if<Dense>(&b.ffn))
                    prefill::require(matches(f->w1) && matches(f->w2),"mismatched dense");
                if (auto* m = std::get_if<Moe>(&b.ffn))
                    prefill::require(matches(m->shared1) && matches(m->shared2),"mismatched shared");
            }
        }
        return std::move(*target);
    }

public:
    CudaTarget(std::shared_ptr<const ModelPlan> plan, LatentNorm mode, ForwardShape shape,
               std::optional<FullLimits> limits=std::nullopt, MqaMath mqa_math=MqaMath::Fast)
        : mem_(limits ? limits->arena : size_t(1)<<30),
          target_(bind(std::move(plan),mode,shape,limits)), shape_(shape), mqa_math_(mqa_math),
          ordered_index_(limits && limits->ordered_index),
          kv_type_(limits && limits->q8_kv ? NcKvType::Q8_0 : NcKvType::BF16) {
        prefill::require(mqa_math==MqaMath::Fast || mqa_math==MqaMath::Standard,"invalid MQA math");
        if (shape.single)
            prefill::require(mqa_math==(shape.recurrence==R::Scan ? MqaMath::Standard : MqaMath::Fast) &&
                             !std::getenv("NCX_GDP_FUSE"),
                             "unsupported single-row arithmetic");
        prefill::require(!std::getenv("NCX_GDP_SCAN") && !std::getenv("NCX_PP_SM86") &&
                         !std::getenv("NCX_MQA_WR") && !std::getenv("STRATA_NC_MQA_WR"),
                         "implicit leaf override not supported");
        if (shape.context > indexing::top)
            prefill::require(!std::getenv("NCX_IDX_FAST") && !std::getenv("NCX_TOPK_FAST") &&
                             !std::getenv("STRATA_NC_IDX_FAST"),"implicit index override not supported");
        mem_.start(shape.sm);
        if (limits && limits->kv_resident) {
            const auto granule = nc_vmm_granularity(0);
            const auto probe = granule ? nc_vmm_chunk_new_host(0,granule) : 0;
            prefill::require(probe,"--kv-resident needs pinned host VMM support");
            nc_vmm_chunk_free(probe);
            auto& bank = bank_.emplace();
            prefill::require(bank.reserve(0,shape.context,kv_stride_,limits->kv_resident),
                             "cannot reserve mapped KV");
            const auto full = bank.footprint(shape.context);
            prefill::require(full.has_value(),"invalid mapped KV extent");
            pages_.reserved_growth = full->device;
        }
        if (limits) {
            if (!limits->automatic())
                pool_.emplace(mem_,*target_.weights,limits->experts,shape.single);
            if (limits->experts.policy==RoutePolicy::Split) {
                if (limits->ordered_workers)
                    cpu_.emplace(limits->ordered_workers,CpuMxfp4Pool::Reduction::Ordered);
                else
                    cpu_.emplace(1);
                split_leaf_.emplace(mem_,shape.single);
                ordered_batches_ = limits->ordered_batches;
                overlap_ = limits->overlap;
            } else {
                pair_leaf_.emplace(mem_,*target_.weights);
            }
            if (mode==LatentNorm::Unit)
                unit_ = mem_.upload<BF>(std::vector<uint16_t>(latent,0x3f80));
            znorm_ = mem_.allocate<BF>(capacity*latent);
            final_ = mem_.allocate<BF>(capacity*hidden);
            readout_ = vector<float>(target_.readout,residuals);
            readout_norm_ = vector<BF>(target_.norm,hidden);
            head_.emplace(mem_,target_.head);
        }
        for (const auto& b : target_.blocks) {
            blocks_.push_back(upload(b));
            if (!limits && std::holds_alternative<Moe>(b.ffn)) break;
        }
        if (stage_) prefill::require(ncx::pp_trunk_init(128,dense,0), "INT8 PP scratch unavailable");
        if (target_.embeddings.codec == WeightCodec::S8_K)
            encoded_ = mem_.allocate<uint8_t>(capacity*target_.embeddings.row_bytes());
        emb_ = mem_.allocate<BF>(capacity*hidden);
        norm_ = mem_.allocate<BF>(capacity*hidden);
        streams_ = mem_.allocate<float>(capacity*residuals*hidden);
        fused_ = mem_.allocate<BF>(capacity*input_rows);
        rec_ = mem_.allocate<BF>(capacity*dg);
        gated_ = mem_.allocate<BF>(capacity*dg);
        update_ = mem_.allocate<BF>(capacity*hidden);
        inter_ = mem_.allocate<BF>(capacity*dense);
        q_ = mem_.allocate<BF>(capacity*q_width);
        k_ = mem_.allocate<BF>(capacity*attention_dim);
        v_ = mem_.allocate<BF>(capacity*attention_dim);
        ik_ = mem_.allocate<BF>(capacity*index_dim);
        iw_ = mem_.allocate<BF>(capacity*index_heads);
        kn_ = mem_.allocate<BF>(capacity*index_dim);
        mqa_ = mem_.allocate<BF>(capacity*q_width);
        if (shape.context > indexing::top) {
            const auto w = indexing::workspace(index_policy(),shape.context);
            prefill::require(w.has_value(),"unsupported sparse workspace");
            iq_in_ = mem_.allocate<BF>(capacity*hidden);
            iq_ = mem_.allocate<BF>(capacity*iq_width);
            scores_ = {mem_.allocate<float>(w->score_floats),w->score_floats};
            winners_ = {mem_.allocate<int32_t>(w->id_count),w->id_count};
            if (w->scratch_words)
                selector_ = {mem_.allocate<uint32_t>(w->scratch_words),w->scratch_words};
        }
        if (shape.single) {
            // NC_ADA: T=1 uses at most 128 splits. Q8_0 prefill
            // needs at most 16 rows x 8 splits, then one per row.
            constexpr int splits = 128;
            split_out_ = mem_.allocate<float>(splits*q_width);
            split_ml_ = mem_.allocate<float>(splits*attention_heads*2);
        }
        shortcut_ = mem_.allocate<BF>(capacity*hidden);
        latent_ = mem_.allocate<BF>(capacity*latent);
        shared_ = mem_.allocate<BF>(capacity*hidden);
        router_ = mem_.allocate<float>(capacity*experts);
        ids_ = mem_.allocate<int32_t>(capacity*routes);
        weights_ = mem_.allocate<float>(capacity*routes);
        if (shape.recurrence == R::Serial) {
            for (size_t i=0;i<split_.size();++i) split_[i] = mem_.allocate<BF>(capacity*projection_rows[i]);
            for (size_t i=0;i<conv_.size();++i) conv_[i] = mem_.allocate<BF>(capacity*projection_rows[i]);
        } else prefill::require(ncx::reserve_gdp_halo(capacity), "scan scratch unavailable");
        if (limits && limits->automatic()) {
            // Size the pool last. Live usage includes the leaf, head, KV,
            // trunk and library workspaces; only owner bytes debit the arena.
            if (stage_) prefill::require(ncx::pp_trunk_ready(capacity,dense),"INT8 PP scratch unavailable");
            prefill::check(cudaDeviceSynchronize());
            size_t free, total;
            prefill::check(cudaMemGetInfo(&free,&total));
            pool_.emplace(mem_,*target_.weights,limits->experts,shape.single,
                          PoolBudget{total,free,mem_.bytes,limits->arena,limits->cap,limits->reserve,
                                     pages_.reserved_growth},
                          limits->cold_limit,limits->seed,limits->mapped_upload);
        }
    }
    void observe(Observer* sink) {
        require_idle();
        prefill::require(!sink || !bank_,"mapped KV is outside the observer arena");
        observer_ = sink;
    }
    size_t resident_bytes() const {
        return mem_.bytes + (bank_ ? bank_->device_bytes() : 0);  // excludes library caches
    }
    uint64_t cold_bytes() const { return pool_ ? pool_->cold_bytes() : 0; }
    int promoted_by_seed() const { return pool_ ? pool_->promoted_by_seed() : 0; }
    prefill::SplitCounts split_counts() const {
        return split_leaf_ ? split_leaf_->counts() : prefill::SplitCounts{};
    }
    std::pair<uint64_t,uint64_t> uploads() const {
        return pool_ ? pool_->uploads() : std::pair<uint64_t,uint64_t>{};
    }
    int cpu_workers() const { return cpu_ ? cpu_->num_threads() : 0; }
    IndexCounts index_counts() const { return indexed_; }
    KvCounts kv_counts() const { return kv_counts_; }
    KvPages kv_pages() const { return pages_; }
    NcKvType kv_type() const { return kv_type_; }
    std::pair<uint64_t,uint64_t> expert_counts() const { return {hits_,lookups_}; }
    std::pair<int,int> pool_counts() const {
        if (!mem_.open || !pool_) return {};
        return pool_->counts();
    }
    std::vector<float> logits() const {
        // The request marks its state valid only after the final event.
        if (!committed()) return {};
        return output_;
    }
    void close() {
        invalidate();
        observer_ = nullptr;
        output_.clear();
        cpu_.reset();
        prefill::require(mem_.close(), "CUDA error during teardown");
        if (bank_) prefill::require(bank_->release(),"cannot release mapped KV");
    }
};

}  // namespace strata::nemochonk::nano
