#pragma once

#include "nc_nano_prepare.hpp"
#include "nc_nano_runtime.hpp"
#include "nc_kernels.cuh"
#include "ncx/ncx_kernels.hpp"

namespace strata::nemochonk::nano::prefill {

// The arena owns the exclusive process lease. Scope this switch to a
// single matrix submission, including when the launcher rejects a shape.
struct TrunkMode {
    TrunkMode() {
        require(!ncx::g_trunk_dp,"trunk mode already active");
        ncx::g_trunk_dp = 1;
    }
    ~TrunkMode() { ncx::g_trunk_dp = 0; }
    TrunkMode(const TrunkMode&) = delete;
    TrunkMode& operator=(const TrunkMode&) = delete;
};

class OutputHead {
    static constexpr int tile = 4096;
    static_assert(vocabulary%tile==0);
    Resources& mem_;
    const bool rotate_;
    BF* bf_ = nullptr;
    int8_t* q_ = nullptr;
    float *scales_ = nullptr, *logits_ = nullptr;

    void upload(const TensorView& w) {
        constexpr size_t elems = size_t(vocabulary)*hidden;
        uint8_t* raw = nullptr;
        if (w.codec==WeightCodec::BF16) {
            bf_ = mem_.allocate<BF>(elems);
        } else {
            raw = mem_.allocate<uint8_t>(tile*w.row_bytes());
            q_ = mem_.allocate<int8_t>(elems);
            scales_ = mem_.allocate<float>(elems/64);
        }
        // Each projection row is independent. The existing relayout leaf
        // indexes whole 256-element blocks relative to its input pointer.
        for (int first=0;first<vocabulary;first+=tile) {
            const size_t offset = size_t(first)*hidden;
            Linear part{binding::rows(w,first,tile),std::nullopt};
            auto image = prepare_matrix(&part,1,tile,hidden);
            require(image.has_value(),"invalid output weights");
            if (bf_) {
                mem_.store(bf_+offset,image->bits.data(),image->bits.size()*sizeof(BF));
            } else {
                mem_.store(raw,image->packed.data(),image->packed.size());
                ncx::launch_relayout_s8(raw,tile*hidden/256,q_+offset,scales_+offset/64,mem_.stream);
                check(cudaGetLastError());
            }
        }
        check(cudaStreamSynchronize(mem_.stream));
        if (q_) {
            // The imported DM scratch lives for the diagnostic process.
            // There is no second stream and no global-memory override.
            ncx::dm_init_slots(nullptr);
            check(cudaGetLastError());
            ncx::dm_set_global(true);
        }
        logits_ = mem_.allocate<float>(vocabulary);
    }

public:
    OutputHead(Resources& mem,const Linear& w) : mem_(mem),rotate_(w.weight.fwht128) {
        require(!w.qscale && binding::matrix(w.weight,vocabulary,hidden),"unsupported output head");
        upload(w.weight);
    }
    OutputHead(const OutputHead&) = delete;
    OutputHead& operator=(const OutputHead&) = delete;
    bool packed() const { return q_!=nullptr; }
    bool rotates() const { return rotate_; }

    std::vector<float> project(const BF* x,int rows) {
        require(mem_.open && rows>0 && rows<=31,"invalid output rows");
        std::vector<uint16_t> input(rows*hidden);
        mem_.download(input.data(),x,input.size()*sizeof(BF));
        require(std::all_of(input.begin(),input.end(),finite_bf16),"nonfinite final hidden state");
        const auto* last = x+(rows-1)*hidden;
        if (bf_) {
            nc_bf16_linear_f32(mem_.blas,last,bf_,logits_,1,vocabulary,hidden,mem_.stream);
        } else {
            TrunkMode mode;
            require(ncx::gemv_dm_supported(hidden),"unavailable output GEMV");
            ncx::launch_gemv_dm_f32(q_,scales_,last,1,vocabulary,hidden,rotate_,logits_,mem_.stream);
        }
        check(cudaGetLastError());
        std::vector<float> result(vocabulary);
        mem_.download(result.data(),logits_,result.size()*sizeof(float));
        for (float x : result) require(std::isfinite(x),"nonfinite logit");
        return result;
    }
};

} // namespace strata::nemochonk::nano::prefill
