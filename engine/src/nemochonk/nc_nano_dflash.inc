// Include at global scope in nc_engine.cu after nc_dflash2.cuh, never in a
// second CUDA TU. The native loader and all kernel definitions stay there.
#if defined(NEMOCHONK_FULL) && defined(NC_NANO_SHARED)
#include "nc_nano_dflash.hpp"
#include "nc_nano_runtime.hpp"
#include "nc_elastic.hpp"

namespace strata::nemochonk::nano {

struct DFlash::Impl {
    NcDFlash2 df;
    dflash::State state;
    const cudaStream_t stream;
    decltype(&cuMemGetAddressRange) range = nullptr;
    int32_t* device_ids = nullptr;
    int32_t ids[max_depth]{};

    void check_stream() const {
        prefill::check(cudaGetLastError()); // includes the caller's preceding submission
        int current = -1;
        prefill::check(cudaGetDevice(&current));
        prefill::require(current==0,"DFlash2: wrong active device");
        cudaStreamCaptureStatus capture{};
        prefill::check(cudaStreamIsCapturing(stream,&capture));
        prefill::require(capture==cudaStreamCaptureStatusNone,"DFlash2: stream capture unsupported");
    }

    // After State has checked the declared extent and multiplication, bound
    // it again by the actual target cudaMalloc allocation, including offsets.
    void external(const void* p,size_t bytes) const {
        cudaPointerAttributes attr{};
        prefill::check(cudaPointerGetAttributes(&attr,p));
        const auto address = reinterpret_cast<CUdeviceptr>(p);
        CUdeviceptr base = 0;
        size_t size = 0;
        prefill::require(attr.type==cudaMemoryTypeDevice && attr.device==0 && attr.devicePointer==p &&
                         range(&base,&size,address)==CUDA_SUCCESS && dflash::contains(base,size,address,bytes) &&
                         std::find(df.allocs.begin(),df.allocs.end(),reinterpret_cast<void*>(base))==df.allocs.end(),
                         "DFlash2: expected separate, in-bounds target device storage");
    }

    Impl(const std::string& dir,int device,int context,int max_rows,cudaStream_t st,
         df15_q4::Mode precision) : state(context,max_rows,st), stream(st) {
        prefill::require(!dir.empty() && device==0 && st!=cudaStreamLegacy && st!=cudaStreamPerThread,
                         "DFlash2: expected a directory and explicit target stream on device 0");
        const auto mode = df15_q4::parse(std::getenv("DF15_Q4"),std::getenv("DF14_Q8"),
                                          std::getenv("STRATA_NC_DF2_Q8"));
        if (!mode.ok) throw std::runtime_error(mode.error);
        prefill::require(!mode.legacy_q8 && mode.mode==precision,"DFlash2: unexpected draft precision");
        check_stream();
        cudaDeviceProp prop{};
        prefill::check(cudaGetDeviceProperties(&prop,device));
        prefill::require(prop.major==8 && prop.minor==9,"DFlash2: expected sm_89");
        prefill::require(NcVmmApi::resolve("cuMemGetAddressRange",range),"DFlash2: allocation query unavailable");

        df.checked_host = true;
        std::string err;
        if (!df.load(dir,device,err,max_rows)) throw std::runtime_error(err);
        prefill::check(cudaStreamSynchronize(nullptr)); // native uploads precede the nonblocking target stream
        prefill::require(!df.release_failed && df.loaded && df.has_selector && df.selector_rank==256 &&
                         df.quant_mode==precision && !df.q8 && df.H==hidden && df.block_size==16 &&
                         df.mask_token_id==mask_id && df.layers.size()==5 && df.layers[4].window==16384,
                         "DFlash2: incompatible Nano Code load or failed temporary release");
        (void)state.tap_bytes(df.max_ingest_chunk);
        device_ids = df.dev_alloc<int32_t>(max_depth,err); // included in vram_bytes and free_all
        if (!device_ids) throw std::runtime_error(err);
    }
    ~Impl() {
        // Also covers an abandoned projection or a partially submitted body.
        df.release_status(cudaStreamSynchronize(stream),"cudaStreamSynchronize");
    }
};

DFlash::DFlash(const std::string& dir,int device,int context,int max_rows,cudaStream_t stream,
               df15_q4::Mode precision)
    : impl_(std::make_unique<Impl>(dir,device,context,max_rows,stream,precision)) {}
DFlash::~DFlash() = default;
std::size_t DFlash::resident_bytes() const { return impl_->df.vram_bytes; }
int DFlash::kv_len() const { return impl_->state.kv_len(); }

void DFlash::reset() {
    impl_->state.reset([&] {
        impl_->check_stream();
        prefill::check(cudaStreamSynchronize(impl_->stream));
        impl_->df.reset();
    });
}

DFlash::Taps DFlash::taps() const {
    return {impl_->df.d_taps_chunk,impl_->state.tap_bytes(impl_->df.max_ingest_chunk)};
}

void DFlash::ingest(int position,int rows,cudaStream_t stream) {
    auto& df = impl_->df;
    impl_->state.ingest(position,rows,stream,df.kv_len,[&] {
        impl_->check_stream();
        df.ingest(rows,position,stream);
        prefill::check(cudaStreamSynchronize(stream));
        return df.kv_len;
    });
}

const __nv_bfloat16* DFlash::body(int position,const Tokens& ids,int depth,
                                  const __nv_bfloat16* embeddings,size_t elements,cudaStream_t stream) {
    auto& df = impl_->df;
    impl_->state.body(position,ids,depth,embeddings,elements,stream,df.kv_len,[&] {
        impl_->check_stream();
        impl_->external(embeddings,elements*sizeof(*embeddings));
        prefill::check(cudaMemcpyAsync(df.d_x,embeddings,ids.size()*hidden*sizeof(*embeddings),
                                       cudaMemcpyDeviceToDevice,stream));
        df.set_pos(position,stream);
        df.draft_body(stream);
    });
    return df.d_h_out+hidden;
}

std::vector<int> DFlash::select(int pending,int depth,const float* logits,size_t elements,cudaStream_t stream) {
    auto& df = impl_->df;
    return impl_->state.select(pending,depth,logits,elements,stream,df.kv_len,[&] {
        impl_->check_stream();
        impl_->external(logits,elements*sizeof(*logits));
        df.gemm_bf16(df.sel_hproj,df.d_h_out+hidden,df.d_sel_g,df.selector_rank,depth,hidden,stream);
        k_df2_top32_tail<<<depth,1024,0,stream>>>(logits,vocabulary,df.d_cand_ids,df.d_cand_vals,df.d_tail_ml);
        prefill::check(cudaGetLastError());
        k_df2_bilinear_select<<<1,1024,0,stream>>>(
            pending,depth,vocabulary,df.selector_rank,df.d_cand_ids,df.d_cand_vals,df.d_tail_ml,
            df.d_sel_g,df.sel_pred,df.sel_succ,impl_->device_ids,df.d_prob);
        prefill::check(cudaGetLastError());
        prefill::check(cudaMemcpyAsync(impl_->ids,impl_->device_ids,depth*sizeof(int32_t),
                                       cudaMemcpyDeviceToHost,stream));
        prefill::check(cudaStreamSynchronize(stream));
        return std::vector<int>(impl_->ids,impl_->ids+depth);
    });
}

} // namespace strata::nemochonk::nano
#endif
