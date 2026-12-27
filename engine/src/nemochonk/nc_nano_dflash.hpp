// Nano Code proposal only. No CUDA headers or kernel definitions here.
#pragma once

#include "df15_q4_select.hpp"
#include "nc_nano_block.hpp"
#include "nc_tekken.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct CUstream_st;
struct __nv_bfloat16;

namespace strata::nemochonk::nano {

// One sequence on one borrowed, explicit target stream. The stream and device
// must remain live through destruction. Errors throw; discard a failed owner.
class DFlash {
    struct Impl;
    std::unique_ptr<Impl> impl_;

public:
    static constexpr int mask_id = 999, max_depth = 5;
    using Tokens = std::array<int,16>;
    struct Taps { __nv_bfloat16* data; std::size_t bytes; };

    // max_rows bounds a single tap ingest, not the target context. Explicit
    // draft precision must agree with the native loader (Legacy = BF16 only).
    DFlash(const std::string& dir,int device,int context,int max_rows,CUstream_st* stream,
           df15_q4::Mode precision);
    ~DFlash();
    DFlash(const DFlash&) = delete;
    DFlash& operator=(const DFlash&) = delete;

    std::size_t resident_bytes() const;
    int kv_len() const; // -1 after a failed submission
    void reset();       // drain and start from zero, never rewind the ring
    [[nodiscard]] Taps taps() const;
    void ingest(int position,int rows,CUstream_st* stream);

    // Pass the same IDs used to gather the contiguous [16,H] target BF16
    // matrix. Project depth rows from the returned pointer (already offset
    // past the anchor) before select. Both input extents are in elements.
    [[nodiscard]] const __nv_bfloat16* body(int position,const Tokens& ids,int depth,
                                            const __nv_bfloat16* embeddings,std::size_t elements,
                                            CUstream_st* stream);
    [[nodiscard]] std::vector<int> select(int pending,int depth,const float* logits,
                                          std::size_t elements,CUstream_st* stream);
};

namespace dflash {

inline bool contains(std::uintptr_t base,std::size_t size,std::uintptr_t address,std::size_t bytes) {
    return base && size<=UINTPTR_MAX-base && address>=base && bytes && bytes<=size && address-base<=size-bytes;
}

// Host submission boundary. Invalidate *before* calling the device: neither
// an exception nor an invalid second call can leave an old body selectable.
class State {
    static_assert(hidden==3072 && vocabulary==262144 && sizeof(float)==4);
    enum Phase { Ready, Project, Failed };
    Phase phase_ = Ready;
    const int context_, capacity_;
    CUstream_st* const stream_;
    int position_ = 0, pending_ = -1, depth_ = 0;

    void enter(Phase expected,CUstream_st* stream,int kv) {
        if (std::exchange(phase_,Failed)!=expected || stream!=stream_ || kv!=position_)
            throw std::runtime_error("DFlash2: stale sequence, body or stream");
    }
    static bool token(int id) { return id>=0 && id<vocabulary && id!=DFlash::mask_id; }
    static bool storage(const void* p,std::size_t n,std::size_t need,std::size_t width) {
        const auto start = reinterpret_cast<std::uintptr_t>(p);
        return p && !(start%width) && n>=need && n<=(UINTPTR_MAX-start)/width;
    }

public:
    State(int context,int capacity,CUstream_st* stream)
        : context_(context), capacity_(capacity), stream_(stream) {
        if (context<1 || context>(1<<20) || capacity<1 || capacity>2048 || !stream)
            throw std::runtime_error("DFlash2: invalid context, tap capacity or stream");
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    int kv_len() const { return phase_==Failed ? -1 : position_; }
    std::size_t tap_bytes(int allocated_rows) const {
        if (phase_!=Ready || allocated_rows<capacity_)
            throw std::runtime_error("DFlash2: unavailable tap buffer");
        return std::size_t(capacity_)*5*hidden*sizeof(uint16_t);
    }

    template<class Drain> void reset(Drain drain) {
        if (std::exchange(phase_,Failed)==Failed)
            throw std::runtime_error("DFlash2: discard failed owner");
        drain();
        position_ = 0;
        phase_ = Ready;
    }

    template<class Write> void ingest(int pos,int rows,CUstream_st* stream,int kv,Write write) {
        enter(Ready,stream,kv);
        if (pos!=position_ || rows<1 || rows>capacity_ || pos>context_-rows)
            throw std::runtime_error("DFlash2: invalid committed tap range");
        if (write()!=pos+rows) throw std::runtime_error("DFlash2: incomplete ingest");
        position_ += rows;
        phase_ = Ready;
    }

    template<class Run> void body(int pos,const DFlash::Tokens& ids,int depth,const void* x,
                                  std::size_t elements,CUstream_st* stream,int kv,Run run) {
        enter(Ready,stream,kv);
        if (!pos || pos!=position_ || depth<1 || depth>DFlash::max_depth || pos>context_-1-depth ||
            !token(ids[0]) || ids[0]==TekkenTokenizer::ID_EOS ||
            !std::all_of(ids.begin()+1,ids.end(),[](int id){ return id==DFlash::mask_id; }) ||
            !storage(x,elements,ids.size()*hidden,sizeof(uint16_t)))
            throw std::runtime_error("DFlash2: invalid anchor, mask, window or embeddings");
        run();
        pending_ = ids[0];
        depth_ = depth;
        phase_ = Project;
    }

    template<class Pick> std::vector<int> select(int pending,int depth,const float* logits,
                                                std::size_t elements,CUstream_st* stream,int kv,Pick pick) {
        enter(Project,stream,kv);
        if (pending!=pending_ || depth!=depth_ ||
            !storage(logits,elements,std::size_t(depth)*vocabulary,sizeof(float)))
            throw std::runtime_error("DFlash2: mismatched projection or short logits");
        auto ids = pick();
        if (ids.size()!=std::size_t(depth) || !std::all_of(ids.begin(),ids.end(),token))
            throw std::runtime_error("DFlash2: invalid selector output");
        phase_ = Ready;
        return ids;
    }
};

} // namespace dflash
} // namespace strata::nemochonk::nano
