// K23: causal radix selection on one stream. Packed gt/eq counts per CTA
// (256 threads x 32 keys = 8192 < 65536 per field), independent of stride;
// scatter unpacks segment sums before adding across CTAs, so at stride
// 1048576 every count and index stays well inside 32 bits.
#include "nc_kernels.cuh"
#include "nc_k23.hpp"

namespace strata::nemochonk {
namespace {
using U = uint32_t;
constexpr int B = 256, H = 2048, K = 2048;
constexpr U full = 0xffffffffu;
__device__ __forceinline__ U ordered(float x) {
    const U u = __float_as_uint(x);
    return u >> 31 ? ~u : u ^ 0x80000000u;
}

// Exclusive sum. Packed pairs never exceed 8192 per field within a CTA.
__device__ __forceinline__ U scan(U v, U *totals) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    U inc = v;
    #pragma unroll
    for (int k=1; k<32; k*=2) {
        U x = __shfl_up_sync(full, inc, k);
        if (lane>=k) inc+=x;
    }
    if (lane==31) totals[warp]=inc;
    __syncthreads();
    U prior=inc-v;
    #pragma unroll
    for (int w=0; w<8; ++w) if(w<warp) prior+=totals[w];
    return prior;
}

// Different CTAs scan disjoint sections of the same row. Only counts
// use atomics, never the output positions. No sentinel score required.
template<bool second>
__global__ void histogram(const float *scores,int stride,int pos,U *hist,
                          const uint2 *meta,uint2 *masks,int words) {
    __shared__ U local[H];
    const int t=blockIdx.y, tid=threadIdx.x, n=pos+t+1;
    for(int i=tid;i<H;i+=B) local[i]=0;
    const U cut=second ? meta[t].x : 0;
    __syncthreads();
    const float *row=scores+size_t(t)*stride;
    for(int base=blockIdx.x*B;base<stride;base+=gridDim.x*B) {
        int j=base+tid;
        U key=j<n ? ordered(row[j]) : 0;
        U high=key>>21;
        if constexpr (second) {
            bool match=j<n && high==cut;
            U gt=__ballot_sync(full,j<n && high>cut);
            U eq=__ballot_sync(full,match);
            if((tid&31)==0 && j<stride) masks[t*words+(j>>5)]=make_uint2(gt,eq);
            if(match) atomicAdd(local+((key>>10)&2047u),1u);
        } else {
            // Merge the very frequent zero/repeated scores within a warp.
            U valid=__ballot_sync(full,j<n);
            if(j<n) {
                U same=__match_any_sync(valid,high);
                if((tid&31)==__ffs(same)-1) atomicAdd(local+high,U(__popc(same)));
            }
        }
    }
    __syncthreads();
    for(int i=tid;i<H;i+=B) if(local[i]) atomicAdd(hist+t*H+i,local[i]);
}

// Find the descending bucket that contains rank k. The next pass only
// needs the digit and the number still needed among ties in that bucket.
template<int bins,bool first>
__global__ void boundary(U *hist,uint2 *meta) {
    __shared__ U totals[8];
    const int tid=threadIdx.x,t=blockIdx.x;
    const U k=first?K:meta[t].y;
    constexpr int per=bins/B;
    U count[per], sum=0;
    U *p=hist+t*H+bins-(tid+1)*per;
    #pragma unroll
    for(int i=0;i<per;++i) {count[i]=p[i];sum+=count[i];p[i]=0;}
    const U prior=scan(sum,totals);
    if(prior<k && prior+sum>=k) {
        U left=k-prior;
        for(int i=per-1;i>=0;--i) {
            if(left<=count[i]) {
                meta[t]=make_uint2(bins-(tid+1)*per+i,left);
                break;
            }
            left-=count[i];
        }
    }
}

// Each pair encodes 32 consecutive keys: already above the current
// prefix, or still equal to it. Discarded keys are never read again.
template<bool last>
__global__ void refine(const float *scores,int stride,U *hist,const uint2 *meta,
                       uint2 *masks,int words,U *segments) {
    const int tid=threadIdx.x, t=blockIdx.y, w=blockIdx.x*B+tid;
    const U cut=meta[t].x;
    uint2 m=w<words?masks[t*words+w]:make_uint2(0,0);
    U pending=m.y;
    if(pending) {
        m.y=0;
        const float *row=scores+size_t(t)*stride+w*32;
        while(pending) {
            const int b=__ffs(pending)-1;
            pending&=pending-1;
            U key=ordered(row[b]);
            U digit=last ? key&1023u : (key>>10)&2047u;
            if(digit>cut) m.x|=1u<<b;
            if(digit==cut) {
                m.y|=1u<<b;
                if constexpr (!last) atomicAdd(hist+t*H+(key&1023u),1u);
            }
        }
        masks[t*words+w]=m;
    }
    if constexpr(last) {
        __shared__ U total;
        if(!tid) total=0;
        __syncthreads();
        U count=__popc(m.x)+(U(__popc(m.y))<<16);
        #pragma unroll
        for(int d=16;d>0;d>>=1) count+=__shfl_down_sync(full,count,d);
        if((tid&31)==0) atomicAdd(&total,count);
        __syncthreads();
        if(!tid) segments[t*gridDim.x+blockIdx.x]=total;
    }
}

__global__ void scatter(const uint2 *masks,int words,const U *segments,const uint2 *meta,int *out) {
    __shared__ U sums[8];
    __shared__ uint2 before;
    const int tid=threadIdx.x,t=blockIdx.y,w=blockIdx.x*B+tid;
    if(tid<32) {
        U gt=0,eq=0;
        for(int i=tid;i<int(blockIdx.x);i+=32) {
            U v=segments[t*gridDim.x+i];
            gt+=v&65535u; eq+=v>>16;
        }
        #pragma unroll
        for(int d=16;d>0;d>>=1) {
            gt+=__shfl_down_sync(full,gt,d); eq+=__shfl_down_sync(full,eq,d);
        }
        if(!tid) before=make_uint2(gt,eq);
    }
    uint2 m=w<words?masks[t*words+w]:make_uint2(0,0);
    U prior=scan(__popc(m.x)+(U(__popc(m.y))<<16),sums);
    U ties=before.y+(prior>>16), need=meta[t].y;
    U offset=before.x+(prior&65535u)+min(ties,need);
    U selected=m.x;
    for(U eq=m.y;eq && ties<need;eq&=eq-1,++ties) selected|=eq&-eq;
    for(;selected;selected&=selected-1)
        out[t*K+offset++]=w*32+__ffs(selected)-1;
}
}

bool nc_topk_split(const float *scores,int stride,int32_t *out,int pos,int rows,int topk,
                   uint32_t *work,size_t capacity,cudaStream_t st) {
    if(topk!=K || rows<32 || rows>256 || pos<65536 || stride<rows || stride>1048576 ||
       pos>stride-rows || !k23::aligned(scores,out,work) ||
       k23::scratch_words(stride,rows)>capacity) return false;
    int words=(stride+31)/32, groups=(words+B-1)/B;
    auto *meta=reinterpret_cast<uint2*>(work+rows*H);
    auto *masks=meta+rows;
    auto *segments=reinterpret_cast<U*>(masks+rows*words);
    const dim3 scans((stride+16383)/16384,rows), chunks(groups,rows);
    // Once work is enqueued, a CUDA error must not become a selector fallback.
    auto check = [](cudaError_t e) {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[nc] K23 launch failed: %s\n", cudaGetErrorString(e));
            std::abort();
        }
    };
    check(cudaMemsetAsync(work,0,rows*H*sizeof(U),st));
    histogram<false><<<scans,B,0,st>>>(scores,stride,pos,work,meta,masks,words);
    boundary<H,true><<<rows,B,0,st>>>(work,meta);
    histogram<true><<<scans,B,0,st>>>(scores,stride,pos,work,meta,masks,words);
    boundary<H,false><<<rows,B,0,st>>>(work,meta);
    refine<false><<<chunks,B,0,st>>>(scores,stride,work,meta,masks,words,segments);
    boundary<1024,false><<<rows,B,0,st>>>(work,meta);
    refine<true><<<chunks,B,0,st>>>(scores,stride,work,meta,masks,words,segments);
    scatter<<<chunks,B,0,st>>>(masks,words,segments,meta,out);
    check(cudaGetLastError());
    return true;
}
}  // namespace strata::nemochonk
