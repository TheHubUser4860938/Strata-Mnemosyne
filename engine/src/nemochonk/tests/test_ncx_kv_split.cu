#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ncx/ncx_kvarena.hpp"
#include <cassert>
#include <cstdio>
#include <vector>
#include <cstdlib>

#ifdef NC_NANO_SHARED
#include "nc_kernels.cuh"
#include "nc_nano_kv.hpp"
#include "nc_nano_runtime.hpp"
#include "nc_toggles.cuh"
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

namespace {
using namespace strata::nemochonk;
using nano::prefill::BF;
using nano::prefill::check;
using nano::prefill::require;

void nano_attention(NcKvType type) {
    constexpr int H = 16, D = 256, I = 128, K = 2048, max_t = 31, width = H*D;
    constexpr int layers = 8, resident = 32768, chunk = 2048;
    const size_t row = type == NcKvType::BF16 ? 512 : 272;
    const size_t g = nc_vmm_granularity(0);
    require(row == nc_kv_row_bytes(D,type) && g && g <= resident*row/2, "invalid VMM geometry");
    const auto up = [g](size_t n) { return (n+g-1)/g*g; };
    // First device page boundary beyond the dense window, then the first
    // row needing host bytes. Q8_0 row 38550 straddles the latter at 2 MiB.
    const int page = int(up((K+9)*row)/row);
    const int split = int(up(resident*row)/row);
    require(type != NcKvType::Q8_0 || up(resident*row)%row, "missing packed split row");
    const int capacity = split+16;
    nano::KvBank<NcVmmRange,nc_vmm_chunk_free> bank;
    nano::prefill::Resources mem(64u << 20); // fence the stream before bank destruction on error
    mem.start(89);
    const auto stream = mem.stream;
    require(!nc_sm89_toggles().mqa_skip_lo, "BF16 residual pass required");
    require(bank.reserve(0,capacity,row,resident), "KV reservation");
    auto physical = [&](int n) {
        const size_t idx = layers*up(size_t(n)*256);
        const size_t gpu = 2*layers*up(std::min(n,resident)*row);
        const size_t host = 2*layers*up(n*row)-gpu;
        const auto f = bank.footprint(n);
        require(f && f->index == idx && f->device == gpu+idx && f->host == host &&
                bank.device_bytes() == gpu+idx && bank.host_bytes() == host &&
                bank.mapped_rows() == n && !bank.bases(layers-1,n,1), "KV physical extent");
    };
    physical(0);

    // Map the entire bank, but only one layer needs a contiguous control.
    auto* kc = mem.allocate<uint8_t>(capacity*row);
    auto* vc = mem.allocate<uint8_t>(capacity*row);
    std::vector<BF> input(chunk*(2*D+I)), index(chunk*I), query(max_t*width);
    auto* src = mem.allocate<BF>(input.size());
    std::mt19937 rng(241);
    auto noise = [&] { return (int(rng() & 255)-128)/512.f; };
    for (auto& x : query) x = __float2bfloat16(1.f+noise());
    const auto* q = mem.upload<BF>(query);
    bool edited = false;
    auto append_to = [&](int end) {
        const int start = int(bank.mapped_rows());
        require(start < end && bank.ensure(end), "KV growth");
        physical(end);
        const auto b = bank.bases(layers-1,start,end-start);
        require(b.has_value(), "KV append range");
        for (int pos = start; pos < end; pos += chunk) {
            const int n = std::min(chunk,end-pos);
            for (int i = 0; i < n*D; ++i) {
                // Make the split key visible in every head, even among 2048
                // keys. Regrowth reverses its value, including both row halves.
                const bool hit = pos+i/D == split;
                input[i] = __float2bfloat16(hit ? 1.25f : noise());
                input[n*D+i] = __float2bfloat16((hit ? (edited ? -2.f : 2.f) : .75f)+noise());
            }
            auto* ik = input.data()+2*n*D;
            for (int i = 0; i < n*I; ++i) ik[i] = __float2bfloat16(noise());
            mem.store(src,input.data(),n*(2*D+I)*sizeof(BF));
            nc_kv_cache_append(src,src+n*D,kc,vc,pos,n,D,stream,type);
            check(cudaGetLastError());
            nc_kv_cache_append(src,src+n*D,b->k,b->v,pos,n,D,stream,type);
            check(cudaGetLastError());
            nc_idx_k_cache_append(src+2*n*D,reinterpret_cast<BF*>(b->index),pos,n,I,stream);
            check(cudaGetLastError());
            // The BF16 index has its own page boundaries. Keep each transfer
            // within a single allocation and fence before changing mappings.
            const size_t bytes = n*I*sizeof(BF);
            for (size_t off = 0; off < bytes;) {
                const size_t at = pos*I*sizeof(BF)+off;
                const size_t len = std::min(bytes-off,g-at%g);
                check(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(index.data())+off,b->index+at,
                                      len,cudaMemcpyDeviceToHost,stream));
                off += len;
            }
            check(cudaStreamSynchronize(stream));
            require(!std::memcmp(index.data(),ik,bytes), "BF16 index mismatch");
        }
    };

    // NC_ADA: 1 x 128 splits or up to 16 x 8. T>16 writes directly.
    constexpr int slots = 128;
    auto* so = mem.allocate<float>(slots*width);
    auto* ml = mem.allocate<float>(slots*H*2);
    auto* out = mem.allocate<BF>(max_t*width);
    auto* ids = mem.allocate<int32_t>(max_t*K);
    std::vector<int32_t> selected(max_t*K);
    std::vector<BF> ref(max_t*width), got(max_t*width);
    auto compare = [&](int T) {
        const int end = int(bank.mapped_rows()), pos = end-T;
        const auto b = bank.bases(layers-1,0,end);
        require(b && pos >= 0, "KV read range");
        if (end > K) {
            require(pos >= K, "short sparse row");
            for (int t = 0; t < T; ++t) {
                // Sorted, unique, causal: sample old pages and keep the newest
                // 1024 keys, including the split as soon as it is visible.
                const int tail = pos+t+1-K/2;
                for (int j = 0; j < K/2; ++j) {
                    selected[t*K+j] = j*tail/(K/2);
                    selected[t*K+K/2+j] = tail+j;
                }
            }
            mem.store(ids,selected.data(),T*K*sizeof(*ids));
        }
        const size_t bytes = T*width*sizeof(BF);
        auto run = [&](const void* k, const void* v, BF* dst) {
            check(cudaMemsetAsync(out,0xff,bytes,stream));
            check(cudaMemsetAsync(so,0xff,slots*width*sizeof(float),stream));
            check(cudaMemsetAsync(ml,0xff,slots*H*2*sizeof(float),stream));
            nc_mqa_attention(q,k,v,end > K ? ids : nullptr,K,out,so,ml,pos,T,H,D,stream,nullptr,type,true);
            check(cudaGetLastError());
            mem.download(dst,out,bytes);
        };
        run(kc,vc,ref.data());
        run(b->k,b->v,got.data());
        for (int i = 0; i < T*width; ++i) {
            const float x = __bfloat162float(got[i]);
            const bool hit = pos+i/width >= split;
            const float signal = hit && edited ? -x : x;
            const bool valid = hit ? signal > 1.25f && signal < 2.5f : x > .25f && x < 1.25f;
            if (std::memcmp(ref.data()+i,got.data()+i,sizeof(BF)) || !std::isfinite(x) || !valid) {
                std::fprintf(stderr,"kv=%s pos=%d T=%d element=%d contiguous=%g mapped=%g\n",
                             nc_kv_type_name(type),pos,T,i,__bfloat162float(ref[i]),x);
                throw std::runtime_error("MQA byte mismatch, invalid value or stale split row");
            }
        }
    };
    auto step = [&](int T) { append_to(int(bank.mapped_rows())+T); compare(T); };
    constexpr int sweep = 1+(9+max_t)*(max_t-8)/2;
    for (int start : {K-sweep,page-8}) {
        append_to(start);
        step(1);
        for (int T = 9; T <= max_t; ++T) step(T);
    }
    for (int edge : {resident,split}) {
        if (bank.mapped_rows() == edge+1) continue;
        append_to(edge-2);
        for (int i = -1; i <= 1; ++i) step(1);
    }
    compare(16); // only the last query can see the split row
    require(bank.rewind(split-15), "KV rewind");
    physical(split-15);
    edited = true;
    step(31);
    require(!bank.ensure(capacity+1) && !bank.footprint(capacity+1) &&
            !bank.bases(layers-1,capacity,1), "accepted oversized extent");
    physical(capacity);
    compare(1);
    const size_t device = bank.device_bytes(), host = bank.host_bytes();
    require(bank.rewind(0), "KV reset");
    physical(0);
    require(bank.release() && mem.close(), "KV cleanup");
    std::printf("verified nano-attention kv=%s index=bf16 dense/sparse T=1,9..31 granule=%zu "
                "page=%d split=%d rows=%d bank_device=%zu bank_host=%zu\n",
                nc_kv_type_name(type),g,page,split,capacity,device,host);
}
} // namespace
#endif

// Catch accounting the host tail as GPU demand, crossing a split inside
// one growth request, spilling index pages, and stale mappings on reset.
int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
    assert(cudaSetDevice(0)==cudaSuccess && cudaFree(nullptr)==cudaSuccess);
#ifdef NC_NANO_SHARED
    if (argc == 2 && std::strcmp(argv[1],"--nano-attention") == 0) {
        try {
            nano_attention(strata::nemochonk::NcKvType::BF16);
            nano_attention(strata::nemochonk::NcKvType::Q8_0);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr,"[FAIL] nano-attention: %s\n",e.what());
            return 1;
        }
    }
#endif
    for (size_t row : {512u,272u}) {
        ncx::KvArena a;
        constexpr size_t ctx=131072;
        assert(a.init(0,ctx));
        auto const g=a.granule();
        auto up=[g](size_t n){return (n+g-1)/g*g;};
        size_t prefix=32768;
        assert(!a.add(0) && !a.add(row,ctx+1) && !a.add(SIZE_MAX));
        auto* k=(unsigned char*)a.add(row,prefix);
        auto* v=(unsigned char*)a.add(row,prefix);
        auto* idx=(unsigned char*)a.add(256);
        assert(k && v && idx && !a.ensure(ctx+1));
        for (int round=0;round<2;++round) {
            for(size_t n : {1u,32767u,32768u,32769u,65536u,131072u}) {
                if (round && n<65536) continue;
                size_t gpu=a.mapped_bytes()-a.host_bytes();
                size_t demand=a.device_bytes_needed(n);
                assert(a.ensure(n) && !a.bytes_needed(n));
                assert(a.mapped_bytes()-a.host_bytes()==gpu+demand);
                assert(a.host_bytes()>=2*(up(n*row)-up(std::min(prefix,n)*row)));
                if(n<=prefix) assert(!a.host_bytes());
                if(n==ctx) assert(a.host_bytes()==2*(up(ctx*row)-up(prefix*row)));
                for (auto* p:{k,v,idx}) {
                    size_t bytes=n*(p==idx?256:row);
                    std::vector<unsigned char> ref(bytes),out(bytes);
                    for(size_t i=0;i<bytes;i++) ref[i]=(i*31+i/4096+round+n)%251;
                    assert(cudaMemcpy(p,ref.data(),bytes,cudaMemcpyDefault)==cudaSuccess);
                    assert(cudaMemcpy(out.data(),p,bytes,cudaMemcpyDefault)==cudaSuccess);
                    assert(out==ref);
                }
            }
            a.shrink(0);
            assert(!a.mapped_bytes() && !a.host_bytes());
        }
        std::printf("verified split row=%zu granule=%zu\n",row,g);
    }
}
