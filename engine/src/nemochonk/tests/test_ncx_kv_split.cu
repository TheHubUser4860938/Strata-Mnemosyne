#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ncx/ncx_kvarena.hpp"
#include <cassert>
#include <cstdio>
#include <vector>
#include <cstdlib>

// Catch accounting the host tail as GPU demand, crossing a split inside
// one growth request, spilling index pages, and stale mappings on reset.
int main() {
    assert(cudaSetDevice(0)==cudaSuccess && cudaFree(nullptr)==cudaSuccess);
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
