// A one-hot activation exposes W2 addition order in every output tile.
#include "nc_cpu_mxfp4.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <vector>

using namespace strata::nemochonk;

namespace {
constexpr int H = 768, I = 4096;

bool trial(CpuMxfp4Pool& pool, int count, bool regroup) {
    // W1: value 1 at column zero, so the clamped BF16 activation is
    // exactly one. W2: the same single coefficient for every output.
    std::vector<uint8_t> w1(H*I/2+1), s1(H*I/32+1,127);
    std::vector<uint8_t> pos(w1.size()), neg(w1.size()), big(s1.size(),151);
    for (int r=0; r<I; ++r) w1[1+r*H/2] = 2;
    for (int r=0; r<H; ++r) {
        pos[1+r*I/2] = 2;
        neg[1+r*I/2] = 10;
    }

    // A nonzero initial sum must be added *after* the W2 reduction.
    // ((2^24 + 1) - 2^24) + 1 = 1 in FP32. Moving -2^24 before
    // the unit terms yields 2. The middle row is deliberately idle.
    const int rows = count+1;
    const int idle = count/2;
    std::vector<float> x(rows*H), out(x.size(),0.25f);
    std::array<CpuExpertGroup,4> group{};
    for (int e=0; e<4; ++e) {
        auto& g = group[e];
        g.w1_packed = w1.data()+1;
        g.w1_scale = s1.data()+1;
        g.w2_packed = (e==2 ? neg : pos).data()+1;
        g.w2_scale = (e%2 ? s1 : big).data()+1;
        g.count = count;
        for (int j=0; j<count; ++j) {
            g.token_idx[j] = j + (j>=idle);
            g.weight[j] = 1.f;
            x[g.token_idx[j]*H] = 1.f;
        }
    }
    if (regroup) std::swap(group[1],group[2]);
    for (int pass=0; pass<3; ++pass) {
        std::fill(out.begin(),out.end(),0.25f);
        if (!pass) {
            pool.run_groups(group.data(),4,x.data(),out.data(),rows,H,I,16.f);
        } else {
            volatile uint32_t done = 0;
            auto copy = group;
            pool.start_groups_async(copy.data(),4,x.data(),out.data(),rows,H,I,16.f,
                                    pass==2 ? &done : nullptr,5);
            if (pass==2) copy = {};
            pool.wait_groups_async();
            if (done != (pass==2 ? 5u : 0u)) return false;
        }
        for (int i=0; i<rows*H; ++i) {
            const float expected = i/H==idle ? 0.25f : regroup ? 2.25f : 1.25f;
            if (out[i] != expected) {
                std::fprintf(stderr,"W2: workers=%d count=%d swapped=%d pass=%d lane=%d got=%g expected=%g\n",
                             pool.num_threads(),count,int(regroup),pass,i,out[i],expected);
                return false;
            }
        }
    }
    pool.run_groups(nullptr,0,nullptr,nullptr,0,H,I,16.f);
    return true;
}
} // namespace

int main() {
    using Reduction = CpuMxfp4Pool::Reduction;
    CpuMxfp4Pool serial(1);
    if (serial.reduction() != Reduction::Dynamic) return 1;
    for (bool swapped : {false,true}) {
        for (int count : {1,3,8}) if (!trial(serial,count,swapped)) return 1;
        for (int n : {1,7,8}) {
            CpuMxfp4Pool team(n,Reduction::Ordered);
            if (team.num_threads()!=n || team.reduction()!=Reduction::Ordered) return 1;
            for (int count : {1,3,8}) if (!trial(team,count,swapped)) return 1;
        }
    }
    std::puts("PASS Nano W2 group order and additive output");
}
