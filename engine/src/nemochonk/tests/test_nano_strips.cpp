#include "../nc_nano_staging.hpp"
#include "../nc_nano_strips.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"check failed %d: %s\n",__LINE__,#x); std::exit(1); } } while (0)

namespace {
namespace staging = strata::nemochonk::nano::staging;
using strata::nemochonk::nano::strips::Reducer;
using strata::nemochonk::nano::strips::Strip;
using Id = std::int32_t;
constexpr int top=2048, limit=1048576;
constexpr float poison=std::numeric_limits<float>::quiet_NaN();

// Independent small-row oracle: stable sort in input order, then emit the
// selected set in key order. The only distinct equal finite values are +/-0.
template<class Score>
std::vector<Id> oracle(int pos,int rows,Score score) {
    struct Item { float value; Id id; };
    std::vector<Id> ids(rows*top,-1);
    for (int q=0;q<rows;++q) {
        std::vector<Item> items;
        for (int k=0;k<=pos+q;++k) items.push_back({score(q,k),k});
        std::stable_sort(items.begin(),items.end(),[](Item a,Item b) {
            if (a.value!=b.value) return a.value>b.value;
            return std::bit_cast<std::uint32_t>(a.value)<std::bit_cast<std::uint32_t>(b.value);
        });
        const int n=std::min(top,pos+q+1);
        auto dst=ids.begin()+q*top;
        for (int j=0;j<n;++j) dst[j]=items[j].id;
        std::sort(dst,dst+n);
    }
    return ids;
}

template<class Score>
void verify(int pos,int rows,int width,std::size_t stride,Score score,const std::vector<Id>& expected) {
    Reducer reducer(pos,rows);
    std::vector<float> scratch(1+(rows-1)*stride+width);
    auto* data=scratch.data()+1; // FP32 alignment, not necessarily vector alignment
    for (int first=0;first<pos+rows;) {
        const int keys=std::min(width,pos+rows-first);
        std::fill(scratch.begin(),scratch.end(),poison); // future keys and pitch padding
        for (int q=0;q<rows;++q)
            for (int j=0;j<keys && first+j<=pos+q;++j)
                data[q*stride+j]=score(q,first+j);
        CHECK(reducer.push({first,keys,rows,stride,data,(rows-1)*stride+keys}));
        first+=keys;
    }
    std::fill(scratch.begin(),scratch.end(),poison); // the final loan also ended at push
    std::vector<Id> ids{-7};
    CHECK(reducer.finish(ids) && ids==expected);
    staging::Gather map;
    CHECK(staging::make(pos,rows,ids,staging::max_entries,map));
    CHECK(!reducer.finish(ids) && ids==expected);
    CHECK(!reducer.push({0,1,rows,stride,data,scratch.size()-1}));
}

void frontiers() {
    auto mixed=[](int q,int k) { return float((13*k+17*q)%37-18); };
    for (int rows=1;rows<=31;++rows)
        verify(0,rows,3,7,mixed,oracle(0,rows,mixed));

    // The same tile crosses 2048 with single-key, ragged and full strips.
    const auto expected=oracle(2046,5,mixed);
    verify(2046,5,1,1,mixed,expected);
    verify(2046,5,257,263,mixed,expected);
    for (int stride:{524287,524288,524289})
        verify(2046,5,2051,stride,mixed,expected);

    auto zeros=[](int q,int k) { return (q+k)%2 ? 0.0f : -0.0f; };
    verify(4096,3,127,130,zeros,oracle(4096,3,zeros));
    auto equal=[](int,int) { return -5.0f; };
    verify(4096,2,2048,2048,equal,oracle(4096,2,equal));
}

// Closed form for long rows: the first 2046 tied keys and both late peaks.
// At 1M only the final query may consume anything from the final strip.
void long_rows(int pos,int rows) {
    auto score=[=](int q,int k) {
        return k==pos+q ? 2.0f : k==pos/2+q ? 1.0f : -1.0f;
    };
    std::vector<Id> ids;
    for (int q=0;q<rows;++q) {
        for (int k=0;k<top-2;++k) ids.push_back(k);
        ids.push_back(pos/2+q);
        ids.push_back(pos+q);
    }
    verify(pos,rows,1025,1031,score,ids);
}

void unpublished(Reducer& reducer) {
    std::vector<Id> ids{17,3,-1};
    const auto prior=ids;
    CHECK(!reducer.finish(ids) && ids==prior);
}

void malformed() {
    float data[32]{};
    const Strip whole{0,3,2,5,data,8}, prefix{0,2,2,5,data,7}, last{2,1,2,5,data+2,6};
    for (int pos:{INT_MIN,-1,limit-1,INT_MAX}) {
        Reducer r(pos,2);
        CHECK(!r.push(whole));
        unpublished(r);
    }
    for (int rows:{INT_MIN,-1,0,32,INT_MAX}) {
        Reducer r(0,rows);
        CHECK(!r.push({0,1,rows,1,data,32}));
        unpublished(r);
    }
    auto bad=[&](Strip strip) {
        Reducer r(1,2);
        CHECK(!r.push(strip));
        CHECK(!r.push(whole)); // a rejected strip closes the tile
        unpublished(r);
    };
    Strip s=whole;
    for (int first:{INT_MIN,-1,1,INT_MAX}) { s.first=first; bad(s); }
    s=whole;
    for (int keys:{INT_MIN,-1,0,4,INT_MAX}) { s.keys=keys; bad(s); }
    s=whole;
    for (int rows:{-1,0,1,3,INT_MAX}) { s.rows=rows; bad(s); }
    s=whole; s.scores=nullptr; bad(s);
    s.scores=reinterpret_cast<const float*>(reinterpret_cast<const char*>(data)+1); bad(s);
    s=whole; s.stride=0; bad(s);
    s.stride=2; bad(s);
    s.stride=SIZE_MAX; bad(s);
    s=whole; s.size=7; bad(s);
    s.size=SIZE_MAX; bad(s);

    Reducer empty(1,2), short_tile(1,2), overlap(1,2), extra(1,2);
    unpublished(empty);
    CHECK(short_tile.push(prefix));
    unpublished(short_tile);
    CHECK(!short_tile.push(last));
    CHECK(overlap.push(prefix) && !overlap.push(prefix));
    unpublished(overlap);
    CHECK(extra.push(whole) && !extra.push({3,1,2,5,data,6}));
    unpublished(extra);

    // Only the last visible value is invalid, after the first row is complete.
    constexpr float inf=std::numeric_limits<float>::infinity();
    for (float x:{poison,inf,-inf}) {
        Reducer r(1,2);
        data[7]=x;
        CHECK(r.push(prefix) && !r.push(last));
        unpublished(r);
    }
}
} // namespace

int main() {
    malformed();
    frontiers();
    long_rows(32766,5);
    long_rows(524286,5);
    long_rows(limit-1,1);
    long_rows(limit-31,31);
    std::puts("Nano strip checks passed");
}
