#include "nc_nano_waves.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <utility>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"check failed %d: %s\n",__LINE__,#x); std::exit(1); } } while (0)

namespace {
using strata::nemochonk::nano::waves::Plan;
using strata::nemochonk::nano::staging::Tile;
using Id = std::int32_t;
constexpr int top = 2048, limit = 1048576;
constexpr auto unlimited = std::numeric_limits<std::size_t>::max();

template<class Key>
std::vector<Id> ranked(int pos,int count,Key key) {
    std::vector<Id> ids(count*top,-1);
    for (int q=0;q<count;++q)
        for (int r=0;r<std::min(top,pos+q+1);++r) ids[q*top+r]=key(q,r);
    return ids;
}

auto recent(int pos,int count) {
    return ranked(pos,count,[=](int q,int r) { return pos+q-r; });
}

struct Rows {
    std::size_t width, fail=0, calls=0;
    std::array<std::vector<Id>,2> reads{};
    alignas(16) std::array<std::uint8_t,513> scratch{};

    static std::uint8_t byte(int plane,Id key,std::size_t offset) {
        return static_cast<std::uint8_t>((key>>(8*(offset%3)))+plane*79+offset);
    }
    std::pair<const std::uint8_t*,std::size_t> operator()(int plane,Id key) {
        CHECK((plane==0 || plane==1) && key>=0 && key<limit);
        reads[plane].push_back(key);
        for (std::size_t j=0;j<width;++j) scratch[j+1]=byte(plane,key,j);
        if (++calls==fail) {
            if (!plane) return {nullptr,width};
            return {scratch.data()+1,width-1};
        }
        return {scratch.data()+1,width};
    }
};

void verify(int pos,int count,const std::vector<Id>& ids,int width,std::size_t cap) {
    auto input=ids;
    const auto plan=Plan::make(pos,count,input,width,cap);
    CHECK(plan && plan->size()>0 && plan->size()<=std::size_t(count));
    std::fill(input.begin(),input.end(),-1); // selector storage is already reusable
    const auto bytes=std::size_t(width);
    Tile tile;
    int first=0;
    for (std::size_t i=0;i<plan->size();++i) {
        const auto range=plan->range(i);
        CHECK(range.first==first && range.count>0 && range.count<=count-first);
        const int end=first+range.count;

        // Independent first-use map. Check the prefix and its one-row
        // extension, not a second implementation of the wave splitter.
        std::map<Id,Id> index;
        std::vector<Id> source, slots;
        for (int j=first*top;j<end*top;++j) {
            const Id key=ids[j];
            if (key==-1) { slots.push_back(-1); continue; }
            const auto [it,fresh]=index.emplace(key,Id(index.size()));
            if (fresh) source.push_back(key);
            slots.push_back(it->second);
        }
        CHECK(range.keys==source.size() && range.bytes==2*bytes*source.size() && range.bytes<=cap);
        if (end<count) {
            for (int j=end*top;j<(end+1)*top;++j)
                if (ids[j]!=-1) index.emplace(ids[j],-1);
            CHECK(2*bytes*index.size()>cap);
        }

        Rows rows{bytes};
        CHECK(plan->stage(i,rows,tile));
        CHECK(tile.map.source==source && tile.map.slots==slots);
        for (int p=0;p<2;++p) {
            const auto& data=p ? tile.v : tile.k;
            CHECK(rows.reads[p]==source && data.size()==bytes*source.size());
            for (std::size_t s=0;s<source.size();++s)
                for (std::size_t j=0;j<bytes;++j)
                    CHECK(data[s*bytes+j]==Rows::byte(p,source[s],j));
        }
        first=end;
    }
    CHECK(first==count);
}

void valid(int width) {
    const auto pair=2*std::size_t(width);
    verify(0,1,recent(0,1),width,pair);
    verify(0,31,recent(0,31),width,31*pair);
    verify(2046,5,recent(2046,5),width,top*pair);
    verify(32766,7,recent(32766,7),width,(top+2)*pair-1);
    verify(limit-1,1,recent(limit-1,1),width,unlimited);

    // Already selected ties, then permutations of the same winners.
    verify(32768,31,ranked(32768,31,[](int q,int r) { return q%2 ? top-1-r : r; }),
           width,top*pair);
    // Skew: 2047 shared keys and one new key per query through exact end.
    verify(limit-31,31,ranked(limit-31,31,[](int q,int r) {
        return r ? r-1 : limit-31+q;
    }),width,(top+2)*pair);
    // Keys can leave the union, then reappear across several boundaries.
    constexpr int starts[]={0,8,3,11,0,11,8000,8000,1,0};
    verify(524287,10,ranked(524287,10,[&](int q,int r) {
        return starts[q]+(37*r+13*q)%top;
    }),width,(top+8)*pair);
    // Maximum tile cardinality, but room for just one complete query.
    verify(limit-31,31,ranked(limit-31,31,[](int q,int r) { return q*top+r; }),
           width,top*pair);
}

void reject(int width) {
    const auto cap=2*std::size_t(width)*top;
    auto ids=recent(32768,31);
    for (int pos:{-1,limit-30,std::numeric_limits<int>::max()})
        CHECK(!Plan::make(pos,31,ids,width,cap));
    for (int count:{-1,0,32,std::numeric_limits<int>::max()})
        CHECK(!Plan::make(32768,count,ids,width,cap));
    for (int w:{-1,0,256,271,273,511,513,std::numeric_limits<int>::max()})
        CHECK(!Plan::make(32768,31,ids,w,unlimited));
    CHECK(!Plan::make(0,1,recent(0,1),width,0));
    CHECK(!Plan::make(2045,3,recent(2045,3),width,cap-1)); // only the last row fails
    CHECK(!Plan::make(0,32,recent(0,32),width,cap));

    // Every earlier query would fit as its own wave. None may be published.
    for (Id bad:std::array<Id,3>{-1,32768+31,ids[30*top]}) {
        const Id saved=std::exchange(ids.back(),bad);
        CHECK(!Plan::make(32768,31,ids,width,cap));
        ids.back()=saved;
    }
    ids[30*top-1]=32768+30; // valid in the final row, future in its predecessor
    CHECK(!Plan::make(32768,31,ids,width,cap));
    ids=recent(0,31);
    ids.back()=0;
    CHECK(!Plan::make(0,31,ids,width,cap));
    ids.pop_back();
    CHECK(!Plan::make(0,31,ids,width,cap));
    ids.insert(ids.end(),2,-1);
    CHECK(!Plan::make(0,31,ids,width,cap));
}

void replacement() {
    const auto plan=Plan::make(32767,3,recent(32767,3),512,1024*(top+1));
    CHECK(plan && plan->size()==2);
    Tile tile;
    Rows rows{512};
    CHECK(plan->stage(0,rows,tile));
    const auto prior=tile;
    auto refuse=[&](std::size_t wave,std::size_t fail) {
        Rows bad{512,fail};
        CHECK(!plan->stage(wave,bad,tile));
        CHECK(bad.calls==fail && tile.k==prior.k && tile.v==prior.v &&
              tile.map.source==prior.map.source && tile.map.slots==prior.map.slots);
    };
    refuse(plan->size(),0);
    refuse(unlimited,0);
    refuse(1,1);     // null K
    refuse(1,2*top); // short final V
    CHECK(plan->stage(1,rows,tile));
    CHECK(tile.map.source.size()==top && tile.map.slots.size()==top);
    CHECK(tile.k.size()==512*top && tile.v.size()==512*top);
    CHECK(tile.map.source.front()==32769 && tile.k.front()==Rows::byte(0,32769,0) &&
          tile.v.front()==Rows::byte(1,32769,0));
}
} // namespace

int main() {
    for (int width:{272,512}) {
        reject(width);
        valid(width);
    }
    replacement();
    std::puts("Nano wave checks passed");
}
