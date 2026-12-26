#include "nc_nano_staging.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"check failed %d: %s\n",__LINE__,#x); std::exit(1); } } while (0)

namespace {
namespace staging = strata::nemochonk::nano::staging;
using Id = std::int32_t;

// The row pointer is unaligned and valid only until the next read.
struct Rows {
    int width;
    alignas(16) std::array<std::uint8_t,513> buf{};
    int calls=0;
    int fail=0;

    static std::uint8_t value(int p,int id,int j) {
        return static_cast<std::uint8_t>((id>>(8*(j%3)))+p*91+j);
    }
    std::pair<const std::uint8_t*,std::size_t> operator()(int plane,int id) {
        CHECK((plane==0 || plane==1) && id>=0 && id<1048576);
        for (int j=0;j<width;++j) buf[j+1]=value(plane,id,j);
        ++calls;
        if (calls==fail) return {nullptr,std::size_t(width)};
        return {buf.data()+1,std::size_t(width)};
    }
};

void good(int pos,int width) {
    // Different rank order, one new row, 2047 repeated IDs across queries.
    std::vector<Id> ids;
    for (int j=0;j<2048;++j) ids.push_back(pos-j);
    for (int j=0;j<2048;++j) ids.push_back(pos-2046+j);
    Rows rows{width};
    staging::Tile tile;
    const auto bytes=std::size_t(2049)*width;
    CHECK(staging::stage(pos,2,ids,width,bytes*2,rows,tile));
    CHECK(rows.calls==4098 && tile.k.size()==bytes && tile.v.size()==bytes);
    CHECK(tile.map.source.size()==2049 && tile.map.slots.size()==4096);
    for (int j=0;j<4096;++j) {
        const int slot=tile.map.slots[j];
        CHECK(slot==(j<2048?j:j==4095?2048:4094-j));
        CHECK(tile.map.source[slot]==ids[j]);
        for (int i=0;i<width;++i) {
            CHECK(tile.k[slot*width+i]==Rows::value(0,ids[j],i));
            CHECK(tile.v[slot*width+i]==Rows::value(1,ids[j],i));
        }
    }
    const auto prior=tile;
    std::swap(ids[0],ids[1]);
    rows.calls=0;
    rows.fail=4098;
    CHECK(!staging::stage(pos,2,ids,width,bytes*2,rows,tile));
    CHECK(rows.calls==4098 && tile.k==prior.k && tile.v==prior.v &&
          tile.map.source==prior.map.source && tile.map.slots==prior.map.slots);
}

void malformed() {
    std::vector<Id> ids(4096,-1);
    ids[0]=1; ids[1]=0;
    ids[2048]=0; ids[2049]=2; ids[2050]=1;
    Rows rows{272};
    staging::Tile tile;
    CHECK(staging::stage(1,2,ids,272,1632,rows,tile));
    CHECK(rows.calls==6 && tile.map.source==std::vector<Id>({1,0,2}));
    CHECK(tile.map.slots[2]==-1 && tile.map.slots[4095]==-1);
    const auto saved=tile;
    const auto big=std::numeric_limits<std::size_t>::max();
    auto bad=[&](int pos,int count,int width,std::size_t cap) {
        CHECK(!staging::stage(pos,count,ids,width,cap,rows,tile));
        CHECK(rows.calls==6 && saved.k==tile.k && saved.v==tile.v &&
              saved.map.source==tile.map.source && saved.map.slots==tile.map.slots);
    };
    for (int pos:{-1,1048575,std::numeric_limits<int>::max()}) bad(pos,2,272,big);
    for (int count:{-1,0,1,3,32,std::numeric_limits<int>::max()}) bad(1,count,272,big);
    for (int width:{-1,0,256,271,513}) bad(1,2,width,big);
    bad(1,2,272,1631);
    bad(1,2,272,0);
    for (auto [i,x]:std::array<std::pair<int,int>,5>{{{0,0},{1,2},{1,-1},{2,-2},{4095,1}}}) {
        const auto before=std::exchange(ids[i],x);
        bad(1,2,272,big);
        ids[i]=before;
    }
    rows.width=271;
    CHECK(!staging::stage(1,2,ids,272,big,rows,tile));
    CHECK(rows.calls==7 && saved.k==tile.k && saved.v==tile.v);
}
} // namespace

int main() {
    malformed();
    for (int width:{272,512})
        for (int pos:{2047,32767,524287,1048574}) good(pos,width);
    std::puts("Nano staging checks passed");
}
