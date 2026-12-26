#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

// Host-only Nano DSA staging. The selector owns membership and rank order.
// This step only deduplicates reads within one query tile. It cannot change
// precision, choose experts or reinterpret selected keys as physical offsets.
namespace strata::nemochonk::nano::staging {

inline constexpr int top = 2048, max_queries = 31, max_keys = 1 << 20;
inline constexpr int max_entries = max_queries * top;
static_assert(max_entries <= 65535);

struct Gather {
    std::vector<std::int32_t> source; // dense slot -> absolute key, first use order
    std::vector<std::int32_t> slots;  // query and rank -> dense slot, or -1 padding
};

// pos is the zero-based position of the first query. budget bounds the
// number of distinct keys. Reject a malformed row before reading either plane.
inline bool make(int pos, int count, const std::vector<std::int32_t>& ids,
                 int budget, Gather& out) {
    if (count<1 || count>max_queries || pos<0 || pos>max_keys-count ||
        budget<1 || budget>max_entries || ids.size()!=std::size_t(count*top)) return false;

    std::vector<std::uint16_t> order;
    order.reserve(ids.size());
    for (int row=0;row<count;++row) {
        const int end=pos+row+1, used=std::min(end,top);
        for (int k=0;k<top;++k) {
            const int i=row*top+k;
            if (k>=used) {
                if (ids[i]!=-1) return false;
            } else {
                if (ids[i]<0 || ids[i]>=end) return false;
                order.push_back(static_cast<std::uint16_t>(i));
            }
        }
    }

    // Stable grouping of 20-bit keys without a context-sized inverse table.
    // Equal keys in the same query end up adjacent even for unsorted ranks.
    std::vector<std::uint16_t> temp(order.size());
    for (int shift:{0,10}) {
        std::array<std::uint32_t,1024> start{};
        auto bucket=[&](std::uint16_t i) { return (ids[i]>>shift)&1023; };
        for (auto i:order) ++start[bucket(i)];
        std::uint32_t offset=0;
        for (auto& size:start) {
            const auto n=size;
            size=offset;
            offset+=n;
        }
        for (auto i:order) temp[start[bucket(i)]++]=i;
        order.swap(temp);
    }

    Gather next;
    next.slots.assign(ids.size(),-1);
    next.source.reserve(std::min<std::size_t>(budget,order.size()));
    int first=-1, prev=-1;
    for (int i:order) {
        if (prev<0 || ids[prev]!=ids[i]) first=i;
        else if (i/top==prev/top) return false;
        next.slots[i]=first;
        prev=i;
    }
    // In rank order the first occurrence has already received its dense
    // slot by the time any subsequent occurrence refers to it.
    for (int i=0;i<count*top;++i) {
        auto& slot=next.slots[i];
        if (slot<0) continue;
        if (slot==i) {
            if (next.source.size()==std::size_t(budget)) return false;
            slot=static_cast<std::int32_t>(next.source.size());
            next.source.push_back(ids[i]);
        } else {
            slot=next.slots[slot];
        }
    }
    out=std::move(next);
    return true;
}

struct Tile {
    Gather map;
    std::vector<std::uint8_t> k,v;
};

// read(plane,key) lends {pointer,bytes} until the next call. Plane 0 is
// K and 1 is V. cap counts only the candidate's two payloads, not mapping
// scratch or the previous live tile. Publish only after the last copy.
template<class Reader>
bool stage(int pos, int count, const std::vector<std::int32_t>& ids, int width,
           std::size_t cap, Reader& read, Tile& out) {
    if (width!=272 && width!=512) return false; // Q8_0 or BF16, 256 values
    const auto bytes=static_cast<std::size_t>(width);
    const int budget=int(std::min<std::size_t>(max_entries,cap/(2*bytes)));
    Tile next;
    if (!make(pos,count,ids,budget,next.map)) return false;
    const auto plane=next.map.source.size()*bytes;
    next.k.resize(plane);
    next.v.resize(plane);
    for (int p=0;p<2;++p) {
        auto* dst=p ? next.v.data() : next.k.data();
        for (auto id:next.map.source) {
            const auto [src,n]=read(p,id);
            if (!src || n!=bytes) return false;
            std::memcpy(dst,src,bytes);
            dst+=bytes;
        }
    }
    out=std::move(next);
    return true;
}
} // namespace strata::nemochonk::nano::staging
