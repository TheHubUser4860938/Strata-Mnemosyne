#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::nemochonk::nano {

// One finite deterministic DSA score row. IDs are absolute. A chunk
// carries scores for [first, first+count) exactly once, in prefix order.
// This is not a substitute for the native unordered atomic tie policy.
class Winners {
    static constexpr int top=2048;
    struct Entry {
        std::uint32_t key;
        std::int32_t id;
    };
    static bool better(Entry a,Entry b) noexcept {
        return a.key!=b.key ? a.key>b.key : a.id<b.id;
    }
    std::array<Entry,top> heap_;
    int end_,seen_=0;

    bool reject() noexcept { end_=0;return false; }
public:
    explicit Winners(int end) noexcept : end_(end>=1 && end<=1048576 ? end : 0) {}

    bool push(int first,const float* scores,int count) noexcept {
        static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
        if (!end_ || first!=seen_ || !scores || count<=0 || count>end_-seen_ ||
            reinterpret_cast<std::uintptr_t>(scores)%alignof(float)) return reject();
        for (int j=0;j<count;++j) {
            std::uint32_t u;
            std::memcpy(&u,scores+j,sizeof(u));
            if ((u&0x7f800000u)==0x7f800000u) return reject();
            // Preserve signed zero and subnormal order independent of FP mode.
            Entry x{(u>>31) ? ~u : (u^0x80000000u),seen_++};
            if (seen_<=top) {
                heap_[seen_-1]=x;
                if (seen_==top) std::make_heap(heap_.begin(),heap_.end(),better);
            } else if (better(x,heap_.front())) {
                // The root is the worst winner. Sift the new one down once.
                int at=0;
                while (at<top/2) {
                    int child=2*at+1;
                    if (child+1<top && better(heap_[child],heap_[child+1])) ++child;
                    if (!better(x,heap_[child])) break;
                    heap_[at]=heap_[child];
                    at=child;
                }
                heap_[at]=x;
            }
        }
        return true;
    }

    // A failed or completed row cannot be reopened. No output on failure.
    bool finish(std::array<std::int32_t,top>& ids) noexcept {
        if (!end_ || seen_!=end_) return reject();
        const int n=std::min(top,end_);
        std::sort(heap_.begin(),heap_.begin()+n,[](Entry a,Entry b){return a.id<b.id;});
        for (int i=0;i<n;++i) ids[i]=heap_[i].id;
        std::fill(ids.begin()+n,ids.end(),-1);
        end_=0;
        return true;
    }
};

} // namespace strata::nemochonk::nano
