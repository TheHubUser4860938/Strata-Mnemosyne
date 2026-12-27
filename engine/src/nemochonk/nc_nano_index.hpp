#pragma once

#include "nc_nano_target.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace strata::nemochonk::nano::indexing {

static_assert(index_heads==4 && index_dim==128);
constexpr int top = 2048, max_rows = 31, max_tiles = (max_rows+7)/8;

// Internal retains the library selector on a fast-score miss. OrderedInternal
// keeps the same native score tiles but always uses native ordered selection.
// Deterministic uses NCX tiles and selectors. Both ordered policies emit
// ascending keys and prefer lower keys on ties. Value 3 remains invalid.
enum class Policy { Internal = 1, Deterministic, OrderedInternal = 4 };
struct Request {
    Policy policy;
    int pos, rows, context, sm;
};

struct Tile {
    int first, pos, rows; // query offset, absolute position, row count
    int stride() const { return pos+rows; }
};
struct Plan {
    int count = 0; // zero: dense attention, no index work
    std::array<Tile,max_tiles> tiles{};
    // High-water marks, not a replacement for the caller's score capacity:
    // changing that capacity can change the tile choice on the next call.
    size_t score_floats = 0, scratch_words = 0;
};

namespace detail {
constexpr bool native_scores(Policy policy) {
    return policy==Policy::Internal || policy==Policy::OrderedInternal;
}
constexpr int base_tile(Policy policy, int context) {
    if (native_scores(policy)) return 64;
    return context>=524288 ? 8 : context>=262144 ? 16 : 32; // NCX idx_tile()
}
} // namespace detail

// Match the v0.2.44 tile choice before checking *every* actual extent.
// Shrinking a tile to fit can change the scorer (TC starts at 16 rows).
inline bool plan(Request r, size_t score_capacity, Plan& out) {
    if ((!detail::native_scores(r.policy) && r.policy!=Policy::Deterministic) || r.sm!=89 ||
        (r.rows!=1 && (r.rows<9 || r.rows>max_rows)) ||
        r.context<1 || r.context>(1<<20) || r.pos<0 || r.pos>r.context-r.rows) return false;

    Plan next;
    const int end = r.pos+r.rows;
    if (end>top) {
        const int base = detail::base_tile(r.policy,r.context);
        // Below 32 rows the references never round a larger fit down.
        const int tile = std::max(base,int(std::min<size_t>(r.rows,score_capacity/end)));
        for (int first=0;first<r.rows;first+=tile) {
            const Tile t{first,r.pos+first,std::min(tile,r.rows-first)};
            const size_t scores = size_t(t.rows)*t.stride();
            if (scores>score_capacity) return false;
            next.score_floats = std::max(next.score_floats,scores);
            next.tiles[next.count++] = t;
        }

        // Internal has one tile. hist11 reuses one histogram, four metadata
        // words and up to a full causal row of candidates (no FP8 shortlist).
        if (r.policy==Policy::Internal && end>8192 && (r.rows<=6 || end>=32768))
            next.scratch_words = 2048+4+size_t(end);
        // ncx_topk_par.cuh: eligibility uses the whole request, never a
        // short prefill tail. Only one-row decode is in scope here.
        if (r.policy==Policy::Deterministic && r.rows==1 && r.pos>=4*4096)
            next.scratch_words = 2048+8+2*256;
    }
    out = next;
    return true;
}

struct Workspace {
    size_t score_floats = 0, scratch_words = 0, id_count = 0;
};

// Element capacities for all sm_89 requests in one configured window.
[[nodiscard]] inline std::optional<Workspace> workspace(Policy policy, int context) {
    if (context<9) return std::nullopt;
    // The last decode maximizes selector scratch: hist11 reuses one causal
    // row, and NCX parallel selection is ineligible for every prefill here.
    Plan decode;
    if (!plan({policy,context-1,1,context,89},size_t(context),decode)) return std::nullopt;
    if (!decode.count) return Workspace{};

    // Keep this exact score capacity for dynamic tiling, not a tile's
    // high-water mark. Winner IDs survive across all tiles of a request.
    const int rows = std::min(max_rows,detail::base_tile(policy,context));
    return Workspace{size_t(rows)*context,decode.scratch_words,size_t(max_rows)*top};
}

// Contiguous, disjoint caller-owned device views. Sizes count elements, not bytes.
// The cache starts at absolute key zero and includes the newly appended rows.
template<class T> struct Buffer {
    T* data = nullptr;
    size_t size = 0;
};
template<class BF> struct Buffers {
    Buffer<const BF> query, weights, cache;
    Buffer<float> scores;
    Buffer<int32_t> ids;
    Buffer<uint32_t> scratch;
};

template<class BF>
bool validate(Request r, const Buffers<BF>& b, Plan& out) {
    static_assert(sizeof(BF)==2);
    Plan next;
    if (!plan(r,b.scores.size,next)) return false;
    if (next.count) {
        struct Range { uintptr_t begin, end; };
        Range used[6];
        int count = 0;
        const auto add = [&](auto view, size_t need, size_t alignment) {
            if (!need) return true;
            const auto begin = reinterpret_cast<uintptr_t>(view.data);
            constexpr size_t unit = sizeof(*view.data);
            const size_t available = view.size;
            if (!view.data || begin%alignment || available<need ||
                available>(UINTPTR_MAX-begin)/unit) return false;
            const auto end = begin+available*unit;
            for (int i=0;i<count;++i)
                if (begin<used[i].end && used[i].begin<end) return false;
            used[count++] = {begin,end};
            return true;
        };
        // uint4 query/key loads and the internal histogram require 16 B.
        if (!add(b.query,size_t(r.rows)*index_heads*index_dim,16) ||
            !add(b.weights,size_t(r.rows)*index_heads,2) ||
            !add(b.cache,size_t(r.pos+r.rows)*index_dim,16) ||
            !add(b.scores,next.score_floats,4) || !add(b.ids,size_t(r.rows)*top,4) ||
            !add(b.scratch,next.scratch_words,r.policy==Policy::Internal ? 16 : 4)) return false;
    }
    out = next;
    return true;
}

} // namespace strata::nemochonk::nano::indexing

#if defined(NC_ADA) && !defined(STRATA_USE_HIP)
#include "nc_kernels.cuh"
#include "ncx/ncx_kernels.hpp"

namespace strata::nemochonk::nano::indexing {

struct Dispatch {
    Plan plan;
    const int32_t* sparse = nullptr;
    int parallel = 0;
    int native_ordered = 0;
    struct Leaves {
        const char* scores = nullptr;
        const char* selection = nullptr; // null for combined scoring + selection
    };
    std::array<Leaves,max_tiles> leaves{};
};

// Asynchronous on the cache owner's stream. Invalid inputs enqueue nothing.
// On a CUDA error discard partial device results; the caller owns the fence.
[[nodiscard]] inline cudaError_t submit(Request r, const Buffers<__nv_bfloat16>& b,
                                       cudaStream_t stream, Dispatch& out) {
    Dispatch next;
    if (!validate(r,b,next.plan)) return cudaErrorInvalidValue;
    const bool native = detail::native_scores(r.policy);
    auto* work = next.plan.scratch_words ? b.scratch.data : nullptr;
    for (int i=0;i<next.plan.count;++i) {
        const auto& t = next.plan.tiles[i];
        auto& leaf = next.leaves[i];
        const auto* q = b.query.data+size_t(t.first)*index_heads*index_dim;
        const auto* w = b.weights.data+size_t(t.first)*index_heads;
        auto* ids = b.ids.data+size_t(t.first)*top;
        auto* scores = b.scores.data; // reused after each same-stream selection

        // Both current fast launchers decline T<32. Keep their return value
        // authoritative; a scores-only fallback still needs ordered selection.
        const bool fast = native
            ? nc_dsa_indexer_scores_fast(q,w,b.cache.data,scores,t.pos,t.rows,index_heads,index_dim,r.sm,stream)
            : ncx::launch_dsa_indexer_scores_fast(q,w,b.cache.data,scores,t.pos,t.rows,index_heads,index_dim,r.sm,stream);
        const bool combined = !fast && r.policy==Policy::Internal;
        if (fast) {
            leaf.scores = native ? "nc_dsa_indexer_scores_fast" : "launch_dsa_indexer_scores_fast";
        } else {
            nc_dsa_indexer_topk(q,w,b.cache.data,scores,ids,t.pos,t.rows,index_heads,index_dim,top,
                                stream,work,true,!combined,nullptr,nullptr);
            leaf.scores = combined ? "nc_dsa_indexer_topk" : "nc_dsa_indexer_topk.scores";
        }
        if (const auto e=cudaGetLastError(); e!=cudaSuccess) return e;
        if (combined) continue;

        if (native) {
            nc_topk_det_fast(scores,t.stride(),ids,t.pos,t.rows,top,stream);
            leaf.selection = "nc_topk_det_fast";
            ++next.native_ordered;
        } else if (r.rows<=8 && ncx::launch_topk_par(scores,t.stride(),ids,t.pos,t.rows,top,
                                                      work,next.plan.scratch_words,stream)) {
            leaf.selection = "launch_topk_par";
            ++next.parallel;
        } else {
            ncx::launch_topk_det_fast(scores,t.stride(),ids,t.pos,t.rows,top,stream);
            leaf.selection = "launch_topk_det_fast";
        }
        if (const auto e=cudaGetLastError(); e!=cudaSuccess) return e;
    }
    if (next.plan.count) next.sparse = b.ids.data;
    out = next;
    return cudaSuccess;
}

} // namespace strata::nemochonk::nano::indexing
#endif
