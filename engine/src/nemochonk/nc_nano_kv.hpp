#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

namespace strata::nemochonk::nano {

// One DSA layer: KvLayer<NcVmmRange, nc_vmm_chunk_free>. The caller fences
// all users before changing mappings or destroying the owner. Free must not
// throw. Range owns the VA and any still-attached handles (including on error).
template<class Range, void (*Free)(uint64_t)>
class KvLayer {
    static_assert(Free != nullptr);
    static constexpr uint64_t index_stride = 256;
    Range k_, v_, index_;
    int64_t capacity_ = 0, resident_ = 0, rows_ = 0;
    uint64_t stride_ = 0, device_ = 0, host_ = 0;
    bool ready_ = false;

    static int64_t pages(const Range& r, int64_t rows, uint64_t stride) {
        const uint64_t bytes = uint64_t(rows) * stride;
        return int64_t((bytes + r.granularity() - 1) / r.granularity());
    }

    // At most 2^20 rows of 512 bytes. Pages up to 2^29 bytes round each
    // plane to less than 2^30 bytes; larger pages need only one per plane.
    // The granularity bound thus protects both rounding and the three-plane sum.
    static bool valid_range(const Range& r, int64_t capacity, uint64_t stride) {
        return r.base() && r.granularity() && r.granularity() <= UINT64_MAX/3 &&
               r.chunks() == pages(r,capacity,stride);
    }

    bool trim(Range& r, int64_t end, int64_t keep) {
        while (end > keep) {
            const auto i = --end;
            if (!r.mapped(i)) continue; // release after incomplete growth
            const bool host = r.is_host_chunk(i);
            const uint64_t h = r.unmap(i);
            if (!h) return false; // still attached; never free or debit it
            (host ? host_ : device_) -= r.granularity();
            Free(h);
        }
        return true;
    }

    bool resize(Range& r, int64_t target, uint64_t stride, int64_t resident) {
        const auto lo = pages(r,rows_,stride);
        const auto hi = pages(r,target,stride);
        if (hi <= lo) return trim(r,lo,hi);

        // Round the split and the full requested byte extent independently.
        // A packed row can straddle the two kinds of physical allocation.
        const auto split = pages(r,resident,stride);
        auto no_borrow = [] { return uint64_t{0}; }; // Range creates device pages
        bool ok = (lo >= split || r.map_range(lo,std::min(hi,split),no_borrow)) &&
                  (hi <= split || r.map_range_host(std::max(lo,split),hi));
        // Even a failed commit can leave handles beyond a hole. Count the
        // actual new mappings, not mapped_prefix() or the requested size.
        for (auto i = lo; i < hi; ++i) {
            if (!r.mapped(i)) { ok = false; continue; }
            const bool host = r.is_host_chunk(i);
            (host ? host_ : device_) += r.granularity();
            if (host != (i >= split)) ok = false;
        }
        return ok;
    }

    bool change(int64_t target) {
        ready_ = false; // a partial change permits only accounting and release
        if (!resize(k_,target,stride_,resident_) || !resize(v_,target,stride_,resident_) ||
            !resize(index_,target,index_stride,capacity_)) return false;
        rows_ = target;
        ready_ = true;
        return true;
    }

    void release_va() {
        k_.release();
        v_.release();
        index_.release();
        capacity_ = 0;
    }

public:
    KvLayer() = default;
    KvLayer(const KvLayer&) = delete;
    KvLayer& operator=(const KvLayer&) = delete;

    [[nodiscard]] bool reserve(int device, int64_t capacity, uint64_t row_bytes, int64_t resident) {
        if (capacity_ || device < 0 || capacity < 1 || capacity > 1048576 ||
            (row_bytes != 272 && row_bytes != 512) || resident < 0 || resident > capacity) return false;
        const auto init = [&](Range& r, uint64_t stride) {
            return r.reserve(device,uint64_t(capacity)*stride) && valid_range(r,capacity,stride);
        };
        if (!init(k_,row_bytes) || !init(v_,row_bytes) || !init(index_,index_stride)) {
            release_va();
            return false;
        }
        capacity_ = capacity;
        resident_ = resident ? resident : capacity;
        stride_ = row_bytes;
        rows_ = 0;
        ready_ = true;
        return true;
    }

    // Physical bytes at exactly target rows, even below the current mapping.
    // The device total includes the entire index; no mappings are changed.
    struct Footprint { uint64_t device, host, index; };
    [[nodiscard]] std::optional<Footprint> footprint(int64_t target) const {
        if (!ready_ || target < 0 || target > capacity_ ||
            !valid_range(k_,capacity_,stride_) || !valid_range(v_,capacity_,stride_) ||
            !valid_range(index_,capacity_,index_stride)) return std::nullopt;

        const uint64_t index = uint64_t(pages(index_,target,index_stride)) * index_.granularity();
        Footprint f{index,0,index};
        const auto add = [&](const Range& r) {
            const auto total = pages(r,target,stride_);
            const auto device = target <= resident_ ? total : pages(r,resident_,stride_);
            f.device += uint64_t(device) * r.granularity();
            f.host += uint64_t(total - device) * r.granularity();
        };
        add(k_);
        add(v_);
        return f;
    }

    // Absolute exclusive map target, including any caller-required read margin.
    // No implicit slack, token commitment or initialization of contents.
    [[nodiscard]] bool ensure(int64_t target) {
        return ready_ && target >= 0 && target <= capacity_ && (target <= rows_ || change(target));
    }
    [[nodiscard]] bool rewind(int64_t keep) {
        return ready_ && keep >= 0 && keep <= rows_ && (keep == rows_ || change(keep));
    }
    [[nodiscard]] bool reset() { return rewind(0); }

    // Check [first, first + count) but return the original, unshifted bases.
    // Discard borrowed pointers on failure. Page padding is not extra rows.
    struct Bases { uint8_t *k, *v, *index; };
    std::optional<Bases> bases(int64_t first, int64_t count) const {
        if (!ready_ || first < 0 || first > rows_ || count < 0 || count > rows_ - first)
            return std::nullopt;
        return Bases{k_.base(),v_.base(),index_.base()};
    }
    int64_t mapped_rows() const { return ready_ ? rows_ : 0; }
    uint64_t device_bytes() const { return device_; } // includes index
    uint64_t host_bytes() const { return host_; }

    // Unlike Range's best-effort destructor, leave a failed unmap owned and
    // retryable. Never surrender a reservation while it has a live mapping.
    [[nodiscard]] bool release() {
        ready_ = false;
        if (!trim(k_,k_.chunks(),0) || !trim(v_,v_.chunks(),0) ||
            !trim(index_,index_.chunks(),0)) return false;
        release_va();
        return true;
    }
};

// One absolute mapping extent across Nano's eight DSA layers. As for KvLayer,
// the caller fences users and discards borrowed bases on failure.
template<class Range, void (*Free)(uint64_t)>
class KvBank {
    using Layer = KvLayer<Range, Free>;
    static constexpr int layer_count = 8;
    Layer layers_[layer_count];
    enum class State { empty, ready, blocked };
    State state_ = State::empty;

    bool change(int64_t target) {
        // Reject invalid extents and unrepresentable totals before touching
        // any layer. A partial grow/trim is bounded by the larger endpoint.
        if (!footprint(target)) return false;
        const bool grow = target > mapped_rows();
        state_ = State::blocked;
        for (auto& layer : layers_)
            if (!(grow ? layer.ensure(target) : layer.rewind(target))) return false;
        state_ = State::ready;
        return true;
    }

public:
    using Footprint = typename Layer::Footprint;
    using Bases = typename Layer::Bases;

    [[nodiscard]] bool reserve(int device, int64_t capacity, uint64_t row_bytes, int64_t resident) {
        if (state_ != State::empty) return false;
        state_ = State::blocked;
        for (auto& layer : layers_) {
            if (!layer.reserve(device,capacity,row_bytes,resident)) {
                (void)release(); // undo earlier reservations; no pages mapped yet
                return false;
            }
        }
        state_ = State::ready;
        return true;
    }

    [[nodiscard]] std::optional<Footprint> footprint(int64_t target) const {
        if (state_ != State::ready) return std::nullopt;
        Footprint total{};
        for (const auto& layer : layers_) {
            const auto f = layer.footprint(target);
            if (!f || f->device > UINT64_MAX - total.device || f->host > UINT64_MAX - total.host ||
                f->index > UINT64_MAX - total.index) return std::nullopt;
            total.device += f->device; // already includes this layer's index
            total.host += f->host;
            total.index += f->index;
        }
        return total;
    }

    [[nodiscard]] bool ensure(int64_t target) {
        return state_ == State::ready && target >= 0 && (target <= mapped_rows() || change(target));
    }
    [[nodiscard]] bool rewind(int64_t keep) {
        const auto rows = mapped_rows();
        return state_ == State::ready && keep >= 0 && keep <= rows && (keep == rows || change(keep));
    }

    std::optional<Bases> bases(int64_t layer, int64_t first, int64_t count) const {
        if (state_ != State::ready || layer < 0 || layer >= layer_count) return std::nullopt;
        return layers_[layer].bases(first,count);
    }
    int64_t mapped_rows() const { return state_ == State::ready ? layers_[0].mapped_rows() : 0; }

    // Count actual attachments even when a change or release was incomplete.
    uint64_t device_bytes() const {
        uint64_t total = 0;
        for (const auto& layer : layers_) total += layer.device_bytes();
        return total;
    }
    uint64_t host_bytes() const {
        uint64_t total = 0;
        for (const auto& layer : layers_) total += layer.host_bytes();
        return total;
    }

    [[nodiscard]] bool release() {
        state_ = State::blocked;
        bool ok = true;
        for (auto& layer : layers_)
            if (!layer.release()) ok = false;
        if (ok) state_ = State::empty;
        return ok;
    }
};

} // namespace strata::nemochonk::nano
