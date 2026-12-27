// Ordered target readout -> draft KV catch-up. No proposal or verification.
#pragma once

#include "nc_engine.hpp"      // nc_draft_prefill_batches
#include "nc_nano_block.hpp"  // Nano vocabulary
#include <algorithm>
#include <cstddef>
#include <functional>
#include <span>
#include <stdexcept>

namespace strata::nemochonk::nano {

// One owner per sequence and head. Borrow the head's live next-write
// position and one dedicated, full-width hidden row for this object's
// lifetime. Keep that row intact across trunk scratch reuse and verification.
template<class T>
class DraftCatchup {
public:
    enum class Boundary { Pair, Dmtp5Committed };

    DraftCatchup(int context, int draft_capacity, int& draft_position, std::span<T> saved)
        : context_(context), capacity_(draft_capacity), observed_(draft_position), saved_(saved) {
        if (context <= 0 || draft_capacity <= 0 || !saved.data() || saved.empty())
            throw std::invalid_argument("invalid Nano draft catch-up storage");
    }
    DraftCatchup(const DraftCatchup&) = delete;
    DraftCatchup& operator=(const DraftCatchup&) = delete;

    bool ready() const { return phase_ == Phase::Idle && observed_ == std::max(0, position_ - 1); }
    bool failed() const { return phase_ == Phase::Failed; }
    int position() const { return ready() ? position_ : -1; }

    // The owner must first drain and reset the actual caches. A failed
    // batch may have written even if the observed cursor did not advance.
    bool reset() {
        if (phase_ == Phase::Calling || observed_ != 0) return false;
        ids_ = {};
        position_ = 0;
        phase_ = Phase::Idle;
        return true;
    }

    // Borrow immutable IDs through the final slice. The caller supplies the
    // processed count, e.g. last_token + accepted inputs, NOT the number
    // of emitted tokens. Neither inspect nor pair a suffix beyond that count.
    bool begin(int pos, std::span<const int> ids, int committed, Boundary boundary = Boundary::Pair) {
        if (phase_ != Phase::Idle || pos != position_ || !ids.data() || committed <= 0 ||
            std::size_t(committed) > ids.size() || committed > context_ - pos ||
            pos + committed - 1 > capacity_) return false;

        // DMTP-5 pass 1 can own exactly the first pair. Require both the
        // caller's explicit confirmation and the matching committed cursor.
        if (boundary != Boundary::Pair && (boundary != Boundary::Dmtp5Committed || !pos)) return false;
        const bool pair = pos > 0 && boundary == Boundary::Pair;
        if (observed_ != pos - int(pair)) return false;
        const auto prefix = ids.first(committed);
        for (int id : prefix)
            if (id < 0 || id >= vocabulary) return false;

        ids_ = prefix;
        previous_ = pair ? saved_.data() : nullptr;
        cursor_ = observed_;
        start_ = 0;
        phase_ = Phase::Slicing;
        return true;
    }

    // pos is the chunk base, start the slice offset. Supply exactly rows
    // contiguous committed rows. batch(ids, previous, count) advances the
    // live cursor by count; save(dst, src) copies one row. Both must return
    // true and order their reads before tile reuse. Hidden data is opaque.
    template<class Batch, class Save>
    bool slice(int pos, int start, int rows, std::span<const T> tile, Batch&& batch, Save&& save) {
        const int count = int(ids_.size());
        const auto width = saved_.size();
        if (phase_ != Phase::Slicing || pos != position_ || start != start_ ||
            observed_ != cursor_ || rows <= 0 || rows > count - start || !tile.data() ||
            tile.size() % width || tile.size() / width != std::size_t(rows)) return false;
        const std::less<const T*> before{};
        if (before(tile.data(), saved_.data() + width) &&
            before(saved_.data(), tile.data() + tile.size())) return false;

        // Block reentry. On false, short write or exception the head may
        // have changed; never publish or retry the partially written chunk.
        phase_ = Phase::Calling;
        struct Guard {
            Phase& phase;
            ~Guard() { if (phase == Phase::Calling) phase = Phase::Failed; }
        } guard{phase_};
        bool ok = true;
        nc_draft_prefill_batches(ids_.data(), count, start, rows, tile.data(), previous_,
            [&](const int* tokens, const T* prev, int n) {
                if (!ok) return;
                cursor_ += n;
                ok = batch(tokens, prev, n) && observed_ == cursor_;
            });
        if (!ok) return false;
        start_ += rows;
        if (start_ == count) {
            if (cursor_ != pos + count - 1 || !save(saved_, tile.last(width)) || observed_ != cursor_)
                return false;
            position_ += count;
            ids_ = {};
            phase_ = Phase::Idle;
        } else {
            phase_ = Phase::Slicing;
        }
        return true;
    }

private:
    enum class Phase { Idle, Slicing, Calling, Failed };
    const int context_, capacity_;
    const int& observed_;
    const std::span<T> saved_;
    Phase phase_ = Phase::Idle;
    std::span<const int> ids_;
    const T* previous_ = nullptr;
    int position_ = 0, cursor_ = 0, start_ = 0;
};

}  // namespace strata::nemochonk::nano
