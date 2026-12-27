// Built-in Nano MTP only. The target owns its T1 forwards, verification,
// any target rollback and publication. Never run ordinary catch-up on verify.
#pragma once

#include "nc_nano_catchup.hpp"
#include "nc_nano_verify.hpp"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace strata::nemochonk::nano {

// One synchronous owner. Borrow the live MTP next-write cursor, two dedicated
// full-width rows and the same backend through reset/destruction. BF16 data
// is opaque. Only the cancellation flag may be shared with another thread.
// Ops::target_position() reads the live processed length (-1 if invalid).
// Mutating callbacks return bool success, never a raw device status. drain()
// fences all submitted work; rewind(n) synchronously sets the MTP cursor.
template<class BF16, class Ops>
class MtpState {
    static_assert(sizeof(BF16) == 2);
    using Row = std::span<const BF16>;
    enum class Phase { Idle, Calling, Proposed, Failed };

    // A callback may have written even on false or throw. Don't publish or
    // retry partial state, including a partially overwritten saved row.
    struct Call {
        Phase& phase;
        explicit Call(Phase& state) : phase(state) { phase = Phase::Calling; }
        ~Call() { if (phase == Phase::Calling) phase = Phase::Failed; }
    };

public:
    struct Proposal {
        VerifyWindow window;
        int pending;
        std::vector<int> ids;
    };
    // Identity, not ID equality: an identical retry after discard/reset is
    // still a different transaction. Tickets don't borrow backend storage.
    using Ticket = std::shared_ptr<const Proposal>;

    MtpState(int context, int capacity, int& cursor, std::span<BF16> saved,
             std::span<BF16> scratch, Ops& ops)
        : context_(context), capacity_(capacity), cursor_(cursor), saved_(saved),
          scratch_(scratch), ops_(ops), prefill_(context, capacity, cursor, saved) {
        if (context > 1048576 || !row(saved) || !row(scratch) || overlaps(saved, scratch))
            throw std::invalid_argument("invalid Nano MTP storage");
    }
    MtpState(const MtpState&) = delete;
    MtpState& operator=(const MtpState&) = delete;

    bool ready() const { return phase_ == Phase::Idle && at(position_, std::max(0, position_ - 1)); }
    bool failed() const { return phase_ == Phase::Failed; }
    int position() const { return ready() ? position_ : -1; }

    // Feed complete prompt chunks with DraftCatchup::Boundary::Pair. The
    // callback borrows the catch-up owner only here, before speculative decode.
    template<class Fill>
    [[nodiscard]] bool prefill(Fill&& fill) {
        if (phase_ != Phase::Idle || next_ != -1 || prefill_.position() != position_) return false;
        Call call(phase_);
        if (!fill(prefill_) || !ops_.drain()) return false;
        const int end = prefill_.position();
        if (end <= position_ || !at(end, end - 1)) return false;
        position_ = end;
        phase_ = Phase::Idle;
        return true;
    }

    // Depth is already policy-resolved. Reserve even the all-accepted tail.
    // write(id, previous, from_draft, out, prediction) advances the live
    // cursor by one and records from_draft in on_mtp_write. For prediction
    // it returns a host argmax and normalized out; previous may equal out.
    [[nodiscard]] Ticket propose(VerifyWindow w, int pending, int depth,
                                 const std::atomic<bool>* cancel = nullptr) {
        const auto stopped = [&] { return cancel && cancel->load(std::memory_order_relaxed); };
        if (phase_ != Phase::Idle || position_ == 0 || w.position != position_ ||
            w.context != context_ || depth < 1 || depth > 5 || depth + 1 > w.max_chunk ||
            depth + 1 > context_ - position_ || position_ + depth > capacity_ || w.output_left < 1 ||
            !token(pending) || pending == TekkenTokenizer::ID_EOS ||
            (next_ != -1 && pending != next_) || stopped()) return {};

        Call call(phase_);
        const int base = position_ - 1;
        if (!at(position_, base)) return {};
        auto p = std::make_shared<Proposal>();
        p->window = w;
        p->pending = pending;
        p->ids.reserve(depth);
        int id = pending;
        for (int i = 0; i < depth; ++i) {
            int prediction = -1;
            if (!ops_.write(id, Row(i ? scratch_ : saved_), i != 0, scratch_, &prediction) ||
                !at(position_, base + i + 1) || !token(prediction)) return {};
            if (stopped()) {
                if (trim(position_, base + i + 1, base)) phase_ = Phase::Idle;
                return {};
            }
            // A draft EOS alone is not a target stop.
            p->ids.push_back(prediction);
            id = prediction;
        }
        active_ = p;
        phase_ = Phase::Proposed;
        return p;
    }

    // Supply verify_greedy's decision for this ticket, after the target has
    // retained precisely [old pending, accepted IDs]. Sequential verification
    // can stop at that prefix (rollback_row == -1); don't fabricate suffix
    // logits. verified(i) borrows normalized target row i through save/drain.
    [[nodiscard]] bool commit(const Ticket& p, const GreedyCommit& c) {
        if (phase_ != Phase::Proposed || p != active_) return false;
        Call call(phase_);
        const int k = int(p->ids.size()), a = c.accepted;
        const int staged = position_ - 1 + k;
        if (a < 0 || a > k || a >= p->window.output_left || c.advance != a + 1 ||
            c.position != position_ + a + 1 || !token(c.pending) ||
            (c.rollback_row != -1 && (a == k || c.rollback_row != a)) ||
            c.accepted_ids.size() != std::size_t(a) ||
            !std::equal(c.accepted_ids.begin(), c.accepted_ids.end(), p->ids.begin()) ||
            std::find(c.accepted_ids.begin(), c.accepted_ids.end(), TekkenTokenizer::ID_EOS)
                != c.accepted_ids.end() || !at(c.position, staged)) return false;

        const int end = c.position, keep = end - 1, next = c.pending;
        const Row last = ops_.verified(a);
        if (!valid_source(last)) return false;
        if (a == k) {
            // The last draft was predicted, not fed. Only this missing pair
            // takes its predecessor from verification. No new prediction.
            const Row previous = ops_.verified(a - 1);
            if (!valid_source(previous) || overlaps(previous, last) || !at(end, staged) ||
                !ops_.write(active_->ids.back(), previous, false, scratch_, nullptr)) return false;
        } else if (keep < staged && !trim(end, staged, keep)) {
            return false;
        }
        // Retained draft-hidden KV and its provenance stay untouched.
        if (!at(end, keep) || !ops_.save(saved_, last) || !ops_.drain() || !at(end, keep))
            return false;
        position_ = end;
        next_ = next;
        active_.reset();
        phase_ = Phase::Idle;
        return true;
    }

    // Cancel an uncommitted step only with the target back at its original
    // prefix. A consumer STOP after some matches is a commit, not a discard.
    [[nodiscard]] bool discard(const Ticket& p) {
        if (phase_ != Phase::Proposed || p != active_) return false;
        Call call(phase_);
        const int base = position_ - 1;
        if (!trim(position_, base + int(p->ids.size()), base)) return false;
        active_.reset();
        phase_ = Phase::Idle;
        return true;
    }

    // Reset the target separately first. Drain before reusing MTP storage;
    // rewind(0) must invalidate all live draft state, even after a failed leaf.
    [[nodiscard]] bool reset() {
        if (phase_ == Phase::Calling) return false;
        Call call(phase_);
        active_.reset();
        if (!ops_.drain() || ops_.target_position() != 0 || !ops_.rewind(0) ||
            !at(0, 0) || !prefill_.reset()) return false;
        position_ = 0;
        next_ = -1;
        phase_ = Phase::Idle;
        return true;
    }

private:
    static bool token(int id) { return id >= 0 && id < vocabulary; }
    static bool row(Row r) { return r.data() && r.size() == hidden; }
    static bool overlaps(Row x, Row y) {
        const std::less<const BF16*> before{};
        return before(x.data(), y.data() + y.size()) && before(y.data(), x.data() + x.size());
    }
    bool valid_source(Row r) const {
        return row(r) && !overlaps(r, saved_) && !overlaps(r, scratch_);
    }
    bool at(int target, int draft) const {
        return ops_.target_position() == target && cursor_ == draft;
    }
    bool trim(int target, int from, int to) {
        return at(target, from) && ops_.drain() && at(target, from) &&
               ops_.rewind(to) && at(target, to);
    }

    const int context_, capacity_;
    const int& cursor_;
    const std::span<BF16> saved_, scratch_;
    Ops& ops_;
    DraftCatchup<BF16> prefill_;
    Phase phase_ = Phase::Idle;
    int position_ = 0, next_ = -1;
    Ticket active_;
};

} // namespace strata::nemochonk::nano
