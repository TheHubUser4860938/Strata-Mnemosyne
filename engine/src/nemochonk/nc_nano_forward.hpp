// One target-only submission order. Storage and numerical choices belong
// to the typed operands and the backend, not to the request loop.
#pragma once

#include "nc_nano_target.hpp"
#include <atomic>
#include <stdexcept>

namespace strata::nemochonk::nano {

constexpr int max_greedy_context = 1048576;

enum class Recurrence { Serial, Scan };
enum class Scope { FirstShared, Logits };
enum class Action {
    Expand, Shortcut, Router, Latent, Norm, GdpInput, Gdp, Dsa, Output, WriteMixer,
    Ffn, DenseUp, Activate, DenseDown, WriteDense, Shared, Experts, Normalize, Tail,
    WriteMoe, Readout, Logits, Fence
};

struct ForwardShape {
    int sm, context;
    Recurrence recurrence;
    Scope scope;
    bool single = false;  // also accept one row after a committed prefill
};

// Validate the whole sequence even when stopping at a diagnostic boundary.
// Block ordinal, sublayer ID, state index and expert slot are distinct.
inline bool ordered_blocks(const std::vector<Block>& blocks) {
    if (blocks.size() != 40) return false;
    int id = 0, gdp = 0, dsa = 0, slot = 0;
    for (const auto& b : blocks) {
        if (b.id != id) return false;
        if (target_layers[id] == 'M') {
            if (!std::holds_alternative<Gdp>(b.mixer) || b.state != gdp++) return false;
        } else if (target_layers[id] == '*') {
            if (!std::holds_alternative<Dsa>(b.mixer) || b.state != dsa++) return false;
        } else {
            return false;
        }
        ++id;
        if (target_layers[id] == '-') {
            const auto* f = std::get_if<Dense>(&b.ffn);
            if (!f || f->id != id) return false;
            ++id;
        } else if (target_layers[id] == 'E') {
            const auto* f = std::get_if<Moe>(&b.ffn);
            if (!f || f->slot != slot++) return false;
            ++id;
        } else if (!std::holds_alternative<std::monostate>(b.ffn)) {
            return false;
        }
    }
    return !target_layers[id] && gdp == 32 && dsa == 8 && slot == 28;
}

// State belongs to the backend, not to the handle which happens to be
// submitting. The backend must outlive its one borrowing handle.
class RequestSlot {
public:
    RequestSlot() = default;
    RequestSlot(const RequestSlot&) = delete;
    RequestSlot& operator=(const RequestSlot&) = delete;

protected:
    bool committed() const { return attached_ && valid_ && !busy_; }
    void require_idle() const {
        if (busy_) throw std::logic_error("Nano submission in progress");
    }
    void invalidate() {
        require_idle();
        valid_ = false;
    }

private:
    template<class> friend class ShortForward;
    bool attached_ = false, busy_ = false, valid_ = false;
};

// One synchronous owner. Only the cancellation flag may be shared. A
// partial submission invalidates recurrent and KV state until the backend
// has drained and reset it. FirstShared never publishes a full-model state.
template<class Backend>
class ShortForward {
public:
    explicit ShortForward(Backend& device) : device_(device), shape_(device.shape()), slot_(device) {
        if (slot_.attached_) throw std::logic_error("Nano request already attached");
        slot_.attached_ = true;
    }
    ~ShortForward() {
        slot_.valid_ = false;
        slot_.attached_ = false;
    }
    ShortForward(const ShortForward&) = delete;
    ShortForward& operator=(const ShortForward&) = delete;

    ForwardShape shape() const { return shape_; }
    size_t block_count() const { return device_.blocks().size(); }
    int position() const { return position_; }
    bool ready() const { return slot_.valid_ && !slot_.busy_; }

    bool reset() {
        if (slot_.busy_) return false;
        Submission guard(slot_);
        if (!supported() || !device_.reset()) return false;
        position_ = 0;
        awaiting_final_ = false;
        slot_.valid_ = true;
        return true;
    }

    bool append(const int* ids, int rows, const std::atomic<bool>* cancel = nullptr) {
        return submit(ids, rows, false, cancel);
    }

    // Commit the full trunk without projecting a token. Leave room for
    // at least one final prefill chunk before accepting a decode step.
    bool append_prefix(const int* ids, int rows, const std::atomic<bool>* cancel = nullptr) {
        return submit(ids, rows, true, cancel);
    }

private:
    bool submit(const int* ids, int rows, bool prefix, const std::atomic<bool>* cancel) {
        const auto running = [cancel] { return !cancel || !cancel->load(std::memory_order_relaxed); };
        const bool step = rows == 1 && shape_.single && position_ > 0 && !awaiting_final_ && !prefix;
        if (!ready() || !ids || (!step && rows < 9) || rows > 31 || rows > shape_.context - position_ ||
            !running()) return false;
        if (prefix && (shape_.scope != Scope::Logits || shape_.context - position_ - rows < 9))
            return false;
        for (int j = 0; j < rows; ++j)
            if (ids[j] < 0 || ids[j] >= vocabulary) return false;

        Submission guard(slot_);
        if (!supported() || !device_.begin(ids, rows, position_) || !running()) return false;
        const auto issue = [&](int i, Action op) {
            return running() && device_.issue(i, op) && running();
        };
        using A = Action;
        if (!issue(-1, A::Expand)) return false;
        const auto& blocks = device_.blocks();
        for (int i = 0; i < int(blocks.size()); ++i) {
            const auto& b = blocks[i];
            const auto op = [&](A a) { return issue(i, a); };
            // The shortcut and the mixer both consume the pre-mixer residual.
            const bool routed = std::holds_alternative<Moe>(b.ffn);
            if (routed && (!op(A::Shortcut) || !op(A::Router) || !op(A::Latent))) return false;
            if (!op(A::Norm)) return false;
            if (std::holds_alternative<Gdp>(b.mixer)) {
                if (!op(A::GdpInput) || !op(A::Gdp)) return false;
            } else if (!op(A::Dsa)) return false;
            if (!op(A::Output) || !op(A::WriteMixer)) return false;

            if (std::holds_alternative<Dense>(b.ffn)) {
                if (!op(A::Ffn) || !op(A::DenseUp) || !op(A::Activate) ||
                    !op(A::DenseDown) || !op(A::WriteDense)) return false;
            } else if (routed) {
                if (!op(A::Ffn) || !op(A::Shared)) return false;
                if (shape_.scope == Scope::FirstShared) break;
                if (!op(A::Experts) || !op(A::Normalize) || !op(A::Tail) || !op(A::WriteMoe))
                    return false;
            }
        }
        if (!prefix && shape_.scope == Scope::Logits &&
            (!issue(int(blocks.size()), A::Readout) || !issue(int(blocks.size()), A::Logits))) return false;
        if (!issue(-1, A::Fence)) return false;
        position_ += rows;
        awaiting_final_ = prefix;
        slot_.valid_ = true;
        return true;
    }

    bool supported() const {
        const auto s = device_.shape();
        // Only single-row-capable Logits requests may use a long context.
        // The backend must still accept the configured shape.
        return s.sm == 89 && s.context >= 9 && s.context <= (s.single ? max_greedy_context : 2048) &&
               (s.recurrence == Recurrence::Serial || s.recurrence == Recurrence::Scan) &&
               (s.scope == Scope::FirstShared || s.scope == Scope::Logits) &&
               s.single==shape_.single && (!s.single || s.scope==Scope::Logits) &&
               s.sm == shape_.sm && s.context == shape_.context &&
               s.recurrence == shape_.recurrence && s.scope == shape_.scope &&
               ordered_blocks(device_.blocks()) && device_.accepts();
    }

    struct Submission {
        RequestSlot& slot;
        explicit Submission(RequestSlot& s) : slot(s) {
            slot.busy_ = true;
            slot.valid_ = false;
        }
        ~Submission() { slot.busy_ = false; }
    };
    Backend& device_;
    const ForwardShape shape_;
    RequestSlot& slot_;
    int position_ = 0;
    bool awaiting_final_ = false;
};

}  // namespace strata::nemochonk::nano
