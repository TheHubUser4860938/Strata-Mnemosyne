// DFlash2 input for one contiguous Nano sequence. Borrow the packed buffer;
// the caller owns stream ordering, storage lifetimes, verification and the ring.
#pragma once

#include "nc_nano_forward.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

namespace strata::nemochonk::nano {

// BF16 is the backend's normalized activation type (opaque bits on the host).
// No device pointer is dereferenced here. A rejection or throwing callback
// invalidates this schedule: drain and rebind to known-good state, never retry
// a possibly partial ingest. Successful callbacks mean submission, not a fence.
template<class BF16>
class DfTaps {
    static_assert(sizeof(BF16) == 2 && hidden == 3072);
    // Execution ordinals of the NEXT mixer inputs, then the final output norm.
    static constexpr int sites[] = {1, 11, 20, 30, 40};
    static constexpr int idle = -1, failed = -2;

public:
    enum class Mode { Ordinary, Verify };
    struct Matrix {
        const BF16* data;
        int rows, cols;
        std::size_t pitch, bytes; // row stride and accessible extent, both in bytes
    };
    static constexpr std::size_t width = hidden * sizeof(BF16);
    static constexpr std::size_t packed_pitch = 5 * width;

    DfTaps(BF16* packed, std::size_t capacity_bytes, int context, int kv_len)
        : packed_(packed), capacity_(capacity_bytes), context_(context), pos_(kv_len) {}
    DfTaps(const DfTaps&) = delete;
    DfTaps& operator=(const DfTaps&) = delete;

    // Bound the entire forward tile, not just the prefix that might survive.
    [[nodiscard]] bool begin(int pos, int rows, Mode mode) {
        if (std::exchange(next_, failed) != idle || pos < 0 || pos != pos_ ||
            rows < 1 || rows > 31 || context_ < 1 || context_ > (1 << 20) || pos > context_ - rows ||
            (mode != Mode::Ordinary && mode != Mode::Verify) ||
            (mode == Mode::Verify && (!pos || rows > 6)) || // anchor + up to five proposals
            !storage(packed_, capacity_) || capacity_ < rows * packed_pitch) return false;
        rows_ = rows;
        mode_ = mode;
        last_ = -1;
        next_ = 0;
        return true;
    }

    // After Norm (norm_) or Readout (final_), before the operand is reused.
    // Non-tap Norms may be omitted. Copy on the producer stream, returning
    // true on success (e.g. cudaMemcpy2DAsync(...) == cudaSuccess).
    template<class Copy2D>
    [[nodiscard]] bool capture(int ordinal, Action op, int pos, Matrix src, Copy2D&& copy) {
        int slot = std::exchange(next_, failed);
        if (slot < 0 || slot >= 5 || pos != pos_ || ordinal <= last_ || ordinal > sites[slot] ||
            op != (ordinal == 40 ? Action::Readout : Action::Norm)) return false;
        if (ordinal == sites[slot]) {
            if (!valid(src)) return false;
            auto ok = copy(packed_ + slot * hidden, packed_pitch, src.data, src.pitch,
                           width, std::size_t(rows_));
            static_assert(std::is_same_v<decltype(ok), bool>, "copy must return bool, not a status code");
            if (!ok) return false;
            ++slot;
        }
        last_ = ordinal;
        next_ = slot;
        return true;
    }

    // Recheck the draft cursor against the saved absolute start. target_end
    // is the processed position AFTER any rollback, not the emitted length.
    // Ordinary: nullopt, all rows. Verify: accepted drafts plus the anchor;
    // the rejected suffix and pending output never enter the ring.
    template<class Ingest>
    [[nodiscard]] bool commit(int kv_len, int target_end, std::optional<int> accepted, Ingest&& ingest) {
        if (std::exchange(next_, failed) != 5 || kv_len != pos_ ||
            accepted.has_value() != (mode_ == Mode::Verify) ||
            (accepted && (*accepted < 0 || *accepted >= rows_))) return false;
        const int n = accepted ? *accepted + 1 : rows_;
        if (target_end != pos_ + n) return false;
        auto ok = ingest(n, pos_, static_cast<const BF16*>(packed_));
        static_assert(std::is_same_v<decltype(ok), bool>, "ingest must return bool, not a status code");
        if (!ok) return false;
        pos_ = target_end;
        next_ = idle;
        return true;
    }

private:
    static bool storage(const BF16* p, std::size_t bytes) {
        const auto start = reinterpret_cast<std::uintptr_t>(p);
        return p && start % sizeof(BF16) == 0 && bytes <= UINTPTR_MAX - start;
    }

    bool valid(Matrix src) const {
        if (src.rows != rows_ || src.cols != hidden || !storage(src.data, src.bytes) ||
            src.pitch < width || src.pitch % sizeof(BF16) || src.bytes < width ||
            std::size_t(rows_ - 1) > (src.bytes - width) / src.pitch) return false;
        // The full packed tile is live, including columns captured earlier.
        const auto a = reinterpret_cast<std::uintptr_t>(src.data);
        const auto b = reinterpret_cast<std::uintptr_t>(packed_);
        return a + (rows_ - 1) * src.pitch + width <= b || b + rows_ * packed_pitch <= a;
    }

    BF16* packed_;
    std::size_t capacity_;
    int context_, pos_;
    int rows_ = 0, last_ = -1, next_ = idle;
    Mode mode_ = Mode::Ordinary;
};

} // namespace strata::nemochonk::nano
