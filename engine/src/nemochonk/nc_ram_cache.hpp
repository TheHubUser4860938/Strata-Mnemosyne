#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk::ram_cache {

inline bool enabled(const char* flag, size_t budget, int slots, int64_t spill_mib, bool unsupported) {
    return flag && flag[0] == '1' && !flag[1] && budget && slots > 0 && !spill_mib && !unsupported;
}

struct Policy {
    bool requested = false;
    bool eligible = false;
};

// Resolve only omitted arguments (-1). In particular an opt-out must not
// allocate a default budget that would enable the legacy snapshot writer.
template<class Options>
inline bool resolve(Options& opts, const char* flag, bool default_on, bool unsupported,
                    Policy* policy = nullptr) {
    const char* setting = !flag && default_on ? "1" : flag;
    const bool requested = enabled(setting, 1, 1, 0, false);
    const bool supported = !unsupported && !opts.conv_cache_spill_mib;
    const bool automatic = default_on && requested && supported && opts.conv_cache_mib != 0 && opts.conv_cache_slots != 0;
    if (opts.conv_cache_mib < 0) opts.conv_cache_mib = automatic ? 512 : 0;
    if (opts.conv_cache_slots < 0) opts.conv_cache_slots = automatic ? 2 : 4;
    if (opts.conv_cache_min_tokens < 0) opts.conv_cache_min_tokens = automatic ? 16 : 1024;
    const bool eligible = supported && opts.conv_cache_mib > 0 && opts.conv_cache_slots > 0;
    if (policy) *policy = {requested, eligible};
    return requested && eligible;
}

struct CheckpointState {
    struct Layer { std::vector<uint8_t> q_conv, k_conv, v_conv, ssm; };
    std::vector<Layer> gdp;
    std::vector<uint16_t> saved_last_h;

    bool valid(size_t layers, size_t dim, size_t q, size_t k, size_t v, size_t s) const {
        if (gdp.size() != layers || saved_last_h.size() != dim) return false;
        for (const auto& layer : gdp)
            if (layer.q_conv.size() != q || layer.k_conv.size() != k ||
                layer.v_conv.size() != v || layer.ssm.size() != s) return false;
        return true;
    }
};

// Bound the rebound allocation, including the shared_ptr control block.
// This charges allocation requests, not allocator overhead or process RSS.
inline constexpr size_t kStateAllocation = 128;
template<class T> struct StateAllocator {
    using value_type = T;
    StateAllocator() = default;
    template<class U> StateAllocator(const StateAllocator<U>&) noexcept {}
    T* allocate(size_t n) {
        if (n > kStateAllocation / sizeof(T)) throw std::bad_alloc();
        return std::allocator<T>{}.allocate(n);
    }
    void deallocate(T* p, size_t n) noexcept { std::allocator<T>{}.deallocate(p, n); }
    template<class U> bool operator==(const StateAllocator<U>&) const noexcept { return true; }
    template<class U> bool operator!=(const StateAllocator<U>&) const noexcept { return false; }
};

inline std::shared_ptr<CheckpointState> make_state() {
    return std::allocate_shared<CheckpointState>(StateAllocator<CheckpointState>{});
}

// The last checkpoint is redundant only if its entire recurrent and hidden
// state matches the synchronized live image, not merely its position.
template<class State>
bool matches_live(const State& state, const uint8_t* live, size_t bytes) {
    auto same = [&](const auto& field) {
        if (field.size() > bytes / sizeof(field[0])) return false;
        const size_t n = field.size() * sizeof(field[0]);
        if (n && std::memcmp(live, field.data(), n)) return false;
        live += n;
        bytes -= n;
        return true;
    };
    for (const auto& layer : state.gdp)
        if (!same(layer.q_conv) || !same(layer.k_conv) || !same(layer.v_conv) || !same(layer.ssm)) return false;
    return same(state.saved_last_h) && !bytes;
}

// Compute the wire size before the first device read. The tracked physical
// lengths are independent of the current logical position after a rewind.
template<class Spans, class Checkpoints>
bool measure(size_t header, size_t active, size_t kv, size_t mtp,
             const Spans& spans, const Checkpoints& checkpoints, size_t& bytes, bool compact = false) {
    size_t total = header;
    auto add = [&](size_t count, size_t width = 1) {
        if (count > (SIZE_MAX - total) / width) return false;
        total += count * width;
        return true;
    };
    if (!add(active, sizeof(int)) || !add(kv, sizeof(int)) || !add(mtp, sizeof(int))) return false;
    for (const auto& span : spans)
        if (!add(span.bytes)) return false;
    if (!add(sizeof(uint32_t))) return false;
    for (const auto& cp : checkpoints) {
        if (!add(2, sizeof(int32_t)) || !add(2, sizeof(uint32_t)) ||
            !add(cp.tokens.size(), sizeof(int)) || !add(cp.mtp_tokens.size(), sizeof(int))) return false;
        if (!cp.state) return false;
        if (compact) {
            if (&cp != &checkpoints.back() && !add(sizeof(uint64_t))) return false;
            continue;
        }
        for (const auto& layer : cp.state->gdp) {
            if (!add(layer.q_conv.size()) || !add(layer.k_conv.size()) ||
                !add(layer.v_conv.size()) || !add(layer.ssm.size())) return false;
        }
        if (!add(cp.state->saved_last_h.size(), sizeof(uint16_t))) return false;
    }
    bytes = total;
    return true;
}

struct Snapshot {
    using Ref = std::shared_ptr<const CheckpointState>;
    std::vector<int> tokens;
    std::vector<uint8_t> bytes;

    // Never put addresses into the image. A ticket binds each older
    // checkpoint to this specific park, even with identical token IDs.
    bool retain(const Ref& state) {
        if (!state || count_ == refs_.size()) return false;
        static std::atomic<uint64_t> next{1};
        if (!count_) first_ = next.fetch_add(refs_.size(), std::memory_order_relaxed);
        refs_[count_++] = state;
        return true;
    }
    size_t ref_count() const { return count_; }
    uint64_t ticket(size_t i) const { return first_ + i; }
    Ref reference(size_t i, uint64_t t) const {
        return i < count_ && t == ticket(i) ? refs_[i] : nullptr;
    }
    void clear_refs() {
        while (count_) refs_[--count_].reset();
    }

    // Charge retained storage, including the prefix used to look up this entry.
    size_t charge() const {
        size_t total = sizeof(*this);
        auto add = [&](size_t count, size_t width = 1) {
            total = count > (SIZE_MAX - total) / width ? SIZE_MAX : total + count * width;
        };
        add(bytes.capacity());
        add(tokens.capacity(), sizeof(int));
        for (size_t i = 0; i < count_; ++i) {
            if (!refs_[i]) return SIZE_MAX;
            const auto& s = *refs_[i];
            add(kStateAllocation);
            add(s.gdp.capacity(), sizeof(CheckpointState::Layer));
            add(s.saved_last_h.capacity(), sizeof(uint16_t));
            for (const auto& layer : s.gdp) {
                add(layer.q_conv.capacity());
                add(layer.k_conv.capacity());
                add(layer.v_conv.capacity());
                add(layer.ssm.capacity());
            }
        }
        return total;
    }

    bool prepare(size_t n, size_t budget, std::string& err) {
        const size_t current = charge();
        const size_t meta = current - bytes.capacity();
        if (current == SIZE_MAX || n > bytes.max_size() || n < bytes.size() || meta > budget || n > budget - meta) {
            err = "snapshot larger than cache budget";
            return false;
        }
        try {
            bytes.reserve(n);
        } catch (const std::bad_alloc&) {
            err = "snapshot allocation failed";
            return false;
        } catch (const std::length_error&) {
            err = "snapshot size overflow";
            return false;
        }
        if (charge() > budget) { err = "snapshot capacity exceeds cache budget"; return false; }
        return true;
    }

private:
    std::array<Ref, 7> refs_{};
    size_t count_ = 0;
    uint64_t first_ = 0;
};

// The caller captures the outgoing state before restore, but only inserts it
// afterwards. Otherwise an A -> B -> A switch with one slot always misses.
class Ring {
public:
    Ring(size_t budget, int slots) : budget_(budget), slots_(std::max(0, slots)) {}

    size_t used() const { return used_; }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }

    bool park(Snapshot&& s) {
        const size_t n = s.charge();
        if (!slots_ || n == SIZE_MAX || n > budget_ || s.tokens.empty() || s.bytes.empty()) return false;
        while (size() >= slots_ || n > budget_ - used_) {
            used_ -= entries_.front().charge();
            entries_.pop_front();
            ++evictions_;
        }
        entries_.push_back(std::move(s));
        used_ += n;
        return true;
    }

    template<class Restore>
    size_t restore(const std::vector<int>& ids, Restore&& load) {
        std::vector<size_t> matches;
        for (size_t i = size(); i-- > 0;) {
            const auto& t = entries_[i].tokens;
            if (t.size() <= ids.size() && std::equal(t.begin(), t.end(), ids.begin()))
                matches.push_back(i);
        }
        std::sort(matches.begin(), matches.end(), [&](size_t i, size_t j) {
            const size_t a = entries_[i].tokens.size(), b = entries_[j].tokens.size();
            return a != b ? a > b : i > j;
        });
        for (size_t i : matches) {
            const auto& entry = entries_[i];
            if (!load(entry)) continue; // keep rejected candidates available for retry
            const size_t n = entry.tokens.size();
            used_ -= entry.charge();
            entries_.erase(entries_.begin() + i);
            return n;
        }
        return 0;
    }

private:
    std::deque<Snapshot> entries_;
    size_t budget_, slots_;
    size_t used_ = 0, evictions_ = 0;
};

}  // namespace strata::nemochonk::ram_cache
