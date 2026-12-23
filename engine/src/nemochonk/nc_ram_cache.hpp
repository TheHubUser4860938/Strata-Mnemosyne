#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk::ram_cache {

inline bool enabled(const char* flag, size_t budget, int slots, int64_t spill_mib, bool unsupported) {
    return flag && flag[0] == '1' && !flag[1] && budget && slots > 0 && !spill_mib && !unsupported;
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
        if (compact && &cp == &checkpoints.back()) continue;
        for (const auto& layer : cp.gdp) {
            if (!add(layer.q_conv.size()) || !add(layer.k_conv.size()) ||
                !add(layer.v_conv.size()) || !add(layer.ssm.size())) return false;
        }
        if (!add(cp.saved_last_h.size(), sizeof(uint16_t))) return false;
    }
    bytes = total;
    return true;
}

struct Snapshot {
    std::vector<int> tokens;
    std::vector<uint8_t> bytes;

    // Charge retained storage, including the prefix used to look up this entry.
    size_t charge() const {
        const size_t n = bytes.capacity();
        if (n > SIZE_MAX - sizeof(*this) ||
            tokens.capacity() > (SIZE_MAX - n - sizeof(*this)) / sizeof(int)) return SIZE_MAX;
        return sizeof(*this) + n + tokens.capacity() * sizeof(int);
    }

    bool prepare(size_t n, size_t budget, std::string& err) {
        const size_t meta = charge() - bytes.capacity();
        if (n > bytes.max_size() || n < bytes.size() || meta > budget || n > budget - meta) {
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
