// Request-local, host-only raw suffix proposals. The target owns verification,
// publication and rollback; this index contains only processed token IDs.
#pragma once

#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>

namespace strata::nemochonk::nano {

class Lookup {
    // One tag per enabled request. Old proposals retain just the tag, not
    // the index, so reusing a request's storage cannot revive a stale ticket.
    struct RequestTag {};

public:
    struct Config {
        int vocab_size, max_ctx;
        int min_match;  // 0 disables lookup; positive matches start at three.
        bool v2;        // Required index version, not a process-wide setter.
    };
    struct Limits {
        int max_drafts, max_chunk;  // Resolved lookup/engine cap and verify rows.
        std::int64_t output_left;   // After emitting pending, including the next target token.
    };
    struct Stats {
        std::uint64_t steps = 0, drafted = 0, accepted = 0;
    };

    class Proposal {
    public:
        // Borrows this proposal, not the request's index.
        std::span<const std::int32_t> ids() const noexcept {
            return {rows_.data() + 1, static_cast<std::size_t>(count_)};
        }

    private:
        friend class Lookup;
        std::shared_ptr<const RequestTag> owner_;
        std::uint64_t ticket_ = 0;
        std::array<std::int32_t, 6> rows_{};  // pending, then up to five drafts
        int count_ = 0, source_ = 0;
    };

    explicit Lookup(Config cfg) : vocab_(cfg.vocab_size), context_(cfg.max_ctx) {
        if (vocab_ <= 0 || context_ <= 0 || context_ > (1 << 20) ||
            cfg.min_match < 0 || cfg.min_match > 32)
            throw std::invalid_argument("Nano lookup configuration");
        if (!cfg.min_match) return;

        // The shared constructor consults process defaults. V2 has no
        // per-instance setter: require the pinned version, never change it.
        if (strata::spec::SuffixDrafter::v2_default() != cfg.v2)
            throw std::invalid_argument("Nano lookup index version mismatch");
        owner_ = std::make_shared<RequestTag>();
        index_.emplace(std::max(3, cfg.min_match), 32, static_cast<std::size_t>(std::max(context_, 16384)));
        index_->set_sam_mode(false);
        index_->set_v3(false);
        index_->set_draft_copy(false);
        index_->set_consensus(0);
        index_->set_numeric(-1);
    }
    Lookup(const Lookup&) = delete;
    Lookup& operator=(const Lookup&) = delete;

    std::size_t size() const noexcept { return index_ ? index_->size() : 0; }
    Stats stats() const noexcept { return stats_; }

    // Always rebuild on reset, rewind, edit (even equal length), restore or
    // restart. Supply only processed IDs. Counts belong to the whole request.
    void rebuild(std::span<const std::int32_t> processed) {
        if (!index_) return;
        validate(0, processed);
        cancel();
        index_->reset();
        index_->append(processed.data(), processed.size());
    }

    // Prefill or target-only progress, including a step with no lookup hit.
    // Pass only the new committed suffix at its original processed position.
    void append(std::size_t start, std::span<const std::int32_t> delta) {
        if (!index_) return;
        if (active_ || start != size()) throw std::logic_error("Nano lookup append out of sequence");
        validate(start, delta);
        index_->append(delta.data(), delta.size());
    }

    // Only a nonempty proposal opens a step. Close it by commit or cancel.
    Proposal propose(std::int32_t pending, Limits limits) {
        if (!index_) return {};
        if (active_) throw std::logic_error("Nano lookup step already open");
        if (pending < 0 || pending >= vocab_ || limits.max_drafts < 0 ||
            limits.max_chunk < 1 || limits.output_left < 0)
            throw std::invalid_argument("Nano lookup pending token or limits");

        // One chunk for [pending, drafts]; as in step_mtp_impl, require
        // pos + 1 + drafts < max_ctx. Leave a bonus/replacement output.
        const auto cap = std::min<std::int64_t>({5, limits.max_drafts, limits.max_chunk - 1,
            context_ - static_cast<int>(size()) - 2, limits.output_left - 1});
        if (cap <= 0) return {};

        Proposal p;
        p.rows_[0] = pending;
        // Probe without indexing pending or advancing the committed cursor.
        // propose_after restores last_source, so retain its source for observe.
        p.count_ = index_->propose_after(&pending, 1, static_cast<int>(cap),
                                        p.rows_.data() + 1, nullptr, &p.source_);
        if (!p.count_) return {};
        if (p.count_ < 0 || p.count_ > cap || p.source_ != 1)
            throw std::logic_error("Nano lookup expected a raw suffix");
        validate(size() + 1, p.ids());
        p.owner_ = owner_;
        p.ticket_ = ++ticket_;
        active_ = true;
        return p;
    }

    // accepted is the verifier's committed prefix, excluding the next
    // pending token. Even a complete rejection processes the old pending ID.
    void commit(const Proposal& p, int accepted) {
        if (!active_ || p.owner_ != owner_ || p.ticket_ != ticket_)
            throw std::logic_error("Nano lookup stale proposal");
        if (accepted < 0 || accepted > p.count_)
            throw std::invalid_argument("Nano lookup accepted count");
        active_ = false;
        index_->append(p.rows_.data(), static_cast<std::size_t>(1 + accepted));
        index_->observe(p.count_, accepted, p.source_);
        ++stats_.steps;
        stats_.drafted += static_cast<std::uint64_t>(p.count_);
        stats_.accepted += static_cast<std::uint64_t>(accepted);
    }

    void cancel() noexcept { active_ = false; }

private:
    void validate(std::size_t start, std::span<const std::int32_t> ids) const {
        const auto limit = static_cast<std::size_t>(context_);
        if (start > limit || ids.size() > limit - start)
            throw std::invalid_argument("Nano lookup context exceeded");
        for (auto id : ids)
            if (id < 0 || id >= vocab_) throw std::invalid_argument("Nano lookup token out of range");
    }

    int vocab_, context_;
    std::optional<strata::spec::SuffixDrafter> index_;
    std::shared_ptr<const RequestTag> owner_;
    Stats stats_;
    std::uint64_t ticket_ = 0;
    bool active_ = false;
};

}  // namespace strata::nemochonk::nano
