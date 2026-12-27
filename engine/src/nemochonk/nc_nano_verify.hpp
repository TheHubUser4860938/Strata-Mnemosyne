// Host decision for one greedy Nano verify batch. No state or output writes.
#pragma once

#include "nc_nano_block.hpp"
#include "nc_sampling.hpp"
#include "nc_tekken.hpp"
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::nemochonk::nano {

struct VerifyWindow {
    int position;     // Processed length before the already emitted pending input.
    int context;
    int max_chunk;    // Resolved capacity of one verify pass.
    int output_left;  // Output cap minus emitted count, including room for the next pending ID.
};

struct GreedyCommit {
    int accepted;
    int advance;       // Process the old pending input and the accepted drafts.
    int position;      // Absolute length to retain in KV and active tokens.
    int rollback_row;  // Zero-based GDP/last-hidden row to restore; -1 keeps the whole batch.
    int pending;       // Replacement, refused match or bonus; not processed.
    std::vector<int> accepted_ids;
};

// argmax has one prediction per input in [pending, drafts...]. Both vectors
// stay immutable throughout. admit is a pure decision on eligible matches:
// false leaves this ID pending; an exception propagates without a commit.
[[nodiscard]] inline GreedyCommit verify_greedy(VerifyWindow w, int pending,
                                                const std::vector<int>& drafts,
                                                const std::vector<int>& argmax,
                                                const NcDraftConsumer& admit = {}) {
    if (drafts.size() > 5 || argmax.size() != drafts.size() + 1)
        throw std::invalid_argument("invalid Nano verify rows");
    // Even a rejected suffix occupied context and the same GDP history.
    const int rows = int(argmax.size());
    if (w.position < 0 || w.context < 1 || w.context > 1048576 ||
        rows > w.context - w.position || rows > w.max_chunk || w.output_left < 1)
        throw std::invalid_argument("invalid Nano verify window");
    const auto valid = [](int id) { return id >= 0 && id < vocabulary; };
    if (!valid(pending) || pending == TekkenTokenizer::ID_EOS ||
        !std::all_of(drafts.begin(), drafts.end(), valid) ||
        !std::all_of(argmax.begin(), argmax.end(), valid))
        throw std::invalid_argument("invalid Nano verify token");

    std::vector<int> tokens;
    tokens.reserve(argmax.size());
    const auto consume = [&](int id) {
        // The native verifier has already appended this match. Leave the
        // last output slot to the caller, exactly as in the serve loop.
        return id != TekkenTokenizer::ID_EOS && tokens.size() < std::size_t(w.output_left) &&
               (!admit || admit(id));
    };
    const int accepted = nc_spec_verify_greedy(drafts, argmax, tokens, consume);
    const int next = tokens.back();
    tokens.pop_back();
    const int advance = 1 + accepted;
    return {accepted, advance, w.position + advance, advance < rows ? accepted : -1,
            next, std::move(tokens)};
}

}  // namespace strata::nemochonk::nano
