// Cold target-only requests for the opt-in short Nano diagnostic.
#pragma once

#include "nc_nano_forward.hpp"
#include "nc_sampling.hpp"
#include "nc_tekken.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace strata::nemochonk::nano {

struct ShortResult {
    std::vector<int> tokens;
    int processed = 0;  // the final prediction is returned, not fed back
    bool eos = false;
};

// The sink borrows each committed frame only for the duration of the
// call: (start position, rows, scores or empty prefix, emitted ID or -1).
// Failure ends the request. A subsequent call always starts from reset.
template<class Backend, class Sink>
ShortResult run_short(Backend& device, const std::vector<int>& prompt, int generate,
                      Sink&& sink, const std::atomic<bool>* cancel = nullptr) {
    ShortForward request(device);
    const auto shape = request.shape();
    if (shape.scope != Scope::Logits || !shape.single || shape.context < 9 || shape.context > 2048 ||
        prompt.size() < 9 || prompt.size() > size_t(shape.context) || generate < 0 ||
        generate > shape.context - int(prompt.size()) + 1 ||
        std::any_of(prompt.begin(), prompt.end(), [](int id) { return id < 0 || id >= vocabulary; }))
        throw std::invalid_argument("unsupported short Nano request");

    const auto running = [cancel] {
        if (cancel && cancel->load(std::memory_order_relaxed))
            throw std::runtime_error("Nano request cancelled");
    };
    ShortResult result;
    result.tokens.reserve(generate);
    running();
    if (!request.reset()) throw std::runtime_error("Nano reset failed");
    const auto submit = [&](const int* ids, int rows, bool prefix) {
        running();
        const int start = request.position();
        const bool ok = prefix ? request.append_prefix(ids, rows, cancel) : request.append(ids, rows, cancel);
        running();
        if (!ok || !request.ready() || request.position() != start + rows)
            throw std::runtime_error("incomplete Nano frame");
        const auto logits = device.logits();
        if (logits.size() != size_t(prefix ? 0 : vocabulary) ||
            !std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("invalid Nano output");
        int id = -1;
        if (!prefix && generate) {
            id = nc_argmax_logits(logits.data(), vocabulary);
            result.tokens.push_back(id);
            result.eos = id == TekkenTokenizer::ID_EOS;
        }
        result.processed = request.position();
        running();
        if (!sink(start, rows, logits, id)) throw std::runtime_error("Nano consumer stopped");
        running();
    };

    // A 32..39-row remainder cannot use a full 31-row prefix: the
    // ordinary final prefill needs at least nine rows, even with T1.
    int remaining = int(prompt.size());
    while (remaining > 31) {
        const int rows = std::min(31, remaining - 9);
        submit(prompt.data() + result.processed, rows, true);
        remaining -= rows;
    }
    submit(prompt.data() + result.processed, remaining, false);
    while (!result.eos && int(result.tokens.size()) < generate)
        submit(&result.tokens.back(), 1, false);
    return result;
}

}  // namespace strata::nemochonk::nano
