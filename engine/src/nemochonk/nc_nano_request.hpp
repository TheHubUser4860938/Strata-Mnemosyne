// Cold target-only requests shared by the Nano server and short diagnostic.
#pragma once

#include "nc_nano_forward.hpp"
#include "nc_sampling.hpp"
#include "nc_tekken.hpp"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <locale>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::nemochonk::nano {

struct GreedyRequest {
    std::vector<int> prompt;
    int generate = 0;
};

// One text-only serve line, without CRLF. Never clamp a request or
// silently ignore a field that could change the generation mode.
inline GreedyRequest parse_greedy(const std::string& line, int context) {
    using View = std::string_view;
    if (context < 9 || context > max_greedy_context) throw std::invalid_argument("invalid_context");
    // Match serve_input: six digits and a separator per ID, plus header space.
    const size_t line_limit = std::max(size_t(16 * 1024), 7 * size_t(context) + 2048);
    if (line.size() > line_limit || line.compare(0, 4, "GEN ") != 0)
        throw std::invalid_argument("invalid_command");
    View rest(line);
    rest.remove_prefix(4);
    const auto take = [&](size_t space) {
        const auto word = rest.substr(0, space);
        rest.remove_prefix(space + 1);
        return word;
    };
    const auto number = [](View s, auto& out) {
        // Nonnegative decimal only, including for floats (no signs, NaN or Inf).
        if (s.empty() || (s.front() != '.' && (s.front() < '0' || s.front() > '9'))) return false;
        const auto end = s.data() + s.size();
        const auto parsed = std::from_chars(s.data(), end, out);
        return parsed.ec == std::errc{} && parsed.ptr == end;
    };
    GreedyRequest request;
    auto space = rest.find(' ');
    if (space == View::npos) throw std::invalid_argument("invalid_prompt");
    if (!number(take(space), request.generate)) throw std::invalid_argument("invalid_max_new");

    bool temp = false, top_p = false, min_p = false, top_k = false, seed = false, prefill = false;
    const auto once = [](bool& seen) {
        if (seen) throw std::invalid_argument("duplicate_option");
        seen = true;
    };
    while ((space = rest.find(' ')) != View::npos) {
        const auto field = take(space);
        const auto eq = field.find('=');
        if (eq == View::npos) throw std::invalid_argument("invalid_prompt");
        const auto key = field.substr(0, eq);
        const auto value = field.substr(eq + 1);
        if (key == "temperature" || key == "temp") {
            once(temp);
            float t;
            // Require a zero significand even if a tiny value flushes to zero.
            if (!number(value, t) || value.find_first_of("123456789") < value.find_first_of("eE"))
                throw std::invalid_argument("invalid_temperature");
        } else if (key == "top_p" || key == "min_p") {
            once(key == "top_p" ? top_p : min_p);
            float p;
            if (!number(value, p) || p > 1.f) throw std::invalid_argument("invalid_option");
        } else if (key == "top_k") {
            once(top_k);
            int k;
            if (!number(value, k)) throw std::invalid_argument("invalid_option");
        } else if (key == "seed") {
            once(seed);
            std::uint64_t n;
            if (!number(value, n)) throw std::invalid_argument("invalid_option");
        } else if (key == "prefill") {
            once(prefill);
            if (value != "1" || request.generate != 0) throw std::invalid_argument("invalid_option");
        } else {
            throw std::invalid_argument("unsupported_option");
        }
    }
    for (;;) {
        const auto comma = rest.find(',');
        int id;
        if (!number(rest.substr(0, comma), id) || id >= vocabulary)
            throw std::invalid_argument("invalid_prompt");
        if (request.prompt.size() == size_t(context)) throw std::invalid_argument("prompt_exceeds_ctx");
        request.prompt.push_back(id);
        if (comma == View::npos) break;
        rest.remove_prefix(comma + 1);
    }
    if (request.prompt.size() < 9) throw std::invalid_argument("invalid_prompt");
    // run_short returns the last prediction without consuming another row.
    if (request.generate > context - int(request.prompt.size()) + 1)
        throw std::invalid_argument("output_exceeds_ctx");
    return request;
}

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
    if (shape.scope != Scope::Logits || !shape.single ||
        shape.context < 9 || shape.context > max_greedy_context ||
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

// INFO describes execution blocks, not the reader's storage IDs.
template<class Backend>
void serve_ready(Backend& device, bool split, std::pair<int,int> pool, uint64_t arena_bytes,
                 std::ostream& out) {
    const ShortForward request(device);
    const auto [resident, scratch] = pool;
    out << "INFO engine=strata-nano-shared-0 arch=nemochonk backend=cuda gpus=1 blocks="
        << request.block_count() << " vocab=" << vocabulary << " chunk=31 vram_experts="
        << resident << '/' << 28 * experts << " expert_slots=" << resident << " experts="
        << 28 * experts << " scratch_slots=" << scratch << " arena_bytes=" << arena_bytes
        << " placement=" << (split ? "split" : "paged")
        << " mtp=0 images=0 prefix_cache=0 conversation_cache_mib=0\n"
        << "READY " << request.shape().context << " stop\n" << std::flush;
}

template<class Backend>
void serve_greedy(Backend& device, const std::string& line, const std::atomic<bool>& stop,
                  std::ostream& out) {
    std::ostringstream frame;
    frame.imbue(std::locale::classic());
    frame << std::fixed << std::setprecision(2);
    const auto send = [&](const auto&... fields) {
        (frame << ... << fields) << '\n';
        const auto bytes = frame.view();
        if (!frame || !out.write(bytes.data(), std::streamsize(bytes.size())).flush())
            throw std::ios_base::failure("Nano response write failed");
        frame.str("");
    };

    // Borrow only to read the configured limit; run_short owns execution.
    const int context = ShortForward(device).shape().context;
    GreedyRequest request;
    try {
        request = parse_greedy(line, context);
    } catch (const std::invalid_argument& e) {
        send("ERR ", e.what());
        return;
    }

    // ShortForward returns false both on interruption and on leaf failure.
    // Finish and validate each in-flight frame before honoring STOP, so a
    // concurrent backend failure can never become a successful cancellation.
    struct Stopped {};
    const auto poll = [&] {
        if (stop.load(std::memory_order_relaxed)) throw Stopped{};
    };
    using Clock = std::chrono::steady_clock;
    const auto [hits0, lookups0] = device.expert_counts();
    const auto begin = Clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    };
    const int total = int(request.prompt.size());
    int emitted = 0;
    double pp_ms = 0;
    auto previous_hits = hits0, previous_lookups = lookups0;
    const auto stream = [&](int start, int rows, const auto&, int id) {
        // A grouped launch can cover several routes. Count contributions,
        // not launches, and never publish a token from an incomplete frame.
        const auto [hits, lookups] = device.expert_counts();
        const auto work = std::uint64_t(rows) * 28 * routes;
        if (lookups < previous_lookups || lookups - previous_lookups != work ||
            hits < previous_hits || hits - previous_hits > work)
            throw std::runtime_error("invalid Nano expert counts");
        previous_hits = hits;
        previous_lookups = lookups;
        if (start < total) {
            const int done = start + rows;
            pp_ms = elapsed();
            send("PP ", done, ' ', total, ' ', pp_ms, ' ', pp_ms > 0 ? done * 1000.0 / pp_ms : 0.0);
        }
        poll();
        if (id >= 0) {
            send("T ", id);
            ++emitted;
            if (emitted < request.generate && id != TekkenTokenizer::ID_EOS) poll();
        }
        return true;
    };
    const char* finish;
    try {
        poll();
        const auto result = run_short(device, request.prompt, request.generate, stream);
        finish = result.eos ? "stop" : "length";
    } catch (const Stopped&) {
        finish = "stopped";
    }
    const double tg_ms = emitted ? elapsed() - pp_ms : 0.0;
    send("DONE ", emitted, ' ', total, ' ', pp_ms, ' ', tg_ms, ' ', finish,
         " 0 0 0 ", previous_hits - hits0, ' ', previous_lookups - lookups0);
}

}  // namespace strata::nemochonk::nano
