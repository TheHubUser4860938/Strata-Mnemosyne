// Host only. Compare each speculative step with ordinary one-token forwards.
#include "nc_nano_verify.hpp"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using strata::nemochonk::nano::VerifyWindow;
using strata::nemochonk::nano::verify_greedy;

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)

using Ids = std::vector<int>;
constexpr int eos = 2, vocab = 262144, context = 1048576;

// reject == depth means all drafts match; stop == depth targets the bonus,
// which must never reach the admission predicate. eos_at may be past the end.
void compare(int depth, int reject, int stop, int eos_at, int left) {
    const int first = 31;
    Ids truth{0, vocab - 1, 44, 15, 87, 19};
    truth.resize(depth + 1);
    if (eos_at <= depth) truth[eos_at] = eos;

    // Replay only the target stream up to the injected boundary. Each step
    // processes the *previous* prediction, never its own output.
    Ids processed;
    int next = first;
    for (int i = 0; i < std::min({reject + 1, stop + 1, left}); ++i) {
        processed.push_back(next);
        next = truth[i];
        if (next == eos) break;
    }

    Ids drafts(truth.begin(), truth.end() - 1), argmax = truth;
    if (reject < depth) {
        drafts[reject] = 73;  // Never the target, including when EOS replaces it.
        // Predictions after this input are from a different prefix.
        std::fill(argmax.begin() + reject + 1, argmax.end(), 99);
    }
    const VerifyWindow w{context - depth - 1, context, depth + 1, left};
    Ids offers;
    const auto result = verify_greedy(w, first, drafts, argmax, [&](int id) {
        offers.push_back(id);  // Observe calls, not output.
        return id != truth[stop];
    });
    const int calls = std::min({reject, stop + 1, eos_at, left - 1});
    CHECK(offers == Ids(truth.begin(), truth.begin() + calls));
    CHECK(result.accepted == int(processed.size()) - 1);
    CHECK(result.accepted_ids == Ids(processed.begin() + 1, processed.end()));
    CHECK(result.pending == next);
    CHECK(result.advance == int(processed.size()));
    CHECK(result.position == w.position + int(processed.size()));

    // Apply the returned GDP history row to the actual speculative inputs.
    Ids retained{first};
    retained.insert(retained.end(), drafts.begin(), drafts.end());
    if (result.rollback_row != -1) {
        CHECK(result.rollback_row >= 0 && result.rollback_row < depth);
        retained.resize(result.rollback_row + 1);
    }
    CHECK(retained == processed);
}

void invalid(VerifyWindow w, int pending, const Ids& drafts, const Ids& argmax) {
    try {
        (void)verify_greedy(w, pending, drafts, argmax, [](int) {
            CHECK(false);  // Validate even unused suffix rows before admission.
            return false;
        });
        CHECK(false);
    } catch (const std::invalid_argument&) {}
}

void check_invalid() {
    const VerifyWindow w{4, 12, 8, 8};
    const Ids drafts{7, 8, 9}, argmax{7, 8, 9, 10};
    const VerifyWindow bad[] = {
        {-1, 12, 8, 8}, {INT_MAX, 12, 8, 8}, {4, 7, 8, 8}, {4, context + 1, 8, 8},
        {4, INT_MIN, 8, 8}, {4, 12, 3, 8}, {4, 12, 0, 8}, {4, 12, 8, 0}, {4, 12, 8, -1}
    };
    for (auto window : bad) invalid(window, 6, drafts, argmax);
    invalid({1, 1, 1, 1}, 6, {}, {7});
    invalid(w, eos, drafts, argmax);
    invalid(w, 6, {}, {});
    invalid(w, 6, drafts, {7, 8, 9});
    invalid(w, 6, drafts, {7, 8, 9, 10, 11});
    invalid(w, 6, Ids(6, 7), Ids(7, 7));
    for (int id : {INT_MIN, -1, vocab, INT_MAX}) {
        invalid(w, id, drafts, argmax);
        invalid(w, 6, {7, 8, id}, argmax);
        invalid(w, 6, drafts, {7, 8, id, 10});
        invalid(w, 6, drafts, {7, 17, 9, id});  // Bad bonus after a mismatch.
        invalid(w, 6, {}, {id});
    }
}

void check_transaction() {
    const Ids drafts{4, 5, 6, 7, 8}, argmax{4, 5, 6, 7, 8, 9};
    const VerifyWindow w{13, 19, 6, 6};
    auto committed = verify_greedy({0, 1, 1, 1}, vocab - 1, {}, {0});
    struct Failed {};
    for (int i = 0; i < 5; ++i) {
        int calls = 0;
        try {
            committed = verify_greedy(w, 3, drafts, argmax, [&](int id) {
                ++calls;
                if (id == drafts[i]) throw Failed{};
                return true;
            });
            CHECK(false);
        } catch (const Failed&) {}
        CHECK(calls == i + 1);
        CHECK(committed.position == 1 && committed.pending == 0 && committed.accepted_ids.empty());
    }
    const auto retry = verify_greedy(w, 3, drafts, argmax);
    CHECK(retry.accepted_ids == drafts && retry.position == 19 && retry.pending == 9);
    const auto replaced = verify_greedy(w, 3, {4, eos, 6}, {4, 0, 9, 10});
    CHECK(replaced.accepted_ids == Ids{4} && replaced.pending == 0 && replaced.rollback_row == 1);
    const auto limited = verify_greedy({0, 4, 4, 2}, 0, {5, 5, 5}, {5, 5, 5, 6});
    CHECK(limited.accepted_ids == Ids{5} && limited.pending == 5 && limited.position == 2);
    const auto resumed = verify_greedy({limited.position, 4, 2, 2}, limited.pending, {eos}, {eos, 8});
    CHECK(resumed.accepted == 0 && resumed.position == 3 && resumed.pending == eos);
}
}  // namespace

int main() {
    for (int depth = 0; depth <= 5; ++depth)
        for (int reject = 0; reject <= depth; ++reject)
            for (int stop = 0; stop <= depth; ++stop)
                for (int eos_at = 0; eos_at <= depth + 1; ++eos_at)
                    for (int left = 1; left <= depth + 1; ++left)
                        compare(depth, reject, stop, eos_at, left);
    check_invalid();
    check_transaction();
}
