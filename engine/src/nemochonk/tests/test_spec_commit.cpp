// A verified draft must not advance the session after the consumer stops.
#include "../nc_sampling.hpp"

#include <cstdio>

using namespace strata::nemochonk;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    const std::vector<int> drafts{4, 5, 6, 7, 8};
    const std::vector<int> target{4, 5, 6, 7, 8, 9};
    for (int limit = 0; limit <= 5; ++limit) {
        // Refuse at each boundary, including before the first draft (STOP).
        std::vector<int> sent, out;
        const auto emit = [&](int id) {
            if (int(sent.size()) >= limit) return false;
            sent.push_back(id);
            return true;
        };
        CHECK(nc_spec_verify_greedy(drafts, target, out, emit) == limit);
        CHECK(sent == std::vector<int>(drafts.begin(), drafts.begin() + limit));
        CHECK(out == std::vector<int>(target.begin(), target.begin() + limit + 1));
    }
    std::vector<int> out, sent;
    const auto stop_eos = [&](int id) {
        if (id == 2) return false;
        sent.push_back(id);
        return true;
    };
    CHECK(nc_spec_verify_greedy({4, 2, 6}, {4, 2, 6, 7}, out, stop_eos) == 1);
    CHECK(sent == std::vector<int>({4}) && out == std::vector<int>({4, 2}));
    sent.clear();
    out.clear();
    CHECK(nc_spec_verify_greedy(drafts, {4, 1, 6, 7, 8, 9}, out, stop_eos) == 1);
    CHECK(sent == std::vector<int>({4}) && out == std::vector<int>({4, 1}));
    out.clear();
    CHECK(nc_spec_verify_greedy(drafts, target, out) == 5 && out == target);

    // Even a forced match at positive temperature consumes the acceptance
    // draw. No read or random draw is allowed beyond the refused draft.
    NcSamplingParams sp{1.0f, 1.0f, 0.0f, 1};
    float logits[3][3] = {{0, 4, 0}, {0, 0, 4}, {4, 0, 0}};
    int reads = 0;
    auto fetch = [&](int i) -> const float* {
        ++reads;
        return i < 3 ? logits[i] : nullptr;
    };
    std::mt19937_64 rng(42), expected(42);
    sent.clear();
    out.clear();
    CHECK(nc_spec_verify_drafts({1, 2, 0}, 3, sp, fetch, rng, out, stop_eos) == 1);
    CHECK(sent == std::vector<int>({1}) && out == std::vector<int>({1, 2}));
    std::uniform_real_distribution<double> u(0.0, 1.0);
    u(expected);
    u(expected);
    CHECK(reads == 2 && rng == expected);

    // An excluded draft is never offered to the consumer. The replacement
    // is the pending output, not a committed draft.
    sent.clear();
    out.clear();
    reads = 0;
    CHECK(nc_spec_verify_drafts({0, 2}, 3, sp, fetch, rng, out, stop_eos) == 0);
    CHECK(sent.empty() && reads == 1 && out == std::vector<int>({1}));
    out.clear();
    reads = 0;
    CHECK(nc_spec_verify_drafts({1, 2}, 3, sp, fetch, rng, out) == 2);
    CHECK(reads == 3 && out == std::vector<int>({1, 2, 0}));
    return 0;
}
