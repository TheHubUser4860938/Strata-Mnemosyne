// CPU checks: copy only unambiguous, complete, in-prompt continuations;
// adaptation must be able to choose either a single trunk step or full depth.
#include "../nc_full_draft.hpp"
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main() {
    using namespace nc_full;
    std::vector<int> prompt{1,2,3,4,5,6,7,8,9,10,11,12,13};
    auto history = prompt;
    history.insert(history.end(), prompt.begin(), prompt.begin()+7);
    const std::vector<int> want{9,10,11,12,13};
    CHECK(copy_first(history, 8, 13, 5, 14) == want);
    CHECK(copy_first(history, 8, 12, 5, 14).empty());
    CHECK(copy_first(history, 8, 13, 4, 14).empty());
    CHECK(copy_first(history, 8, 13, 5, 13).empty());
    CHECK(copy_first(history, 0, 13, 5, 14).empty());
    CHECK(copy_first({}, 8, 13, 5, 14).empty());
    history.insert(history.begin(), prompt.begin(), prompt.end());
    CHECK(copy_first(history, 8, 26, 5, 14) == want);
    history[12] = 0;
    CHECK(copy_first(history, 8, 26, 5, 14).empty());
    DraftCost cost;
    float high[]{1,1,1,1,1}, low[]{0,1,1,1,1};
    CHECK(cost.choose(low, 5) == 5); // first probe
    cost.observe_draft(1);
    cost.observe_verify(6, 6);
    CHECK(cost.choose(high, 5) == 5);
    CHECK(cost.choose(low, 5) == 0);
    cost.observe_verify(1, 1);
    CHECK(cost.choose(high, 2) == 2);
    CHECK(cost.choose(high, 0) == 0);
    CHECK(!allow_draft(true, true, true, 5));   // sampled
    CHECK(!allow_draft(true, false, false, 5)); // no history
    CHECK(!allow_draft(true, false, true, 0));  // no room
    CHECK(allow_draft(true, false, true, 1));
    CHECK(!allow_draft(false, false, true, 5));
    return 0;
}
