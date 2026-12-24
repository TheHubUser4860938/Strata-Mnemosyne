// CPU checks: copy only unambiguous, complete, in-prompt continuations;
// adaptation must be able to choose either a single trunk step or full depth.
#include "../nc_full_draft.hpp"
#include "../df15_q4_select.hpp"
#include "../df15_q4.hpp"
#include <cstdio>
#ifdef NEMOCHONK_FULL
#include "../nc_engine.hpp"
#include <fstream>
#endif

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main() {
    using namespace nc_full;
    namespace q = strata::nemochonk::df15_q4;
    CHECK(q::parse(nullptr, nullptr, nullptr).mode == q::Mode::Q4Body);
    CHECK(q::parse(nullptr, nullptr, "0").mode == q::Mode::Q4Body);
    CHECK(q::parse("off", nullptr, nullptr).ok);
    CHECK(q::parse("off", nullptr, nullptr).mode == q::Mode::Legacy);
    CHECK(q::parse(nullptr, "body", nullptr).mode == q::Mode::Q8Body);
    CHECK(q::parse(nullptr, nullptr, "1").legacy_q8);
    CHECK(!q::parse("body", "body", nullptr).ok);
    CHECK(!q::parse("off", "body", nullptr).ok);
    CHECK(!q::parse("", nullptr, nullptr).ok);
    uint8_t group[36] = {};
    CHECK(q::valid_payload(group, 36, 64));
    CHECK(!q::valid_payload(group, 35, 64));
    CHECK(!q::valid_payload(group, 36, 63));
    group[35] = 0xff;
    CHECK(!q::valid_payload(group, 36, 64));
    CHECK(!nc_full::can_draft(0, false, 0, false, 2049, 5, 8192, false));
    CHECK(nc_full::can_draft(0, false, 0, false, 0, 3, 8192, false));
    CHECK(nc_full::can_draft(0, false, 0, false, 2048, 5, 8192, false));
    CHECK(!nc_full::can_draft(0, false, 0, false, 32, 5, 8192, false));
    CHECK(!nc_full::can_draft(0, false, 32768, false, 2048, 5, 1048576, false));
    CHECK(!nc_full::can_draft(0, false, 0, false, 2048, 5, 8192, true));
    CHECK(!nc_full::can_draft(1024, false, 0, false, 2048, 5, 8192, false));
#ifdef NEMOCHONK_FULL
    // Resolve against the real command defaults, without opening a model.
    using namespace strata::nemochonk;
    namespace fs = std::filesystem;
    char tmp[] = "nc-draft-test-XXXXXX";
    CHECK(mkdtemp(tmp));
    const auto root = fs::absolute(tmp);
    CHECK(setenv("STRATA_DATA_DIR", root.c_str(), 1) == 0);
    NcConfig cfg;
    cfg.blocks.resize(40);
    NcEngineOpts opts;
    std::string err;
    auto select = [&](bool pp8 = false, bool cache = false) {
        return resolve(opts, cfg, true, false, pp8, cache, true, err);
    };
    CHECK(select() && !opts.neural_draft());
    const auto source = root / "dflash2/nano-code-c3c0150";
    const auto packed = root / "dflash2/nano-code-c3c0150-q4";
    for (const auto& dir : {source, packed}) {
        fs::create_directories(dir);
        std::ofstream(dir / "model.safetensors").put('x');
        opts = {};
        CHECK(select() && opts.dflash2_dir == dir.string());
        CHECK(opts.draft_enabled(false, 0) && !opts.draft_enabled(false, 0.1f));
    }
    opts = {};
    opts.dflash2_dir = "off";
    CHECK(select() && !opts.neural_draft());
    CHECK(select(true) && !opts.neural_draft());
    CHECK(select(false, true) && !opts.neural_draft());
    opts.lookup_min_match = 3;
    CHECK(select() && !opts.neural_draft());
    opts.dflash2_dir = source.string();
    CHECK(!select());
    opts = {};
    opts.dmtp5_path = "draft.strata";
    CHECK(select() && opts.dflash2_dir.empty());
    opts.dflash2_dir = packed.string();
    CHECK(!select());
    opts = {};
    opts.snapshot_budget = 1024;
    CHECK(select() && !opts.neural_draft());
    opts = {};
    cfg.blocks.resize(52);
    CHECK(select() && !opts.neural_draft());
    fs::remove_all(root);
#endif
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
