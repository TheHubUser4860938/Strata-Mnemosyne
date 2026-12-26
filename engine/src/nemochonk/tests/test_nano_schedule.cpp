// Host-only: the real source adapters and request owner with a recording
// backend. A dependency on a legacy model loop cannot link into this test.
#include "nc_load_plan.hpp"
#include "nc_nano_forward.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>

using namespace strata::nemochonk;
using namespace strata::nemochonk::nano;

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)
using A = Action;
using Trace = std::vector<std::pair<int, A>>;

// Independent block-ordinal oracle, not a second parse of target_layers.
Trace expected(Scope scope) {
    Trace trace{{-1, A::Expand}};
    for (int i = 0; i < 40; ++i) {
        auto add = [&](std::initializer_list<A> ops) {
            for (A op : ops) trace.emplace_back(i, op);
        };
        const bool dsa = i == 3 || i == 7 || i == 12 || i == 17 || i == 22 ||
                         i == 27 || i == 32 || i == 36;
        const bool dense_block = i < 2 || i >= 38;
        const bool moe = !dense_block && i != 2 && i != 6 && i != 11 && i != 16 &&
                         i != 21 && i != 26 && i != 31 && i != 35;
        if (moe) add({A::Shortcut, A::Router, A::Latent});
        add({A::Norm});
        if (dsa) add({A::Dsa});
        else add({A::GdpInput, A::Gdp});
        add({A::Output, A::WriteMixer});
        if (dense_block) add({A::Ffn, A::DenseUp, A::Activate, A::DenseDown, A::WriteDense});
        if (moe) {
            add({A::Ffn, A::Shared});
            if (scope == Scope::FirstShared) break;
            add({A::Experts, A::Normalize, A::Tail, A::WriteMoe});
        }
    }
    if (scope == Scope::Logits) {
        trace.emplace_back(40, A::Readout);
        trace.emplace_back(40, A::Logits);
    }
    trace.emplace_back(-1, A::Fence);
    return trace;
}

struct Recorder final : RequestSlot {
    const Target& target;
    ForwardShape config;
    Trace seen;
    int start = 0;
    size_t stop = 0;
    enum Fault { Fail, Cancel, Throw } fault = Fail;
    std::atomic<bool> cancel{false};

    Recorder(const Target& t, ForwardShape s) : target(t), config(s) {}
    ForwardShape shape() const { return config; }
    const auto& blocks() const { return target.blocks; }
    bool accepts() const { return true; }
    bool reset() {
        start = 0;
        seen.clear();
        cancel = false;
        return true;
    }
    bool begin(const int*, int rows, int pos) {
        CHECK(pos == start);
        start += rows;
        seen.clear();
        return true;
    }
    bool issue(int i, A action) {
        seen.emplace_back(i, action);
        if (seen.size() != stop) return true;
        if (fault == Throw) throw std::runtime_error("injected leaf failure");
        if (fault == Cancel) cancel = true;
        return fault != Fail;
    }
};

Trace exercise(const Target& t, ForwardShape shape) {
    const auto want = expected(shape.scope);
    CHECK(want.size() == (shape.scope == Scope::Logits ? 468 : 36));
    Recorder device(t, shape);
    ShortForward request(device);
    int input[32] = {0, 1, 262143};
    CHECK(!request.append(input, 9) && request.reset());
    try { ShortForward duplicate(device); CHECK(false); }
    catch (const std::logic_error&) {}
    CHECK(!request.append(input, 8) && !request.append(input, 32));
    device.cancel = true;
    CHECK(!request.append(input, 9, &device.cancel));
    device.cancel = false;
    input[8] = vocabulary;
    CHECK(!request.append(input, 9) && request.ready() && device.seen.empty());
    input[8] = 0;
    CHECK(request.append(input, 9) && device.seen == want && request.position() == 9);
    CHECK(request.append(input, 31) && device.seen == want && request.position() == 40);
    CHECK(!request.append(input, 9) && request.ready() && request.position() == 40);
    CHECK(request.reset() && request.append(input, 9));
    device.config.context = 41;
    CHECK(!request.append(input, 9) && !request.ready() && device.start == 9);
    device.config = shape;
    for (auto fault : {Recorder::Fail, Recorder::Cancel, Recorder::Throw}) {
        device.fault = fault;
        for (size_t step = 1; step <= want.size(); ++step) {
            device.stop = 0;
            CHECK(request.reset() && request.append(input, 9));
            device.stop = step;
            bool ok = false, threw = false;
            try { ok = request.append(input, 11, &device.cancel); }
            catch (const std::runtime_error&) { threw = true; }
            CHECK(!ok && threw == (fault == Recorder::Throw));
            CHECK(!request.ready() && request.position() == 9 && !request.append(input, 9));
            CHECK(device.seen.size() == device.stop &&
                  std::equal(device.seen.begin(), device.seen.end(), want.begin()));
        }
    }
    device.stop = 0;
    CHECK(request.reset() && request.append(input, 12) && device.seen == want);
    return device.seen;
}

Target load(const char* path, bool fused) {
    std::string error;
    auto p = load_model_plan(path, error);
    if (!p) std::fprintf(stderr, "%s\n", error.c_str());
    CHECK(p && p->experts.size() == 28 * 512);
    CHECK(bool(p->find("layers.0.attention.w_gdp_in.weight")) == fused);
    CHECK(bool(p->find("layers.0.attention.wq.weight")) != fused);
    CHECK(!bind_target(p, LatentNorm::Unit, error));
    auto t = bind_target(p, LatentNorm::Learned, error);
    if (!t) std::fprintf(stderr, "%s\n", error.c_str());
    CHECK(t && t->blocks.size() == 40);
    return std::move(*t);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    auto split = load(argv[1], false);
    auto fused = load(argv[2], true);
    for (auto math : {Recurrence::Serial, Recurrence::Scan}) {
        for (auto scope : {Scope::FirstShared, Scope::Logits}) {
            ForwardShape s{89, 40, math, scope};
            CHECK(exercise(split, s) == exercise(fused, s));
        }
    }
    std::puts("PASS Nano host schedule: paired readers, reset, interruptions and recovery");
}
