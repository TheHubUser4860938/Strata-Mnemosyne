// Optional target-only diagnostic. Each request starts at position zero.
// The model and its placement survive across requests, not the KV state.
#include "nc_load_plan.hpp"
#include "nc_nano_device.hpp"
#include "nc_nano_guarded.hpp"
#include <charconv>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string_view>

using namespace strata::nemochonk;
using namespace strata::nemochonk::nano;

namespace {
struct Input {
    bool trace;
    int generate;
    std::vector<int> prompt;
};

struct Batch {
    int context;
    bool serial;
    bool guarded;
    int ordered_workers;
    std::vector<Input> inputs;
};

int number(std::string_view text, int limit) {
    unsigned value = 0;
    const char* end = text.data() + text.size();
    const auto r = std::from_chars(text.data(),end,value);
    return r.ec == std::errc{} && r.ptr == end && value <= unsigned(limit) ? int(value) : -1;
}

std::optional<Batch> parse(int argc, char** argv) {
    using S = std::string_view;
    if (argc < 19 || !*argv[2]) return {};
    const bool guarded = S(argv[1]) == "--guarded-target";
    if (!guarded && S(argv[1]) != "--target") return {};
    const int context = number(argv[3],2048);
    const S placement = argv[6];
    const int workers = placement=="split74-w7" ? 7 : placement=="split74-w8" ? 8 : 0;
    const bool serial = S(argv[4])=="serial" && S(argv[5])=="learned" &&
                        (placement=="split74" || workers) && S(argv[7])=="fast";
    const bool scan = S(argv[4])=="scan" && S(argv[5])=="unit" &&
                      S(argv[6])=="paged9728" && S(argv[7])=="standard";
    if (context<9 || (!serial && !scan)) return {};
    Batch batch{context,serial,guarded,workers,{}};
    int recorded = 0;
    for (int i=8; i<argc;) {
        const bool trace = S(argv[i])=="--trace";
        if ((!trace && S(argv[i])!="--request") || i+1>=argc || batch.inputs.size()>=16)
            return {};
        Input req{trace,number(argv[i+1],context),{}};
        i+=2;
        while (i<argc && S(argv[i])!="--request" && S(argv[i])!="--trace") {
            const int id = number(argv[i++],vocabulary-1);
            if (id<0 || req.prompt.size()>=size_t(context)) return {};
            req.prompt.push_back(id);
        }
        const int n = int(req.prompt.size());
        if (n<9 || req.generate<0 || req.generate>context-n+1) return {};
        if (trace) {
            recorded += (n+30)/31 + std::max(0,req.generate-1);
            if (recorded>8) return {};
        }
        batch.inputs.push_back(std::move(req));
    }
    if (guarded) {
        if (batch.inputs.size() < 2) return {};
        const auto& warm = batch.inputs.front();
        if (warm.trace || warm.generate || warm.prompt.size() != 31) return {};
    }
    return batch;
}

struct Trace final : Observer {
    std::ofstream data, index, calls;
    size_t offset = 0;
    int request = 0, position = 0;

    Trace() {
        if (!std::filesystem::create_directory("nano-trace"))
            throw std::runtime_error("refusing to reuse nano-trace");
        for (auto* out : {&data,&index,&calls}) out->exceptions(std::ios::failbit | std::ios::badbit);
        data.open("nano-trace/taps.bin",std::ios::binary);
        index.open("nano-trace/taps.tsv");
        calls.open("nano-trace/calls.tsv");
    }
    void op(int i,const char* name,const char* leaf,int t,int n,int k,bool rotate) override {
        calls << request << '\t' << position << '\t' << i << '\t' << name << '\t' << leaf
              << '\t' << t << '\t' << n << '\t' << k << '\t' << rotate << '\n';
    }
    void tap(int i,const char* name,char type,int rows,int cols,const void* bytes) override {
        if (!bytes || rows<=0 || cols<=0 || (type!='b' && type!='f' && type!='i' && type!='u'))
            throw std::runtime_error("bad Nano tap");
        const size_t size = size_t(rows)*cols*(type=='u' ? 1 : type=='b' ? 2 : 4);
        if (size>(size_t(2)<<30)-offset) throw std::runtime_error("Nano trace budget exceeded");
        data.write(static_cast<const char*>(bytes),std::streamsize(size));
        index << request << '\t' << position << '\t' << i << '\t' << name << '\t'
              << type << '\t' << rows << '\t' << cols << '\t' << offset << '\n';
        offset+=size;
    }
    void finish() {
        data.close();
        index.close();
        calls.close();
        if (!offset) throw std::runtime_error("missing Nano trace");
    }
};

long long tick() {
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC,&now)) throw std::runtime_error("clock failed");
    return now.tv_sec*1000000000LL + now.tv_nsec;
}
}  // namespace

int main(int argc,char** argv) try {
    std::cout.exceptions(std::ios::failbit | std::ios::badbit);
    if (argc==2 && std::string_view(argv[1])=="--info") {
        std::cout << "nc_nano_probe sm89 BF16-KV prompt=9..2048 greedy target-only\n" << std::flush;
        return 0;
    }
    const auto batch = parse(argc,argv);
    if (!batch) {
        std::cerr << "usage: nc_nano_probe {--target|--guarded-target} MODEL CONTEXT "
                     "{serial learned {split74|split74-w7|split74-w8} fast|scan unit paged9728 standard} "
                     "{--request|--trace} GENERATE ID... [...]\n"
                     "guarded: prepend --request 0 with 31 warm-up IDs; await START and GO\n";
        return 2;
    }
    std::string error;
    auto model = load_model_plan(argv[2],error);
    if (!model) {
        std::cerr << "model: " << error << '\n';
        return 1;
    }
    const bool serial = batch->serial;
    const ForwardShape shape{89,batch->context,serial ? Recurrence::Serial : Recurrence::Scan,
                             Scope::Logits,true};
    const FullLimits limits{serial ? SlotLimits{RoutePolicy::Split,74,0,74ULL*28*3342336}
                                   : SlotLimits{RoutePolicy::Paged,0,128,9728ULL<<20},
                            size_t(20)<<30,batch->ordered_workers};
    std::optional<Trace> trace;
    if (std::any_of(batch->inputs.begin(),batch->inputs.end(),[](const Input& r){ return r.trace; }))
        trace.emplace();
    CudaTarget target(std::move(model),serial ? LatentNorm::Learned : LatentNorm::Unit,shape,limits,
                      serial ? MqaMath::Fast : MqaMath::Standard);
    if (batch->guarded) prefill::check(cudaDeviceSynchronize());
    std::cout << "PLAN " << shape.context << ' ' << argv[4] << ' ' << argv[5] << ' ' << argv[6]
              << ' ' << argv[7] << " arena=" << target.resident_bytes() << '\n' << std::flush;
    auto next = batch->inputs.begin();
    if (batch->guarded) {
        guarded_warmup(target,next->prompt,std::cin,std::cout,tick);
        ++next;
    }
    int index = 0;
    for (; next != batch->inputs.end(); ++next) {
        const Input& input = *next;
        Trace* sink = input.trace ? &*trace : nullptr;
        if (sink) {
            sink->request = index;
            sink->position = 0;
        }
        target.observe(sink);
        const auto start = tick();
        const auto result = run_short(target,input.prompt,input.generate,
            [&](int pos,int n,const std::vector<float>& scores,int id) {
                if (sink) sink->position = pos+n;
                std::cout << "FRAME " << index << ' ' << pos << ' ' << n << ' ' << scores.size()
                          << ' ' << id << '\n';
                return true;
            });
        std::cout << "DONE " << index << ' ' << result.processed << ' ' << result.tokens.size()
                  << ' ' << result.eos << ' ' << start << ' ' << tick() << '\n' << std::flush;
        ++index;
    }
    target.close();
    if (trace) trace->finish();
    std::cout << "END " << index << '\n' << std::flush;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Nano diagnostic: " << e.what() << '\n';
    return 1;
}
