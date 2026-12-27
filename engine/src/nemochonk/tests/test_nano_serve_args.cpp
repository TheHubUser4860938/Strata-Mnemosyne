// Host-only admission for the opt-in shared serve path.
#include "nc_nano_args.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::nemochonk::nano::parse_serve_args;
using Args = std::vector<std::string>;
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)

static auto parse(Args args) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    return parse_serve_args(int(argv.size()), argv.data());
}

int main() {
    constexpr std::uint64_t gib = 1ULL << 30;
    const Args base{"strata-nemochonk", "--nano-shared", "--serve", "--model", "any path",
                    "--ctx", "9", "--vram-gib", "20.5"};
    const auto cap = parse(base);
    CHECK(cap && cap->model == "any path" && cap->context == 9 && cap->cap == 41 * gib / 2 && !cap->reserve);
    auto pack = base;
    pack.insert(pack.end(), {"--ram-gib", "0"});
    CHECK(parse(pack) && parse(pack)->cap == cap->cap);
    auto backed = pack;
    backed.back() = "40.5";
    const auto cold = parse(backed);
    CHECK(cold && cold->ram == 81*gib/2 && cold->cap == cap->cap);
    CHECK(!cap->ram && !parse(pack)->ram);
    for (int workers : {7, 8, 1}) {
        auto team = backed;
        team.insert(team.end(), {"--cpu-threads", std::to_string(workers)});
        CHECK(parse(team) && parse(team)->ram == cold->ram);
        CHECK(parse(team)->cpu_threads == workers);
    }
    CHECK(!cap->cpu_threads && !cold->cpu_threads);
    CHECK(cap->expert_profile.empty());
    CHECK(!cap->mapped_upload && !cap->ordered_batches && !cap->overlap);
    CHECK(!cap->ordered_index);
    auto selector = base;
    selector.insert(selector.end(), {"--ordered-index", "0"});
    CHECK(parse(selector) && !parse(selector)->ordered_index);
    selector.back() = "1";
    selector[6] = "2048";
    CHECK(!parse(selector));
    selector[6] = "2049";
    CHECK(parse(selector) && parse(selector)->ordered_index && !parse(selector)->ordered_batches);
    for (const char* bad : {"", "-1", "2", "01", "true", "1x"}) {
        selector.back() = bad;
        CHECK(!parse(selector));
    }
    selector.back() = "0";
    selector.insert(selector.end(), {"--ordered-index", "1"});
    CHECK(!parse(selector));
    for (auto args : {pack, backed}) {
        args[6] = "1048576";
        args.insert(args.end(), {"--kv", "q8_0"});
        const auto packed = parse(args);
        CHECK(packed && packed->context == 1048576 && packed->cap == cap->cap);
        CHECK(packed->q8_kv && !cap->q8_kv);
        CHECK(!packed->kv_resident && !cap->kv_resident);
        auto split = args;
        split.insert(split.end(), {"--kv-resident", "32768"});
        CHECK(parse(split) && parse(split)->kv_resident == 32768);
        split.back() = "1048576";
        CHECK(parse(split) && parse(split)->kv_resident == 1048576);
        for (const char* bad : {"1048577", "1x", "-1", "+8", "2147483648", ""}) {
            split.back() = bad;
            CHECK(!parse(split));
        }
        split.back() = "0";
        CHECK(parse(split) && !parse(split)->kv_resident);
        split.insert(split.end(), {"--kv-resident", "1"});
        CHECK(!parse(split));
        args.back() = "bf16";
        CHECK(parse(args) && !parse(args)->q8_kv);
        args.insert(args.end(), {"--kv-resident", "0"});
        CHECK(parse(args) && !parse(args)->kv_resident);
        args.back() = "32768";
        CHECK(!parse(args));
    }
    for (const char* value : {"0", "1"}) {
        auto upload = pack;
        upload.insert(upload.end(), {"--mapped-upload", value});
        CHECK(parse(upload) && parse(upload)->mapped_upload == (*value == '1'));
        auto batch = backed;
        batch.insert(batch.end(), {"--ordered-batches", value});
        CHECK(parse(batch) && parse(batch)->ordered_batches == (*value == '1'));
        CHECK(!parse(batch)->mapped_upload && !parse(batch)->cpu_threads);
        CHECK(!parse(batch)->overlap);
        batch.insert(batch.end(), {"--overlap", "1", "--cpu-threads", "7"});
        const auto joined = parse(batch);
        CHECK(joined && joined->overlap && joined->ordered_batches == (*value == '1'));
        auto asynchronous = base;
        asynchronous.insert(asynchronous.end(), {"--overlap", value});
        CHECK(parse(asynchronous) && parse(asynchronous)->overlap == (*value == '1'));
        CHECK(!parse(asynchronous)->ordered_batches);
    }
    for (const char* profile : {"seed counts.bin", "off", "0", "none"}) {
        auto ranked = backed;
        ranked.insert(ranked.end(), {"--expert-profile", profile});
        CHECK(parse(ranked) && parse(ranked)->ram == cold->ram);
        CHECK(parse(ranked)->expert_profile == (std::string_view(profile) == "seed counts.bin" ? profile : ""));
    }
    const auto reserve = parse({"renamed", "--kv", "bf16", "--ctx", "2048", "--spec", "0",
        "--vram-reserve-gb", "1.7", "--serve", "--dflash2", "off", "--model", "x.strata",
        "--gpus", "1", "--nano-shared", "--mtp", "0", "--conversation-cache-mib", "0",
        "--prefix-cache", "0", "--elastic", "0", "--tmax", "31"});
    CHECK(reserve && reserve->model == "x.strata" && reserve->context == 2048 &&
          !reserve->cap && reserve->reserve == 17 * gib / 10);

    CHECK(!parse_serve_args(0, nullptr));
    for (int i = 1; i < int(base.size()); ) {
        const int n = i < 3 ? 1 : 2;
        Args missing = base, duplicate = base;
        missing.erase(missing.begin() + i, missing.begin() + i + n);
        duplicate.insert(duplicate.end(), base.begin() + i, base.begin() + i + n);
        CHECK(!parse(missing) && !parse(duplicate));
        i += n;
    }
    const auto replace = [&](int i, const char* value) {
        auto args = base;
        args[i] = value;
        return parse(args);
    };
    for (auto bad : {"", "-x", "--info"}) CHECK(!replace(4, bad));
    for (auto bad : {"", "8", "1048577", "9x", "9.0", "+9", " 9", "4294967305"}) CHECK(!replace(6, bad));
    for (auto good : {"2049", "8193", "32769", "262144", "524288", "1048576"}) {
        const auto window = replace(6, good);
        CHECK(window && window->context == std::atoi(good) && window->cap == cap->cap);
    }
    for (auto bad : {"", "0", "0.0", "-1", "+1", " 1", "1 ", "1e2", "0x1", "inf", "nan",
                     "1.5x", "1.2.3", ".", "0.0000000009", "17179869184", "18446744073709551617"})
        CHECK(!replace(8, bad));
    const auto one = replace(8, "0.000000000931322574615478515625");
    const auto max = replace(8, "17179869183.999999999068677425384521484375");
    CHECK(one && one->cap == 1 && max && max->cap == UINT64_MAX);

    const Args refused[] = {
        {"--vram-reserve-gb", "1"}, {"--kv", "bf16", "--kv", "bf16"}, {"--spec", "0", "--spec", "1"},
        {"--kv", "f16"}, {"--kv", "q4_0"}, {"--kv", "q8"}, {"--kv", "q8_0", "--kv", "bf16"},
        {"--gpus", "2"}, {"--spec", "1"}, {"--mtp", "1"},
        {"--dflash2", "auto"}, {"--prefix-cache", "1"}, {"--conversation-cache-mib", "1"},
        {"--elastic", "1"}, {"--tmax", "32"}, {"--tmax", "031"}, {"--chunk", "31"}, {"--lookup", "0"},
        {"--ram-gib", "-1"}, {"--ram-gib", "0", "--ram-gib", "0"}, {"--ram-gib", "0.5x"},
        {"--ram-gib", "0.0000000001"}, {"--ram-gib", "17179869184"}, {"--ram-gib", "nan"},
        {"--cpu-threads", "0"}, {"--cpu-threads", "6"}, {"--cpu-threads", "9"},
        {"--cpu-threads", "07"}, {"--cpu-threads", "7x"}, {"--cpu-threads", "-1"},
        {"--cpu-threads", "7", "--cpu-threads", "7"}, {"--cpu-threads"},
        {"--expert-profile"}, {"--expert-profile", ""}, {"--expert-profile", "auto"},
        {"--expert-profile", "-path"}, {"--expert-profile", "off", "--expert-profile", "seed"},
        {"--mapped-upload"}, {"--mapped-upload", "01"}, {"--mapped-upload", "on"},
        {"--mapped-upload", "0", "--mapped-upload", "1"},
        {"--ordered-batches"}, {"--ordered-batches", "01"}, {"--ordered-batches", "true"},
        {"--ordered-batches", "0", "--ordered-batches", "1"},
        {"--ordered-index"},
        {"--overlap"}, {"--overlap", "01"}, {"--overlap", "yes"}, {"--overlap", "-1"},
        {"--overlap", "1", "--overlap", "0"},
        {"--native", "path"}, {"--port", "80"}, {"--info"}, {"--kv"}, {"--bogus", "0"}, {"extra"}
    };
    for (auto args : refused) {
        args.insert(args.begin(), base.begin(), base.end());
        CHECK(!parse(args));
    }
}
