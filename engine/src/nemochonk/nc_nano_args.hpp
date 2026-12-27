// Strict opt-in arguments for the target-only Nano serve path.
#pragma once

#include <charconv>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>

namespace strata::nemochonk::nano {

struct ServeArgs {
    std::string model;
    int context = 0;
    std::uint64_t cap = 0, reserve = 0;  // bytes; exactly one is set
    std::uint64_t ram = 0;  // optional host expert payload ceiling, bytes
    int cpu_threads = 0;  // omitted: serial Split or no CPU experts
    std::string expert_profile;  // explicit, read-only Split counts, not a writable cache
    bool mapped_upload = false;
    bool ordered_batches = false;
    bool overlap = false;
    bool q8_kv = false;
    int kv_resident = 0;  // rows of K/V on device before the pinned host tail
    bool ordered_index = false;  // native score tiles, deterministic winner order
};

inline std::optional<ServeArgs> parse_serve_args(int argc, char** argv) {
    using View = std::string_view;
    const auto integer = [](View text, auto& out) {
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, out);
        return parsed.ec == std::errc{} && parsed.ptr == end;
    };
    const auto gib_bytes = [&](View text) -> std::uint64_t {
        constexpr std::uint64_t gib = 1ULL << 30;
        const auto dot = text.find('.');
        std::uint64_t whole = 0, fraction = 0;
        if (!integer(text.substr(0, dot), whole) || whole > UINT64_MAX / gib) return 0;
        if (dot != View::npos) {
            text.remove_prefix(dot + 1);
            if (text.empty()) return 0;
            // Prepend each decimal digit to the fraction, rounding down to
            // whole bytes. The carry stays below one GiB even for long inputs.
            while (!text.empty()) {
                const char c = text.back();
                if (c < '0' || c > '9') return 0;
                fraction = ((c - '0') * gib + fraction) / 10;
                text.remove_suffix(1);
            }
        }
        return whole * gib + fraction;
    };
    const auto compatible = [](View key, View value) {
        if (key == "--gpus") return value == "1";
        if (key == "--dflash2") return value == "off";
        if (key == "--tmax") return value == "31";
        return value == "0" && (key == "--spec" || key == "--mtp" || key == "--prefix-cache" ||
                                key == "--conversation-cache-mib" || key == "--elastic");
    };

    if (argc < 1 || !argv || !argv[0]) return {};
    ServeArgs args;
    std::set<View> seen;
    for (int i = 1; i < argc; ++i) {
        if (!argv[i]) return {};
        const View key = argv[i];
        if (!seen.insert(key).second) return {};
        if (key == "--nano-shared" || key == "--serve") continue;
        if (++i == argc || !argv[i]) return {};
        const View value = argv[i];
        if (value.empty() || value.front() == '-') return {};
        if (key == "--model") {
            args.model = value;
        } else if (key == "--ctx") {
            if (!integer(value, args.context) || args.context < 9 || args.context > 1048576) return {};
        } else if (key == "--kv") {
            if (value != "bf16" && value != "q8_0") return {};
            args.q8_kv = value == "q8_0";
        } else if (key == "--kv-resident") {
            if (!integer(value, args.kv_resident)) return {};
        } else if (key == "--ram-gib") {
            args.ram = gib_bytes(value);
            if (!args.ram && value != "0") return {};
        } else if (key == "--cpu-threads") {
            if (value != "1" && value != "7" && value != "8") return {};
            args.cpu_threads = value.front() - '0';
        } else if (key == "--expert-profile") {
            if (value == "auto") return {};
            if (value != "off" && value != "0" && value != "none")
                args.expert_profile = value;
        } else if (key == "--mapped-upload" || key == "--ordered-batches" ||
                   key == "--ordered-index" || key == "--overlap") {
            if (value != "0" && value != "1") return {};
            if (key == "--mapped-upload") args.mapped_upload = value == "1";
            else if (key == "--ordered-batches") args.ordered_batches = value == "1";
            else if (key == "--ordered-index") args.ordered_index = value == "1";
            else args.overlap = value == "1";
        } else if (key == "--vram-gib" || key == "--vram-reserve-gb") {
            auto& bytes = key == "--vram-gib" ? args.cap : args.reserve;
            bytes = gib_bytes(value);
            if (!bytes) return {};
        } else if (!compatible(key, value)) {
            return {};
        }
    }
    if (!seen.count("--nano-shared") || !seen.count("--serve") || args.model.empty() ||
        !args.context || seen.count("--vram-gib") + seen.count("--vram-reserve-gb") != 1)
        return {};
    if (args.kv_resident && (!args.q8_kv || args.context <= 2048 || args.kv_resident > args.context))
        return {};
    if (args.ordered_index && args.context <= 2048) return {};
    return args;
}

}  // namespace strata::nemochonk::nano
