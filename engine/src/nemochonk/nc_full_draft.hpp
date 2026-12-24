#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace nc_full {

inline bool can_draft(size_t disk_budget, bool elastic, int resident, bool graphs,
                      int chunk, int depth, int ctx, bool pp8) {
    return !disk_budget && !elastic && !resident && !graphs && !pp8 &&
           (!chunk || (chunk >= 33 && chunk <= 2048)) &&
           depth >= 1 && depth <= 5 && ctx >= 1 && ctx <= 1048576;
}

// Only look for the matching local Nano Code checkpoint. Don't search
// the working directory, download weights, or select another family's head.
inline std::string local_dflash2(bool prefer_packed) {
    namespace fs = std::filesystem;
    const char* data = std::getenv("STRATA_DATA_DIR");
    const char* home = std::getenv("HOME");
    fs::path root;
    if (data && *data) root = data;
    else if (home && *home) root = fs::path(home) / "Strata-data";
    if (!root.is_absolute()) return {};
    for (const auto* id : {"nano-code-c3c0150-q4", "nano-code-c3c0150"}) {
        if (!prefer_packed && std::string(id) != "nano-code-c3c0150") continue;
        std::error_code ec;
        const auto dir = root / "dflash2" / id;
        if (fs::is_regular_file(dir / "model.safetensors", ec)) return dir.string();
    }
    return {};
}

template<class Options, class Config>
bool resolve(Options& opts, const Config& cfg, bool native_text, bool graphs, bool pp8,
             bool cache_requested, bool prefer_packed, std::string& err) {
    const bool disabled = opts.dflash2_dir == "off";
    if (disabled) opts.dflash2_dir.clear();
    const bool nano = cfg.dim == 3072 && cfg.vocab_size == 262144 && cfg.num_blocks() == 40 &&
        cfg.num_residuals == 3 && cfg.num_experts == 512 && cfg.num_experts_per_tok == 10 &&
        cfg.expert_hidden_dim == 4096 && cfg.expert_latent_dim == 768 &&
        cfg.head_dim == 256 && cfg.n_heads == 16 && cfg.n_kv_heads == 1 &&
        cfg.dsa_n_heads == 4 && cfg.dsa_head_dim == 128 && cfg.dsa_topk == 2048;
    const bool compatible = native_text && nano && opts.gpu_ids.size() == 1 &&
        opts.peer_device < 0 && !opts.load_mtp && !opts.lookup_min_match && opts.mmproj_path.empty() &&
        opts.conv_cache_mib <= 0 && !opts.conv_cache_spill_mib && !cache_requested;
    const bool draft_ok = compatible && can_draft(opts.snapshot_budget, opts.elastic,
        opts.kv_resident_tokens, graphs, opts.max_chunk, opts.mtp_depth, opts.max_ctx, pp8);
    if (draft_ok && !disabled && !opts.neural_draft() && opts.dmtp5_head_dir.empty())
        opts.dflash2_dir = local_dflash2(prefer_packed);
    if ((!opts.dflash2_dir.empty() && !opts.dmtp5_path.empty()) ||
        (!opts.dmtp5_head_dir.empty() && opts.dmtp5_path.empty()) ||
        ((opts.df_adaptive || opts.df_copy_first) && opts.dflash2_dir.empty()) ||
        (opts.df_copy_first && opts.mtp_depth != 5)) {
        err = "select one drafter; --df-* requires DFlash2, copy-first requires --mtp-depth 5";
        return false;
    }
    if ((opts.neural_draft() || opts.snapshot_budget) && !compatible) {
        err = "drafts and disk slots require one Ada GPU, native Nano text, no MTP, lookup, RAM cache or target conversions";
        return false;
    }
    if (opts.neural_draft() && !draft_ok) {
        err = "neural drafting needs --chunk auto or 33..2048, --mtp-depth 1..5, --ctx 1..1048576 and no graphs, PP8, elastic/host KV or disk sessions";
        return false;
    }
    return true;
}

inline bool allow_draft(bool loaded, bool sampled, bool history, int depth) {
    return loaded && !sampled && history && depth > 0;
}

// DF13: the pending token has not entered the trunk. Only copy when every
// complete occurrence of this eight-token suffix in the *prompt* agrees.
inline std::vector<int> copy_first(const std::vector<int>& ids, int pending,
                                   int prompt, int cap, int vocab) {
    constexpr int match = 8, width = 5;
    if (cap < width || prompt < match + width || std::size_t(prompt) > ids.size() ||
        pending < 0 || pending >= vocab) return {};
    const int* tail = ids.data() + ids.size() - (match - 1);
    const int* first = nullptr;
    for (int i = 0; i <= prompt - match - width; ++i) {
        if (ids[i + match - 1] != pending ||
            !std::equal(tail, tail + match - 1, ids.data() + i)) continue;
        const int* seq = ids.data() + i + match;
        if (first && !std::equal(first, first + width, seq)) return {};
        first = seq;
    }
    if (!first || std::any_of(first, first + width, [=](int t) { return t < 0 || t >= vocab; })) return {};
    return {first, first + width};
}

// DF20: estimate expected tokens/ms from conditional proposal probabilities.
// Training data are actual draft and target verify times, not acceptance rules.
class DraftCost {
    double draft = 0, verify[7]{};

    static void update(double& ema, double ms) {
        if (ms > 0) ema = ema > 0 ? 0.8 * ema + 0.2 * ms : ms;
    }
    double cost(int n) const {
        if (verify[n] > 0) return verify[n];
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int points = 0;
        for (int i = 1; i <= 6; ++i) {
            if (verify[i] <= 0) continue;
            sx += i; sy += verify[i]; sxx += i * i; sxy += i * verify[i]; ++points;
        }
        if (points == 0) return 0;
        if (points == 1) return sy * n / sx;
        const double slope = std::max(0., (points * sxy - sx * sy) / (points * sxx - sx * sx));
        return std::max(0., (sy - slope * sx) / points) + slope * n;
    }
public:
    void observe_draft(double ms) { update(draft, ms); }
    void observe_verify(int n, double ms) {
        if (n >= 1 && n <= 6) update(verify[n], ms);
    }
    int choose(const float* probs, int depth) const {
        depth = std::clamp(depth, 0, 5);
        if (draft <= 0 || cost(1) <= 0) return depth;
        int best_k = 0;
        double best = 1 / (draft + cost(1)), reach = 1, expected = 1;
        for (int k = 1; k <= depth; ++k) {
            reach *= probs[k - 1];
            expected += reach;
            const double rate = expected / (draft + cost(k + 1));
            if (rate > best) { best = rate; best_k = k; }
        }
        return best_k;
    }
};
} // namespace nc_full
