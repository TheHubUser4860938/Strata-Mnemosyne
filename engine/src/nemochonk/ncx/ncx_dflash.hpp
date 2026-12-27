#pragma once
// The NCX binding supports the packed Nano Code body only. The donor also
// accepts other precision modes: don't let it silently convert a different pack.
#include "ncx_pack.hpp"
#include "../../image/vae/safetensors_lite.hpp"
#include "../df15_q4.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>

namespace ncx::df {
constexpr int local_window = 4096, global_window = 16384;
constexpr int max_context = 1048576, max_depth = 5;
constexpr int target_mixers[] = {0, 10, 19, 29, 39};

// Convert trained mixer ordinals to NCX sublayer IDs once, from the
// actual pack. FFN-only sublayers do not advance the mixer count. Tap 4
// is the completed target's final normalized readout, not another mixer.
inline bool target_taps(const Pack& pack, std::array<int, 4>& layers) {
    const auto* arch = pack.manifest.get("architecture");
    const auto* tier = pack.manifest.get("tier");
    if (pack.is_gguf || !arch || arch->str != "nemochonk_mistral5_nano_95b_a7b" ||
        !tier || tier->str != "ultra" || pack.layer_ids.size() != 44 ||
        pack.n_experts != 512 || pack.moe_ids.size() != 28 || pack.experts.size() != 28 * 512) return false;
    for (const char* name : {"tok_embeddings.weight", "output.weight"}) {
        const auto* t = pack.find(name);
        if (!t || t->code != C_S8_K || t->shape != std::vector<int64_t>{262144, 3072} ||
            t->bytes != matrix_bytes(C_S8_K, 262144, 3072)) return false;
    }
    int mixer = 0, previous = -1;
    for (int lid : pack.layer_ids) {
        if (lid <= previous) return false;
        previous = lid;
        if (pack.find("layers." + std::to_string(lid) + ".attention_norm.weight")) {
            for (int i = 0; i < 4; ++i)
                if (mixer == target_mixers[i] + 1) layers[i] = lid;
            ++mixer;
        }
    }
    return mixer == 40;
}

// Each layer's known contiguous suffix is [lo,end). Rewinding a full ring
// does not bring back the rows overwritten by the discarded tokens.
struct History {
    int local_lo = 0, global_lo = 0, end = 0;
    void clear(int start) { local_lo = global_lo = end = start; }
    void rewind(int pos) {
        if (pos > end) { clear(pos); return; }
        local_lo = std::min(local_lo, pos);
        global_lo = std::min(global_lo, pos);
        end = pos;
    }
    bool append(int start, int rows) {
        if (start != end || start < 0 || rows <= 0 || rows > max_context - start) return false;
        end += rows;
        local_lo = std::max(local_lo, end - local_window);
        global_lo = std::max(global_lo, end - global_window);
        return true;
    }
    bool ready(int pos) const {
        return pos > 0 && end == pos && local_lo <= std::max(0, pos - local_window)
               && global_lo <= std::max(0, pos - global_window);
    }
};

inline size_t snapshot_bytes(int pos) {
    // Four sliding layers and one global layer, separate BF16 K and V.
    return size_t(4 * std::min(pos, local_window) + std::min(pos, global_window)) * 2 * 1024 * sizeof(uint16_t);
}

inline bool resolve_dir(const char* value, const char* home, std::string& dir) {
    dir.clear();
    if (!value || std::string(value) == "0") return true;
    if (std::string(value) == "1") {
        if (!home || !std::filesystem::path(home).is_absolute()) return false;
        dir = std::string(home) + "/Strata-data/dflash2/nano-code-c3c0150-q4";
    } else {
        if (!std::filesystem::path(value).is_absolute()) return false;
        dir = value;
    }
    return true;
}

inline bool valid_config(const std::string& text) {
    Json j;
    std::string err;
    if (!json_parse(text.data(), text.size(), j, err)) return false;
    const auto number = [](const Json& o, const char* key, double n) {
        const auto* p = o.get(key);
        return p && p->type == Json::Num && p->num == n;
    };
    const auto string = [](const Json& o, const char* key, const char* s) {
        const auto* p = o.get(key);
        return p && p->type == Json::Str && p->str == s;
    };
    const auto* d = j.get("dflash_config");
    const auto* types = j.get("layer_types");
    const auto* no_rope = j.get("no_rope_layers");
    const auto* taps = d ? d->get("target_layer_ids") : nullptr;
    if (!taps || taps->arr.size() != 5 || !types || types->arr.size() != 5 ||
        !no_rope || no_rope->arr.size() != 1 || no_rope->arr[0].num != 4) return false;
    for (int i = 0; i < 5; ++i) {
        if (taps->arr[i].type != Json::Num || taps->arr[i].num != target_mixers[i] ||
            types->arr[i].str != (i == 4 ? "full_attention" : "sliding_attention")) return false;
    }
    return string(j, "dtype", "bfloat16") && string(j, "hidden_act", "silu") &&
           number(j, "hidden_size", 3072) && number(j, "intermediate_size", 12288) &&
           number(j, "num_attention_heads", 24) && number(j, "num_key_value_heads", 8) &&
           number(j, "head_dim", 128) && number(j, "num_target_layers", 40) &&
           number(j, "num_hidden_layers", 5) && number(j, "sliding_window", local_window) &&
           number(j, "max_position_embeddings", max_context) && number(j, "rms_norm_eps", 1e-6) &&
           number(j, "rope_theta", 10000) && number(j, "vocab_size", 262144) &&
           number(j, "draft_vocab_size", 262144) && number(j, "eos_token_id", 2) &&
           string(*d, "tap_mode", "block_readout") && number(*d, "block_size", 16) &&
           number(*d, "mask_token_id", 999) && number(*d, "selector_rank", 256) &&
           number(*d, "selector_top_k", 32) && number(*d, "conv_group_size", 16) && number(*d, "conv_kernel_size", 4);
}

inline bool valid_layout(const strata::image::StFile& file, uint64_t bytes) {
    if (file.tensors.size() != 81 || file.data_start > bytes) return false;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    auto tensor = [&](const std::string& name, const std::vector<int64_t>& shape, bool packed = false) {
        auto it = file.tensors.find(name + (packed ? ".df15_q4_g64" : ""));
        if (it == file.tensors.end()) return false;
        const auto& t = it->second;
        size_t n = 1;
        for (auto d : shape) n *= d;  // constants below, not dimensions from the file
        namespace q4 = strata::nemochonk::df15_q4;
        const size_t size = packed ? q4::packed_bytes(n) + q4::scale_count(n) * sizeof(float) : 2 * n;
        if (t.begin > t.end || t.end - t.begin != size || t.end > bytes - file.data_start) return false;
        spans.emplace_back(t.begin, t.end);
        return packed ? t.dtype == "U8" && t.shape == std::vector<int64_t>{int64_t(size)}
                      : t.dtype == "BF16" && t.shape == shape;
    };
    if (!tensor("fc.weight", {3072,15360}) || !tensor("hidden_norm.weight", {3072}) || !tensor("norm.weight", {3072}) ||
        !tensor("candidate_selector.hidden_projection.weight", {256,3072}) ||
        !tensor("candidate_selector.predecessor_codebook", {262144,256}) ||
        !tensor("candidate_selector.successor_codebook", {262144,256})) return false;
    for (int i = 0; i < 5; ++i) {
        const auto base = "layers." + std::to_string(i) + ".";
        if (!tensor(base + "input_layernorm.weight", {3072}) || !tensor(base + "post_attention_layernorm.weight", {3072}) ||
            !tensor(base + "self_attn.q_norm.weight", {128}) || !tensor(base + "self_attn.k_norm.weight", {128}) ||
            !tensor(base + "self_attn.k_proj.weight", {1024,3072}) || !tensor(base + "self_attn.v_proj.weight", {1024,3072}) ||
            !tensor(base + "self_attn.q_proj.weight", {3072,3072}, true) || !tensor(base + "self_attn.o_proj.weight", {3072,3072}, true) ||
            !tensor(base + "mlp.gate_proj.weight", {12288,3072}, true) || !tensor(base + "mlp.up_proj.weight", {12288,3072}, true) ||
            !tensor(base + "mlp.down_proj.weight", {3072,12288}, true)) return false;
        for (auto conv : {"attention_conv.", "mlp_conv."})
            if (!tensor(base + conv + "base_kernel", {2,4,3072}) ||
                !tensor(base + conv + "kernel_projection.weight", {1536,3072}, true)) return false;
    }
    std::sort(spans.begin(), spans.end());
    uint64_t next = 0;
    for (auto span : spans) {
        if (span.first != next) return false;
        next = span.second;
    }
    return next == bytes - file.data_start;
}

inline bool validate_dir(const std::string& dir, std::string& err) {
    const auto cfg = dir + "/config.json", model = dir + "/model.safetensors";
    std::error_code ec;
    if (std::filesystem::file_size(cfg, ec) > 65536 || ec) { err = "missing or oversized config.json"; return false; }
    std::ifstream config(cfg);
    if (!config || !valid_config(std::string(std::istreambuf_iterator<char>(config), {}))) {
        err = "expected the Nano Code block-readout configuration"; return false;
    }
    strata::image::StFile file;
    err = strata::image::st_read_header(model, file);
    if (!err.empty()) return false;
    if (!valid_layout(file, std::filesystem::file_size(model, ec)) || ec) {
        err = "expected 35 DF15 Q4-G64 matrices and 46 BF16 tensors with the Nano Code geometry"; return false;
    }
    return true;
}
}  // namespace ncx::df
