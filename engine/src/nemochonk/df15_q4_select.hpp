#pragma once
// df15_q4_select.hpp - unified env parsing for DF15 (DF14 Q8 controls kept,
// DF15 Q4 added), on top of the unchanged df14_q8_select.hpp classifier.
//
// Modes (quantization is mutually exclusive; more than one selector set to
// an active value fails closed at load, before any tensor is read):
//   DF15_Q4 unset, DF14_Q8 unset
//       -> Q4 body, except legacy STRATA_NC_DF2_Q8 (atoi nonzero).
//   DF15_Q4 = "off" with Q8 unset -> original BF16.
//   DF15_Q4 unset, DF14_Q8 = "mlp" | "body"
//       -> DF14 selective Q8 (15 / 35 tensors), unchanged from DF14.
//          Combined with legacy nonzero: fail closed (DF14 rule).
//   DF15_Q4 = "mlp" | "body", DF14_Q8 unset, legacy off
//       -> DF15 selective Q4 (same 15 / 35 name scope as DF14):
//          packed signed 4-bit, group 64, one fp32 scale per group,
//          fused N=16 dispatch only, no dequantize scratch.
//   DF15_Q4 set to anything else (including "", "MLP", "all", "1")
//       -> fail closed.
//   DF15_Q4 = mlp|body together with DF14_Q8 set at all (even ""), or with
//   legacy STRATA_NC_DF2_Q8 nonzero -> fail closed naming both variables.
//
// In every selective mode (Q8 or Q4) fc.weight, all self_attn.k_proj /
// v_proj weights and all candidate_selector.* tensors stay BF16. The name
// scope itself (Scope / name_selected / expected_count) is df14_q8's,
// reached here through df14_tier(): Q4Mlp shares the Mlp tier with Q8Mlp
// and Q4Body shares the Body tier with Q8Body. The loader keeps Q8 and Q4
// counters and maps strictly separate (see nc_dflash2.cuh).

#include <cstddef>
#include <string>

#include "df14_q8_select.hpp"

namespace strata::nemochonk::df15_q4 {

enum class Mode { Legacy = 0, Q8Mlp, Q8Body, Q4Mlp, Q4Body };

struct Selection {
    Mode mode = Mode::Legacy;
    bool ok = true;
    bool legacy_q8 = false; // only meaningful (and only true) in Legacy mode
    bool df15_set = false;
    bool df14_set = false;
    std::string error;      // set iff !ok
};

// df15_env / df14_env / legacy_env are the raw getenv() results
// (nullptr when unset). DF14/legacy parsing semantics are df14_q8::parse's.
inline Selection parse(const char* df15_env, const char* df14_env, const char* legacy_env) {
    Selection s;
    const bool legacy_on = df14_q8::legacy_env_on(legacy_env);
    if (df15_env) {
        s.df15_set = true;
        const std::string v(df15_env);
        if (v != "mlp" && v != "body" && v != "off") {
            s.ok = false;
            s.error = std::string("NcDFlash2: invalid DF15_Q4='") + v +
                      "' (expected 'mlp', 'body', 'off', or unset)";
            return s;
        }
        if (df14_env) {
            s.ok = false;
            s.error = std::string("NcDFlash2: DF15_Q4=") + v +
                      " conflicts with DF14_Q8=" + df14_env +
                      " (both set); unset DF14_Q8 or DF15_Q4";
            return s;
        }
        if (legacy_on) {
            s.ok = false;
            s.error = std::string("NcDFlash2: DF15_Q4=") + v +
                      " conflicts with STRATA_NC_DF2_Q8=" +
                      (legacy_env ? legacy_env : "") +
                      " (both set); unset STRATA_NC_DF2_Q8 or DF15_Q4";
            return s;
        }
        s.mode = v == "off" ? Mode::Legacy : (v == "mlp" ? Mode::Q4Mlp : Mode::Q4Body);
        s.legacy_q8 = false;
        return s;
    }
    if (df14_env) {
        s.df14_set = true;
        const df14_q8::Selection d = df14_q8::parse(df14_env, legacy_env);
        if (!d.ok) {
            s.ok = false;
            s.error = d.error;
            s.legacy_q8 = d.legacy_q8;
            return s;
        }
        s.legacy_q8 = d.legacy_q8;
        switch (d.mode) {
            case df14_q8::Mode::Mlp:  s.mode = Mode::Q8Mlp;  break;
            case df14_q8::Mode::Body: s.mode = Mode::Q8Body; break;
            case df14_q8::Mode::Legacy: s.mode = Mode::Legacy; break;
        }
        return s;
    }
    s.mode = legacy_on ? Mode::Legacy : Mode::Q4Body;
    s.legacy_q8 = legacy_on;
    return s;
}

inline bool is_q4(Mode mode) { return mode == Mode::Q4Mlp || mode == Mode::Q4Body; }
inline bool is_q8_selective(Mode mode) { return mode == Mode::Q8Mlp || mode == Mode::Q8Body; }
inline bool is_selective(Mode mode) { return mode != Mode::Legacy; }

// The DF14 scope tier a unified mode quantizes: Q4 and Q8 share tiers.
inline df14_q8::Mode df14_tier(Mode mode) {
    switch (mode) {
        case Mode::Q8Mlp:
        case Mode::Q4Mlp:  return df14_q8::Mode::Mlp;
        case Mode::Q8Body:
        case Mode::Q4Body: return df14_q8::Mode::Body;
        case Mode::Legacy: return df14_q8::Mode::Legacy;
    }
    return df14_q8::Mode::Legacy;
}

inline bool name_selected(Mode mode, const char* name) {
    return df14_q8::name_selected(df14_tier(mode), name);
}

// 3 x n_layers for the mlp tier, 7 x n_layers for the body tier, 0 legacy.
inline size_t expected_count(Mode mode, int n_layers) {
    return df14_q8::expected_count(df14_tier(mode), n_layers);
}

// Loader decisions, kept separate so a Q8-mode tensor can never be routed
// to the Q4 quantizer or vice versa. allow_q8 is the per-call-site master
// switch (false for the selector codebooks); legacy_q8 is the original
// STRATA_NC_DF2_Q8 flag and applies only to the Legacy Q8 path.
inline bool want_quantize_q4(Mode mode, bool allow_q8, const char* name, size_t n) {
    if (!is_q4(mode)) return false;
    return df14_q8::want_quantize(df14_tier(mode), false, allow_q8, name, n);
}
inline bool want_quantize_q8(Mode mode, bool legacy_q8, bool allow_q8,
                             const char* name, size_t n) {
    if (is_q4(mode)) return false;
    return df14_q8::want_quantize(df14_tier(mode), legacy_q8, allow_q8, name, n);
}

// Preconditions for launching the fused k_df2_gemm_q4_g64_n16 kernel: the
// same hard shape contract as DF14's Q8 kernel (16 token rows, one warp per
// output row, each lane loads 16 weights per 512-wide K step), with stored
// sizes counted in elements (the loader's q4map stores element counts, not
// packed bytes). At each step a lane loads 16 codes = 8 packed bytes as one
// uint64_t, so the packed row pointer needs 8-byte alignment: guaranteed
// for a cudaMalloc base when the row stride K_in/2 is a multiple of 8,
// which K_in % 512 == 0 implies. Scales are [M_out, K_in/64] fp32.
inline bool fused_dispatch_ok_q4(int block_size, int n_tok, int m_out, int k_in,
                                 size_t stored_elems, bool has_scale,
                                 std::string* why) {
    auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    if (block_size != 16)
        return fail("block_size is not 16 (fused Q4G64 kernel is hardcoded to 16 rows)");
    if (n_tok != 16)
        return fail("N_tok is not 16 (fused Q4G64 kernel requires the 16-row draft body)");
    if (m_out <= 0)
        return fail("M_out <= 0");
    if (k_in <= 0 || (k_in % 512) != 0)
        return fail("K_in is not a positive multiple of 512 (fused Q4G64 kernel step)");
    if (!has_scale)
        return fail("missing fp32 scale pointer for quantized weight");
    if (stored_elems != (size_t)m_out * (size_t)k_in)
        return fail("stored element count != M_out*K_in for quantized weight");
    return true;
}

} // namespace strata::nemochonk::df15_q4
