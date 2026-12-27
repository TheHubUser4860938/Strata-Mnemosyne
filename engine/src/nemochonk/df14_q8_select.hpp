#pragma once
// df14_q8_select.hpp - pure-CPU selection logic for DF14 selective Q8 in NcDFlash2.
//
// This header has no CUDA dependency so test_df14_q8_select.cpp can compile
// and run it with a host compiler. nc_dflash2.cuh includes it; when the
// coordinator integrates DF14 into the engine tree, this file must sit next
// to nc_dflash2.cuh in engine/src/nemochonk/.
//
// Modes (DF14_Q8):
//   unset       -> Legacy: the original STRATA_NC_DF2_Q8 behaviour, unchanged.
//   "mlp"       -> quantize only the 15 per-layer MLP matrices
//                  (mlp.gate_proj/up_proj/down_proj x 5 layers).
//   "body"      -> quantize only the 35 matrices used exclusively in the
//                  fixed 16-row draft body: the 15 MLP matrices plus, per
//                  layer, self_attn.q_proj, self_attn.o_proj,
//                  attention_conv.kernel_projection and
//                  mlp_conv.kernel_projection (7 x 5 = 35).
//   anything else (including "", "MLP", "all", "1") -> fail closed at load.
//
// In mlp/body modes fc.weight, every self_attn.k_proj/v_proj and every
// candidate_selector.* tensor stay BF16. Selected tensors dispatch only
// through the fused Q8G64 N=16 kernel: there is no dequantize-to-scratch
// path and no BF16 workspace is allocated for them.
//
// Conflict rule: DF14_Q8 set to a valid value while
// STRATA_NC_DF2_Q8 parses (atoi) nonzero is a conflict and fails closed.

#include <cstddef>
#include <cstdlib>
#include <string>

namespace strata::nemochonk::df14_q8 {

enum class Mode { Legacy = 0, Mlp, Body };

struct Selection {
    Mode mode = Mode::Legacy;
    bool ok = true;
    bool legacy_q8 = false; // STRATA_NC_DF2_Q8 nonzero (original atoi semantics)
    bool df14_set = false;
    std::string error;      // set iff !ok
};

inline bool legacy_env_on(const char* legacy_env) {
    return legacy_env && std::atoi(legacy_env) != 0;
}

// df14_env / legacy_env are the raw getenv() results (nullptr when unset).
inline Selection parse(const char* df14_env, const char* legacy_env) {
    Selection s;
    s.legacy_q8 = legacy_env_on(legacy_env);
    if (!df14_env) {
        s.mode = Mode::Legacy;
        return s;
    }
    s.df14_set = true;
    const std::string v(df14_env);
    if (v == "mlp" || v == "body") {
        if (s.legacy_q8) {
            s.ok = false;
            s.error = std::string("NcDFlash2: DF14_Q8=") + v +
                      " conflicts with STRATA_NC_DF2_Q8=" +
                      (legacy_env ? legacy_env : "") +
                      " (both set); unset STRATA_NC_DF2_Q8 or DF14_Q8";
            return s;
        }
        s.mode = (v == "mlp") ? Mode::Mlp : Mode::Body;
        s.legacy_q8 = false;
        return s;
    }
    s.ok = false;
    s.error = std::string("NcDFlash2: invalid DF14_Q8='") + v +
              "' (expected 'mlp', 'body', or unset)";
    return s;
}

enum class Scope { Never, Mlp, BodyOnly };

inline bool ends_with(const std::string& s, const char* suffix) {
    const std::string suf(suffix);
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
inline bool starts_with(const std::string& s, const char* prefix) {
    const std::string pre(prefix);
    return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
}

// Full safetensors tensor name -> selective-Q8 scope. This is the single
// classifier used both by the loader (nc_dflash2.cuh) and the CPU tests.
inline Scope scope_for_name(const char* name) {
    if (!name) return Scope::Never;
    const std::string n(name);
    if (n.empty()) return Scope::Never;
    if (n == "fc.weight") return Scope::Never;                        // ingest, variable rows
    if (starts_with(n, "candidate_selector.")) return Scope::Never;  // selector stays BF16
    if (ends_with(n, ".self_attn.k_proj.weight") ||
        ends_with(n, ".self_attn.v_proj.weight")) return Scope::Never; // also ingest
    if (ends_with(n, ".mlp.gate_proj.weight") ||
        ends_with(n, ".mlp.up_proj.weight") ||
        ends_with(n, ".mlp.down_proj.weight")) return Scope::Mlp;
    if (ends_with(n, ".self_attn.q_proj.weight") ||
        ends_with(n, ".self_attn.o_proj.weight") ||
        ends_with(n, ".attention_conv.kernel_projection.weight") ||
        ends_with(n, ".mlp_conv.kernel_projection.weight")) return Scope::BodyOnly;
    return Scope::Never; // norms, conv base kernels, q/k norms, everything else
}

inline bool name_selected(Mode mode, const char* name) {
    const Scope sc = scope_for_name(name);
    if (mode == Mode::Mlp) return sc == Scope::Mlp;
    if (mode == Mode::Body) return sc == Scope::Mlp || sc == Scope::BodyOnly;
    return false; // Legacy never selects by name; see want_quantize.
}

// Number of tensors a selective mode must quantize for n_layers layers.
inline size_t expected_count(Mode mode, int n_layers) {
    if (mode == Mode::Mlp) return (size_t)3 * (size_t)(n_layers > 0 ? n_layers : 0);
    if (mode == Mode::Body) return (size_t)7 * (size_t)(n_layers > 0 ? n_layers : 0);
    return 0;
}

// Loader decision for one tensor of n elements.
// allow_q8 is the per-call-site master switch (false for the selector
// codebooks in the original code). Legacy reproduces the original rule
// exactly: allow_q8 && legacy STRATA_NC_DF2_Q8 && n >= 2^20 && n % 64 == 0.
// Selective modes add the name scope and drop the 2^20 floor; a selected
// tensor that is not a multiple of 64 falls back to BF16 at load and the
// post-load coverage check in nc_dflash2.cuh then fails closed on the
// count/shape mismatch.
inline bool want_quantize(Mode mode, bool legacy_q8, bool allow_q8,
                          const char* name, size_t n) {
    if (!allow_q8) return false;
    if (mode == Mode::Legacy)
        return legacy_q8 && n >= ((size_t)1 << 20) && (n % 64) == 0;
    return name_selected(mode, name) && (n % 64) == 0;
}

// Preconditions for launching the fused k_df2_gemm_q8_g64_n16 kernel.
// The kernel hardcodes 16 token rows; each lane loads 16 int8 weights
// (one int4) per 512-wide K step and one fp32 scale per 64 weights, so
// K_in must be a multiple of 512 (which implies 64) and every row must
// be 16-byte aligned (cudaMalloc base + K multiple of 16). The stored
// element count must be exactly M_out * K_in: the GEMM weight is
// row-major [M_out, K_in] with scale row stride K_in/64.
inline bool fused_dispatch_ok(int block_size, int n_tok, int m_out, int k_in,
                              size_t stored_elems, bool has_scale,
                              std::string* why) {
    auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    if (block_size != 16)
        return fail("block_size is not 16 (fused Q8G64 kernel is hardcoded to 16 rows)");
    if (n_tok != 16)
        return fail("N_tok is not 16 (fused Q8G64 kernel requires the 16-row draft body)");
    if (m_out <= 0)
        return fail("M_out <= 0");
    if (k_in <= 0 || (k_in % 512) != 0)
        return fail("K_in is not a positive multiple of 512 (fused Q8G64 kernel step)");
    if (!has_scale)
        return fail("missing fp32 scale pointer for quantized weight");
    if (stored_elems != (size_t)m_out * (size_t)k_in)
        return fail("stored element count != M_out*K_in for quantized weight");
    return true;
}

} // namespace strata::nemochonk::df14_q8
