#pragma once
// Phase 8 (#2): frozen SM89 toggle table. Every STRATA_NC_SM89_* env is parsed
// exactly once here (the legacy STRATA_SM89_* spelling is still accepted as an alias) (previously 19 ad-hoc getenv sites with inconsistent
// polarity). Helpers read the struct; nc_sm89_toggles_print() dumps the
// resolved values at load so A/B runs are unambiguous.
//
// Part A1 parser rules: empty env values count as unset; booleans accept only
// exact "0"/"false" (off) and "1"/"true" (on); integers must parse in full
// (strtol endptr must land on '\0'). Anything else warns to stderr and falls
// back to the field default instead of silently acting as 0/1 by prefix.

#include <cstdlib>
#include <cstdio>
#include <cstring>

struct Sm89Toggles {
    bool fast = true;            // FAST=0 disables the Phase-3 set
    bool hugepage = true;        // HUGEPAGE=0 off (effective && fast, applied here)
    bool l2 = true;              // L2=0 off (effective && fast, applied here)
    bool ldcs = true;            // LDCS=0 off; unset follows FAST
    bool maxl1 = true;           // MAXL1=0 off
    bool deterministic = false;  // DETERMINISTIC=1 on
    bool dense_q8 = true;        // effective: !(DENSE_Q8=0) && fast (default matches FAST=1)
    bool dense_head = true;      // DENSE_Q8_HEAD=0 off (raw; gated by dense_q8)
    bool idx_fp8 = false;        // IDX_FP8=1 on
    bool prequant_a = false;     // PREQUANT_A: legacy alias; see prequant_a_mode below
    // PREQUANT_A=0|w1|1|both. W1 pre-quant (48 MiB @T=32768, ~32x reuse) is
    // independent of W2 (256 MiB @32768 tasks, ~6x reuse).
    enum PrequantAMode { PREQUANT_A_OFF, PREQUANT_A_W1, PREQUANT_A_BOTH } prequant_a_mode = PREQUANT_A_OFF;
    bool q8_planar = true;       // Q8_PLANAR (default 1 under FAST; FAST=0 -> 0)
    // Phase 3 opt-in experiments (default OFF).
    bool fp8_f16acc = false;     // FP8_F16ACC=1 bounded FP16-acc FP8 MMA
    bool wy_tf32 = false;        // WY_TF32=1 TF32 in GDP WY prefill
    bool mqa_skip_lo = false;    // MQA_SKIP_LO=1 skip residual-lo PV MMA
    bool q8p_imma = false;       // Q8P_IMMA=1 INT8 tensor-core Q8_0_P scaffold/path (off by default)
    // Part B2: GDP-only Q8_0 scope. Default FULL (measured: tg +18%, +20
    // expert slots, KL 0.0025@50k / 0.0052@128k vs FAST=0, gate 0.008).
    enum GdpQ8Scope { GDP_Q8_OFF, GDP_Q8_WO, GDP_Q8_FULL } gdp_q8_scope = GDP_Q8_FULL;  // GDP_Q8=0|wo|1|full
    bool thread_pin = false;     // THREAD_PIN=1 pin miss-pool workers to physical cores
    bool kcopy = false;          // KCOPY=1 on (Part B3: mapped-memory MoE packets, no H2D memcpy)
    bool cpu_zerocopy = false;   // CPU_ZEROCOPY=1 on (Part B3: mapped CPU latent ring read by nc_add_f32)
    bool l2_scratch = false;     // L2_SCRATCH=1 on (Part B7: decode scratch in persisting-L2 arena head)
    int pcie_min_exp_toks = 8;   // PCIE_MIN_EXP_TOKS >=0 (Part C: cold experts with <=N tokens go to CPU pool; measured +10% pp)
    int cold_bufs = 2;           // COLD_BUFS 2|3|4 (Part C: ping-pong staging buffers)
    bool cold_first = false;     // COLD_FIRST=1 on (Part C: queue cold batch 0 before hot experts)
    int spare_promo = 0;         // SPARE_PROMO 0|1|2 spare slots/layer (Part B; 0 = legacy evict-first)
    enum PinMode { PIN_BG, PIN_SYNC, PIN_OFF } pin_mode = PIN_BG;
    int splitk = 1;              // SPLITK 2|4 else 1
    int bf16_splitk = 1;         // BF16_SPLITK 2|4 else 1 (Part B4: narrow-N GEMV)
    int grp_cap_tc = 64;         // GRP_CAP_TC >0 else 64
    int grp_cap_base = 0;        // GRP_CAP_BASE >0 else 0 (=derived)
    int fp8gemm_raw = 3;         // FP8GEMM 0|1(w1)|2(w2)|3(both/w1w2) (device gate in kernels)
    int fp8_bn = 128;            // FP8_BN 64 else 128
    int fp8_stages = 3;          // FP8_STAGES 2|4 else 3
    int fp8_bm = 32;             // FP8_BM 32|64 (64 = BM64/BN64/STAGES3 tile)
    bool fp8_k64 = false;        // FP8_K64=1 opt-in K=64 staging (see Phase 2 notes)
    long vram_allowance_mib = 768; // VRAM_ALLOWANCE_MIB >=0 override
};

inline const Sm89Toggles& nc_sm89_toggles()
{
    static const Sm89Toggles t = []() {
        Sm89Toggles v;
        auto env_nonempty = [](const char* n) -> const char* {
            const char* e = std::getenv(n);
            // Legacy alias: the canonical STRATA_NC_SM89_* prefix supersedes the fork's original STRATA_SM89_*;
            // the old spelling still works when the canonical one is unset or empty.
            if ((!e || e[0] == '\0') && std::strncmp(n, "STRATA_NC_SM89_", 15) == 0) {
                static thread_local char legacy[64];
                std::snprintf(legacy, sizeof(legacy), "STRATA_SM89_%s", n + 15);
                e = std::getenv(legacy);
            }
            return (e && e[0] != '\0') ? e : nullptr;
        };
        auto warn = [](const char* n, const char* e, const char* what) {
            std::fprintf(stderr, "[nc] WARNING: ignoring unrecognized %s='%s' (%s)\n", n, e, what);
        };
        auto parse_bool = [&](const char* n, bool dflt) -> bool {
            const char* e = env_nonempty(n);
            if (!e) return dflt;
            if (std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0) return false;
            if (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0) return true;
            warn(n, e, "expected 0/1/true/false, using default");
            return dflt;
        };
        auto parse_long = [&](const char* n, long dflt) -> long {
            const char* e = env_nonempty(n);
            if (!e) return dflt;
            char* end = nullptr;
            const long val = std::strtol(e, &end, 10);
            if (end == e || end == nullptr || *end != '\0') {
                warn(n, e, "expected a plain integer, using default");
                return dflt;
            }
            return val;
        };
        v.fast = parse_bool("STRATA_NC_SM89_FAST", true);
        v.hugepage = parse_bool("STRATA_NC_SM89_HUGEPAGE", true) && v.fast;
        v.l2 = parse_bool("STRATA_NC_SM89_L2", true) && v.fast;
        v.ldcs = parse_bool("STRATA_NC_SM89_LDCS", v.fast);
        v.maxl1 = parse_bool("STRATA_NC_SM89_MAXL1", true);
        v.deterministic = parse_bool("STRATA_NC_SM89_DETERMINISTIC", false);
        v.dense_q8 = parse_bool("STRATA_NC_SM89_DENSE_Q8", true) && v.fast;
        v.dense_head = parse_bool("STRATA_NC_SM89_DENSE_Q8_HEAD", true);
        v.idx_fp8 = parse_bool("STRATA_NC_SM89_IDX_FP8", false);
        v.q8_planar = parse_bool("STRATA_NC_SM89_Q8_PLANAR", v.fast);
        v.fp8_f16acc = parse_bool("STRATA_NC_SM89_FP8_F16ACC", false);
        v.wy_tf32 = parse_bool("STRATA_NC_SM89_WY_TF32", false);
        v.mqa_skip_lo = parse_bool("STRATA_NC_SM89_MQA_SKIP_LO", false);
        v.q8p_imma = parse_bool("STRATA_NC_SM89_Q8P_IMMA", false);
        // PREQUANT_A: 0/off=false, 1/true/both=both, w1=W1 only. Legacy bool
        // helper `prequant_a` is kept true for w1/both so old call sites that
        // meant "any prequant" stay correct; new sites use prequant_a_mode.
        v.prequant_a_mode = Sm89Toggles::PREQUANT_A_OFF;
        if (const char* pe = env_nonempty("STRATA_NC_SM89_PREQUANT_A")) {
            if (std::strcmp(pe, "1") == 0 || std::strcmp(pe, "true") == 0 ||
                std::strcmp(pe, "both") == 0) v.prequant_a_mode = Sm89Toggles::PREQUANT_A_BOTH;
            else if (std::strcmp(pe, "w1") == 0) v.prequant_a_mode = Sm89Toggles::PREQUANT_A_W1;
            else if (std::strcmp(pe, "0") == 0 || std::strcmp(pe, "false") == 0 ||
                     std::strcmp(pe, "off") == 0) v.prequant_a_mode = Sm89Toggles::PREQUANT_A_OFF;
            else warn("STRATA_NC_SM89_PREQUANT_A", pe, "expected 0/w1/1/both, using off");
        }
        v.prequant_a = v.prequant_a_mode != Sm89Toggles::PREQUANT_A_OFF;
        v.gdp_q8_scope = Sm89Toggles::GDP_Q8_FULL;  // unset -> FULL (measured default-on, Part B2)
        if (const char* ge = env_nonempty("STRATA_NC_SM89_GDP_Q8")) {
            if (std::strcmp(ge, "1") == 0 || std::strcmp(ge, "true") == 0 ||
                std::strcmp(ge, "full") == 0) v.gdp_q8_scope = Sm89Toggles::GDP_Q8_FULL;
            else if (std::strcmp(ge, "wo") == 0) v.gdp_q8_scope = Sm89Toggles::GDP_Q8_WO;
            else if (std::strcmp(ge, "0") == 0 || std::strcmp(ge, "false") == 0 ||
                     std::strcmp(ge, "off") == 0) v.gdp_q8_scope = Sm89Toggles::GDP_Q8_OFF;
            else warn("STRATA_NC_SM89_GDP_Q8", ge, "expected 0/wo/1/full, using full");
        }
        v.thread_pin = parse_bool("STRATA_NC_SM89_THREAD_PIN", false);
        v.kcopy = parse_bool("STRATA_NC_SM89_KCOPY", false);
        v.cpu_zerocopy = parse_bool("STRATA_NC_SM89_CPU_ZEROCOPY", false);
        v.l2_scratch = parse_bool("STRATA_NC_SM89_L2_SCRATCH", false);
        { const long n = parse_long("STRATA_NC_SM89_PCIE_MIN_EXP_TOKS", 8);
          v.pcie_min_exp_toks = n > 0 ? (int)n : 0; }
        { const long n = parse_long("STRATA_NC_SM89_COLD_BUFS", 2);
          v.cold_bufs = (n == 3 || n == 4) ? (int)n : 2; }
        v.cold_first = parse_bool("STRATA_NC_SM89_COLD_FIRST", false);
        { const long n = parse_long("STRATA_NC_SM89_SPARE_PROMO", 0);
          v.spare_promo = (n == 1 || n == 2) ? (int)n : 0; }
        if (const char* pe = env_nonempty("STRATA_NC_SM89_PIN")) {
            if (std::strcmp(pe, "sync") == 0) v.pin_mode = Sm89Toggles::PIN_SYNC;
            else if (std::strcmp(pe, "0") == 0 || std::strcmp(pe, "off") == 0) v.pin_mode = Sm89Toggles::PIN_OFF;
            else if (std::strcmp(pe, "bg") == 0 || std::strcmp(pe, "1") == 0 ||
                     std::strcmp(pe, "true") == 0) v.pin_mode = Sm89Toggles::PIN_BG;
            else warn("STRATA_NC_SM89_PIN", pe, "expected bg/sync/off, using bg");
        }
        { const long n = parse_long("STRATA_NC_SM89_SPLITK", 1);
          v.splitk = (n == 2 || n == 4) ? (int)n : 1; }
        { const long n = parse_long("STRATA_NC_SM89_BF16_SPLITK", 1);
          v.bf16_splitk = (n == 2 || n == 4) ? (int)n : 1; }
        { const long n = parse_long("STRATA_NC_SM89_GRP_CAP_TC", 64);
          // Phase 0.3: TC grouped kernels use s_toks/s_wts[64]; clamp here so
          // no caller can overflow them. (Validated value is the clamped one.)
          v.grp_cap_tc = n > 0 ? (int)(n < 64 ? n : 64) : 64; }
        { const long n = parse_long("STRATA_NC_SM89_GRP_CAP_BASE", 0);
          v.grp_cap_base = n > 0 ? (int)n : 0; }
        // FP8GEMM: an explicit value (0|1|2|3, w1, w2, w1w2, both) always wins,
        // even under FAST=0; unset/empty/unrecognized falls back to fast?3:0.
        v.fp8gemm_raw = v.fast ? 3 : 0;
        if (const char* e = env_nonempty("STRATA_NC_SM89_FP8GEMM")) {
            if (std::strcmp(e, "0") == 0) v.fp8gemm_raw = 0;
            else if (std::strcmp(e, "1") == 0 || std::strcmp(e, "w1") == 0) v.fp8gemm_raw = 1;
            else if (std::strcmp(e, "2") == 0 || std::strcmp(e, "w2") == 0) v.fp8gemm_raw = 2;
            else if (std::strcmp(e, "3") == 0 || std::strcmp(e, "w1w2") == 0 ||
                     std::strcmp(e, "both") == 0) v.fp8gemm_raw = 3;
            else warn("STRATA_NC_SM89_FP8GEMM", e, "expected 0/1/2/3/w1/w2/w1w2/both, using default");
        }
        { const long n = parse_long("STRATA_NC_SM89_FP8_BN", 128);
          v.fp8_bn = (n == 64) ? 64 : 128; }
        { const long n = parse_long("STRATA_NC_SM89_FP8_STAGES", 3);
          v.fp8_stages = (n == 2 || n == 4) ? (int)n : 3; }
        { const long n = parse_long("STRATA_NC_SM89_FP8_BM", 32);
          v.fp8_bm = (n == 64) ? 64 : 32; }
        v.fp8_k64 = parse_bool("STRATA_NC_SM89_FP8_K64", false);
        { const long n = parse_long("STRATA_NC_SM89_VRAM_ALLOWANCE_MIB", 768);
          v.vram_allowance_mib = (n >= 0) ? n : 768; }
        return v;
    }();
    return t;
}

inline void nc_sm89_toggles_print()
{
    const Sm89Toggles& t = nc_sm89_toggles();
    std::fprintf(stderr,
        "[nc] sm89 toggles: fast=%d hugepage=%d l2=%d ldcs=%d maxl1=%d pin=%s det=%d "
        "dense_q8=%d head=%d idx_fp8=%d preq=%d gdpq8=%s tpin=%d kcopy=%d zerocopy=%d l2scr=%d pcie_min=%d coldbufs=%d coldfirst=%d spare=%d splitk=%d bf16sk=%d grp_tc=%d grp_base=%d fp8gemm=%d "
        "fp8_bn=%d fp8_stages=%d vrallow_mib=%ld q8planar=%d preq_a=%s fp8bm=%d fp8k64=%d "
        "fp8f16acc=%d wytf32=%d mqasklo=%d q8pimma=%d\n",
        (int)t.fast, (int)t.hugepage, (int)t.l2, (int)t.ldcs,
        (int)t.maxl1, t.pin_mode == Sm89Toggles::PIN_SYNC ? "sync"
                      : t.pin_mode == Sm89Toggles::PIN_OFF ? "off" : "bg",
        (int)t.deterministic, (int)t.dense_q8, (int)t.dense_head, (int)t.idx_fp8, (int)t.prequant_a,
        t.gdp_q8_scope == Sm89Toggles::GDP_Q8_FULL ? "full"
                      : t.gdp_q8_scope == Sm89Toggles::GDP_Q8_WO ? "wo" : "off", (int)t.thread_pin,
        (int)t.kcopy, (int)t.cpu_zerocopy, (int)t.l2_scratch,
        t.pcie_min_exp_toks, t.cold_bufs, (int)t.cold_first, t.spare_promo,
        t.splitk, t.bf16_splitk, t.grp_cap_tc, t.grp_cap_base, t.fp8gemm_raw, t.fp8_bn,
        t.fp8_stages, t.vram_allowance_mib, (int)t.q8_planar,
        t.prequant_a_mode == Sm89Toggles::PREQUANT_A_BOTH ? "both"
            : t.prequant_a_mode == Sm89Toggles::PREQUANT_A_W1 ? "w1" : "off",
        t.fp8_bm, (int)t.fp8_k64, (int)t.fp8_f16acc, (int)t.wy_tf32, (int)t.mqa_skip_lo, (int)t.q8p_imma);
}
