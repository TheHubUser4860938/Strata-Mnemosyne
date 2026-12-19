#pragma once
// Phase 8 (#2): frozen SM89 toggle table. Every STRATA_SM89_* env is parsed
// exactly once here (previously 19 ad-hoc getenv sites with inconsistent
// polarity). Helpers read the struct; nc_sm89_toggles_print() dumps the
// resolved values at load so A/B runs are unambiguous.

#include <cstdlib>
#include <cstdio>
#include <cstring>

struct Sm89Toggles {
    bool fast = true;            // FAST=0 disables the Phase-3 set
    bool hugepage = true;        // HUGEPAGE=0 off (effective && fast)
    bool l2 = true;              // L2=0 off (effective && fast)
    bool ldcs = true;            // LDCS=0 off; unset follows FAST
    bool maxl1 = true;           // MAXL1=0 off
    bool deterministic = false;  // DETERMINISTIC=1 on
    bool dense_q8 = false;       // effective: !(DENSE_Q8=0) && fast
    bool dense_head = true;      // DENSE_Q8_HEAD=0 off (raw; gated by dense_q8)
    bool idx_fp8 = false;        // IDX_FP8=1 on
    bool thread_pin = false;     // THREAD_PIN=1 pin miss-pool workers to physical cores
    enum PinMode { PIN_BG, PIN_SYNC, PIN_OFF } pin_mode = PIN_BG;
    int splitk = 1;              // SPLITK 2|4 else 1
    int grp_cap_tc = 64;         // GRP_CAP_TC >0 else 64
    int grp_cap_base = 0;        // GRP_CAP_BASE >0 else 0 (=derived)
    int fp8gemm_raw = 3;         // FP8GEMM 0|w1|w2 (device gate applied in kernels)
    int fp8_bn = 128;            // FP8_BN 64 else 128
    int fp8_stages = 3;          // FP8_STAGES 2|4 else 3
    long vram_allowance_mib = 768; // VRAM_ALLOWANCE_MIB >=0 override
};

inline const Sm89Toggles& nc_sm89_toggles()
{
    static const Sm89Toggles t = []() {
        Sm89Toggles v;
        auto env = [](const char* n) { return std::getenv(n); };
        auto is0 = [&](const char* n) { const char* e = env(n); return e && e[0] == '0'; };
        auto is1 = [&](const char* n) { const char* e = env(n); return e && e[0] == '1'; };
        v.fast = !is0("STRATA_SM89_FAST");
        v.hugepage = !is0("STRATA_SM89_HUGEPAGE");
        v.l2 = !is0("STRATA_SM89_L2");
        v.ldcs = env("STRATA_SM89_LDCS") ? !is0("STRATA_SM89_LDCS") : v.fast;
        v.maxl1 = !is0("STRATA_SM89_MAXL1");
        v.deterministic = is1("STRATA_SM89_DETERMINISTIC");
        v.dense_q8 = !is0("STRATA_SM89_DENSE_Q8") && v.fast;
        v.dense_head = !is0("STRATA_SM89_DENSE_Q8_HEAD");
        v.idx_fp8 = is1("STRATA_SM89_IDX_FP8");
        v.thread_pin = is1("STRATA_SM89_THREAD_PIN");
        if (const char* pe = env("STRATA_SM89_PIN")) {
            if (std::strcmp(pe, "sync") == 0) v.pin_mode = Sm89Toggles::PIN_SYNC;
            else if (pe[0] == '0') v.pin_mode = Sm89Toggles::PIN_OFF;
        }
        { const int n = env("STRATA_SM89_SPLITK") ? std::atoi(env("STRATA_SM89_SPLITK")) : 1;
          v.splitk = (n == 2 || n == 4) ? n : 1; }
        { const int n = env("STRATA_SM89_GRP_CAP_TC") ? std::atoi(env("STRATA_SM89_GRP_CAP_TC")) : 64;
          v.grp_cap_tc = n > 0 ? n : 64; }
        { const int n = env("STRATA_SM89_GRP_CAP_BASE") ? std::atoi(env("STRATA_SM89_GRP_CAP_BASE")) : 0;
          v.grp_cap_base = n > 0 ? n : 0; }
        if (const char* e = env("STRATA_SM89_FP8GEMM")) {
            if (e[0] == '0') v.fp8gemm_raw = 0;
            else if (std::strcmp(e, "w1") == 0) v.fp8gemm_raw = 1;
            else if (std::strcmp(e, "w2") == 0) v.fp8gemm_raw = 2;
            else v.fp8gemm_raw = v.fast ? 3 : 0;
        } else {
            v.fp8gemm_raw = v.fast ? 3 : 0;
        }
        { const char* e = env("STRATA_SM89_FP8_BN");
          v.fp8_bn = (e && std::atoi(e) == 64) ? 64 : 128; }
        { const int n = env("STRATA_SM89_FP8_STAGES") ? std::atoi(env("STRATA_SM89_FP8_STAGES")) : 3;
          v.fp8_stages = (n == 2 || n == 4) ? n : 3; }
        if (const char* e = env("STRATA_SM89_VRAM_ALLOWANCE_MIB")) {
            const long n = std::strtol(e, nullptr, 10);
            if (n >= 0) v.vram_allowance_mib = n;
        }
        return v;
    }();
    return t;
}

inline void nc_sm89_toggles_print()
{
    const Sm89Toggles& t = nc_sm89_toggles();
    std::fprintf(stderr,
        "[nc] sm89 toggles: fast=%d hugepage=%d l2=%d ldcs=%d maxl1=%d pin=%s det=%d "
        "dense_q8=%d head=%d idx_fp8=%d tpin=%d splitk=%d grp_tc=%d grp_base=%d fp8gemm=%d "
        "fp8_bn=%d fp8_stages=%d vrallow_mib=%ld\n",
        (int)t.fast, (int)(t.fast && t.hugepage), (int)(t.fast && t.l2), (int)t.ldcs,
        (int)t.maxl1, t.pin_mode == Sm89Toggles::PIN_SYNC ? "sync"
                      : t.pin_mode == Sm89Toggles::PIN_OFF ? "off" : "bg",
        (int)t.deterministic, (int)t.dense_q8, (int)t.dense_head, (int)t.idx_fp8, (int)t.thread_pin,
        t.splitk, t.grp_cap_tc, t.grp_cap_base, t.fp8gemm_raw, t.fp8_bn,
        t.fp8_stages, t.vram_allowance_mib);
}
