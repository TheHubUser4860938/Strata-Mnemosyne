// engine/src/nemochonk/tests/test_sm89_toggles.cpp - Part A1 regression tests
// for the SM89 toggle parser (nc_toggles.cuh).
//
// The toggle singleton parses the environment exactly once, so each case runs
// in its own process: the binary first unsets every STRATA_NC_SM89_* key, applies
// the case's env, then reads nc_sm89_toggles() and asserts the resolved struct.
// Run: test_sm89_toggles <case>   (exit != 0 on failure)
#include "../nc_toggles.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

const char* kKeys[] = {
    "STRATA_NC_SM89_FAST", "STRATA_NC_SM89_HUGEPAGE", "STRATA_NC_SM89_L2",
    "STRATA_NC_SM89_LDCS", "STRATA_NC_SM89_MAXL1", "STRATA_NC_SM89_DETERMINISTIC",
    "STRATA_NC_SM89_DENSE_Q8", "STRATA_NC_SM89_DENSE_Q8_HEAD", "STRATA_NC_SM89_IDX_FP8",
    "STRATA_NC_SM89_THREAD_PIN", "STRATA_NC_SM89_PIN", "STRATA_NC_SM89_SPLITK",
    "STRATA_NC_SM89_GRP_CAP_TC", "STRATA_NC_SM89_GRP_CAP_BASE", "STRATA_NC_SM89_FP8GEMM",
    "STRATA_NC_SM89_FP8_BN", "STRATA_NC_SM89_FP8_STAGES", "STRATA_NC_SM89_VRAM_ALLOWANCE_MIB",
    "STRATA_NC_SM89_GDP_Q8", "STRATA_NC_SM89_PREQUANT_A",
    "STRATA_NC_SM89_KCOPY", "STRATA_NC_SM89_CPU_ZEROCOPY", "STRATA_NC_SM89_BF16_SPLITK",
    "STRATA_NC_SM89_L2_SCRATCH", "STRATA_NC_SM89_PCIE_MIN_EXP_TOKS",
    "STRATA_NC_SM89_COLD_BUFS", "STRATA_NC_SM89_COLD_FIRST", "STRATA_NC_SM89_SPARE_PROMO",
};

int g_fails = 0;
void chk(const char* what, long got, long want) {
    if (got != want) {
        std::printf("FAIL %s: got %ld want %ld\n", what, got, want);
        ++g_fails;
    }
}

void setenv_kv(const char* kv) {
    // "KEY=value" (value may be empty)
    const char* eq = std::strchr(kv, '=');
    char key[64];
    const size_t n = static_cast<size_t>(eq - kv);
    std::memcpy(key, kv, n);
    key[n] = '\0';
    ::setenv(key, eq + 1, 1);
}

}  // namespace

int main(int argc, char** argv) {
    const char* kase = (argc > 1) ? argv[1] : "defaults";
    for (const char* k : kKeys) {
        ::unsetenv(k);
        char legacy[64];
        std::snprintf(legacy, sizeof(legacy), "STRATA_SM89_%s", k + 15);
        ::unsetenv(legacy);
    }

    auto S = [](const char* kv) { setenv_kv(kv); };

    if (std::strcmp(kase, "limits") == 0) {
        S("STRATA_NC_SM89_GRP_CAP_BASE=4294967295");
        S("STRATA_NC_SM89_VRAM_ALLOWANCE_MIB=999999999999999999999");
        S("STRATA_SM89_GDP_Q8=full");
        S("STRATA_SM89_DENSE_Q8=1");
        S("STRATA_SM89_IDX_FP8=1");
    } else if (std::strcmp(kase, "fast0") == 0) {
        S("STRATA_NC_SM89_FAST=0");
    } else if (std::strcmp(kase, "fast_false") == 0) {
        S("STRATA_NC_SM89_FAST=false");
    } else if (std::strcmp(kase, "fast_prefix") == 0) {
        S("STRATA_NC_SM89_FAST=0x");  // unrecognized -> warn + default (fast=1)
    } else if (std::strcmp(kase, "vram_empty") == 0) {
        S("STRATA_NC_SM89_VRAM_ALLOWANCE_MIB=");
    } else if (std::strcmp(kase, "vram_garbage") == 0) {
        S("STRATA_NC_SM89_VRAM_ALLOWANCE_MIB=abc");
    } else if (std::strcmp(kase, "vram_partial") == 0) {
        S("STRATA_NC_SM89_VRAM_ALLOWANCE_MIB=1024x");
    } else if (std::strcmp(kase, "vram_valid") == 0) {
        S("STRATA_NC_SM89_VRAM_ALLOWANCE_MIB=1024");
    } else if (std::strcmp(kase, "vram_zero") == 0) {
        S("STRATA_NC_SM89_VRAM_ALLOWANCE_MIB=0");
    } else if (std::strcmp(kase, "fp8gemm_1") == 0) {
        S("STRATA_NC_SM89_FP8GEMM=1");
    } else if (std::strcmp(kase, "fp8gemm_2") == 0) {
        S("STRATA_NC_SM89_FP8GEMM=2");
    } else if (std::strcmp(kase, "fp8gemm_3") == 0) {
        S("STRATA_NC_SM89_FP8GEMM=3");
    } else if (std::strcmp(kase, "fp8gemm_w1w2") == 0) {
        S("STRATA_NC_SM89_FP8GEMM=w1w2");
    } else if (std::strcmp(kase, "fp8gemm_fast0_explicit") == 0) {
        S("STRATA_NC_SM89_FAST=0");
        S("STRATA_NC_SM89_FP8GEMM=1");  // explicit value wins over FAST=0
    } else if (std::strcmp(kase, "fp8gemm_garbage") == 0) {
        S("STRATA_NC_SM89_FP8GEMM=bogus");  // unrecognized -> like unset (fast?3:0)
    } else if (std::strcmp(kase, "prefix_det") == 0) {
        S("STRATA_NC_SM89_DETERMINISTIC=10");  // must NOT read as true
        S("STRATA_NC_SM89_IDX_FP8=10");
    } else if (std::strcmp(kase, "splitk_garbage") == 0) {
        S("STRATA_NC_SM89_SPLITK=2x");  // trailing garbage -> warn + default 1
    } else if (std::strcmp(kase, "splitk_2") == 0) {
        S("STRATA_NC_SM89_SPLITK=2");
    } else if (std::strcmp(kase, "pin_prefix") == 0) {
        S("STRATA_NC_SM89_PIN=00");  // unrecognized -> warn + default bg
    } else if (std::strcmp(kase, "pin_sync") == 0) {
        S("STRATA_NC_SM89_PIN=sync");
    } else if (std::strcmp(kase, "gdpq8_full") == 0) {
        S("STRATA_NC_SM89_GDP_Q8=1");
    } else if (std::strcmp(kase, "gdpq8_wo") == 0) {
        S("STRATA_NC_SM89_GDP_Q8=wo");
    } else if (std::strcmp(kase, "gdpq8_garbage") == 0) {
        S("STRATA_NC_SM89_GDP_Q8=bogus");  // unrecognized -> warn + OFF (defaults)
    } else if (std::strcmp(kase, "kcopy_on") == 0) {
        S("STRATA_NC_SM89_KCOPY=1");
        S("STRATA_NC_SM89_CPU_ZEROCOPY=1");
    } else if (std::strcmp(kase, "bf16splitk_2") == 0) {
        S("STRATA_NC_SM89_BF16_SPLITK=2");
    } else if (std::strcmp(kase, "bf16splitk_garbage") == 0) {
        S("STRATA_NC_SM89_BF16_SPLITK=3x");  // unrecognized -> warn + default 1
    } else if (std::strcmp(kase, "l2scratch_on") == 0) {
        S("STRATA_NC_SM89_L2_SCRATCH=1");
    } else if (std::strcmp(kase, "spare2_on") == 0) {
        S("STRATA_NC_SM89_SPARE_PROMO=2");
    } else if (std::strcmp(kase, "cmeasure_on") == 0) {
        S("STRATA_NC_SM89_PCIE_MIN_EXP_TOKS=32");
        S("STRATA_NC_SM89_COLD_BUFS=3");
        S("STRATA_NC_SM89_COLD_FIRST=1");
    } else if (std::strcmp(kase, "legacy_alias") == 0) {
        S("STRATA_SM89_KCOPY=1");            // legacy spelling (no STRATA_NC_ prefix)
        S("STRATA_NC_SM89_L2_SCRATCH=1");    // canonical spelling
    } else if (std::strcmp(kase, "defaults") != 0) {
        std::printf("unknown case %s\n", kase);
        return 2;
    }

    const Sm89Toggles& t = nc_sm89_toggles();
    nc_sm89_toggles_print();
    if (std::strcmp(kase, "limits") == 0) {
        chk("grp_cap_base", t.grp_cap_base, 0);
        chk("vram_allowance_mib", t.vram_allowance_mib, 768);
        chk("legacy GDP conversion", t.gdp_q8_scope, Sm89Toggles::GDP_Q8_OFF);
        chk("legacy dense conversion", t.dense_q8, 0);
        chk("legacy index conversion", t.idx_fp8, 0);
    }

    if (std::strcmp(kase, "defaults") == 0 || std::strcmp(kase, "vram_empty") == 0 ||
        std::strcmp(kase, "vram_garbage") == 0 || std::strcmp(kase, "vram_partial") == 0 ||
        std::strcmp(kase, "fast_prefix") == 0 || std::strcmp(kase, "pin_prefix") == 0 ||
        std::strcmp(kase, "gdpq8_garbage") == 0) {
        // Shared "all defaults" expectations (fast_prefix/pin_prefix fall back
        // to defaults after warning).
        chk("fast", t.fast, 1);
        chk("hugepage", t.hugepage, 1);
        chk("l2", t.l2, 1);
        chk("ldcs", t.ldcs, 1);
        chk("dense_q8", t.dense_q8, 0);
        chk("dense_head", t.dense_head, 0);
        chk("gdp_q8_scope", t.gdp_q8_scope, Sm89Toggles::GDP_Q8_OFF);
        chk("fp8gemm_raw", t.fp8gemm_raw, 3);
        chk("splitk", t.splitk, 1);
        chk("pin_mode", t.pin_mode, Sm89Toggles::PIN_BG);
        chk("vram_allowance_mib", t.vram_allowance_mib, 768);
    }
    if (std::strcmp(kase, "fast0") == 0 || std::strcmp(kase, "fast_false") == 0) {
        chk("fast", t.fast, 0);
        chk("hugepage", t.hugepage, 0);  // struct must match print() (&& fast)
        chk("l2", t.l2, 0);
        chk("ldcs", t.ldcs, 0);          // unset follows FAST
        chk("dense_q8", t.dense_q8, 0);
        chk("fp8gemm_raw", t.fp8gemm_raw, 0);
    }
    if (std::strcmp(kase, "vram_valid") == 0) chk("vram", t.vram_allowance_mib, 1024);
    if (std::strcmp(kase, "vram_zero") == 0) chk("vram", t.vram_allowance_mib, 0);
    if (std::strcmp(kase, "fp8gemm_1") == 0) chk("fp8gemm", t.fp8gemm_raw, 1);
    if (std::strcmp(kase, "fp8gemm_2") == 0) chk("fp8gemm", t.fp8gemm_raw, 2);
    if (std::strcmp(kase, "fp8gemm_3") == 0) chk("fp8gemm", t.fp8gemm_raw, 3);
    if (std::strcmp(kase, "fp8gemm_w1w2") == 0) chk("fp8gemm", t.fp8gemm_raw, 3);
    if (std::strcmp(kase, "fp8gemm_fast0_explicit") == 0) chk("fp8gemm", t.fp8gemm_raw, 1);
    if (std::strcmp(kase, "fp8gemm_garbage") == 0) chk("fp8gemm", t.fp8gemm_raw, 3);
    if (std::strcmp(kase, "prefix_det") == 0) {
        chk("deterministic", t.deterministic, 0);
        chk("idx_fp8", t.idx_fp8, 0);
    }
    if (std::strcmp(kase, "splitk_garbage") == 0) chk("splitk", t.splitk, 1);
    if (std::strcmp(kase, "splitk_2") == 0) chk("splitk", t.splitk, 2);
    if (std::strcmp(kase, "pin_sync") == 0) chk("pin_mode", t.pin_mode, Sm89Toggles::PIN_SYNC);
    if (std::strcmp(kase, "gdpq8_full") == 0) chk("gdp_q8_scope", t.gdp_q8_scope, Sm89Toggles::GDP_Q8_FULL);
    if (std::strcmp(kase, "gdpq8_wo") == 0) chk("gdp_q8_scope", t.gdp_q8_scope, Sm89Toggles::GDP_Q8_WO);
    if (std::strcmp(kase, "legacy_alias") == 0) { chk("kcopy", t.kcopy, 1); chk("l2_scratch", t.l2_scratch, 1); }
    if (std::strcmp(kase, "kcopy_on") == 0) {
        chk("kcopy", t.kcopy, 1);
        chk("cpu_zerocopy", t.cpu_zerocopy, 1);
    }
    if (std::strcmp(kase, "defaults") == 0) {
        chk("kcopy", t.kcopy, 0);
        chk("cpu_zerocopy", t.cpu_zerocopy, 0);
        chk("bf16_splitk", t.bf16_splitk, 1);
    }
    if (std::strcmp(kase, "bf16splitk_2") == 0) chk("bf16_splitk", t.bf16_splitk, 2);
    if (std::strcmp(kase, "bf16splitk_garbage") == 0) chk("bf16_splitk", t.bf16_splitk, 1);
    if (std::strcmp(kase, "l2scratch_on") == 0) chk("l2_scratch", t.l2_scratch, 1);
    if (std::strcmp(kase, "spare2_on") == 0) chk("spare_promo", t.spare_promo, 2);
    if (std::strcmp(kase, "defaults") == 0) chk("spare_promo", t.spare_promo, 0);
    if (std::strcmp(kase, "cmeasure_on") == 0) {
        chk("pcie_min_exp_toks", t.pcie_min_exp_toks, 32);
        chk("cold_bufs", t.cold_bufs, 3);
        chk("cold_first", t.cold_first, 1);
    }
    if (std::strcmp(kase, "defaults") == 0) {
        chk("pcie_min_exp_toks", t.pcie_min_exp_toks, 8);
        chk("cold_bufs", t.cold_bufs, 2);
        chk("cold_first", t.cold_first, 0);
    }
    if (std::strcmp(kase, "defaults") == 0) chk("l2_scratch", t.l2_scratch, 0);

    std::printf("[toggles:%s] %s\n", kase, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
