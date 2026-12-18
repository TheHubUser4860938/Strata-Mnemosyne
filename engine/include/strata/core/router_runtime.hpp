// include/strata/core/router_runtime.hpp - the runtime top-k and the normalization selector of the MoE router
// (--active-experts / --router-norm-cal).  Header-only atomics in the pattern of tail_skip_default.hpp: generate.cpp
// resolves them once at start-up (before the CUDA graph captures, like the native_* switches) and the router kernels
// read them at launch.  topk 0 means "unset: the compiled geometry's n_expert_used"; the norm flag is 1 for the
// Eq.4 denominator (the sum of the top-k_train exponentials) and 0 for the selected-sum renormalisation.  ktrain is
// the model's own expert count the Eq.4 denominator sums (0 = unset: the norm flag then has nothing to do and the
// selected-sum renormalisation stands).
#pragma once

#include <atomic>

namespace strata::core {

inline std::atomic<int> g_router_topk_runtime{0};
inline std::atomic<int> g_router_norm_runtime{0};
inline std::atomic<int> g_router_ktrain{0};

inline void set_router_topk_runtime(int topk, int norm_token_alpha, int k_train) {
    g_router_topk_runtime.store(topk, std::memory_order_relaxed);
    g_router_norm_runtime.store(norm_token_alpha, std::memory_order_relaxed);
    g_router_ktrain.store(k_train, std::memory_order_relaxed);
}

inline int router_topk_runtime() { return g_router_topk_runtime.load(std::memory_order_relaxed); }
inline int router_norm_runtime() { return g_router_norm_runtime.load(std::memory_order_relaxed); }
inline int router_ktrain() { return g_router_ktrain.load(std::memory_order_relaxed); }

// --active-experts / --router-norm-cal (Eq.4 of arXiv:2612.13386 "Watch Your Norms"): when the norm is on, the
// kernels select k_sel = max(k, k_train) ranks so the denominator can sum the top-k_train probabilities (the
// trained-scale renormalisation), and emit only the first k.  kt is the rank the denominator stops at; 0 leaves
// every kernel on ggml's selected-sum renormalisation.  generate.cpp's resolve sets both atomics before any
// launch; an unset k_train (0) also leaves the norm off, so the tests' direct calls are untouched.  Shared by the
// decode router (kernels/cuda/router_top10.cu) and the prompt router (prefill/kernels.cu): one split, one meaning.
inline void eq4_split(int k, int& k_sel, int& kt) {
    k_sel = k;
    kt = 0;
    if (router_norm_runtime() != 0) {
        const int kt_raw = router_ktrain();
        if (kt_raw > 0) {
            k_sel = k > kt_raw ? k : kt_raw;
            kt = k_sel < kt_raw ? k_sel : kt_raw;
        }
    }
}

}  // namespace strata::core
