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

}  // namespace strata::core
