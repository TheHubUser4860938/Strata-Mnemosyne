// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#ifdef NEMOCHONK_FULL
#include "nc_dflash2.cuh"
#include "nc_dmtp5_load.hpp"
#include "nc_full_draft.hpp"
#include "ncx/ncx_kernels.hpp"
#include "third_party/zstd-dec/common/xxhash.h"
#endif
#ifdef NC_ADA
#include "nc_k23.hpp"
#include "nc_edit_pp8.hpp"
#include "nc_ram_cache.hpp"
#include "nc_toggles.cuh" // Phase 8: frozen toggle table
#else
#include "nc_ram_cache.hpp"
#include "nc_edit_pp8.hpp"
#endif  // NC_ADA
#include "nc_elastic.hpp"
#define NC_MMPROJ_STB_IMPL
#include "nc_mmproj.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#ifdef NC_ADA
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>
#include <cstdlib>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#else
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>
#endif  // NC_ADA
#include <unordered_map>
#include <unordered_set>

namespace strata::nemochonk {

// Tensor-core (nvcuda::wmma) kernels exist only for NVIDIA sm_80+. HIP reports gfx906 as "sm_90" (major 9), so a plain
// sm_version >= 80 check would select kernels that are compiled out (empty bodies) on HIP: always false there.
static inline bool nc_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 80;
#endif
}


#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

#ifdef NC_ADA
// --- Phase 3.1a: huge-page + pinned host expert arenas (STRATA_NC_SM89_FAST) ---
// Master toggle STRATA_NC_SM89_FAST=0 disables every Phase 3 sm_89 fast path
// (A/B testing). STRATA_NC_SM89_HUGEPAGE=0 disables just this arena treatment.
inline bool nc_sm89_fast_enabled() { return nc_sm89_toggles().fast; }
inline bool nc_sm89_hugepage_enabled()
{
    return nc_sm89_toggles().fast && nc_sm89_toggles().hugepage;
}
inline bool nc_sm89_l2_enabled()
{
    return nc_sm89_toggles().fast && nc_sm89_toggles().l2;
}
inline bool nc_moe_deterministic_enabled()
{
    // Opt-in only for now: batched-W2 determinism alone does not make greedy
    // runs bit-identical (grouped-prefill atomics + placement timing remain).
    return nc_sm89_toggles().deterministic;
}
inline bool nc_dense_q8_enabled()
{
    return nc_sm89_toggles().dense_q8;
}
struct NcHostArenaDeleter {
    bool pinned = false;
    void operator()(uint8_t* p) const
    {
        if (!p) return;
#if defined(__linux__) && !defined(STRATA_USE_HIP)
        if (pinned) cudaHostUnregister(p);
#endif
        std::free(p);
    }
};
// 2 MiB-aligned arena allocation. With STRATA_NC_SM89_FAST: MADV_HUGEPAGE
// (advisory) + cudaHostRegister, so LRU promotions H2D directly from the
// arena (no staging-ring memcpy) and CPU-resident expert reads run on
// transparent huge pages. Any failure falls back to a plain pageable
// allocation (previous behavior). Caller owns via NcHostArenaDeleter.
inline uint8_t* nc_host_arena_alloc(size_t bytes, int dev_id, bool& pinned_out)
{
    pinned_out = false;
    void* p = nullptr;
    if (nc_sm89_hugepage_enabled() && bytes > 0) {
        if (posix_memalign(&p, 2ull << 20, bytes) == 0 && p) {
            // NOTE: MADV_HUGEPAGE is applied by the background pinning thread
            // after the fill faults pages in.
#if !defined(STRATA_USE_HIP)
            // Registration timing via STRATA_NC_SM89_PIN: "sync" = here, "0" = never, unset/
            // "bg" = deferred to the background pinning thread (default;
            // promotions use the pinned fast path per-arena as it lands).
            if (nc_sm89_toggles().pin_mode == Sm89Toggles::PIN_SYNC) {
#if defined(__linux__)
                (void)madvise(p, bytes, MADV_HUGEPAGE);
#endif
                (void)cudaSetDevice(dev_id);
                if (cudaHostRegister(p, bytes, cudaHostRegisterDefault) == cudaSuccess) {
                    pinned_out = true;
                } else {
                    (void)cudaGetLastError(); // clear sticky error for the caller
                }
            }
#endif
        }
    }
    if (!p) p = std::malloc(bytes ? bytes : 1);
    return static_cast<uint8_t*>(p);
}

// Phase 3.7+: quantize BF16 [N,K] (K%32==0) to Q8_0 blocks (FP16 scale + int8x32).
static void nc_quantize_q8_0_host(const uint16_t* bf16, uint8_t* out, int64_t N, int64_t K)
{
    const int64_t nblk = N * (K / 32);
    for (int64_t b = 0; b < nblk; ++b) {
        const uint16_t* row = bf16 + b * 32;
        float amax = 0.f;
        for (int j = 0; j < 32; ++j)
            amax = std::fmax(amax, std::fabs(host_bf16_to_f32(row[j])));
        uint8_t* blk = out + b * 34;
        if (amax <= 0.f) {
            blk[0] = blk[1] = 0;
            std::memset(blk + 2, 0, 32);
            continue;
        }
        const __half sc_h = __float2half(amax / 127.f);
        uint16_t sc_bits;
        std::memcpy(&sc_bits, &sc_h, 2);
        std::memcpy(blk, &sc_bits, 2);
        const float scale = __half2float(sc_h);
        const float inv = 1.f / scale;
        for (int j = 0; j < 32; ++j) {
            int q = (int)std::lrint(host_bf16_to_f32(row[j]) * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            blk[2 + j] = (uint8_t)(int8_t)q;
        }
    }
}

// Planar Q8_0_P: same quantizer, separate planes (qs[N*K] int8, scales[N*(K/32)] fp16).
static void nc_quantize_q8_0p_host(const uint16_t* bf16, uint8_t* qs, uint16_t* scales, int64_t N, int64_t K)
{
    const int64_t nblk = N * (K / 32);
    for (int64_t b = 0; b < nblk; ++b) {
        const uint16_t* row = bf16 + b * 32;
        float amax = 0.f;
        for (int j = 0; j < 32; ++j)
            amax = std::fmax(amax, std::fabs(host_bf16_to_f32(row[j])));
        uint8_t* q8 = qs + b * 32;
        if (amax <= 0.f) {
            scales[b] = 0;
            std::memset(q8, 0, 32);
            continue;
        }
        const __half sc_h = __float2half(amax / 127.f);
        uint16_t sc_bits;
        std::memcpy(&sc_bits, &sc_h, 2);
        scales[b] = sc_bits;
        const float scale = __half2float(sc_h);
        const float inv = 1.f / scale;
        for (int j = 0; j < 32; ++j) {
            int q = (int)std::lrint(host_bf16_to_f32(row[j]) * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            q8[j] = (uint8_t)(int8_t)q;
        }
    }
}

#endif  // NC_ADA
struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
#ifdef NC_ADA
    std::unique_ptr<uint8_t, NcHostArenaDeleter> host_arena;
    size_t host_arena_bytes = 0;
    bool host_arena_pinned = false; // Phase 3.1a: cudaHostRegister succeeded
#else
    std::unique_ptr<uint8_t[]> host_arena;
    size_t host_arena_bytes = 0;
#endif  // NC_ADA
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0; permanently pinned, no host RAM copy)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    uint64_t lru_clock = 0;
    uint64_t heat_rows = 0;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    cudaEvent_t promo_ev = nullptr;
#ifdef NC_ADA
    // Part B spare-slot promotion: copies land in spare slots first; the
    // victim is evicted only at commit (D2D spare->victim), so the victim
    // stays servable during the long H2D copy. promo_slots[] holds spare
    // indices while promo_from_spare is set.
    uint8_t* d_spare_pool = nullptr;
    int spare_slots = 0;
    bool promo_from_spare = false;
    uint64_t promo_safe_ts = 0;
    uint8_t* spare_slot_base(int idx, const ExpertBytes& eb) const {
        return d_spare_pool + (size_t)idx * eb.total();
    }
#endif  // NC_ADA

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const { return d_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;
#ifdef NC_ADA
    uint8_t*       idx_k_fp8 = nullptr;   // Phase 6 (c2): E4M3 idx-K cache (STRATA_NC_SM89_IDX_FP8=1)
    float*         idx_k_scale = nullptr; // per-row E4M3 scale
#endif  // NC_ADA
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcVmmRange idx_vmm;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
};

#ifdef NEMOCHONK_FULL
#include "nc_dmtp5_weights.inc"
#endif

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

#ifdef NC_ADA
// Item G: hard cap on MoE intermediate rows alive at once (d_moe_inter =
// kMaxMoeInterTasks * I * 2B = 256 MiB regardless of --chunk).
constexpr int kMaxMoeInterTasks = 32768;

#endif  // NC_ADA
struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_TASKS = 64;
    GpuExpertGroup groups[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int SINGLE_D2H_MAX_T = 6;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    void* d_cublas_ws = nullptr;
    std::vector<void*> allocs;
#ifdef NC_ADA
    size_t total_requested = 0; // Phase 4: sum of dev_alloc bytes (analytic slot sizing)
#endif  // NC_ADA

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    void*          d_gdp_wy = nullptr;       // Exact FP32 WY chunked GDP prefill scratch (aliased to d_fp8_deq when large enough)
    size_t         gdp_wy_bytes = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=4 DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    // Ping-pong PCIe staging buffers for GPU prefill of cold host-RAM experts (sm_80+, auto-gated by H2D BW)
#ifdef NC_ADA
    static constexpr int COLD_STAGE_BUFS = 4;  // capacity; g.cold_bufs_n (toggle, default 2) selects active count
    int cold_bufs_n = 2;
#else
    static constexpr int COLD_STAGE_BUFS = 2;
#endif  // NC_ADA
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    int             cold_stage_min_t = 512;
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS] = {};
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS] = {};
#ifdef NC_ADA
    cudaEvent_t     ev_cold_install[COLD_STAGE_BUFS] = {};  // Part B: D2D cold-install completion per staging buf
#endif  // NC_ADA

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;
#ifdef NC_ADA
    // Phase 3.2: contiguous GDP SSM-state arena (one L2 persisting window).
    uint8_t* d_gdp_arena = nullptr;
    size_t gdp_arena_bytes = 0;
    size_t gdp_arena_off = 0;
    size_t gdp_arena_stride = 0;
    // Part B7: decode-sized hot scratch carved FIRST in the arena (offset 0,
    // always inside the persisting window). Swapped in per small chunk.
    float* d_streams_l2 = nullptr;
    float* d_latent_accum_l2 = nullptr;
    __nv_bfloat16* d_latent_in_l2 = nullptr;
    __nv_bfloat16* d_latent_normed_l2 = nullptr;
    // Phase 3.3b: shared-expert grouped-FP8 scratch (1 group + identity ids).
    GpuExpertGroup* d_shared_grp = nullptr;
    int32_t* d_identity_ids = nullptr;
    float* d_moe_partials = nullptr; // Phase 3.4+ deterministic W2 partials [cap][L] (Part A5)
    int moe_partials_cap = 0;        // allocated task rows of d_moe_partials
#endif  // NC_ADA

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
#ifdef NC_ADA
    size_t         d_idx_scores_elems = 0;   // float elements (fast-indexer tile fit)
    size_t         d_attn_split_o_elems = 0; // same-stream staging space before attention
    NcKvStage      kv_stage_scratch;         // empty template; aliases routed MoE scratch
    bool           kv_stage_reported = false;
#endif  // NC_ADA
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
#ifndef NC_ADA
#ifndef STRATA_USE_HIP
    NcKvStage kv_stage;
    bool kv_stage_reported = false;
#endif
#endif  // NC_ADA

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & H2D task/group packet rings!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    int             task_pkt_cur = 0;
    GpuGroupPacket* d_group_pkt = nullptr;
    GpuGroupPacket* h_group_pkt = nullptr;
    int             group_pkt_cur = 0;
#ifdef NC_ADA
    // Part B3 KCOPY: mapped-memory packet rings (device pointers into host
    // allocations); kernels read packets over PCIe, no H2D memcpy.
    GpuTaskPacket*  d_task_pkt_mapped = nullptr;
    GpuGroupPacket* d_group_pkt_mapped = nullptr;
    bool            pkts_mapped = false;
    cudaEvent_t     ev_router = nullptr;
    cudaEvent_t     ev_router_lat = nullptr;  // deferred latent_in D2H (prefill)
#else
    cudaEvent_t     ev_router = nullptr;
#endif  // NC_ADA

    // --cuda-graph: one executable graph per (block, T, GDP-history, q8) decode / verify segment; keys whose capture
    // failed run eagerly from then on.
    std::unordered_map<uint64_t, cudaGraphExec_t> seg_graphs;
    std::unordered_set<uint64_t> seg_graph_bad;
    // MTP verify rollback descriptors of this GPU's GDP blocks (built on the first rollback)
    NcRollbackDesc* d_rb_desc = nullptr;
    int    n_rb_desc = 0;
    size_t rb_max_bytes = 0;
    cudaEvent_t     ev_h2d_groups = nullptr;
    bool            h2d_groups_pending = false;
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
#ifdef NC_ADA
    float*         d_latent_cpu_ring_mapped[CPU_OUT_RING] = {};  // Part B3 CPU_ZEROCOPY device pointers
    // STRATA_NC_CPU_SIGNAL (upstream 6acfac9b2): mapped flag the CPU pool
    // raises; the GPU stream waits on it instead of a host spin-wait.
    uint32_t*      h_cpu_flag = nullptr;
    uint32_t*      d_cpu_flag = nullptr;
    uint32_t*      d_cpu_flag_to = nullptr;
    uint32_t       cpu_flag_seq = 0;
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;
    // STRATA_NC_PROFILE=1 GPU event pool (created lazily, destroyed in free_all).
    static constexpr int PROF_MAX_EVENTS = 8192;
    cudaEvent_t      prof_events[PROF_MAX_EVENTS] = {};
    uint8_t          prof_tags[PROF_MAX_EVENTS] = {};  // stage*2 + is_start
    int              prof_count = 0;
    bool             prof_init = false;
    bool             prof_overflow = false;
    // Phase 2.2: lazily-sized compact CPU-miss gather/scatter buffers.
    __nv_bfloat16* d_latent_gather_bf16 = nullptr;
    int32_t*       d_uniq_toks = nullptr;
    size_t         gather_cap_elems = 0;
    size_t         uniq_cap = 0;
#else
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;
#endif  // NC_ADA

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    std::vector<DsaCache*> elastic_dsas;
    int kv_mapped_tokens = 0;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
#ifdef NC_ADA
        const size_t bytes = count * sizeof(T);
        total_requested += bytes; // Phase 4: analytic slot sizing
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(bytes / (1024 * 1024)) +
#else
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
#endif  // NC_ADA
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (int i = 0; i < COLD_STAGE_BUFS; ++i) {
            if (ev_cold_copy[i])    { cudaEventDestroy(ev_cold_copy[i]); ev_cold_copy[i] = nullptr; }
            if (ev_cold_compute[i]) { cudaEventDestroy(ev_cold_compute[i]); ev_cold_compute[i] = nullptr; }
            if (h_cold_stage[i])    { cudaFreeHost(h_cold_stage[i]); h_cold_stage[i] = nullptr; }
            if (h_cold_groups[i])   { cudaFreeHost(h_cold_groups[i]); h_cold_groups[i] = nullptr; }
            if (h_cold_tok[i])      { cudaFreeHost(h_cold_tok[i]); h_cold_tok[i] = nullptr; }
            if (h_cold_wt[i])       { cudaFreeHost(h_cold_wt[i]); h_cold_wt[i] = nullptr; }
            d_cold_stage[i] = nullptr; d_cold_groups[i] = nullptr;
            d_cold_tok[i] = nullptr; d_cold_wt[i] = nullptr;
        }
        cold_stage_slots = 0;
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        elastic_dsas.clear();
        kv_mapped_tokens = 0;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_task_pkt);
        free_host(h_group_pkt);
        free_host(h_router_d2h);
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
#ifdef NC_ADA
            if (i == 0 && h_cpu_flag) { cudaFreeHost(h_cpu_flag); h_cpu_flag = nullptr; d_cpu_flag = d_cpu_flag_to = nullptr; }
#endif  // NC_ADA
            cpu_ring_busy[i] = false;
        }
        for (auto& kv : seg_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        seg_graphs.clear();
        seg_graph_bad.clear();
        if (d_rb_desc) { cudaFree(d_rb_desc); d_rb_desc = nullptr; }
        n_rb_desc = 0;
        rb_max_bytes = 0;
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
#ifdef NC_ADA
        if (ev_router_lat) { cudaEventDestroy(ev_router_lat); ev_router_lat = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        h2d_groups_pending = false;
        if (prof_init) {
            for (int i = 0; i < PROF_MAX_EVENTS; ++i)
                if (prof_events[i]) { cudaEventDestroy(prof_events[i]); prof_events[i] = nullptr; }
            prof_init = false;
            prof_count = 0;
        }
#else
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        h2d_groups_pending = false;
#endif  // NC_ADA
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (d_cublas_ws) { cudaFree(d_cublas_ws); d_cublas_ws = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuGroupPacket* d_group_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;
    GpuGroupPacket* h_group_pkt = nullptr;
    int group_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt); free_host(h_group_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

struct NcEngine::Impl {
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcMmprojEncoder mmproj;
    bool is_gguf = false;
    bool has_mtp_gguf = false;
    std::string mtp_gguf_bpref;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;
    MtpWeights mtp;
#ifdef NEMOCHONK_FULL
    Dmtp5Weights dmtp5;
    NcDFlash2 dflash2;
    nc_full::DraftCost df_cost;
    int df_prompt = 0;
#endif

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    std::vector<float> tok_emb_f32_tmp;
    uint16_t* h_emb_stage = nullptr;       // pinned
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    bool seg_graphs_on = false;     // --cuda-graph / STRATA_NC_CUDA_GRAPH
    bool capturing = false;         // a segment is being captured on the current GPU's stream
    bool defer_final_sync = false;  // MTP verify: forward_tokens leaves the last stream sync to the caller
    // STRATA_NC_EDIT_PP8 route-count snapshot taken by edit_pp8_begin.
    std::vector<std::vector<uint64_t>> edit_pp8_before;
    bool edit_pp8_enabled = false;
#ifdef NC_ADA
    bool k23_enabled = false;
    bool edit_pp8_armed = false;
#endif  // NC_ADA

    // Run `body` (work enqueued on g.stream only, no host waits) as a CUDA graph keyed by `key`: captured on first
    // use, replayed after. A capture that fails (an op that cannot be captured) marks the key and runs eagerly.
    // False only when a graph launch fails: the segment did not run and the caller must stop.
    template <class F>
    bool run_segment(GpuCtx& g, uint64_t key, F&& body, std::string& err) {
        auto it = g.seg_graphs.find(key);
        if (it == g.seg_graphs.end()) {
            if (g.seg_graph_bad.count(key)) { body(); return true; }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cudaError_t e = cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal);
            if (e == cudaSuccess) {
                capturing = true;
                body();
                capturing = false;
                e = cudaStreamEndCapture(g.stream, &graph);
            }
            if (e == cudaSuccess && graph != nullptr) e = cudaGraphInstantiateWithFlags(&exec, graph, 0);   // CUDA 11.8+
            if (graph) cudaGraphDestroy(graph);
            if (e != cudaSuccess || exec == nullptr) {
                cudaGetLastError();
                if (exec) cudaGraphExecDestroy(exec);
                g.seg_graph_bad.insert(key);
                std::fprintf(stderr, "[nc] --cuda-graph: segment %llx not capturable (%s), runs without a graph\n",
                             (unsigned long long)key, cudaGetErrorString(e));
                body();
                return true;
            }
            it = g.seg_graphs.emplace(key, exec).first;
        }
        const cudaError_t le = cudaGraphLaunch(it->second, g.stream);
        if (le != cudaSuccess) {
            err = std::string("--cuda-graph: segment launch failed: ") + cudaGetErrorString(le);
            return false;
        }
        return true;
    }
    std::vector<float> h_spec_logits;      // one verify row of logits for MTP speculative sampling
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int kquant_expert_count = 0;
    int sk_expert_count = 0;
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        uint32_t nl = 0, ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&ne), 4);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0 || (int)nl != n_layers || (int)ne != n_exp) return false;
        out.resize((size_t)n_layers * n_exp);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(uint64_t)));
        return (bool)f;
    }

    static void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data) {
        if (path.empty() || data.size() != (size_t)n_layers * n_exp) return;
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            uint32_t nl = (uint32_t)n_layers, ne = (uint32_t)n_exp;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            f.write(reinterpret_cast<const char*>(&ne), 4);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::shared_ptr<const ram_cache::CheckpointState> state;
    };
    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            const size_t off_b = g.elastic_moe_off[i];
            const int max_sl = g.elastic_moe_max_slots[i];
            const size_t eb_tot = mp->eb.total();
            int new_sl = 0;
            if (mapped_b > off_b && eb_tot > 0) {
                new_sl = (int)std::min<uint64_t>((uint64_t)max_sl, (mapped_b - off_b) / eb_tot);
            }
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    static uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) return 0;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

#ifdef NC_ADA
    // Maps K/V/idx chunks for `tokens` positions. With resident_tokens > 0 (--kv-resident), K/V
    // chunks covering positions < resident_tokens are device-backed (borrowable above) and the
    // rest are host-backed pinned-RAM chunks, so VRAM stays with the experts; the indexer K
    // cache always stays device-backed (the indexer reads every position each token).
    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens, int resident_tokens,
                                  NcStats* stats, bool borrow_experts, size_t reserve_bytes, std::string& err) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const int64_t ck = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t ci = kv_chunks_for_bytes(tokens, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16), gran);
        auto take_fn = [&]() -> uint64_t {
            // During runtime elastic KV growth (stats != nullptr), preserve --vram-reserve-gb headroom
            // for cuBLAS / CUDA runtime by borrowing from elastic_exp_vmm BEFORE draining free VRAM to zero (#10711).
            if (borrow_experts && stats != nullptr && reserve_bytes > 0) {
#else
    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  int resident_tokens, NcStats* stats, size_t reserve_bytes, std::string& err) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const int resident = resident_tokens > 0 ? std::min(tokens, resident_tokens) : tokens;
        const int64_t device_chunks = kv_chunks_for_bytes(resident, kv_row_b, gran);
        const int64_t total_chunks = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t ci = kv_chunks_for_bytes(tokens, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16), gran);
        auto take_fn = [&]() -> uint64_t {
            // During runtime elastic KV growth (stats != nullptr), preserve --vram-reserve-gb headroom
            // for cuBLAS / CUDA runtime by borrowing from elastic_exp_vmm BEFORE draining free VRAM to zero (#10711).
            if (stats != nullptr && reserve_bytes > 0) {
#endif  // NC_ADA
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < reserve_bytes + (size_t)gran) {
                    uint64_t bh = borrow_expert_chunk(g, *stats);
                    if (bh != 0) return bh;
                }
            }
            uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
            if (h != 0) return h;
#ifdef NC_ADA
            return (borrow_experts && stats) ? borrow_expert_chunk(g, *stats) : 0;
        };
        const int resident = resident_tokens > 0 ? std::min(tokens, resident_tokens) : tokens;
        auto map_kv = [&](NcVmmRange& r, int64_t call) -> int {   // 0 ok, 1 device OOM, 2 host-backed failed
            const int64_t dev_ck = kv_chunks_for_bytes(resident, kv_row_b, gran);
            if (!r.map_range(0, std::min(call, dev_ck), take_fn)) return 1;
            if (call > dev_ck && !r.map_range_host(dev_ck, call)) return 2;
            return 0;
        };
        const int kr = map_kv(dc.k_vmm, ck);
        const int vr = kr == 0 ? map_kv(dc.v_vmm, cv) : kr;
        if (kr != 0 || vr != 0) {
            err = (kr == 2 || vr == 2)
                ? "Host-backed KV (--kv-resident) allocation failed on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens (host VMM allocations unsupported here?)"
                : "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        if (!dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
    }

    // Phase 3.2: carve GDP SSM slices from one contiguous per-GPU arena so a
    // single cudaAccessPolicyWindow can persist them in L2 (apply_l2_...).
    // Falls back to individual allocations when disabled or arena exhausted.
    bool carve_gdp_ssm(GpuCtx& g, int gpu_idx, GdpState& gs, const NcConfig& cfg,
                       bool hist, std::string& err)
    {
        const size_t elems = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        if (nc_sm89_l2_enabled()) {
            // Phase 1.2: arena holds ONLY live ssm (+ optional L2 scratch);
            // ssm_hist (6x) is allocated outside the persisting window below.
            const size_t stride =
                ((elems * sizeof(float) + 255) & ~size_t(255));
            if (!g.d_gdp_arena) {
                int cnt = (gpu_idx >= 0 && gpu_idx < (int)gdp_states_per_gpu.size())
                              ? gdp_states_per_gpu[(size_t)gpu_idx] : 0;
                if (cnt <= 0) cnt = cfg.num_gdp_layers;
                g.gdp_arena_bytes = (size_t)cnt * stride;
                size_t scratch_bytes = 0;
                if (nc_sm89_toggles().l2_scratch) {
                    // Part B7: reserve decode scratch (<=64 tokens) at arena
                    // offset 0 so it is always inside the persisting window.
                    constexpr int DEC_TOK = 64;
                    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
                    const size_t sb_streams = align256((size_t)DEC_TOK * cfg.num_residuals * cfg.dim * sizeof(float));
                    const size_t sb_accum = align256((size_t)DEC_TOK * cfg.expert_latent_dim * sizeof(float));
                    const size_t sb_lat = align256((size_t)DEC_TOK * cfg.expert_latent_dim * sizeof(__nv_bfloat16));
                    scratch_bytes = sb_streams + sb_accum + 2 * sb_lat;
                    g.gdp_arena_bytes += scratch_bytes;
                }
                g.d_gdp_arena = g.dev_alloc<uint8_t>(g.gdp_arena_bytes, err);
                if (!g.d_gdp_arena) return false;
                g.gdp_arena_stride = stride;
                g.gdp_arena_off = 0;
                if (scratch_bytes > 0) {
                    constexpr int DEC_TOK = 64;
                    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
                    const size_t sb_streams = align256((size_t)DEC_TOK * cfg.num_residuals * cfg.dim * sizeof(float));
                    const size_t sb_accum = align256((size_t)DEC_TOK * cfg.expert_latent_dim * sizeof(float));
                    const size_t sb_lat = align256((size_t)DEC_TOK * cfg.expert_latent_dim * sizeof(__nv_bfloat16));
                    uint8_t* base = g.d_gdp_arena;
                    g.d_streams_l2 = reinterpret_cast<float*>(base);
                    g.d_latent_accum_l2 = reinterpret_cast<float*>(base + sb_streams);
                    g.d_latent_in_l2 = reinterpret_cast<__nv_bfloat16*>(base + sb_streams + sb_accum);
                    g.d_latent_normed_l2 = reinterpret_cast<__nv_bfloat16*>(base + sb_streams + sb_accum + sb_lat);
                    g.gdp_arena_off = scratch_bytes;
                }
            }
            if (g.gdp_arena_off + stride <= g.gdp_arena_bytes) {
                float* base = reinterpret_cast<float*>(g.d_gdp_arena + g.gdp_arena_off);
                gs.ssm = base;
                g.gdp_arena_off += stride;
                if (hist && !(gs.ssm_hist = g.dev_alloc<float>(6 * elems, err))) return false;
                return true;
            }
        }
        if (!(gs.ssm = g.dev_alloc<float>(elems, err))) return false;
        if (hist && !(gs.ssm_hist = g.dev_alloc<float>(6 * elems, err))) return false;
        return true;
    }

    // Phase 3.2: half the persisting-L2 budget (capped 36 MiB) as set-aside,
    // one access-policy window over the GDP arena on each compute stream.
    void apply_l2_persisting_window()
    {
#if !defined(STRATA_USE_HIP)
        if (!nc_sm89_l2_enabled()) return;
        for (auto& g : gpus) {
            if (!g.d_gdp_arena || g.gdp_arena_bytes == 0 || !g.stream) continue;
            if (cudaSetDevice(g.dev_id) != cudaSuccess) { (void)cudaGetLastError(); continue; }
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, g.dev_id) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            if (!(prop.major == 8 && prop.minor == 9) || prop.persistingL2CacheMaxSize == 0)
                continue;
            // Part B7: with L2_SCRATCH, raise the set-aside to the full 36 MiB
            // cap so the arena-head decode scratch stays resident.
            size_t set_aside = nc_sm89_toggles().l2_scratch
                                   ? prop.persistingL2CacheMaxSize
                                   : prop.persistingL2CacheMaxSize / 2;
            if (set_aside > (36ull << 20)) set_aside = 36ull << 20;
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_aside) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = g.d_gdp_arena;
            attr.accessPolicyWindow.num_bytes =
                std::min<size_t>(g.gdp_arena_bytes, prop.accessPolicyMaxWindowSize);
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            if (cudaStreamSetAttribute(g.stream, cudaStreamAttributeAccessPolicyWindow,
                                       &attr) == cudaSuccess) {
                std::fprintf(stderr,
                             "[nc] L2 persisting window GPU %d: %.1f MiB arena (set-aside %.1f MiB)\n",
                             g.dev_id, g.gdp_arena_bytes / (1024.0 * 1024.0),
                             set_aside / (1024.0 * 1024.0));
            } else {
                (void)cudaGetLastError();
            }
        }
#endif
#else
            return stats ? borrow_expert_chunk(g, *stats) : 0;
        };
        // Round the split up to the next whole mapping. The indexer still
        // reads every position and stays on the device for the entire span.
        if (!dc.k_vmm.map_range(0, device_chunks, take_fn) ||
            !dc.v_vmm.map_range(0, device_chunks, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        if (total_chunks > device_chunks &&
            (!dc.k_vmm.map_range_host(device_chunks, total_chunks) ||
             !dc.v_vmm.map_range_host(device_chunks, total_chunks))) {
            err = "--kv-resident: pinned host VMM allocation or mapping failed on GPU " +
                  std::to_string(g.dev_id) + " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
#endif  // NC_ADA
    }

    // Phase 10 (#3): single span table for the fixed-layout middle section
    // of the session blob (GDP states, last hidden, DSA KV, MTP KV).
    // Serialize emits spans in table order; deserialize walks the same table
    // for offsets - byte layout is identical to the pre-refactor format
    // (header magic/version/config checks remain in deserialize_state).
    struct StateSpan {
        void* dev_ptr = nullptr; // nullptr only for LAST_H when absent
        size_t bytes = 0;
        int gpu_slot = 0;
        enum Kind { GDP_Q, GDP_K, GDP_V, GDP_S, LAST_H, DSA_K, DSA_V, DSA_IDX, MTP_K, MTP_V, MTP_IDX } kind = GDP_Q;
        int index = 0;
    };
    std::vector<StateSpan> build_state_spans(const NcConfig& cfg, int pos, int mtp_pos,
                                             const std::vector<int>& gdp_gpu,
                                             const std::vector<int>& dsa_gpu,
                                             size_t kv_row_b, size_t idx_row_b) const {
        const size_t q_bytes = (size_t)cfg.gdp_q_dim() * 3 * 2;
        const size_t k_bytes = (size_t)cfg.gdp_k_dim() * 3 * 2;
        const size_t v_bytes = (size_t)cfg.gdp_v_dim() * 3 * 2;
        const size_t s_bytes = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * sizeof(float);
        std::vector<StateSpan> spans;
        for (int gi = 0; gi < cfg.num_gdp_layers; ++gi) {
            const auto& gs = gdp_states[(size_t)gi];
            const int slot = (gi < (int)gdp_gpu.size()) ? gdp_gpu[(size_t)gi] : 0;
            spans.push_back({gs.q_conv, q_bytes, slot, StateSpan::GDP_Q, gi});
            spans.push_back({gs.k_conv, k_bytes, slot, StateSpan::GDP_K, gi});
            spans.push_back({gs.v_conv, v_bytes, slot, StateSpan::GDP_V, gi});
            spans.push_back({gs.ssm, s_bytes, slot, StateSpan::GDP_S, gi});
        }
        {
            auto& gl = gpus.back();
            spans.push_back({gl.d_saved_last_h, (size_t)cfg.dim * 2,
                             (int)gpus.size() - 1, StateSpan::LAST_H, 0});
        }
        for (int di = 0; di < cfg.num_dsa_layers; ++di) {
            const auto& dc = dsa_caches[(size_t)di];
            const int slot = (di < (int)dsa_gpu.size()) ? dsa_gpu[(size_t)di] : 0;
            spans.push_back({dc.k_cache, (size_t)pos * kv_row_b, slot, StateSpan::DSA_K, di});
            spans.push_back({dc.v_cache, (size_t)pos * kv_row_b, slot, StateSpan::DSA_V, di});
            spans.push_back({dc.idx_k_cache, (size_t)pos * idx_row_b, slot, StateSpan::DSA_IDX, di});
        }
        if (mtp.loaded) {
            const auto& dc = mtp.cache;
            spans.push_back({dc.k_cache, (size_t)mtp_pos * kv_row_b, mtp.gpu_slot, StateSpan::MTP_K, 0});
            spans.push_back({dc.v_cache, (size_t)mtp_pos * kv_row_b, mtp.gpu_slot, StateSpan::MTP_V, 0});
            spans.push_back({dc.idx_k_cache, (size_t)mtp_pos * idx_row_b, mtp.gpu_slot, StateSpan::MTP_IDX, 0});
        }
        return spans;
    }

    bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts, std::string& err) {
        dc.kv_type = opts.kv_type;
#ifdef NC_ADA
        {   // Phase 6 (c2): opt-in FP8 idx-K cache alongside BF16 (rescore source)
            const bool idx_fp8_on = nc_sm89_toggles().idx_fp8;
            if (idx_fp8_on && cfg.dsa_head_dim == 128) {
                if (!(dc.idx_k_fp8 = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * 128, err))) return false;
                if (!(dc.idx_k_scale = g.dev_alloc<float>((size_t)opts.max_ctx, err))) return false;
            }
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        if (!opts.elastic && opts.kv_resident_tokens <= 0) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg.dsa_head_dim, err))) return false;
            return true;
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
#else
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        if (!opts.elastic && !opts.kv_resident_tokens) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg.dsa_head_dim, err))) return false;
            return true;
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic or --kv-resident) is not supported on GPU " + std::to_string(g.dev_id);
#endif  // NC_ADA
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * cfg.dsa_head_dim * 2)) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<__nv_bfloat16*>(dc.idx_vmm.base());
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
#ifdef NC_ADA
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, opts.kv_resident_tokens, nullptr, false, 0, err)) return false;
#else
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, opts.kv_resident_tokens, nullptr, 0, err)) return false;
#endif  // NC_ADA
        g.elastic_dsas.push_back(&dc);
        g.kv_mapped_tokens = std::max(g.kv_mapped_tokens, init_tok);
        return true;
    }

    static void drain_elastic_gpu(GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->promo_in_flight) {
                for (int pi = 0; pi < mp->promo_count; ++pi) {
                    const int c = mp->promo_cands[pi];
                    const int sl = mp->promo_slots[pi];
                    if (sl >= 0 && sl < mp->vram_slots && c >= 0 && c < (int)mp->expert_to_slot.size()) {
                        mp->expert_to_slot[(size_t)c] = sl;
                        mp->slot_to_expert[(size_t)sl] = c;
                        mp->slot_last_use[(size_t)sl] = ++mp->lru_clock;
                    }
                }
                mp->promo_in_flight = false;
                mp->promo_count = 0;
            }
        }
    }

    bool ensure_kv_mapped(int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
#ifdef NC_ADA
        if (!opts.elastic && opts.kv_resident_tokens <= 0) return true;
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        const size_t reserve_bytes = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || target <= g.kv_mapped_tokens) continue;
            drain_elastic_gpu(g);
            for (DsaCache* dc : g.elastic_dsas) {
                if (!map_dsa_to_tokens(g, *dc, cfg, target, opts.kv_resident_tokens, &stats, opts.elastic, reserve_bytes, err)) return false;
            }
            g.kv_mapped_tokens = target;
        }
        return true;
    }

    void shrink_kv_to_init(const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic && opts.kv_resident_tokens <= 0) return;
#else
        if (!opts.elastic && !opts.kv_resident_tokens) return true;
        const int64_t step = std::max(1024, opts.kv_init_tokens);
        const int target = (int)std::min<int64_t>(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        const size_t reserve_bytes = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || target <= g.kv_mapped_tokens) continue;
            drain_elastic_gpu(g);
            for (DsaCache* dc : g.elastic_dsas) {
                // A fixed expert pool cannot lend pages to the indexer.
                if (!map_dsa_to_tokens(g, *dc, cfg, target, opts.kv_resident_tokens,
                                       opts.elastic ? &stats : nullptr, reserve_bytes, err)) return false;
            }
            g.kv_mapped_tokens = target;
        }
        return true;
    }

    void shrink_kv_to_init(const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic && !opts.kv_resident_tokens) return;
#endif  // NC_ADA
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        bool any_shrunk = false;
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || g.kv_mapped_tokens <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(g);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
#ifdef NC_ADA
                        const bool host = r.is_host_chunk(c);   // host-backed chunks are freed, never returned to the expert pool
                        uint64_t h = r.unmap(c);
                        if (h != 0 && host) nc_vmm_chunk_free(h);
#else
                        const bool host = r.is_host_chunk(c);
                        const uint64_t h = r.unmap(c);
                        if (host) nc_vmm_chunk_free(h);
#endif  // NC_ADA
                        else if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, kv_row_b);
                shrink_one(dc->v_vmm, kv_row_b);
                shrink_one(dc->idx_vmm, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
            }
            g.kv_mapped_tokens = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            if ((int)prefix_kv.kv_tokens.size() > init_tok) prefix_kv.kv_tokens.resize((size_t)init_tok);
            if ((int)prefix_kv.mtp_kv_tokens.size() > init_tok) prefix_kv.mtp_kv_tokens.resize((size_t)init_tok);
            checkpoints.erase(
                std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > init_tok || c.mtp_pos > init_tok;
                }),
                checkpoints.end());
        }
    }

    static constexpr size_t kMaxCheckpoints = 8;
    std::vector<PrefixCheckpoint> checkpoints;
    NcPrefixKvTracker prefix_kv;
    std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
    size_t suffix_synced_len = 0;
    double mtp_accept_ema = 0.70;
    int mtp_eff_depth = 3;
    int mtp_cooldown = 0;

    void sync_suffix_and_append(const std::vector<int>& committed, int pending_token) {
        if (!suffix_drafter) return;
        if (committed.size() < suffix_synced_len) {
            suffix_drafter->reset();
            suffix_synced_len = 0;
        }
        for (size_t i = suffix_synced_len; i < committed.size(); ++i) {
            if (committed[i] >= 0) suffix_drafter->append((int32_t)committed[i]);
        }
        suffix_synced_len = committed.size();
        if (pending_token >= 0) {
            suffix_drafter->append((int32_t)pending_token);
            suffix_synced_len += 1;
        }
    }

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16) {
        if (tok_emb_qtype == NcQuantType::BF16) {
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                std::memcpy(dst_bf16 + (size_t)t * H,
                            tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                            (size_t)H * 2);
            }
        } else {
            if ((int)tok_emb_f32_tmp.size() < H) tok_emb_f32_tmp.resize((size_t)H);
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                nc_dq::dequant_row_f32(tok_emb_qtype,
                                       tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                       tok_emb_f32_tmp.data(), H);
                uint16_t* out = dst_bf16 + (size_t)t * H;
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tok_emb_f32_tmp[(size_t)i]);
            }
        }
    }

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    PeerCtx peer;
    bool peer_direct_signal = false;
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;
#ifdef NC_ADA
    // Phase 1.5: generation-stamped bucket clearing (no 512-vector scan at T<=6)
    // + reusable dispatch scratch (no per-layer heap allocs).
    std::vector<uint32_t> moe_bucket_gen;
    uint32_t moe_bucket_gen_cur = 0;
    std::vector<int> moe_active_experts;
    std::vector<int> moe_expert_order;
    std::vector<std::pair<uint32_t, int>> moe_hot;
    // Phase 2.2: compact CPU-miss staging (unique tokens only).
    std::vector<int32_t> cpu_uniq_toks;
    std::vector<float> cpu_compact_f32;
    std::vector<uint16_t> cpu_compact_bf16;

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    // Phase 3.1a: background arena pinning thread (see start_background_pinning).
    std::thread pin_thread;
    std::atomic<bool> pin_stop{false};
    std::vector<int> gdp_states_per_gpu; // Phase 3.2 arena sizing

    // Register each arena in the background and publish it for direct H2D
    // promotion only after registration succeeds.
    void start_background_pinning()
    {
#if defined(__linux__) && !defined(STRATA_USE_HIP)
        if (!nc_sm89_hugepage_enabled()) return;
        if (nc_sm89_toggles().pin_mode != Sm89Toggles::PIN_BG) return;
        struct Target { MoeLayerWeights* moe; int dev; };
        std::vector<Target> targets;
        for (auto& bw : blocks) {
            if (bw.spec.ffn != FfnKind::DENSE && bw.moe.host_arena && bw.moe.host_arena_bytes > 0)
                targets.push_back({&bw.moe, gpus[(size_t)bw.gpu_slot].dev_id});
        }
        if (mtp.moe.host_arena && mtp.moe.host_arena_bytes > 0)
            targets.push_back({&mtp.moe, gpus[(size_t)mtp.gpu_slot].dev_id});
        if (targets.empty()) return;
        pin_stop.store(false);
        pin_thread = std::thread([this, targets]() {
            const auto t0 = std::chrono::steady_clock::now();
            size_t done_bytes = 0;
            for (const auto& t : targets) {
                if (pin_stop.load()) break;
                MoeLayerWeights& m = *t.moe;
                if (__atomic_load_n(&m.host_arena_pinned, __ATOMIC_ACQUIRE)) continue;
                if (cudaSetDevice(t.dev) != cudaSuccess) { (void)cudaGetLastError(); continue; }
#if defined(__linux__)
                (void)madvise(m.host_arena.get(), m.host_arena_bytes, MADV_HUGEPAGE);
#endif
                if (cudaHostRegister(m.host_arena.get(), m.host_arena_bytes,
                                     cudaHostRegisterDefault) == cudaSuccess) {
                    m.host_arena.get_deleter().pinned = true;
                    __atomic_store_n(&m.host_arena_pinned, true, __ATOMIC_RELEASE);
                    done_bytes += m.host_arena_bytes;
                } else {
                    (void)cudaGetLastError(); // leave unpinned: ring path stays correct
                }
            }
            const double s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                         "[nc] host arena background pinning done: %.2f GiB in %.1f s (stopped=%d)\n",
                         (double)done_bytes / (1024.0 * 1024.0 * 1024.0), s,
                         (int)pin_stop.load());
        });
        std::fprintf(stderr, "[nc] host arena background pinning started (%zu arenas)\n",
                     targets.size());
#endif
    }

    ~Impl() {
        pin_stop.store(true);
        if (pin_thread.joinable()) pin_thread.join();
#else

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    ~Impl() {
#endif  // NC_ADA
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
#ifdef NC_ADA
                       bool track_prefill_deq = true, int gdp_q8_mode = 0) {
        // gdp_q8_mode: 0=never GDP-Q8, 1=eligible at WO scope, 2=eligible at FULL scope (Part B2).
#else
                       bool track_prefill_deq = true) {
#endif  // NC_ADA
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
#ifdef NC_ADA
            // Weight conversion is independent of KV format and off by default.
            {
                const bool dense_q8 = nc_dense_q8_enabled();
                // Converting the output head requires a second opt-in.
                const bool q8_head = nc_sm89_toggles().dense_head;
                // Phase 7 fix (spec axis): HEAD scope is lm_head ONLY
                // ("output.weight"); previously q8_head short-circuited the
                // scope test and converted every BF16 linear.
                const bool is_head_name = (weight_name == "output.weight");
                const bool is_dense_ffn =
                    (q8_head && is_head_name) ||
                    weight_name.find(".ffn.ffn.w") != std::string::npos ||
                    weight_name.find("shared_experts.w") != std::string::npos;
                // Part B2: GDP-only Q8_0 scope (caller-verified mixer==GDP;
                // never DSA/routers/latent). Independent of DENSE_Q8.
                const auto gscope = nc_sm89_toggles().gdp_q8_scope;
                const bool is_gdp_q8 =
                    (gdp_q8_mode == 1 && gscope != Sm89Toggles::GDP_Q8_OFF) ||
                    (gdp_q8_mode == 2 && gscope == Sm89Toggles::GDP_Q8_FULL);
                if (((dense_q8 && is_dense_ffn) || is_gdp_q8) && K > 0 && (K & 31) == 0) {
                    const size_t elems = (size_t)N * (size_t)K;
                    std::vector<uint16_t> buf(elems);
                    if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                    if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                    const size_t nblk = (size_t)N * (size_t)(K / 32);
                    if (track_prefill_deq)
                        g.max_deq_elems = std::max(g.max_deq_elems, elems);
                    out.is_fp8 = false;
                    if (nc_sm89_toggles().q8_planar) {
                        std::vector<uint8_t> qs(nc_q8p_qs_bytes(N, K));
                        std::vector<uint16_t> sc((size_t)(nc_q8p_scale_bytes(N, K) / 2));
                        nc_quantize_q8_0p_host(buf.data(), qs.data(), sc.data(), N, K);
                        out.qtype = NcQuantType::Q8_0_P;
                        out.raw = g.dev_alloc<uint8_t>(qs.size(), err);
                        if (!out.raw) return false;
                        out.q8_scales = g.dev_alloc<uint16_t>(sc.size(), err);
                        if (!out.q8_scales) return false;
                        NC_CUDA_CHECK(cudaMemcpy(out.raw, qs.data(), qs.size(), cudaMemcpyHostToDevice));
                        NC_CUDA_CHECK(cudaMemcpy(out.q8_scales, sc.data(), sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                        return true;
                    }
                    std::vector<uint8_t> qbuf(nblk * 34);
                    nc_quantize_q8_0_host(buf.data(), qbuf.data(), N, K);
                    out.qtype = NcQuantType::Q8_0;
                    out.raw = g.dev_alloc<uint8_t>(qbuf.size(), err);
                    if (!out.raw) return false;
                    NC_CUDA_CHECK(cudaMemcpy(out.raw, qbuf.data(), qbuf.size(), cudaMemcpyHostToDevice));
                    return true;
                }
            }
#endif  // NC_ADA
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            if (find_qscale_tensor(weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
#ifdef NC_ADA
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err,
                                   bool allow_gdp_q8 = false) {
        // allow_gdp_q8: GDP caller only, FULL scope (Part B2). DSA stacks never pass it.
#else
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
#endif  // NC_ADA
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err)) return false;
                row_off += (size_t)it.second;
#ifdef NC_ADA
            }
            if (allow_gdp_q8 && nc_sm89_toggles().gdp_q8_scope == Sm89Toggles::GDP_Q8_FULL &&
                K > 0 && (K & 31) == 0) {
                // Part B2: quantize the stacked GDP fused_in once (rows are
                // independent Q8_0 blocks, so stacking order is preserved).
                const size_t elems = (size_t)total_N * (size_t)K;
                const size_t nblk = (size_t)total_N * (size_t)(K / 32);
                g.max_deq_elems = std::max(g.max_deq_elems, elems);
                out.is_fp8 = false;
                if (nc_sm89_toggles().q8_planar) {
                    std::vector<uint8_t> qs(nc_q8p_qs_bytes(total_N, K));
                    std::vector<uint16_t> sc((size_t)(nc_q8p_scale_bytes(total_N, K) / 2));
                    nc_quantize_q8_0p_host(buf.data(), qs.data(), sc.data(), total_N, K);
                    out.qtype = NcQuantType::Q8_0_P;
                    out.raw = g.dev_alloc<uint8_t>(qs.size(), err);
                    if (!out.raw) return false;
                    out.q8_scales = g.dev_alloc<uint16_t>(sc.size(), err);
                    if (!out.q8_scales) return false;
                    NC_CUDA_CHECK(cudaMemcpy(out.raw, qs.data(), qs.size(), cudaMemcpyHostToDevice));
                    NC_CUDA_CHECK(cudaMemcpy(out.q8_scales, sc.data(), sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                    stacked = true;
                    return true;
                }
                std::vector<uint8_t> qbuf(nblk * 34);
                nc_quantize_q8_0_host(buf.data(), qbuf.data(), total_N, K);
                out.qtype = NcQuantType::Q8_0;
                out.raw = g.dev_alloc<uint8_t>(qbuf.size(), err);
                if (!out.raw) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.raw, qbuf.data(), qbuf.size(), cudaMemcpyHostToDevice));
                stacked = true;
                return true;
#endif  // NC_ADA
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;
#ifndef NC_ADA

#endif  // NC_ADA
        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }
        if (hot_counts) {
            std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(mxfp4_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
#ifdef NC_ADA
        if (cur_off > 0) {
            bool pin = false;
            uint8_t* raw = nc_host_arena_alloc(cur_off, g.dev_id, pin);
            m.host_arena_pinned = pin;
            m.host_arena = std::unique_ptr<uint8_t, NcHostArenaDeleter>(raw, NcHostArenaDeleter{pin});
        }
#else
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);
#endif  // NC_ADA

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }


    // ---- Native GGUF loaders (weights kept quantized in VRAM) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (qt == NcQuantType::BF16) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {bpref + ".attn_q.weight", q_dim},
            {bpref + ".attn_k.weight", kv_dim},
            {bpref + ".attn_v.weight", kv_dim},
            {bpref + ".indexer.attn_k.weight", idx_k_dim},
            {bpref + ".indexer.proj.weight", idx_w_dim},
        };
        if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
        }
        if ((wide_shortcut || cfg.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (m.is_kquant) {
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                            dst + m.eb.w1_packed + m.eb.w1_scale,
                                            dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            std::stable_sort(exp_order.begin(), exp_order.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + m.eb.w1_packed;
            sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
            sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
#ifdef NC_ADA
        if (cur_off > 0) {
            bool pin = false;
            uint8_t* raw = nc_host_arena_alloc(cur_off, g.dev_id, pin);
            m.host_arena_pinned = pin;
            m.host_arena = std::unique_ptr<uint8_t, NcHostArenaDeleter>(raw, NcHostArenaDeleter{pin});
        }
#else
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);
#endif  // NC_ADA

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

#ifdef NC_ADA
    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr, NcKvStage* stage = nullptr,
                       NcStats* dispatch = nullptr) {
#else
    cudaError_t run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr) {
#endif  // NC_ADA
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream);
#ifdef NC_ADA
        if (c.idx_k_fp8 != nullptr) { // Phase 6 (c2): append-time FP8 dual-write
            nc_idx_k_cache_quantize_rows(g.d_idx_kn, idx_k_dim, 0,
                                         c.idx_k_fp8, c.idx_k_scale, pos_start,
                                         T, idx_k_dim, g.stream);
        }
#endif  // NC_ADA

        const int32_t* sparse_ptr = nullptr;
        if (pos_start + T > cfg.dsa_topk) {
            if (d.fused_in_mode == 0) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T <= 6 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
#ifdef NC_ADA
            // 2.36 fast path (upstream ncx): tiled BF16-mma scoring + deterministic radix top-k over
            // dyn_tile-row tiles that fit the scores buffer; any tile the fast kernel declines keeps
            // the library indexer (internal selection). STRATA_NC_IDX_FAST=0 disables the fast path.
            static const bool idx_fast = []() { const char* e = std::getenv("STRATA_NC_IDX_FAST"); return !e || std::atoi(e) != 0; }();
            const int max_kv_all = pos_start + T;
            const bool try_split = k23_enabled && dispatch && !capturing;
            int dyn_tile = 64;
            if (idx_fast && g.d_idx_scores_elems > 0 && max_kv_all > 0) {
                const size_t fit = g.d_idx_scores_elems / (size_t)max_kv_all;
                dyn_tile = std::max(64, (int)std::min<size_t>((size_t)T, fit));
                if (dyn_tile > 64) dyn_tile &= ~31;
            }
            for (int t0 = 0; t0 < T; t0 += dyn_tile) {
                const int tc = std::min(dyn_tile, T - t0);
                const bool did_fast = idx_fast &&
                    nc_dsa_indexer_scores_fast(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                               p_iw + (size_t)t0 * idx_w_dim,
                                               c.idx_k_cache, g.d_idx_scores,
                                               pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, g.sm_version, g.stream);
                if (did_fast) {
                    const int pos = pos_start + t0, end = pos + tc;
                    auto* out = g.d_idx_topk + (size_t)t0 * cfg.dsa_topk;
                    // Attention writes this buffer later on the same stream. No alias
                    // with scores, output indices or the KV staging scratch.
                    if (try_split && k23::fits(end, tc, cfg.dsa_topk, g.d_idx_scores_elems, g.d_attn_split_o_elems) &&
                        nc_topk_split(g.d_idx_scores, end, out, pos, tc, cfg.dsa_topk,
                                      reinterpret_cast<uint32_t*>(g.d_attn_split_o), g.d_attn_split_o_elems, g.stream)) {
                        ++dispatch->k23_tiles;
                        dispatch->k23_rows += tc;
                    } else {
                        nc_topk_det_fast(g.d_idx_scores, end, out, pos, tc, cfg.dsa_topk, g.stream);
                    }
                } else {
                    nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                        p_iw + (size_t)t0 * idx_w_dim,
                                        c.idx_k_cache,
                                        g.d_idx_scores,
                                        g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                        pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                        g.stream, g.d_idx_topk_scratch, nc_tc_ok(g.sm_version), false,
                                        c.idx_k_fp8, c.idx_k_scale);
                }
            }
            sparse_ptr = g.d_idx_topk;
        }

        const void* attn_k = c.k_cache;
        const void* attn_v = c.v_cache;
#if !defined(STRATA_USE_HIP)
        // Same row layout, precision and selected indices. Only the two
        // read pointers change; append and session I/O use the real KV.
        if (T >= 128 && stage && stage->capacity) {
            const size_t bytes = (size_t)(pos_start + T) * nc_kv_row_bytes(cfg.head_dim, c.kv_type);
            if (stage->extend(c.k_vmm, c.v_vmm, bytes, g.stream)) {
                attn_k = stage->keys;
                attn_v = stage->values;
                if (!g.kv_stage_reported) {
                    std::fprintf(stderr, "[nc] KV staging GPU %d: first host-backed prefill at %d rows, %zu bytes per plane\n",
                                 g.dev_id, pos_start + T, bytes);
                    g.kv_stage_reported = true;
                }
            }
        }
#endif
        const int mqa_max_kv = sparse_ptr ? cfg.dsa_topk : (pos_start + T);
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 32);
        uint8_t* wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        // Whole-row tensor-core attention is BF16 only. Mirrored Q8_0
        // rows use the same original tiled attention as unstaged rows.
        static const bool mqa_wr = []() { const char* e = std::getenv("STRATA_NC_MQA_WR"); return !e || std::atoi(e) != 0; }();
        const bool mqa_whole = mqa_wr && c.kv_type == NcKvType::BF16 && T > 8 &&
            nc_mqa_prefill_whole_row(p_q, (const __nv_bfloat16*)c.k_cache, (const __nv_bfloat16*)c.v_cache, sparse_ptr, cfg.dsa_topk,
                                     g.d_dsa_o, pos_start, T, cfg.n_heads, cfg.head_dim, g.sm_version, g.stream);
        if (!mqa_whole)
            nc_mqa_attention(p_q, attn_k, attn_v, sparse_ptr, cfg.dsa_topk,
                             g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                             pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type,
                             nc_tc_ok(g.sm_version));
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
#else
            for (int t0 = 0; t0 < T; t0 += GpuCtx::IDX_TILE) {
                const int tc = std::min(GpuCtx::IDX_TILE, T - t0);
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    p_iw + (size_t)t0 * idx_w_dim,
                                    c.idx_k_cache,
                                    g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                    pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch, nc_tc_ok(g.sm_version));
            }
            sparse_ptr = g.d_idx_topk;
        }

        const int mqa_max_kv = sparse_ptr ? cfg.dsa_topk : (pos_start + T);
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512);
        uint8_t* wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        const void* keys = c.k_cache;
        const void* values = c.v_cache;
#ifndef STRATA_USE_HIP
        // The append above and attention below share g.stream. Only the
        // read pointers change, never storage, selected rows or precision.
        if (T >= 128 && g.kv_stage.capacity) {
            const size_t bytes = (size_t)(pos_start + T) * nc_kv_row_bytes(cfg.head_dim, c.kv_type);
            bool staged = false;
            const auto rc = g.kv_stage.load(c.k_vmm, c.v_vmm, bytes, g.stream, staged);
            if (rc != cudaSuccess) return rc;
            if (staged) {
                keys = g.kv_stage.keys;
                values = g.kv_stage.values;
                if (!g.kv_stage_reported) {
                    std::fprintf(stderr, "[nc] KV staging GPU %d: first host-backed prefill at %d rows, %zu bytes per plane\n",
                                 g.dev_id, pos_start + T, bytes);
                    g.kv_stage_reported = true;
                }
            }
        }
#endif
        nc_mqa_attention(p_q, keys, values, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type,
                         nc_tc_ok(g.sm_version));
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
        return cudaSuccess;
#endif  // NC_ADA
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
#ifdef NC_ADA
        // Use the precomputed 4-row recurrence for short tiles.
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : (g.sm_version >= 90 ? 512 : 8192);
#else
        // After warp-vectorized k_gdp_recurrence_warp128x8, register-resident recurrence beats chunked WY
        // on Turing/Ampere/Ada up through 1024-token chunks (+5.0% pp512, +1.0% pp4096 on RTX 3090).
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : (g.sm_version >= 90 ? 512 : 2048);
#endif  // NC_ADA
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                             cfg.gdp_num_householder == 3);
        if (!use_wy ||
            !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                               g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                               p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                               T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                               cfg.is_gguf, cfg.gdp_hh_outer)) {
            nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b,
                              w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                              cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
#ifdef NC_ADA
                              rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer,
                              g.d_gdp_wy, g.gdp_wy_bytes);
#else
                              rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
#endif  // NC_ADA
        }

        uint8_t* onorm_q8 = (T <= 6 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
#ifdef NC_ADA
        int  max_gpu_grp_cnt = 0;   // Part B5: CNT dispatch bound (host-known)
        int  max_peer_grp_cnt = 0;
#endif  // NC_ADA
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_grp_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool use_group_pkt = false;
        bool use_peer_group_pkt = false;
        bool cpu_async_started = false;
#ifdef NC_ADA
        uint32_t cpu_signal_seq = 0;   // STRATA_NC_CPU_SIGNAL: flag value the GPU stream waits for (0 = host waits)
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> cold_pcie;
        std::vector<int> promote_candidates;
        std::vector<int> gpu_group_counts;  // Item G: host group sizes for inter slicing
        uint64_t pre_chunk_lru = 0;
        bool cpu_compact = false;   // Phase 2.2: cpu_groups token_idx remapped to [0,cpu_uniq)
        int  cpu_uniq = 0;
#else
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> cold_pcie;
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
#endif  // NC_ADA
    };

    static size_t single_d2h_ids_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(int32_t)) + 63u) & ~63u;
    }
    static size_t single_d2h_wts_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(float)) + 63u) & ~63u;
    }

#ifdef NC_ADA
    // STRATA_NC_PROFILE=1: GPU event brackets per stage (0=GDP,1=DSA,2=dense+shared,
    // 3=hot MoE, 4=cold kernel, 5=cold H2D). Events pool per GpuCtx; summarized at
    // end of forward_input_impl. No-op when env unset or during graph capture.
    enum ProfStage : int { PROF_GDP = 0, PROF_DSA = 1, PROF_DENSE_SHARED = 2, PROF_HOTMOE = 3, PROF_COLD_KERNEL = 4, PROF_COLD_H2D = 5 };
    void prof_mark(GpuCtx& g, int stage, bool is_start, cudaStream_t stream) {
        static const bool prof_on = []() {
            const char* e = std::getenv("STRATA_NC_PROFILE");
            return e && e[0] == '1';
        }();
        if (!prof_on || capturing) return;
        if (!g.prof_init) {
            for (int i = 0; i < GpuCtx::PROF_MAX_EVENTS; ++i) {
                if (cudaEventCreateWithFlags(&g.prof_events[i], cudaEventDefault) != cudaSuccess) {
                    g.prof_events[i] = nullptr;
                }
            }
            g.prof_init = true;
        }
        if (g.prof_count >= GpuCtx::PROF_MAX_EVENTS) { g.prof_overflow = true; return; }
        const int idx = g.prof_count++;
        g.prof_tags[idx] = (uint8_t)(stage * 2 + (is_start ? 0 : 1));
        if (g.prof_events[idx]) cudaEventRecord(g.prof_events[idx], stream);
    }
    void prof_summarize(GpuCtx& g, NcStats& stats) {
        static const bool prof_on = []() {
            const char* e = std::getenv("STRATA_NC_PROFILE");
            return e && e[0] == '1';
        }();
        if (!prof_on || !g.prof_init || g.prof_count == 0) return;
        cudaSetDevice(g.dev_id);
        if (g.stream) cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        double acc[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i + 1 < g.prof_count; i += 2) {
            const int t0 = g.prof_tags[i], t1 = g.prof_tags[i + 1];
            if ((t0 & 1) != 0 || (t1 & 1) != 1 || (t0 >> 1) != (t1 >> 1)) continue;
            float ms = 0.0f;
            if (g.prof_events[i] && g.prof_events[i + 1] &&
                cudaEventElapsedTime(&ms, g.prof_events[i], g.prof_events[i + 1]) == cudaSuccess) {
                acc[t0 >> 1] += ms;
            }
        }
        stats.t_gpu_gdp_ms += acc[PROF_GDP];
        stats.t_gpu_dsa_ms += acc[PROF_DSA];
        stats.t_gpu_dense_shared_ms += acc[PROF_DENSE_SHARED];
        stats.t_gpu_hotmoe_ms += acc[PROF_HOTMOE];
        stats.t_gpu_cold_kernel_ms += acc[PROF_COLD_KERNEL];
        stats.t_gpu_cold_h2d_ms += acc[PROF_COLD_H2D];
        if (g.prof_overflow) std::fprintf(stderr, "[nc] PROFILE WARNING: event pool overflow (>%d marks), times partial\n", GpuCtx::PROF_MAX_EVENTS);
        g.prof_count = 0;
        g.prof_overflow = false;
    }

    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    void commit_moe_promotions(GpuCtx& g, MoeLayerWeights& m) {
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            if (m.promo_from_spare) {
                // Part B: copies landed in spare slots; publish by D2D into the
                // victim slot chosen NOW (LRU as of commit, capped by the
                // launch-time safe_ts). Victims stayed servable during the
                // long H2D. g.stream waits on the D2D event before any kernel
                // can read the published slot; the event also gates spare
                // reuse at the next launch.
                bool launched_d2d = false;
                int chosen[ MoeLayerWeights::MAX_PROMO_BATCH ] = {};
                int n_chosen = 0;
                for (int pi = 0; pi < m.promo_count; ++pi) {
                    const int c = m.promo_cands[pi];
                    const int spare = m.promo_slots[pi];
                    if (c < 0 || spare < 0 || spare >= m.spare_slots) continue;
                    auto is_chosen = [&](int sl) {
                        for (int q = 0; q < n_chosen; ++q) if (chosen[q] == sl) return true;
                        return false;
                    };
                    int victim = -1;
                    for (int sl = 0; sl < m.vram_slots && victim < 0; ++sl)
                        if (m.slot_to_expert[(size_t)sl] < 0 && !is_chosen(sl)) victim = sl;
                    if (victim < 0) {
                        uint64_t best_ts = UINT64_MAX;
                        for (int sl = 0; sl < m.vram_slots; ++sl) {
                            if (m.slot_to_expert[(size_t)sl] >= 0 && !is_chosen(sl) &&
                                m.slot_last_use[(size_t)sl] <= m.promo_safe_ts &&
                                m.slot_last_use[(size_t)sl] < best_ts) {
                                best_ts = m.slot_last_use[(size_t)sl];
                                victim = sl;
                            }
                        }
                    }
                    if (victim < 0) continue;  // stays unresident; hits were reset at launch
                    chosen[n_chosen++] = victim;
                    cudaMemcpyAsync(m.gpu_slot_base(victim, m.eb),
                                    m.spare_slot_base(spare, m.eb), m.eb.total(),
                                    cudaMemcpyDeviceToDevice, g.copy_stream);
                    const int old_e = m.slot_to_expert[(size_t)victim];
                    if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                    m.expert_to_slot[(size_t)c] = victim;
                    m.slot_to_expert[(size_t)victim] = c;
                    m.slot_last_use[(size_t)victim] = ++m.lru_clock;
                    launched_d2d = true;
                }
                if (launched_d2d) {
                    cudaEventRecord(m.promo_ev, g.copy_stream);
                    cudaStreamWaitEvent(g.stream, m.promo_ev, 0);
                }
                m.promo_from_spare = false;
            } else {
                for (int pi = 0; pi < m.promo_count; ++pi) {
                    int c = m.promo_cands[pi];
                    int sl = m.promo_slots[pi];
                    m.expert_to_slot[(size_t)c] = sl;
                    m.slot_to_expert[(size_t)sl] = c;
                    m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
                }
#else
    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    void commit_moe_promotions(MoeLayerWeights& m) {
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            for (int pi = 0; pi < m.promo_count; ++pi) {
                int c = m.promo_cands[pi];
                int sl = m.promo_slots[pi];
                m.expert_to_slot[(size_t)c] = sl;
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
#endif  // NC_ADA
            }
            m.promo_in_flight = false;
            m.promo_count = 0;
        }
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
#ifdef NC_ADA
                          const uint8_t* shortcut_q8 = nullptr, int tok_off = 0) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!capturing) commit_moe_promotions(g, m);

        // Item G: tok_off>0 only on the multi-copy path (single-D2H is decode-only, tok_off==0 there).
        const bool single_d2h = (tok_off == 0 && T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids + (size_t)tok_off * K;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b) : g.d_topk_wts + (size_t)tok_off * K;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32 + (size_t)tok_off * L;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in + (size_t)tok_off * L, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* lat_q8_out = (T <= 6 && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        nc_bf16_to_f32(g.d_latent_in + (size_t)tok_off * L, d_latf, (int64_t)T * L, g.stream, lat_q8_out, L);

        if (single_d2h) {
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float),
                            cudaMemcpyDeviceToHost, g.stream);
        } else {
            cudaMemcpyAsync(g.h_topk_ids + (size_t)tok_off * K, d_tids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts + (size_t)tok_off * K, d_twts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            // Prefill latent-D2H deferral: the T*L f32 latent copy (25 MiB/layer
            // at T=8192) is only needed when experts miss to the CPU pool (or a
            // peer GPU); with PCIe cold staging it is pure critical-path waste
            // sitting between the topk event and dispatch. sync_and_dispatch
            // fetches it after the plan is known (see ev_router_lat).
            if (capturing) {
                cudaMemcpyAsync(g.h_latent_in + (size_t)tok_off * L, d_latf, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            }
        }
        // Inside a --cuda-graph capture the event must be an external node, or the host wait below would not see it.
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        cudaMemsetAsync(g.d_latent_accum + (size_t)tok_off * L, 0, (size_t)T * L * sizeof(float), g.stream);
#else
                          const uint8_t* shortcut_q8 = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!capturing) commit_moe_promotions(m);

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* lat_q8_out = (T <= 6 && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out, L);

        if (single_d2h) {
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float),
                            cudaMemcpyDeviceToHost, g.stream);
        } else {
            cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        }
        // Inside a --cuda-graph capture the event must be an external node, or the host wait below would not see it.
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
#endif  // NC_ADA
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* sh_q8 = (T <= 6 && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + single H2D packet
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
#ifdef NC_ADA
                               MoeDispatchPlan& plan, int tok_off = 0) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        {
            const auto tw0 = std::chrono::steady_clock::now();
            cudaEventSynchronize(g.ev_router);
            stats.t_router_wait_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tw0).count();
        }
#else
                               MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        cudaEventSynchronize(g.ev_router);
#endif  // NC_ADA

        plan.cpu_groups.clear();
        plan.cold_pcie.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
#ifdef NC_ADA
        plan.max_gpu_grp_cnt = 0;
        plan.max_peer_grp_cnt = 0;
        plan.gpu_group_counts.clear();
#endif  // NC_ADA
        plan.pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_grp_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        plan.use_group_pkt = false;
        plan.use_peer_group_pkt = false;

#ifdef NC_ADA
        const bool single_d2h = (tok_off == 0 && T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids + (size_t)tok_off * K;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b) : g.h_topk_wts + (size_t)tok_off * K;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b + wts_b) : g.h_latent_in + (size_t)tok_off * L;
#else
        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b + wts_b) : g.h_latent_in;
#endif  // NC_ADA

        if (T <= GpuCtx::SINGLE_D2H_MAX_T && promote_thresh > 0 && !m.expert_hits.empty()) {
            if ((m.heat_rows / 128u) != ((m.heat_rows + (uint64_t)T) / 128u)) {
                for (auto& h : m.expert_hits) h >>= 1;
            }
            m.heat_rows += (uint64_t)T;
        }

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            const int pkt_slot = g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    CpuExpertGroup cg;
                    cg.fmt       = m.slices[(size_t)e].fmt;
                    cg.w1_qtype  = m.w1_qtype;
                    cg.w2_qtype  = m.w2_qtype;
                    cg.w1_packed = m.host_w1_p(e);
                    cg.w1_scale  = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e);
                    cg.w2_scale  = m.host_w2_s(e);
                    cg.count     = 1;
                    cg.token_idx[0] = 0;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
#ifdef NC_ADA
                if (hp && !g.pkts_mapped) {
                    cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else if (!hp) {
#else
                if (hp) {
                    cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
#endif  // NC_ADA
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else {
            const bool can_grp_pkt = (T <= GpuCtx::SINGLE_D2H_MAX_T && T * K <= GpuGroupPacket::MAX_TASKS && g.h_group_pkt != nullptr);
            if (!can_grp_pkt) {
#ifdef NC_ADA
                const auto th0 = std::chrono::steady_clock::now();
#endif  // NC_ADA
                if (g.h2d_groups_pending) {
                    cudaEventSynchronize(g.ev_h2d_groups);
                    g.h2d_groups_pending = false;
                }
                if (peer.active() && peer.h2d_groups_pending) {
                    cudaSetDevice(peer.dev_id);
                    cudaEventSynchronize(peer.ev_h2d_groups);
                    peer.h2d_groups_pending = false;
                    cudaSetDevice(g.dev_id);
                }
#ifdef NC_ADA
                stats.t_h2d_groups_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - th0).count();
            }
            const auto bucket_t0 = std::chrono::steady_clock::now();
            // Phase 1.5: generation-stamped clearing — touch_bucket clears an
            // expert's buckets on first use this dispatch (no 512-vector scan).
            if ((int)moe_bucket_gen.size() < E) moe_bucket_gen.assign((size_t)E, 0);
            ++moe_bucket_gen_cur;
            if (moe_bucket_gen_cur == 0) {
                std::fill(moe_bucket_gen.begin(), moe_bucket_gen.end(), 0);
                moe_bucket_gen_cur = 1;
            }
            moe_active_experts.clear();
            auto touch_bucket = [&](int e) {
                if (moe_bucket_gen[(size_t)e] != moe_bucket_gen_cur) {
                    moe_bucket_gen[(size_t)e] = moe_bucket_gen_cur;
                    gpu_buckets[(size_t)e].clear();
                    if (peer.active()) peer_buckets[(size_t)e].clear();
                    cpu_buckets[(size_t)e].clear();
                    moe_active_experts.push_back(e);
                }
            };
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    touch_bucket(e);
#else
            }
            for (int e = 0; e < E; ++e) {
                gpu_buckets[(size_t)e].clear();
                if (peer.active()) peer_buckets[(size_t)e].clear();
                cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
#endif  // NC_ADA
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
#ifdef NC_ADA
                        // Part C-measure: counted at routing decision below (cold_pcie vs CPU).
#else
                        stats.cpu_expert_misses++;
#endif  // NC_ADA
                        cpu_buckets[(size_t)e].push_back({t, wt});
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
#ifdef NC_ADA
                std::vector<std::pair<uint32_t, int>>& hot = moe_hot;
                hot.clear();
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e : moe_active_experts) {
#else
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e = 0; e < E; ++e) {
#endif  // NC_ADA
                    if (!cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
#ifdef NC_ADA
            // Phase 6: group-cap sweep hooks (defaults unchanged: base 4/8, TC 64)
            const int grp_cap_tc = std::min(64, nc_sm89_toggles().grp_cap_tc);  // Phase 0.3: TC s_toks/s_wts[64] bound
            const int grp_cap_base = nc_sm89_toggles().grp_cap_base; // 0 = latent-dim-derived default
            const size_t eff_base_g = grp_cap_base > 0 ? std::min((size_t)grp_cap_base, base_gpu_g) : base_gpu_g;
            const size_t max_gpu_g  = (T >= 32 && nc_tc_ok(g.sm_version) && mxfp4_tc_shape) ? (size_t)grp_cap_tc : eff_base_g;
            const size_t max_peer_g = (T >= 32 && peer.active() && nc_tc_ok(peer.sm_version) && mxfp4_tc_shape) ? (size_t)grp_cap_tc : eff_base_g;

#else
            const size_t max_gpu_g  = (T >= 32 && nc_tc_ok(g.sm_version) && mxfp4_tc_shape) ? 64 : base_gpu_g;
            const size_t max_peer_g = (T >= 32 && peer.active() && nc_tc_ok(peer.sm_version) && mxfp4_tc_shape) ? 64 : base_gpu_g;
#endif  // NC_ADA

            GpuGroupPacket* hgp = nullptr;
            GpuGroupPacket* php = nullptr;
            if (can_grp_pkt) {
                const int gslot = g.group_pkt_cur;
                g.group_pkt_cur = (gslot + 1) % GpuCtx::GROUP_PKT_RING;
                plan.grp_pkt_slot = gslot;
                plan.use_group_pkt = true;
                hgp = g.h_group_pkt + gslot;
                if (peer.active() && peer.h_group_pkt != nullptr) {
                    const int pslot_g = peer.group_pkt_cur;
                    peer.group_pkt_cur = (pslot_g + 1) % PeerCtx::GROUP_PKT_RING;
                    plan.peer_grp_pkt_slot = pslot_g;
                    plan.use_peer_group_pkt = true;
                    php = peer.h_group_pkt + pslot_g;
                }
            }
            GpuExpertGroup* g_grps_dst = hgp ? hgp->groups  : g.h_groups;
            int32_t*        g_toks_dst = hgp ? hgp->tok_idx : g.h_task_tok;
            float*          g_wts_dst  = hgp ? hgp->weights : g.h_task_wt;
            GpuExpertGroup* p_grps_dst = php ? php->groups  : peer.h_groups;
            int32_t*        p_toks_dst = php ? php->tok_idx : peer.h_task_tok;
            float*          p_wts_dst  = php ? php->weights : peer.h_task_wt;

            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            const bool use_pcie_cold =
                (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 && nc_tc_ok(g.sm_version) &&
                !m.pinned_mxfp4_no_host && !m.slices.empty() &&
                (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT);
#ifdef NC_ADA
            // Phase 4 (research (d)): launch largest expert groups first to
            // smooth wave-tail idle gaps (stable: expert-id order on ties).
            std::vector<int>& expert_order = moe_expert_order;
            expert_order.clear();
            for (int e : moe_active_experts)
                if (!gpu_buckets[(size_t)e].empty() || !peer_buckets[(size_t)e].empty() ||
                    !cpu_buckets[(size_t)e].empty())
                    expert_order.push_back(e);
            std::stable_sort(expert_order.begin(), expert_order.end(), [&](int a, int b) {
                const size_t sa = gpu_buckets[(size_t)a].size() + peer_buckets[(size_t)a].size();
                const size_t sb = gpu_buckets[(size_t)b].size() + peer_buckets[(size_t)b].size();
                return sa > sb;
            });
            for (int e : expert_order) {
#else
            for (int e = 0; e < E; ++e) {
#endif  // NC_ADA
                const auto& gb = gpu_buckets[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
#ifdef NC_ADA
                        plan.max_gpu_grp_cnt = std::max(plan.max_gpu_grp_cnt, c);
                        plan.gpu_group_counts.push_back(c);
#endif  // NC_ADA
                        g_grps_dst[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g_toks_dst[tok_off + j] = gb[i + j].first;
                            g_wts_dst[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
#ifdef NC_ADA
                            plan.max_peer_grp_cnt = std::max(plan.max_peer_grp_cnt, c);
#endif  // NC_ADA
                            p_grps_dst[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                p_toks_dst[p_tok_off + j] = pb[i + j].first;
                                p_wts_dst[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                auto& cb = cpu_buckets[(size_t)e];
                if (!cb.empty()) {
#ifdef NC_ADA
                    // Part C-measure experiment: small-token cold tails can run
                    // on the CPU pool in parallel with PCIe streaming.
                    const int pcie_min_toks = nc_sm89_toggles().pcie_min_exp_toks;
                    if (use_pcie_cold && (int)cb.size() > pcie_min_toks &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                        stats.pcie_expert_lookups += cb.size();
                        stats.pcie_cold_bytes += m.eb.total();
                        stats.cold_experts += 1;
                        stats.cold_tokens += cb.size();
                        const size_t n = cb.size();
                        stats.cold_hist[n <= 1 ? 0 : n <= 4 ? 1 : n <= 16 ? 2 : n <= 32 ? 3 : n <= 64 ? 4 : 5] += 1;
                        plan.cold_pcie.push_back({e, std::move(cb)});
                    } else {
                        stats.cpu_expert_misses += cb.size();
#else
                    if (use_pcie_cold && (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                        plan.cold_pcie.push_back({e, std::move(cb)});
                    } else {
#endif  // NC_ADA
                        for (size_t i = 0; i < cb.size(); i += 8) {
                            int c = (int)std::min<size_t>(8, cb.size() - i);
                            CpuExpertGroup cg;
                            cg.fmt       = m.slices[(size_t)e].fmt;
                            cg.w1_qtype  = m.w1_qtype;
                            cg.w2_qtype  = m.w2_qtype;
                            cg.w1_packed = m.host_w1_p(e);
                            cg.w1_scale  = m.host_w1_s(e);
                            cg.w2_packed = m.host_w2_p(e);
                            cg.w2_scale  = m.host_w2_s(e);
                            cg.count     = c;
                            for (int j = 0; j < c; ++j) {
                                cg.token_idx[j] = cb[i + j].first;
                                cg.weight[j]    = cb[i + j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                }
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            if (grp_cnt > 0) {
#ifdef NC_ADA
                if (hgp && !g.pkts_mapped) {
                    cudaMemcpyAsync(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else if (!hgp) {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
            stats.t_bucket_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - bucket_t0).count();
        }

        // Deferred latent fetch (prefill): only CPU-miss or peer paths consume
        // h_latent_in on the host. Queue the D2H now (stream-ordered before the
        // grouped kernels execute_moe is about to launch) and wait for it here;
        // the GPU-resident experts never needed it on the critical path.
        if (!single_d2h && !capturing && (!plan.cpu_groups.empty() || peer.active())) {
            // Phase 2.2: compact CPU-miss fetch for prefill (T>=32, no peer):
            // gather only the U unique referenced latent rows (BF16) instead of
            // copying/memset-ing/adding the full T*L f32 image.
            const bool want_compact = (T >= 32 && !plan.cpu_groups.empty() && !peer.active());
            bool did_compact = false;
            if (want_compact) {
                cpu_uniq_toks.clear();
                for (const auto& cg : plan.cpu_groups)
                    for (int j = 0; j < cg.count; ++j) cpu_uniq_toks.push_back(cg.token_idx[j]);
                std::sort(cpu_uniq_toks.begin(), cpu_uniq_toks.end());
                cpu_uniq_toks.erase(std::unique(cpu_uniq_toks.begin(), cpu_uniq_toks.end()), cpu_uniq_toks.end());
                const int U = (int)cpu_uniq_toks.size();
                std::string aerr;
                bool alloc_ok = true;
                if ((size_t)U > g.uniq_cap) {
                    g.d_uniq_toks = g.dev_alloc<int32_t>((size_t)U, aerr);
                    if (g.d_uniq_toks) g.uniq_cap = (size_t)U; else alloc_ok = false;
                }
                const size_t need_elems = (size_t)U * (size_t)L;
                if (alloc_ok && need_elems > g.gather_cap_elems) {
                    g.d_latent_gather_bf16 = g.dev_alloc<__nv_bfloat16>(need_elems, aerr);
                    if (g.d_latent_gather_bf16) g.gather_cap_elems = need_elems; else alloc_ok = false;
                }
                if (alloc_ok && U > 0) {
                    // Invariant: this synchronous copy may overwrite d_uniq_toks only
                    // because the previous layer's scatter (reading it on g.stream) is
                    // ordered before this point by the ev_router host sync at the top
                    // of sync_and_dispatch_moe. Do not remove that sync or make this
                    // copy async on g.stream without switching to a pinned double buffer.
                    cudaMemcpy(g.d_uniq_toks, cpu_uniq_toks.data(), (size_t)U * sizeof(int32_t), cudaMemcpyHostToDevice);
                    // Gather+D2H on copy_stream (latent ready at ev_router, already
                    // host-synced above): runs in parallel with mixer/shared queued
                    // on g.stream instead of behind them, so the CPU pool starts ASAP.
                    cudaStreamWaitEvent(g.copy_stream, g.ev_router, 0);
                    nc_gather_bf16_rows(g.d_latent_gather_bf16, g.d_latent_in + (size_t)tok_off * L,
                                        g.d_uniq_toks, U, L, g.copy_stream);
                    cpu_compact_bf16.resize(need_elems);
                    cudaMemcpyAsync(cpu_compact_bf16.data(), g.d_latent_gather_bf16, need_elems * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, g.copy_stream);
                    cudaEventRecord(g.ev_router_lat, g.copy_stream);
                    {
                        const auto tw0 = std::chrono::steady_clock::now();
                        cudaEventSynchronize(g.ev_router_lat);
                        stats.t_router_lat_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tw0).count();
                    }
                    cpu_compact_f32.resize(need_elems);
                    for (size_t i = 0; i < need_elems; ++i) {
                        const uint32_t u = (uint32_t)cpu_compact_bf16[i] << 16;
                        std::memcpy(&cpu_compact_f32[i], &u, 4);
                    }
                    for (auto& cg : plan.cpu_groups) {
                        for (int j = 0; j < cg.count; ++j) {
                            cg.token_idx[j] = (int)(std::lower_bound(cpu_uniq_toks.begin(), cpu_uniq_toks.end(), cg.token_idx[j]) - cpu_uniq_toks.begin());
                        }
                    }
                    plan.cpu_compact = true;
                    plan.cpu_uniq = U;
                    did_compact = true;
                }
            }
            if (!did_compact) {
                // Same copy_stream placement as the compact path (latent_f32 is
                // ready at ev_router): overlaps mixer/shared on g.stream.
                cudaStreamWaitEvent(g.copy_stream, g.ev_router, 0);
                cudaMemcpyAsync(g.h_latent_in + (size_t)tok_off * L, g.d_latent_in_f32 + (size_t)tok_off * L, (size_t)T * L * sizeof(float),
                                cudaMemcpyDeviceToHost, g.copy_stream);
                cudaEventRecord(g.ev_router_lat, g.copy_stream);
                const auto tw0 = std::chrono::steady_clock::now();
                cudaEventSynchronize(g.ev_router_lat);
                stats.t_router_lat_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tw0).count();
#else
                if (hgp) {
                    cudaMemcpyAsync(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
#endif  // NC_ADA
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                peer.in_ring_busy[islot] = false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
            nc_f32_to_bf16_cpu(h_latf, dst_bf16, (size_t)n_lat);

            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
            peer.in_ring_busy[islot] = true;

            if (!plan.use_grouped_gpu) {
                const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                const int32_t*        pp_tk = peer.d_task_tok;
                const float*          pp_wt = peer.d_task_wt;
                if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                    peer.h_task_pkt + plan.peer_pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                    pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                    pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                    pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                    pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                    pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                    pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                } else {
                    int pcnt = plan.n_peer_tasks;
                    cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                }
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                }
            } else {
                const GpuExpertGroup* p_grps = peer.d_groups;
                const int32_t*        p_toks = peer.d_task_tok;
                const float*          p_wts  = peer.d_task_wt;
                if (plan.use_peer_group_pkt && plan.peer_grp_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_group_pkt + plan.peer_grp_pkt_slot,
                                    peer.h_group_pkt + plan.peer_grp_pkt_slot,
                                    sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, peer.stream);
                    p_grps = peer.d_group_pkt[plan.peer_grp_pkt_slot].groups;
                    p_toks = peer.d_group_pkt[plan.peer_grp_pkt_slot].tok_idx;
                    p_wts  = peer.d_group_pkt[plan.peer_grp_pkt_slot].weights;
                } else {
                    cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                    cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                    peer.h2d_groups_pending = true;
                }
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                        p_toks, p_wts, peer.d_moe_inter,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        peer.d_latent_in, p_grps, plan.n_peer_groups,
                        p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                        (T >= 32 && nc_tc_ok(peer.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
#ifdef NC_ADA
        plan.cpu_signal_seq = 0;
        if (g.h_cpu_flag && g.h_cpu_flag[1] != 0u) {
            std::fprintf(stderr, "[nc] STRATA_NC_CPU_SIGNAL: GPU wait on the CPU experts timed out (2 s), aborting\n");
            std::abort();
        }
#endif  // NC_ADA
        if (!plan.cpu_groups.empty()) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
#ifdef NC_ADA
            const int cpu_rows = plan.cpu_compact ? plan.cpu_uniq : T;
            std::memset(h_cpu, 0, (size_t)cpu_rows * L * sizeof(float));
            if (overlap_cpu) {
                // The stream waits with unsigned >=, so zero after wrap would
                // accept a stale completion. Fall back to host waits instead.
                const bool sig = g.h_cpu_flag && T <= 6 && g.cpu_flag_seq != UINT32_MAX;
                plan.cpu_signal_seq = sig ? ++g.cpu_flag_seq : 0u;
                const float* cpu_in = plan.cpu_compact ? cpu_compact_f32.data() : h_latf;
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             cpu_in, h_cpu, cpu_rows, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale,
                                             sig ? g.h_cpu_flag : nullptr, plan.cpu_signal_seq);
                plan.cpu_async_started = true;
            }
        }
    }

    // Phase 3: run GPU routed experts, merge CPU cold experts, latent RMSNorm -> up_proj, async LRU promotion
    // Item G step 3 tail (also used by run_mtp_batch per sub-chunk): latent
    // norm + up-projection for one T-row slice at tok_off.
    void finish_moe_tail(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                         __nv_bfloat16* routed_out, int T, int tok_off = 0) {
        const int L = cfg.expert_latent_dim;
        uint8_t* lat_q8 = (T <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum + (size_t)tok_off * L, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan, int tok_off = 0) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;

        // Part C experiment (STRATA_NC_SM89_COLD_FIRST=1): queue cold batch 0's
        // PCIe staging BEFORE the hot grouped kernels so the copy overlaps
        // them instead of starting after. prepare_batch is shared with the
        // cold loop below; batch 0's compute still runs there in order.
        const __nv_bfloat16* latent_off = g.d_latent_in + (size_t)tok_off * L;
        float* accum_off = g.d_latent_accum + (size_t)tok_off * L;
        const bool cold_tc_shape = (!m.is_kquant && (L & 31) == 0 && (I & 31) == 0);
        const size_t cold_max_cg = m.is_kquant ? ((L > 1024) ? 4u : 8u) : (cold_tc_shape ? 64u : 8u);
        // Phase 0.1 + 2.3: batch by BOTH cold_stage_slots and kMaxMoeInterTasks,
        // splitting a single expert's token list across consecutive batches.
        // Pinned-arena path is non-blocking (host syncs only the copy event
        // that frees host metadata; the previous compute is ordered GPU-side
        // on copy_stream via ev_cold_compute).
        auto prepare_cold_batch = [&](int buf, int exp_idx, int tok_in_exp,
                                      int& next_exp, int& next_tok,
                                      int& batch_exp_start, int& batch_n_exp,
                                      int& c_grps, int& c_toks) {
            const bool arena_pinned = __atomic_load_n(&m.host_arena_pinned, __ATOMIC_ACQUIRE);
            if (arena_pinned) {
                cudaEventSynchronize(g.ev_cold_copy[buf]);
                cudaStreamWaitEvent(g.copy_stream, g.ev_cold_compute[buf], 0);
                // D2D installs from this buffer run on copy_stream, so they are
                // already stream-ordered before the copies queued below.
            } else {
                cudaEventSynchronize(g.ev_cold_compute[buf]);
                if (m.d_spare_pool && g.ev_cold_install[buf]) cudaEventSynchronize(g.ev_cold_install[buf]);
            }
            prof_mark(g, PROF_COLD_H2D, true, g.copy_stream);
            c_grps = 0; c_toks = 0;
            uint8_t* h_stage_base = g.h_cold_stage[buf];
            uint8_t* d_stage_base = g.d_cold_stage[buf];
            const int n_total = (int)plan.cold_pcie.size();
            batch_exp_start = exp_idx;
            int si = 0;
            int cur_exp = exp_idx, cur_tok = tok_in_exp;
            while (cur_exp < n_total && si < g.cold_stage_slots) {
                const int e = plan.cold_pcie[(size_t)cur_exp].first;
                const auto& toks = plan.cold_pcie[(size_t)cur_exp].second;
                const size_t remaining = toks.size() - (size_t)cur_tok;
                if (remaining == 0) { ++cur_exp; cur_tok = 0; continue; }
                const int room = kMaxMoeInterTasks - c_toks;
                if (room <= 0) break;
                const int take = (int)std::min<size_t>((size_t)room, remaining);
                const size_t off = (size_t)si * m.eb.total();
                if (arena_pinned) {
                    cudaMemcpyAsync(d_stage_base + off, m.host_w1_p(e), m.eb.total(),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                } else {
                    std::memcpy(h_stage_base + off, m.host_w1_p(e), m.eb.total());
                }
                const uint8_t* dw1_p = d_stage_base + off;
                const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                for (int ti = cur_tok; ti < cur_tok + take; ) {
                    const int c = (int)std::min<size_t>(cold_max_cg, (size_t)(cur_tok + take - ti));
                    GpuExpertGroup grp;
                    grp.w1_packed  = dw1_p;
                    grp.w1_scale   = dw1_s;
                    grp.w2_packed  = dw2_p;
                    grp.w2_scale   = dw2_s;
                    grp.tok_offset = c_toks;
                    grp.count      = c;
                    g.h_cold_groups[buf][c_grps++] = grp;
                    for (int j = 0; j < c; ++j) {
                        g.h_cold_tok[buf][c_toks + j] = toks[(size_t)ti + j].first;
                        g.h_cold_wt[buf][c_toks + j]  = toks[(size_t)ti + j].second;
                    }
                    c_toks += c;
                    ti += c;
                }
                ++si;
                cur_tok += take;
                if (cur_tok >= (int)toks.size()) { ++cur_exp; cur_tok = 0; }
            }
            batch_n_exp = si;
            next_exp = cur_exp;
            next_tok = cur_tok;
            if (!arena_pinned) {
                cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], (size_t)si * m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
            }
            cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                            cudaMemcpyHostToDevice, g.copy_stream);
            cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                            cudaMemcpyHostToDevice, g.copy_stream);
            cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                            cudaMemcpyHostToDevice, g.copy_stream);
            cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);
            prof_mark(g, PROF_COLD_H2D, false, g.copy_stream);
        };
        int cold_prepped_buf = -1, cold_prepped_grps = 0, cold_prepped_toks = 0;
        int cold_next_exp = 0, cold_next_tok = 0, cold_batch_start0 = 0, cold_batch_n0 = 0;
        // Phase 2.4: W1 pre-quant hoist flag (once per MoE layer call).
        bool w1_pre_done = false;
        const bool w1_pre_applicable = (!m.is_kquant && g.sm_version == 89 &&
            nc_sm89_toggles().prequant_a_mode != Sm89Toggles::PREQUANT_A_OFF &&
            (nc_sm89_toggles().fp8gemm_raw & 1) != 0 && !nc_sm89_toggles().fp8_f16acc);
        const auto cold_t0 = std::chrono::steady_clock::now();
        if (nc_sm89_toggles().cold_first && !plan.cold_pcie.empty()) {
            cold_prepped_buf = g.cold_stage_cur;
            g.cold_stage_cur = (g.cold_stage_cur + 1) % g.cold_bufs_n;
            prepare_cold_batch(cold_prepped_buf, 0, 0,
                               cold_next_exp, cold_next_tok, cold_batch_start0, cold_batch_n0,
                               cold_prepped_grps, cold_prepped_toks);
        }

        prof_mark(g, PROF_HOTMOE, true, g.stream);
        if (plan.n_gpu_tasks > 0) {
            // Part B3 KCOPY: mapped packets are read in place over PCIe; the
            // seq-cst fence orders host packet writes before the kernels below.
            // (Ring slots are only rewritten after the per-layer router sync,
            // so in-flight kernels never see a slot being refilled.)
            if (g.pkts_mapped) {
                stats.mapped_packets += unsigned(plan.use_task_pkt) + unsigned(plan.use_group_pkt);
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
            }
            const GpuTaskPacket* tpkt = !plan.use_task_pkt ? nullptr
                : (g.pkts_mapped ? &g.d_task_pkt_mapped[plan.pkt_slot] : &g.d_task_pkt[plan.pkt_slot]);
            const GpuGroupPacket* gpkt = !plan.use_group_pkt ? nullptr
                : (g.pkts_mapped ? &g.d_group_pkt_mapped[plan.grp_pkt_slot] : &g.d_group_pkt[plan.grp_pkt_slot]);
            const uint8_t* const* dp_w1 = tpkt ? tpkt->w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = tpkt ? tpkt->s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = tpkt ? tpkt->w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = tpkt ? tpkt->s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = tpkt ? tpkt->tok_idx : g.d_task_tok;
            const float*          dp_wt = tpkt ? tpkt->weights : g.d_task_wt;

            const GpuExpertGroup* dg_grps = gpkt ? gpkt->groups  : g.d_groups;
            const int32_t*        dg_toks = gpkt ? gpkt->tok_idx : g.d_task_tok;
            const float*          dg_wts  = gpkt ? gpkt->weights : g.d_task_wt;

            if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, latent_off, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, accum_off,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else if (plan.n_gpu_tasks <= kMaxMoeInterTasks) {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, (T <= 6) ? nullptr : latent_off, T,
                        dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dg_toks, dg_wts, g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, accum_off,
                        L, I, cfg.clamp_scale, g.stream);
                } else {
                    // Phase 2.1: slices launch back-to-back on g.stream directly
                    // from the resident d_groups/d_task_* with inter_tok_base —
                    // zero stream drains, zero s_* rebuilds, zero extra copies.
                    size_t task_base = 0;
                    int g0 = 0;
                    while (g0 < plan.n_gpu_groups) {
                        int g1 = g0, tasks = 0;
                        while (g1 < plan.n_gpu_groups) {
                            const int c = plan.gpu_group_counts[(size_t)g1];
                            if (tasks > 0 && tasks + c > kMaxMoeInterTasks) break;
                            tasks += c; ++g1;
                        }
                        nc_kquant_experts_gpu_grouped(
                            m.w1_qtype, m.w2_qtype, (T <= 6) ? nullptr : latent_off, T,
                            dg_grps + g0, (g1 - g0), tasks,
                            dg_toks, dg_wts, g.d_moe_inter,
                            g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, accum_off,
                            L, I, cfg.clamp_scale, g.stream, (int32_t)task_base);
                        task_base += (size_t)tasks;
                        g0 = g1;
                    }
                }
            } else if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    latent_off, dp_w1, dp_s1, dp_w2, dp_s2,
                    dp_tk, dp_wt, g.d_moe_inter, accum_off,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                    // Part A5: never hand the kernel more task rows than the
                    // partials buffer holds; excess falls back to atomics.
                    (nc_moe_deterministic_enabled() && plan.n_gpu_tasks <= g.moe_partials_cap)
                        ? g.d_moe_partials : nullptr, T);
            } else {
                const bool use_tc_g = (T >= 32 && nc_tc_ok(g.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4);
                if (plan.n_gpu_tasks <= kMaxMoeInterTasks) {
                    nc_mxfp4_experts_gpu_grouped(
                        latent_off, dg_grps, plan.n_gpu_groups,
                        dg_toks, dg_wts, g.d_moe_inter, accum_off,
                        L, I, cfg.clamp_scale, g.stream,
                        use_tc_g, T, plan.n_gpu_tasks, plan.max_gpu_grp_cnt,
                        0, w1_pre_done);
                    if (w1_pre_applicable) w1_pre_done = true;
                } else {
                    // Phase 2.1: back-to-back slices from resident groups/tasks.
                    size_t task_base = 0;
                    int g0 = 0;
                    while (g0 < plan.n_gpu_groups) {
                        int g1 = g0, tasks = 0, smax = 0;
                        while (g1 < plan.n_gpu_groups) {
                            const int c = plan.gpu_group_counts[(size_t)g1];
                            if (tasks > 0 && tasks + c > kMaxMoeInterTasks) break;
                            tasks += c; smax = std::max(smax, c); ++g1;
                        }
                        nc_mxfp4_experts_gpu_grouped(
                            latent_off, dg_grps + g0, (g1 - g0),
                            dg_toks, dg_wts, g.d_moe_inter, accum_off,
                            L, I, cfg.clamp_scale, g.stream,
                            use_tc_g, T, tasks, smax,
                            (int32_t)task_base, w1_pre_done);
                        if (w1_pre_applicable) w1_pre_done = true;
                        task_base += (size_t)tasks;
                        g0 = g1;
                    }
                }
            }
        }

        prof_mark(g, PROF_HOTMOE, false, g.stream);
        // Stream cold host-RAM experts over PCIe into ping-pong GPU staging and run on WMMA TC (overlaps with Peer GPU!)
        if (!plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = cold_tc_shape;
            const int n_total = (int)plan.cold_pcie.size();
            // The cursor tracks completed work, not queued copies. Even when
            // the prefetched batch covers every expert, it still needs W1/W2.
            int cold_exp = 0, cold_tok_in_exp = 0;
            bool first_batch = true;
            while (cold_exp < n_total) {
                int buf, c_grps, c_toks, batch_start, batch_n_exp, next_exp, next_tok;
                if (first_batch && cold_prepped_buf >= 0) {
                    ++stats.cold_first_batches;
                    buf = cold_prepped_buf;
                    c_grps = cold_prepped_grps;
                    c_toks = cold_prepped_toks;
                    batch_start = cold_batch_start0;
                    batch_n_exp = cold_batch_n0;
                    next_exp = cold_next_exp;
                    next_tok = cold_next_tok;
                } else {
                    buf = g.cold_stage_cur;
                    g.cold_stage_cur = (g.cold_stage_cur + 1) % g.cold_bufs_n;
                    prepare_cold_batch(buf, cold_exp, cold_tok_in_exp,
                                       next_exp, next_tok, batch_start, batch_n_exp,
                                       c_grps, c_toks);
                }
                const bool is_first_batch = first_batch;
                first_batch = false;
                const int base = batch_start;

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                prof_mark(g, PROF_COLD_KERNEL, true, g.stream);
                if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (is_first_batch && plan.n_gpu_tasks == 0) ? latent_off : nullptr;
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, accum_off,
                        L, I, cfg.clamp_scale, g.stream);
                } else {
                    // Cold offsets restart at zero in each buffer. Reuse W1 only;
                    // leave W2 quantization inline (n_task_rows = 0).
                    nc_mxfp4_experts_gpu_grouped(
                        latent_off, g.d_cold_groups[buf], c_grps,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, accum_off,
                        L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape, T, 0,
                        static_cast<int>(cold_max_cg), 0, w1_pre_done);
                    if (w1_pre_applicable) w1_pre_done = true;
                }
                prof_mark(g, PROF_COLD_KERNEL, false, g.stream);
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
                // Part B: D2D-install just-staged promotion candidates into
                // spare slots (bytes already on-GPU; no PCIe re-stream).
                // copy_stream waits on this batch's compute event before
                // reading the staging buffer (two-way sync with prepare).
                if (m.d_spare_pool && !m.promo_in_flight && !plan.promote_candidates.empty()) {
                    int installed = 0;
                    bool waited = false;
                    for (int cand : plan.promote_candidates) {
                        if (installed >= m.spare_slots) break;
                        if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                        int si_found = -1;
                        for (int si3 = 0; si3 < batch_n_exp; ++si3) {
                            if (plan.cold_pcie[(size_t)(base + si3)].first == cand) { si_found = si3; break; }
                        }
                        if (si_found < 0) continue;
                        if (!waited) {
                            cudaStreamWaitEvent(g.copy_stream, g.ev_cold_compute[buf], 0);
                            waited = true;
                        }
                        cudaMemcpyAsync(m.spare_slot_base(installed, m.eb),
                                        g.d_cold_stage[buf] + (size_t)si_found * m.eb.total(),
                                        m.eb.total(), cudaMemcpyDeviceToDevice, g.copy_stream);
                        m.promo_cands[installed] = cand;
                        m.promo_slots[installed] = installed;
                        m.expert_hits[(size_t)cand] = 0;
                        ++installed;
                        stats.lru_promotions++;
                    }
                    if (installed > 0) {
                        cudaEventRecord(g.ev_cold_install[buf], g.copy_stream);
                        cudaEventRecord(m.promo_ev, g.copy_stream);
                        m.promo_count = installed;
                        m.promo_in_flight = true;
                        m.promo_from_spare = true;
                        m.promo_safe_ts = plan.pre_chunk_lru;
                    }
                }
                cold_exp = next_exp;
                cold_tok_in_exp = next_tok;
            }
            {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - cold_t0).count();
                stats.t_cold_ms += ms;
                stats.pcie_wall_ms += ms;
#else
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale);
                plan.cpu_async_started = true;
            }
        }
    }

    // Phase 3: run GPU routed experts, merge CPU cold experts, latent RMSNorm -> up_proj, async LRU promotion
    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;

        if (plan.n_gpu_tasks > 0) {
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuExpertGroup* dg_grps = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dg_toks = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const float*          dg_wts  = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;

            if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, (T <= 6) ? nullptr : g.d_latent_in, T,
                        dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dg_toks, dg_wts, g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                }
            } else if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                    dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream);
            } else {
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, dg_grps, plan.n_gpu_groups,
                    dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream,
                    (T >= 32 && nc_tc_ok(g.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
            }
        }

        // Stream cold host-RAM experts over PCIe into ping-pong GPU staging and run on WMMA TC (overlaps with Peer GPU!)
        if (!plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = (!m.is_kquant && (L & 31) == 0 && (I & 31) == 0);
            const size_t max_cg = m.is_kquant ? ((L > 1024) ? 4u : 8u) : (mxfp4_tc_shape ? 64u : 8u);
            const int n_total = (int)plan.cold_pcie.size();
            for (int base = 0; base < n_total; base += g.cold_stage_slots) {
                const int buf = g.cold_stage_cur;
                g.cold_stage_cur ^= 1;
                const int n_exp = std::min(g.cold_stage_slots, n_total - base);
                cudaEventSynchronize(g.ev_cold_compute[buf]);

                int c_grps = 0, c_toks = 0;
                uint8_t* h_stage_base = g.h_cold_stage[buf];
                uint8_t* d_stage_base = g.d_cold_stage[buf];
                for (int si = 0; si < n_exp; ++si) {
                    const int e = plan.cold_pcie[(size_t)(base + si)].first;
                    const auto& toks = plan.cold_pcie[(size_t)(base + si)].second;
                    const size_t off = (size_t)si * m.eb.total();
                    std::memcpy(h_stage_base + off, m.host_w1_p(e), m.eb.total());
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = dw2_p;
                        grp.w2_scale   = dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        g.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_cold_tok[buf][c_toks + j] = toks[ti + j].first;
                            g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                        }
                        c_toks += c;
                    }
                }
                cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], (size_t)n_exp * m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_cold_groups[buf], c_grps,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape);
                }
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
#endif  // NC_ADA
            }
        }

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
#ifdef NC_ADA
                nc_add_f32(accum_off, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(accum_off, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        if (!plan.cpu_groups.empty()) {
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            if (plan.cpu_async_started && plan.cpu_signal_seq != 0u) {
                // STRATA_NC_CPU_SIGNAL: the pool raises the flag after writing
                // h_cpu; the GPU waits, the host goes on queueing (2 s guard).
                nc_wait_flag_ge(g.d_cpu_flag, plan.cpu_signal_seq, g.stream, nullptr, 2000000000ULL, g.d_cpu_flag_to);
                ++stats.cpu_stream_waits;
                plan.cpu_async_started = false;
            } else if (plan.cpu_async_started) {
                const auto tw0 = std::chrono::steady_clock::now();
                cpu_pool->wait_groups_async();
                stats.t_cpu_wait_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tw0).count();
                plan.cpu_async_started = false;
            } else {
                if (g.h_cpu_flag) {
                    const auto tw0 = std::chrono::steady_clock::now();
                    cpu_pool->wait_groups_async();   // a signalled job may still run
                    stats.t_cpu_wait_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tw0).count();
                }
                const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                const float* h_lat_sync = plan.cpu_compact ? cpu_compact_f32.data()
                    : (sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in + (size_t)tok_off * L);
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, plan.cpu_compact ? plan.cpu_uniq : T, L, I, cfg.clamp_scale);
            }
            if (plan.cpu_compact) {
                // Phase 2.2: H2D only U compact rows, scatter-add into accum.
                cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)plan.cpu_uniq * L * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
                nc_scatter_add_f32_rows(accum_off, g.d_latent_cpu_in, g.d_uniq_toks, plan.cpu_uniq, L, g.stream);
            } else if (g.d_latent_cpu_ring_mapped[plan.cpu_slot] != nullptr &&
                (T <= 6 || nc_sm89_toggles().cpu_zerocopy)) {
                // Part B3 CPU_ZEROCOPY: add kernel reads the mapped ring slot
                // directly over PCIe; event AFTER the add orders slot reuse.
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                nc_add_f32_zc(accum_off, g.d_latent_cpu_ring_mapped[plan.cpu_slot],
                              (int64_t)T * L, g.stream);
                ++stats.mapped_adds;
                cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
            } else {
                cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
                nc_add_f32(accum_off, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
            }
            g.cpu_ring_busy[plan.cpu_slot] = true;
        }

        // Item G: rmsnorm+up tail moved to finish_moe_tail (per-sub-chunk in
        // forward; run_mtp_batch calls it inline after this returns).

        // Async non-blocking LRU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
        if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                   : std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int launched = 0;
            const bool spare_mode = m.d_spare_pool != nullptr && m.spare_slots > 0;
            const int eff_max_b = spare_mode ? std::min(max_b, m.spare_slots) : max_b;
            for (int ci = 0; ci < eff_max_b; ++ci) {
                int cand = plan.promote_candidates[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                if (spare_mode) {
                    // Part B: copy into a spare slot; victim eviction deferred
                    // to commit (D2D swap). First launch waits out any prior
                    // commit D2D tail still reading the spare.
                    if (launched == 0 && m.promo_ev != nullptr &&
                        cudaEventQuery(m.promo_ev) != cudaSuccess) break;
                    int spare_idx = -1;
                    for (int si2 = 0; si2 < m.spare_slots; ++si2) {
                        bool used = false;
                        for (int pi = 0; pi < launched; ++pi)
                            if (m.promo_slots[pi] == si2) { used = true; break; }
                        if (!used) { spare_idx = si2; break; }
                    }
                    if (spare_idx < 0) break;
                    int ri2 = g.promo_ring_cur;
                    if (g.h_promo_ring[ri2] == nullptr || cudaEventQuery(g.promo_ring_ev[ri2]) != cudaSuccess) break;
                    if (__atomic_load_n(&m.host_arena_pinned, __ATOMIC_ACQUIRE)) {
                        cudaMemcpyAsync(m.spare_slot_base(spare_idx, m.eb),
                                        m.host_w1_p(cand), m.eb.total(),
                                        cudaMemcpyHostToDevice, g.copy_stream);
                    } else {
                        std::memcpy(g.h_promo_ring[ri2], m.host_w1_p(cand), m.eb.total());
                        cudaMemcpyAsync(m.spare_slot_base(spare_idx, m.eb),
                                        g.h_promo_ring[ri2], m.eb.total(),
                                        cudaMemcpyHostToDevice, g.copy_stream);
                    }
                    cudaEventRecord(g.promo_ring_ev[ri2], g.copy_stream);
                    g.promo_ring_cur = (ri2 + 1) % GpuCtx::PROMO_RING;
                    m.promo_cands[launched] = cand;
                    m.promo_slots[launched] = spare_idx;
                    m.expert_hits[(size_t)cand] = 0;
                    ++launched;
                    stats.lru_promotions++;
                    continue;
                }
#else
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        if (!plan.cpu_groups.empty()) {
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
            } else {
                const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                const float* h_lat_sync = sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in;
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
            g.cpu_ring_busy[plan.cpu_slot] = true;
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }

        uint8_t* lat_q8 = (T <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);

        // Async non-blocking LRU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
        if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                   : std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int launched = 0;
            for (int ci = 0; ci < max_b; ++ci) {
                int cand = plan.promote_candidates[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
#endif  // NC_ADA
                int ri = g.promo_ring_cur;
                if (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) break;
                int victim_slot = -1;
                uint64_t best_ts = UINT64_MAX;
                for (int sl = 0; sl < m.vram_slots; ++sl) {
                    if (m.slot_to_expert[(size_t)sl] < 0) {
                        bool already_claimed = false;
                        for (int pi = 0; pi < launched; ++pi) {
                            if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                        }
                        if (!already_claimed) { victim_slot = sl; break; }
                    }
                    if (m.slot_to_expert[(size_t)sl] >= 0 &&
                        m.slot_last_use[(size_t)sl] <= safe_ts_cap &&
                        m.slot_last_use[(size_t)sl] < best_ts) {
                        best_ts = m.slot_last_use[(size_t)sl];
                        victim_slot = sl;
                    }
                }
                if (victim_slot < 0) break;
                int old_e = m.slot_to_expert[(size_t)victim_slot];
                if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                m.slot_to_expert[(size_t)victim_slot] = -1;
#ifdef NC_ADA
                if (__atomic_load_n(&m.host_arena_pinned, __ATOMIC_ACQUIRE)) {
                    // Phase 3.1a: arena is cudaHostRegister-pinned; H2D directly
                    // from host RAM (skips the staging-ring memcpy).
                    cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                    m.host_w1_p(cand), m.eb.total(),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                } else {
                    std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand), m.eb.total());
                    cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                    g.h_promo_ring[ri], m.eb.total(),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                }
#else
                std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand), m.eb.total());
                cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                g.h_promo_ring[ri], m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
#endif  // NC_ADA
                cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                m.expert_hits[(size_t)cand] = 0;
                ++launched;
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
#ifdef NC_ADA
                m.promo_from_spare = spare_mode;
                m.promo_safe_ts = safe_ts_cap;
            }
        }
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       bool is_speculative_draft = false, int tok_off = 0) {
#else
            }
        }
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       bool is_speculative_draft = false) {
#endif  // NC_ADA
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
#ifdef NC_ADA
            queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T, nullptr, tok_off);
        }

        prefix_kv.on_mtp_write(m.pos, tok_ids, T, is_speculative_draft, checkpoints);
        run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T);
        m.pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T, nullptr, tok_off);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out + (size_t)tok_off * H, T);
        sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan, tok_off);
        finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out + (size_t)tok_off * H, T, stats, plan, tok_off);
        finish_moe_tail(gl, m.moe, cfg, gl.d_routed_out + (size_t)tok_off * H, T, tok_off);

        nc_add_bf16(gl.d_routed_out + (size_t)tok_off * H, gl.d_shared_out + (size_t)tok_off * H, gl.d_ffn_out, (int64_t)T * H, gl.stream);
#else
            queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T);
        }

        prefix_kv.on_mtp_write(m.pos, tok_ids, T, is_speculative_draft, checkpoints);
        // MTP and host-backed KV are mutually exclusive at load time.
        (void)run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T);
        m.pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
        finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
#endif  // NC_ADA
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

#ifdef NEMOCHONK_FULL
#include "nc_dmtp5_block.inc"
#endif
    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      bool is_speculative_draft = false) {
        run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft);
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::unload() {
    if (!impl_) return;
#ifndef NC_ADA
    edit_pp8_cancel();
#endif  // NC_ADA
    if (!impl_->eprof_path.empty() && cfg_.num_moe_layers > 0 && cfg_.num_experts > 0) {
        std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
        Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
        bool any_new = false;
        int moe_idx = 0;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const uint64_t h = bw.moe.profile_hits[(size_t)e];
                    if (h > 0) any_new = true;
                    uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                    dst = (dst * 7u) / 8u + h;
                }
            }
            moe_idx++;
        }
        if (any_new) Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
    }
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
#ifdef NC_ADA
    nc_mxfp4_fp8_pre_scratch_release();  // Phase 2.4: free static FP8 prequant caches
#endif  // NC_ADA
    for (auto& g : impl_->gpus) {
        if (g.copy_stream) { cudaSetDevice(g.dev_id); cudaStreamSynchronize(g.copy_stream); }
    }
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (auto& g : impl_->gpus) g.free_all();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
#ifdef NEMOCHONK_FULL
    impl_->dflash2.free_all();
    impl_->dmtp5 = Dmtp5Weights{};
    impl_->df_cost = {};
    impl_->df_prompt = 0;
#endif
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->mmproj.unload();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->checkpoints.clear();
    impl_->prefix_kv.clear();
    cur_pos_ = 0;
    active_tokens_.clear();
}

NcHostLink nc_probe_host_link(int dev) {
    NcHostLink r;
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return r; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        r.total_mem = prop.totalGlobalMem;
        r.sm_version = prop.major * 10 + prop.minor;
    }
    constexpr size_t kBig = 64ull << 20;
    constexpr size_t kSmall = 4096;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = cudaMallocHost(&h, kBig) == cudaSuccess && cudaMalloc(&d, kBig) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    if (ok) {
        std::memset(h, 0, kBig);
        ok = cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;                                   // warm-up
        std::vector<float> ms_runs;
        for (int i = 0; ok && i < 3; ++i) {
            float ms = 0.0f;
            ok = cudaEventRecord(e0, s) == cudaSuccess &&
                 cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            if (ok) ms_runs.push_back(ms);
        }
        std::vector<double> us;
        for (int i = 0; ok && i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(h, d, kSmall, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (ok && ms_runs.size() == 3 && !us.empty()) {
            std::sort(ms_runs.begin(), ms_runs.end());
            std::sort(us.begin(), us.end());
            if (ms_runs[1] > 0.0f) {
                r.h2d_gbs = (double)kBig / 1e9 / (ms_runs[1] / 1e3);
                r.d2h_small_us = us[us.size() / 2];
                r.ok = true;
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (s) cudaStreamDestroy(s);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
    return r;
}

bool NcEngine::load(const NcEngineOpts& requested, std::string& err) {
#ifdef NC_ADA
    nc_sm89_toggles_print(); // Phase 8: resolved toggle table, once per load
#endif  // NC_ADA
    unload();
    opts_ = requested;
    const auto& opts = opts_;
    {
        const char* eg = std::getenv("STRATA_NC_CUDA_GRAPH");   // used only when --cuda-graph is not given
        impl_->seg_graphs_on = opts.cuda_graph >= 0 ? opts.cuda_graph != 0 : (eg != nullptr && std::atoi(eg) != 0);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        if (impl_->seg_graphs_on) {
            std::fprintf(stderr, "[nc] --cuda-graph requires ROCm 6.2+ (hipEventRecordExternal); disabled on this HIP build\n");
            impl_->seg_graphs_on = false;
        }
#endif
        if (impl_->seg_graphs_on) std::fprintf(stderr, "[nc] --cuda-graph: GDP decode / verify segments run as CUDA graphs\n");
    }
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
#ifdef NEMOCHONK_FULL
    const auto& switches = nc_sm89_toggles();
    const bool native_text = !impl_->is_gguf && opts.gpu_ids.size() == 1 &&
        nc_device_sm_version(opts.gpu_ids.front()) == 89 && !switches.idx_fp8 &&
        !switches.dense_q8 && switches.gdp_q8_scope == Sm89Toggles::GDP_Q8_OFF;
    const auto mode = df15_q4::parse(std::getenv("DF15_Q4"), std::getenv("DF14_Q8"),
                                     std::getenv("STRATA_NC_DF2_Q8"));
    if (!nc_full::resolve(opts_, cfg_, native_text, impl_->seg_graphs_on,
                          edit_pp8::env_enabled(std::getenv("STRATA_NC_EDIT_PP8")),
                          edit_pp8::env_enabled(std::getenv("STRATA_NC_RAM_CACHE")),
                          mode.mode == df15_q4::Mode::Q4Body, err)) return false;
#endif
    if (opts.kv_type != NcKvType::BF16 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if (opts.kv_resident_tokens != 0) {
        if (opts.kv_resident_tokens < 0 || opts.kv_resident_tokens > opts.max_ctx ||
            impl_->is_gguf || opts.gpu_ids.size() != 1 || opts.peer_device >= 0 || opts.load_mtp ||
            opts.kv_type != NcKvType::Q8_0 || cfg_.n_kv_heads != 1 || cfg_.head_dim != 256 ||
            cfg_.n_heads != 16 || cfg_.num_moe_layers != 28 || cfg_.expert_latent_dim != 768) {
            err = "--kv-resident needs Nano safetensors, one CUDA GPU, --kv q8_0, --mtp 0 and 0 < N <= --ctx";
            return false;
        }
        const int dev = opts.gpu_ids.front();
        NC_CUDA_CHECK(cudaSetDevice(dev));
        const auto probe = nc_vmm_chunk_new_host(dev, nc_vmm_granularity(dev));
        if (!probe) {
            err = "--kv-resident needs CUDA 12.6+ and pinned host VMM support";
            return false;
        }
        nc_vmm_chunk_free(probe);
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    impl_->max_eb_total = impl_->eb.total();
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.resize((size_t)cfg_.num_experts);
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
#ifdef NC_ADA
        if (nc_sm89_fast_enabled()) {
            // Phase 3.1b: compute stream highest priority, copy stream lowest,
            // so promotion H2D never delays compute issue on the same device.
            int pri_lo = 0, pri_hi = 0;
            NC_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&pri_lo, &pri_hi));
            NC_CUDA_CHECK(cudaStreamCreateWithPriority(&g.stream, cudaStreamNonBlocking, pri_hi));
            NC_CUDA_CHECK(cudaStreamCreateWithPriority(&g.copy_stream, cudaStreamNonBlocking, pri_lo));
        } else {
            NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
            NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        }
#else
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
#endif  // NC_ADA
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
#if !defined(STRATA_USE_HIP)
        // Reserve a fixed 32 MiB cuBLAS workspace up front so runtime elastic KV growth never causes
        // on-demand cuBLAS workspace cudaMalloc failures for new prefill shapes (#10711).
        if (cudaMalloc(&g.d_cublas_ws, 32u << 20) == cudaSuccess) {
            cublasSetWorkspace(g.cublas, g.d_cublas_ws, 32u << 20);
        } else {
            cudaGetLastError();
            g.d_cublas_ws = nullptr;
        }
#endif
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        const int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    int Tmax = opts.max_chunk;
    if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        size_t model_bytes = 0;
        if (impl_->is_gguf) {
            for (const auto& kv : impl_->gguf.tensors()) model_bytes += (size_t)kv.second.nbytes;
        } else {
            for (const auto& kv : impl_->st.tensors) model_bytes += kv.second.nbytes;
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
#ifdef NC_ADA
        const size_t kv_tok_b = opts.kv_resident_tokens > 0
            ? (size_t)std::min(opts.max_ctx, opts.kv_resident_tokens) * 2u * kv_row_b +
              (size_t)opts.max_ctx * (size_t)cfg_.dsa_head_dim * 2u   // --kv-resident: K/V device bytes are the resident slice; indexer stays device-resident full-length
            : (size_t)opts.max_ctx * (2u * kv_row_b + (size_t)cfg_.dsa_head_dim * 2u);
        const size_t kv_est = kv_tok_b * (size_t)cfg_.num_dsa_layers;
#else
        const int device_rows = opts.kv_resident_tokens ? opts.kv_resident_tokens : opts.max_ctx;
        const size_t kv_est = (size_t)cfg_.num_dsa_layers *
            ((size_t)device_rows * 2u * kv_row_b + (size_t)opts.max_ctx * cfg_.dsa_head_dim * 2u);
#endif  // NC_ADA
        const size_t need_b = model_bytes + kv_est;
        const size_t headroom = (sum_free_b > need_b) ? (sum_free_b - need_b) : 0;
        const bool allow_1024 = (opts.peer_device >= 0 || n_gpus > 1 || sum_free_b >= (20ULL << 30));
        if (headroom >= (8ULL << 30))                                        Tmax = 4096;
        else if (headroom >= (4ULL << 30))                                   Tmax = 2048;
        else if (headroom >= (1536ULL << 20) || (allow_1024 && sum_free_b >= (12ULL << 30))) Tmax = 1024;
        else                                                                 Tmax = 256;
    }
    if (opts.neural_draft()) Tmax = std::min(Tmax, 2048);
    opts_.max_chunk = Tmax;
#ifdef NC_ADA
    // Item G: decouple outer chunk (MoE batching/stream/topk/latent buffers)
    // from sub-chunk (mixer/dense/shared/norm scratch). Peer mode keeps
    // Tsub == Tmax (peer transfers are chunk-wide).
    const int Tsub = impl_->peer.active() ? Tmax : std::min(Tmax, 2048);
    const size_t moe_inter_tasks_cap =
        std::min<size_t>((size_t)Tmax * (size_t)cfg_.num_experts_per_tok, (size_t)kMaxMoeInterTasks);
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tsub * H * sizeof(uint16_t)));
#else
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
#endif  // NC_ADA
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
#ifdef NC_ADA
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        // Tmax (not Tsub): finish_moe_tail/wide_write/MTP address this at +s0*H offsets up to the full chunk.
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.gdp_n_v_heads, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.gdp_o_dim(), err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.dsa_n_heads, err))) return false;
        const size_t idx_tile_rows = (size_t)std::min(Tmax, 64);
        g.d_idx_scores_elems = idx_tile_rows * (size_t)opts.max_ctx;
        if (!(g.d_idx_scores       = g.dev_alloc<float>(g.d_idx_scores_elems, err))) return false;
        // Phase 0.2: +4096 shortlist words for the FP8 emit11 overflow region
        // (dsa_topk_layout(...,4096) puts cand_overflow at base+2052+4096);
        // unconditional 16 KiB removes the overflow hazard entirely.
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)2052 + 4096 + (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk         = g.dev_alloc<int32_t>((size_t)Tsub * cfg_.dsa_topk, err))) return false;
        const size_t max_split_slots = std::max<size_t>((size_t)Tsub, 256u); // Phase 4: headroom for retuned split counts
        g.d_attn_split_o_elems = max_split_slots * cfg_.n_heads * cfg_.head_dim;
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(g.d_attn_split_o_elems, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * cfg_.hidden_dim, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * I, err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tsub * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tsub * L, err))) return false;
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>(moe_inter_tasks_cap * (size_t)I, err))) return false;
#if !defined(STRATA_USE_HIP)
        // Neither routed buffer is live until finish_moe_routed, after all
        // mixer tiles on g.stream. d_shared_out, in contrast, IS live.
        const char* stage_env = std::getenv("STRATA_NC_KV_STAGE");
        if (stage_env && std::strcmp(stage_env, "1") == 0 && opts.kv_resident_tokens > 0 &&
            opts.kv_type == NcKvType::Q8_0 && cfg_.head_dim == 256 && cfg_.n_heads == 16) {
            const size_t inter = moe_inter_tasks_cap * I * sizeof(*g.d_moe_inter);
            const size_t routed = (size_t)Tmax * H * sizeof(*g.d_routed_out);
            auto* k = reinterpret_cast<uint8_t*>(g.d_moe_inter);
            // For small --chunk the larger buffer alone provides more space.
            const size_t half = (inter / 2) & ~size_t(15);
            if (half >= routed) g.kv_stage_scratch = {k, k + half, half};
            else g.kv_stage_scratch = {k, reinterpret_cast<uint8_t*>(g.d_routed_out), std::min(inter, routed)};
        }
#endif
#else
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads, err))) return false;
        const size_t idx_tile_rows = (size_t)std::min(Tmax, GpuCtx::IDX_TILE);
        if (!(g.d_idx_scores       = g.dev_alloc<float>(idx_tile_rows * (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)2052 + (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk         = g.dev_alloc<int32_t>((size_t)Tmax * cfg_.dsa_topk, err))) return false;
        const size_t max_split_slots = std::max<size_t>((size_t)Tmax, 256u);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.hidden_dim, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * I, err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
#ifndef STRATA_USE_HIP
        // The stock engine dispatches one mixer per block and chunk.
        // Routed intermediates are dead until finish_moe_routed runs
        // later on the same stream. Split this allocation into two planes.
        const char* stage = std::getenv("STRATA_NC_KV_STAGE");
        if (opts.kv_resident_tokens && stage && std::strcmp(stage, "1") == 0) {
            const size_t half = ((size_t)Tmax * K * I * sizeof(*g.d_moe_inter) / 2) & ~size_t(15);
            auto* scratch = reinterpret_cast<uint8_t*>(g.d_moe_inter);
            g.kv_stage = {scratch, scratch + half, half};
        }
#endif
#endif  // NC_ADA

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
#ifdef NC_ADA
        if (!(g.d_shared_grp = g.dev_alloc<GpuExpertGroup>(1, err))) return false;
        g.moe_partials_cap = nc_moe_partials_tasks_cap(K);
        if (!(g.d_moe_partials = g.dev_alloc<float>((size_t)g.moe_partials_cap * (size_t)L, err))) return false;
        if (!(g.d_identity_ids = g.dev_alloc<int32_t>((size_t)Tsub, err))) return false;
        {
            std::vector<int32_t> ids((size_t)Tsub);
            for (int32_t i = 0; i < Tsub; ++i) ids[(size_t)i] = i;
            NC_CUDA_CHECK(cudaMemcpy(g.d_identity_ids, ids.data(),
                                       (size_t)Tsub * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        if (impl_->is_gguf || nc_dense_q8_enabled() ||
            nc_sm89_toggles().gdp_q8_scope != Sm89Toggles::GDP_Q8_OFF) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            if (!(g.d_act_q8       = g.dev_alloc<uint8_t>((size_t)6 * nc_act_img_col_bytes(max_act_k), err))) return false;
            // moe_*_q8 activation images serve k-quant EXPERTS only (GGUF path);
            // safetensors+dense-Q8 must not spend ~0.4 GiB on them.
            if (impl_->is_gguf) {
                if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
                if (!(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>(moe_inter_tasks_cap * nc_act_img_col_bytes(L), err))) return false;
                if (!(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>(moe_inter_tasks_cap * nc_act_img_col_bytes(I), err))) return false;
            }
#else
        if (impl_->is_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            if (!(g.d_act_q8       = g.dev_alloc<uint8_t>((size_t)6 * nc_act_img_col_bytes(max_act_k), err))) return false;
            if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
#endif  // NC_ADA
        }

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        const size_t sd2h_cap = Impl::single_d2h_ids_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + Impl::single_d2h_wts_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + (size_t)GpuCtx::SINGLE_D2H_MAX_T * (size_t)L * sizeof(float);
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(sd2h_cap, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_router_d2h, sd2h_cap));
#ifdef NC_ADA
        if (nc_sm89_toggles().kcopy) {
            // Part B3 KCOPY: mapped rings; host fills packets in place.
            if (cudaHostAlloc(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket),
                              cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&g.d_task_pkt_mapped, g.h_task_pkt, 0) != cudaSuccess ||
                cudaHostAlloc(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket),
                              cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&g.d_group_pkt_mapped, g.h_group_pkt, 0) != cudaSuccess) {
                (void)cudaGetLastError();
                err = "KCOPY mapped packet allocation failed";
                return false;
            }
            g.pkts_mapped = true;
        } else {
            if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
            NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
            if (!(g.d_group_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
            NC_CUDA_CHECK(cudaMallocHost(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
        }
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router_lat, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        {   // Mapped completion flag for decode CPU experts (upstream 6acfac9b2).
            const char* sig_env = std::getenv("STRATA_NC_CPU_SIGNAL");
            if (sig_env && std::strcmp(sig_env, "1") == 0) {
                NC_CUDA_CHECK(cudaHostAlloc((void**)&g.h_cpu_flag, 2 * sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped));
                g.h_cpu_flag[0] = g.h_cpu_flag[1] = 0u;
                NC_CUDA_CHECK(cudaHostGetDevicePointer((void**)&g.d_cpu_flag, (void*)g.h_cpu_flag, 0));
                g.d_cpu_flag_to = g.d_cpu_flag + 1;
                std::fprintf(stderr, "[nc] STRATA_NC_CPU_SIGNAL: decode CPU experts signal the GPU stream directly\n");
            }
            const char* zc_env = std::getenv("STRATA_NC_CPU_ZEROCOPY");
            if (zc_env && std::strcmp(zc_env, "1") == 0)
                std::fprintf(stderr, "[nc] STRATA_NC_CPU_ZEROCOPY: decode reads the CPU experts' output over PCIe, no H2D\n");
        }
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            const char* zc_env = std::getenv("STRATA_NC_CPU_ZEROCOPY");
            if (nc_sm89_toggles().cpu_zerocopy || (zc_env && std::strcmp(zc_env, "1") == 0)) {
                // Part B3: mapped ring; nc_add_f32 reads device pointer directly.
                if (cudaHostAlloc(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float),
                                  cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer(&g.d_latent_cpu_ring_mapped[ri], g.h_latent_cpu_ring[ri], 0) != cudaSuccess) {
                    (void)cudaGetLastError();
                    err = "CPU_ZEROCOPY mapped latent ring allocation failed";
                    return false;
                }
            } else {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            }
#else
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        if (!(g.d_group_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
#endif  // NC_ADA
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
#ifdef NC_ADA
    impl_->gdp_states_per_gpu.assign((size_t)n_gpus, 0);
    for (int b = 0; b < n_blocks; ++b)
        if (cfg_.blocks[(size_t)b].mixer == MixerKind::GDP)
            impl_->gdp_states_per_gpu[(size_t)gpu_of_block(b)]++;
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;
    size_t total_pinned_ram_bytes = 0; // Phase 3.1a
#else
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;
#endif  // NC_ADA

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
#ifdef NC_ADA
                const bool want_hist = (opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0;
                if (!impl_->carve_gdp_ssm(g, bw.gpu_slot, gs, cfg_, want_hist, err)) return false;
                if (want_hist) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    // ssm_hist carved from the GDP arena by carve_gdp_ssm above.
#else
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
#endif  // NC_ADA
                }
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
#ifdef NC_ADA
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err, true)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err, true, 2)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err, true, 2)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err, true, 2)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err, true, 2)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err, true, 2)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err, true, 2)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err, true, 1)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                const bool want_hist = opts.load_mtp || opts.lookup_min_match > 0 || opts.neural_draft();
                if (!impl_->carve_gdp_ssm(g, bw.gpu_slot, gs, cfg_, want_hist, err)) return false;
                if (want_hist) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    // ssm_hist carved from the GDP arena by carve_gdp_ssm above.
#else
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
#endif  // NC_ADA
                }
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
#ifdef NC_ADA
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tsub * H, err))) return false;
#else
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
#endif  // NC_ADA
        if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)6 * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(64, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(64, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>(1, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>(1024, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>(1024 + 64, err))) return false;

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (!impl_->alloc_dsa_cache(gl, m.cache, cfg_, opts, err)) return false;
#ifdef NC_ADA
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tsub * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tsub * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tsub * H, err))) return false;
#else
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
#endif  // NC_ADA
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
        }
#ifdef NEMOCHONK_FULL
        // Charge draft allocations before filling the remaining expert budget.
        if (!opts.dmtp5_path.empty() && !impl_->load_dmtp5(cfg_, opts_, err)) return false;
        if (!opts.dflash2_dir.empty()) {
            std::fprintf(stderr, "[nc] DFlash2 source: %s\n", opts.dflash2_dir.c_str());
            if (!impl_->dflash2.load(opts.dflash2_dir, gl.dev_id, err, Tmax)) return false;
            std::fprintf(stderr, "[nc] DFlash2 chain: adaptive=%d copy-first=%d\n",
                         int(opts.df_adaptive), int(opts.df_copy_first));
        }
        if (opts.neural_draft())
            std::fprintf(stderr, "[nc] neural drafts are greedy-only; sampled requests use the ordinary target path\n");
#endif

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+), Turing sm_75 FP16-TC scratch, or Pascal sm_61 FP32-SIMT scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
#ifdef NC_ADA
        const size_t f32_io_need = (size_t)2 * (size_t)Tsub * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tsub * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tsub * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            need = max_q;
#else
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            need = std::max(max_q, f32_io_need);
#endif  // NC_ADA
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        // Exact FP32 WY chunked GDP prefill scratch: reuse d_fp8_deq or d_idx_scores at 0 extra VRAM when large enough,
        // else allocate a compact 64-tok sub-batch workspace (~18 MiB for Nano, ~30 MiB for Flash).
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
#ifdef NC_ADA
            const size_t idx_bytes = g.d_idx_scores_elems * sizeof(float);
#else
            const size_t idx_bytes = (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * (size_t)opts.max_ctx * sizeof(float);
#endif  // NC_ADA
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
                g.d_gdp_wy = g.d_idx_scores;
                g.gdp_wy_bytes = idx_bytes;
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear(); // non-fatal: fall back seamlessly to sequential k_gdp_recurrence_128x8
            }
            // Warm cuBLAS strided-batched FP32 SGEMM handle once at load so first pp512 never pays ~50ms cold init!
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one,
                                          wf, 16, 256,
                                          wf + 256, 16, 256,
                                          &zero,
                                          wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        const char* pcie_cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_cold_mode = pcie_cold_env ? std::atoi(pcie_cold_env) : -1; // -1=auto, 0=off, 1=force
        bool enable_cold_stage = false;
        int cold_min_t = 32;
        if (Tmax >= 32 && nc_tc_ok(g.sm_version) && impl_->max_eb_total > 0 && !impl_->blocks.empty()) {
            if (pcie_cold_mode > 0) {
                enable_cold_stage = true;
                cold_min_t = 32;
            } else if (pcie_cold_mode < 0 && opts.peer_device < 0) {
                // Quick 2ms 16 MiB pinned H2D PCIe bandwidth probe: PCIe Gen4/5 x16 (>=22 GB/s) beats CPU AVX2;
                // PCIe Gen3 / x8 (<22 GB/s) or Peer multi-GPU stays on 3-way CPU AVX2 with 0 MiB staging VRAM.
                constexpr size_t PROBE_B = 16ULL << 20;
                void *h_pr = nullptr, *d_pr = nullptr;
                if (cudaMallocHost(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
                    std::memset(h_pr, 0, PROBE_B);
                    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
                    cudaEventCreate(&pe0);
                    cudaEventCreate(&pe1);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe0, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe1, g.copy_stream);
                    cudaEventSynchronize(pe1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, pe0, pe1);
#if defined(STRATA_USE_HIP)
                    {
                        // HIP events around async copies give 0 or absurd times on some Windows drivers: time the copies on the host clock instead
                        // (warm copy first, then three timed 16 MiB copies, all synchronized).
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int r = 0; r < 3; ++r) cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        ms = (float)(s * 1e3 * (2.0 / 3.0));   // the formula below counts 2 copies
                    }
#endif
                    const double gbps = (ms > 1e-3f) ? ((2.0 * (double)PROBE_B) / ((double)ms * 1e6)) : 0.0;
                    cudaEventDestroy(pe0);
                    cudaEventDestroy(pe1);
                    const int eff_cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
                    if (gbps >= 36.0) {
                        enable_cold_stage = true;
                        cold_min_t = 32;
#ifdef NC_ADA
                    } else if (gbps >= 22.0 && Tmax >= 512) {
                        // Part A4: the old eff_cpu_thr<=12 term silently disabled
                        // GPU cold-prefill on 16-thread hosts (auto pool = 13).
                        // Use the measured link rate rather than CPU thread count.
                        enable_cold_stage = true;
                        cold_min_t = 1024;
#else
                    } else if (gbps >= 22.0 && Tmax >= 512 && eff_cpu_thr <= 12) {
                        enable_cold_stage = true;
                        cold_min_t = 512;
#endif  // NC_ADA
                    }
                    std::fprintf(stderr, "[nc]   GPU %d PCIe H2D probe: %.1f GB/s (CPU=%d thr) -> cold-expert GPU prefill %s\n",
                                 g.dev_id, gbps, eff_cpu_thr, enable_cold_stage ? "ON" : "OFF (CPU AVX2)");
                }
                if (d_pr) cudaFree(d_pr);
                if (h_pr) cudaFreeHost(h_pr);
            }
        }
        if (enable_cold_stage) {
#ifdef NC_ADA
            g.cold_bufs_n = std::min(GpuCtx::COLD_STAGE_BUFS, std::max(2, nc_sm89_toggles().cold_bufs));
            const int cslots = std::clamp((int)((128ULL << 20) / impl_->max_eb_total), 4, 64);
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_cold = true;
            for (int bi = 0; bi < g.cold_bufs_n && ok_cold; ++bi) {
#else
            const int cslots = std::clamp((int)((32ULL << 20) / impl_->max_eb_total), 4, 32);
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_cold = true;
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
#endif  // NC_ADA
                if (cudaMallocHost(&g.h_cold_stage[bi], (size_t)cslots * impl_->max_eb_total) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_tok[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_wt[bi], max_tk * sizeof(float)) != cudaSuccess ||
                    !(g.d_cold_stage[bi]  = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err)) ||
                    !(g.d_cold_groups[bi] = g.dev_alloc<GpuExpertGroup>(max_tk, err)) ||
                    !(g.d_cold_tok[bi]    = g.dev_alloc<int32_t>(max_tk, err)) ||
                    !(g.d_cold_wt[bi]     = g.dev_alloc<float>(max_tk, err))) {
                    ok_cold = false;
                    err.clear();
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_compute[bi], cudaEventDisableTiming));
#ifdef NC_ADA
                if (nc_sm89_toggles().spare_promo > 0) {
                    NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_install[bi], cudaEventDisableTiming));
                    NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_install[bi], g.copy_stream));
                }
#endif  // NC_ADA
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_compute[bi], g.stream));
            }
            if (ok_cold) {
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = cold_min_t;
            }
        }
    }

    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_group_pkt       = p.dev_alloc<GpuGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) gpu_moes.push_back({&impl_->mtp.moe, -1});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
#ifdef NC_ADA
        {   // Phase 4 (research Q1-C): analytic avail from total VRAM minus
            // requested-bytes counter (deterministic; cudaMemGetInfo free
            // fluctuates ±hundreds of MiB with desktop/other processes,
            // swinging slots ±5 run-to-run). 768 MiB allowance covers CUDA
            // context + VMM-mapped KV + fragmentation not seen by dev_alloc.
            const size_t kAllowance = (size_t)nc_sm89_toggles().vram_allowance_mib << 20;
            const size_t analytic_used = g.total_requested + reserve_b + kAllowance;
            const size_t analytic_avail = (tot_b > analytic_used) ? (tot_b - analytic_used) : 0;
            avail_b = std::min(avail_b, analytic_avail);
            {   // Phase 5 R1 (step-0 measurement): bytes in use but NOT requested
                // via dev_alloc at sizing time = CUDA context + VMM KV +
                // cudaMalloc rounding/fragmentation + other processes. The
                // 768 MiB allowance must cover this gap; log it every load.
                const size_t in_use_b = (tot_b > free_b) ? (tot_b - free_b) : 0;
                const long long gap_b = (long long)in_use_b - (long long)g.total_requested;
                const double mib = 1024.0 * 1024.0;
                std::fprintf(stderr,
                             "[nc] vram-step0 gpu=%d total=%.1fMiB free=%.1fMiB requested=%.1fMiB "
                             "gap=%.1fMiB allowance=%.1fMiB reserve=%.1fMiB avail=%.1fMiB\n",
                             g.dev_id, tot_b / mib, free_b / mib, g.total_requested / mib,
                             gap_b / mib, kAllowance / mib, reserve_b / mib, avail_b / mib);
            }
        }
#endif  // NC_ADA
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        if (!gpu_moes.empty()) {
            size_t sum_eb = 0;
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (auto& pr : gpu_moes) {
                MoeLayerWeights* mp = pr.first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(total_exp_bytes);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                total_exp_bytes += (size_t)slots_per_layer * mp->eb.total();
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
#ifdef NC_ADA
        for (size_t moe_i = 0; moe_i < gpu_moes.size(); ++moe_i) {
            auto& pr = gpu_moes[moe_i];
#else
        for (auto& pr : gpu_moes) {
#endif  // NC_ADA
            MoeLayerWeights* mp = pr.first;
            const int mi = pr.second;
            const uint64_t* hot_ptr = (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers)
                ? (impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts) : nullptr;
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr);
            if (!ok) return false;
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
#ifdef NC_ADA
                // Part B: spare-slot pool (never under --elastic: VMM slot
                // accounting in sync_elastic_moe_slots owns vram_slots there).
                const int spare_n = nc_sm89_toggles().spare_promo;
                if (spare_n > 0 && !opts.elastic && mp->vram_slots > 0) {
                    mp->spare_slots = std::min(spare_n, MoeLayerWeights::MAX_PROMO_BATCH);
                    mp->d_spare_pool = g.dev_alloc<uint8_t>(
                        (size_t)mp->spare_slots * mp->eb.total(), err);
                    if (!mp->d_spare_pool) {  // fail soft: legacy promotion path
                        err.clear();
                        mp->spare_slots = 0;
                        std::fprintf(stderr, "[nc] spare-slot pool alloc failed on layer %d; legacy promotion\n", mi);
                    }
                }
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            if (__atomic_load_n(&mp->host_arena_pinned, __ATOMIC_ACQUIRE)) total_pinned_ram_bytes += mp->host_arena_bytes;
#else
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
#endif  // NC_ADA
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
            min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
        impl_->suffix_drafter->configure_from_env();
        impl_->suffix_synced_len = 0;
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
    bool unsupported = impl_->is_gguf || impl_->mtp.loaded || has_mmproj() || opts.neural_draft();
#ifdef NEMOCHONK_FULL
    unsupported = unsupported || opts.snapshot_budget;
#endif
    bool nano_defaults = false;
#ifdef NC_ADA
    nano_defaults = k23::native_ada(cfg_, impl_->gpus.front().sm_version, impl_->gpus.size(),
                                    impl_->peer.active(), unsupported || opts.elastic);
    impl_->k23_enabled = nano_defaults && k23::enabled(std::getenv("STRATA_NC_K23"));
#endif
#if !defined(STRATA_USE_HIP)
    const char* pp8 = std::getenv("STRATA_NC_EDIT_PP8");
    impl_->edit_pp8_enabled = edit_pp8::env_enabled(pp8, nano_defaults);
    if (const char* warning = edit_pp8::quality_warning(pp8, nano_defaults))
        std::fputs(warning, stderr);
#endif
    placement_.ram_cache = ram_cache::resolve(opts_, std::getenv("STRATA_NC_RAM_CACHE"),
                                              nano_defaults, unsupported, &placement_.ram_policy);
    reset_state();

#ifdef NC_ADA
    impl_->apply_l2_persisting_window();
    impl_->start_background_pinning();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        if (opts.kv_resident_tokens > 0)
            std::fprintf(stderr, "[nc] DSA KV: first %d tokens K/V device-resident, beyond host-backed pinned RAM (--kv-resident); indexer K device-resident\n",
                         opts.kv_resident_tokens);
#else
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        if (opts.kv_resident_tokens)
            std::fprintf(stderr, "[nc] K/V device prefix: %d tokens rounded up to VMM pages; "
                                 "pinned RAM beyond; index on device\n", opts.kv_resident_tokens);
#endif  // NC_ADA
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            const char* pf_tag = nc_use_fp32_prefill(g.dev_id) ? "FP32-SIMT"
                               : (g.has_bf16_tc ? "BF16-TC" : "FP16-TC");
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
#ifdef NC_ADA
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB (pinned %.2f GiB)\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib,
                     (double)total_pinned_ram_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    return true;
}

// STRATA_NC_EDIT_PP8: rebalance expert placement once after a fresh
// prefill. Anything outside the tested scope is a silent no-op: non-Nano
// or GGUF model, more than one GPU or a peer GPU, elastic/spare expert
// pools, a loaded MTP drafter, a promotion threshold other than
// 3 (stock) or 6 (A13, already available via --promote), any reused
// prefix, or a prefill longer than edit_pp8::kMaxRows. CUDA graphs are
// allowed (segments capture only inside forward calls); both entry
// points re-check `capturing` while outside any capture. Promotion
// commits are normal engine work and happen whether or not any swap
// follows; no H2D copy is launched until every layer has validated.
void NcEngine::edit_pp8_begin(int reused, int rows) {
    if (!impl_) return;
    impl_->edit_pp8_before.clear();
    impl_->edit_pp8_armed = false;
    if (!edit_pp8::eligible(reused, rows, max_chunk())) return;
    if (!impl_->edit_pp8_enabled) return;
    auto& x = *impl_;
    if (x.is_gguf || x.gpus.size() != 1 || x.peer.active() || x.capturing ||
        x.mtp.loaded)
        return;
    if (opts_.promote_thresh != 3 && opts_.promote_thresh != 6) return;
    auto& g = x.gpus.front();
    if (!g.elastic_moes.empty() || g.copy_stream == nullptr) return;
    const int experts = cfg_.num_experts;
    // Keep explicit overrides scoped to the validated Nano layout too.
    if (experts != 512 || cfg_.num_experts_per_tok != 10 ||
        cfg_.num_moe_layers != 28 || cfg_.expert_latent_dim != 768) return;
    std::vector<std::vector<uint64_t>> snapshot;
    snapshot.reserve(x.blocks.size());
    for (const auto& bw : x.blocks) {
        if (bw.spec.ffn != FfnKind::MOE) continue;
        const auto& m = bw.moe;
        if (bw.gpu_slot != 0 || m.spare_slots != 0 || m.d_spare_pool != nullptr ||
            m.peer_vram_slots != 0 || m.pinned_mxfp4_no_host || !m.host_arena ||
            m.d_expert_pool == nullptr ||
            !__atomic_load_n(&m.host_arena_pinned, __ATOMIC_ACQUIRE))
            return;
        if (m.vram_slots <= 0 || m.vram_slots != (int)m.slot_to_expert.size() ||
            (int)m.profile_hits.size() != experts || (int)m.slices.size() != experts ||
            m.eb.total() == 0 || m.host_arena_bytes != (size_t)experts * m.eb.total() ||
            !edit_pp8::maps_consistent(m))
            return;
        for (const auto& slice : m.slices)
            if (slice.fmt != ExpertFmt::MXFP4) return;  // tested safetensors layout only
        snapshot.push_back(m.profile_hits);
    }
    if (snapshot.empty()) return;
    if (cfg_.num_moe_layers > 0 && snapshot.size() != (size_t)cfg_.num_moe_layers) return;
    impl_->edit_pp8_before = std::move(snapshot);
    impl_->edit_pp8_armed = true;
}

void NcEngine::edit_pp8_cancel() {
    if (!impl_) return;
    impl_->edit_pp8_before.clear();
    impl_->edit_pp8_armed = false;
}

void NcEngine::edit_pp8_finish(int rows) {
    if (!impl_ || !impl_->edit_pp8_armed) {
        edit_pp8_cancel();
        return;
    }
    // Disarm before any return below: one snapshot can never fire twice.
    std::vector<std::vector<uint64_t>> before = std::move(impl_->edit_pp8_before);
    impl_->edit_pp8_before.clear();
    impl_->edit_pp8_armed = false;
    auto& x = *impl_;
    if (!edit_pp8::eligible(0, rows, max_chunk()) || cur_pos_ != rows || x.capturing ||
        x.defer_final_sync || cfg_.num_experts_per_tok <= 0 || x.gpus.size() != 1)
        return;
    auto& g = x.gpus.front();
    if (g.copy_stream == nullptr) return;
    // From here on a CUDA failure is a sticky device/context error, not a
    // placement decision (all logic gates above already passed): stop
    // rather than publish maps that disagree with the slot bytes.
#else
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    return true;
}

// STRATA_NC_EDIT_PP8: rebalance expert placement once after a fresh
// prefill. Use only the single-GPU native Nano text path, with a
// fixed expert pool and a host copy of each MXFP4 expert.
void NcEngine::edit_pp8_begin(int reused, int rows) {
    if (!impl_) return;
    edit_pp8_cancel();
#if !defined(STRATA_USE_HIP)
    if (!edit_pp8::eligible(reused, rows, max_chunk())) return;
    if (!impl_->edit_pp8_enabled) return;
    auto& x = *impl_;
    if (cur_pos_ != 0 || x.is_gguf || x.gpus.size() != 1 || x.peer.active() ||
        x.capturing || x.mtp.loaded || opts_.elastic)
        return;
    if (opts_.promote_thresh != 3 && opts_.promote_thresh != 6) return;
    auto& g = x.gpus.front();
    if (!g.elastic_moes.empty() || g.copy_stream == nullptr) return;
    const int experts = cfg_.num_experts;
    for (int i = 0; i < GpuCtx::PROMO_RING; ++i)
        if (!g.h_promo_ring[i] || !g.promo_ring_ev[i]) return;
    if (experts != 512 || cfg_.num_experts_per_tok != 10 ||
        cfg_.num_moe_layers != 28 || cfg_.expert_latent_dim != 768) return;
    std::vector<std::vector<uint64_t>> snapshot;
    snapshot.reserve(x.blocks.size());
    for (const auto& bw : x.blocks) {
        if (bw.spec.ffn != FfnKind::MOE) continue;
        const auto& m = bw.moe;
        if (bw.gpu_slot != 0 || m.peer_vram_slots != 0 || m.pinned_mxfp4_no_host ||
            !m.host_arena || !m.d_expert_pool || m.eb.total() > x.max_eb_total)
            return;
        if (m.vram_slots <= 0 || m.vram_slots != (int)m.slot_to_expert.size() ||
            (int)m.profile_hits.size() != experts || (int)m.slices.size() != experts ||
            m.eb.total() == 0 || m.host_arena_bytes != (size_t)experts * m.eb.total() ||
            !edit_pp8::maps_consistent(m))
            return;
        for (const auto& slice : m.slices)
            if (slice.fmt != ExpertFmt::MXFP4) return;  // tested safetensors layout only
        snapshot.push_back(m.profile_hits);
    }
    if (snapshot.size() != (size_t)cfg_.num_moe_layers) return;
    impl_->edit_pp8_before = std::move(snapshot);
#endif
}

void NcEngine::edit_pp8_cancel() {
    if (!impl_) return;
    impl_->edit_pp8_before.clear();
}

void NcEngine::edit_pp8_finish(int rows) {
    if (!impl_ || impl_->edit_pp8_before.empty()) return;
    // Disarm before any return below: one snapshot can never fire twice.
    std::vector<std::vector<uint64_t>> before = std::move(impl_->edit_pp8_before);
    impl_->edit_pp8_before.clear();
    auto& x = *impl_;
    if (!edit_pp8::eligible(0, rows, max_chunk()) || cur_pos_ != rows || x.capturing ||
        x.defer_final_sync || cfg_.num_experts_per_tok <= 0 || x.gpus.size() != 1)
        return;
    auto& g = x.gpus.front();
    if (g.copy_stream == nullptr) return;
    // Never continue with slot bytes that may disagree with the maps.
#endif  // NC_ADA
    auto checked = [](cudaError_t err) {
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[nc] STRATA_NC_EDIT_PP8 CUDA error: %s\n",
                         cudaGetErrorString(err));
            std::abort();
        }
    };
    checked(cudaSetDevice(g.dev_id));
#ifdef NC_ADA
    checked(cudaDeviceSynchronize());
#else
    checked(cudaStreamSynchronize(g.stream));
    checked(cudaStreamSynchronize(g.copy_stream));
#endif  // NC_ADA

    struct Pending {
        MoeLayerWeights* layer;
        std::vector<edit_pp8::Swap> swaps;
    };
    std::vector<Pending> transfers;
    const uint64_t expected = (uint64_t)rows * (uint64_t)cfg_.num_experts_per_tok;
    size_t index = 0;
    for (auto& bw : x.blocks) {
        if (bw.spec.ffn != FfnKind::MOE) continue;
        auto& m = bw.moe;
#ifdef NC_ADA
        if (index >= before.size() || m.promo_from_spare) return;
        x.commit_moe_promotions(g, m);
#else
        if (index >= before.size()) return;
        x.commit_moe_promotions(m);
#endif  // NC_ADA
        if (m.promo_in_flight || m.promo_count != 0) return;
        std::vector<edit_pp8::Swap> picks;
        if (!edit_pp8::select_swaps(m, before[index].data(), before[index].size(), expected, picks))
            return;
        ++index;
        for (const auto& p : picks) {
            const auto& src = m.slices[(size_t)p.new_id];
            if (src.fmt != ExpertFmt::MXFP4 || src.nbytes != m.eb.total() ||
                src.w1_off != (size_t)p.new_id * m.eb.total() ||
                src.w1_off + m.eb.total() > m.host_arena_bytes)
                return;
        }
        if (!picks.empty()) transfers.push_back({&m, std::move(picks)});
    }
    if (index != before.size()) return;

    for (const auto& item : transfers) {
        const MoeLayerWeights& m = *item.layer;
#ifdef NC_ADA
        for (const auto& p : item.swaps)
            checked(cudaMemcpyAsync(m.gpu_slot_base(p.slot, m.eb), m.host_w1_p(p.new_id),
                                    m.eb.total(), cudaMemcpyHostToDevice, g.copy_stream));
#else
        for (const auto& p : item.swaps) {
            // The arena is pageable. Reuse the pinned promotion ring,
            // waiting for each prior transfer before refilling its slot.
            const int ri = g.promo_ring_cur;
            checked(cudaEventSynchronize(g.promo_ring_ev[ri]));
            std::memcpy(g.h_promo_ring[ri], m.host_w1_p(p.new_id), m.eb.total());
            checked(cudaMemcpyAsync(m.gpu_slot_base(p.slot, m.eb), g.h_promo_ring[ri],
                                    m.eb.total(), cudaMemcpyHostToDevice, g.copy_stream));
            checked(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
        }
#endif  // NC_ADA
    }
    checked(cudaStreamSynchronize(g.copy_stream));
    size_t moved = 0;
    for (auto& item : transfers) {
        if (!edit_pp8::publish_swaps(*item.layer, item.swaps)) {
            std::fprintf(stderr, "[nc] STRATA_NC_EDIT_PP8 publish invariant failed\n");
            std::abort();
        }
        moved += item.swaps.size();
    }
    std::fprintf(stderr, "[nc] edit_pp8: rows=%d layers=%zu swaps=%zu\n",
                 rows, transfers.size(), moved);
}

void NcEngine::reset_state() {
    cur_pos_ = 0;
    active_tokens_.clear();
#ifdef NEMOCHONK_FULL
    impl_->dflash2.reset();
    impl_->df_prompt = 0;
    impl_->dmtp5.pos = 0;
#endif
#ifdef NC_ADA
    // A reset between begin and finish invalidates the route-count
    // snapshot (reload/restore paths funnel through here as well).
#else
    // A reset between begin and finish invalidates the route counts.
#endif  // NC_ADA
    edit_pp8_cancel();
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
#ifdef NC_ADA
            if (gs.ssm_hist != nullptr) {
                // The verify rollback reads this history and it survives a reset, so a rejection in one
                // request could replay the previous request's final verify state into the trunk.
                cudaMemsetAsync(gs.q_conv_hist, 0, (size_t)6 * cfg_.gdp_q_dim() * 3 * 2, g.stream);
                cudaMemsetAsync(gs.k_conv_hist, 0, (size_t)6 * cfg_.gdp_k_dim() * 3 * 2, g.stream);
                cudaMemsetAsync(gs.v_conv_hist, 0, (size_t)6 * cfg_.gdp_v_dim() * 3 * 2, g.stream);
                cudaMemsetAsync(gs.ssm_hist, 0, (size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim *
                                                      cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
            }
#endif  // NC_ADA
        }
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    impl_->shrink_kv_to_init(cfg_, opts_, stats_);
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
}

bool NcEngine::save_prefix_checkpoint() {
    if (opts_.neural_draft()) return false; // GDP alone cannot restore a drafter ring
    std::string err;
    if (cur_pos_ <= 0 || (int)active_tokens_.size() != cur_pos_) return false;
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return false;
    for (int i = 0; i < cur_pos_; ++i) {
        int t = active_tokens_[(size_t)i];
        if (t < 0 || impl_->prefix_kv.kv_tokens[(size_t)i] != t) return false; // physical KV must match active tokens
    }
    if (impl_->mtp.loaded && (impl_->mtp.pos < 0 || impl_->mtp.pos > (int)impl_->prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    Impl::PrefixCheckpoint cp;
    cp.pos = cur_pos_;
    cp.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    cp.tokens = active_tokens_;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(impl_->prefix_kv.mtp_kv_tokens.begin(),
                             impl_->prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    auto state = ram_cache::make_state();
    state->gdp.resize((size_t)cfg_.num_gdp_layers);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        auto& snap = state->gdp[(size_t)bw.spec.gdp_idx];
        snap.q_conv.resize(q_bytes);
        snap.k_conv.resize(k_bytes);
        snap.v_conv.resize(v_bytes);
        snap.ssm.resize(s_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    state->saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(state->saved_last_h.data(), gl.d_saved_last_h,
                                  (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream));

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    cp.state = std::move(state); // publish only after all D2H copies complete
    for (auto& existing : impl_->checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return true;
        }
    }
    if (impl_->checkpoints.size() >= (placement_.ram_cache ? Impl::kMaxCheckpoints : 4)) {
        impl_->checkpoints.erase(impl_->checkpoints.begin());
    }
    impl_->checkpoints.push_back(std::move(cp));
    return true;
}

// ---- Session serialization (process-local conversation cache) ----
// Blob layout (all little-endian native pods, definition order): fixed header, active tokens,
// prefix-tracker token vectors, per-GDP-layer conv/ssm bytes, saved_last_h, then per-DSA-cache
// K/V/indexer rows for [0,pos), then the MTP cache rows for [0,mtp_pos). Sizes of every section
// derive from the header + cfg, so a truncated or foreign blob is refused before state is touched.

namespace {
struct NcSessionHeader {
    char magic[8];
    uint32_t version;
    int32_t pos;
    int32_t mtp_pos;
    int32_t kv_type;
    int32_t dim;
    int32_t vocab;
    int32_t num_gdp;
    int32_t num_dsa;
    int32_t n_blocks;
    int64_t kv_tokens_len;
    int64_t mtp_kv_tokens_len;
};
constexpr uint32_t kNcSessionVersion = 1;

struct NcBlobReader {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t off = 0;
    bool take(void* dst, size_t bytes) {
        if (bytes > n - off) return false;
        if (bytes) std::memcpy(dst, p + off, bytes);
        off += bytes;
        return true;
    }
    bool skip(size_t bytes) {
        if (bytes > n - off) return false;
        off += bytes;
        return true;
    }
};
}  // namespace

#ifdef NEMOCHONK_FULL
// Local corruption/configuration check only, not authentication. Only accept
// snapshots from the operator's private directory for this immutable model.
static uint64_t session_checksum(const std::string& model, const uint8_t* data, size_t len) {
    return XXH64(data, len, XXH64(model.data(), model.size(), 1));
}

bool NcEngine::save_session(std::vector<uint8_t>& out, std::string& err) {
    if (opts_.snapshot_budget <= sizeof(uint64_t) || !cur_pos_) {
        err = "no active session or disk snapshots disabled"; return false;
    }
    out.clear();
    if (!serialize_snapshot(out, nullptr, opts_.snapshot_budget - sizeof(uint64_t), err)) return false;
    const uint64_t sum = session_checksum(opts_.model_dir, out.data(), out.size());
    out.resize(out.size() + sizeof(sum));
    std::memcpy(out.data() + out.size() - sizeof(sum), &sum, sizeof(sum));
    return true;
}

bool NcEngine::restore_session(const std::vector<uint8_t>& data, std::string& err) {
    if (data.size() <= sizeof(uint64_t) || data.size() > opts_.snapshot_budget) {
        err = "invalid session size"; return false;
    }
    uint64_t sum;
    const size_t len = data.size() - sizeof(sum);
    std::memcpy(&sum, data.data() + len, sizeof(sum));
    if (sum != session_checksum(opts_.model_dir, data.data(), len)) {
        err = "session checksum or model path mismatch"; return false;
    }
    return deserialize_snapshot(data.data(), len, nullptr, err);
}
#endif

bool NcEngine::capture_ram(ram_cache::Snapshot& out, size_t budget, std::string& err) {
    if (opts_.neural_draft()) { err = "cannot park neural draft state"; return false; }
    ram_cache::Snapshot pending;
    pending.tokens = active_tokens_;
    if (!serialize_snapshot(pending.bytes, &pending, budget, err)) return false;
    out = std::move(pending);
    return true;
}

bool NcEngine::serialize_snapshot(std::vector<uint8_t>& out, ram_cache::Snapshot* ram,
                                  size_t budget, std::string& err) {
    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const size_t idx_row_b = (size_t)cfg_.dsa_head_dim * 2;
    const int pos = cur_pos_;
    const int mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    if (pos < 0 || mtp_pos < 0) { err = "session snapshot: negative position"; return false; }
    if ((int)active_tokens_.size() != pos) { err = "session snapshot: active token count does not match position"; return false; }

    std::vector<int> gdp_gpu((size_t)std::max(0, cfg_.num_gdp_layers), -1);
    std::vector<int> dsa_gpu((size_t)std::max(0, cfg_.num_dsa_layers), -1);
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer == MixerKind::GDP && bw.spec.gdp_idx >= 0) gdp_gpu[(size_t)bw.spec.gdp_idx] = bw.gpu_slot;
        if (bw.spec.mixer == MixerKind::DSA_MQA && bw.spec.dsa_idx >= 0) dsa_gpu[(size_t)bw.spec.dsa_idx] = bw.gpu_slot;
    }

    const auto spans = impl_->build_state_spans(cfg_, pos, mtp_pos, gdp_gpu, dsa_gpu, kv_row_b, idx_row_b);
    size_t expected = 0;
    const auto& cps = impl_->checkpoints;
    bool compact = ram && !impl_->mtp.loaded && pos > 0 && !cps.empty() &&
                   cps.size() <= Impl::kMaxCheckpoints && cps.back().pos == pos &&
                   cps.back().mtp_pos == 0 && cps.back().mtp_tokens.empty() &&
                   cps.back().tokens == active_tokens_;
    if (compact) {
        for (size_t i = 0; i + 1 < cps.size(); ++i) {
            if (!ram->retain(cps[i].state)) { err = "RAM park: invalid checkpoint"; return false; }
        }
    }
    auto prepare = [&]() {
        if (!ram_cache::measure(sizeof(NcSessionHeader), active_tokens_.size(), impl_->prefix_kv.kv_tokens.size(),
                                impl_->prefix_kv.mtp_kv_tokens.size(), spans, cps, expected, compact)) {
            err = "session snapshot: size overflow";
            return false;
        }
        if (ram) return ram->prepare(expected, budget, err);
        if (expected > budget) { err = "session exceeds snapshot budget"; return false; }
        out.reserve(expected + sizeof(uint64_t));
        return true;
    };
    if (!prepare()) return false;
    auto put = [&](const void* src, size_t bytes) {
        if (bytes) out.insert(out.end(), (const uint8_t*)src, (const uint8_t*)src + bytes);
    };
    auto put_pod = [&](const auto& v) { put(&v, sizeof(v)); };
    std::vector<uint8_t> tmp;
    auto copy_out = [&](const void* dev_ptr, size_t bytes, int gpu_slot) -> bool {
        if (bytes == 0) return true;
        if (dev_ptr == nullptr) { err = "session snapshot: missing device buffer"; return false; }
        auto& g = impl_->gpus[(size_t)std::max(0, gpu_slot)];
        if (cudaSetDevice(g.dev_id) != cudaSuccess) { err = "session snapshot: cannot select GPU"; return false; }
        const size_t start = out.size();
        if (ram) {
            if (start > expected || bytes > expected - start) { err = "session snapshot: span overflow"; return false; }
            out.resize(start + bytes);
        } else tmp.assign(bytes, 0);
        // For a RAM park this is the final slice. Synchronize before any
        // further vector operation, exactly as for the temporary SAVE buffer.
        const cudaError_t copy = cudaMemcpyAsync(ram ? out.data() + start : tmp.data(), dev_ptr, bytes,
                                                 cudaMemcpyDeviceToHost, g.stream);
        if (copy != cudaSuccess) {
            err = std::string("session snapshot: D2H copy failed: ") + cudaGetErrorString(copy);
            return false;
        }
        const cudaError_t sync = cudaStreamSynchronize(g.stream);
        if (sync != cudaSuccess) {
            err = std::string("session snapshot: stream sync failed: ") + cudaGetErrorString(sync);
            return false;
        }
        if (!ram) put(tmp.data(), bytes);
        return true;
    };

    NcSessionHeader h{};
    std::memcpy(h.magic, "NCSESS01", 8);
    h.version = kNcSessionVersion;
    h.pos = pos;
    h.mtp_pos = mtp_pos;
    h.kv_type = (int32_t)opts_.kv_type;
    h.dim = cfg_.dim;
    h.vocab = cfg_.vocab_size;
    h.num_gdp = cfg_.num_gdp_layers;
    h.num_dsa = cfg_.num_dsa_layers;
    h.n_blocks = cfg_.num_blocks();
    h.kv_tokens_len = (int64_t)impl_->prefix_kv.kv_tokens.size();
    h.mtp_kv_tokens_len = (int64_t)impl_->prefix_kv.mtp_kv_tokens.size();
    put_pod(h);
    put(active_tokens_.data(), (size_t)pos * sizeof(int));
    put(impl_->prefix_kv.kv_tokens.data(), impl_->prefix_kv.kv_tokens.size() * sizeof(int));
    put(impl_->prefix_kv.mtp_kv_tokens.data(), impl_->prefix_kv.mtp_kv_tokens.size() * sizeof(int));
    const size_t live_begin = out.size();
    size_t live_end = live_begin;
    {   // Phase 10 (#3): fixed-layout middle section from the shared span table
        for (const auto& sp : spans) {
            if (sp.dev_ptr == nullptr) { // LAST_H absent: emit zeros (pre-refactor semantics)
                out.insert(out.end(), sp.bytes, uint8_t{0});
            } else if (!copy_out(sp.dev_ptr, sp.bytes, sp.gpu_slot)) {
                return false;
            }
            if (sp.kind == Impl::StateSpan::LAST_H) live_end = out.size();
        }
    }
    if (compact) {
        compact = ram_cache::matches_live(*cps.back().state, out.data() + live_begin, live_end - live_begin);
        if (compact) std::memcpy(out.data(), ram->ref_count() ? "NCRAM014" : "NCRAM011", 8);
        else {
            ram->clear_refs();
            if (!prepare()) return false; // literal fallback, no second D2H
        }
    }
    // Checkpoint ring (host-side GDP snapshots + token vectors): restoring these brings back the
    // standing-prefix checkpoint, so a fresh conversation reuses the standing KV after a restart
    // exactly as it does in-process.
    put_pod((uint32_t)cps.size());
    for (size_t i = 0; i < cps.size(); ++i) {
        const auto& cp = cps[i];
        put_pod((int32_t)cp.pos);
        put_pod((int32_t)cp.mtp_pos);
        put_pod((uint32_t)cp.tokens.size());
        put_pod((uint32_t)cp.mtp_tokens.size());
        put(cp.tokens.data(), cp.tokens.size() * sizeof(int));
        put(cp.mtp_tokens.data(), cp.mtp_tokens.size() * sizeof(int));
        if (compact) {
            if (i + 1 < cps.size()) put_pod(ram->ticket(i));
            continue;
        }
        for (const auto& snap : cp.state->gdp) {
            put(snap.q_conv.data(), snap.q_conv.size());
            put(snap.k_conv.data(), snap.k_conv.size());
            put(snap.v_conv.data(), snap.v_conv.size());
            put(snap.ssm.data(), snap.ssm.size());
        }
        put(cp.state->saved_last_h.data(), cp.state->saved_last_h.size() * sizeof(uint16_t));
    }
    if (out.size() != expected) { err = "session snapshot: inconsistent size"; return false; }
    return true;
}

bool NcEngine::restore_ram(const ram_cache::Snapshot& ram, std::string& err, size_t* submitted) {
    if (opts_.neural_draft()) { err = "cannot restore neural draft state"; return false; }
    return deserialize_snapshot(ram.bytes.data(), ram.bytes.size(), &ram, err, submitted);
}

bool NcEngine::deserialize_snapshot(const uint8_t* data, size_t size, const ram_cache::Snapshot* ram,
                                    std::string& err, size_t* submitted) {
    NcBlobReader r{data, size, 0};
    NcSessionHeader h{};
    if (!r.take(&h, sizeof(h))) { err = "session restore: truncated header"; return false; }
    const bool shared = ram && ram->ref_count() > 0;
    const bool compact = ram && !impl_->mtp.loaded && h.mtp_pos == 0 && h.pos > 0 &&
                         std::memcmp(h.magic, shared ? "NCRAM014" : "NCRAM011", 8) == 0;
    if (shared && !compact) { err = "RAM restore: unexpected reference table"; return false; }
    if ((!compact && std::memcmp(h.magic, "NCSESS01", 8) != 0) || h.version != kNcSessionVersion) {
        err = "session restore: not an nc session file (bad magic/version)"; return false;
    }
    if (h.dim != cfg_.dim || h.vocab != cfg_.vocab_size || h.num_gdp != cfg_.num_gdp_layers ||
        h.num_dsa != cfg_.num_dsa_layers || h.n_blocks != cfg_.num_blocks() || h.kv_type != (int32_t)opts_.kv_type) {
        err = "session restore: session was saved for a different model/configuration";
        return false;
    }
    if (h.pos < 0 || h.pos > opts_.max_ctx || h.mtp_pos < 0 || h.mtp_pos > opts_.max_ctx ||
        h.kv_tokens_len < 0 || h.kv_tokens_len > 2 * (int64_t)opts_.max_ctx ||
        h.mtp_kv_tokens_len < 0 || h.mtp_kv_tokens_len > 2 * (int64_t)opts_.max_ctx) {
        err = "session restore: implausible lengths in header";
        return false;
    }
    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const size_t idx_row_b = (size_t)cfg_.dsa_head_dim * 2;
    // Exact size is verified by the bounds-checked reader plus the final offset==size check
    // after the checkpoint section (its length is data-dependent, so no upfront total).}

    std::vector<int> active((size_t)h.pos), kv_tokens((size_t)h.kv_tokens_len), mtp_tokens((size_t)h.mtp_kv_tokens_len);
    if (!r.take(active.data(), active.size() * sizeof(int)) ||
        !r.take(kv_tokens.data(), kv_tokens.size() * sizeof(int)) ||
        !r.take(mtp_tokens.data(), mtp_tokens.size() * sizeof(int))) { err = "session restore: truncated token vectors"; return false; }
    if (ram && active != ram->tokens) { err = "RAM restore: prefix mismatch"; return false; }
    if (!ram && (h.mtp_pos || !mtp_tokens.empty() || kv_tokens.size() < active.size() ||
        !std::equal(active.begin(), active.end(), kv_tokens.begin()) ||
        std::any_of(active.begin(), active.end(), [&](int id) { return id < 0 || id >= cfg_.vocab_size; }))) {
        err = "session restore: invalid text prefix"; return false;
    }
    const size_t live_begin = r.off;
    struct Span { size_t off = 0; size_t bytes = 0; };
    struct GdpSpan { Span q, k, v, s; };
    struct DsaSpan { size_t k, v, idx; };
    // Phase 10 (#3): offsets walked from the same span table serialize emits.
    size_t h_off = 0;
    std::vector<GdpSpan> gdp_spans((size_t)std::max(0, h.num_gdp));
    std::vector<DsaSpan> dsa_spans((size_t)std::max(0, h.num_dsa));
    DsaSpan mtp_span{0, 0, 0};
    {
        std::vector<int> gdp_gpu0((size_t)std::max(0, cfg_.num_gdp_layers), 0);
        std::vector<int> dsa_gpu0((size_t)std::max(0, cfg_.num_dsa_layers), 0);
        const auto spans = impl_->build_state_spans(cfg_, h.pos, h.mtp_pos, gdp_gpu0, dsa_gpu0, kv_row_b, idx_row_b);
        size_t cur = r.off;
        for (const auto& sp : spans) {
            const char* what = "state";
            switch (sp.kind) {
                case Impl::StateSpan::GDP_Q: case Impl::StateSpan::GDP_K:
                case Impl::StateSpan::GDP_V: case Impl::StateSpan::GDP_S:
                    what = "GDP state"; break;
                case Impl::StateSpan::LAST_H: what = "hidden state"; break;
                case Impl::StateSpan::DSA_K: case Impl::StateSpan::DSA_V:
                case Impl::StateSpan::DSA_IDX: what = "DSA KV"; break;
                case Impl::StateSpan::MTP_K: case Impl::StateSpan::MTP_V:
                case Impl::StateSpan::MTP_IDX: what = "MTP KV"; break;
            }
            if (!r.skip(sp.bytes)) { err = std::string("session restore: truncated ") + what; return false; }
            switch (sp.kind) {
                case Impl::StateSpan::GDP_Q: gdp_spans[(size_t)sp.index].q = {cur, sp.bytes}; break;
                case Impl::StateSpan::GDP_K: gdp_spans[(size_t)sp.index].k = {cur, sp.bytes}; break;
                case Impl::StateSpan::GDP_V: gdp_spans[(size_t)sp.index].v = {cur, sp.bytes}; break;
                case Impl::StateSpan::GDP_S: gdp_spans[(size_t)sp.index].s = {cur, sp.bytes}; break;
                case Impl::StateSpan::LAST_H: h_off = cur; break;
                case Impl::StateSpan::DSA_K: dsa_spans[(size_t)sp.index].k = cur; break;
                case Impl::StateSpan::DSA_V: dsa_spans[(size_t)sp.index].v = cur; break;
                case Impl::StateSpan::DSA_IDX: dsa_spans[(size_t)sp.index].idx = cur; break;
                case Impl::StateSpan::MTP_K: mtp_span.k = cur; break;
                case Impl::StateSpan::MTP_V: mtp_span.v = cur; break;
                case Impl::StateSpan::MTP_IDX: mtp_span.idx = cur; break;
            }
            cur += sp.bytes;
        }
    }
    uint32_t cp_count = 0;
    if (!r.take(&cp_count, sizeof(cp_count)) || cp_count > 64) { err = "session restore: truncated checkpoint ring"; return false; }
    if (compact && (cp_count != ram->ref_count() + 1 || cp_count > Impl::kMaxCheckpoints)) {
        err = "RAM restore: invalid checkpoint count"; return false;
    }
    std::vector<Impl::PrefixCheckpoint> parsed_cps;
    parsed_cps.reserve(cp_count);
    for (uint32_t ci = 0; ci < cp_count; ++ci) {
        Impl::PrefixCheckpoint cp;
        int32_t cp_pos = 0, cp_mtp_pos = 0;
        uint32_t tok_len = 0, mtp_tok_len = 0;
        if (!r.take(&cp_pos, sizeof(cp_pos)) || !r.take(&cp_mtp_pos, sizeof(cp_mtp_pos)) ||
            !r.take(&tok_len, sizeof(tok_len)) || !r.take(&mtp_tok_len, sizeof(mtp_tok_len))) {
            err = "session restore: truncated checkpoint header"; return false;
        }
        if (cp_pos < 0 || cp_pos > opts_.max_ctx || tok_len != (uint32_t)cp_pos ||
            cp_mtp_pos < 0 || mtp_tok_len > (uint32_t)opts_.max_ctx) {
            err = "session restore: implausible checkpoint lengths"; return false;
        }
        cp.pos = cp_pos;
        cp.mtp_pos = cp_mtp_pos;
        cp.tokens.assign(tok_len, 0);
        cp.mtp_tokens.assign(mtp_tok_len, 0);
        if (!r.take(cp.tokens.data(), cp.tokens.size() * sizeof(int)) ||
            !r.take(cp.mtp_tokens.data(), cp.mtp_tokens.size() * sizeof(int))) {
            err = "session restore: truncated checkpoint tokens"; return false;
        }
        const bool from_live = compact && ci + 1 == cp_count;
        if (shared && !from_live) {
            uint64_t ticket = 0;
            if (!r.take(&ticket, sizeof(ticket)) || !(cp.state = ram->reference(ci, ticket)) ||
                !cp.state->valid(cfg_.num_gdp_layers, cfg_.dim, q_bytes, k_bytes, v_bytes, s_bytes)) {
                err = "RAM restore: missing or mismatched checkpoint reference"; return false;
            }
            parsed_cps.push_back(std::move(cp));
            continue;
        }
        if (from_live && (cp.pos != h.pos || cp.mtp_pos || !cp.mtp_tokens.empty() || cp.tokens != active)) {
            err = "RAM restore: final checkpoint does not match the active prefix"; return false;
        }
        // Re-read only the recurrent and hidden spans. The main reader
        // must still finish exactly at the end of the compact image.
        NcBlobReader live{data, h_off + (size_t)cfg_.dim * 2, live_begin};
        auto& state = from_live ? live : r;
        auto payload = ram_cache::make_state();
        payload->gdp.resize((size_t)cfg_.num_gdp_layers);
        for (auto& snap : payload->gdp) {
            snap.q_conv.assign(q_bytes, 0);
            snap.k_conv.assign(k_bytes, 0);
            snap.v_conv.assign(v_bytes, 0);
            snap.ssm.assign(s_bytes, 0);
            if (!state.take(snap.q_conv.data(), q_bytes) || !state.take(snap.k_conv.data(), k_bytes) ||
                !state.take(snap.v_conv.data(), v_bytes) || !state.take(snap.ssm.data(), s_bytes)) {
                err = "session restore: truncated checkpoint GDP state"; return false;
            }
        }
        payload->saved_last_h.assign((size_t)cfg_.dim, 0);
        if (!state.take(payload->saved_last_h.data(), (size_t)cfg_.dim * 2) || (from_live && live.off != live.n)) {
            err = "session restore: truncated checkpoint hidden state"; return false;
        }
        cp.state = std::move(payload);
        parsed_cps.push_back(std::move(cp));
    }
    if (r.off != size) { err = "session restore: trailing bytes"; return false; }
    if (!ram) {
        // Only [0,pos) was serialized. A previous rewind can have left
        // longer token trackers/checkpoints referring to unwritten rows.
        kv_tokens.resize(active.size());
        parsed_cps.erase(std::remove_if(parsed_cps.begin(), parsed_cps.end(), [&](const auto& cp) {
            return cp.mtp_pos || !cp.mtp_tokens.empty() || cp.tokens.size() > active.size() ||
                   !std::equal(cp.tokens.begin(), cp.tokens.end(), active.begin());
        }), parsed_cps.end());
    }

    std::vector<int> gdp_gpu((size_t)std::max(0, cfg_.num_gdp_layers), -1);
    std::vector<int> dsa_gpu((size_t)std::max(0, cfg_.num_dsa_layers), -1);
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer == MixerKind::GDP && bw.spec.gdp_idx >= 0) gdp_gpu[(size_t)bw.spec.gdp_idx] = bw.gpu_slot;
        if (bw.spec.mixer == MixerKind::DSA_MQA && bw.spec.dsa_idx >= 0) dsa_gpu[(size_t)bw.spec.dsa_idx] = bw.gpu_slot;
    }

    reset_state();
    impl_->checkpoints.clear();   // replaced from the blob below
    if (!impl_->ensure_kv_mapped(std::max(h.pos, h.mtp_pos), cfg_, opts_, stats_, err)) return false;

    auto copy_in = [&](const uint8_t* src, void* dev_ptr, size_t bytes, int gpu_slot,
                       const NcVmmRange* mapping = nullptr) -> bool {
        if (bytes == 0) return true;
        if (dev_ptr == nullptr) { err = "session restore: missing device buffer"; return false; }
        auto& g = impl_->gpus[(size_t)std::max(0, gpu_slot)];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaError_t copy;
#if !defined(STRATA_USE_HIP)
        if (mapping && mapping->base()) {
            if (mapping->base() != dev_ptr) { err = "session restore: wrong KV mapping"; return false; }
            copy = mapping->upload_prefix(src, bytes, g.stream, submitted);
        } else
#endif
        {
            copy = cudaMemcpyAsync(dev_ptr, src, bytes, cudaMemcpyHostToDevice, g.stream);
            if (copy == cudaSuccess && submitted) *submitted += bytes;
        }
        if (copy != cudaSuccess) {
            err = std::string("session restore: H2D copy failed: ") + cudaGetErrorString(copy);
            return false;
        }
        return true;
    };
    for (int gi = 0; gi < h.num_gdp; ++gi) {
        auto& gs = impl_->gdp_states[(size_t)gi];
        const int slot = gdp_gpu[(size_t)gi];
        const auto& sp = gdp_spans[(size_t)gi];
        if (!copy_in(data + sp.q.off, gs.q_conv, sp.q.bytes, slot) ||
            !copy_in(data + sp.k.off, gs.k_conv, sp.k.bytes, slot) ||
            !copy_in(data + sp.v.off, gs.v_conv, sp.v.bytes, slot) ||
            !copy_in(data + sp.s.off, gs.ssm, sp.s.bytes, slot)) return false;
    }
    {
        auto& gl = impl_->gpus.back();
        if (gl.d_saved_last_h != nullptr &&
            !copy_in(data + h_off, gl.d_saved_last_h, (size_t)cfg_.dim * 2, (int)impl_->gpus.size() - 1)) return false;
    }
#ifdef NC_ADA
    // Phase 7 cleanup: FP8 idx-cache rebuild after restore (was duplicated
    // verbatim for trunk and MTP caches).
    auto requantize_fp8 = [&](const DsaCache& dc, int rows, int slot) -> bool {
        if (dc.idx_k_fp8 == nullptr) return true;
        auto& gg = impl_->gpus[(size_t)slot];
        NC_CUDA_CHECK(cudaSetDevice(gg.dev_id));
        nc_idx_k_cache_quantize_rows(dc.idx_k_cache, cfg_.dsa_head_dim, 0,
                                     dc.idx_k_fp8, dc.idx_k_scale, 0,
                                     rows, cfg_.dsa_head_dim, gg.stream);
        return true;
    };
    for (int di = 0; di < h.num_dsa; ++di) {
        const auto& dc = impl_->dsa_caches[(size_t)di];
        const int slot = dsa_gpu[(size_t)di];
        const auto& sp = dsa_spans[(size_t)di];
        if (!copy_in(data + sp.k, dc.k_cache, (size_t)h.pos * kv_row_b, slot, &dc.k_vmm) ||
            !copy_in(data + sp.v, dc.v_cache, (size_t)h.pos * kv_row_b, slot, &dc.v_vmm) ||
            !copy_in(data + sp.idx, dc.idx_k_cache, (size_t)h.pos * idx_row_b, slot, &dc.idx_vmm)) return false;
        if (!requantize_fp8(dc, h.pos, slot)) return false; // FP8 cache rebuilt, not serialized
    }
    if (impl_->mtp.loaded) {
        const auto& dc = impl_->mtp.cache;
        const int slot = impl_->mtp.gpu_slot;
        if (!copy_in(data + mtp_span.k, dc.k_cache, (size_t)h.mtp_pos * kv_row_b, slot, &dc.k_vmm) ||
            !copy_in(data + mtp_span.v, dc.v_cache, (size_t)h.mtp_pos * kv_row_b, slot, &dc.v_vmm) ||
            !copy_in(data + mtp_span.idx, dc.idx_k_cache, (size_t)h.mtp_pos * idx_row_b, slot, &dc.idx_vmm)) return false;
        if (!requantize_fp8(dc, h.mtp_pos, slot)) return false;
#else
    for (int di = 0; di < h.num_dsa; ++di) {
        const auto& dc = impl_->dsa_caches[(size_t)di];
        const int slot = dsa_gpu[(size_t)di];
        const auto& sp = dsa_spans[(size_t)di];
        if (!copy_in(data + sp.k, dc.k_cache, (size_t)h.pos * kv_row_b, slot, &dc.k_vmm) ||
            !copy_in(data + sp.v, dc.v_cache, (size_t)h.pos * kv_row_b, slot, &dc.v_vmm) ||
            !copy_in(data + sp.idx, dc.idx_k_cache, (size_t)h.pos * idx_row_b, slot, &dc.idx_vmm)) return false;
    }
    if (impl_->mtp.loaded) {
        const auto& dc = impl_->mtp.cache;
        const int slot = impl_->mtp.gpu_slot;
        if (!copy_in(data + mtp_span.k, dc.k_cache, (size_t)h.mtp_pos * kv_row_b, slot, &dc.k_vmm) ||
            !copy_in(data + mtp_span.v, dc.v_cache, (size_t)h.mtp_pos * kv_row_b, slot, &dc.v_vmm) ||
            !copy_in(data + mtp_span.idx, dc.idx_k_cache, (size_t)h.mtp_pos * idx_row_b, slot, &dc.idx_vmm)) return false;
#endif  // NC_ADA
    }
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        if (cudaStreamSynchronize(g.stream) != cudaSuccess) {
            err = std::string("session restore: stream sync failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    cur_pos_ = h.pos;
    active_tokens_ = std::move(active);
    impl_->prefix_kv.kv_tokens = std::move(kv_tokens);
    impl_->prefix_kv.mtp_kv_tokens = std::move(mtp_tokens);
    if (impl_->mtp.loaded) impl_->mtp.pos = h.mtp_pos;
    impl_->checkpoints = std::move(parsed_cps);
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
        impl_->sync_suffix_and_append(active_tokens_, -1);
    }
    return true;
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    (void)err;
#ifdef NEMOCHONK_FULL
    impl_->df_prompt = 0;
#endif
    if (!token_ids || prompt_len <= 1) {
        reset_state();
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback)
    if (cur_pos_ > 0 && cur_pos_ <= max_match &&
        (int)active_tokens_.size() == cur_pos_ &&
        (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_ &&
        (!impl_->mtp.loaded || (impl_->mtp.pos >= 0 && impl_->mtp.pos <= (int)impl_->prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < cur_pos_; ++i) {
            if (active_tokens_[(size_t)i] < 0 ||
                active_tokens_[(size_t)i] != token_ids[i] ||
                impl_->prefix_kv.kv_tokens[(size_t)i] != token_ids[i]) {
                match = false;
                break;
            }
        }
        if (match) return cur_pos_;
    }

    if (opts_.neural_draft()) {
        // Only an exact append retains all the corresponding draft state.
        reset_state();
        return 0;
    }
    // Search saved checkpoints for longest matching prefix <= max_match whose physical DSA & MTP KV is intact
    const int best_idx = impl_->prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, impl_->checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &impl_->checkpoints[(size_t)best_idx] : nullptr;

    if (!best) {
        reset_state();
        return 0;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_state();
        return false;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        const auto& snap = best->state->gdp[(size_t)bw.spec.gdp_idx];
        if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
    }

    auto& gl = impl_->gpus.back();
    if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
    if (!cuda_chk(cudaMemcpyAsync(gl.d_saved_last_h, best->state->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream))) return -1;

    for (auto& g : impl_->gpus) {
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(g.stream))) return -1;
    }

    cur_pos_ = best->pos;
    if (impl_->mtp.loaded) impl_->mtp.pos = best->mtp_pos;
    active_tokens_ = best->tokens;
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    return best->pos;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err, const std::function<bool(int, int)>& progress_cb) {
    return forward_input_impl(token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err, progress_cb);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err,
                                  const std::function<bool(int, int)>& progress_cb) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens(token_ids, T, false, nullptr, out_id, err, progress_cb);
    }
    if (!forward_tokens(token_ids, T, true, nullptr, nullptr, err, progress_cb)) return false;

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(gl.d_logits, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    nc_filter_logits_f32(gl.d_logits, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    const NcSamplingParams params{temp, top_p, min_p, top_k};
    NcSamplingDist distribution;
    bool ready = false;
    if (cnt > 0 && cnt <= MAX_CAND) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        std::vector<std::pair<float, int>> cands;
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
        ready = nc_sampling_dist_filtered(cands, params, distribution);
    }
    if (!ready) {
        std::vector<float> logits((size_t)V);
        NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), gl.d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        nc_sampling_dist(logits.data(), V, params, distribution);
    }
    std::mt19937_64 rgen(rng_seed);
    *out_id = nc_sample_dist(distribution, rgen);
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err, const std::function<bool(int, int)>& progress_cb) {
    return forward_input_impl(nullptr, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err, progress_cb);
}

bool NcEngine::forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err, const std::function<bool(int, int)>& progress_cb) {
    if (T <= 0) return true;
#ifdef NEMOCHONK_FULL
    if (opts_.neural_draft() && !token_ids) {
        err = "neural drafting does not accept external embeddings";
        return false;
    }
#endif
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    int done = 0;
    while (done < T) {
        int chunk = std::min(T - done, opts_.max_chunk);
        if (!impl_->ensure_kv_mapped(cur_pos_ + chunk, cfg_, opts_, stats_, err)) return false;
#ifdef NC_ADA
        // Part B7: for small chunks, swap hot scratch fields to the
        // arena-resident (persisting-L2) decode buffers; RAII restores on
        // every exit path. Graph capture sees the swapped pointers.
        struct L2Swap {
            struct Saved { GpuCtx* g; float* streams; float* accum; __nv_bfloat16* lat; __nv_bfloat16* norm; };
            Saved saved[8];
            int n = 0;
            ~L2Swap() {
                for (int i = 0; i < n; ++i) {
                    saved[i].g->d_streams = saved[i].streams;
                    saved[i].g->d_latent_accum = saved[i].accum;
                    saved[i].g->d_latent_in = saved[i].lat;
                    saved[i].g->d_latent_normed = saved[i].norm;
                }
            }
        } l2swap;
        if (chunk <= 64 && nc_sm89_toggles().l2_scratch) {
            for (auto& gg : impl_->gpus) {
                if (!gg.d_streams_l2 || l2swap.n >= 8) continue;
                auto& s = l2swap.saved[l2swap.n++];
                s = {&gg, gg.d_streams, gg.d_latent_accum, gg.d_latent_in, gg.d_latent_normed};
                gg.d_streams = gg.d_streams_l2;
                gg.d_latent_accum = gg.d_latent_accum_l2;
                gg.d_latent_in = gg.d_latent_in_l2;
                gg.d_latent_normed = gg.d_latent_normed_l2;
            }
        }
#endif  // NC_ADA
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        impl_->prefix_kv.on_trunk_write(cur_pos_, token_ids ? (token_ids + done) : nullptr,
                                        chunk, impl_->checkpoints);

#ifdef NC_ADA
        // Item G: embed in T_sub slices (d_emb_in is T_sub-sized; streams are T_outer).
        const int Tsub = std::min(chunk, impl_->peer.active() ? opts_.max_chunk : 2048);
        auto& g0 = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        {
            // An earlier unchecked runtime call (HIP: e.g. a probe the platform does not support) can leave a sticky last error; report and clear it
            // here so the launch check below only sees this launch.
            const cudaError_t stale = cudaGetLastError();
            if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
        }
        for (int s0 = 0; s0 < chunk; s0 += Tsub) {
            const int tn = std::min(Tsub, chunk - s0);
            // h_emb_stage is refilled per slice: the previous slice's async
            // H2D copy must be finished before overwriting it (embed kernel
            // is tiny; the sync costs ~nothing vs a chunk).
            NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
            if (token_ids) {
                impl_->stage_token_embeddings(token_ids + done + s0, tn, H, cfg_.vocab_size, impl_->h_emb_stage);
            } else {
                std::memcpy(impl_->h_emb_stage, emb_bf16 + (size_t)(done + s0) * H, (size_t)tn * H * sizeof(uint16_t));
            }
            NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage,
                                          (size_t)tn * H * 2, cudaMemcpyHostToDevice, g0.stream));
            nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams + (size_t)s0 * R * H, tn, H, R, g0.stream);
        }
#else
        if (token_ids) {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->h_emb_stage);
        } else {
            std::memcpy(impl_->h_emb_stage, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        }
        auto& g0 = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage,
                                      (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g0.stream));
        {
            // An earlier unchecked runtime call (HIP: e.g. a probe the platform does not support) can leave a sticky last error; report and clear it
            // here so the launch check below only sees this launch.
            const cudaError_t stale = cudaGetLastError();
            if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
        }
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
#endif  // NC_ADA
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

#ifdef NC_ADA
        if (do_dump && done == 0 && chunk <= Tsub) {
#else
        if (do_dump && done == 0) {
#endif  // NC_ADA
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;
#ifdef NC_ADA
                // New empty mirror for each block and outer chunk. Only
                // the contiguous sub-tiles below can share its prefix.
                NcKvStage kv_stage = g.kv_stage_scratch;

                const bool pb = cfg_.is_gguf;
                const bool dec_q8 = (chunk <= 6 && impl_->is_gguf);
                // Everything up to the host wait on ev_router: router, mixer, wide write and the dense / shared FFN.
                // Item G: runs per T_sub slice (s0/tn); streams/shared_out/topk/latent
                // are T_outer-offset, all mixer/dense/shared scratch is T_sub-based.
                auto pre_dispatch_sub = [&](int s0, int tn) {
                    const auto tw0 = std::chrono::steady_clock::now();
                    float* streams_s = g.d_streams + (size_t)s0 * R * H;
                    if (spec.ffn == FfnKind::MOE) {
                        uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                         ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(streams_s, bw.moe.d_shortcut_read_logit,
                                             bw.moe.shortcut_pre_norm, g.d_shortcut,
                                             tn, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, tn, sc_q8, s0);
                    }

                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(streams_s, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         tn, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    impl_->prof_mark(g, spec.mixer == MixerKind::GDP ? Impl::PROF_GDP : Impl::PROF_DSA, true, g.stream);
                    if (spec.mixer == MixerKind::GDP) {
                        impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, tn, attn_q8);
                    } else {
                        impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, cur_pos_ + s0, tn, attn_q8, &kv_stage, &stats_);
                    }
                    impl_->prof_mark(g, spec.mixer == MixerKind::GDP ? Impl::PROF_GDP : Impl::PROF_DSA, false, g.stream);

                    nc_wide_write(streams_s, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, tn, H, R, g.stream, pb);

                    impl_->prof_mark(g, Impl::PROF_DENSE_SHARED, true, g.stream);
                    if (spec.ffn == FfnKind::DENSE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(streams_s, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             tn, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, tn, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                        uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)tn * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, tn, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                        nc_wide_write(streams_s, g.d_ffn_out, nullptr,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, tn, H, R, g.stream, pb);
                    } else if (spec.ffn == FfnKind::MOE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(streams_s, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             tn, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out + (size_t)s0 * H, tn, ffn_q8);
                    }
                    impl_->prof_mark(g, Impl::PROF_DENSE_SHARED, false, g.stream);
                    stats_.t_pre_dispatch_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tw0).count();
                };
                // GDP blocks do not depend on the position, so their decode / verify segment is the same work every
                // step: with --cuda-graph it is one graph launch instead of ~20 kernel launches.
                if (impl_->seg_graphs_on && spec.mixer == MixerKind::GDP && chunk <= 6 && !do_dump) {
                    const uint64_t key = (uint64_t)b | ((uint64_t)chunk << 16) |
                                         ((uint64_t)(impl_->record_gdp_hist ? 1 : 0) << 24) | ((uint64_t)(dec_q8 ? 1 : 0) << 25);
                    if (spec.ffn == FfnKind::MOE) impl_->commit_moe_promotions(g, bw.moe);
                    auto seg = [&]() { pre_dispatch_sub(0, chunk); };
                    if (!impl_->run_segment(g, key, seg, err)) return false;
                } else if (spec.ffn == FfnKind::MOE) {
                    // Item G step 1: router+mixer+shared per sub-chunk (streams
                    // rows are T_outer-offset; scratch is T_sub-based).
                    for (int s0 = 0; s0 < chunk; s0 += Tsub) {
                        pre_dispatch_sub(s0, std::min(Tsub, chunk - s0));
                    }
                } else {
                    for (int s0 = 0; s0 < chunk; s0 += Tsub) {
                        pre_dispatch_sub(s0, std::min(Tsub, chunk - s0));
                    }
                }

                if (spec.ffn == FfnKind::MOE) {
                    // Item G step 2: one dispatch across the whole chunk (host
                    // topk/latent arrays are T_outer; grouped execution slices
                    // internally at MAX_MOE_INTER_TASKS in finish_moe_routed).
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan);
                    impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                    // Item G step 3: norm+up per sub-chunk, ONE wide_write per
                    // token (routed+shared summed once - retention applied once).
                    for (int s0 = 0; s0 < chunk; s0 += Tsub) {
                        const int tn = std::min(Tsub, chunk - s0);
                        impl_->finish_moe_tail(g, bw.moe, cfg_, g.d_routed_out + (size_t)s0 * H, tn, s0);
                        nc_wide_write(g.d_streams + (size_t)s0 * R * H, g.d_routed_out + (size_t)s0 * H,
                                      g.d_shared_out + (size_t)s0 * H,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, tn, H, R, g.stream, pb);
                    }
#else

                const bool pb = cfg_.is_gguf;
                const bool dec_q8 = (chunk <= 6 && impl_->is_gguf);
                cudaError_t mixer_status = cudaSuccess;
                // Everything up to the host wait on ev_router: router, mixer, wide write and the dense / shared FFN.
                auto pre_dispatch = [&]() {
                    if (spec.ffn == FfnKind::MOE) {
                        uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                         ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                             bw.moe.shortcut_pre_norm, g.d_shortcut,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                    }

                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    if (spec.mixer == MixerKind::GDP) {
                        impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                    } else {
                        mixer_status = impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                                            cfg_, g.d_normed, g.d_mixer_out, cur_pos_, chunk, attn_q8);
                        if (mixer_status != cudaSuccess) return;
                    }

                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);

                    if (spec.ffn == FfnKind::DENSE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                        uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                        nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    } else if (spec.ffn == FfnKind::MOE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                    }
                };
                // GDP blocks do not depend on the position, so their decode / verify segment is the same work every
                // step: with --cuda-graph it is one graph launch instead of ~20 kernel launches.
                if (impl_->seg_graphs_on && spec.mixer == MixerKind::GDP && chunk <= 6 && !do_dump) {
                    const uint64_t key = (uint64_t)b | ((uint64_t)chunk << 16) |
                                         ((uint64_t)(impl_->record_gdp_hist ? 1 : 0) << 24) | ((uint64_t)(dec_q8 ? 1 : 0) << 25);
                    if (spec.ffn == FfnKind::MOE) impl_->commit_moe_promotions(bw.moe);
                    if (!impl_->run_segment(g, key, pre_dispatch, err)) return false;
                } else {
                    pre_dispatch();
                    NC_CUDA_CHECK(mixer_status);
                }

                if (spec.ffn == FfnKind::MOE) {
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan);
                    impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
#endif  // NC_ADA
                }

#ifdef NEMOCHONK_FULL
                auto& df = impl_->dflash2;
                if (df.loaded) {
                    // The five taps are normalized inputs of the NEXT mixer
                    // (the final tap uses the output norm), not raw residuals.
                    for (int tap = 0; tap < 5; ++tap) {
                        if (b != df.target_layers[tap]) continue;
                        const bool last = b + 1 == cfg_.num_blocks();
                        auto* read = last ? g.d_readout_logit : impl_->blocks[b + 1].attn_conn.d_read_logit;
                        auto* norm = last ? g.d_final_norm_w : impl_->blocks[b + 1].attn_norm;
                        nc_wide_read_rmsnorm(g.d_streams, read, norm, df.d_ctx_tmp,
                                             chunk, H, R, cfg_.norm_eps, g.stream);
                        const size_t row = size_t(H) * sizeof(*df.d_ctx_tmp);
                        NC_CUDA_CHECK(cudaMemcpy2DAsync(df.d_taps_chunk + tap * H, 5 * row,
                                      df.d_ctx_tmp, row, row, chunk, cudaMemcpyDeviceToDevice, g.stream));
                        break;
                    }
                }
#endif
                if (do_dump && done == 0 && (b <= 5 || b == cfg_.num_blocks() - 1)) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
        }

        const bool had_prev = (cur_pos_ > 0);
        cur_pos_ += chunk;
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
#ifdef NEMOCHONK_FULL
        if (impl_->dflash2.loaded && !impl_->record_gdp_hist) {
            impl_->dflash2.ingest(chunk, cur_pos_ - chunk, gl.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
#endif
        uint8_t* head_q8 = (chunk <= 6 && is_last_chunk && (!token_ids || !impl_->mtp.loaded) &&
                            nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
#ifdef NC_ADA
        // Item G: final norm + MTP catch-up interleaved per T_sub slice
        // (d_final_h is T_sub-sized; each slice's rows are consumed before reuse).
        const __nv_bfloat16* last_h = nullptr;
        for (int s0 = 0; s0 < chunk; s0 += Tsub) {
            const int tn = std::min(Tsub, chunk - s0);
            nc_wide_read_rmsnorm(gl.d_streams + (size_t)s0 * R * H, gl.d_readout_logit,
                                 gl.d_final_norm_w, gl.d_final_h,
                                 tn, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);
#ifdef NEMOCHONK_FULL
            if (impl_->dmtp5.loaded && !impl_->record_gdp_hist) {
                // One slice (max_chunk <= Tsub). Pair each token after the first
                // with the target hidden state *preceding* it.
                if (had_prev && !impl_->dmtp5_forward(gl, cfg_, token_ids + done,
                    gl.d_saved_last_h, 1, nullptr, true, err)) return false;
                if (tn > 1 && !impl_->dmtp5_forward(gl, cfg_, token_ids + done + 1,
                    gl.d_final_h, tn - 1, nullptr, true, err)) return false;
            }
#endif
            if (token_ids && impl_->mtp.loaded) {
                const int* ids = token_ids + done;
                nc_draft_prefill_batches(ids, chunk, s0, tn, gl.d_final_h, had_prev ? gl.d_saved_last_h : nullptr,
                    [&](const int* tokens, const __nv_bfloat16* prev_h, int count) {
                        const int available = opts_.max_ctx - impl_->mtp.pos;
                        if (available > 0)
                            impl_->run_mtp_batch(gl, cfg_, tokens, prev_h, std::min(count, available),
                                                 nullptr, opts_.shortcut_overlap, 0, stats_, false, (int)(tokens - ids));
                    });
            }
            last_h = gl.d_final_h + (size_t)(tn - 1) * H;
        }

        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
#else
        nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                             gl.d_final_norm_w, gl.d_final_h,
                             chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);

        // If MTP is loaded, populate MTP KV cache for (token[done], prev_last_h) whenever continuing
        // an existing sequence (had_prev || done > 0), then batch-populate the remaining chunk - 1 pairs.
        if (token_ids && impl_->mtp.loaded) {
            if ((done > 0 || had_prev) && impl_->mtp.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.d_saved_last_h,
                                    nullptr, opts_.shortcut_overlap, 0, stats_);
            }
            if (chunk > 1) {
                int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
                if (mtp_batch > 0) {
                    impl_->run_mtp_batch(gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                         mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                }
            }
        }

        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
#endif  // NC_ADA
        cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) {
            active_tokens_.push_back(token_ids ? token_ids[done - chunk + ci] : -1);
        }
        if (progress_cb && !progress_cb(done, T)) {
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            err = "prefill interrupted";
            return false;
        }

        if (is_last_chunk) {
#ifdef NC_ADA
            if (do_dump && chunk <= Tsub) {
#else
            if (do_dump) {
#endif  // NC_ADA
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (need_full_logits || out_greedy_id != nullptr) {
                nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, (chunk == 1) ? head_q8 : nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            }

            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
#ifdef NC_ADA
                {
                    const auto tw0 = std::chrono::steady_clock::now();
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    stats_.t_final_sync_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tw0).count();
                }
#else
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
#endif  // NC_ADA
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
#ifdef NC_ADA
                {
                    const auto tw0 = std::chrono::steady_clock::now();
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    stats_.t_final_sync_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tw0).count();
                }
            } else if (!impl_->defer_final_sync) {
                const auto tw0 = std::chrono::steady_clock::now();
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                stats_.t_final_sync_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tw0).count();
            }
        }
    }
    for (auto& gg : impl_->gpus) impl_->prof_summarize(gg, stats_);
#else
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else if (!impl_->defer_final_sync) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }
    }
#endif  // NC_ADA
    return true;
}

#ifdef NEMOCHONK_FULL
#include "nc_dmtp5_propose.inc"

bool NcEngine::draft_dflash2(int last_token, int depth, std::vector<int>& ids, std::string& err) {
    auto& df = impl_->dflash2;
    auto& gl = impl_->gpus.back();
    if (df.kv_len != cur_pos_) { err = "DFlash2: stale tap cache"; return false; }
    if (!impl_->df_prompt) impl_->df_prompt = cur_pos_;
    if (opts_.df_copy_first) {
        ids = nc_full::copy_first(active_tokens_, last_token, impl_->df_prompt, depth, cfg_.vocab_size);
        if (!ids.empty()) {
            ++stats_.copy_first_steps;
            return true;
        }
    }
    const auto start = std::chrono::steady_clock::now();
    const int H = cfg_.dim;
    int block[16];
    block[0] = last_token;
    std::fill(block + 1, block + 16, df.mask_token_id);
    impl_->stage_token_embeddings(block, 16, H, cfg_.vocab_size, impl_->h_emb_stage);
    NC_CUDA_CHECK(cudaMemcpyAsync(df.d_x, impl_->h_emb_stage, size_t(16) * H * 2,
                                  cudaMemcpyHostToDevice, gl.stream));
    df.set_pos(cur_pos_, gl.stream);
    df.draft_body(gl.stream);
    nc_linear_f32(gl.cublas, df.d_h_out + H, gl.output_w, gl.d_logits, depth,
                  gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
    df.gemm_bf16(df.sel_hproj, df.d_h_out + H, df.d_sel_g, df.selector_rank, depth, H, gl.stream);
    k_df2_top32_tail<<<depth, 1024, 0, gl.stream>>>(
        gl.d_logits, cfg_.vocab_size, df.d_cand_ids, df.d_cand_vals, df.d_tail_ml);
    k_df2_bilinear_select<<<1, 1024, 0, gl.stream>>>(
        last_token, depth, cfg_.vocab_size, df.selector_rank, df.d_cand_ids, df.d_cand_vals,
        df.d_tail_ml, df.d_sel_g, df.sel_pred, df.sel_succ, gl.d_argmax_id, df.d_prob);
    NC_CUDA_CHECK(cudaGetLastError());
    float probs[5]{};
    ids.resize(depth);
    NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_argmax_id, depth * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, gl.stream));
    if (opts_.df_adaptive)
        NC_CUDA_CHECK(cudaMemcpyAsync(probs, df.d_prob, depth * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    if (opts_.df_adaptive) {
        impl_->df_cost.observe_draft(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count());
        ids.resize(impl_->df_cost.choose(probs, depth));
    }
    return true;
}
#endif

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                               const NcDraftConsumer& consume, int max_drafts) {
    return step_mtp_impl(last_token, depth, nullptr, nullptr, out_tokens, err, consume, max_drafts);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err, const NcDraftConsumer& consume, int max_drafts) {
    return step_mtp_impl(last_token, depth, &sp, &rng, out_tokens, err, consume, max_drafts);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err, const NcDraftConsumer& consume, int max_drafts) {
    out_tokens.clear();
    const int draft_cap = (max_drafts >= 0) ? std::min(5, max_drafts) : 5;
    const int hard_cap = std::min(draft_cap, std::max(0, opts_.max_ctx - cur_pos_ - 1)); // history holds up to 1 + 5 = 6 positions
    depth = std::min(depth, hard_cap);
    const int lookup_cap = std::min(hard_cap, nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk));
    const bool have_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0 && lookup_cap >= 1);
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);   // --chunk 1: 0, plain decode
    int req_depth = depth;
#ifdef NC_ADA
    // A rejected draft is rolled back from the recorded GDP history, and that history outlives a reset.
    // Without every layer's buffers there is nothing recorded to roll back to, so no verify may run.
    const bool hist_ok = std::all_of(impl_->gdp_states.begin(), impl_->gdp_states.end(),
                                     [](const GdpState& s) { return s.ssm_hist != nullptr; });
#endif  // NC_ADA
    if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++impl_->mtp_cooldown >= 16) {
                impl_->mtp_cooldown = 0;
                req_depth = 1;
            }
        }
    }
#ifdef NEMOCHONK_FULL
    const bool neural = nc_full::allow_draft(impl_->dflash2.loaded || impl_->dmtp5.loaded,
                                             sp != nullptr, hist_ok && cur_pos_ > 0, req_depth);
    if (!neural && (!hist_ok || !impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
#elif defined(NC_ADA)
    if ((!hist_ok || !impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
#else
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
#endif  // NC_ADA
        int nxt = 0;
        if (sp) {
            std::vector<float> lg;
            if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
            nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
        } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(nxt);
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = m.pos;

    std::vector<int> draft_ids;
    bool used_lookup = false;
    if (have_lookup) {
        impl_->sync_suffix_and_append(active_tokens_, last_token);
        const int max_l = std::clamp(lookup_cap, 1, 5);
        int32_t lbuf[5] = {};
        const int ln = impl_->suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

#ifdef NEMOCHONK_FULL
    if (neural) {
        if (impl_->dflash2.loaded) {
            if (!draft_dflash2(last_token, req_depth, draft_ids, err)) return false;
        } else {
            if (impl_->dmtp5.pos != cur_pos_ - 1) { err = "DMTP-5: stale draft cache"; return false; }
            if (!draft_dmtp5(last_token, req_depth, draft_ids, err)) return false;
        }
        for (int id : draft_ids)
            if (id < 0 || id >= cfg_.vocab_size) { err = "invalid neural proposal"; return false; }
    } else
#endif
    if (!used_lookup) {
#ifdef NC_ADA
        if (!hist_ok || !impl_->mtp.loaded || req_depth <= 0) {
#else
        if (!impl_->mtp.loaded || req_depth <= 0) {
#endif  // NC_ADA
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        }
        // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
        const int need_mtp_kv = std::min(opts_.max_ctx, std::max(cur_pos_, m.pos) + req_depth + 1);
        if (!impl_->ensure_kv_mapped(need_mtp_kv, cfg_, opts_, stats_, err)) return false;
        draft_ids.reserve((size_t)req_depth);
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = gl.d_saved_last_h;

        for (int d = 0; d < req_depth; ++d) {
            if (m.pos >= opts_.max_ctx) break;
            impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                opts_.shortcut_overlap, opts_.promote_thresh, stats_, d > 0);
            cur_h = gl.d_final_h;
            nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            int pred = 0;
            cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
            cudaStreamSynchronize(gl.stream);
            draft_ids.push_back(pred);
            cur_tok = pred;
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
#ifdef NEMOCHONK_FULL
    const auto verify_start = opts_.df_adaptive ? std::chrono::steady_clock::now()
                                                 : std::chrono::steady_clock::time_point{};
#endif
    impl_->defer_final_sync = true;   // the lm_head + argmax below go on the same stream and end in one sync
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=4 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
#ifdef NC_ADA
    const uint8_t* v_head_q8 = (Vlen <= 6 && (gl.output_w.qtype == NcQuantType::Q8_0_P || nc_qtype_is_kquant(gl.output_w.qtype))) ? gl.d_act_q8 : nullptr;
#else
    const uint8_t* v_head_q8 = (Vlen <= 6 && impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
#endif  // NC_ADA
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    int accepted = 0;
    if (!sp) {
        for (int i = 0; i < Vlen; ++i) {
            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
        }
        std::vector<int> target_ids((size_t)Vlen);
        // Also the trunk's error check: forward_tokens left its final sync to this one (defer_final_sync).
        NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

#ifdef NEMOCHONK_FULL
        if (opts_.df_adaptive) impl_->df_cost.observe_verify(Vlen,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - verify_start).count());
#endif
        accepted = nc_spec_verify_greedy(draft_ids, target_ids, out_tokens, consume);
    } else {
        // Speculative sampling instead of greedy verification (nc_sampling.hpp). Logit rows are copied one at a time,
        // so a rejected draft skips the rows behind it.
        const int V = cfg_.vocab_size;
        std::vector<float>& row = impl_->h_spec_logits;
        row.resize((size_t)V);
        std::string copy_err;
        auto target_logits = [&](int i) -> const float* {
            cudaError_t ce = cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)i * V, (size_t)V * sizeof(float),
                                             cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
            return row.data();
        };
        accepted = nc_spec_verify_drafts(draft_ids, V, *sp, target_logits, *rng, out_tokens, consume);
        if (accepted < 0) {
            err = "MTP speculative sampling: logits copy failed: " + copy_err;
            return false;
        }
    }

    if (used_lookup) {
        impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        if (impl_->mtp.loaded && opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            impl_->mtp_accept_ema = 0.80 * impl_->mtp_accept_ema + 0.20 * step_acc;
            if (impl_->mtp_accept_ema >= 0.65) {
                impl_->mtp_eff_depth = depth;
            } else if (impl_->mtp_accept_ema >= 0.45) {
                impl_->mtp_eff_depth = std::min(depth, 2);
            } else if (impl_->mtp_accept_ema >= 0.25) {
                impl_->mtp_eff_depth = 1;
            } else {
                impl_->mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (one copy kernel per GPU)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        // One rollback launch per GPU over all of its GDP blocks (was 4 cudaMemcpyAsync + cudaSetDevice per block).
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (g.d_rb_desc == nullptr) {
                std::vector<NcRollbackDesc> descs;
                for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                    const auto& bw = impl_->blocks[(size_t)b];
                    if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                    auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (descs.empty()) continue;
                NcRollbackDesc* d_tmp = nullptr;
                cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                if (de == cudaSuccess)
                    de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                if (de != cudaSuccess) {
                    if (d_tmp) cudaFree(d_tmp);
                    err = std::string("MTP rollback descriptors: ") + cudaGetErrorString(de);
                    return false;
                }
                g.d_rb_desc = d_tmp;                    // published only once complete
                g.n_rb_desc = (int)descs.size();
                g.rb_max_bytes = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
            }
            nc_rollback_copy(g.d_rb_desc, g.n_rb_desc, accepted, g.rb_max_bytes, g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        cur_pos_ = saved_pos + accepted + 1;
        active_tokens_.resize((size_t)cur_pos_);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (m.pos < opts_.max_ctx) {
                    impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                        opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
                if (accepted > 0 && m.pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                    impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            } else {
                m.pos = saved_mtp_pos + accepted + 1;
            }
        }
        cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (m.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                    opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
            if (accepted > 0 && m.pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
        } else {
            m.pos = saved_mtp_pos + accepted;
            if (m.pos < opts_.max_ctx && accepted > 0) {
                impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                    gl.d_mtp_x, false, 0, stats_);
            }
        }
    }
#ifdef NEMOCHONK_FULL
    // Never ingest rejected suffixes into a wrapping ring. A consumer stop
    // leaves the last published token pending, just like ordinary verification.
    if (neural && impl_->dflash2.loaded) {
        impl_->dflash2.ingest(accepted + 1, saved_pos, gl.stream);
        NC_CUDA_CHECK(cudaGetLastError());
    } else if (neural && accepted > 0) {
        // Pass 1 already committed the boundary (last_token, saved_last_h).
        if (!impl_->dmtp5_forward(gl, cfg_, draft_ids.data(), gl.d_final_h,
                                   accepted, nullptr, true, err)) return false;
    }
#endif
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err);
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err);
}

}  // namespace strata::nemochonk
