// engine/src/nemochonk/nc_cpu_mxfp4.hpp - Runtime-dispatched AVX2+FMA / ARM64 NEON / scalar MXFP4 + K-quant + Strata S_K CPU expert engine.
#pragma once

#include "nc_gguf.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::nemochonk {

enum class ExpertFmt : uint8_t {
    MXFP4 = 0, // Official OCP MXFP4 (E2M1 nibbles + UE8M0/32w scales)
    S4_K  = 1, // Strata S4_K (134 B / 256w, fwht64)
    S3_K  = 2, // Strata S3_K (102 B / 256w, fwht64)
    S2_K  = 3, // Strata S2_K (70  B / 256w, fwht64)
    KQUANT = 4, // Native GGUF K-quant / Q8_0 (see w1_qtype / w2_qtype)
};

// 40-byte CPU activation Q8_1 block (32 signed int8 quants + float scale d + exact float sum s = d * sum(qs))
struct NcCpuActQ8_1 {
    float d;
    float s;
    int8_t qs[32];
};

// A grouped CPU expert job: ONE expert evaluated across `count` (1..8) tokens in one pass over weight bytes!
struct CpuExpertGroup {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    const uint8_t* w1_packed = nullptr;  // MXFP4 w1, K-quant w1, or S_K w1 bytes
    const uint8_t* w1_scale  = nullptr;  // MXFP4 w1 UE8M0 scales (null for K-quant / S_K)
    const uint8_t* w2_packed = nullptr;  // MXFP4 w2, K-quant w2, or S_K w2 bytes
    const uint8_t* w2_scale  = nullptr;  // MXFP4 w2 UE8M0 scales (null for K-quant / S_K)
    int count = 0;                       // 1..8 tokens hitting this expert
    int token_idx[8] = {};
    float weight[8]  = {};
};

// Backwards-compatible single-token task helper (used by unit tests)
struct CpuExpertTask {
    const uint8_t* w1_packed = nullptr;
    const uint8_t* w1_scale  = nullptr;
    const uint8_t* w2_packed = nullptr;
    const uint8_t* w2_scale  = nullptr;
    const float*   latent_in = nullptr;
    float          weight    = 1.0f;
    int            token_idx = 0;
};

// Active CPU ISA name ("avx2-fma", "neon", or "scalar")
const char* active_mxfp4_cpu_isa() noexcept;
bool nc_cpu_has_avx2() noexcept;
bool nc_cpu_has_signed_w1() noexcept;
bool nc_cpu_use_avx512() noexcept;
// AVX-512F/BW/VL/DQ + VNNI with OS zmm state.
bool nc_cpu_has_avx512() noexcept;

// Logical CPUs this process may run on: its affinity mask on Linux (a container cpuset, taskset, numactl),
// std::thread::hardware_concurrency() elsewhere. Always >= 1.
int nc_usable_cpu_count();
// Default CpuMxfp4Pool size when --cpu-threads is not given. The pool's workers spin while they wait for work,
// so this must not oversubscribe the CPUs counted by nc_usable_cpu_count(). Always >= 1.
int nc_auto_cpu_threads();
// Part A3: pick the logical CPU a pin-mode miss-pool worker (tid >= 1) binds to.
// Pure mapping over explicit candidate lists (unit-testable without a pool):
// num_threads <= #physical primaries -> unique primary cores; else all affinity
// CPUs. tid starts at 1, so CPU 0 stays free for the main/coordinator thread.
int nc_pin_cpu_for_worker(int tid, int num_threads,
                          const std::vector<int>& phys_primaries,
                          const std::vector<int>& all_cpus);
// Part A3 (Linux): one primary logical CPU per physical core, intersected with
// `cpus`, from /sys topology thread_siblings_list (falls back to first
// min(phys,|cpus|) entries of `cpus` when topology is unreadable).
std::vector<int> nc_physical_primary_cpus(const std::vector<int>& cpus);

// Runtime-dispatched K-quant CPU activation quantizer & dot products (used by CpuMxfp4Pool & unit tests)
void nc_quant_f32_to_q8_1_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept;
void nc_f32_to_bf16_cpu(const float* src, uint16_t* dst, size_t n) noexcept;
float nc_kquant_dot_q8_1_cpu(NcQuantType qt, const uint8_t* row, const NcCpuActQ8_1* act, int K) noexcept;
void nc_kquant_row_multi_tok_cpu(NcQuantType qt, const uint8_t* row,
                                 const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept;

class CpuMxfp4Pool {
public:
    // Ordered assigns each Nano MXFP4 W2 output tile to one worker for
    // all groups. Mixed formats and other shapes keep dynamic scheduling.
    enum class Reduction : uint8_t { Dynamic, Ordered };

    explicit CpuMxfp4Pool(int num_threads = 0);
    CpuMxfp4Pool(int num_threads, Reduction reduction);
    ~CpuMxfp4Pool();

    CpuMxfp4Pool(const CpuMxfp4Pool&) = delete;
    CpuMxfp4Pool& operator=(const CpuMxfp4Pool&) = delete;

    int num_threads() const { return num_threads_; }
    Reduction reduction() const noexcept { return reduction_; }

    // Fast grouped execution (1..8 tokens per expert read): supports MXFP4 + K-quants + S4_K + S3_K + S2_K!
    void run_groups(const CpuExpertGroup* groups, int n_groups,
                    const float* latent_in_all, float* out_accum, int n_tokens,
                    int latent_dim, int inter_dim, float clamp_scale);

    // Zero-syscall async dispatch on persistent coordinator thread.
    // signal (optional, STRATA_NC_CPU_SIGNAL): host-mapped flag set to
    // signal_val once out_accum is complete, so a GPU stream can wait on it
    // without the host in the loop. With a signal the groups are copied
    // (the caller may free them). Ported from upstream 6acfac9b2.
    void start_groups_async(const CpuExpertGroup* groups, int n_groups,
                            const float* latent_in_all, float* out_accum, int n_tokens,
                            int latent_dim, int inter_dim, float clamp_scale,
                            volatile uint32_t* signal = nullptr, uint32_t signal_val = 0);
    void wait_groups_async();

    // Single-task convenience wrapper (unit tests)
    void run_tasks(const CpuExpertTask* tasks, int n_tasks,
                   float* out_accum, int n_tokens,
                   int latent_dim, int inter_dim, float clamp_scale);

private:
    void worker_loop(int tid);
    void async_loop();
    void run_single_range(int tid);

    int num_threads_ = 1;
    bool use_avx2_ = false;
    const Reduction reduction_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> done_count_{0};
    std::atomic<int> sleeping_workers_{0};
    std::mutex worker_mu_;
    std::condition_variable worker_cv_;

    const CpuExpertGroup* cur_groups_ = nullptr;
    int cur_n_groups_ = 0;
    const float* cur_latent_all_ = nullptr;
    float* cur_out_ = nullptr;
    int cur_n_tokens_ = 0;
    int cur_latent_dim_ = 768;
    int cur_inter_dim_ = 4096;
    float cur_clamp_ = 16.0f;

    // Pre-transformed activation caches
    bool has_sk_groups_ = false;
    bool has_kq_groups_ = false;
    int  cur_total_group_toks_ = 0;
    std::vector<strata::quant::sk::BlockQ8_1_G64> sk_x_q8_;
    std::vector<NcCpuActQ8_1> kq_x_q8_;
    std::vector<NcCpuActQ8_1> kq_inter_q8_;
    std::vector<int> grp_inter_off_;
    std::vector<float> inter_buf_;
    std::vector<float> tls_out_;
    std::atomic<int> phase_{0};
    std::atomic<int> next_work_{0};

    // Persistent async coordinator thread for GPU/CPU overlap
    std::thread async_thread_;
    std::atomic<uint64_t> async_epoch_{0};
    std::atomic<bool> async_done_{true};
    volatile uint32_t* async_signal_ = nullptr;
    uint32_t async_signal_val_ = 0;
    std::vector<CpuExpertGroup> async_groups_copy_;
    std::atomic<int> async_sleeping_{0};
    std::mutex async_mu_;
    std::condition_variable async_cv_;
    const CpuExpertGroup* async_groups_ = nullptr;
    int async_n_groups_ = 0;
    const float* async_latent_all_ = nullptr;
    float* async_out_ = nullptr;
    int async_n_tokens_ = 0;
    int async_latent_dim_ = 768;
    int async_inter_dim_ = 4096;
    float async_clamp_ = 16.0f;
};

// Runtime-dispatched single-row MXFP4 dot product (AVX2+FMA -> ARM64 NEON -> scalar)
float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K) noexcept;

// Internal AVX2+FMA hooks (compiled in nc_cpu_mxfp4_avx2.cpp, called only when nc_cpu_has_avx2())
#if defined(NC_HAVE_AVX2_TU)
float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept;
// AVX-512 implementation; callers must check CPU and OS support first.
float nc_mxfp4q8_dot_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const NcCpuActQ8_1* act, int K) noexcept;
float nc_mxfp4_dot_f32_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                   const float* x, int K) noexcept;
// Part B6: true 4-row AVX-512 GEMV + row-multi-token (shared activation /
// weight unpacks, one horizontal reduction per row at the end).
void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t* packed_base, size_t packed_stride,
                                     const uint8_t* scale_base, size_t scale_stride,
                                     const float* x, int K, float out4[4]) noexcept;
// Signed-LUT W1 projection. The caller guarantees K == 768.
void nc_mxfp4_gemv_4rows_avx512_signed_impl(const uint8_t* packed_base, size_t packed_stride,
                                            const uint8_t* scale_base, size_t scale_stride,
                                            const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                        const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;
void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;

void nc_quant_f32_to_q8_1_avx2_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept;
void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q6k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q5k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q3k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q8_0_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept;
void nc_f32_to_bf16_avx2_impl(const float* src, uint16_t* dst, size_t n) noexcept;
#endif

}  // namespace strata::nemochonk
