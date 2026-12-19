# NemoChonk sm_89 remaining backlog — verification against primary sources

Date: 2026-12-19. Branch: `nemochonk-nano-95b-ADA` (HEAD `7035da67f`).
Scope: research only, no engine code changed. This note re-verifies every
still-open item from
[2026-12-18-nemochonk-ada-vram-kernel-research.md](2026-12-18-nemochonk-ada-vram-kernel-research.md)
against primary sources fetched 2026-12-19: NVIDIA CUDA documentation
(Programming Guide v13.5, Best Practices Guide, Driver API), upstream
source in llama.cpp / FlashInfer / vLLM / CUTLASS / DeepGEMM, the
DeepSeek-V3.2 paper, the Flash-Decoding blog post, and Tri Dao's
ReplaySSM post. Each external claim carries its source URL. Local line
numbers are from the branch above; remote line numbers from `main` as
fetched 2026-12-19 and will drift.

Local model arithmetic (unchanged from the prior doc, `nc_config.hpp`
defaults): H=3072, vocab=262144, E=512 experts/layer, K=10/layer/token,
latent L=768, intermediate I=4096, 29 MoE layers (incl. MTP), 32 GDP
layers, 8 DSA layers (+1 MTP DSA cache), dsa_topk=2048, indexer 4 heads
× 128 dims, head_dim=256, n_kv_heads=1. One MXFP4 expert slot is
3.1875 MiB; one extra slot in every MoE layer costs 92.4 MiB;
**1 GiB ≈ 11 slots/layer**.

## Closed since the prior doc (verified in git, not re-litigated)

| Item | Status | Evidence |
|---|---|---|
| Q1-C analytic slot sizing | DONE | `604d5d83d`: `total_requested` counter (`nc_engine.cu:448,624`), slots from total VRAM − requested − reserve − 768 MiB allowance, capped by live free (`:4547-4559`); slot count deterministic across restarts (110 = 110, was 95–119). A step-0 gap log was added afterwards (`:4560-4572`, prints requested vs in-use gap every load) — see Q1-A. |
| Q1-D weighted slots | DONE, measured NEGATIVE, default-off | `b1622cbae`: live A/B hit% 71.1 vs 75.2 uniform, tg down; opt-in `STRATA_SM89_WEIGHTED_SLOTS=1` (`nc_engine.cu:4591-4598`). Do not re-try without a profile fitted to the serving workload. |
| (h) split-count retune | DONE | `604d5d83d`: T=1 splits 32→128, scratch floor 64→256 slots (`nc_kernels.cu:3035`, `nc_engine.cu:4020`). Mechanism re-confirmed below (§9). |
| (e) sampling cap 1024→4096 | DONE | `b1622cbae`: `MAX_CAND = 4096` (`nc_engine.cu:5357`). The full-device remainder is item (e2) below. |
| (d) cheap group sort | DONE | `604d5d83d`: stable sort of expert groups by descending bucket size in the host planner (`nc_engine.cu:3057-3070`). Persistent rewrite remains un-done and un-profiled. |

## Executive summary

| # | Item | Expected gain, sm_89 single GPU batch=1 (estimate) | Effort / risk | Verdict |
|---|---|---|---|---|
| Q1-A | Static bump arena over one `cudaMalloc` | Recover the recoverable part of the step-0 gap (context + VMM + other processes are **not** recoverable); planning range retained from prior doc 0.3–1.0 GiB ⇒ **+3 to +11 slots/layer**, now directly bounded by the logged gap | Medium (3–5 d) / low–medium | **GO**, gated on reading the existing gap log |
| Q1-B | VMM arena for all static memory | Same recovery as Q1-A plus contiguity immunity; allowance can shrink toward context-only | Medium-high (1–2 wk) / medium | **GO (phase 2)**, after Q1-A; upstream precedent strengthened (llama.cpp VMM pool) |
| (c2) | FP8 indexer shortlist top-4096 + BF16 rescore → top-2048 | Decode indexer traffic −48%: ~0.28 ms/token (~2%) at 262k ctx, ~0 at 32k; prefill scorer maybe 1.3–1.7×; idx-cache VRAM −279 MiB at 262k (≈ +3 slots/layer equiv.) | Medium (~1 wk + gate bench) / medium (KL gate may fail; session format) | **CONDITIONAL GO** only if ≥128k decode is a target; direct (c) is **NO-GO** |
| (e2) | Full device sampling beyond the 4096 cap | <0.5% typical; removes the 1 MiB D2H + host scan/sort (~0.2–0.5 ms) only when >4096 candidates pass the filter (flat/high-temp) | Low–medium (2–3 d for overflow escalation) / low | **GO** for the overflow-escalation variant; defer a full rejection-sampling port |
| (b) | Deterministic grouped W2 | ~0% perf (likely −0–2%); buys bit-reproducibility | Medium (3–5 d per kernel family) / medium | **NO-GO as a perf item**; GO only if bit-reproducibility becomes a requirement |
| (a) | On-device counting-sort dispatch | ~0 at T=1; prefill maybe 2–8% (dispatch-only gain still unisolated in primary sources) | High / high | **NO-GO / defer** (unchanged) |
| (f) | ReplaySSM-style GDP caching | <1–2% at batch=1, T≤4 | High / high | **NO-GO** (unchanged; status updated — now merged upstream, verdict same) |
| (g) | Piecewise graphs via node updates | ~0 for GDP; 1–3% decode only if DSA segments get graphed (device-scalar pattern preferred) | Medium-high / medium-high | **NO-GO / defer** (unchanged; CUDA 13.5 conditional nodes checked, no change) |

---

## 1. Q1-A — single bump arena for static weights + scratch

**Prior-doc claim:** one `cudaMalloc`, 512 B-aligned bump offsets, recovers
most per-allocation rounding/contiguity loss; llama.cpp is the precedent.

**Verified.**

- The mechanism is exactly llama.cpp's production design. Its default
  single/multi-buffer planner pads every tensor to the backend alignment
  and flushes into a new buffer only when `max_size` would be exceeded —
  `ggml_backend_buft_alloc_buffer_n_plan` / `..._n_default`
  (https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-backend.cpp),
  then carves tensors sequentially with a tensor allocator
  (`ggml_tallocr_alloc`, `GGML_PAD(size, alignment)` per tensor;
  https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-alloc.c).
  The CUDA backend reports alignment 128 B and allocates each buffer with
  one `cudaMalloc` (`ggml_backend_cuda_buffer_type_get_alignment` returns
  128; `ggml_backend_cuda_buffer_type_alloc_buffer`:
  https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu).
- Alignment headroom is larger than llama.cpp's 128 B: NVIDIA's Best
  Practices Guide guarantees *"Memory allocated through the CUDA Runtime
  API, such as via `cudaMalloc()`, is guaranteed to be aligned to at
  least 256 bytes"*
  (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/). A 512 B
  arena stride therefore preserves at least the `cudaMalloc` guarantee
  for every carved tensor, including 16 B vector loads. The prior doc's
  "keep ≥256 B" constraint is confirmed sufficient, 512 B is safe margin.
- Local fit unchanged: all static tensors are load-once and freed only in
  `free_all`; the GDP SSM arena (`carve_gdp_ssm`) is the in-codebase
  bump precedent. The counter needed to size the arena already exists
  (`total_requested`, `nc_engine.cu:624`) and the step-0 gap is already
  logged every load (`nc_engine.cu:4560-4572`).

**Refined/refuted nuance.** The prior doc's 0.8–1.5 GiB observation is
now attributable locally before any code is written: the logged
`gap = in_use − requested` mixes four terms — CUDA context, VMM-mapped
KV (elastic mode), `cudaMalloc` rounding/fragmentation (the only term
Q1-A recovers), and other processes. The 768 MiB analytic allowance
(`nc_engine.cu:4552`) currently has to cover the sum; if the logged gap
is well under 768 MiB on a quiet desktop, the allowance itself is
stranding slots today regardless of arena. Read one load log first:
recoverable ≈ gap − context/VMM/other, and the arena win is bounded by
that, not by the prior doc's planning range. NVIDIA still publishes no
`cudaMalloc` segment/rounding size (checked CUDA 13.5 docs), so this
local measurement remains the only sizing evidence — it now exists.

- **Effort:** medium, ~3–5 days including alignment audit and fallback.
- **Risk:** low–medium. Load-time accounting only; no numerics change
  (identical bytes). Risks: a tensor freed mid-run (grep shows none
  outside `free_all`/rollbacks), arena undersized by a wrong precomputed
  total (mitigate: hard cap + per-tensor `cudaMalloc` fallback, as llama.cpp
  flushes at `max_size`), alignment regressions (512 B stride avoids).
- **Expected gain (sm_89, batch=1):** +slots/layer per the gap
  attribution above; prior planning range +3 to +11 slots/layer stands
  until the log is read. KL risk: none.
- **Verdict: GO** — first, but only after the one-line log read sizes it.

## 2. Q1-B — extend VMM (`NcVmmRange`) to all static memory

**Prior-doc claim:** same recovery as Q1-A plus physical-contiguity
immunity; cost concern was "per-chunk `cuMemCreate` at load (~10⁴ creates
for 20 GiB at 2 MiB — mitigate with one large handle mapped at offsets)".

**Verified with one material correction.**

- CUDA Programming Guide v13.5 §4.18 confirms the benefit list verbatim:
  *"allocation and mapping of non-contiguous physical memory chunks to
  contiguous virtual address spaces. This helps reduce GPU memory
  fragmentation and improve memory utilization, especially for large
  workloads"* and the explicit LLM KV-cache example (*"dynamically
  managing key-value caches in large language models"*)
  (https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html).
  Workflow requirements in the guide and Driver API are as the prior doc
  stated: `cuMemCreate` size must be a granularity multiple from
  `cuMemGetAllocationGranularity`; `cuMemMap` requires ptr/size/offset
  to be granularity multiples; mapping alone is not accessible until
  `cuMemSetAccess`; release order is unmap → release → address-free;
  `cuMemUnmap` must unmap the entire contiguous mapped range
  (https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html).
  The existing `NcVmmRange` (`nc_elastic.hpp:153-289`, 2 MiB chunks)
  already complies.
- **New primary development that removes the prior doc's main cost
  concern:** upstream llama.cpp now ships a CUDA VMM pool
  (`ggml_cuda_pool_vmm`, `#if defined(GGML_USE_VMM)` in ggml-cuda.cu,
  https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu).
  It reserves up to 32 GiB of VA (halving on OOM), then grows by issuing
  **one `cuMemCreate` per growth increment** — the shortfall rounded up
  to the VMM granularity — maps it at the pool tail, releases the handle,
  and sets access. Allocation inside the pool is a 128 B-rounded bump;
  free is LIFO-only (asserted). This is the "one large handle mapped at
  offsets" mitigation the prior doc speculated about, in production.
  Adopting this growth pattern (instead of `NcVmmRange`'s per-2 MiB
  creates) makes Q1-B's load cost a non-issue at 20 GiB scale.
- Caveats the prior doc underweighted:
  - **Peer access is not automatic.** llama.cpp's VMM pool calls
    `cuMemSetAccess` explicitly per peer device (comment: *"Unlike
    `cudaMalloc` buffers, VMM allocations do not become
    peer-accessible from that alone"*; same file). NemoChonk's peer tier
    (`PeerCtx`) reads expert weights across GPUs, so a VMM static arena
    must grant peer access explicitly or keep peer-read tensors out of
    the arena. Single-GPU batch=1 is unaffected.
  - **HIP:** `nc_elastic.hpp:7-42` returns unsupported cleanly; a VMM
    arena needs the `cudaMalloc` arena (Q1-A) as the portable fallback.
    llama.cpp carries HIP VMM variants, but that is new porting work here.
  - New in CUDA 13.5 and checked, **not applicable** to sm_89
    single-GPU: fabric handles/IMEX, multicast objects, locality
    domains, compressible memory (§4.18.1/4.18.5 of the VMM page above).
    They target multi-node NVLink systems; an RTX 4090 over PCIe gains
    nothing from them.
- Stream-ordered pools (`cudaMallocAsync`) remain a non-fix, as the
  prior doc concluded: the Programming Guide (§4.3) scopes pools to
  *"scenarios with frequent memory allocation operations"* and reuse
  after free, the opposite of load-once weights
  (https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html).

- **Effort:** medium-high, ~1–2 weeks (growth-handle rework of
  `NcVmmRange`, integrating scratch/weights/DSA caches, peer-access
  grants, HIP fallback retained).
- **Risk:** medium. Load-time mapping/access bugs present as faults, not
  wrong numbers, so they fail loudly; the elastic path already exercises
  VMM in this codebase.
- **Expected gain (sm_89, batch=1):** equals Q1-A's recovery plus
  immunity to physical contiguity, and lets the 768 MiB allowance shrink
  toward context-only because mapped bytes become exactly accounted.
  KL risk: none (same bytes, contiguous VA).
- **Verdict: GO as phase 2, after Q1-A.** If the Q1-A gap log shows the
  loss is rounding (not contiguity), Q1-A alone captures it and Q1-B is
  optional unification with the elastic pool. Do not skip Q1-A to do
  Q1-B directly: the HIP fallback still needs the `cudaMalloc` arena.

## 3. (c2) FP8 DSA indexer shortlist + BF16 rescore

Prior-doc claim set: (c) direct FP8 replacement cannot be certified
post-hoc; (c2) FP8 top-4096 shortlist rescored in BF16 to top-2048
retains most of the traffic win with negligible rescore cost.

**Verified; direct (c) refuted as shippable, (c2) strengthened.**

- The DeepSeek-V3.2 paper (arXiv:2512.02556, §2.1) defines the lightning
  indexer score `I = Σ_j w_j·ReLU(q_j·k)` over few heads, states it
  *"can be implemented in FP8"*, and — critically — trains it as FP8:
  a dense warm-up stage KL-distills the indexer from full attention
  (2.1B tokens), then a sparse stage trains indexer + main model jointly
  selecting top-2048 (943.7B tokens), all under the FP8 scorer
  (https://arxiv.org/html/2512.02556v1). This confirms the prior doc's
  central objection: published FP8 indexers are trained, not post-hoc
  casts, so no primary source bounds post-hoc FP8 recall for this
  checkpoint. Direct (c) remains **NO-GO**.
- DeepGEMM (fetched `main` README + `csrc/apis/attention.hpp`,
  https://github.com/deepseek-ai/DeepGEMM) confirms the production
  kernel shape — `fp8_fp4_mqa_logits` computes exactly
  Σ_heads `relu(q·k_j)·w` from `(data, scale)` tuples with fp32
  accumulation and per-token KV scales — and adds two facts the prior
  doc did not have:
  - Requirements are now stated plainly: **SM90 or SM100 only**. The SM90
    path is FP8-only (`sm90_fp8_mqa_logits`, per-token float KV scales);
    FP4 data is SM100-only. Nothing in DeepGEMM runs on sm_89; it remains
    a reference formula, not a library to link.
  - **New:** a block-sparse indexer (`fp8_fp4_sparse_mqa_logits` /
    paged variant) scores only candidate KV blocks — but it is
    hard-gated to SM100 (`arch_major == 10` assert in `attention.hpp`,
    `launch_sm100_sparse_mqa_logits*`), with `sparse_block_kv` ∈ {8,16}
    and ≤4096 blocks. Block-granular selection is also *lossier* than
    (c2)'s token-granular exact rescore. vLLM mirrors this stack
    (block scoring → candidate blocks → sparse MQA logits in
    `vllm/model_executor/kernels/attention/dsa/candidate_blocks.py`,
    https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/attention/dsa/candidate_blocks.py).
    Neither helps sm_89; they confirm two-stage selection is the
    production direction, at block granularity on newer silicon.
- vLLM's production DeepSeek-V3.2 indexer uses an *"fp8 naive cache,
  where we store value in fp8 and scale in fp32"*
  (`vllm/model_executor/models/deepseek_v2.py:722-723`,
  https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/deepseek_v2.py),
  i.e. exactly (c2)'s proposed layout (128 B/token data + 4 B/token
  scale vs 256 B BF16). For this engine the arithmetic checks out:
  8 DSA layers + MTP at 262k ctx read 512 MiB/token in BF16 today;
  FP8+scale reads ~264 MiB/token, saving ~0.28 ms/token at ~1 TB/s
  effective (~2% of a 12–15 ms decode step), ~0 at 32k. Idx-cache VRAM
  falls 9 × 32 MiB ≈ 288 MiB less scales ≈ **279 MiB (≈3 slots/layer)**.
- Local fit unchanged (`nc_kernels.cu:2140-2155` BF16 append,
  `:2160` vec scorer, `:2224` WMMA-TC scorer; `mma_fp8_m16n8k32`
  already in `nc_sm89_ada.cuh`). One cost the prior doc missed:
  session SAVE/RESTORE copies `idx_k_cache` as BF16 rows
  (`nc_engine.cu:5011,5018,5183,5190`), so an FP8 cache changes the
  checkpoint format and needs a version/conversion decision.

- **Effort:** medium, ~1 week including the gate below.
- **Risk:** medium. The BF16 rescore makes error require a true
  top-2048 token to rank below 4096 under FP8 — measurable as
  recall@4096, but the measurement is the gate: ship only if
  recall@4096 ≈ 1.0 on representative traces **and** paired KL < 0.008
  holds. No primary source substitutes for this for this checkpoint.
- **Expected gain (sm_89, batch=1):** ~2% decode at 262k, ~0 at ≤32k;
  prefill scorer gain (prior estimate 1.3–1.7×) remains an estimate —
  DeepGEMM publishes no sm_89 numbers and none were found.
- **Verdict: CONDITIONAL GO** — only if ≥128k decode is a target
  workload, and only in the (c2) two-stage form. Direct (c): NO-GO.

## 4. (e2) Full device sampling beyond the 4096 candidate cap

Prior-doc claim: raise the cap (done, 1024→4096), then on overflow do a
device top-k / second filter pass — never the 1 MiB fallback; full
device top-p is cheap but semantics must match `nc_sampling.hpp`.

**Verified; two production mechanisms now documented precisely.**

- vLLM's current sampler (`vllm/v1/sample/ops/topk_topp_sampler.py`,
  https://github.com/vllm-project/vllm/blob/main/vllm/v1/sample/ops/topk_topp_sampler.py)
  has three device paths: a Triton `apply_top_k_top_p` filter, CPU
  kernels, and FlashInfer sampling. Its `flashinfer_sample` docstring
  states the key mechanism: *"this function is faster because it avoids
  sorting the logits tensor via rejection sampling"*, calling
  `top_k_top_p_sampling_from_logits(..., deterministic=True)`.
- FlashInfer's `sampling.cuh`
  (https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/sampling.cuh)
  contains single-CTA TopK / TopP / TopKTopP kernels over the full row
  (no candidate cap) **plus a new split-row rejection-sampling variant
  using thread-block clusters**. The cluster variant is explicitly
  SM90-only: `GetSplitRowSamplingClusterSize` returns 0 unless
  `major == 9` (*"other architectures keep the single-CTA kernels until
  they are measured"*), and its header notes the rounds/Philox draws/
  pivots match the single-CTA kernels with only summation order
  differing. On sm_89 the available FlashInfer design is therefore the
  single-CTA rejection kernel — portable in principle, but a real port
  (renorm/mask passes + Philox rejection loop), not a library call here.
- FlashInfer's renorm path (`csrc/renorm.cu`,
  https://github.com/flashinfer-ai/flashinfer/blob/main/csrc/renorm.cu)
  is the closer fit for this engine: radix-based top-k mask/renorm and
  AIR top-p renorm operate on the full probability row on device, after
  which the existing device Gumbel-max (`nc_sample_gumbel_f32`) draws
  the token. No sort, no candidate buffer, no cap.
- **Semantics warning (new, load-bearing):** FlashInfer exposes
  `filter_apply_order="joint"` vs sequential filtering, and its renorm
  code warns joint filtering is only for *"when joint filtering
  semantics are acceptable"*. NemoChonk's host path order is specific —
  min_p filter in log space → sort → top_k → softmax → min_p applied
  *again* on probabilities → top_p prefix (`nc_engine.cu:5357-5428`,
  note the second min_p at `:5401-5407`). Any device replacement must
  replicate that order deliberately (sequential), or change it knowingly
  with a distribution-equivalence test. Sampled-token identity vs the
  host path will change for a given seed (already true of the Gumbel
  path); distribution equivalence is the testable contract.

- **Effort:** low–medium (~2–3 d) for the bounded fix: on `cnt > 4096`,
  escalate the device filter threshold (second pass at the 4096th
  candidate value / larger cap) instead of the 1 MiB D2H — preserves
  current semantics exactly. A full renorm+rejection port is ~1 wk.
- **Risk:** low for the bounded fix (identical semantics when count
  fits); medium for a port (filter-order equivalence).
- **Expected gain (sm_89, batch=1):** <0.5% typical; in the flat/high-
  temperature regime where >4096 candidates pass, removes a 262k-float
  D2H (~40 µs) plus host scan/sort (~0.2–0.5 ms, prior-doc estimate —
  no primary source publishes this host-path cost; it is local
  arithmetic at PCIe speeds). Greedy and pure-temperature paths are
  already fully on device and gain nothing.
- **Verdict: GO** for overflow escalation now. Defer the full
  rejection-sampling port until profiling shows sampling stalls; it is
  not needed to delete the fallback.

## 5. (b) Deterministic grouped W2 (no atomicAdd)

**Prior-doc claim:** FlashInfer's deterministic two-stage finalize is
the precedent (~1 extra kernel, f32 fixed-order combine); local batched
decode is already deterministic opt-in, grouped paths still atomicAdd;
perf neutral-to-negative; KL passes by construction.

**Verified verbatim against current upstream.**

- FlashInfer's SM90 design doc (`docs/design_docs/cute_dsl_moe_sm90.md`,
  https://github.com/flashinfer-ai/flashinfer/blob/main/docs/design_docs/cute_dsl_moe_sm90.md),
  fetched at current `main`, §1/§4/§9: fused finalize *"accumulates in
  the output dtype … bulk-add order is tile-schedule dependent, so
  results are not bitwise reproducible"*; `use_fused_finalize=False`
  selects *"f32 fixed-order combine in `moe_unpermute` (one final
  rounding, bitwise-reproducible, ~1 extra kernel)"*. The prior doc's
  quotes are accurate and current. §3 also confirms the persistent-walk
  swizzle is *"a pure schedule reorder (bitwise-identical output)"* —
  relevant to (d), not to (b).
- CUTLASS's grouped-scheduler doc was re-fetched
  (https://docs.nvidia.com/cutlass/latest/media/docs/cpp/grouped_scheduler.html):
  it is silent on determinism, as the prior doc reported. DeepGEMM
  exposes a generic `use_deterministic_algorithms` toggle
  (https://github.com/deepseek-ai/DeepGEMM/blob/main/README.md), but it
  governs cuBLASLt-vs-JIT GEMM selection, not grouped-MoE finalize —
  checked, not a usable precedent for grouped W2.
- Local state re-confirmed: batched decode has the deterministic
  partials path (`STRATA_SM89_DETERMINISTIC`, `nc_engine.cu:157`;
  `d_moe_partials` scratch `:502,4044`), while grouped W2 still ends in
  `atomicAdd(&latent_accum[...], s * wt)` (`nc_kernels.cu:3615` in
  `k_mxfp4_w2_accum_grouped`, plus the FP8/k-quant grouped variants).

- **Effort:** medium (~3–5 d per grouped kernel family: write per-route
  partials `[route][row]`, fixed-order reduce over K=10 routes/token;
  scratch at Tmax=4096 is 40960 × 768 × 4 B = 126 MiB, allocated only in
  deterministic mode).
- **Risk:** medium (3+ kernel variants + reduce plumbing). Numerics:
  fixed-order fp32 sum of the same terms — reassociation only,
  ~1e-6 relative; **cannot fail a KL<0.008 gate by construction**, and
  removes run-to-run variance. Full bit-reproducibility additionally
  requires deterministic slot placement/promotion (prior-doc caveat
  stands).
- **Expected gain (sm_89, batch=1):** ~0% decode (T≤4 partials traffic
  is trivial); slightly negative at prefill (extra 126 MiB
  write+read per MoE layer-chunk). This is a reproducibility feature.
- **Verdict: NO-GO as a performance item.** Implement only if
  bit-reproducible output becomes a stated requirement (audit/regression
  gating), extending the existing opt-in deterministic mode.

## 6. (a) On-device counting-sort MoE dispatch — deferred, unchanged

- Mechanism re-confirmed in current upstream: FlashInfer `moe_sort`
  emits device-side index maps and a device-side
  `num_non_exiting_tiles` count, grid sized for the maximum tile count,
  tiles exiting on device (design doc §2, URL in §5; implementation
  `flashinfer/fused_moe/cute_dsl/moe_utils.py`,
  https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/fused_moe/cute_dsl/moe_utils.py).
  vLLM's `moe_align_block_size` remains a device counting/prefix/scatter
  op (https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/moe_align_block_size.py).
- **No isolated dispatch-only gain found in any primary source** —
  unchanged. FlashInfer's §8 table (H200, fetched in §5) is whole-backend
  vs CUTLASS (geo-mean 1.19×, cells 0.90–2.34×) including GEMM1/GEMM2/
  finalize. The §8 numbers do not bound what `moe_sort` contributes.
- One refinement from CUTLASS's grouped-scheduler doc (URL in §5): its
  `kHostPrecompute` mode precomputes per-block schedules on the host and
  copies them to device — which is structurally what NemoChonk's planner
  already does after the router sync. Device counting-sort removes
  planner CPU time *after* that sync, not the sync itself; at T=1 the
  planner touches K=10 routes/layer and there is nothing to save.
  The tiering/promotion work (VRAM/peer/CPU buckets, LRU, packet rings)
  remains host-owned under any variant.
- **Effort** high / **risk** high (promotion races vs a mirrored device
  `expert_to_slot` table). **Gain (sm_89, batch=1):** ~0 decode; prefill
  2–8% remains an unverified upper-bound estimate. KL: none by
  construction (same experts; W2 atomic order already varies).
- **Verdict: NO-GO / defer.** Revisit only with an instrumented
  planner-idle-time measurement at target prefill T.

## 7. (f) ReplaySSM for GDP verify — deferred; upstream status corrected

**Status correction vs prior doc:** the prior doc treated ReplaySSM as
blog + vLLM RFCs (#47572 superseded by #49232). It is now **merged in
vLLM `main`**: `vllm/model_executor/layers/mamba/ops/gdn_replayssm.py`
(GDN verify kernel: checkpoint `h0` + solved delta-update ring
`(d, k, G)`, T≤8, forward substitution on the T×T system),
`vllm/v1/worker/replayssm_utils.py` (per-request ring trackers/planners),
`replayssm_config.py` (launch tiers), gated by
`use_flashinfer_replayssm`
(https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/ops/gdn_replayssm.py).
The vLLM GDN code credits TensorRT-LLM's `cached_replay.py` for the
verify math — independent production adoption. **The verdict does not
change**, for the reasons below; the correction matters only so nobody
re-litigates "unproven upstream" grounds.

- Published regime (Tri Dao's post, fetched in full:
  https://tridao.me/blog/2026/replayssm/): vLLM + CUDA graphs, batch
  swept to 512 (kernel figures at batch 256), H100/B300, buffer 8
  (Mamba-2) / 16 (GDN) optimal; standard decode up to 1.48× e2e (1.43×
  large MoE), speculative 1.87–1.96× vs standard, 3.0–3.3× max
  concurrency under fixed HBM. The post states GDN *"takes the
  state-and-output route"* because the delta update reads `S·k` — the
  merged vLLM kernel embodies exactly that (it caches the *solved*
  delta update `d` per token and replays `h_n = exp(G)·h0 + Σ exp(·)·k_j d_jᵀ`).
- GDP here is a 3-Householder gated delta product
  (`nc_kernels.cu:1386,1701` comments; three sequential sub-steps per
  token), not a single GDN delta solve. A ReplaySSM port must re-derive
  the solved-update caching for three coupled sub-steps; vLLM's kernel
  does not transfer mechanically. The bit-exact variant (replay with
  identical op order) remains the only acceptable form; output-only
  reformulations change fp32 rounding.
- Applicability arithmetic at batch=1, T≤4 is unchanged: state is
  24 MiB over 32 GDP layers, already in the L2-persisting arena,
  snapshot+rollback ≈ 100–150 MB near-L2 traffic (~0.15 ms). None of
  the published gain conditions (batch-256 HBM-bound serving,
  per-draft snapshots multiplying traffic) hold in this
  single-sequence engine.
- **Effort** high / **risk** high (ring + flush policy + conv-state
  interaction + graph recapture keys). **Gain (sm_89, batch=1):**
  <1–2%.
- **Verdict: NO-GO.** Revisit only if a batched serving mode is added.

## 8. (g) Piecewise CUDA graphs / node updates — deferred, unchanged

- CUDA Programming Guide v13.5 §4.2.3 (fetched:
  https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
  confirms the prior doc exactly: individual node update
  (`cudaGraphExecKernelNodeSetParams` et al.) *"eliminates the overhead
  of instantiation … skips the topology checks and comparisons for
  unchanged nodes, so it can be more efficient"* than whole-graph
  update when few nodes change; updates take effect next launch.
  **Still no primary source quantifying per-node update cost in µs** —
  the docs claim relative efficiency vs re-instantiation only.
- **New in v13.5, checked:** conditional graph nodes (§4.2.4: IF /
  WHILE / SWITCH with device-evaluated `cudaGraphConditionalHandle`)
  and per-node enable/disable (§4.2.3.3). These could in principle
  encode DSA bucket selection on device, but no primary source shows
  them beating the simpler pattern the prior doc recommended
  (device-scalar `pos_start`/T, fixed max grids with in-kernel early
  exit, one static graph per block — the pattern FlashInfer `moe_sort`
  and vLLM both use, §6). Conditional nodes add capture complexity and
  their body graphs restrict node types (§4.2.4.2); cuBLAS calls in the
  DSA segment remain the practical blocker either way.
- Local arithmetic unchanged: GDP M=1..4 already has keyed graphs (no
  update problem to solve); DSA graphing would save ~2–5 µs launch
  overhead per kernel (estimate) against 15–25 node updates/layer/token
  under the node-update route.
- **Effort** medium-high / **risk** medium-high. **Gain (sm_89,
  batch=1):** ~0 GDP; 1–3% decode *if* DSA graphing lands via the
  device-scalar pattern. KL: none (identical kernels).
- **Verdict: NO-GO / defer** until DSA launch overhead is profiled;
  prefer device-scalar static graphs over both node updates and
  conditional nodes when it is done.

## 9. (h) Split-KV — closed; mechanism re-confirmed for the record

The retune is done (§0). For completeness: the Flash-Decoding primary
post (https://pytorch.org/blog/flash-decoding/) confirms the mechanism
and regime — split KV across blocks, per-split log-sum-exp, rescale
reduce; *"almost constant run-time as sequence length scales to 64k"*
at batch=1 on A100 (~60 µs vs FlashAttention-2's 2300 µs at seqlen
65536). In default DSA mode the attended length is capped at topk=2048
(2 MiB KV/layer), so the retune's value is SM-fill at T=1, not the 64k
cliff; the long-context cost is the indexer scan (§3), not attention.
No further (h) work is proposed. (All Flash-Decoding numbers are
A100/non-DSA shapes; treat transfers as estimates, as before.)

---

## 10. What I could NOT verify from primary sources (updated)

- **`cudaMalloc` rounding/fragmentation magnitude** on this driver —
  still unpublished by NVIDIA. Now measurable locally without new code:
  the step-0 gap log (`nc_engine.cu:4567-4571`) prints it every load,
  minus context/VMM/other-process terms. Q1-A's gain is bounded by that
  attribution, which only a load log on the target desktop can supply.
- **Isolated `moe_sort` dispatch gain** — still unpublished (FlashInfer
  §8 and vLLM publish whole-backend numbers only). (a) stays defer-by-
  default until planner idle time is instrumented locally.
- **`cudaGraphExecKernelNodeSetParams` per-node µs cost** — still
  unpublished in CUDA 13.5 docs (relative claims only). Conditional
  nodes likewise publish no overhead numbers.
- **Post-hoc FP8 indexer recall/KL for this checkpoint** — no primary
  result exists; DeepSeek/DeepGEMM/vLLM FP8 indexers are all for
  FP8-trained checkpoints. (c2)'s gate (recall@4096 + paired KL on
  local traces) is the verification path; my traffic arithmetic
  (−48%, ~0.28 ms/token at 262k) is derived, not measured.
- **Host sampling-path cost** in the >4096-candidate regime — the
  0.2–0.5 ms figure is local arithmetic (1 MiB D2H + 262k-float host
  scan/sort), not a primary-source measurement.
- **ReplaySSM for a 3-Householder product** — vLLM's merged kernel
  covers Mamba-2 (output-only) and GDN (single solved delta update);
  no primary source covers GDP's three sub-steps. The no-go verdict
  rests on batch=1/T≤4 traffic arithmetic, per the post's own regime.
- **All H100/H200/B300/A100/GA100 numbers** (FlashInfer §8, CUTLASS
  sorting example, Flash-Decoding, ReplaySSM) are transfers to sm_89 by
  mechanism + local arithmetic, labelled estimates throughout.
- MoE-CORE (weighted slots, arXiv:2610.01950) is cited here only via
  the closed Q1-D row: the local A/B measurement (hit% 71.1 vs 75.2,
  commit `b1622cbae`) supersedes any literature transfer for this model.

## 11. Recommended order from here

1. **Read the step-0 gap log** (one load, no code) → sizes Q1-A exactly
   and shows whether the 768 MiB allowance is stranding slots today.
2. **Q1-A bump arena** (512 B stride, `max_size` flush + fallback),
   reusing the `total_requested` accounting.
3. **(e2) sampling overflow escalation** (2–3 d, semantics-identical).
4. **(c2) FP8 shortlist + BF16 rescore** only if ≥128k decode is a
   target; gate on recall@4096 + paired KL; decide the session-format
   question first.
5. **Q1-B VMM arena** (llama.cpp growth-handle pattern) if contiguity
   binds or elastic unification is wanted; keep Q1-A as HIP fallback;
   grant peer access explicitly.
6. **(b) only on a reproducibility requirement.** (a), (f), (g) remain
   deferred pending local profile evidence (planner idle time, DSA
   launch overhead, batch-mode plans respectively).
