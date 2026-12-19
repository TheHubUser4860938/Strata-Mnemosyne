# NemoChonk sm_89 (RTX 4090): VRAM fragmentation, expert-slot sharing, and kernel optimisation backlog

Date: 2026-12-18. Branch: `nemochonk-nano-95b-ADA` (HEAD `c535c71c7`).
Scope: research only, no code changed. Engine files audited:
`engine/src/nemochonk/nc_engine.cu` (5863 lines), `nc_kernels.cu` (5370),
`nc_kernels.cuh` (386), `nc_elastic.hpp` (292), `nc_sm89_ada.cuh` (181),
`nc_config.hpp`, `nc_sampling.hpp`.

Method: every external claim below is traced to a primary source — NVIDIA
CUDA documentation, upstream source in FlashInfer / vLLM / llama.cpp /
CUTLASS / DeepGEMM / TileLang / Dao-AILab, or a first-party paper (DeepSeek
V3.2, MoE-CORE, ReplaySSM). Remote line numbers are from `main` as fetched
2026-12-18 and will drift. Local line numbers are from the branch above.
Claims I could **not** verify from primary sources are listed explicitly in
§4; do not treat the corresponding estimates as measured.

Local model arithmetic used throughout (from `nc_config.hpp` defaults):
H=3072, vocab=262144, E=512 experts/layer, K=10/layer/token, latent L=768,
intermediate I=4096, 28 MoE layers + 1 MTP MoE layer, 32 GDP layers, 8 DSA
layers (+1 MTP DSA cache), dsa_topk=2048, indexer 4 heads × 128 dims,
head_dim=256, n_kv_heads=1.

One MXFP4 expert slot is 3.1875 MiB
(W1 packed I·L/2 = 1.5 MiB + scales + W2 packed 1.5 MiB + scales; slot layout
`ExpertBytes::total()` at `nc_engine.cu:80-88`). One extra slot in **every**
one of the 29 MoE layers therefore costs 29 × 3.1875 = **92.4 MiB**, and
**1 GiB ≈ 11 slots/layer**. The observed ±5 slot/layer run-to-run swing is a
±462 MiB swing in measured free VRAM.

## Executive summary

| # | Candidate | Expected gain on RTX 4090, single GPU (estimate, see §) | Effort / risk in this codebase | KL<0.008 risk |
|---|---|---|---|---|
| Q1-A | Single bump arena for static weights+scratch (one `cudaMalloc`, 512 B-aligned offsets) | Recover most of the observed 0.8–1.5 GiB waste → **+9 to +16 slots/layer** if the observation is rounding/contiguity loss as hypothesised; must be measured first (§1.2) | Medium / low. All tensors are load-once, never freed until `free_all` | None (identical bytes) |
| Q1-B | Extend the existing VMM elastic arena to all static memory (`NcVmmRange`) | Same recovery as Q1-A plus immunity to physical contiguity; deterministic sizing | Medium-high / medium (2 MiB chunk creation count at load) | None |
| Q1-C | Analytic (offset-based) slot sizing instead of late `cudaMemGetInfo` | Removes ±5 slot/layer jitter; no GiB by itself | Low / low | None |
| Q1-D | Weighted (non-uniform) slots/layer from `nemochonk.eprof`, MTP floored at uniform | Same bytes, higher hit rate; magnitude unmeasured for this model (DeepSeek-V4-Flash Ascend precedent in MoE-CORE) | Low plumbing (per-layer slot arg already exists) / low | None (exact experts still executed) |
| (a) | On-device counting-sort MoE dispatch | Prefill maybe 2–8% (low confidence, dispatch-only gain never isolated in primary sources); ~0 at T=1 | High / high (host tiers: VRAM/CPU/peer/promotion) | Pass by construction (same experts, atomic order already nondeterministic) |
| (b) | Deterministic grouped W2 (partials + fixed-order reduce) | ~0% perf (likely −0–2%); buys bit-reproducibility | Medium / medium (3 grouped kernels + reduce + ≤126 MB scratch at Tmax=4096) | Pass; reduces run-to-run variance |
| (c) | FP8 `mma.sync` DSA indexer, direct replacement | Indexer traffic halves: ~0.28 ms/token saved at 262k ctx (~2% decode), ~1.3–1.7× scorer at prefill; also −288 MiB idx-cache VRAM at 262k | Medium / medium | **Cannot pass by construction** — lossy vs a BF16-trained indexer; gate on top-k overlap + paired KL |
| (c2) | FP8 indexer shortlist (top-4096) + BF16 exact rescore → top-2048 | Retains most of (c); rescore traffic is ~1 MiB/layer (negligible) | Medium / medium | Low, but still measured, not by-construction |
| (d) | Persistent / sorted grouped MoE prefill | Grouped GEMM maybe 5–12% at mid T (256–1024), <5% at T=4096; cheap version = sort groups by count desc | High (persistent) / high; low for sort-only | Pass (schedule reorder only) |
| (e) | Fully fused top-k/top-p sampling | <0.5% typical; up to ~1–4% when the 1 MiB-logits fallback fires | Low-medium / low | Logits unchanged; distribution equivalence must be tested (fp32 vs host fp64 cumsum changes sampled stream, not distribution materially) |
| (f) | ReplaySSM-style input caching for GDP verify | **<1–2% here** — published gains are batch-256/HBM-bound; this engine is batch-1, state is 24 MiB and L2-windowed | High / high | Replay-identical variant is bit-exact; output-only reformulation is not — avoid |
| (g) | `cudaGraphExecKernelNodeSetParams` piecewise graphs | ~0 for GDP (already keyed by chunk); 1–3% decode *if* DSA segments are graphed (device-scalar pattern preferred over node updates) | Medium-high / medium-high | None (same kernels) |
| (h) | Split-KV tuning for DSA attention | Already split-KV (32 splits). Tuning 32→128 blocks: <1% e2e in sparse mode (top-2048 caps KV reads at 2 MiB/layer); 5–15% of attention time only in full-attention fallback at ≥256k | Trivial (heuristic + one scratch allocation) / low | Pass (exact online-softmax rescaling in fp32) |

Top recommendations (detail in §1–§3):

1. **Measure, then arena-allocate (Q1-A/B/C).** The engine already tracks
   per-block `cudaMemGetInfo` deltas (`nc_engine.cu:4205-4208`); compare
   against analytic requested bytes to size the rounding loss before
   committing. Then put all load-once tensors in one bump arena — the GDP
   SSM arena (`carve_gdp_ssm`, `nc_engine.cu:1017-1045`) is an in-codebase
   precedent. Size expert slots analytically from known offsets.
2. **Weighted slots from the existing eprof (Q1-D)** — per-layer slot counts
   are already plumbed (`load_moe_experts_placed(..., slots_per_layer, ...)`
   at `nc_engine.cu:4576-4578`; elastic path already stores
   `elastic_moe_max_slots` per layer at `:4553`). Only the sizing loop at
   `:4540-4546` needs to change. Floor MTP at uniform (it currently gets no
   profile: `mi=-1`, `:4528,4571`).
3. **(c2) two-stage FP8 indexer** if long-context decode matters — never
   direct (c) without an overlap/KL gate.
4. **(h) split-count tuning** is nearly free and exact; do it, but expect
   <1% in default sparse mode.
5. **(e) cap the sampling fallback** (raise candidate cap / device top-k) —
   small, safe, removes a 1 MiB D2H + host scan of 262k floats when it fires.
6. **Defer (a), (d-persistent), (f), (g)** — high effort/risk, gains either
   unisolated in the literature or inapplicable at batch=1/T≤4. For (d), do
   the cheap host-side group sort first and profile.
7. **(b) only if bit-reproducibility becomes a requirement** — it is a
   determinism feature, not a speedup (FlashInfer's own docs frame it so).

---

## 1. Question 1 — VRAM fragmentation and expert-slot sharing

### 1.1 What the code actually does

**Allocation primitive.** Every device tensor except the elastic pools goes
through `GpuCtx::dev_alloc` (`nc_engine.cu:613-624`): one `cudaMalloc` per
tensor, pointer pushed onto `allocs`, freed only in `free_all`
(`:626-680`, `cudaFree` loop at `:645`). `PeerCtx::dev_alloc` is identical
(`:746-757`). There are 142 static `.dev_alloc<` call sites in
`nc_engine.cu`; most execute inside loops over 40 blocks / 29 MoE layers /
9 DSA caches, so the dynamic allocation count at load is in the low
thousands (estimate from loop structure; no counter exists — adding one is
part of the measurement step in §1.5). No allocation is freed during load
except: the 16 MiB PCIe probe (`nc_engine.cu:4348,4375-4376`, freed before
expert sizing), failed-create rollbacks in the opportunistic BF16 cache
(`:4614-4615`), and a failed rollback-descriptor temp (`:5789-5796`, runtime,
not load).

**Scratch is allocated second, weights third, expert pools last.**
Scratch (~80 allocations: streams, GDP/DSA fused+split buffers, MoE
intermediates, task/group packets, act images) is allocated at
`:3964-4047`, sized from `Tmax`/`H`/`L`/`I` and `opts.max_ctx`
(`d_idx_scores` = 32×max_ctx floats at `:4002`). Block weights follow
(`:4092-4209`): every norm, wide-connection logit triple (3 floats = 12 B
per tensor at `:1667-1672`), conv weight, A_log/dt_bias (24 floats each),
linear weight and FP8 scale companion (`:1525,1553` — weights and scales
are *separate* allocations) is its own `cudaMalloc`. DSA caches in
non-elastic mode are three more large `cudaMalloc`s each
(`alloc_dsa_cache`, `:1089-1097`): at max_ctx=262144, BF16 KV, that is
320 MiB per DSA cache × 9 caches ≈ 2.9 GiB allocated before expert sizing.

**Expert pools.** Non-elastic: one `cudaMalloc` per MoE layer of
`vram_slots × eb.total()` (`:1832-1836`, GGUF twin `:2390-2394`).
Elastic (`--elastic`): one contiguous VMM range for *all* layers' pools on
the GPU (`:4547-4566`), built on `NcVmmRange`
(`nc_elastic.hpp:153-289`: `cuMemAddressReserve` `:179`, per-2 MiB-chunk
`cuMemCreate`/`cuMemMap`/`cuMemSetAccess` `:120-130,262-282`), and DSA KV
chunks can borrow tail expert chunks and return them
(`borrow_expert_chunk` `:963-971`, `shrink_kv_to_init` `:1154-1203`).
`carve_gdp_ssm` (`:1017-1045`) already bump-carves all GDP SSM state (×7
stride with history) from a single arena allocation for the L2 persisting
window (`apply_l2_persisting_window`, `:1049-1087`).

**Slot sizing.** Three `cudaMemGetInfo`-based computations feed it:
placement split (`:3792-3794`), `Tmax` auto-choice (`:3914-3947`), and the
pool sizing itself (`:4519-4546`):

```cpp
size_t free_b; cudaMemGetInfo(&free_b, &tot_b);              // :4519-4520
size_t avail_b = free_b > reserve_b ? free_b - reserve_b : 0; // :4531
for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();     // :4542-4543 (incl. MTP, :4528)
slots_per_layer = (int)(avail_b / sum_eb);                    // :4544
slots_per_layer = min(slots_per_layer, cfg_.num_experts);     // :4545
```

So `slots_per_layer` is uniform over the GPU's MoE layers *including* the
MTP layer when present, derived from total free bytes at that instant,
assuming one contiguous block of `slots × eb.total()` (≈97 MiB × slots …
per-layer pool is `slots × 3.19 MiB`) is allocatable in a single
`cudaMalloc`. After sizing, an opportunistic BF16 dense cache eats leftover
VRAM down to a 256 MiB rail (`:4596-4649`) — so some "unusable" remainder is
by design, and the rest is hidden by that cache's accounting.

### 1.2 Where the 0.8–1.5 GiB most plausibly goes (hypotheses, ranked)

I could not verify NVIDIA's internal `cudaMalloc` rounding/fragmentation
behaviour for this driver from primary documentation (§4). The following
are local-code mechanisms that *must* lose bytes, in the order I would
measure them:

1. **Per-allocation rounding.** ~10³ load-once allocations, hundreds of
   them tiny (12 B wide-conn logits ×~240, 96 B A_log/dt_bias ×~64,
   6 KiB BF16 norms ×~80, 6 KiB output logits, FP8 scale companions…).
   Any per-allocation segment/page rounding multiplies by count. This is
   the classic waste an arena eliminates; its size here is *measurable
   locally* (§1.5) but no primary source quantifies NVIDIA's segment size.
2. **Contiguity requirement for pool `cudaMalloc`s.** `cudaMemGetInfo`
   reports total free, not largest contiguous. Each per-layer pool needs
   one contiguous span of `slots×3.19 MiB` (110–510 MiB for 35–160 slots).
   Holes from the freed 16 MiB probe are too small to matter; holes from
   other processes/contexts (desktop, other CUDA clients) are not. VMM
   mapping (§1.3) removes this requirement entirely — physical chunks need
   not be contiguous.
3. **Measurement noise, not fragmentation.** `slots_per_layer` is computed
   from a *late* `cudaMemGetInfo` (`:4520`) after cuBLAS creation
   (`:3806`), a warmup SGEMM (`:4314-4326`), ~10³ allocations and possible
   lazy driver allocations. ±5 slots/layer = ±462 MiB of apparent free
   variance between identical runs. External-process variance at the late
   measurement point explains jitter better than internal fragmentation
   (nothing is freed interleaved with the big allocations). Analytic
   sizing from the *initial* free reading (`:3793`, already captured)
   removes most of this (Q1-C).
4. **Integer-division remainder.** `avail_b % sum_eb < 92.4 MiB` — bounded,
   small, and partly absorbed by the BF16 cache. Not the main term.
5. **Reserve.** `vram_reserve_gib` default 0.375 GiB is intentional
   (`nc_engine.hpp:32`), plus the BF16-cache 256 MiB rail.

### 1.3 Primary-source mechanisms

**CUDA VMM (driver API).** The CUDA Programming Guide (§4.18, Virtual
Memory Management, https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html)
states the workflow this codebase already uses in `--elastic` mode:
reserve a VA range (`cuMemAddressReserve`), create physical allocations
(`cuMemCreate`, size must be a granularity multiple from
`cuMemGetAllocationGranularity`), map (`cuMemMap`), set access
(`cuMemSetAccess` — mapping alone is *not* accessible), and release in
unmap→release→address-free order. It explicitly lists as a benefit:
*"allocation and mapping of non-contiguous physical memory chunks to
contiguous virtual address spaces. This helps reduce GPU memory
fragmentation and improve memory utilization, especially for large
workloads"* and *"reserve large virtual memory regions and map physical
memory on demand without costly memory copies or reallocations … such as
dynamically managing key-value caches in large language models."* The
driver-API reference (https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html)
adds that `cuMemUnmap` must unmap the entire contiguous mapped range.
Practical consequence for this engine: tensors may cross 2 MiB chunk
boundaries freely (VA is contiguous); waste is only the tail rounding of
each *range* (<2 MiB), not per tensor. Creation cost is per chunk in the
current `NcVmmRange` impl (one `cuMemCreate` per 2 MiB,
`nc_elastic.hpp:120-130`) — extending it to one large handle mapped at
offsets would cut ~10⁴ handle creations for a 20 GiB arena; the elastic
pool already pays per-chunk creation today (`nc_engine.cu:4557-4559`), so
load time there is the local benchmark.

**Stream-ordered allocator (`cudaMallocAsync` pools).** Programming Guide
§4.3 (https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html):
memory pools *"manage and reuse large blocks of memory for more efficient
allocation and deallocation … help reduce overhead and prevent
fragmentation, improving performance in scenarios with frequent memory
allocation operations"*; setting `cudaMemPoolAttrReleaseThreshold` to
`UINT64_MAX` prevents the driver shrinking the pool at synchronisations
(excess-footprint variance). This engine's allocations are load-once /
never-freed, the opposite of the frequent-alloc/free pattern pools are
for, so a pool is a drop-in stabiliser at best (it would still round
per allocation internally — unquantified in primary docs). TensorRT-LLM's
runtime `BufferManager` similarly allocates per-tensor `IBuffer`s via
`cudaMallocAsync` (`cpp/include/tensorrt_llm/runtime/bufferManager.h`,
`gpu()`/`pinnedPool()`), i.e. the large serving stacks do **not** use a
single weight arena either; they avoid the problem differently (§1.4).

**llama.cpp arena (the single-buffer precedent).** llama.cpp packs all
context tensors into one backend buffer by offsets:
`ggml_backend_alloc_ctx_tensors*` (`ggml/src/ggml-alloc.c:1236-1265`)
collects tensors and calls `ggml_backend_buft_alloc_buffer_n`, whose
default implementation (`ggml/src/ggml-backend.cpp:92-159`) plans
`GGML_PAD(size, alignment)` per tensor, flushes into a new buffer only if
`max_size` would be exceeded, does **one** `ggml_backend_buft_alloc_buffer`
(= one `cudaMalloc` for CUDA, `ggml/src/ggml-cuda/ggml-cuda.cu:1405-1424`,
alignment 128 B at `:1426-1430`), then carves tensors sequentially with a
*tensor allocator* (`ggml_tallocr_alloc`). Activation/graph tensors use
the same idea via a reusable graph allocator that reserves once and
re-plans only on shape change (`ggml_gallocr_alloc_graph`,
`ggml-alloc.c:1140-1211`). This is exactly Q1-A, with 128 B alignment and
multi-buffer split only at an explicit max-size cap.

### 1.4 How vLLM / TensorRT-LLM avoid the problem (honest answer)

Neither uses a single weight buffer as its main mechanism (verified in
their sources; the premise in the tasking is only partly right):

- **vLLM** allocates weights as individual PyTorch tensors (caching
  allocator), then *profiles* peak activation memory and sizes the KV
  cache to whatever remains (`vllm/v1/worker/gpu_worker.py`
  `determine_available_memory`; accounting described in
  `vllm/utils/mem_utils.py` docs at https://docs.vllm.ai/en/stable/api/vllm/utils/mem_utils/).
  Fragmentation between one-time allocations is absorbed because the KV
  pool is sized *last*, to the byte. Recent issues show the failure mode
  is precisely stale allocator caches being counted as consumed
  (vLLM #59893, #75406) — the same class of measurement noise as the ±5
  slot jitter here.
- **TensorRT-LLM**'s C++ runtime allocates per-tensor buffers through
  `BufferManager` (`cudaMallocAsync` for GPU buffers; URL in §1.3) and
  its engines are built offline with fixed buffer plans.

The transferable lesson is not "single buffer" per se; it is **size the
flexible consumer (here: expert slots) last, from analytic accounting of
everything else**. llama.cpp's arena is the stronger precedent for a
raw-CUDA engine like this one because it needs no caching allocator.

### 1.5 Recommendations for this engine (code-level)

**Step 0 — measure (half a day, do first).** Add a `dev_alloc` counter +
requested-bytes accumulator (two lines at `nc_engine.cu:614-624`), dump
Σrequested vs `cudaMemGetInfo` delta already computed per block
(`:4205-4208`) and vs the placement totals printed at `:4686-4692`. This
directly sizes hypothesis 1 vs 2/3. Also log all three numbers at pool
sizing: initial free (`:3793`), late free (`:4520`), analytic needed.

**Q1-A (recommended primary fix): static bump arena over `cudaMalloc`.**
Precompute offsets for every load-once tensor before uploading: sizes are
known from config + checkpoint metadata (`TensorLoc::nbytes` in
`nc_safetensors.hpp`, GGUF tensor table in `nc_gguf.hpp`) — the load code
already queries them per tensor. Replace `dev_alloc` calls for static
weights/scratch with `arena_bump(bytes, align=512)`;
`GpuCtx::dev_alloc` keeps working for elastic/peer/runtime allocations by
falling back to `cudaMalloc`. Sites: scratch block `:3964-4047`, all
`upload_*`/`gguf_upload_*` helpers (`:1340-1670` region), GDP states
(`:4111-4119,4174-4182` — conv states; SSM already carved), DSA caches in
non-elastic mode (`:1093-1095`). Expected recovery: bounded above by the
observed 0.8–1.5 GiB; realistic planning number until measured is
0.3–1.0 GiB ⇒ **+3 to +11 slots/layer** (92.4 MiB per slot-layer).
Risks: alignment regressions (keep ≥256 B for tensor-core/MXFP4 row
loads; llama.cpp uses 128 B — stay above that); tensors must never be
freed individually (verify no code path frees a `dev_alloc` pointer
mid-run — grep shows none outside `free_all` and failure rollbacks);
arena must be sized with a hard cap + fallback to per-tensor `cudaMalloc`
if the precomputed total is wrong (fail soft, not fail load).

**Q1-B: VMM arena (phase 2, subsumes the elastic pool).** Generalise
`NcVmmRange` into a per-GPU static arena: reserve VA for
weights+scratch+DSA KV+expert pools once; map 2 MiB chunks as
`dev_alloc` bump crosses them. Expert pools become slices (the elastic
code at `:4563-4565` already does exactly this for pools), DSA KV keeps
its borrow/return machinery (`:963-1012`), and physical contiguity stops
mattering. Additional win: `slots_per_layer` becomes
`(arena_bytes − analytic_fixed) / sum_eb` — deterministic given the
initial free reading. Costs/risks: per-chunk `cuMemCreate` at load
(~10⁴ creates for 20 GiB at 2 MiB — mitigate with one large handle mapped
at offsets, or accept it: the elastic path already creates one per chunk);
HIP stub already exists (`nc_elastic.hpp:7-42` returns unsupported cleanly);
VA reservation is cheap and not charged against VRAM. **Do Q1-A first**
(simple `cudaMalloc` arena); only move to VMM if contiguity (hypothesis 2)
is shown to bind. Either way, move or reuse the freed 16 MiB probe
(`nc_engine.cu:4348-4376`) so it cannot punch a hole before pool sizing,
and keep the post-sizing BF16 cache (`:4596-4649`) as the leftover sink.

**Q1-C: analytic sizing (do regardless, ~20 lines).** Compute
`slots_per_layer` from the initial free reading (`:3793`) minus analytic
fixed bytes (arena offsets / Σrequested from step 0), capped by the late
`cudaMemGetInfo` reading as a safety check, instead of deriving it solely
from the late reading at `:4520-4544`. Log both. This removes internal
measurement jitter; external variance at process start remains (unavoidable,
and identical for every engine).

**Q1-D: weighted slots.** Is per-layer weighting done anywhere in
production? Yes, in research/preview systems, no in the big serving stacks
I could verify:
- **MoE-CORE** (arXiv:2610.01950, https://arxiv.org/html/2610.01950)
  §2.4/§3.1: at a uniform 84 slots/layer on DeepSeek-V4-Flash-W4A8 (Ascend),
  per-layer hit rates span 7.6–12.1 percentage points with recurrent trough
  layers (7, 9, 19, 25, 27, 31, 37); their allocator replays routing
  traces, measures hit-rate-vs-slots curves Ĥ_l(k), and moves ΔK slots
  from lowest-loss donors to highest-gain receivers under
  Σ K_l·S_l ≤ M_dec (evaluated non-uniform: 78/layer most, 120 on layers
  7/9/19/31/37). Whole-system TPOT gains vs their LoD baseline are reported
  (up to 1.75× DeepSeek / 1.15× GLM), but I could **not** isolate the
  allocator-only share from the published ablation in the time available —
  treat the mechanism as proven, the magnitude as model-specific. Note
  their §2.4 domain-bias finding (top-expert disagreement across domains;
  Spearman 0.55–0.78): a profile fitted to one workload can be wrong for
  another, which is why this engine should keep a uniform floor.
- **SGLang Paged Experts** (LMSYS blog, https://www.lmsys.org/blog/2026-12-02-paged-experts):
  hash-routed layers keep every expert in host memory when they take ≤½
  the budget, "the other layers split the rest evenly" — layer-class
  weighting, not profile weighting, and explicitly *even* among the rest.
- **llama.cpp** merged MoE cache sizes slots per layer-group as
  `min(n_ubatch·n_expert_used, n_expert)` (docs/moe-cache.md at
  https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) —
  uniform by construction. A "non-uniform arrival-slack slot budgeting"
  variant exists only in an open RFC/PR (#31469), not merged; I found no
  production engine weighting trunk layers by measured routing curves,
  and **no** system found that weights a draft/MTP layer into the same
  pool budget (MoE-CORE §4.4 discusses MTP compatibility of its exact
  path but does not weight its slots).

For this engine the plumbing is already there: the sizing loop passes one
`slots_per_layer` to `load_moe_experts_placed`/`gguf_load_moe_experts_placed`
(`nc_engine.cu:4576-4578`) and initial placement already sorts experts by
eprof hits (`hot_counts`, `:1806-1809`). Change only the computation at
`:4540-4546`: (i) floor every MoE layer (incl. MTP) at, e.g., 50% of
uniform; (ii) distribute the remaining slot budget greedily by marginal
hit gain from `eprof_counts` (sorted-descending cumulative hits per
layer — the same data already used for placement), normalised by
`eb.total()`; (iii) give MTP the uniform share (its `mi=-1` gets no
profile today, `:4528,4571-4572`) and optionally accumulate MTP
`profile_hits` in `run_mtp_step` dispatch later. Validate hit-rate gain
offline by replaying `nemochonk.eprof` traces (the file is rewritten at
`:3549-3566`) before enabling by default. KL risk: none — residency
changes which tier computes an expert, not the math (CPU/GPU tier results
already differ only by existing kernel rounding).

### 1.6 Q1 bottom line

Expected GiB recovery is **measurable this week** (step 0) and most likely
0.3–1.0 GiB from arena+analytic sizing (≈+3–11 slots/layer), with the
remaining observed waste being the intentional reserve/rails and external
variance. Weighted slots (Q1-D) recover no bytes but convert the same
bytes into hit rate. Risks are concentrated in load-time accounting
correctness (arena offsets, VMM chunk count), not runtime numerics.

---

## 2. Question 2 — sm_89 kernel backlog, candidate by candidate

Verified local state (all in `nc_kernels.cu`/`nc_engine.cu`): FP8
`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` grouped prefill
(`nc_sm89_ada.cuh:80-91`, kernels from `nc_kernels.cu:4171` on);
BF16 WMMA grouped fallback (`:3923-3934,4103-4164`); batched decode with
`.cs` loads (`nc_ld_cs_u4`, used e.g. `:3365`); warp-register router (header
comment `:3086`); fused W1+clamped-ReLU² (`k_mxfp4_w1_act_*`);
GDP WY chunked prefill (`:1700` on) + warp recurrence
(`k_gdp_recurrence_warp128x8`, `:1601` on); DSA WMMA-TC indexer
(`:2224`) + radix top-2048 (`:2319,2383`); per-segment CUDA graphs
(`nc_engine.cu:832-864,5476-5480`); stream priorities (`:3795-3805`);
pinned host arenas with background pinning (`:199-230`); L2 persisting
window on the GDP arena (`:1049-1087`).

### (a) On-device counting-sort expert dispatch

**Local state.** Every MoE layer, every chunk: after router+shared prefill
are queued, the host blocks on `cudaEventSynchronize(g.ev_router)`
(`sync_and_dispatch_moe`, `nc_engine.cu:2809-2816`), then plans on CPU —
bucket routes by expert into reused per-expert vectors (`:2965-2996`,
T=1 fast path `:2868-2950`), classify VRAM/peer/CPU tiers, build
`GpuExpertGroup` packets, H2D-copy them, kick CPU pool and async LRU
promotions — then `finish_moe_routed` (`:3274`) launches expert kernels.
GPU idle is bounded by host planning time after the event; at T=1 the
planner touches K=10 routes (trivial), at prefill T it touches T·K routes
plus a 512-expert scan and a partial sort of promotion candidates
(`:2997-3019`).

**Primary precedents.**
- *FlashInfer* `moe_sort`
  (`flashinfer/fused_moe/cute_dsl/moe_utils.py:714` on; design doc
  `docs/design_docs/cute_dsl_moe_sm90.md` §2): device-side routing kernels
  ("same algorithm as TRT-LLM's moe_sort"), outputs *index maps only* —
  tile→expert tables, permuted↔expanded maps, and a **device-side**
  `num_non_exiting_tiles` count, so grid/launch config never hosts-syncs;
  "the grid is sized for the maximum tile count … tiles exit on device";
  buffers are pre-allocated for CUDA-graph capture (`:637-712`). Its
  SM120 prefill path fuses histogram counting with activation quantisation
  (`include/flashinfer/fused_moe/specialized_fused_moe_fp8_blockscale_sm120/prefill_flat.cuh:797-830`:
  shared-memory histogram via `__match_any_sync` + popc leader atomics,
  then prefix scatter).
- *vLLM* `moe_align_block_size`
  (`vllm/model_executor/layers/fused_moe/moe_align_block_size.py:52-190`):
  a device op (`ops.moe_align_block_size`, Triton stages per
  https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/fused_moe/moe_align_block_size/)
  that counts, prefix-sums and scatters `topk_ids` into expert-sorted,
  block-aligned order with padding sentinels the GEMM skips.
- *Measured gains:* FlashInfer's SM90 design-doc §8 table (H200, whole
  fused-MoE backend vs CUTLASS baseline: 1.0–2.34× across shapes/T) is a
  **whole-kernel** number including GEMM1/GEMM2/finalize — the dispatch
  (`moe_sort`) share is never isolated in any primary source I found.
  Evidence grade: **B** (mechanism proven in production, isolated gain
  unverified).

**Fit here.** The router output is already on device; what blocks a pure
device planner is that dispatch here is also *tiering* (VRAM slot / peer /
CPU host arena), LRU clock updates, promotion policy and packet rings.
A viable hybrid keeps those host-owned but moves the hot part: device
histogram over the 512 expert ids → prefix → scatter routes into
expert-major order, with `expert_to_slot` mirrored to a device table
(512 ints/layer, updated on promotion commits); GPU-tier groups are then
emitted by a small kernel (one group per expert run, split at the existing
64-token cap at `nc_engine.cu:3022-3024`). Miss experts (a small set) are
returned via one pinned flag buffer for the existing CPU/PCIe paths —
still one host sync, but *after* GPU groups are launched, and the CPU
pool already overlaps. Expected gain: ~0 at T=1 (keep host path);
prefill maybe 2–8% end-to-end (estimate — upper-bounded by measured
planner+idle time, which should be instrumented first; the planner loop
at T=4096 touches 40960 routes/layer). Effort/risk: **high/high** —
promotion races (slots change while device table is in use), peer path,
task-packet rings for T≤6. KL: none by construction (same experts; W2
atomic order already varies run-to-run).

### (b) Deterministic grouped W2 (no atomicAdd)

**Local state — already half done.** Batched decode has an opt-in
deterministic mode: W2 writes per-task partials instead of atomics
(`k_mxfp4_w2_accum_batched`, `nc_kernels.cu:3372-3377`) and
`k_moe_reduce_partials` sums them in fixed task order (`:3381-3394`),
gated by `STRATA_SM89_DETERMINISTIC` (`nc_engine.cu:152-161`), scratch
`d_moe_partials[128][L]` (`:4029`). The comment there already notes this
alone cannot make greedy bit-identical while grouped atomics remain.
All grouped W2 paths still atomicAdd: WMMA (`nc_kernels.cu:4160`), FP8
sm_89 (`:4519-4529`), sm_120 MXFP8 (`:4068-4077`), k-quant grouped
(`:3614`).

**Precedents.** FlashInfer's SM90 design doc (§4): fused finalize
*"accumulates in the output dtype … bulk-add order is tile-schedule
dependent, so results are not bitwise reproducible"*;
`use_fused_finalize=False` selects a deterministic two-stage path —
expert-ordered `moe_unpermute` with scales applied in fixed order in f32,
"~1 extra kernel," one final rounding. SGLang likewise refuses fused
atomic-finalize runners under `--enable-deterministic-inference`
(LMSYS Paged Experts blog, URL in §1.5). CUTLASS grouped GEMM has the
same split (fused epilogue atomics vs unfused deterministic epilogue,
`docs/design_docs/cute_dsl_moe_sm90.md` §4 is the FlashInfer statement of
it; CUTLASS grouped scheduler doc itself is silent on determinism).
Local precedent: the batched partials path above. Evidence grade: **A**
for existence/mechanism, **B** for cost (FlashInfer: ~1 extra kernel, no
published %).

**Fit here.** Grouped W2 output per route is a [cnt, L] tile per expert
group; write it to `partials[route][row]` (route = `grp.tok_offset+i`,
already computed in kernels), then a fixed-order reduce over the K=10
routes per token (generalise `k_moe_reduce_partials` to a route→token map
instead of scanning tasks). Scratch at Tmax=4096: 40960 routes × 768 ×
4 B = **126 MiB** — allocate only in deterministic mode, or chunk the
reduce by reusing `d_moe_inter` after W2 consumes it (lifetime analysis
needed per kernel variant; the FP8 path reads inter tiles per group, so
aliasing is safe only group-by-group — simplest is the dedicated alloc).
Expected perf: neutral-to-slightly-negative (extra partial write+read of
126 MiB ≈ 0.25 ms at ~500 GB/s effective, vs atomic traffic it replaces);
the win is reproducibility/auditability, and it also removes the
"placement timing" caveat only when combined with deterministic slot
placement. Effort/risk: **medium/medium** (3 grouped variants + kquant).
KL: passes — fixed-order fp32 sum of the same terms;*variance vs the
atomic reference is pure reassociation (~1e-6 relative), and output
becomes run-to-run bit-identical, which no KL gate can object to.
**Cannot fail KL<0.008 by construction.**

### (c) FP8 `mma.sync` DSA indexer scores

**Local state.** `k_dsa_indexer_scores_tc` (`nc_kernels.cu:2224-2312`) is
BF16 WMMA (`16×16×16`, `:2281-2287`), used only at T≥16
(`nc_dsa_indexer_topk`, `:2542-2545`); decode T=1 uses the vector kernel
(`:2160-2219`) streaming BF16 `idx_k_cache` (128 dims × 2 B = 256 B/token).
Scores then go through the radix top-k (`:2319` single-block, `:2383`
multi-block 11-bit for long decode). Indexer cost at decode is pure
bandwidth on `idx_k_cache`: at 262k context, 8 DSA layers × 262144 ×
256 B = **512 MiB read per generated token** (plus MTP cache), before the
scores write. At 32k it is 64 MiB/token — negligible. FP8 halves the
stream (128 B/token + one fp32 scale/token ≈ 132 B) and `m16n8k32` doubles
K per MMA vs `m16n8k16` WMMA.

**Primary precedents.**
- DeepSeek-V3.2 paper (arXiv:2512.02556, https://arxiv.org/html/2512.02556v1):
  DSA's lightning indexer sums `w·ReLU(q·k)` over few heads and *"can be
  implemented in FP8"*; the sparse continued-training stage trains
  indexer and main model jointly (indexer KL-distilled from full
  attention), selecting top-2048 per query — i.e. the published FP8
  indexer is one the model was *trained with*, not a post-hoc cast.
- DeepGEMM (https://github.com/deepseek-ai/DeepGEMM, README §"V3.2 MQA
  kernels"): `fp8_fp4_mqa_logits` / paged decode variant compute exactly
  ReLU-weighted MQA logits from `(data, scale)` FP8/FP4 tuples with fp32
  accumulation, per-token KV scales.
- TileLang reference indexer
  (`examples/deepseek_v32/fp8_lighting_indexer.py` in tile-ai/tilelang):
  Q and K cast to `float8_e4m3fn`, per-token K scale, fp32 accumulate,
  `max(s,0)·w` summed over heads — the same shape as `nc_kernels.cu:2296`.
Evidence grade: **A** that FP8 light­ning indexers are the published
production design; **C** for transferability to this checkpoint (below).

**Precision/acceptance analysis.** E4M3 has 3 mantissa bits vs BF16's 7;
per-element relative error up to ~6%, dot-product over 128 dims partially
averages it (RMS score error ~1–2% by simulation-free estimate — *not
measured*). Scores are used only for top-2048 selection; the attention
proper still reads BF16/Q8 KV. Error therefore enters only as swaps near
the rank-2048 boundary. How many swaps, and whether swapped-in tokens
carry similar attention weight, is checkpoint- and context-dependent and
**cannot be bounded by construction** — unlike DeepSeek, this indexer was
not FP8-trained (its weights are BF16/FP8-B32 checkpoint tensors consumed
as BF16 today). Direct replacement **cannot be certified against a
KL<0.008 gate a priori**; it must pass top-k overlap + paired-KL
measurement, and may fail it.

**Recommended form (c2):** FP8 shortlist + BF16 rescore. Score in FP8,
take top-4096 (existing radix machinery, k=4096), rescore those candidates
with the current BF16 kernel (4096 × 256 B ≈ 1 MiB/layer read — negligible),
emit BF16-exact top-2048. Error then requires a true-top-2048 token to
rank below 4096 under FP8 — orders of magnitude rarer than a boundary
swap, and directly measurable as recall@4096. Implementation: quantise
`idx_k` at append time (`nc_idx_k_cache_append`, `nc_kernels.cu:2151`) to a
new FP8 cache with per-token scale (halves idx-cache VRAM too: −32 MiB/layer
at 262k, −288 MiB over 9 caches); T=1 vec scorer converts E4M3 in-register
(helper `d_fp8_e4m3_to_f32`, `:1052`); prefill TC scorer reuses
`mma_fp8_m16n8k32_f32` (`nc_sm89_ada.cuh:80`). Expected gain: decode
indexer traffic −48% ⇒ ~0.28 ms/token at 262k (~2% of a 12–15 ms step,
estimate), ~0 at 32k; prefill scorer maybe 1.3–1.7× (estimate).
Effort/risk: **medium/medium** (new cache + append quantiser + scorer +
rescore plumbing; A_log-style per-head Q scales need care to match
`w_scale = 1/sqrt(idx_dim·idx_heads)` at `:2540`).

### (d) Stream-K / persistent grouped MoE prefill

**Local state.** Grouped kernels launch one block per (N-tile, expert
group): FP8 W1/W2 grids `((dim+BN−1)/BN, n_groups)`, BN=128
(`nc_kernels.cu:4583-4610`) ⇒ W2 has only 6 blocks/group, W1 32/group.
Work per block scales with group count (loop `t0 += 16/32`), groups are
capped at 64 tokens (`nc_engine.cu:3023`) and emitted in expert-id order
(`:3055`). Imbalance is in **M** (tokens/expert), not K (fixed 768/4096):
a few 64-token groups become straggler blocks while 1-token groups exit
early; at small T the block count itself underfills 128 SMs.

**Primary precedents.**
- CUTLASS grouped scheduler (https://docs.nvidia.com/cutlass/latest/media/docs/cpp/grouped_scheduler.html):
  grouped kernels are *persistent* — fewer blocks than tiles, each block
  loops `next_tile()`; round-robin assignment gives load balance; their
  worked example shows sorting problems by descending K improves runtime
  ~30% on GA100 (synthetic, not MoE/Ada — directionally relevant only).
  Stream-K (`PersistentTileSchedulerSm90StreamK`,
  `include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp:40` on) is
  an SM90 scheduler that splits K across CTAs to fix *wave quantization
  of a single GEMM* — a different imbalance axis from per-expert M, and
  SM90-only (WGMMA/TMA) in CUTLASS form; the persistent-loop *pattern*
  ports to sm_89, the CUTLASS implementation does not.
- FlashInfer SM90 backend (§3 of its design doc): `StaticPersistentTileScheduler`
  per warpgroup, tile maps read from GMEM, plus a *persistent-walk swizzle*
  that is explicitly "a pure schedule reorder (bitwise-identical output)"
  and raster-order tactics worth "up to 19.5% on a tiny-I 16k-token
  prefill" for GEMM2 in their tuning region. Their whole-backend table
  (§8, H200) shows 1.0–1.9× vs CUTLASS at large T — again not isolated
  to scheduling. Evidence grade: **B**.

**Fit here.** True persistent rewrite = replace grid.y=group with a
device-side work queue (host already knows counts, so a *static* tile
schedule array is even simpler and deterministic): blocks loop over
(group,row-tile) assignments sorted by descending group count. Expected:
5–12% of grouped-prefill time at T=256–1024, <5% at T=4096 (600+ W2
blocks already amortise tails), ~0 decode. Effort/risk **high/high**
(FP8 kernels' register-resident accumulators and cp.async staging are
written per-group; persistent loop must re-prime pipelines per tile).
Cheap first step (do this): sort emitted groups by descending count in
the host planner ( `:3055` loop) and/or lower the group cap 64→32,
profile pp256/512/1024 — one-line experiments, and CUTLASS's sorting
result is the only primary evidence that the cheap version helps at all.
KL: schedule reorder only; W2 atomic order changes (already
nondeterministic) — passes by construction.

### (e) Fused in-VRAM argmax/sampling

**Local state — mostly already fused.** Greedy: device argmax
(`k_argmax_f32_p1/p2`, `nc_kernels.cu:5082-5136`), 4 B D2H
(`nc_engine.cu:5564-5566`). Pure temperature (top_p≥1, top_k≤0): device
Gumbel-max (`nc_sample_gumbel_f32`, `:5192-5201`), 4 B D2H (`:5246-5252`).
General path (top_p<1 or top_k>0): device min_p pre-filter into a
1024-candidate buffer (`nc_filter_logits_f32`, `nc_kernels.cu:5223-5233`;
host sync for count `:5259`, candidates ≤8 KiB `:5266-5267`), then host
sort/softmax/top-k/top-p/draw (`:5284-5328`). The 1 MiB D2H
(262144×4 B) fires only in the fallback when candidate count is 0 or
>1024 (`:5271-5282`) — but note `nc_filter_logits_f32` defaults the cut to
`temp·log(1e-6)` when min_p∉(0,1) (`:5229`), and at high temperature/flat
distributions >1024 candidates above `max+temp·log(0.005)` (default
min_p, `nc_sampling.hpp:24`) is realistic. Cost when it fires: 1 MiB
PCIe (~40 µs) + stream sync + host scan/sort of 262k floats (~0.2–0.5 ms,
estimate) — 1–4% of a decode step in that regime, ~0 otherwise. The MTP
speculative-sampling path additionally copies each verify row (1 MiB)
serially (`:5728-5734`).

**Precedents.** vLLM V1 sampler applies temperature/min_p/top-k/top-p/
sampling on GPU and returns sampled ids
(`vllm/v1/sample/sampler.py` per https://docs.vllm.ai/en/stable/api/vllm/v1/sample/sampler/;
Triton path `apply_top_k_top_p`, `vllm/v1/sample/ops/topk_topp_sampler.py:211-232`,
with a FlashInfer-sampler option). llama.cpp backend sampling runs the
sampler chain inside the compute graph (`llama_sampler_top_k_backend_apply`
via `ggml_top_k`, `src/llama-sampler.cpp:1484-1510`; backend chains
`:530` on; design rationale in ggml-org PR #17004: only filtered
candidates need cross the bus). Evidence grade: **A** (both production).

**Fit here.** Smallest correct step: raise `MAX_CAND` 1024→4096 and, on
overflow, do a device top-k (bitonic over candidate vals in one block) or
a second filter pass at the 4096th value — never the 1 MiB fallback.
Full device top-p prefix (sort ≤4096 in smem, fp32 cumsum, device draw
with host-supplied uniform) is also cheap and removes the second sync;
semantics must match `nc_sampling.hpp` exactly (min_p in log space at
temp, then top_k, softmax, then top_p prefix — note the host path applies
min_p *again* on probabilities at `nc_engine.cu:5299-5305`; preserve or
deliberately fix, but unit-test equivalence). Effort/risk: **low-medium/low**.
KL: logits untouched; distribution equivalence is testable on fixed logit
vectors (fp32 cumsum vs host fp64 changes the *stream* of sampled tokens
for a given seed — already true of the Gumbel path — not the distribution
beyond ~1e-7). Passes a distribution test by construction once semantics
are replicated; sampled-token identity vs the host path is **not** preserved.

### (f) ReplaySSM-style input caching for speculative GDP verify

**Local state.** GDP is a gated delta product: per token, state decays,
then three Householder delta sub-steps update it
(`S += β(v − S·k̂)k̂ᵀ`, `nc_kernels.cu:1539-1567` warp version `:1633-1653`),
state is fp32 [24 heads, 64, 128] = 0.75 MiB/layer, 24 MiB over 32 GDP
layers (×7 with 6-token history = 168 MiB arena,
`nc_engine.cu:1022-1039`). Speculative verify already runs the
recurrence over T≤4 tokens in one kernel (`nc_gdp_recurrence`
`T=Vlen`, `:5688`) while recording per-token state history
(`ssm_hist` writes, `nc_kernels.cu:1585-1589,1667-1671`); on rejection a
single rollback kernel copies the accepted snapshot back for all GDP
blocks plus conv states (`nc_rollback_copy`, `nc_kernels.cu:5348-5368`;
descriptors `nc_engine.cu:5782-5801`). Rollback traffic ≈ 24 MiB read +
24 MiB write (+~96 MiB history writes during verify) ≈ 0.15 ms at
~1 TB/s — and the state arena is already the L2-persisting window
(`nc_engine.cu:1049-1087`).

**Primary source.** Tri Dao, "ReplaySSM: Cache SSM Inputs, Not State"
(https://tridao.me/blog/2026/replayssm/): cache recent (v,k,Δ) inputs in a
small ring buffer, reconstruct state from checkpoint+buffer, flush to a
real checkpoint only when full; rollback = pointer move, no per-token
state snapshots. Reported (vLLM, CUDA graphs, batch sweeping to 512,
H100/B300): standard decode up to 1.48× e2e (1.43× large MoE), speculative
1.87–1.96× vs standard decoding, 3.0–3.3× max concurrency under fixed
HBM; kernel-level verify stops scaling linearly with window (1.27–1.72×
at T=6 vs 4.85× baseline). Crucially for GDP: the post treats Mamba-2 with
the output-only inner-product form, but states GDN (gated delta rule)
"takes the state-and-output route" (Appendix Algorithm 6) because the
delta update reads S·k — replay there means *re-applying* the same delta
updates from checkpoint, not an algebraic shortcut. GDP's three
sequential Householder sub-steps per token are the same delta-rule
family, so the applicable variant is checkpoint-replay: on reject,
re-run ≤3 tokens of updates from a checkpoint taken at verify start.
vLLM integration RFCs (#47572, superseded by #49232) confirm scope:
Mamba-2 + GDN only, conv path unchanged (`causal_conv1d_update` reused —
here conv rollback already handled separately).

**Applicability arithmetic (why not here).** Replay trades snapshot
traffic for replay compute. At batch=1, T≤4: snapshot+rollback ≈ 100–150 MB
of near-L2 traffic (~0.15 ms); replay-from-checkpoint must *load* a
checkpoint (24 MiB, copied at verify start — new traffic the current
design doesn't pay), re-apply a≤3 tokens (same kernel cost as those
verify steps' GDP part), and write state (24 MiB) — comparable traffic,
plus flush logic every L tokens in standard decode to save half of a
24 MiB/token state round-trip that is ~1–2% of per-token weight traffic
at batch=1. The published gains come from batch-256 HBM-bound serving
where per-draft snapshots multiply state traffic by the window; none of
those conditions hold in this single-sequence engine. Output-only forms
would change fp32 rounding (reassociation across the window) — avoid;
checkpoint-replay with identical op order is bit-exact in principle.
Effort/risk: **high/high** (ring buffer + flush/checkpoint policy +
conv-state interaction + graph recapture keys at `nc_engine.cu:5477`).
KL: replay-identical variant passes by construction; any output-only
reformulation must be measured. **Recommendation: do not implement.**
Revisit only if a batched mode is ever added.

### (g) Piecewise CUDA graphs with `cudaGraphExecKernelNodeSetParams`

**Local state.** Graphs are already piecewise and *keyed*, not updated:
`run_segment` captures one executable per key (`block | chunk<<16 |
hist<<24 | q8<<25`, `nc_engine.cu:5476-5480`) for GDP decode/verify
segments with chunk≤6, replays thereafter, falls back to eager on
capture failure (`:832-864`). M=1..4 decode therefore already has ≤4
captures per (block, flags) — capture is one-time. DSA segments are not
graphed: `run_dsa_mixer` (`:2501` on) has data-dependent launches
(indexer grid sized by `max_kv`, `nc_kernels.cu:2543`; topk path varies;
cuBLAS calls) and a **host-scalar parameter that changes every token**
(`pos_start`, threaded through `:2570-2584`).

**Primary source.** CUDA Programming Guide §4.2.3 (Updating Instantiated
Graphs, https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html):
node-parameter changes are common while topology stays fixed; individual
node update (`cudaGraphExecKernelNodeSetParams` et al.) *"eliminates the
overhead of instantiation … skips the topology checks and comparisons for
unchanged nodes, so it can be more efficient"* than whole-graph update
when few nodes change; updates take effect next launch and can queue.
Limitations: same context/function family, no dynamic-parallelism switch,
memcpy/memset operand devices fixed (§4.2.3.4). **No primary source found
quantifying per-node update cost in µs** (§4) — the docs claim relative
efficiency vs re-instantiation only.

**Analysis.** For GDP M=1..4, node updates solve a problem the keyed
cache doesn't have: changing T would require updating ~15–25 kernel
nodes × 32 blocks per token change, almost certainly costing more host
time than the saves. Where node updates *would* help is the DSA
segment: one graph per (block, T-bucket) with `pos_start`, grid dims and
`max_kv`-dependent launches updated per token — still 15–25 node updates
× 8 DSA layers per token vs ~1 graph launch saved per kernel (~2–5 µs
launch overhead each, estimate). The standard alternative is strictly
better here: make `pos_start`/T *device* scalars (kernels read
`*d_pos_ptr`), fix grids at capture-time maxima with in-kernel grid-stride
bounds (FlashInfer `moe_sort` and vLLM CUDA-graph practice both do
exactly this — §2(a)), then one static graph per block with zero updates.
Blockers: the multi-block radix path's grid depends on `kv_len`
(`nc_kernels.cu:2561-2566`; fix grid at max and early-exit — small waste),
cuBLAS capturability per call shape, and the host loop tiling indexer
calls by `IDX_TILE` (`nc_engine.cu:2569-2580`) which must move into a
fixed launch config. Expected gain if DSA graphing lands: 1–3% decode
(launch-overhead arithmetic, estimate). Effort/risk:
**medium-high/medium-high**. KL: none (identical kernels/params).
Recommendation: defer until DSA launch overhead is profiled; prefer the
device-scalar pattern over `ExecKernelNodeSetParams` when done.

### (h) Split-KV FlashDecoding for the single-KV-head DSA decode

**Local state — already split-KV.** `nc_mqa_attention` splits the KV
sequence across blocks and merges with exact online-softmax rescaling:
`k_mqa_attn_split` + `k_mqa_attn_merge` (`nc_kernels.cu:2750-2838`), and
the MQA16 fast path used for this config (head_dim=256, 16 heads):
`n_splits=32` at T=1 when `max_kv≥512` (`:3033-3059`), merge kernel
rescales partials by `exp(m_sp − m_global)` in fp32 (`:2808-2838`).
Two facts bound the remaining headroom: (i) in default DSA mode
`max_kv = topk = 2048` (`:3003`), so KV traffic per DSA layer is
2048 × (256+256) × 2 B = **2 MiB** — attention is launch/tail-bound, not
bandwidth-bound; the long-context cost is the *indexer* full scan (§2(c),
512 MiB/token at 262k), not attention. (ii) 32 split blocks (512 threads
each) on 128 SMs leaves the kernel at ≤25% SM occupancy for T=1.

**Primary source.** Flash-Decoding (Dao et al., PyTorch blog
https://pytorch.org/blog/flash-decoding/): split KV into chunks computed
in parallel, write per-split log-sum-exp, reduce — "almost constant
run-time as sequence length scales to 64k" at batch=1 (A100 microbench:
~60 µs vs FlashAttention-2's 2300 µs at seqlen 65536, 16 heads d=128;
up to 8× e2e on CodeLlama-34B at very long context). The regime is
batch=1 + long *attended* context. Evidence grade: **A** for the
mechanism/regime, measured on A100/non-DSA shapes.

**Fit here.** In sparse mode the attended length is capped at 2048, so
there is no 64k-style cliff to fix; tuning splits 32→~128 (fill SMs)
saves at most a few µs/layer — <1% e2e (estimate). In the
full-attention fallback (sparse off, ≤512k), KV reads reach
512k × 1 KiB = 512 MiB/layer and split tuning matters (5–15% of
attention time, estimate), but that path is not the default decode.
Concrete change (trivial): make `n_splits` target ~128–256 blocks,
`clamp(ceil(128/(T·n_heads/16)), 1, …)`, instead of fixed 32/16/8/4
(`nc_kernels.cu:3034-3038,3062-3064`) — **but first fix the scratch
sizing**: `d_attn_split_o/ml` are allocated for
`max_split_slots = max(Tmax,64)` (`nc_engine.cu:4005-4007`), so splits>64
at T=1 would overflow the partials buffers. KL: exact reassociation in
fp32 (online softmax merge is algebraically identical) — passes by
construction. Effort/risk: **trivial/low** once the allocation is fixed.

---

## 3. Priority order for this codebase

1. **Q1 step-0 measurement + Q1-C analytic sizing** (days, no numerics):
   counter in `dev_alloc`, log Σrequested vs actual; size slots from
   initial-free minus analytic fixed. Decides Q1-A/B scope with data.
2. **Q1-A bump arena** for static weights/scratch (reuse the
   `carve_gdp_ssm` pattern); Q1-B VMM only if contiguity is shown to bind.
3. **Q1-D weighted slots** from existing eprof, uniform floor, MTP at
   uniform; validate offline by trace replay before default-on.
4. **(h) split-count + scratch fix** (trivial, exact) and **(e) sampling
   fallback cap** (low, testable) — small but nearly free wins.
5. **(c2) FP8-shortlist + BF16-rescore indexer** if ≥128k decode is a
   target; gate on recall@4096 and paired KL. Never ship (c) direct.
6. **(d) cheap version only**: sort groups by descending count, sweep
   group cap; persistent rewrite only with profile evidence.
7. **(b)** only when bit-reproducibility is required (extend the existing
   deterministic mode to grouped paths; scratch-gated).
8. **Defer (a), (f), (g)**: (a) needs tier-aware device planner (high
   risk, unisolated gains); (f) is inapplicable at batch=1/T≤4 by its own
   published regime; (g) node updates are dominated by the existing
   keyed graphs for GDP and by device-scalar graphs for DSA.

## 4. What I could NOT verify from primary sources

- **NVIDIA `cudaMalloc` rounding/fragmentation magnitude on this driver**
  (no primary doc quantifies segment/page waste for load-once patterns);
  the 0.8–1.5 GiB figure is the tasking's observation, and my attribution
  in §1.2 is ranked hypothesis, not measurement. Step 0 exists precisely
  to replace it with data.
- **Isolated `moe_sort`/counting-sort dispatch gain** (§2a): FlashInfer
  and vLLM publish whole-MoE-backend numbers; I found no primary
  dispatch-only ablation.
- **`cudaGraphExecKernelNodeSetParams` per-node cost in µs** (§2g): CUDA
  docs claim relative efficiency vs re-instantiation, give no numbers.
- **FP8 indexer score error / top-2048 overlap / KL for this
  checkpoint** (§2c): DeepSeek's FP8 indexer was trained as FP8; no
  primary result covers post-hoc FP8 casting of an independently trained
  BF16 indexer. My 1–2% RMS and recall arguments are estimates.
- **Weighted-slot gain for this model** (§1.6/Q1-D): MoE-CORE's allocator
  is proven on Ascend/DeepSeek/GLM; the allocator-only share of its
  headline TPOT numbers was not isolated in what I read, and no public
  routing trace exists for this 512-expert model. Offline replay of
  `nemochonk.eprof` is the verification path.
- **ReplaySSM for a 3-Householder product specifically** (§2f): the
  primary post covers Mamba-2 (output-only) and GDN (state route,
  appendix); GDP needs three sequential delta sub-steps/token. My
  applicability verdict rests on traffic arithmetic at batch=1/T≤4, not
  on a published GDP result — none found.
- **FlashDecoding/CUTLASS/FlashInfer numbers are A100/H100/B300/GA100**,
  not RTX 4090 sm_89; all gain ranges for (d)/(h) are transfers by
  arithmetic, labelled as estimates.
- **TensorRT-LLM single-buffer weight allocation**: not found — TRT-LLM
  allocates per-tensor buffers via its BufferManager (§1.3); §1.4
  corrects the premise rather than confirming it.
- SGLang Paged Experts weighted-slot behaviour is from the project's own
  blog/docs (first-party, but not a peer-reviewed source); MoE-CORE is
  arXiv v1 (2026-10-01), not peer-reviewed at time of writing.
