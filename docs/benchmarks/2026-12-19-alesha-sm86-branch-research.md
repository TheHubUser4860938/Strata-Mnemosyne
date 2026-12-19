# alesha-pro/Strata `mistral5-nano-sm86` vs Strata-Mnemosyne `nemochonk-nano-95b-ADA`

Date: 2026-12-19. Remote branch HEAD `5876228` ("Add opt-in NCV1 control-vector
projection (--cvec)"), parent `347f742` ("Add sm_86 CUDA rewrite for Mistral 5
Nano 95B-A7B (1x to 4x RTX 3090)"). The sm_86 delta is those two commits on top
of `5434229`: 30 files, +6,597/-381 lines, almost all in
`engine/src/nemochonk/`. Method: GitHub MCP (`list_branches`, `list_commits`,
`get_commit`, `get_file_contents`) plus a local clone diffed against the merge
base and read side-by-side with this repo's `engine/src/nemochonk/`
(branch `nemochonk-nano-95b-ADA`, HEAD `9bad4bd54`).

All performance numbers attributed to the remote branch are the author's,
from `engine/src/nemochonk/SM86_FINAL.md` / `SM86_OFFLOAD.md`. They were not
reproduced here (no sm_86 hardware, no build/run of that branch). Code claims
below are from reading the diff; unit-test names in the remote
`nc_unit_test.cpp` are cited where they exist.

Verdict key: **HAVE** = local equivalent already. **NEW** = genuinely
missing locally, portable to sm_89. **86** = sm_86/multi-GPU-specific, not
portable to single-GPU sm_89 (fragments may still be). **MIXED** = concept
present locally, remote variant has a portable sub-trick.

## Executive summary

This is not a rival engine; it is the shared NemoChonk base (GDP/DSA/MXFP4,
same `GdpWyBlock` layout and WY inversion as local — compare remote
`nc_gdp_wy_sm86.cuh:gdp::Block/factor/invert` with local
`nc_kernels.cu:GdpWyBlock/k_gdp_wy_factor/d_gdp_wy_invert`) plus an opt-in
`--split-fast`/`--placement tp4` layer for 1–4× RTX 3090 at fixed 8,704-token
context. The portable core is: (a) load-time dense re-quantization to a
DP4A-friendly Q6 plane layout, (b) two small-T dense GEMV schedules, (c) a
spare-slot live expert cache with slab-D2D warming, (d) a single-kernel
route packet with cold-ballot latent elision, (e) a grouped-KV decode
attention kernel for H=4, and (f) reclaiming idle WY scratch as decode-only
expert slots. Local is ahead on KV (host-backed streaming, prefix
checkpoints), FP8 grouped prefill (sm_89-native, better than remote BF16-TC),
elastic VMM, and CPU AVX-512. Remote is ahead on decode-side expert learning
and dense-weight bytes at T≤4.

## 1. Kernel-level tricks

### 1.1 Dense Q8 small-K GEMV — MIXED (NEW sub-tricks)

Remote `nc_q8_smallk_sm86.cuh`: `dense::compute` (virtual sub-warp lanes
L=4/8/16/32, register-resident group partials collapsed before shuffling),
`dense::fused`/`shortk` (stage all weight blocks for K=384 in registers
*before* the CTA quantizes its copy of x into shared), `dense::q8_select`
(per-shape dispatch), entry `nc_q8_smallk_sm86` (T=1..4 only, `ProducerPack`
trait honours a caller's `prepacked`/`pack_relu` flags). Weights load via
`dense::load<CS>` = `ld.global.cs.v4` streaming hint.

Local equivalent: Q8_0/K-quant DP4A GEMV
(`nc_kquant_kernels.cu:launch_kquant_gemv_t`, wired in `nc_linear` at
`nc_kernels.cu:1290`) and GDP-only Q8_0 default-on
(`nc_toggles.cuh:Sm89Toggles.gdp_q8_scope`, measured +18% tg). Local has no
virtual-lane schedule and no K=384 register-staged short-K shape; local
producer packing exists but in the *producer* kernels
(`nc_rmsnorm_f32_to_bf16(...,lat_q8)` at `nc_engine.cu:3476`,
`nc_clamped_relu2_inplace(...,sh_q8)` at `nc_engine.cu:2807`,
`k_mqa_attn_merge` `fuse_q8` at `nc_kernels.cu:3021`), not fused into the
GEMV. Remote also fuses the epilogue pack into the GEMV itself:
`k_q8_w1_pack` in `nc_kernels.cu` writes BF16 output and the next Q8_1 image
from one shared tile. Portable to sm_89 verbatim (DP4A + shuffle only).
Expected value: small single-digit % on decode dense projections; the
`shortk` shape is the interesting one for GDP K=384.

### 1.2 Load-time dense Q6_B32 / Q4-Hadamard packing — NEW (biggest kernel item)

Remote `nc_dense_lowbit_sm86.cuh`: `dense::Packed<Bits>` stores offset-binary
codes in separate lo/hi planes (uint4+uint2 per 32 weights, half scales);
`Packed::get<CS>` re-biases bytes (`+0x60606060/0x78787878`, flip sign bit)
so the *same* DP4A `compute` as §1.1 consumes Q6/Q4 directly.
`encode_weights` packs at load (mode 6 in `nc_engine.cu:Impl::pack_linear`);
Q4 path pre-rotates weights and activations with a 64-point FWHT
(`fwht`, `rotate`, `inverse8` for expansion). Dispatch in `nc_kernels.cu`
(`packed_linear`, `nc_linear`/`nc_linear_f32` `W.bits==6` branch): T≤4 →
DP4A; T>4 → `nc_dense_expand_sm86` to BF16 scratch + cuBLAS. Scope is
`--dense-quant q6all|q6trunk|q6gdp` (`nc_engine.cu:Impl::packing`): GDP
stack, shared experts, FFN, LM head — i.e. *trunk* dense too, not GDP-only.

Local: no load-time dense re-quantization to a custom layout. Dense weights
are checkpoint-native BF16/FP8/Q8_0/K-quant; the FWHT machinery exists only
for expert S_K formats (`nc_fwht64_quant_q8_1_gpu`, `nc_kernels.cu:5245`).
Portable: yes, mechanically identical on sm_89. Costs/risks: bytes/elem
0.81 (Q6 packed) vs 1.03 (Q8_0) vs 2.0 (BF16) — the win is decode bandwidth
on trunk dense matrices plus VRAM freed for expert slots (~89 MB per
slot-index across 28 layers at 3.19 MB/expert); it is lossy re-quantization
of BF16 weights, so it needs a KL/greedy gate locally before default-on.
Remote unit tests (`test_q8_block32_linear`, `test_split_q6`) prove exactness
against the packed reference, not model quality vs BF16.

### 1.3 MXFP4 grouped prefill TC — MIXED (local FP8 path is sm_89-better)

Remote `nc_mxfp4_tc_sm86.cuh`: `bucket` (one-CTA histogram + prefix scan →
16-row tiles, `small` flag), `nc_mxfp4_coalesce_v4` (T≤4 duplicate-owner
tiles), `tc<Down,Int8>` (cp.async.cg 16 B double-buffered weights+activations
in shared, `ldmatrix`, BF16 `mma.m16n8k16` after PRMT dequant `pair()`, or
INT8 `mma.m16n8k32.s8` after `lut()` biasing + `quant` Q8 activations;
`vector<>` fallback for tiles with ≤4 rows), `ExactGrouped` path (reverse
FMA order to match the scalar grouped kernel bit-for-bit), router-order
`reduce` of per-slot partials.

Local: host-built buckets/groups (`sync_and_dispatch_moe`,
`nc_engine.cu:2812`) feeding WMMA TC (`k_mxfp4_w1_tc_grouped`) and, on
sm_89, FP8 grouped GEMM (`nc_mxfp4_experts_gpu_fp8`, `nc_kernels.cu:5029`)
built on `mxfp4_x8_to_fp8_e4m3_x8` + `mma_fp8_m16n8k32_f32` +
`cp_async_cg_16` (`nc_sm89_ada.cuh:31/150/168`). On sm_89 the FP8 path
should beat remote's BF16-TC port; do not port `tc<>`. The portable ideas
are (a) device-side `bucket` (no host bucket build / pointer-task H2D on the
critical path — local builds groups on host after the router sync), and
(b) by-value `SlabMap`/`map_tiles`/`slab_tiles` snapshots so two in-flight
staging slabs can never alias a mutated host map. (a) matters only where
the host sync is already paid (split decode); in prefill it is noise
against seconds of compute.

### 1.4 MXFP4 decode — 86 (TP4 shard), fragments NEW

Remote `nc_mxfp4_decode_sm86.cuh:decode::op` is gated to I=1024
(`nc_mxfp4_decode_sm86:199` falls back to `nc_mxfp4_tc_sm86` otherwise):
that is the TP4 quarter-shard of a 4096-wide expert, called from
`nc_tp4.cuh:Tp::route` (`:365`, I=1024 hardcoded). Not a single-GPU kernel.
Portable fragments: `read_weight<Stream>` (`ld.global.cs` — streamed expert
weights are evict-first, correct hint for decode), duplicate-owner
`Local` ballot mode, coprime CTA permutation (`slot*13%40`, load-balance
skew), and fused W2 reduction (`Fuse`: lane partials → shared `parts[10]` →
one store, skipping the partials buffer + `reduce` kernel). Local decode
for T>1 already coalesces duplicates via grouped kernels
(`k_mxfp4_w1_act_grouped`), accepts atomic accumulation (deterministic
router-order partials exist behind `STRATA_SM89_DETERMINISTIC`,
`nc_engine.cu:3349`), and local `nc_mxfp4_ldcs_enabled` streaming loads
already cover the `.cs` hint. Net: HAVE, except fused-W2-reduce is a minor
launch/traffic saving not present locally.

### 1.5 GDP conv + WY + decode recurrence — HAVE

Remote `nc_gdp_wy_sm86.cuh`: `gdp::conv` (only the first CTA on the time
axis owns state; later CTAs read t−3..t inputs concurrently — chunk-parallel
conv), `nc_gdp_wy_sm86` (32-token WY chunks, `cublasSgemmStridedBatched`,
binary block inversion `invert<M>`), `gdp::recur<Fused,Rows>` (fused
gate/RMS epilogue in the recurrence kernel). Local equivalents:
`nc_gdp_wy_prefill` + `k_gdp_wy_prepare/factor/store` (identical
`GdpWyBlock`, identical `invert` template — this code is shared ancestry),
`NcGdpGate` counters fusing the gated epilogue into
`k_gdp_recurrence_128x8` (last of 8 row tiles owns it via `atomicInc`),
`k_gdp_conv1d_silu_qkv`. One check-item: local conv1d is per-channel over T;
remote `gdp::conv`'s time-chunked parallelism could help large-T prefill
conv, but local WY prefill already dominated that path in measurements
locally; treat as unverified micro-item, not a gap.

### 1.6 MQA attention — MIXED (one real gap at H=4 decode)

Remote `nc_mqa_fast_sm86.cuh`: `mqa::split<G,W>` — each warp streams
*disjoint KV rows*, one source row feeds G=4 (or 16) queries; online-softmax
stats merged by `mqa::merge`. `mqa::tiled<W,Sparse>` — cp.async double
buffer, 264-stride shared tiles, BF16 MMA with hi/lo probability-residual
split (`pair(x, x−BF16(x))`). Dispatch `nc_mqa_fast_sm86`: T>6 tiled,
T≤6 split.

Local `k_mqa_attn_tiled_tc` (`nc_kernels.cu:3048`) is the same tiled kernel
(264 stride, cp.async, hi/lo residual — HAVE). The gap is decode at H=4:
local shared-KV kernel `k_mqa_attn_mqa16` requires `(n_heads & 15)==0`
(`nc_mqa_attention:3219`), so Nano DSA layers (H=4) fall to per-head
`k_mqa_attn_split` (`nc_kernels.cu:2936`) where every head re-reads the same
K/V rows and every split block does two `__syncthreads` per KV token.
Remote `split<4,4>` reads each row once for all 4 heads with warp-shuffle
reductions only. Portable, sm_89-friendly; expected gain is a few % of
decode time (DSA-layer KV traffic quartered), more at long context where
the indexer still returns 2048 rows.

### 1.7 DSA top-k ordering — NEW (exactness, not speed)

Remote `nc_kernels.cu:k_dsa_stable` (radix threshold + ballot-ordered
scatter; ties resolved to ascending token id, deterministic across runs)
and an `ordered` branch in `k_dsa_radix_topk`, selected by `--stable`
(implied by `--split-fast`); tested by `test_dsa_ordered`. Local
`k_dsa_radix_topk`/`k_dsa_emit11` scatter via `atomicAdd` (`nc_kernels.cu:2479`,
`:2557` region) — tie order (hence the sparse set at the threshold) is
run-dependent. Local also has the stronger long-context machinery
(multi-block hist11/emit11, FP8 shortlist+rescore at `nc_dsa_indexer_topk:2693`)
that remote lacks. Port only the ordering discipline if/when local
deterministic mode is expanded beyond MoE partials. Note remote's own docs
admit `--stable` does not give exact IDs when the GPU/CPU mix changes
(`SM86_OFFLOAD.md`, live-cache section).

### 1.8 Small items in `nc_kernels.cu` diff

- `k_bf16_gemv_vec<OutT,Rows>` specialization + fused clamped-ReLU2 epilogue
  for M=4,K=3072,N≤512: micro, local split-K GEMV
  (`k_bf16_splitk_reduce`, `STRATA_SM89_BF16_SPLITK`) covers the narrow-N case. HAVE-ish.
- FP8 GEMV scale hoist (`k_fp8_block32_gemv_vec`: accumulate unscaled dot,
  multiply by block scale once): one-line rounding change; local FP8 GEMV
  applies scale per element. Micro, changes numerics order — bench before adopting.
- 5/6-row verify split to 4+rest so decode arithmetic is reused incl. LM
  head (`nc_linear` `W.tp` branch): TP4-driven; local verify is already one
  grouped batch. 86.
- `pack32` producer helpers (`nc_kernels.cuh:pack32::one/four`) threaded
  through rmsnorm/wide-read/GDP-norm kernels into per-slot Q8 workspaces
  (`GpuCtx::prepared`, `Slot::{Attn,Shortcut,Ffn,Latent,Gdp,Head,Relu}`):
  concept HAVE locally (see §1.1), remote's per-slot workspace discipline is
  tidier but not new capability.

No swizzled shared layouts and no split-K GEMM in the remote delta (grep
clean); split-K exists only as MQA `split<>` and local already has
`STRATA_SM89_SPLITK/BF16_SPLITK`.

## 2. Expert movement

### 2.1 Profile-ordered fixed residency — HAVE, with a budgeting delta

Remote: `--route-trace` + `nc_profile.py` merge traces → per-layer frequency
file; `load_moe_experts_placed` (`nc_engine.cu:1160`) stable-sorts experts by
profile count; `--fixed-slots N` / `--last-slots` / `--draft-slots` pin exact
per-layer counts (fail loudly if VRAM insufficient), `--vram-reserve-gb`
(default 1.25, presets use 0.50) reserves headroom.

Local: binary `NCEPROF1` profile with auto path/write-back
(`resolve_eprof_path`/`read_eprof_file`, `nc_engine.cu:859`), profile-ordered
assignment incl. peer interleaving (`nc_assign_vram_peer_slots`,
`nc_engine.hpp:393`). Local auto-fills available VRAM; remote's exact-count
pinning is mainly an A/B-reproducibility feature. NEW only in that narrow
sense; the 0.50 GiB reserve preset is a tuning choice, not a mechanism.

### 2.2 Live cache: spare-slot async admission + slab-D2D warm — NEW (top item)

Remote `nc_live_cache.hpp:Policy` — per-layer `prompt[]` counts (prefill),
decaying `heat[]` (halved every 128 routed rows), `last[]` recency;
`choose()` requires candidate heat ≥2, `victim()` requires candidate heat >
victim heat; `submit()` copies H2D into a *spare* slot on `copy_stream`;
`poll()` (called at the router fence in `begin_moe_routed`) publishes the
mapping only after the copy event fires — until then the old map (and CPU
miss path) stays valid. `Round` rotates the per-step budget (`--cache-budget`,
default 0; presets 16 on 1 GPU, 4 on 2) across all 28 layers instead of
starving later layers. Prefill side (`staged()`, `nc_engine.cu:1533`):
`--cache-warm` D2D-copies already-staged cold experts from the PCIe slab
into residency on the compute stream (`live::warm`, `nc_live_cache.hpp:96`)
when `warm_score = prompt + 2·heat` beats the victim by >1 — the PCIe
transfer is paid once and reused.

Local counterpart: `promote_thresh` + `expert_hits` (same /128-row halving,
`nc_engine.cu:2850`) + single in-flight LRU promotion per layer
(`nc_engine.cu:3479`): candidates are promoted after the MoE, but the victim
map is mutated *before* the copy completes (`expert_to_slot[old]=-1`,
`nc_engine.cu:3509`), guarded by a safe-timestamp cap rather than a spare
slot; decode admits ≤1 candidate/layer/step. Local cold-staged prefill
experts (`nc_engine.cu:3361`) are evaluated and discarded — no slab→resident
reuse. So: learning-during-decode exists locally, but (a) spare-slot
publish-on-ready, (b) heat-gated victim choice, (c) rotating cross-layer
budget, and (d) slab-D2D warming are all genuinely missing. Remote's own
numbers bundle several effects (`SM86_FINAL.md`: 1×3090 75.78 → 103.70 tok/s
first→repeat with budget 16; 2-GPU TTFT@2048 1.63 s frozen → 1.13 s live) —
directionally credible for (d)+(a), not attributable to one mechanism.
Constraints to copy with it: never combine mutable placement with reclaim
(fenced in `load_local`), cache state survives `reset_state()` (session
pollution — local would want to scope this), exactness requires
`--freeze-cache`.

### 2.3 Staged prefill slabs — HAVE, three sub-deltas

Remote `staged()`: 2 slabs × `--stage-batch` experts (default 48 ≈ 153 MB),
H2D straight from the portable-registered host arena on `copy_stream`,
`cudaStreamWaitEvent` ping-pong on `used[b]/ready[b]` events, resident
launch first, cold slabs via device-side `mx::slab` with by-value `SlabMap`,
single router-order `reduce` at the end (no atomics).

Local: 2 ping-pong buffers (`cold_stage_slots` = 32 MiB/expert-size clamp
4..32, `nc_engine.cu:4465`), PCIe-bandwidth-probed enable/min-T
(`nc_engine.cu:4411`, measured comment: 26.8 GB/s host → pp 3196 @32k),
`ev_cold_copy/compute` events, grouped/TC/FP8 execution. Deltas worth
taking: (i) local cold path always bounces through a pinned staging buffer
(`memcpy(h_cold_stage, host_arena_p…)` at `nc_engine.cu:3379`) even though
the arena is pinnable and the promotion path already copies direct
(`nc_engine.cu:3511`); remote copies direct from the registered arena.
(ii) Slab size is a knob remotely (`--stage-batch 1..48`, presets use 4
with chunk 256 for decode-oriented runs, 48 default) vs fixed 32 MiB
locally — on the 24 GB 4090, trading ~7 slots/layer for a 48-expert slab is
a real tuning axis for long-prefill. (iii) By-value map + device bucket
(§1.3). The pipelining structure itself is equivalent.

### 2.4 Route packet + early CPU start — MIXED (one kernel-level saving)

Remote `nc_prefetch_sm86.cuh:ahead::publish`: one kernel writes ids, weights,
(packed next-layer predictions, §5) and the BF16→F32 latent into a mapped
pinned packet; a warp ballot over the residency map elides the latent copy
entirely for a single all-hot row (`skip_hot` in `begin_moe_routed`,
`nc_engine.cu:1652`). `begin_moe_routed` then synchronizes once, builds CPU
groups for misses only, starts the CPU pool, submits any live-cache
admission, and only then launches hot GPU work.

Local `sync_and_dispatch_moe` already does the structural equivalent:
single contiguous D2H (`h_router_d2h`: ids+wts+latent, `nc_engine.cu:2784`),
event-only sync (`ev_router`, queued while mixer/shared run — strictly
better overlap than remote's full `cudaStreamSynchronize`), async CPU start.
Missing locally: (a) fused BF16→F32 conversion inside the publish kernel
(local runs `nc_bf16_to_f32` as its own kernel before D2H), and (b) the
cold-ballot that skips the latent D2H on all-hot decode rows. Both are
small per-layer latencies ×28 layers/token; (b) is the cleaner win and
composes with KCOPY mapped packets.

### 2.5 CPU expert path — HAVE (local ahead)

Remote `--cpu-q8`: `pack_cpu_q8`/`dot_cpu_q8` (`nc_cpu_mxfp4_avx2.cpp:155/201`)
quantize activations per 32-block once and decode each packed weight row
once for up to 8 rows via `vpmaddubsw`+`vpmaddwd`, gated on a stable-order
`partial_` accumulation (`CpuMxfp4Pool(stable,q8)`, `nc_cpu_mxfp4.cpp`).
Local already shares one weight decode across ≤8 rows
(`nc_mxfp4_row_multi_tok_avx2_impl`, `nc_cpu_mxfp4_avx2.cpp:168`), has the
Q8_1 quantizer (`nc_quant_f32_to_q8_1_avx2_impl:217`), fused
relu+quant epilogues, thread pinning, and an AVX-512 tier measured
1.35–1.45× AVX2 on the bench host. The int8-dot variant is an alternative
worth a micro-bench only on AVX2-only hosts; not a gap on this machine.

### 2.6 WY-arena reclaim (decode-only borrowed slots) — NEW, small

`--reclaim-prefill` (`nc_split_policy.hpp:SplitArena`, `Impl::phase`
`nc_engine.cu:599`, borrowed-slot wiring `:3124-3151`): WY workspace and
staging slabs are idle during decode, so they are aliased as extra expert
slots (`pool.borrowed`, `decode_map` with ids 512+j) holding the
next-hottest experts (`refill` = profile order past `vram_slots`,
`load_moe_experts_placed:1167`); entering prefill reloads/fences them.
Sizing reality check: `wy_bytes = ceil(Tmax/32)·48·389,636 B` — at chunk
1024 ≈ 0.60 GB ≈ +6 slots/layer; at 256 ≈ +1–2. Local elastic VMM borrows
in the opposite direction (expert chunks → KV, `nc_elastic.hpp`). The idea
is genuinely absent locally and free of new allocation, but the marginal
experts are the ~150th–160th hottest, so hit-rate gain is small. Medium
complexity (phase fences), low-medium payoff. Incompatible with mutable
live cache (enforced at load).

## 3. KV cache strategies

Remote delta adds nothing here — and that is the finding. The sm_86 presets
cap context at 8,704 tokens (`SM86_FINAL.md`) with plain device KV
(`nc_engine.cu:2814` allocations sized by `opts.max_ctx`; no host-backed
path in the diff). The one KV-adjacent mechanism is `live_pos`: a
device-resident position pointer read by the DSA/KV-append kernels
(`k_kv_cache_append`/`k_dsa_indexer_scores` `live` parameter in
`nc_kernels.cu`, `nc_dsa_indexer_topk(...,live,capacity,stable)`) so
captured step graphs stay valid across positions. Locally, segment graphs
are keyed by position regime instead (`nc_engine.cu:3719` area,
`seg_graphs` slots) and local has everything remote lacks: host-backed
VMM streaming beyond `--kv-resident` (`nc_elastic.hpp:132`
`nc_vmm_chunk_new_host`), borrowed-chunk elasticity, prefix checkpoints
with provable invalidation (`NcPrefixKvTracker`, `PrefixCheckpoint`,
`save_prefix_checkpoint`, ring of 8), and full session save/restore.
Verdict: local strictly ahead; `live_pos` is a micro-pattern to revisit
only if graph recapture at regime boundaries ever shows up in profiles.
Multi-session: remote expert/learned state deliberately survives KV reset
(`SM86_OFFLOAD.md` live-cache section) — a behavior local should *not*
copy for session isolation.

## 4. Prefill pipeline structure

- Chunking/gating: remote `--chunk` 64..4096 with `--stage-min` gating slab
  staging per chunk and a device-side bucket per chunk. Local: PCIe-probed
  `cold_stage_min_t` (32/1024 by link speed) — more adaptive, equivalent role.
- Overlap: remote `--split-pipe` (3-GPU only) copies streams stage-to-stage
  with `consumed` events so the source buffer frees early
  (`forward_tokens`, `nc_engine.cu:3364`), plus the environment knob
  `CUDA_SCALE_LAUNCH_QUEUES=4x` without which the third GPU didn't overlap
  (driver submission-queue depth — worth remembering for local multi-GPU,
  irrelevant single-GPU). 86.
- Graphs: remote `--split-segments` captures per-block GDP-only segments
  outside routing (`forward_tokens:3429`), and full-step graphs for fully
  resident decode. Local `seg_graphs_on` does the GDP-segment version
  (`nc_engine.cu:3726`). HAVE.
- Router/attention/FFN overlap: remote split-fast actually synchronizes
  the whole stream at the router fence (§2.4) — local's `ev_router`
  pipelining (router queued, shared FFN runs during host planning,
  `queue_moe_shared`) is the better structure. Remote wins only the
  packet-elision micro-item.
- MTP floor: `--mtp-floor F` (`draft_allowed`, `nc_split_policy.hpp:22`;
  TP4 probability from a fused argmax-confidence kernel in `nc_tp4.cuh`):
  skip drafting when top-1 probability < F. Local `mtp_adaptive` (EMA depth)
  is a different signal; per-step probability gating is NEW but remote's
  own data is mixed (helped 2048-token TP4, hurt 512/8192,
  `SM86_FINAL.md`). Low priority.

## 5. Genuinely new ideas (no local counterpart)

1. **Expert-id hint lookahead** — `forward_tokens` hint block
   (`nc_engine.cu:3394`): before the current MoE runs, the *next* layer's
   shortcut+router is evaluated on current streams and the predicted top-10
   (ids + sigmoid-mass scores, `ahead::Packet.predicted/score`) is published
   to an embedding callback (`NcEngineOpts::hint_sink`, ahead=1|2). Honest
   limitation, stated in `SM86_OFFLOAD.md`: the engine does not move experts
   on hints ("Neither speculative DMA nor speculative CPU warming is
   enabled") — the consumer is hypothetical. The port-worthy version is
   ours to invent: feed hints into the live-cache submit path (§2.2) so
   predicted cold experts copy during the current layer. Accuracy is
   unmeasured anywhere in the branch (the future router sees pre-update
   hidden states) — this is the highest-variance item in the report.
2. **NCV1 control-vector projection** — HEAD commit only:
   `k_cvec_project` (`nc_kernels.cu`) subtracts scaled basis projections
   from the wide-residual streams after every wide write
   (`BlockWeights::project_streams`, `NcEngine::Cvec::read` in
   `nc_engine.cu`; flags `--cvec/--cvec-scale/--cvec-layers`). This is
   activation steering, not a perf feature (it costs FLOPs and changes
   outputs by design; opt-in, no basis file ships in the repo). Trivially
   portable, zero expected speed impact — listed for completeness because
   it is the branch's only entirely new *capability* axis.
3. **Spare-slot publish-on-ready admission** (§2.2) and **WY-arena reclaim**
   (§2.6): new mechanisms, covered above.
4. **Device-side expert bucketing with by-value slab maps** (§1.3): new
   host-sync-removal mechanism, moderate value.

## 6. sm_86 / multi-GPU-only (not portable to single RTX 4090)

- `nc_tp4.cuh` (705 lines): four `NcEngine` rank objects, per-rank graphs
  (45 each: 6 widths × 5 regimes + draft offsets), parked worker threads
  with rendezvous-before-launch, `Tp::route` using the I=1024 decode
  kernels, MTP commit/rollback over GDP histories (`tp::commit`).
- `nc_butterfly_sm86.cuh`: two-hop peer exchange fusing all-gather + wide
  write + both readers + Q8 pack, with `st.release.sys`/`ld.acquire.sys`
  epoch flags; `nc_tp_rsag.cuh:reduce_scatter_gather` (recursive-halving
  RSAG, BF16/FP32 wire); `nc_tp_transport.cuh:probe` (forked, timeout-killed
  peer-access probe — the *pattern* of not trusting a driver probe that can
  hang is worth noting for `--peer-device` robustness, nothing more).
- `nc_safetensors.hpp:select_rank` quarter-slicing at read time.
- `--split-pipe`, `CUDA_SCALE_LAUNCH_QUEUES`, 2–4 GPU presets and their
  measured claims (2×3090 ≈173 tok/s, 3× ≈188, TP4 ≈346 decode,
  `SM86_FINAL.md`) — context only; they say nothing about single-GPU sm_89.

## Top 5 opportunities for RTX 4090 sm_89 (ranked by expected impact)

| # | Item (remote cite) | Class | Expected impact | Risk/effort |
|---|---|---|---|---|
| 1 | Live-cache spare-slot admission + slab-D2D warm + rotating budget (`nc_live_cache.hpp:Policy/Round/warm`; `staged()`/`begin_moe_routed` in `nc_engine.cu`) | NEW | Decode: converts repeat CPU misses to residents without stalls; prefill: slab transfers reused. Remote bundles claim +37% first→repeat decode (1×3090) — realistic local delta over existing promotion: ~5–15% on cache-friendly/multi-turn traffic, plus TTFT gains on repeat prompts | Medium effort (new map discipline); must fence vs elastic VMM + session reset; exactness needs freeze mode |
| 2 | Dense Q6_B32 load-time packing for trunk+GDP+head (`nc_dense_lowbit_sm86.cuh:Packed/nc_dense_lowbit_sm86`; `Impl::packing/pack_linear`) | NEW | Decode dense bandwidth −60% vs BF16 on affected matrices; freed VRAM → more expert slots. Plausible mid-single to low-double-digit % decode, model-wide | Lossy: needs KL/greedy quality gate; prefill expand+cuBLAS path must not regress 3400 tok/s |
| 3 | Route-packet elision: cold-ballot skip of latent D2H + fused BF16→F32 publish (`nc_prefetch_sm86.cuh:ahead::publish`; `skip_hot` in `begin_moe_routed`) | MIXED | Small per-layer fence latency ×28 layers/token; a few % decode | Low effort on top of existing single-D2H/KCOPY paths |
| 4 | Hint-driven speculative promotion (consumer we would write for `hint_sink`/`ahead::Packet` predictions) | NEW idea, unproven upstream | Potentially hides ~130 µs/expert PCIe copies under prior-layer compute; could rival #1 on miss-heavy decode | HIGH uncertainty: prediction accuracy unmeasured even by the author; depends on #1's spare-slot machinery existing first |
| 5 | H=4 grouped-KV decode attention (`nc_mqa_fast_sm86.cuh:mqa::split<4>`) | NEW kernel | Quarters DSA-layer KV traffic at decode (local H=4 falls back to per-head split); ~1–3% decode, growing with context | Low-medium effort; must handle local Q8_0 KV types + host-backed KV pointers |

Just below the cut: WY-arena reclaim (+1–6 slots/layer decode-only, §2.6),
device-side bucket/by-value SlabMap (§1.3b), direct-from-pinned-arena cold
staging + tunable slab size (§2.3), stable DSA ordering (§1.7, exactness
only), MTP probability floor (§4).

## Could not verify

- Any remote performance number (no sm_86 rig here; branch not built/run).
  `SM86_FINAL.md` numbers are single-run observations the author flags as
  such; treat as claims, not measurements of record.
- Hint prediction accuracy and whether hints, if consumed for promotion,
  would beat the live cache's reactive admission. No consumer exists
  upstream to measure.
- Quality impact of `q6all` dense re-quantization on the actual Nano
  checkpoint (remote tests check kernel exactness vs the packed reference
  only; no KL/greedy-vs-BF16 gate in the diff).
- Whether remote `gdp::conv` time-chunking beats local conv1d at large T
  (local WY path likely masks it; not measurable from source).
- `CUDA_SCALE_LAUNCH_QUEUES=4x` scope: documented only as an env var for
  the 3-GPU case; whether it affects 1–2 GPU submission is unstated.
- NCV1 basis provenance: no `.ncv1` asset or generator in the repo; the
  feature is inert without an external file.
- Whether the remote branch compiles for sm_89 as-is (kernels use only
  sm_80+ features — cp.async, `mma.m16n8k16`, `ld.global.cs`,
  release/acquire sys ops — but this was verified by reading, not building).

## Appendix: remote delta file inventory (5434229..5876228)

New: `nc_butterfly_sm86.cuh`, `nc_dense_lowbit_sm86.cuh`, `nc_gdp_wy_sm86.cuh`,
`nc_mqa_fast_sm86.cuh`, `nc_mxfp4_decode_sm86.cuh`, `nc_mxfp4_tc_sm86.cuh`,
`nc_prefetch_sm86.cuh`, `nc_q8_smallk_sm86.cuh`, `nc_live_cache.hpp`,
`nc_split_policy.hpp`, `nc_tp4.cuh`, `nc_tp_rsag.cuh`, `nc_tp_transport.cuh`,
`nc_tp_bench.cu`, `nc_tp_probe.cu`, `nc_profile.py`, `SM86_FINAL.md`,
`SM86_OFFLOAD.md`. Modified: `nc_engine.cu` (+1332), `nc_kernels.cu` (+549),
`nc_engine.hpp`, `nc_kernels.cuh`, `nc_main.cpp`, `nc_cpu_mxfp4.cpp/.hpp`,
`nc_cpu_mxfp4_avx2.cpp`, `nc_safetensors.hpp`, `nc_unit_test.cpp`,
`CMakeLists.txt`, `README.md`.
