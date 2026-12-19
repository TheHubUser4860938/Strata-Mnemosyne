# NemoChonk sm_89 — complete remaining backlog + build plan (2026-12-19)

Status of prior plan (2026-12-18 research doc §3): items 1 (Q1-C analytic
sizing), 4 (h split retune, e sampling cap 4096), 6-cheap (d group sort)
DONE. Item 3 (Q1-D weighted slots) DONE as opt-in, measured NEGATIVE
(hit% 71 vs 75 uniform), default-off. Everything else below is still open.

## Complete list of what remains to build

| # | Item | Source | Expected gain (sm_89, batch=1) | Risk |
|---|------|--------|-------------------------------|------|
| R1 | Step-0 allocation-gap measurement (Σrequested vs `cudaMemGetInfo` delta vs placement totals; replace guessed 768 MiB allowance with measured value) | Research §1.5 step 0 | Decides R2/R3 scope; may itself free slots if allowance overshoots | None (logging) |
| R2 | Bump arena for scratch block (~50 `dev_alloc`s, `nc_engine.cu` scratch region) | Q1-A (partial) | Small: rounding waste only (~50 allocs) | Low |
| R3 | Bump arena for static weights (upload helpers) | Q1-A (full) | +3–11 slots/layer if R1 gap confirms 0.3–1.0 GiB fragmentation | Medium (many sites, alignment ≥512 B, no individual frees) |
| R4 | VMM static arena (Q1-B) | Research §1.5 | Subsumes R2/R3 + deterministic sizing | Medium; only if contiguity binds |
| R5 | DSA indexer FP8 shortlist + BF16 rescore (c2) | Research §2c | ~−48% indexer traffic at 262k ctx (~2% decode), ~0 at 32k; prefill scorer 1.3–1.7× est. | Medium; gate on recall@4096 + paired KL ≤0.008. NEVER direct FP8 |
| R6 | Full device sampling (e2): device top-4096 selection so top_p<1/top_k>0 never takes the 1 MiB host fallback | Research §2e | Removes rare 0.2–0.5 ms host stalls; only matters if fallback fires (measure first) | Low–medium |
| R7 | Deterministic grouped W2 (b): per-route partials + fixed-order reduce for grouped paths (WMMA/FP8/k-quant), scratch-gated | Research §2b | Reproducibility/bit-identical greedy, not speed (~126 MiB scratch at Tmax=4096) | Medium |
| R8 | Stream-K / persistent grouped MoE prefill (d-full) | Research §2d | Unknown; cheap version already shipped | High; only with profile evidence |
| R9 | Counting-sort device dispatch (a) | Research §2a | Unisolated in literature | High; DEFERRED |
| R10 | ReplaySSM GDP verify cache (f) | Research §2f | <1–2% at batch=1/T≤4 by its own regime | DEFERRED |
| R11 | Piecewise CUDA graphs w/ kernel-node patching (g) | Research §2g | Dominated by existing keyed graphs | DEFERRED |
| R12 | Weighted slots default-on | Q1-D | Measured negative live; stays opt-in | Closed (negative) |
| R13 | Split-KV FlashDecoding beyond retuned split counts (h-full) | Research §2h | Split retune (128) shipped; persistent decode is R8-class | Low priority |

Measured negatives, closed (do not revisit without new evidence): AVX-512
dots (0.50× AVX2), shared-expert FP8 (KL 0.080), MTP Q4_0 (acceptance
0–2%), dense-Q8 `all`/`HEAD` scopes (KL 0.014–0.017), naive FP8 prefill
(KL 0.0146), weighted slots (above).

## Build plan (execute in order; gate after every phase)

Debugging pass after each phase = systematic-debugging loop: reproduce/
measure before claiming, root-cause any failure before fixing, compare
against the working reference (prior binary / `STRATA_SM89_FAST=0`).
Verification gate per phase = build (sm_89 + multiarch where kernels
change), `nc_unit_test`, PTXAS 0-spill where kernels change, paired-KL
vs oracle (gate 0.008), bench pp/tg at 8K/32K, settings-register regen
(`--check` exit 0), whole `tools/check` attribution before merge.
New features opt-in until measured (AGENTS.md); default path unchanged.

- **Phase 1 (R1): step-0 measurement.** Log Σrequested, MemGetInfo delta,
  analytic allowance, slots. Replace 768 MiB guess with measured gap if
  stable. Debug pass: if gap unstable run-to-run, root-cause (desktop
  processes vs fragmentation) before touching sizing.
- **Phase 2 (R2): scratch bump arena**, `STRATA_SM89_ARENA=1` opt-in.
  Verify slots delta + pp/tg parity + KL. Default-on only if slots ↑ and
  parity holds.
- **Phase 3 (R3/R4): weights arena** sized by Phase-1 data; VMM only if
  contiguity binds. Same gates + load-time check.
- **Phase 4 (R5): FP8 indexer shortlist** `STRATA_SM89_IDX_FP8=1` opt-in.
  Gates: recall@4096 ≥99.9% vs BF16 top-2048, paired KL ≤0.008 at 128k,
  decode gain at 262k. Fail → stays off, documented.
- **Phase 5 (R6): device sampling.** First add fallback counter; build
  device top-k only if counter shows real firings at recommended settings.
- **Phase 6 (R7): deterministic grouped W2** under existing
  `STRATA_SM89_DETERMINISTIC`. Gate: bit-identical greedy across restarts
  (the test the batched-only mode currently fails).
- **Deferred (R8–R11, R13):** revisit only with profile evidence.

Research refresh (primary sources) runs in parallel:
`docs/benchmarks/2026-12-19-nemochonk-remaining-backlog-research.md`.
Code review (Standards + Spec axes vs `memory-core`) appended on receipt.

## Code-review appendices (2026-12-19, vs memory-core)

Standards axis (hard): neutral items (L2 arena, MaxL1) default-on without
measured speedup; several commit bodies omit GPU/workload for numbers;
no tools/check evidence in Phase 3/4 commits; magic 4096 + duplicated
MaxL1 getenv blocks; env re-parsing at 20+ sites. Spec axis (hard):
deterministic x Split-K partials race (FIXED Phase 5: deterministic
forces splits=1); weighted-slot gain unnormalised (FIXED: per-byte gain)
and telemetry stored uniform value (FIXED: stores mean when weighted);
Q8-head/MTP-Q4 scopes broader than names (opt-in only, documented);
sampling device-topk still missing (Phase 5 R6); group-cap sweep missing
(R8-class, low priority); PTXAS guard = tools/check_cuda_spills.py +
engine/src/nemochonk/tools/check_ptxas_spills.py (verify wiring in
tools/check during Phase 6 gate).

## Phase 1 result (step-0 measurement, RTX 4090)

total=24109MiB free=10740MiB requested=11032MiB gap=2337MiB
allowance=768MiB reserve=800MiB avail=9940MiB (111 slots).
Root cause of slot limit: free-based avail binds, not analytic. Gap =
context+VMM+fragmentation+external. Arena upside must be measured by
free_b delta after Phase 2, not assumed from gap.

## Execution results (2026-12-19, Phase 5)

- R1 step-0 DONE: gap 2279-2337 MiB (context+VMM+fragmentation+external);
  free-based avail binds, allowance non-binding. Env override
  STRATA_SM89_VRAM_ALLOWANCE_MIB added for A/B.
- R2/R3 arena DONE-as-experiment, NEGATIVE: chunked v1 slots 112->100
  (64MiB chunk tails); hybrid v2 (large exact, small bump 256MiB) 113 vs
  112 = jitter. Driver packing already efficient; gap is not
  fragmentation. STRATA_SM89_ARENA stays opt-in/off. Reopen only as R4 VMM
  for determinism, not for recovered bytes.
- R6 sampling DONE (bounded): cap 4096->32768 (buffers+reserve unified on
  MAX_CAND), semantics-identical when count fits; fallback counter logged.
  Full device renorm port deferred until counter shows real firings.
- Review fixes DONE: deterministic forces splits=1 (race confirmed by
  reading k_mxfp4_w2_accum_batched:3373-3375; verified greedy-identical
  across restarts with SPLITK=4); weighted-slot gain normalised per byte
  (exact integer cross-multiply, zero-gain skipped); weighted telemetry
  stores mean slots.
- R5/c2 DEFERRED with trigger: research verdict CONDITIONAL GO only for
  >=128k decode (est. ~2% decode, -279MiB idx VRAM). Needs gather-rescore
  kernel + recall@4096 harness + 128k paired-KL gate (any failure = stays
  off). Revisit when 128k decode profile shows indexer-bound. Direct FP8
  permanently NO-GO (indexer not FP8-trained).
- R7 deterministic grouped: NO-GO as perf item per refreshed research
  (GO only on reproducibility requirement; batched path covers decode).
- R9/R10/R11 confirmed NO-GO/defer by refreshed primary-source research.
- PTXAS gate exists (engine/src/nemochonk/tools/check_ptxas_spills.py +
  tools/check_cuda_spills.py) but is not wired into tools/check steps;
  wiring touches check snapshots - follow-up, manual gate re-run recorded
  in Phase 3/4 program. This phase changed no kernel bodies (host launcher
  + allocation paths only), so prior 0-spill evidence stands.

## Phase 6 execution results (2026-12-19, continued build)

- Group-cap sweep DONE: TC cap 16 clearly worse (pp8192 1821 vs ~2650);
  32/64/128/256 within noise. Default 64 confirmed. Env hooks
  STRATA_SM89_GRP_CAP_TC / _BASE added (defaults unchanged).
- 128k KL/PPL testing DONE (new --prompt-file/--ids-file/--dump-prompt-ids
  CLI; exact Tekken ids via engine tokenizer; corpus = repo docs+code,
  501440 ids). KL opt-vs-FAST0 PASS all cuts (gate 0.008, argmax equal):
  32k 5.2e-04, 64k 3.0e-03, 96k 4.9e-07, 128k 4.7e-08 (ref-repeat jitter
  floor 3.6e-08). Single-token PPL at cuts (indicative; KL is the gate):
  ref mean-PPL 11.28 vs opt 12.15, driven by one surprising token at 64k
  (NLL 7.27 vs 7.62); cuts 96k/128k NLL=0 both configs.
- c2 shadow DONE: recall@4096 = 1.00000 mean AND min over 896 decode calls
  at 128k (in-register E4M3 quantize scorer, STRATA_SM89_IDX_FP8_SHADOW=1).
- c2 real path DONE (STRATA_SM89_IDX_FP8=1, default off): append-time FP8
  dual-write + FP8-cache scorer + multi-block radix top4096 + BF16
  gather-rescore + remap; session restore requantizes from BF16 cache (FP8
  cache not serialized). First version (single-block radix) tg -16% at
  128k; root-caused to serial radix scan, fixed with multi-block 11-bit
  radix: tg 71.9-73.2 vs BF16 73.3-74.3 (parity), pp unchanged. KL vs BF16
  path 2.6e-08 PASS, greedy 192 tokens identical. Slot cost at ctx524288
  ~-4 slots. Verdict: recall-verified BF16-rescore, perf-neutral at 128k in this deployment;
  stays opt-in/off. Revisit if >=256k decode becomes vehicle.
- PTXAS gate re-run on current tree: PASS (116 sm_89 instances, 0 stack,
  0 spill stores/loads incl. new c2 kernels). Wiring into tools/check
  steps remains follow-up (step-list/snapshot changes); gate script is
  engine/src/nemochonk/tools/check_ptxas_spills.py over a
  NEMOCHONK_PTXAS_VERBOSE=ON build log.
- Debugging note: nc_unit_test segfaulted once when serve held the GPU
  concurrently; clean rerun passes. Always stop serve before GPU tests.

## Phase 7 execution results (2026-12-19, sweeps + deletions + cleanup)

- Promote sweep: 1/2/3/4/6 @32k and 2/3/6 @128k all within noise
  (tg 75-79 @32k, ~74-75 @128k). Keep --promote 3.
- Chunk sweep @32k: 4096 (130 slots, tg 81.0, pp 2475) / 8192 (109
  slots, tg 78.8, pp 3123) / 16384 (67 slots, tg 71.5, pp 3612).
  Keep 8192 for decode-focused serve.
- Profile: nsys absent; ncu ERR_NVGPUCTRPERM (admin counters). Stream-K
  deferred - no profile evidence obtainable without admin change.
- lm_head Q8 head-only (output.weight): scope bug fixed (HEAD previously
  converted every BF16 linear). KL vs FAST0 PASS 32k 0.00148 / 128k
  5.8e-08 / adversarial <=4.2e-06. Back-to-back tg +8% (83.4 vs 77.3),
  slots 118 vs 110. Now DEFAULT (opt out STRATA_SM89_DENSE_Q8_HEAD=0).
- Measured negatives DELETED: weighted slots, shared-expert FP8
  (pack+dispatch+kernels), MTP Q4_0, dense-Q8 mode2/all scopes (both
  upload paths), hybrid bump arena, FP8 shadow scorer. Settings
  register regenerated. Post-deletion bench parity: tg 82.6/83.8 @32k
  (was 83.2/83.6), slots 118 - default path unchanged.
- Cleanup (code-review driven): MaxL1 env parse deduped to one helper;
  nc_main file-read deduped; session-restore FP8 requantize deduped to
  one lambda; "exact" overclaim wording corrected (recall-verified).
- PTXAS gate PASS post-deletion: 110 sm_89 instances, 0 spills.
- Code review (Phase 6, two axes): standards hard items = commit
  bundling, no tools/check/HIP evidence in commit, doc numbers lacking
  hardware; spec hard items = 262k gate unmet (c2 stays off), PTXAS not
  wired into tools/check, prefill FP8 absent (decode-only by design),
  single-token PPL partial, BASE-cap unswept. Shadow-scorer and
  scorer-clone duplication addressed by deletion/dedup above; templated
  scorer merge is an architecture candidate (see HTML report).

## Phase 8 execution results (2026-12-19, toggles registry + nb fix + templated scorer + 262k)

- #2 Sm89Toggles registry DONE: nc_toggles.cuh parses all 19
  STRATA_SM89_* sites once into a frozen struct; startup print verified
  (defaults and FAST=0 both resolve correctly); bench parity tg@32k
  81.3/83.2 (was 82.6/83.8). No getenv("STRATA_SM89_*") remains outside
  the parser.
- #4 nb cap FIXED: hardcoded 82 (RTX 3090 SM count) replaced by
  cudaDevAttrMultiProcessorCount (128 on RTX 4090) inside a new
  DsaTopkLayout struct owning all topk_scratch offsets. hist11/emit11
  are grid-stride so coverage was never truncated; blocks were simply
  fewer than SMs. tg@262k parity (79.0 vs 78.8 mean, different reserve
  arms) - safety/clarity fix, no speed claim. KL@262k vs pre-change
  1.0e-07 PASS.
- 262k testing ADDED (going forward): KL opt-vs-FAST0 PASS 1.3e-07
  (argmax equal, next-token NLL 0 both); FAST0 pp@262k 1329 vs opt
  1593-1618 (+20% from FAST set). c2 tg@262k parity (78.5 vs 78.8,
  slots -4) - stays off; spec 262k gate closed with data. NOTE: FAST=0
  @262k needs --vram-reserve-gb 2.75 (BF16 dense leaves no room for KV
  map growth past 196608; bench@262k is slot-jitter fragile).
- #1 Templated scorer DONE: k_dsa_scorer<SRC> replaces vec/fp8cache/
  rescore clones (one body; BF16+Gather LDG.E.128, FP8 64-bit+dequant
  traits preserved). TC prefill scorer untouched. PTXAS PASS all 3
  instantiations (109 instances total, 0 spills). KL@128k vs
  pre-refactor: BF16 2.7e-08, FP8 2.1e-08 PASS; FP8 greedy identical.
- Model/PR research (background agent): docs/benchmarks/
  2026-12-19-nemochonk-model-pr10138-research.md. Local params.json:
  dsa.fp8_indexer=true, wq_b FP8-block-quantized in checkpoint
  (qscale_weight present) - engine dequantizes at load; BF16 rescore
  design remains the safe form. PR#10138 HEAD 2215db7 via REST (no gh
  token): load-time FP8 conversion KL 1.8e-3 -> 7.5e-5 on 4090 in PR.
- Category-list audit (done = in code+measured; see final report):
  Cat1 mostly done (SMEM<=48K measured max 41.5K, MaxL1, no mbarrier,
  no cuBLASLt FP8). Cat2: PTXAS gate done (manual), uint4/unpack done,
  DLTO/uniform-regs/ILP-systematic/GDDR-sweep NOT done; global
  --use_fast_math IS used by CMake (contra the list's advice, with
  documented finite-math exception). Cat3: FP8 mma done, Split-K done
  (neutral/off), Stream-K/swizzle/Marlin/warp-spec NOT done, access
  window + ldcs done. Cat4: router warp topk, MTP dedup inherent,
  fused W1+ReLU2, WY-TC done; counting-sort/ReplaySSM/deterministic
  grouped/MLI/full renorm sampling NOT done (first three researched
  NO-GO/defer). Cat5: VMM KV+elastic done (static arena not), stream
  priorities/hugepages done; zero-copy dual-path, ADAPT_OVERLAP,
  megakernel, io_uring, thread pinning, locked clocks, connection
  tuning NOT done; CPU_MISS_MAX_M reserved-unimplemented.

## Phase 9 execution results (2026-12-19, remaining-items sweep)

- Multi-stream >50KB SMEM: closed by measurement - PTXAS max SMEM over
  all sm_89 instances is 41.5 KB (Phase 8 gate), so concurrent
  compute+copy kernels cannot hit the 1-CTA/SM cliff.
- M-threshold FP8 dispatch: measured pp512 FP8 on/off identical
  (564.5 vs 561.7 rep2), pp2048 FP8 +4..33% (rep variance). FP8 never
  loses >=512; existing T>=32 grouped gate stands. Closed.
- cp.async stages sweep pp8192: 2/3/4 within noise (pp rep2
  3185/3122/3083). Default 3 stands; wave-gating unnecessary. Closed.
- CUDA_DEVICE_MAX_CONNECTIONS=32: tg 84.2/86.2 vs default 88.9/82.9 -
  noise. Closed.
- DLTO: tested, REJECTED. -dlto conflicts with CMake -gencode sm_89
  (needs code=lto_89; CMake 4.4 rejects 89-dlto arch), forces PTX JIT
  at load, device code dominated by nc_kernels.cu. Option removed,
  verdict recorded in CMakeLists.
- Thread pinning (STRATA_SM89_THREAD_PIN=1, pool workers -> physical
  cores): tg@128k 80.2/83.1 vs off 80.4/81.0 - neutral, opt-in/off.
- Sampling fallback counter in live serve log: 0 firings. Full device
  renorm port unnecessary at recommended settings. Closed.
- Still deferred with triggers: Stream-K / CTA swizzle / warp
  specialization / MLI overlap / zero-copy dual-path PCIe (all need
  ncu profile evidence; counters blocked by ERR_NVGPUCTRPERM, locked
  clocks need root - both admin actions on the user side); DA-MoE
  (group-cap sweep showed insensitivity); CPU_MISS_MAX_M crossover
  (needs per-M timing data); io_uring loader (load is 15-18 s, solved
  enough); Marlin layout N/A (checkpoint is native MXFP4-packed).
- GDDR/EDC: same-config bench repeats across this program stay within
  ~±3% - no throttling evidence. Uniform-register audit: SASS UR*
  instructions present in binary (cuobjdump count recorded in session);
  systematic UGPR budgeting not done (profile-gated, low expected value).

## Phase 10 execution results (2026-12-19, profile attempt + swizzle experiment)

- CTA panel swizzle (STRATA_SM89_SWIZZLE=G on grouped W2 FP8): measured
  neutral at G=4/8/16, pp8192 and pp32768 (all within rep noise).
  DELETED (reverted before commit; tree clean).
- ncu profiling (sudo granted, command-scoped ncu/nvidia-smi):
  * Works on nc_unit_test and on the engine with a single metric
    (gpu__time_duration.sum, pp512): k_mxfp4_w2_fp8_grouped<3,128>
    one launch = 16.32 ms, grid (6,119,1) = 714 blocks.
  * Multi-metric replay on grouped kernels HANGS at 0% repeatedly
    (pp2048/pp8192, 4-7 metrics) and destabilized the session
    (load avg >10). Do not retry multi-metric ncu on this engine
    without first isolating why (suspect launch-serialization vs
    engine stream/event graph; minimal-metric path works).
- Stream-K verdict from launch arithmetic (no full profile):
  W2 grouped grid = 6 tiles x ~119 groups = 714 blocks; ~12.8 KB smem
  and ~100 regs/thread (ptxas) -> ~5 blocks/SM resident -> ~640
  concurrent. 714 blocks in ~1.1 waves with per-group token counts
  varying 4..190 -> tail imbalance is token-count-driven, which
  classic K-flattening Stream-K does NOT fix; the right shape is
  persistent work over (group x token-tile) units or host-side
  splitting of long groups into <=64-token sub-groups. Expected
  recoverable: roughly 10-20% of W2 grouped time in tail-heavy
  chunks, ~3-8% end-to-end pp (estimate, unprofiled). DEFERRED until
  a stable profiling path exists; BN=64 (12 tiles, 1428 blocks) is the
  existing cheaper balance lever (Phase 3.3: BN128 measured best).
- MLI overlap: SKIP. c2 ablation already showed halving indexer scan
  traffic moves tg by ~0 at 128k/262k, so indexer scan is a small
  decode share; MLI ceiling is that share minus overlap inefficiency,
  against KL risk from reusing selections across ~9-layer DSA gaps
  on this model (8 DSA of 72 sublayers). Revisit only if a future
  profile shows indexer >10% of decode step.
- Zero-copy dual-path PCIe: SKIP for now. CPU miss path already runs
  async-overlapped; SM zero-copy reads weights at PCIe ~26 GB/s vs
  CPU compute reading DDR5 at several x that and returning ~6 KB.
  Overflow-only benefit unquantified; needs the same blocked profile.
- Warp specialization: agree NO-GO on sm_89 (no TMA/setmaxnreg;
  ZINC MMQ evidence). Closed.

## Phase 10b (2026-12-19, span-table #3 + ncu crash root cause)

- Session span-table DONE: Impl::build_state_spans() owns the fixed-layout
  middle section (GDP x4, LAST_H, DSA x3, MTP x3); serialize emits via the
  table, deserialize walks it for offsets (per-kind truncation messages
  preserved), existing copy loops + requantize lambda unchanged. Header
  magic/version/config validation was already present.
  Verification (serve line protocol, 4096-token prompt, greedy):
  SAVE size identical pre/post (111,829,400 B); NEW binary restores OLD
  file and vice versa, continuations match direct runs through the
  measured jitter floor (common-prefix 10 cross-binary vs 8 self-restore;
  SAVE bytes themselves jitter at KV low bits run-to-run, pre-existing).
- ncu crash root cause (user asked): (1) each engine instance holds
  ~50 GB RSS (44.6 GiB pinned host arenas); serve auto-restarts, so any
  profiling bench instance overlapped it -> ~100 GB committed of 125 GB
  -> swap thrash (49 GiB swap used, load avg >20) -> session stalls.
  (2) Multi-metric ncu replay on k_mxfp4_w1_fp8_grouped stalls at 0%
  reproducibly (3 attempts); single-metric (duration) on W2 grouped
  completes (16.32 ms, 714 blocks @pp512) and unit-binary profiling
  works. Rules adopted: never run a second engine instance while serve
  is up; ncu single-metric/short only, internal timeout, no detached
  ncu jobs. Stream-K-lite and remaining profile-gated items deferred
  under these constraints; prevents recurrence.

## Phase 11 Part A (2026-12-19, 5 bugfixes; STOPPED for review before Part B)

- A1 toggles parser hardened (nc_toggles.cuh): empty env = unset; exact
  0/false/1/true booleans; full-string strtol with warnings (no silent atoi);
  hugepage/l2 now apply && fast in the struct (print always agreed);
  FP8GEMM accepts 1/2/3/w1/w2/w1w2/both (explicit wins even under FAST=0);
  dense_q8 initializer matches the FAST=1 effective default.
  Tests: new tests/test_sm89_toggles.cpp, 20 cases (11 failed pre-fix).
- A2 nc_sm89_ada.cuh: scalar MMA fallback extracted as
  mma_fp8_m16n8k32_f32_scalar and fixed (A words a[kh*2]/a[kh*2+1] were
  swapped; E4M3 subnormal factor 2^-6 -> 2^-9). Runtime RED pre-fix:
  max_rel=17.7; post-fix 0.0. __byte_perm unpack widened to all __CUDA_ARCH__
  (host pass keeps scalar). Added load_mxfp4_mma_b_pair + cp_async_cg_16
  src_bytes overload (B1 uses both). Host oracle subnormal fixed too.
- A3 THREAD_PIN: nc_pin_cpu_for_worker + topology primaries from
  thread_siblings_list. Pool<=phys -> distinct primaries (CPU0 free);
  oversubscribed -> spread over all affinity CPUs. Live check (auto=13,
  PIN=1): workers on CPUs 1..12, one each (old tid%8 doubled 1..4).
- A4 cold-prefill gate: dropped eff_cpu_thr<=12 (auto=13 on 9800X3D turned
  it OFF at probe 26.8 GB/s). A/B pp tok/s PCIE=1 vs 0: 512: 440/486,
  2048: 1552/740, 8192: 3079/642, 32768: 3196/717. Auto now ON.
- A5 partials: alloc cap nc_moe_partials_tasks_cap(K)=max(128,6K) +
  caller guard (excess tasks fall back to atomics). Batched path is T==1
  today (tasks=K=10) so this was latent, now structurally bounded.
- Gates: test_sm89_toggles 20/20, test_sm89_kernels correct PASS,
  nc_unit_test ALL PASS (incl. pin-mapping + cap), test_cpu_avx512 PASS,
  PTXAS 127 kernels 0/0/0, settings_register --check rc=0.
  KL vs FAST=0: short 1.5e-08, ~50.8k-token prompt 0.00105 (argmax equal).
  Greedy text jitter unchanged from pre-existing floor (same-binary reruns
  diverge at the same token as cross-config runs).

## Phase 11 Part B1 (2026-12-19, FP8 grouped bottlenecks)

- load_mxfp4_mma_b_pair wired into k_mxfp4_w1/w2_fp8_grouped (replaces 16
  SMEM byte gathers + 2 unpacks per tile with 2 uint16 loads + 1 unpack).
- quantize_A residual pass now uses fp8x2_e4m3_to_f32x2 (hardware
  cvt.rn.f16x2.e4m3x2 on sm_89; scalar fallback elsewhere). Exhaustive
  65,536-pair test incl. NaN encodings PASS (tests/test_sm89_kernels cvt).
- STRATA_SM89_PREQUANT_A=1 (opt-in): k_quant_bf16_dual_fp8 pre-quantizes
  W1 activations by token and W2 by compacted pair-row once per layer;
  grouped kernels stage via cp.async. W2 scratch capped at 256 MiB.
  Correct: unit grouped parity cos=1.0 on/off, KL vs FAST0 @~50k tokens
  0.00085 nats. Performance: NEUTRAL-to-negative (pp2048 -3.5%, pp8192
  -2.5%, pp32768 ~equal vs inline quantize) -> stays default OFF.
  Growth path syncs the caller stream before freeing scratch (queued
  grouped kernels on non-default streams must not read freed buffers).
- FP8 (default) vs BF16 WMMA (FP8GEMM=0) after B1: pp8192 3162 vs
  2651-2682 tok/s (+18%), pp32768 3253-3269 vs 2727-2748 (+19%).
- Drive-by test fixes (pre-existing UB exposed by allocation layout):
  MQA-16/DSA-KV unit tests under-allocated split_o (64/32 splits vs the
  128 the kernel selects at pos>=512,T=1; production allocates >=256).
  compute-sanitizer memcheck now required to confirm; previously 100
  invalid writes in k_mqa_attn_mqa16 from test buffers.

## Phase 11 Part B2 (2026-12-19, GDP-only Q8_0)

- STRATA_SM89_GDP_Q8 scope enum (off|wo|full), GDP weights only:
  try_upload_linear_stacked quantizes the stacked w_fused_in (FULL only,
  allow_gdp_q8 caller-gated; DSA stacks never eligible) and upload_linear
  takes gdp_q8_mode for GDP wo (WO|FULL) and the non-stacked fallback six
  (FULL). Independent of DENSE_Q8. d_act_q8 allocated whenever scope != off.
  BF16 prefill cache already covers Q8_0 GDP weights in leftover VRAM.
- Measured (bench rescues tg): off slots 123 dense 6.80 GiB tg 85-91;
  wo slots 125 tg ~same (KL@~50k 0.00531 PASS, no gain -> not default);
  full slots 143-145 dense ~5.1 GiB tg 98-109 (+18%), pp8192 +2%.
- KL vs FAST=0: full @~50k tokens 0.00251, @152k tokens 0.00518 (both
  PASS < 0.008, argmax equal). FULL is now the default (unset/garbage ->
  FULL with warning; =0/off disables, =wo restricts).
- Gates: toggles tests incl. 3 new GDP_Q8 cases PASS, nc_unit_test PASS
  (incl. STRATA_SM89_GDP_Q8=full), PTXAS 0 spills, settings rc=0.

## Phase 11 Part B3 (2026-12-19, KCOPY / CPU_ZEROCOPY)

- STRATA_SM89_KCOPY=1: task/group packet rings in mapped portable host
  memory; grouped/batched kernels read packets in place over PCIe (no
  H2D memcpyAsync on the compute stream). Seq-cst fence before dispatch;
  ring slots only rewritten after the per-layer router sync.
- STRATA_SM89_CPU_ZEROCOPY=1: CPU latent ring mapped; nc_add_f32 reads
  the device pointer directly (event recorded after the add).
- Measured tg (bench tg256, warm reps): off 99-104; KCOPY 93-96 (-5%,
  mapped group reads are latency-bound); ZEROCOPY 101-106 (neutral);
  both 97-100. Both stay opt-in default OFF.
- KL both-on vs FAST=0 (chat reference): 1.7e-07 nats PASS.

## Phase 11 Part B4 (2026-12-19, narrow-N BF16 split-K)

- STRATA_SM89_BF16_SPLITK=2|4: k_bf16_gemv_m1/m gain blockIdx.z K-segment
  slicing into a never-freed partials scratch + fixed-order reduce kernel
  (no atomics). Gated M<=4 && N<=1024 && K>=1536 in launch_bf16_gemv_small.
- cudaSharedmemCarveoutMaxL1 applied to all GEMV instantiations (once).
- Measured tg256: sk1 98-101, sk2 98-101, sk4 97-101 tok/s - neutral
  (small linears are launch/latency bound at decode scale). Default 1.
- nc_unit_test PASS at BF16_SPLITK=1/2/4; PTXAS 0 spills.

## Phase 11 Part B5 (2026-12-19, CNT=1..4 grouped specialization)

- k_mxfp4_w1_act_grouped / k_mxfp4_w2_accum_grouped templated on
  CNT_MAX in {1,2,3,4,8}; host dispatches by the plan's true max group
  count (tracked in MoeDispatchPlan from group formation). Arithmetic
  per group is unchanged (same FMA order, m<cnt breaks identical).
- MaxL1 carveout applied to all act/accum grouped instantiations.
- MTP verify tg (d=2, tg256): before 104/112/114, after 105/114/112
  tok/s - neutral. Kept always-on (exact dispatch, 0 spills).

## Phase 11 Part B6 (2026-12-19, true 4-row AVX-512)

- nc_mxfp4_gemv_4rows_avx512_impl: ONE shared activation deinterleave per
  32-block, four independent ZMM accumulators, one horizontal reduction
  per row at end of K. Micro (test_cpu_avx512, >L3 buffer): AVX2 gemv4
  10.1-11.1 GB/s vs AVX-512 13.7-16.1 GB/s = 1.35-1.45x. Correctness vs
  FP64 oracle worst rel err 3.0e-06.
- nc_mxfp4_row_multi_tok_avx512_impl implemented + tested (worst rel
  9.6e-06) but measured 0.76x AVX2 (per-token deinterleave) -> dispatch
  keeps AVX2 for multi-token even under STRATA_CPU_AVX512=1.
- Single-row AVX-512 dot unchanged: 0.49x AVX2 (known).
- E2E (PCIE cold off, pp8192 rep1): thr8 AVX512(gemv4-only) 869 vs AVX2
  thr8 798 / thr13 760-979 tok/s - directionally positive, within the
  large run-to-run variance. Thread counts 7/8/13 indistinguishable
  e2e (thr13 identical-config spread 760-979). STRATA_CPU_AVX512 stays
  opt-in (default off); serve config uses --cpu-threads 8.
- nc_unit_test PASS with STRATA_CPU_AVX512 unset and =1.

## Phase 11 Part B7 (2026-12-19, L2 arena expansion + CUDA graphs)

- STRATA_SM89_L2_SCRATCH=1: decode-sized hot scratch (streams, latent
  accum/in/normed for <=64 tokens, ~2.6 MiB) carved FIRST in the GDP SSM
  arena so it always sits inside the persisting window; set-aside raised
  from persistingMax/2 (24.8 MiB) to the 36 MiB cap. Per-chunk RAII swap
  of the four GpuCtx pointers in forward_input_impl (restored on all
  exits; graph capture sees the swapped pointers).
- Measured tg256: L2_SCRATCH on vs off neutral (pp512 ~93-94 both;
  pp8192 94.8-97.4 vs 89.7-93.0). Stays opt-in default OFF.
- --cuda-graph 1 vs 0 (tg256): neutral (92-95 tok/s both at pp512/8192).
  Serve default stays graph=1 (no regression; first-rep pp512 worse
  graph-off: 179 vs 239).
- KL L2_SCRATCH on vs FAST=0 chat reference: 5.7e-06 PASS.
- Arena note: bench (no MTP/lookup hist) arena is 24 MiB; serve (hist)
  168 MiB - window coverage is from offset 0 either way.

## Phase 11 Part C (2026-12-19, final verification)

- PTXAS gate sm_89: 401 kernels, 0 stack / 0 spill stores / 0 spill loads.
- Multi-arch build (75;80;86;89;90;120a): PASS; gate over all archs:
  2100 kernel instances, 0 spills. test_sm89_kernels (multiarch binary,
  sm_89 GPU) PASS.
- nc_unit_test ALL PASS; test_sm89_kernels correct PASS; test_cpu_avx512
  PASS; test_sm89_toggles ctest 27/27 PASS.
- KL vs TRUE baseline (STRATA_SM89_FAST=0 + STRATA_SM89_GDP_Q8=0, fresh
  refs, final binary): ~50k-token prompt 0.00298 nats, 152k-token prompt
  0.00489 nats (gate 0.008, argmax equal both).
- bench_eval oracle: first-token logits KL base-vs-mtp2 3.5e-08,
  base-vs-mtp3 2.8e-08 (identical prefills across decode modes PASS).
  Greedy TEXT equality (base/repeat/mtp) fails on the pre-existing
  run-to-run jitter floor (same-binary reruns diverge at the same
  tokens; documented since Phase 10b), not on a Phase-11 change.
- Defaults after Phase 11: GDP_Q8=FULL on; PREQUANT_A/KCOPY/
  CPU_ZEROCOPY/L2_SCRATCH/BF16_SPLITK/IDX_FP8 opt-in off; AVX-512
  opt-in (gemv4 route only); CNT dispatch + MaxL1 carveouts always on.
- Final bench (final binary, default toggles, --cpu-threads 8, tg256 x2):
  pp512 268/377, pp2048 1670/1699, pp8192 3439/3444, pp32768 3437/3471
  tok/s; tg 96-104 tok/s; slots 145/512 (28.3%), dense 5.03 GiB.
  Before Phase 11 (measured at Part A, auto config, cold gate OFF):
  pp512 ~481, pp2048 ~708, pp8192 ~629, pp32768 ~711 tok/s; tg ~85-91;
  slots 123/512 (24.0%), dense 6.80 GiB. (Configs differ: auto-13thr
  vs explicit 8thr; same-session A/Bs per item are in the sections
  above and are the authoritative deltas.)
- pytest terminal/tests/terminal: 6136 passed, 62 failed, 71 skipped.
  All 62 failures are pre-existing environment/config issues
  (build/strata lacks HY4-Flash GGUF support on this machine;
  test_launch_hy4_flash 45, launch/tui/sysinfo/q4_kv singles) - none
  touch nemochonk or the settings register. tools/check: see log.

## Phase 11 Part B (2026-12-19, spare-slot promotion)

- STRATA_SM89_SPARE_PROMO=1|2 (default 0): promotion copies land in spare
  slots (extra pool outside the slot map); the victim is evicted only at
  commit, via D2D spare->victim ordered by promo_ev + stream wait. Cold
  experts staged over PCIe in the same batch are D2D-installed into
  spares (copy_stream waits ev_cold_compute; staging reuse waits
  ev_cold_install). Forced off under --elastic.
- Measured (bench, stack env): spare=0/1/2 within noise (pp32768
  3973/3958 vs 3741/3887 vs 3775/3718; tg overlapped by lookup variance).
  Kept opt-in default 0; machinery ready if promo batch sizes grow.
- Part A check triage: cmake-cpu/cuda-compile/host-* PASS; remaining
  failures pre-existing (HY4 env missing, bench-results data absent
  from checkout, Qwen catalog/snapshot drift vs memory-core). One
  failure was ours (settings-register statuses) - fixed.

## Phase 10c (2026-12-19, ncu multi-metric hang root-caused; Stream-K verdict)

- Hang root cause (diagnosed, not guessed): default kernel-replay mode
  backs up the whole device memory image (~15-20 GiB here) around every
  replayed kernel ("Backing up device memory in system memory...
  Allocation failed" in the nsight log -> LaunchFailed, or grinding at
  0% while the backup copies). Single-metric duration "worked" because
  it needs no replay. This, not the engine's stream/event graph, was the
  Phase 10 blocker.
- Working recipe: `sudo -n ncu --replay-mode application
  --app-replay-match name --app-replay-mode relaxed --kernel-name
  regex:<kernel> --launch-skip N --launch-count 1 --section <...>`
  (sudo NOPASSWD rule covers /usr/bin/ncu; application replay avoids
  per-kernel memory save/restore; name+relaxed matching tolerates
  LRU-promotion launch-shape drift between passes). Loop script kept at
  /tmp/opencode/ncu-loop.sh (session-local).
- Clocks: without the app profile, replay passes showed SM 744 MHz /
  DRAM 404 MHz (idle between passes). Fix is the user's "LLM full boost"
  application profile (key 0x166c5e = CudaNoStablePerfLimit) installed
  system-wide at /etc/nvidia/nvidia-application-profiles-rc.d/llm-full-boost
  so root-run profilers read it; per-user ~/.nv file alone does not apply
  to sudo processes. LACT owns the clock profile on this machine - do not
  lock clocks via nvidia-smi (tried once, reverted with -rgc; LACT may
  need its profile re-selected after that). With the fragment, SOL passes
  run at SM 2.60 GHz / DRAM 11.99 GHz (still short of the 2925 MHz LACT
  target during replay burst/idle cycling; ratios remain usable).
- k_mxfp4_w2_fp8_grouped<3,128> at pp8192 (boosted clocks, ~900 blocks):
  DRAM 28-30%, SM compute 22%, SM active cycles 94%+ of elapsed,
  No-Eligible-Warp 75.9% of cycles, issue 0.24 warp/cycle/scheduler,
  CPI 16.65, achieved occupancy 31.9% vs theoretical 33.3% with block
  limits Registers=4 and SharedMem=4 per SM. Verdict: latency-bound via
  the occupancy ceiling, not wave-quantization-bound -> Stream-K /
  persistent grouped MoE (R8) is NO-GO; it does not raise occupancy.
  The lever with headroom is occupancy itself (regs/smem per block in
  the grouped kernels, or more ILP per warp) - separate item, needs its
  own design + KL gate before building.
- Occupancy follow-through (same day): grouped W1+W2 are 93% of sampled
  prefill GPU time (duration profile). Both were capped at 4 blocks/SM by
  __launch_bounds__(128,4) at 116-118 regs. Raising to (128,6): regs
  68-78, 0 spills (ptxas gate), theoretical occupancy 33%->50% (achieved
  47.8%), bench pp8192 826/823 vs 775/765 baseline (+8%), KL PASS at
  4096/32768. STAGES=2/BN=64 env variants measured neutral on top.
- Latent OOB found by the occupancy experiment (fixed same day):
  Part G shrank d_routed_out to Tsub*H while finish_moe_tail/wide_write
  address it at +s0*H up to the full chunk. Every slice past the first
  wrote past the allocation (into overwritten-before-read scratch at
  chunk<=16384; faults at >=24576 depending on layout). compute-sanitizer
  memcheck at chunk 24576 is the regression gate (0 errors post-fix;
  bounds4 showed the same 77k errors pre-fix). No unit seam exists for
  engine-level slicing. Lesson: sanitizer-check chunk>=24576 after any
  Part G-class buffer-resize change.
