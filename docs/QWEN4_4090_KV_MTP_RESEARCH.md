# Qwen4-35B-A3B on an RTX 4090 24 GB: KV format, MTP, and the rest of the config

Research notes for the run config `terminal/strata-qwen4-35b-a3b-ud-q8_k_xl.json` (UD-Q8_K_XL abliterated,
engine strata-q4-lite 0.1.75.1, `--max-context 1048576`, RTX 4090 24 GB + 128 GB DDR5, vision on, MTP off).
Written 2026-12-05. Every claim carries its source. Tags: **[repo]** measured or documented in this tree,
**[llama.cpp]** upstream llama.cpp source or issue, **[paper]** arXiv, **[card]** Qwen's model card / blog,
**[log]** this machine's own engine log (`terminal/strata-qwen4-35b-a3b-ud-q8_k_xl.log`), **[inference]** my
reading, not a measurement.

## 1. TL;DR — the config changes, in order of confidence

1. **Keep `--kv int8`.** Do not move to fp16, fp8, k8v4 or q4_0. int8 measured indistinguishable from fp16
   on this model family, and the 1M-token needle run in the repo used int8. (§2)
2. **Raise `--kv-resident` from 4096 to 20480.** Your own engine log says the 4096-cell window overflows:
   "OVERFLOW (too few resident cells)", with up to 34 GiB of KV block reads falling back to RAM per long
   request. 20480 is what the repo's own 1M-context runs used, and it costs ~170 MiB of VRAM (~50 expert
   slots). (§4.2)
3. **MTP on — applied.** Built through the current install route (route B, §3.1): the `mtp.*` BF16 tensors
   from the pinned `Qwen/Qwen4-35B-A3B` revision (1.72 GB), q8_0 experts packed, runtime written to
   `Strata-data/models/qwen4-35b-a3b/mtp-rt` (924 MiB). The run config carries `qwen4_mtp` pointing there
   with `qwen4_mtp_mode: "on"` and `qwen4_mtp_spec: 3`; serve writes
   `--mtp <rt> --spec 3 --spec-min-p 0.5` at start. The drafter costs roughly 1-2 GiB of VRAM; every
   measured run of this model on this engine family gains +6% to +27% decode with it. K=3 is the depth the
   repo measured as best or tied on six cards; K=4 is never clearly better and lost on the one 1M-context
   24 GB test. (§3)
4. **Optional: `--yarn-orig-ctx 1048576`** silences the false "past the model's trained context of 262144"
   warning. The model is natively 1,048,576; the warning compares against a stale engine default. No rope
   scaling is needed at any context this model runs at. Left OUT of the config at the owner's request —
   it is purely cosmetic, the warning stays but is harmless. (§4.5)
5. **Keep `--expert-cache auto`, `--prefill 4096`, `--vram-reserve-mib 512`, `--max-context 1048576`,
   vision as it is.** All are the repo's measured defaults for this card class. (§4)

Applied to `terminal/strata-qwen4-35b-a3b-ud-q8_k_xl.json` on 2026-12-05; it takes effect at the next
server restart:

- `"args"` / `"args_written"`: `--kv-resident 20480`, `--spec 3`. (`--yarn-orig-ctx 1048576` was added
  once and removed at the owner's request — purely cosmetic, §4.5.)
- Run-config keys (serve turns them into `--mtp <rt> --spec 3 --spec-min-p 0.5` at start and drops the
  args' `--spec`; terminal/serve/qwen4_kind.py:4-6, terminal/strata_control/qwen4_family.py:645-652):
  `"drafting": "mtp"`, `"qwen4_mtp": "/home/eugene/Strata-data/models/qwen4-35b-a3b/mtp-rt"`,
  `"qwen4_mtp_mode": "on"`, `"qwen4_mtp_spec": 3`.
- `"memory"` + `"slot_save_path"` + `"slot_retain"`: ported from the Flash-Next (heretic) run config, with
  the cartridge persona paths rewritten for this config's cwd (`terminal/`), so the memory store, the
  embeddinggemma-2 embedder and the persona cartridges ride with this model too (`slot_save_path` is what
  keeps the cartridges on: terminal/serve/server.py:13457-13458).

The effective engine argv after the rewrite, verified with `qwen4_kind.extra_args`: everything unchanged
except `--kv-resident 20480` and `--mtp <rt> --spec 3 --spec-min-p 0.5` replacing `--spec 2`.

## 2. KV cache: int8 vs fp16 at 100K-1M, and the middle formats

### 2.1 What the cache costs on this model

Only the 10 full-attention (QSA) layers carry a KV cache; the other 30 are GDN layers with fixed-size state.
Each QSA layer has 2 KV heads x 256 dim **[repo]** (docs/QWEN4_35B.md:85-86; the model card lists 2 KV heads,
head dim 256 **[card]** https://huggingface.co/Qwen/Qwen4-35B-A3B). Per token, from the repo's own table
(docs/QWEN4_35B.md:85-86, verified against the 32K/256K figures in the same line):

| format | B/token | at 1M tokens | quality vs fp16 (36 probes, KL) |
| --- | ---: | ---: | --- |
| fp16 | 20,480 | 20.0 GiB (21.5 GB) | reference |
| int8 | 10,560 | **10.31 GiB (11.07 GB)** | KL 0.0070 |
| fp8 (E4M3) | 10,560 | 10.31 GiB | KL 0.0080 |
| k8v4 | 8,160 | 7.97 GiB | KL 0.0101 |
| q4_0 | 5,760 | 5.62 GiB | KL 0.0113 |

The int8 row is confirmed three ways: the repo's per-token figure x 1,048,576 **[repo]**; the 8-slot 1M run
that pinned 1.29 GiB per 131,072-cell slot, 10.3 GiB total (docs/QWEN4_35B.md:112-115); and this machine's own
engine log, "KV streaming: 4096 of 1048576 cells per QSA layer in VRAM, the K/V in 10.31 GiB of pinned RAM"
**[log]**. The 3090 community bench reports the same 10.31 GiB at 1M
(docs/bench-results/2026-12-04-community-rtx-3090-qwen4-35b-a3b-ud-q4-k-xl/README.md, notes).

So at 1M the whole question is 10.31 GiB (int8) vs 20.0 GiB (fp16) of pinned RAM. On 128 GB of RAM that is
not a memory problem; it is only a quality-vs-RAM trade, and the quality side is measured below.

### 2.2 Does int8 degrade reasoning at very large context? No, on every measurement available.

- **[repo]** KL against fp16 KV on this exact model family (UD-Q4_K_XL, RTX A6000, 36 probes):
  int8 0.0070, fp8 0.0080, k8v4 0.0101, q4_0 0.0113. "the needle at 4K and 32K is found in every format;
  int8 prompt processing is the fastest (3,604 against 2,841 tok/s at 32K), decode is the same within noise.
  The recommended default for this path is int8." (docs/QWEN4_35B.md:87-89)
- **[repo]** Teacher-forced comparison on the sibling engine (Qwen3.6-35B-A3B): "int8 is indistinguishable
  from fp16" (within ~2 standard errors on code agent, document, chat); q4_0 costs +8-12% document
  perplexity and 2.6-4.2x int8's KL, but passes needles 5/5 at 1K/32K/128K/262K
  (docs/bench-results/2026-09-27-kv-q4/README.md:25-42).
- **[repo]** The 1M-token run itself used int8: `--max-context 1048576 --kv int8 --kv-resident 20480`, a
  1,035,830-token prompt "answered its needle correctly after reading 560,694 new tokens" (docs/QWEN4_35B.md:73-75).
- **[llama.cpp]** On MATH-500 (200 problems, greedy), a q8_0 K cache scored 73.5% against f16's 72.5%
  (wikitext-2 KLD 0.0013). The format that collapsed was f8_e4m3 K (0.5%, repetition loops) on models with
  K bias; keeping layer-0 K in f16 restored it (https://github.com/ggml-org/llama.cpp/issues/33359, open,
  measured 2026-11-27 on build 12826). Note the direction: 8-bit integer K matched f16; naive 8-bit float K
  was the risky one.
- **[paper]** KVQuant (arXiv:2401.18079): 3-bit KV with pre-RoPE per-channel keys stays within 0.1 perplexity
  of fp16 and enables 1M-10M contexts; 8-bit sits comfortably inside that safe zone.
- **[paper]** KIVI (arXiv:2402.02750, ICML 2024): the failure mode at low bits is K-channel outliers; K
  wants per-channel, V per-token quantization, and 2-bit needs a full-precision local window. Strata's int8
  KV is per-group (one fp16 scale per 64 values, docs/QWEN4_35B.md:86), a middle ground that the 0.0070 KL
  says is enough here.
- **[paper]** MixKVQ (arXiv:2512.19206, Dec 2025): "existing low-bit quantization methods often exhibit
  severe performance degradation on complex reasoning" — but at extreme bit-widths (2-bit); the fix is
  keeping critical K channels at higher precision. Again: the reasoning risk lives at <= 4 bits, not 8.
- **[card]** Qwen's own serving stacks run this model below 8-bit KV in production: the vLLM recipe uses
  `--kv-cache-dtype nvfp4` with `--attention-config.indexer_kv_dtype fp8`; SGLang uses
  `--qsa-indexer-dtype fp8_e4m3` (https://huggingface.co/blog/qwen4). If 4-8 bit KV were unsafe for
  long-context reasoning, those recipes would not be the shipped defaults.

**[inference]** Verdict on the question as asked: at 100K-1M tokens on this model, int8 KV does not measurably
degrade reasoning or retrieval. The positions are in-distribution (the model is natively 1,048,576, §4.5), so
there is no rope-extrapolation effect to confound the comparison, and the only quantization axis is the KV
format itself. The measured degradations start at 4 bits (q4_0: KL 1.6x int8's, +8-12% document perplexity)
and at naive fp8 K on outlier-heavy models (llama.cpp #33359). Neither applies to int8 here.

### 2.3 The middle formats, judged with the repo's own numbers

- **fp8**: same bytes as int8 (10,560 B/token; "E4M3 K and V with one fp16 scale per 64 values (int8's bytes)"
  — engine `--help` of the installed 0.1.75.1 binary). No RAM saving, KL slightly worse (0.0080 vs 0.0070),
  and int8 was the fastest on prompts (docs/QWEN4_35B.md:87-89). It buys nothing over int8 on this model.
  (The q36 engine's fp8 KL table, arXiv-style numbers 0.0064 vs fp16 0.0044,
  docs/bench-results/2026-11-20-q36-kv-precision/README.md:101-106, is a different engine and model; same
  ordering.)
- **k8v4** (int8 K, rotated 4-bit V): 7.97 GiB at 1M, KL 0.0101, "prompts are 2-5% slower"
  (docs/QWEN4_35B.md:85-89; docs/DETAILS.md:252). A real saving if RAM were scarce; it is not (128 GB).
- **q4_0**: 5.62 GiB at 1M, ~4% faster at 128K, but document perplexity +8-12% and KL 2.6-4.2x int8's;
  needles still pass (docs/DETAILS.md:251; docs/bench-results/2026-09-27-kv-q4/README.md:36-42). Setup asks
  above 8K context on small cards (docs/DETAILS.md:251). On a 128 GB machine with one slot, the saving is
  ~4.7 GiB of pinned RAM — not worth the measurable quality cost.
- **[inference]** The formats only matter when VRAM or RAM is the binding constraint. Here the binding
  constraint is VRAM for the expert cache, and all of int8/fp8/k8v4/q4_0 stream from RAM the same way
  (`--kv-resident`, docs/DETAILS.md:253). Keep int8; revisit q4_0 only if you add many parallel slots
  (each slot pins its own K/V: 2.58 GiB at 256K, 10.31 GiB at 1M — the 3090 bench's notes).

## 3. MTP: how to turn it on, and at what depth

### 3.1 What engine 0.1.75.1 accepts, and the conversion step

The production drafter (`engine/src/core/mtp.cpp`) reads the Flash-Next `fc_*` runtime layout: it requires
`fc_embedding.weight`, `fc_hidden.weight`, `self_attn.*`, `mlp.shared_expert.*` in Q8_0
(engine/src/core/mtp.cpp:487-490). There is no native `nextn.*` loader in that path — `nextn.*` names appear
in the model-file parsing list (engine/include/strata/core/family_layout.hpp:235-244) and in the q36/Hy4
engines, not in the q4_lite drafter (the q4_lite geometry comment says the MTP block "is loaded separately",
engine/include/strata/core/geometries/q4_lite.hpp:22-25). The published sidecar
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` is a 41-block `qwen4exp` file whose block uses `nextn.*`; the converter
`terminal/tools/mtp_qwen4_rt.py` maps it onto `fc_*` (its docstring, lines 1-22; docs/QWEN4_35B.md:169-181).

So: **the converter is still needed on 0.1.75.x.** Two routes, both in the repo:

- **Route A (the docs' recipe, what every measured run used):** download the 2.0 GB sidecar from
  `unsloth/Qwen4-35B-A3B-GGUF` at the pinned revision, path `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`
  (2,006,805,984 bytes, sha256 397b01d2... — terminal/strata_control/qwen4_family.py:541-542, 622), then:

  ```sh
  python terminal/tools/mtp_qwen4_rt.py \
    --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
    --out /home/eugene/Strata-data/models/qwen4-35b-a3b/mtp/rt
  ```

  It writes `dense.bin` / `dense.txt` / `experts.bin` (terminal/tools/mtp_qwen4_rt.py:61, 74, 188). The Q8
  sidecar's experts are sliced into the native blob, 0.86 GB (docs/QWEN4_35B.md:178-179).
- **Route B (what current setup.py does, 0.2.28):** the BF16 route — `tools/mtp_fetch.py` (range-fetches the
  ~5 GB of `mtp.*` tensors from `Qwen/Qwen4-35B-A3B` at pinned revision 849378c8...) -> `tools/mtp_pack.py
  --experts q8_0` -> `tools/mtp_rt.py` -> an `mtp-rt` folder of 923 MiB; "Unsloth's 1.95 GB ... is no longer
  downloaded" on this route (terminal/strata_control/qwen4_family.py:630-639; terminal/setup.py:1624-1644).
  The result is the same `--mtp <dir>` shape. **Applied:** route B is what was
  built on this machine (2026-12-05) - the Qwen4 checkpoint's `mtp.*` tensors already carry
  the runtime's `fc_*` names, so no converter runs on this route. The runtime is `mtp-rt`
  beside the model (924 MiB: dense.bin 69 MB + experts.bin 855 MB, q8_0 experts);
  `mtp_ready` and `mtp_files_missing` both pass on it. Route A stays the fallback if an
  engine ever refuses the BF16 pack.

Then run with `--mtp <rt dir> --spec K --spec-min-p 0.5` (docs/QWEN4_35B.md:181; the engine's own flag help
of the installed binary lists `--spec-min-p`, `--mtp-q4`, `--mtp-draft-vocab`, `--mtp-hnorm`, `--mtp-window`
neighbors). `--mtp` alone with `--spec 2` keeps the old lookup-only drafting; the MTP layer needs the sidecar
flag (docs/DETAILS.md:388).

### 3.2 What MTP buys, measured on this engine family

| Where | Setup | Result |
| --- | --- | --- |
| RTX 4090, IQ3_XXS, 32K (docs/bench-results/2026-12-04-community-rtx-4090-qwen4-35b-a3b-iq3-xxs-iq3xxs/README.md:21, 37-40, 66) | `--spec 4 --spec-min-p 0.5 --mtp rt` vs `--spec 2` no MTP | chat decode 257.5 vs 204.8 tok/s (+26%); agent 256.0 vs 202.1 (+27%); prompts ~unchanged |
| 2x V100, Q4_K_M, 256K (docs/QWEN4_35B.md:184-191) | `--spec 4 --mtp rt` | chat +15%, agent +27%; 40.3% draft acceptance (129 drafts, 52 accepted) |
| 1x V100, same (docs/QWEN4_35B.md:188-191) | same | chat +6%, agent +27% |
| 3x Tesla 32 GB, **UD-Q8_K_XL** (your quant), 262K (docs/bench-results/2026-12-04-community-3x-tesla-32gb-qwen4-35b-a3b/README.md:17-18, 43-51) | `--mtp mtp/rt --spec 4` | acceptance 33-51% across probes; MTP stays on at ~64% expert residency |
| RTX 3090 24 GB, Q4_K_XL, **1M** (docs/bench-results/2026-12-04-community-rtx-3090-qwen4-35b-a3b-ud-q4-k-xl/README.md, notes) | MTP `--spec 2` vs `--spec 4` | spec 2 won: chat 179.6 vs 141.4 (+27%), agent 173.7 vs 149.0 (+17%) |

The cost: the drafter holds ~1.96 GiB of VRAM (docs/QWEN4_35B.md:182; the 3090 notes say the same on a 24 GB
card). On your card that comes out of the expert cache: your log shows 4352 slots at 13.55 GiB (3.19 MiB per
slot) **[log]**; minus 1.96 GiB is roughly 3700 slots (~36% coverage instead of 42.5%). **[inference]** The
engine already auto-tunes for mid-coverage (your log: "adaptive defaults every 4 -> 2, swaps 96 -> 192,
decay 0.70 -> 0.92" at 42.5%), and every measured config above kept MTP on with lower residency than yours.
Decode on this build is expert-streaming-bound, which is exactly what MTP amortizes; the 3x-Tesla Q8 run and
the 3090 1M run are the closest precedents and both kept it on.

### 3.3 What depth K, and the knobs

- **K=3 is the repo's measured default on every card.** The Q4-SMALL measurements (decode tok/s, no MTP /
  K=3 Q8 sidecar / K=3 BF16 drafter / K=4 BF16): 5090 248/346/344/327, 5080 134/185/182/186, 5070 Ti
  134/174/184/178, 3080 100/116/127/118, 3060 61/71/86/69, 5060 62/69/76/73 — "K=4 is never clearly better
  and loses on the 5090, 3080, 3060 and 5060" (terminal/strata_control/qwen4_fit.py:628-636;
  `GGUF_SPEC_DEFAULT_K = 3`, terminal/strata_control/qwen4_family.py:647-652).
- The engine's own help says "setup writes 4; --suffix-draft lets it grow by 2, up to 8, where a repeat is
  likely" (installed binary's `--help`), and docs/DETAILS.md:389, 1530 also quote `--spec 4 --spec-min-p 0.5`
  as the setup default. The 4090 community bench used spec 4 successfully (+26%). But the one 1M-context test
  on a 24 GB card (3090, Q4_K_XL) found spec 2 ahead of spec 4 by 17-27% — deeper windows cost verify work
  that low acceptance does not pay back. **[inference]** On your card, where the drafter also competes with
  the expert cache for VRAM, start at `--spec 3 --spec-min-p 0.5` (the measured cross-card default) and A/B
  against `--spec 2`; do not go to 4 first.
- `--spec-min-p 0.5` is the measured companion (qwen4_family.py:646; `--calibrate` measures it per PC,
  installed binary's `--help`; docs/DETAILS.md:389). Keep 0.5 unless you calibrate.
- `--mtp-window` (the drafter's attention window, default 32768 cells; docs/KVA.md:66; docs/STRIX_HALO.md:160):
  leave it. Forcing it small costs acceptance on faster cards (docs/KVA.md:72); on a Radeon 780M,
  `--mtp-window 4096` measured +2% at 32K, called weak (docs/RADEON_780M.md:121).
- `--mtp-q4 all|proj|head` (4-bit copies of the drafter's projections/head; head/all need a
  `draft_vocab.bin` subset, installed binary's `--help`): neutral on the 780M (docs/RADEON_780M.md:121),
  unmeasured on your card. Only reach for it if the startup line shows the expert cache collapsing after
  adding MTP.
- `STRATA_MTP_STAGE0=1` puts the drafter on the first card (docs/QWEN4_35B.md:182) — irrelevant on one GPU.
- Without MTP, `--spec 2` still gives suffix/prompt-lookup drafting (docs/QWEN4_35B.md:82-84); your log shows
  it running ("--lookup-max-t 12: MTP windows up to 2 tokens, window sizes 1,2,3,4,12" **[log]**). Raising
  `--spec` alone changes nothing there — the MTP window is what `--spec` sizes.

### 3.4 Upstream llama.cpp: native MTP for this architecture, and the differences

- llama.cpp master has a `qwen4exp` model with an MTP draft head: `src/models/qwen4exp.cpp` builds a
  `graph_mtp` ("qwen4exp MTP ... single block"), and `src/llama-arch.h` carries the `NEXTN_HC_HEAD_*` tensors
  (https://github.com/ggml-org/llama.cpp search hits, master as of 2026-12-05). The Qwen4 blog: "MTP
  speculative decoding ... enable it using the `--spec-type` and `--spec-draft-n-max` options. We got great
  results using 3 draft tokens: generation speed increased by 22% on an Apple Silicon M5 with the Q4_K_M"
  (https://huggingface.co/blog/qwen4). `--spec-draft-n-max` defaults to 3 (docs/speculative.md, master).
- Upstream reads the MTP block from the model file (the published GGUFs keep `blk.40`; the converter appends
  `num_nextn_predict_layers` to `block_count`, conversion scripts on master) or takes a separate `-md` draft
  file (issue #30368 shows `--spec-type draft-mtp -md mtp-...-Q8_0.gguf` on the sibling Qwen3.8-Flash-Next).
  **Difference from Strata:** the Strata trunk40 view cuts `blk.40` out of the model file (block_count 40;
  docs/QWEN4_35B.md:19, 31-33), so Strata must point `--mtp` at a converted runtime folder instead. Same
  computation, different packaging (terminal/tools/mtp_qwen4_rt.py:1-14).
- Known upstream rough edges on this architecture family: `draft-mtp` + `--kv-unified` + `--parallel > 1`
  fails every request with a compute error (issue #30368, open); DFlash2 drafting for Qwen4 is still in
  review (PR #33695, open 2026-12-04: depth-5 DFlash2 gave 1.35x on two 192-token probes; 87% acceptance on
  a code probe, 17% on prose). Qwen's own vLLM/SGLang recipes run 2-3 draft tokens
  (`num_speculative_tokens: 2`; `--speculative-num-draft-tokens 3`, https://huggingface.co/blog/qwen4).
- **[inference]** Cross-engine consensus is 2-3 draft tokens; Strata's own measurements agree (K=3 default).
  Nothing upstream suggests going deeper is worth it on this model.

## 4. The rest of the config

### 4.1 `--expert-cache auto` — keep it

`auto` is the default and re-checks free VRAM after the slots are written, shrinking if they do not fit
(docs/DETAILS.md:453-461). Your log shows it working: "expert cache auto: 14.30 GiB free, 512 MiB reserved
... -> 4352 slots", then mid-coverage auto-tuning of adapt/swap/decay at 42.5% **[log]**. A fixed `--expert-cache N`
is only for reproducible runs (docs/DETAILS.md:399-401). The 3x-V100 run fit all 10,240 expert pairs with
`auto` on 3x16 GB (docs/QWEN4_35B.md:124-126); on one 24 GB card with a Q8 shard (40.5 GB;
docs/QWEN4_35B.md:348) `auto` fits what fits and the rest streams — the 3090 bench kept 99.2% decode hit rate
this way at 1M (its notes). If you add MTP, watch the startup line "N MiB of VRAM free with everything
loaded"; below ~256 MiB the engine prints the `--vram-reserve-mib` that would fix it (docs/DETAILS.md:458-459).

### 4.2 `--kv-resident` — raise 4096 to 20480

Your engine's own verdict on the current value **[log]**:

```
KV streaming: 99.63% of 22089480 block reads hit VRAM, 327.1 MiB read from RAM - OVERFLOW (too few resident cells)
...
KV streaming: 87.20% of 67299130 block reads hit VRAM, 34688.5 MiB read from RAM - OVERFLOW (too few resident cells)
```

As the context fills, QSA reads reach back past the 4096-cell VRAM window and pay PCIe for the rest; the
engine labels this OVERFLOW and says the fix is more resident cells. The cost is small and linear:
1,056 B per cell per QSA layer x 10 layers (docs/QWEN4_35B.md:85-86), so 4096 -> 20480 adds ~173 MiB of VRAM
(~54 expert slots at 3.19 MiB/slot **[inference from log figures]**); 65536 would add ~649 MiB (~203 slots).
Precedent: the repo's 1M runs used `--kv-resident 20480` (docs/QWEN4_35B.md:73; the 3090 bench's command
line), and the production 8-slot profile used 65536 (docs/QWEN4_35B.md:148-150). The engine floor on CUDA is
4096 (engine/src/core/layer.cpp:789-800, "a window of 4096 and of 8192 gave the same tokens as 20480 ...
setup still writes 32768, fit_start walks 20480 / 8192 / 4096 only on a card that is short") — note the
installed binary's help text still says "min 20480"; the code and your log show 4096 is accepted.
**[inference]** 20480 is the measured 1M-context choice; go there first, then A/B 65536 if the startup line
leaves 700+ MiB free. Do not set 0 (all-in-VRAM): 10.31 GiB of KV would leave the expert cache ~1100 slots
(~11%), worse than the overflow reads you have now.

### 4.3 `--prefill 4096` — keep it

It is the repo's standard for this family (the Q4-GGUF start line carries `--prefill 4096`,
terminal/strata_control/qwen4_family.py:644-645) and the 4090 community bench measured 4,806 tok/s on 4K
prompts with it (its README:21, 38). `auto` picks the largest chunk up to 8192 the expert cache can lend
(installed binary's `--help`); the 3090 1M bench used `auto` and got 3.2-3.7K tok/s (its README). Chunks
above 8192 change first-token rounding slightly (KL ~1e-4 vs 8192; docs/DETAILS.md:1535-1536). At 8-16 slots
the repo measured prefill 2048 best (docs/QWEN4_35B.md:266-271) — that is a many-users result, not yours.

### 4.4 `--vram-reserve-mib 512` — keep it

Every repo bench on Linux uses 512 (docs/QWEN4_35B.md:49, 122, 149; the 3090/4090 bench command lines). Your
log shows 768 MiB free after the cache was written **[log]** — healthy. The reserve is deducted before the
expert cache is sized (docs/DETAILS.md:460-461); raise it only if the engine prints a LOW warning, and use
the value it prints. (The 17084 MiB case in docs/DETAILS.md:1656 is an AMD/WDDM card, not this one.)

### 4.5 Rope: no scaling flags; `--yarn-orig-ctx 1048576` silences a stale warning

- The model is natively 1M: "Context Length: 1,048,576 natively" and "a native 1,000,000-token context
  window" **[card]** (https://huggingface.co/Qwen/Qwen4-35B-A3B; https://huggingface.co/blog/qwen4). Your
  trunk40 file carries `qwen4exp.context_length = 1048576` (read from the GGUF metadata of
  trunk40-UD-Q8_K_XL.gguf on this machine), `rope.freq_base = 1e7`, and **no** `rope.scaling.*` keys.
- The warning in your log ("--max-context 1048576 is past the model's trained context of 262144 ... **[log]**")
  comes from a stale engine default, not from the model: the rope config's `orig_ctx` defaults to 262144
  (engine/include/strata/kernels/rope_scaling.hpp:63), and the engine only overrides it from GGUF keys
  `<arch>.rope.scaling.type/factor/original_context_length` (engine/src/program/generate.cpp:5959-5962),
  which this artifact does not ship (the code comment says so: "the artifact today ships none",
  generate.cpp:5937-5938). The warning itself compares `--max-context` against that default
  (generate.cpp:6030-6037).
- With scaling type `none`, every scaling knob is inert — "none is the trained rotation, exactly"
  (generate.cpp:6016-6026) — so positions past 262144 rotate by the trained angles and nothing else changes.
  The repo's 1M needle run used no rope flags at all (docs/QWEN4_35B.md:73-75).
- `--yarn-orig-ctx 1048576` (generate.cpp:1327: "the trained context the correction targets (0 = 262144)")
  makes the warning honest without touching any rotation: it only feeds the warning text and the (inactive)
  yarn math **[inference from generate.cpp:6016-6037]**. **Status: NOT in the config** — removed at the
  owner's request 2026-12-05; the stale-default warning stays in the log and is harmless. The real fix is
  upstream: read `qwen4exp.context_length` instead of defaulting to the Flash-Next-era 262144.
- Nothing found says this model needs rope/YaRN beyond 1M: the model card gives no scaling guidance at all,
  and the Qwen3.8-Next design report (arXiv:2608.30320) describes the architecture, not an extension
  procedure. If you ever run past 1,048,576, that is extrapolation territory and worth re-checking then.
- This matters for the KV question too: at 1M the positions are in-distribution, so the only long-context
  quality axis is the KV format (§2), not rope extrapolation.

### 4.6 Vision, thinking, RAM

- Vision stays as configured: the CPU reader (`strata-vision`, `gpu: false`, 8 threads) holds no VRAM and
  is the verified path for this model (docs/QWEN4_35B.md:197-221). Your log's engine line carries `--vision`
  and the server runs the reader beside it **[log]**.
- `effort: xhigh`, `thinking: on` are run-config keys, not engine args; they map to the model's
  `reasoning_effort` (docs/SETTINGS.md:771-772, 786; the model card documents xhigh/high/low/off
  **[card]**). Untouched by anything above.
- RAM budget at 1M with the changes above: pinned KV 10.31 GiB + PLE Q8 table ~21.8 GB + expert RAM arena
  (the Q8 shard is 40.5 GB; ~11.6 GiB stays in VRAM after MTP) + conversation cache 27 GiB
  (serve adds `--conversation-cache-mib 27648` **[log]**) ≈ 85-90 GiB of your 128 GB. Fits, with room for
  the OS. The 3090 bench hit swap at 4x1M slots on 62 GB because each slot pins its own K/V (its notes) —
  one slot is fine.

## 5. Open questions and not-verified items

1. **No KL/needle numbers on UD-Q8_K_XL itself.** The format KL table (int8 0.0070 etc.) was measured on
   UD-Q4_K_XL on an A6000 (docs/QWEN4_35B.md:87-88), and the q36 KL table is a different engine. Same KV
   code path and same architecture, but the user's exact build has no published quality sweep. The 1M needle
   pass with int8 (docs/QWEN4_35B.md:73-75) is the closest direct evidence.
2. **MTP acceptance on this exact combination** (4090 + UD-Q8_K_XL + 1M + expert cache at ~36%) is unmeasured.
   The nearest data points: 33-51% on UD-Q8_K_XL at 262K on sm_70 cards (3x-Tesla notes), 40.3% at spec 4 on
   V100 (docs/QWEN4_35B.md:191), and the 3090's spec-2-wins result at 1M. Expect the acceptance range, not a
   point value; measure with the STAT line after the change.
3. **The net effect of MTP's 1.96 GiB on your expert hit rate** (90% now at 42.5% coverage **[log]**; the
   3090 held 99.2% at 79% coverage with Q4) is an inference, not a measurement. A/B with and without
   `--mtp` on your own prompts before committing.
4. **The "3.09 GiB pinned" figure in docs/QWEN4_35B.md:76** does not match the per-token arithmetic for 1M
   int8 (10.31 GiB; the engine log and the 3090 bench both say 10.31). It equals 3 QSA layers' worth
   (3 x 1,056 B x 1,048,576 = 3.09 GiB) — possibly an engine-log artifact of that run or a typo. Unresolved;
   the 10.31 GiB figure is the one to plan with.
5. **The installed binary's help says `--kv-resident` min is 20480** while the 0.1.75.1-era source floor is
   4096 on CUDA (engine/src/core/layer.cpp:789-800) and your log proves 4096 was accepted. The help text is
   stale; behavior is what the log shows.
6. **Whether llama.cpp's f8_e4m3 K-cache collapse (#33359) applies to Qwen4's K channels** is untested in
   Strata. Strata's fp8 is "E4M3 with the int8 pool layout (one fp16 scale per 64 values)"
   (docs/QWEN4_35B.md:86), which is not llama.cpp's naive f8 path, and Strata's own fp8 KL (0.0080) shows no
   collapse — but no MATH-style eval backs it.
7. **Route B (BF16 route) VRAM cost** is unmeasured in the repo (the `mtp-rt` folder is 923 MiB on disk;
   qwen4_family.py:632). The 1.96 GiB figure is for the converted Q8 sidecar (Route A).
8. **llama.cpp's 1M-with-MTP limit on 24 GB:** the 3090 bench notes say "1M with MTP does not fit in 24 GB"
   for upstream llama.cpp master 59b7165 (its notes; llama.cpp keeps the full-precision KV of the MTP block
   and larger buffers). Strata's streaming design is what makes 1M + MTP viable on this card — one reason
   not to read upstream's fit numbers as Strata's.
