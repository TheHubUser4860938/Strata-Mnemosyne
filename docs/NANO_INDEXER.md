# Nano on Ada: why prefill slows at two different lengths

This is a guide to the experimental fork, not configuration advice for
stock Strata. Start with the [Ultra settings](NEMOCHONK.md#experimental-nano-ultra-settings-in-this-fork)
and the numbered-list workload in [Strata issue 12075](https://github.com/Niko1221/Strata/issues/12075).
The two problems are different: the **configured capacity** determines
the allocation, but the **current prompt position** determines how many
queries can share it. Neither fix reduces the context, drops experts or
changes the BF16 cache to a lower precision.

## 1. The smaller window can run slower

The sparse attention indexer scores previous keys and selects 2,048 for
attention. A score row uses one FP32 value per position through the end
of the current chunk. Here is the arithmetic for a 4,096-token chunk
starting at 262,144. The example assumes `Tmax=4096`.

```python
end = 262144 + 4096
for capacity in (524288, 1048576):
    floats = 8 * capacity
    rows = floats // end
    merged = (128 // rows) * rows
    print(floats * 4 // 2**20, rows, merged)
# MiB, ordinary rows, merged rows
# 16 15 120
# 32 31 124
```

The 120-row batch looks wide enough, but the original tensor dispatch
tests the **ordinary** width against 16. So the smaller window drops to
vector scoring. `NCX_IDX_FIT=1` uses the 1M score budget on eligible
intermediate windows. The planner and allocator both call
[`idx_workspace()`](../engine/src/nemochonk/ncx/ncx_main.cu).

```cpp
if (sizeof(targets) == sizeof(int) && targets[0] == 890 && on("NCX_IDX_FIT") && default_on("NCX_IDX_FAST"))
    return {8 * 1048576, std::max(base.selector, selector)};
```

This branch requires a Linux NVCC single-target SM89 build, a staged
or eligible mirrored path, borrowed prefill and fast selection. The
capacity must be **above 65,536 and below 1,048,576**. At 512K the extra
scores cost 16 MiB; selector scratch is separate. At 1M the base already
has 32 MiB. `NCX_IDX_SEL128=1` alone can reserve 128 × 6,400 selector
words at 128K–512K for wide or sieve selection; it cannot widen a score
tile. Extra scratch competes with hot experts. Check decode too.

For a narrow upstream review, start with
[selector sizing](https://github.com/TheHubUser4860938/Strata-Mnemosyne/commit/de75760a8)
and [FIT](https://github.com/TheHubUser4860938/Strata-Mnemosyne/commit/a0911b9af).
The useful invariant is sufficient score capacity for the dispatch, not
a requirement to adopt every fork switch. [PR 10725](https://github.com/Niko1221/Strata/pull/10725)
borrows from the expert pool instead. Do not count the same recovered
tensor dispatch twice.

## 2. A larger window stops helping past 512K input

At `end=528384`, even 8,388,608 floats hold only 15 complete rows.
The fork can use **temporary** space beyond both K/V planes to score
multiple ordinary tiles together. It does not increase the permanent
32 MiB allocation again. See [`KvStage::score_space`](../engine/src/nemochonk/ncx/ncx_kvarena.hpp)
and `Engine::run_dsa` in [ncx_main.cu](../engine/src/nemochonk/ncx/ncx_main.cu).

```cpp
const int batch = eligible ? (wide_rows / dyn_tile) * dyn_tile : 0;
float* const batch_scores = eligible ? stage->score_space(d_row_buf_bytes, p0 + T, batch, idle) : nullptr;
```

`NCX_IDX_BATCH` packs whole tiles of width 8–31 after 256K, up to
128 rows. A missing buffer or a short remainder takes the regular
path. `NCX_IDX_TC64` allows tensor scoring of eligible merged tiles;
[TC64_LONG](https://github.com/TheHubUser4860938/Strata-Mnemosyne/commit/395214a28)
adds a specific exception for widths below 16:

```cpp
const bool long_tc = idx_tc64_long && merged && dyn_tile < 16 &&
                     p0 + t0 >= 524288 && p0 + t0 <= 1048576 - tc;
```

This does **not** waive the other dispatch checks. The tile must fit
entirely in the long range. `NCX_IDX_SIEVE_LONG` independently extends
[key selection](https://github.com/TheHubUser4860938/Strata-Mnemosyne/commit/cfd08ebc6)
through 1M. It can run with vector scores. A `BITMAP_LONG` log line is
a path taken under that switch, not another knob.

**Numerical limit:** tensor and vector reductions can rank nearly tied
keys differently. In an earlier 32-row Ultra diagnostic the generated
answer and KL checks passed, but 25 rows missed the local logit-delta
limit and three missed the cosine limit. The first changed key was at
position 524,771 in layer 5. Isolating tensor scoring reproduced the
discrepancy; selection alone matched the vector reference. That is why
`NCX_IDX_TC64_LONG` remains opt-in. Exact top-k means exact **for the
scores supplied**, not that two reduction orders supply identical scores.

## v0.2.46 compatibility check, December 29

The [release merge](https://github.com/TheHubUser4860938/Strata-Mnemosyne/commit/96af9a1b0)
brings in upstream `d339af10f`. The [tested source](https://github.com/TheHubUser4860938/Strata-Mnemosyne/tree/b69d99811d656270087b3d78afbd563c868d3192)
includes the subsequent GGUF experiments. The binary was built locally
before splitting those changes into commits. It is not the stock binary.

| Input / window | Prefill tok/s | Decode tok/s | First content / total s | Hot slots at start → after growth | Expert hit rate | GPU kJ |
|---|---:|---:|---:|---:|---:|---:|
| 360,448 / 524,288 | 8,346.7 | 186.9 | 43.400 / 44.654 | 4,122 → 3,823 | 34.6% | 6.25 |
| 786,432 / 1,048,576 | 6,773.3 | 181.7 | 116.556 / 117.809 | 4,038 → 3,486 | 25.8% | 16.68 |

One fresh Terminal start per row. Both returned the exact 239-token
sequence, stopped naturally and reused zero input tokens. The
[v0.2.45 observations](https://github.com/Niko1221/Strata/issues/12075)
were 8,350.3 / 196.1 and 6,721.1 / 189.2 prefill / decode tok/s.
Decode was lower on both new starts. These short outputs and separate
starts do **not** establish a release regression or speedup. CPU checks
ran concurrently. No new off/on comparison or quality qualification.

* Single RTX 4090 24 GB, driver 620.85.02, Ryzen 7 9800X3D, 128 GB,
  CachyOS Linux. NCX 0.1.98, Ninja Release, CUDA 13.5.79, GCC 16.2.1,
  SM89, default fleet RPATH and CUDA flags. Incremental
  `cmake --build build-nemochonk --target ncx -j4`. Executable SHA-256:
  `812db7ca60ce205a935bd717cdb12798a7723ab515f107704ef71b59e3a1eb80`.
* Derisked Ultra, CPU vision, BF16, 16,384 resident rows, DMTP-5
  512/512, 128 scratch slots, 1,650 MiB reserve (`--vram-gib 22.03`).
  Use the linked Ultra profile plus `NCX_KV_TYPE=bf16`, `NCX_IMG_SUPER=1`,
  `NCX_KV_FIRST=1` (inactive with a prefix), `NCX_IDX_SEL128=1` and
  `NCX_IDX_FIT=1`. Only the 1M row adds `NCX_IDX_TC64_LONG=1` and
  `NCX_IDX_SIEVE_LONG=1`. Keep the 35,000 MiB conversation cache.
* From `terminal`, run `.venv/bin/python serve/server.py --engine strata
  --config "$PROFILE" --port 8001` with a separate copy of the profile
  per row, pointing `exe` at the local `strata-nemochonk` copy of `ncx`.
  Run the issue's Python client with `ctx` and a single `lengths` entry
  from the table. Each start includes the 32,768-token warm-up.
* Middle-half clocks ≥2,925 / 12,001 MHz graphics / memory. NVML energy
  deltas use the first and last samples within each measured request,
  not wall power. Maximum in-request gaps were 41.8 / 44.3 ms. The
  largest gap including startup was 3.42 s. Sampled process-run device
  peaks were 23,093 / 23,067 MiB, not continuous high-water marks.

```text
both: [ncx] NCX_IDX_BATCH: p0=262144 rows=31->124 tc64=1
1M:   [ncx] NCX_IDX_BITMAP_LONG: p0=524288 rows=120
1M:   [ncx] NCX_IDX_SIEVE_LONG: p0=528368 rows=15
```

The deep run logged 806.85 GiB of **cumulative** expert uploads
(277,800 copies), not 806.85 GiB resident. The shorter run logged
358.27 GiB (123,618 copies). Neither count measures K/V traffic.

## Reading the dispatch

These are implementation notes from source. A switch permits work; it
does not prove the work ran or that the option improved throughput.
For the `NCX_IDX_` options below, the names omit that prefix.

| Option | Work saved and boundary |
|---|---|
| `WIDE` | At 64K–256K, combine 32- or 64-row tiles into 128 when score space and selector scratch fit. Retry the ordinary width if the wide scorer declines. |
| `HOLD` | Keep one 64-query panel live across four consecutive key tiles instead of reloading it for each tile. See [panel scoring](../engine/src/nemochonk/ncx/ncx_idx_hold.cuh). |
| `SIEVE`, `EARLY` | Estimate a cutoff from a sample, count surviving IDs and finish exactly. `EARLY` starts eligibility at 64K instead of 128K. A poor cutoff costs extra work, not permission to discard a winner. |
| `BITMAP`, `WIDEMASK` | Record qualifying keys as bits, then replay selected work. Borrowed scores leave the regular buffer free for masks. `WIDEMASK` extends this to wide tiles. A completed bitmap selection skips the separate sieve pass. |
| `SIEVE_LONG`, `PILOT64` | The [long layout](../engine/src/nemochonk/ncx/ncx_topk_sieve.cuh) covers 256 instead of 128 chunks of 4,096, keeping 6,400 scratch words per query. The default long pilot samples one key per 128; `PILOT64` samples more densely on the deep bitmap path. Out-of-range candidate counts trigger dense work. |
| `PAR` | Split a long exact radix selection across blocks, retaining index ordering and tie rules. This is a fallback when the earlier selectors did not finish. See [parallel selector](../engine/src/nemochonk/ncx/ncx_topk_par.cuh). |
| `STRIPE`, `RADIXCUT` | For merged 256K–512K bitmaps, pair query panels over the same key stripe, or skip the final radix pass when the full cutoff bin fits. Stripe takes priority. |
| `PAIR`, `FAN` | On eligible recorded DMTP verification windows of 2–8 rows at ≥128K, reuse keys across queries. `FAN` tries the six-row specialization first and requires `PAIR`. |
| `TAILFAN`, `TAILFAN_DECODE`, `DEEPFAN` | Share key reads on short unmerged vector remainders, separately on verification, or across six queries in deep merged vector work. These do not replace a successful tensor dispatch. |
| `WIN` | Request the upstream small-window scorer with split K/V. Outside a split the upstream default is retained. |

## Where the memory and time go

* **K/V placement.** `STRATA_NCX_KV_RESIDENT=16384` puts the prefix on
  the GPU, the suffix in host memory and the index on the GPU. `4096`
  is a smaller prefix. `host` means no persistent GPU K/V rows; `0`
  means no split. `STRATA_NCX_KV_STAGE=1` copies the layer's needed K/V
  into idle GPU scratch for reuse instead of repeatedly reading across
  PCIe. Host-only `NCX_KV_FIRST` reuses fresh projections for the first
  chunk; `NCX_KV_VERIFY` refills scratch after selection for eligible
  short six-row verification windows. Refill matters after draft rejection.
  `NCX_KV_TYPE=q8_0` stages packed rows and **changes precision**; it was
  not used for the BF16 comparisons.
* **Expert workspace.** `NCX_ROW_FREE` omits unused FP32 expert scratch
  on supported INT8 paths. `NCX_SCRATCH_MAX` caps temporary expert slots:
  more can mean fewer transfer groups but fewer resident experts.
  `NCX_PP_ROUTED` uses both chunks' routes to avoid unused uploads;
  `overlap` starts resident work during route readback. `NCX_PP_FIRST`
  overlaps delivery of the first token with pool restoration, not the
  rest of generation. `NCX_IMG_SUPER` lets long image turns use borrowed
  batches without enabling drafting for new images.
* **Packed expert kernels.** [Grouped INT8](../engine/src/nemochonk/ncx/ncx_expert_grouped_i8.inc)
  uses a padded 132-float pitch for `NCX_I8_XPOSE` and places W2 data
  and scales together for `NCX_I8_W2PACK`. `NCX_I8_W2PIPE` pipelines
  activation halves; `NCX_I8_MMAW1` tests a compiler scheduling hint.
  `NCX_I8_GROUPSCAN` parallelizes expert work offsets and `NCX_ROUTER_RED`
  uses warp reductions for target routing. These are separate experiments.
* **Decode.** `NCX_POOL_HEAT` ranks experts by usage per byte;
  `NCX_HEAT_DENSE` caches those scores. `NCX_ADMIT_MARGIN=0.75` lets
  a miss use scratch rather than evict a substantially hotter expert.
  `NCX_ROUTE_FIRST` posts routing IDs early. `NCX_MISS_TAIL` lets earlier
  pairs execute during the last upload. `NCX_MTP_IO` captures transfers
  inside [draft graphs](../engine/src/nemochonk/ncx/ncx_dmtp.inc);
  look for `replayed captured transfers`. `STRATA_NCX_DFLASH2=0`
  keeps the alternate drafter out of this DMTP-5 comparison.

## GGUF is a separate experiment

Terminal's automatic `--kv-resident` uses a streamed hot cache, not
the packed split above. `NCX_IDX_MIRROR` can lend idle row storage
only when the active K, V and index all point at the borrowed GPU
mirror. A host index, transient mirror or decode does not qualify.

As of **v0.2.47**, streamed NCX tries to keep the entire index on the
GPU by default ([PR 12312](https://github.com/Niko1221/Strata/pull/12312)).
This replaces the fork's opt-in allocation, not the K/V hot cache.
`NCX_KV_IDX_VRAM=1` still works. If a layer cannot allocate the full
index, it can fall back to a prefix. The fork selects the scorer before
redirecting reads so that index placement alone does not change the
reduction. This release also [invalidates rewritten draft rows](https://github.com/Niko1221/Strata/pull/12303).

At 1M capacity with 16,384 resident rows, the extra allocation is
`(1048576 - 16384) * 8 * 256` bytes, or 2,016 MiB (992 MiB at 512K).
This can displace hot experts even on short requests. Look for
`NCX_KV_IDX_VRAM: device scan` after crossing the resident limit.
It confirms a device scan, not that every layer fit. Set
`NCX_KV_IDX_VRAM=0` and restart to return to the prefix-only index.
With SSD spill, conversations extending beyond the RAM-backed K/V
rows are not parked for reuse.

`NCX_ROW_FREE_GGUF` removes unused FP32 planes on eligible IQ paths.
`NCX_PP_R4_ROWS` puts repacked weights and descriptors **after** the
maximum score tile. It leaves IQ3_XXS raw to avoid a scale-rounding
change. Ordinary spare-space R4 unpacking is a separate existing path.
See [allocation checks](../engine/src/nemochonk/ncx/ncx_pp_routes.hpp).

`NCX_IQ_XPOSE` and `NCX_IQ_W2PACK` select the [grouped IQ layouts](../engine/src/nemochonk/ncx/ncx_iq_experts.cuh)
on SM89 with four tiles. W2 keeps both Q8_1 scales and sums. The
`_GGUF` versions of `NCX_IMG_SUPER`, `NCX_MTP_IO`, `NCX_ROUTE_FIRST`
and `NCX_HEAT_DENSE` require independent opt-ins. See the
[eviction settings](NEMOCHONK.md#experimental-gguf-expert-eviction).

| Decode experiment | What changes | Decision |
|---|---|---|
| `NCX_MISS_TAIL_GGUF`, `NCX_MISS_W2_GGUF`, `NCX_MISS_PIPE_GGUF` | Overlap the final upload, delay only the W2 wait until W1 finishes, or split eligible pinned misses into three groups. The first eligible mode in that order wins. | No default change. |
| `NCX_HEAT_AUTO_GGUF` | At margin 0.75, admit an expert shared by the committed row and a later draft row when its density is above 50% and at most 75% of the victim's. This changes policy, not just search cost. | Leave off. |
| `NCX_MTP_TRIM_GGUF` | For greedy generation, compare estimated extra accepted tokens with the cost of another draft and verification step. Periodically probe again. The target still verifies proposed tokens. | Leave off; not a sampled-mode optimization. |
| `NCX_DCUT` | Stop extending low-confidence drafts. The 0.40 sampled trial had no matched uncapped control and included incorrect generated test expectations. | Keep Ada's 0.22; no causal claim. |

Do not infer GGUF correctness from the packed Ultra runs. In particular,
the streamed hot cache has separate upstream reports about
[rewritten draft rows](https://github.com/Niko1221/Strata/issues/12302)
and [verification capacity](https://github.com/Niko1221/Strata/pull/12355).
Neither report is a diagnosis of a particular generated answer here.

For scale, the separate IQ3_S greedy screen on the v0.2.46 fork binary used
one 1M window, a 16K streamed resident cache, 800 MiB reserve, and
two starts per setting in A–O–D–C–C–D–O–A order. The 20,752-token
fresh input measured prefill; decode pools the same 2,609 code and
940 writing tokens. These are not Ultra timings.

| One change to the saved IQ3_S profile | Prefill tok/s | Code + writing tok/s | Client s for code + writing |
|---|---:|---:|---:|
| A: none | 5,602 | 199.88 | 18.458 |
| O: pipelined misses | 5,638 | 202.28 | 18.250 |
| D: draft trimming | 5,750 | 201.70 | 18.300 |
| C: adaptive admission | 5,743 | 200.17 | 18.445 |

No option cleared the 2% decision threshold. The decode switches do
not explain differences in prefill by themselves. Separate temperature-1
screens had an incorrect timestamp with pipelining at High and another
with adaptive admission at Max. Some outputs hit length limits. Those
screens did not establish a cause or a sampled-mode speed comparison.
