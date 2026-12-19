# NemoChonk-Nano-95B model architecture and Strata PR #10138 — primary-source research

Date of research: 2026-12-19. Scope: architecture facts from primary sources, implications for a
single RTX 4090 (`sm_89`, 24 GiB) at batch=1, and PR #10138 changes since ~2026-12-18. No engine
code was edited for this note.

## Sources and method

| # | Source | What was taken from it |
|---|---|---|
| S1 | Model card: <https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview> | Headline specs, provenance, serving/MTP notes, limitations |
| S2 | HF REST API: <https://huggingface.co/api/models/mistralai/NemoChonk-Nano-95B-A7B-Preview> | File list (10 files), repo sha `8b1fcd4…`, `lastModified 2026-12-18T17:04:27Z` |
| S3 | Upstream raw params: <https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/raw/main/params.json> | Full architecture/quantization config |
| S4 | Local ground truth: `/home/eugene/Strata-data/models/NemoChonk-Nano-95B-A7B-Preview-Derisked/params.json` | Compared byte-for-byte with S3 (`diff` clean; sha256 `71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297`) |
| S5 | Local safetensors headers: `/home/eugene/Strata-data/models/NemoChonk-Nano-95B-A7B-Preview-Derisked/consolidated.safetensors.index.json` (names→shards, 60,861 tensors) plus the JSON header of each `consolidated-0000{1..4}-of-00004.safetensors` (the index itself carries no shapes/dtypes) | Tensor names, shapes, dtypes; dtype inventory below |
| S6 | Local tokenizer: `/home/eugene/Strata-data/models/NemoChonk-Nano-95B-A7B-Preview-Derisked/tekken.json` | `config.version`, `config.pattern`, vocab counts |
| S7 | PR #10138 page: <https://github.com/Niko1221/Strata/pull/10138> and GitHub REST API <https://api.github.com/repos/Niko1221/Strata/pulls/10138> (+ `/commits`) | PR body, comments, commit list. API at fetch time: state `open`, not draft, HEAD `2215db7b77e4d52a45e62bcae409d8be570bc14b`, 268 commits, updated `2026-12-19T12:21:31Z` |
| S8 | Individual commits on the PR timeline, e.g. <https://github.com/Niko1221/Strata/pull/10138/commits/4f808356439df481cbfd787801431853bd3c49a8> (Round-5), `…/commits/b0881a2b6f3a829bf28a7088bbd56995adeb698`, `…/commits/a95569cd78bd6df5df5e025a1ee4f6f63b574ddd`, `…/commits/3398aa1937ae41efa5f2cbad37e92a24161835bb` | Commit messages quoted/paraphrased in §C |

`gh` was unavailable in this environment, exactly as follows: `gh pr view 10138 --repo Niko1221/Strata`
printed `gh shim: no token (set GH_TOKEN, or add the fork remote in
/home/eugene/Projects/oma/open-math-agents)` (`gh --version` reports `gh version 2.63-shim
(curl/python stand-in)`). The PR was therefore read via webfetch of S7 plus the unauthenticated
GitHub REST API. The PR web page collapses some items ("281 hidden items Load more…"); the commit
list in §C was reconstructed from the REST commits endpoint, not from the rendered page alone.

Claims below are tagged with their source. Statements labelled **Derived** are arithmetic from
S3–S6 shapes/counts, not statements made by Mistral or the PR.

---

## (a) Architecture facts

### A.1 Headline card claims

- 95.2B total / 6.7B active parameters; "small enough to serve on a single GPU"; "runs on one H100
  or H200"; 1M-token context; text+image in, text out; precision listed in the spec table as
  **MXFP4**; required hardware "1x H100 or 1x H200 (FP8)". [S1]
- Provenance: "Mixture-of-experts architecture with **72 sublayers, 512 routed experts (top-10)
  plus a shared expert, shortcut MoE, multi-token prediction trained from scratch, and a GDP
  linear-attention hybrid**"; "Trained with the Muon optimizer (AdamW for the router) at **MXFP8
  precision**"; pretrained from scratch, jointly with NVIDIA (Nemotron Coalition), on Megatron.
  [S1]
- Serving: the recommended path is Mistral's vLLM fork (`mistral/Mistral5-NemoChonk-Preview`),
  explicitly "a *reference implementation*" and "not max brrrr"; both checkpoints "include 3-token
  MTP speculative decoding"; example serve uses `--max-model-len 1048576` and
  `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`. Blackwell source builds
  use SM100 sparse-MQA FlashMLA kernels; precompiled wheels use Triton sparse-MQA instead. [S1]
- Tokenizer in the spec table: "n4-v6 (~262k vocabulary)". Sampling recommendation:
  `temperature=1.0, top_p=1.0, min_p=0.005`. [S1]

### A.2 Config-level architecture (upstream params = local params, verified identical)

Base trunk [S3/S4]: `dim=3072`, `n_layers=72`, `head_dim=256`, `n_heads=16`, `n_kv_heads=1`,
`hidden_dim=12288`, `vocab_size=262144`, `tied_embeddings=false`, `max_position_embeddings=1048576`,
`rope_theta=10000.0`, `norm_eps=1e-5`, `unemb_logits_in_fp32=true`, FFN type `squared_relu` with
`tanh` clamp scale 16.0.

The 72 entries are **sublayers**, not 72 full transformer blocks. `hybrid_layer_pattern` is
`M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-` (72 symbols) [S3/S4].
Counting from the pattern and from S5 tensor presence, the counts reconcile exactly:

| Sublayer kind | Count | Where the weights live in the checkpoint [S5] |
|---|---:|---|
| `M` — GDP linear-attention sublayers | 32 | `layers.{0,2,4,7,9,…}.attention.*` with `decay.*`, `*_conv1d.*`, `wo_gate.*` |
| `*` — DSA sparse-attention (MQA) sublayers | 8 | `layers.{5,12,21,30,39,48,57,64}.attention.*` with `attention.indexer.*` |
| `E` — routed-MoE FFN sublayers | 28 | `experts.*`/`gate.*`/`shared_experts.*` attached to the preceding attention layer index (e.g. pattern position 6 = `E`, weights under `layers.5.*`) |
| `-` — dense FFN sublayers | 4 | `layers.{1,3,69,71}.ffn.ffn.w1/w2` (FFN-only entries with no attention tensors) |

40 attention sublayers + 32 FFN sublayers = 72 [S5, derived by grouping headers]. Every sublayer
also carries a wide-residual connection: `attention_connection.{reader,writer}.read_logit` /
`write_logit` / `writer.discount.retention_logit`, each shape `[3]`, and the FFN equivalents — 72
connections in total [S5]. `residual.wide_residual` = 3 residuals, `wide_embedding=false`,
`write_init_scale=0.01`, retention `init=0.999`, `max_forget=0.1` [S3/S4].

### A.3 GDP (gated delta product) sublayers — 32 of 40 attention sublayers

Config [S3/S4]: `gdp.n_qk_heads=24`, `n_v_heads=24`, `qk_head_dim=128`, `v_head_dim=64`,
`conv_kernel_size=4`, `output_gate="mamba2"`, decay activation `softplus` (no lower bound),
`num_householder=3`.

Tensor shapes per GDP sublayer [S5, e.g. `layers.0.attention.*`]: `wq [3072,3072]` (24×128),
`wk [9216,3072]`, `wv [4608,3072]`, `wo [3072,1536]`, `wo_gate [1536,3072]`, `q/k/v_conv1d.weight`
`[3072|9216|4608, 4]`, `decay.A_log [24]`, `decay.dt_bias [24]`, `w_decay [24,3072]`, `w_beta
[72,3072]`, `attention.o_norm.weight [1536]`. All BF16, and **none** of the GDP linears has a
`.qscale_weight` [S5]. **Derived:** `wk`/`wv`/`conv1d` inputs are exactly 3× the naive
24-head widths (9216 = 3×3072, 4608 = 3×1536) and `w_beta` has 72 = 24×3 rows, consistent with
the configured `num_householder=3` expansion; the checkpoint alone does not prove the recurrence
equations.

### A.4 DSA (DeepSeek-style sparse attention) sublayers and the indexer — 8 of 40

These 8 sublayers are multi-query attention: `n_heads=16`, `head_dim=256`, `n_kv_heads=1`
(main config) [S3/S4], i.e. per sublayer `wq [4096,3072]` (16×256), `wk [256,3072]`,
`wv [256,3072]`, `wo [3072,4096]` [S5, e.g. `layers.5.attention.*`].

Indexer config [S3/S4]: `dsa.topk=2048`, `n_heads=4`, `head_dim=128`, `rope_head_dim=0`,
`match_nope=true`, `ssmax_scaling=false`, `norm_eps=1e-6`, `fp8_indexer=true`,
`fp8_kv_cache=true` (main trunk). The `sharing` string has 72 comma-separated entries and the
string `full` occurs at exactly indices 5, 12, 21, 30, 39, 48, 57, 64 — the same 8 sublayers that
carry indexer tensors [S3/S4 + S5].

Indexer tensors per DSA sublayer [S5]: `indexer.wq_b.weight [512,3072]` (= 4 heads × 128) **with**
`indexer.wq_b.qscale_weight [512,96]` (F32); `indexer.wk.weight [128,3072]` BF16 with **no**
qscale; `indexer.weights_proj.weight [4,3072]` (per-head scoring weights) BF16, no qscale;
`indexer.k_norm.{weight,bias} [128]`, `indexer.q_input_norm.{weight,bias} [3072]`.

**Derived from shapes:** one shared indexer-K projection (128-dim, one head's worth) scored
against 4 indexer-Q heads, with a learned per-head weight projection; RoPE head-dim 0 for the
indexer. What `sharing="full"` means mechanically (indexer computed at that sublayer vs shared
from an earlier one) is **not** stated in S1/S3 — see §D.

### A.5 MoE: latent shortcut MoE, 512 routed experts top-10 + 1 shared

Config [S3/S4]: `moe.num_experts=512`, `num_experts_per_tok=10`, `expert_hidden_dim=4096`,
`expert_latent_dim=768`, `expert_latent_rms_norm=true`, `num_shared_experts=1`,
`routed_scale=3.16`, `shortcut_moe_pos1=true`, `renorm_strategy="NORMALIZED_SIGMOID"`,
`use_load_balancing_bias=true`, `router_bias_space="score"`, `first_k_dense_replace=0`,
`route_every_n=1`, `experts_fake_quant="mxfp4"`.

Per MoE sublayer [S5]: router `gate.weight [512,3072]` BF16 + `router_biases [512]` F32;
latent projections `routed_expert_up_proj.weight [3072,768]` and
`routed_expert_down_proj.weight [768,3072]` BF16 + `routed_expert_norm.weight [768]`;
`shortcut_moe_pre_norm.weight [3072]`; shared expert `shared_experts.w1 [4096,3072]` /
`w2 [3072,4096]` BF16, each **with** an F32 qscale `[4096,96]` / `[3072,128]`.

Per routed expert [S5], both matrices are stored packed U8 (MXFP4):
`experts.{e}.w1.weight [4096,384]` + `w1.weight_scale [4096,24]`;
`experts.{e}.w2.weight [768,2048]` + `w2.weight_scale [768,128]`.
**Derived:** 384 bytes = 768 latent values at 2 values/byte, and 24 scales = 768/32
(one scale per 32 values); symmetrically w2 packs 4096 values into 2048 bytes with 128 scales.
So each expert is `768 → 4096 → 768` through a low-rank latent bottleneck (`expert_latent_dim=768`
vs trunk `dim=3072`), and the "shortcut" path adds the dense/latent-projection branch alongside
the routed experts (exact shortcut topology is in reference code, not in S1/S3 — §D).

### A.6 MTP head

Config [S3/S4]: `mtp.n_layers=1`, `mtp.depth=3`, `is_moe=true`, `shortcut_moe=true`,
`target_activation_layers="-1"`, `norm_strategy="megatron"`, its own DSA block identical to the
main one (`topk=2048`, 4 indexer heads, 128 head-dim) except `fp8_kv_cache=false` and
`sharing=null`. Card: both checkpoints include 3-token MTP [S1].

Tensors [S5]: one full MoE sublayer (`mtp_layers.0.*`: gate, 512 routed experts with the same
U8 MXFP4 shapes as A.5, shared expert with qscales, latent projections, one DSA attention
sublayer with indexer) plus `mtp_linear.weight [3072,6144]` BF16 with qscale `[3072,192]`,
`mtp_norm.weight`, `mtp_norm_e.weight`, `mtp_norm_h.weight` (all `[3072]`).
**Derived:** 6144 = 3072 (embedding-side) + 3072 (hidden-side), consistent with fusing the
target-token embedding and previous hidden state through one linear; this is inference from
shapes/names, not a documented equation.

### A.7 Quantization: what was trained, what is on disk, what is served

- Card spec table says precision **MXFP4**; provenance says trained at **MXFP8** precision with
  Muon (AdamW for router) [S1]. Params: `experts_fake_quant="mxfp4"` and a `converted` stamp
  `PackMxfp4RoutedExperts=true` [S3/S4]. **Reading:** routed experts were fake-quantized to MXFP4
  during MXFP8 training and then packed; "MXFP4 native" in a hardware-native sense is *not*
  claimed by any primary source here. Whether "fake quant" implies QAT-grade exposure is not
  documented in S1/S3 (§D).
- Non-expert quantization config [S3/S4]: `qformat_weight="fp8_e4m3"`, `qformat_act="fp8_e4m3"`,
  `qscheme_weight="BLOCK"`, `qscheme_act="BLOCK"`, `block_size_out=1`, `block_size_in=32`,
  `use_ue8m0_for_qscales=true`, `qdynamic_act=true`, `quantize_attn_projections=true`,
  `quantize_indexer_q_projection=true`, `quantize_kv_a=false`.
- On disk [S5]: routed experts are packed U8 MXFP4 (above). **112** BF16 linears carry an F32
  `.qscale_weight` of shape `[N, K/32]` — 29 shared-expert `w1/w2` pairs (28 trunk + MTP),
  36 MQA `wq/wk/wv/wo` (8 trunk + MTP), 9 indexer `wq_b` (8 trunk + MTP), 8 dense-FFN `w1/w2`
  (4 layers), and `mtp_linear` — while the remaining BF16 linears (all 32 GDP sublayers'
  projections, embeddings, gates, latent projections, indexer `wk`/`weights_proj`, vision
  tower) have no qscale. Dtype inventory over all 60,861 tensors: U8 59,392, BF16 1,328,
  F32 141 (= 112 qscales + 29 router-bias vectors) [S5]. There are **no activation-scale
  tensors** in the checkpoint; `qdynamic_act=true` indicates activations are scaled dynamically
  at runtime [S3/S4].
- The checkpoint stores BF16 masters plus scales for those 112 linears, not FP8 values. PR
  #10138's independent reference audit (lij768423-svg, 2026-12-18, §C) states Mistral's serving
  path quantizes these at load (`W' = e4m3(clamp(W/s, ±448))·s`, scales
  `2^ceil(log2(amax/448))`, ~6% of elements on the E4M3 grid, ~2.7% relative-L2 change) and cites
  Mistral vLLM `model.py` 152–181. That reference-code claim was not re-fetched here (§D); the
  on-disk tensor facts above are from S5.
- So was the DSA indexer FP8-trained? Primary evidence: training was MXFP8 overall [S1];
  `fp8_indexer=true` and `quantize_indexer_q_projection=true` [S3/S4]; the indexer Q projection
  is one of the 112 qscale-carrying linears while indexer K and `weights_proj` are plain BF16
  [S5]. That supports "indexer Q is FP8-quantized with dynamic/block scales; indexer K storage
  follows the FP8 KV cache flag on the trunk (`fp8_kv_cache=true`, MTP `false`)" — it does not
  by itself prove the indexer was FP8-*trained* end-to-end (§D).

### A.8 Embeddings, lm_head, vision, tokenizer

- `tok_embeddings.weight [262144,3072]` BF16 and `output.weight [262144,3072]` BF16, untied
  (`tied_embeddings=false`), `unemb_logits_in_fp32=true` [S3/S4/S5].
- Vision tower [S3/S4]: 30 layers, hidden 2048, intermediate 6144, 16 heads, patch 14,
  merge 2, image tokens 10/12/13. On disk it is ≈3.31 GiB of BF16 [S5, derived sum]; a text-only
  deployment does not need it resident.
- Tokenizer [S6]: `config.version="v15"`, `num_vocab_tokens=262144`,
  `default_num_special_tokens=1000`; `vocab` list has 261,144 entries + 1,000 special tokens.
  `config.pattern` is the Unicode pre-tokenizer regex (`[^\r\n\p{L}\p{N}]?…`, number groups of
  1–3 digits, punctuation-run and whitespace alternatives; full string in S6). Note the naming
  mismatch: the card spec table says tokenizer "n4-v6" [S1] while `tekken.json` says version
  `v15` [S6]. PR #10138 consistently calls it "Tekken v15" [S7].
- Card limitations stated by Mistral: not best-in-class on offensive cyber; hallucination,
  prompt-format sensitivity, degradation beyond supported languages/languages beyond ~50;
  97.7–100% refusal on the tested malicious-cyber sets [S1]. Nothing in S1 quantifies routing
  skew, MTP acceptance, or indexer cost.

### A.9 Local "Derisked" copy vs upstream

- `params.json` is byte-identical to upstream S3 (verified by `diff`) [S4 vs S3].
- File list matches upstream (4 safetensors shards + index + params + tekken) [S2 vs S5 dir],
  plus one extra local file `nemochonk.eprof` (113 KiB, not in S2) [S5 dir listing].
- Index metadata `total_size=63283851710` [S5]; HF API `usedStorage=63324110958` [S2] — a
  ~40 MB (0.06%) difference with no per-file upstream sizes obtained (the HF tree-API query with
  `expand[]` parameters returned HTTP 400). **The meaning of "Derisked" is not documented in any
  local file examined, and weight-level identity with upstream was not verified** (§D). All
  shape/dtype facts in §A are from the local Derisked headers [S5].

---

## (b) Implications for engine optimization on RTX 4090 (`sm_89`), single GPU, batch=1

All byte/MAC figures in this section are **derived** from §A shapes unless tagged [S7]/[S8].
Assumptions are stated where a bandwidth/latency is needed; treat them as arithmetic inputs,
not measurements.

### B.1 Decode is a weight-bandwidth problem; batch=1 removes all amortisation

Per generated token (no MTP), the engine must read, at minimum:

- GDP projections: 32 sublayers × 122.7 MB BF16 ≈ **3.93 GB** [S5 shapes].
- Embeddings are lookup-only, but the lm_head GEMV reads `output.weight` = 805M params:
  1.61 GB BF16 per token, with fp32 logits over 262,144 vocab entries [S3/S5].
- Shared experts: 28 × (4096×3072 ×2 matrices). As BF16 masters that is 50.3 MB/layer
  (1.41 GB/token); FP8-converted at load it is 25.2 MB/layer (**0.70 GB/token**) [S5].
- Latent projections + gates: 28 × (2×4.72 MB + 3.15 MB) ≈ **0.35 GB/token** BF16 [S5].
- Routed experts: 10 per MoE sublayer × 28 sublayers = 280 expert activations/token.
  Each expert is 3,342,336 bytes on disk (w1+w2 values and scales) = 3.1875 MiB [S5], so a
  fully cold token streams **≈936 MB** of routed-expert weights; total routed storage is
  14,336 experts ≈ 47.9 GB (+512 MTP experts ≈ 1.71 GB) [S5].

**VRAM residency arithmetic (derived):** non-expert weights are 13.49 GB BF16 on disk;
FP8-converting the 112 qscale linears (2.61 GB → 1.31 GB) gives ≈12.19 GB, or
**≈8.9 GB text-only** if the 3.31 GB vision tower is not kept resident. On a 24 GiB 4090 that
leaves roughly 12–15 GiB for KV, activations and workspace before expert cache. At
3.1875 MiB/expert, a 10 GiB expert cache holds ≈3,200 experts ≈ **22%** of the 14,336 routed
slots (12 GiB ≈ 27%). Consequently **the router-hit rate of the resident expert cache is the
dominant decode lever at batch=1** — every miss is a ~3.19 MB fetch (or a CPU-pool expert
evaluation), and there is no cross-token batching to hide it. This matches the PR's own
single-GPU framing: its 2×3090 long-context table credits expert-profile/elastic modes and
reports host-RAM expert totals of 21.79–53.48 GiB [S7 PR body], and the 8 GiB-card report
(Senavi, §C) found only 6–7% of slots resident and a CPU-bound decode.

What primary sources do **not** give is the routing distribution itself (hot-expert skew,
per-layer entropy). Mistral publishes load-balancing machinery (`use_load_balancing_bias`,
`NORMALIZED_SIGMOID` renorm, `routed_scale=3.16` [S3/S4]) but no hit-rate statistics.
Any cache-sizing or placement decision therefore needs a measured profile on real prompts;
the PR's `--expert-profile` (persistent hot-expert preload, §C) exists precisely because of
this gap. Do not assume uniform routing *or* assume a specific skew.

### B.2 Indexer cost at 262k context

Only 8 of 40 attention sublayers have growing KV/indexer state [S5]; the 32 GDP sublayers'
state is fixed-size (B.4). Per DSA sublayer at context *C*:

- KV cache: 1 KV head × 256 × (K+V) = 512 values/token. BF16: 8 sublayers → **2.15 GB at
  262,144 tokens**; FP8 KV (`fp8_kv_cache=true` trunk [S3/S4]): **1.07 GB** [derived].
  Quantized KV formats in the PR (`--kv bf16|q8_0|q4_0`, later `q5_0`, §C) reduce this further.
- Indexer-K scan per decode token: 8 × 262,144 positions × 128 dims = **268 MB** read if
  indexer-K is FP8 (536 MB if BF16), and 8 × 262,144 × 4 heads × 128 ≈ **1.07 GMAC/token**
  of indexer QK scoring, followed by top-2048 selection over 262k scores in each of the
  8 sublayers [derived from S3/S5]. The PR implements this as a "256K parallel 11-bit radix
  top-2048" over a WMMA tensor-core Lightning Indexer [S7 PR body]. At batch=1 decode this
  scan is a pure per-token tax that grows linearly with context; at short context it is
  instead 8 extra kernel launches plus the Q projection.
- Selected-KV gather: top-2048 × 256 × 2 (K,V) × 8 sublayers ≈ 16 MiB BF16 (8 MiB FP8) read
  per token [derived] — small next to the indexer scan, but it is a random gather.
- The MTP sublayer adds a 9th DSA/indexer evaluation during verification (with
  `fp8_kv_cache=false` in its config [S3/S4]).

Prefill is the mirror problem: indexer scoring is chunk×context per DSA sublayer (quadratic
in total prefill length if done naively), which is why the PR added a tiled WMMA indexer
prefill path (§C, 2026-12-18). No primary source isolates indexer milliseconds at 262k on any
GPU; PR long-context decode numbers (§C) *include* indexer cost but do not decompose it (§D).

### B.3 MTP: acceptance drivers and when it pays at batch=1

Facts: one extra MoE sublayer trained for depth-3 prediction, sharing the target's DSA
geometry [S3/S4/S1]. PR practice since Dec 18 is `--mtp-depth 2` as the recommended/default
(`nemochonk_fit.py` default changed to 2 in `b0881a2` [S8]; V100 report recommends d=2 [S7
comment, noahark 2026-12-19]).

Mechanics that decide profit at batch=1 (derived + [S7]):

1. **Verify multiplies expert traffic.** A verify step evaluates trunk + d drafts, so routed
   activations scale up to (d+1)×280 per step, with partially *distinct* expert sets per draft
   position. When experts are VRAM-resident this is cheap; when they stream from host RAM it
   is the difference between MTP winning and losing — cobra91's hybrid test (RTX 5080 +
   4060 Ti, ~45–50% experts resident) measured MTP *slower* than base despite 48.7–59.4%
   acceptance, explicitly because "multi-token verification triggers more cold RAM expert
   fetches" [S7 comment 2026-12-18]. ppkrol's HIP report similarly found `--promote 0`
   (36% VRAM hit) halving MXFP4 decode, 39→21 tok/s [S7 comment 2026-12-19].
2. **Acceptance is content-dependent, not a model constant.** Reported acceptances in the PR
   thread span 0/15 (synthetic bench prompt on Q3_K_M — flagged as a bench artefact) to
   79% (MXFP4, HIP) [S7 comments 2026-12-19]; resident-VRAM runs cluster at 65–73% for d=2
   [S7 noahark]. Temperature matters: exact speculative sampling exists in the PR for
   `temp > 0` [S7 PR body], and the card recommends `temperature=1.0` [S1], so greedy-only
   acceptance rates will overstate sampled acceptance.
3. **Rollback state is GDP-shaped.** Rejected drafts require restoring GDP conv/recurrent
   state and truncating DSA KV/indexer positions. The PR carries a 4-slot MTP rollback
   history with a fused one-kernel copy [S7 PR body], draft clamping to one verify chunk
   (`nc_max_verify_drafts` [S7]), and, since Dec 19, bounded drafts under `--serve` `GEN hold=`
   (zero overshoot past a thinking-budget stop) [S8 `3ed1c5d`]. A batch=1 engine that cannot
   snapshot/restore GDP state cheaply should expect MTP to be a net loss at low cache-residency.

**4090-specific:** `sm_89` is in the PR's 6-SM fatbin (`sm_75;80;86;89;90;120a`) [S7 PR body],
but Ada has no FP4 tensor-core path (the PR's `mxf8f6f4` block-scaled MMA kernel is `sm_120a`
Blackwell-only, §C). On `sm_89` the win must come from BF16/FP8 tensor-core grouped prefill
and streaming GEMV decode, not native MXFP4 MMA. Expect MTP d=2 to pay only once expert
residency is high; make depth adaptive or cache-residency-gated (the PR added
`--mtp-adaptive` on Dec 18 [S8 `90bc34d`]).

### B.4 GDP recurrence structure: sequential state, snapshot cost, prefill shape

- Decode: each of the 32 GDP sublayers updates a recurrent state sequentially per token;
  there is no token parallelism inside a sublayer at batch=1. The state also couples to the
  3-stream wide residual (reader/writer logits per sublayer [S5/S3]).
- State size is not published in S1/S3. **Derived estimate only:** a DeltaNet-style state of
  24 heads × 128 (q/k dim) × 64 (v dim) = 196,608 values/sublayer (≈0.79 MB in fp32,
  ≈25 MB over 32 sublayers), plus conv1d state of 3 taps × (3072+9216+4608) channels
  (≈0.1 MB/sublayer BF16). Treat as order-of-magnitude until measured against reference code.
- Prefill: the recurrence must be chunked. PR history shows a sequential warp recurrence for
  small chunks and a WY-form chunked prefill for large chunks/`sm_90+`, later with the
  `sm<90` WY threshold raised to 8192 and an exact precomputed-scalar 4-row/warp recurrence
  (§C Round-5, claiming +23% pp2K/4K/16K on 2×3090). On `sm_89` the sequential-recurrence
  path matters disproportionately because 32/40 attention sublayers are GDP: prefill speed
  at batch=1 is bounded by how well the chunk scan parallelises, and by the causal conv1d
  (kernel 4 [S3/S4]) which the Round-5 commit parallelised without TF32 [S8 `4f80835`].
- Prefix caching must snapshot **both** GDP state and DSA KV. The original Dec-18 prefix
  cache kept only GDP state; zacharyblasczyk's audit showed a second conversation could
  overwrite DSA KV and corrupt the first conversation's resumed prefix [S7 comment
  2026-12-18]. The fix landed Dec 18 (`b0881a2`: checkpoint invalidation on diverging
  writes [S8]) and Dec 19 added host-RAM parking of DSA K/V
  (`--conversation-cache-mib`, §C). ctlst's vision prototype independently measured the
  value: restoring GDP conv+recurrence state reused 8,438 of 8,567 tokens in 0.25 s vs
  13.53 s from scratch [S7 comment 2026-12-18]. For a 4090 engine with multi-turn serving,
  snapshot/restore of GDP state is a first-order feature, not an optimisation.

### B.5 Suggested priority order for a 4090 batch=1 engine (derived from the above)

1. Expert residency + promotion policy (LRU/pinned arena, `--expert-profile`-style hot set):
   governs ~0.94 GB/token of potential cold traffic (§B.1).
2. Load-time FP8 conversion of the 112 qscale linears (halves 2.61 GB of dense masters and
   0.70 GB/token of shared-expert reads; required for reference parity, §A.7/§C).
3. GDP decode kernel efficiency (warp-vectorized recurrence + gated RMSNorm; zero-smem
   claim in PR body [S7]) — 3.93 GB/token of BF16 GEMV traffic is the largest dense term.
4. Indexer implementation that is radix-topk over FP8 indexer-K with a fused scan at long
   context (§B.2); at short context, launch overhead of 8 indexer stages matters more.
5. MTP only behind residency/acceptance gating, d=2 default, bounded by verify chunk and
   with GDP-state rollback (§B.3).
6. Quantized KV (`q8_0`/`q5_0`/`q4_0` in PR terms) before chasing 262k/1M context on 24 GiB:
   BF16 KV alone is 2.15 GB at 262k [derived], on top of ~9 GB dense + expert cache.

---

## (c) PR #10138 updates since ~2026-12-18 and their implications

PR state at research time: open, HEAD `2215db7`, 268 commits, branch
`RubenTorney:feat/nemochonk-nano-95b` → `Niko1221:main` [S7 API]. The PR body still describes
HEAD `2800c85f4` (2026-12-18) — **body numbers are stale relative to HEAD** [S7]. `gh` was
unavailable (§Sources); everything below is from webfetch + REST API [S7/S8].

### C.1 Correctness fixes that change numerics (landed Dec 18)

- **Reference-parity fixes** (`3398aa1`, merged as #10): exact Tekken v15 `config.pattern`
  pre-tokenizer (the hand-coded split diverged — e.g. `": "` in `[MODEL_SETTINGS]` encoded as
  `1032,1034` instead of `1418`, 2–12% token inflation on 7 files); load-time E4M3FN
  quantize-dequantize round-trip for the qscale linears (PR previously uploaded raw BF16 and
  ignored scales; ~2.7% relative-L2 error); single BF16 rounding in the shared/dense
  squared-ReLU (`k_clamped_relu2_inplace`), fp32 clamp→square for dense/shared while routed
  experts correctly round the clamp first. [S7 comment lij768423-svg 2026-12-18; S8 `3398aa1`]
  **Implication:** any engine comparing against Mistral reference logits must do the
  qscale round-trip (or store FP8_B32) or its KL floor is ~1.8e-3 before other errors.
- **Measured on a single RTX 4090** (`--ids`, tokenizer bypassed): KL vs fp32 reference
  1.8e-3 → **7.5e-5** after the qscale+relu² fixes; **3.4e-5** at 2,600 tokens (indexer
  active); per-layer cosine ≥ 0.99988; greedy continuations token-identical, MTP on/off
  identical [S7 comment lij768423-svg]. This is the only 4090 measurement in the thread;
  it is a correctness result, not a speed result.
- **FP8 scratch/GEMV fixes** in `89f40d3`/`53c5b5f` and `b0881a2`: FP8 GEMV dispatch extended
  to M≤6 (MTP depth 4–5 overflowed `d_fp8_deq` on the 262144×3072 FP8 `output.weight`),
  `d_fp8_deq` sized for F32-linear scratch, scratch null/capacity guards [S8 `b0881a2` message].
  Dec 19 follow-up: stop sizing sm_80+ `d_fp8_deq` by `2*Tmax*max_linear_io` (`89e6b4c`),
  branch-free bit-identical FP8 e4m3 decode in the block32 GEMV (`5b5d178`) [S8].
- **`[TOOL_CALLS]` tag fix** (`77905c1`): Python dialect used nonexistent `[CALLS]`; official
  tokens are `[TOOL_CALLS]` id 9 + `[ARGS]` id 32; `[CALLS]` kept as fallback [S7 comments
  carrotciallo + RubenTorney, 2026-12-18; S8].

### C.2 Review-driven hardening round (Dec 18, zacharyblasczyk audit → `b0881a2`)

The Dec 18 static audit [S7 comment zacharyblasczyk] listed, among others: prefix-checkpoint
DSA-KV corruption (B.4), `--serve` wire-protocol mismatch (`TOK` vs `T`, 2-field `PP`, 2-arg
`DONE` vs the server's 6-field parser), `NemochonkOutputParser.feed("")` leaking final tool
calls as content, MTP KV desync/OOB at `--chunk < depth+1` and near `max_ctx`, a CTA-barrier
hazard in `k_mxfp4_w1_act_grouped`, router `-inf/NaN` host OOB, Q8_1 subnormal overflow,
single-threaded HTTP with no socket timeouts, and uncapped GGUF/safetensors/Tekken parsing.
Commit `b0881a2` (2026-12-18) claims to address all of these — protocol alignment
(`READY <ctx> stop`, background STOP thread, 4-field PP, `T <id>`, 9-field DONE), checkpoint
invalidation via `NcPrefixKvTracker`, peer-direct system-scope release/acquire with bounded
timeout, HTTP/parser bounds, AVX2 dispatch split for `sk_codecs`, and default `--mtp-depth 2`
— verifying with a 6-SM fatbin of **822 kernels, 0 spills**, `nc_unit_test` pass, and full
`tools/check` pass [S8 `b0881a2` message]. RubenTorney acknowledged the findings and kept the
PR in draft pending fixes [S7 comment 2026-12-18]; the API now reports the PR as not draft
[S7 API]. **These fix claims are commit-message assertions; no independent rebuild was done
for this note (§D).**

### C.3 Kernel/perf changes since Dec 18 (sm_89-relevant first)

- **Round-5 exact CUDA kernels** (`4f80835`, Dec 19) — claims **2.1× prefill**, 0 spills
  across 6 SMs: Super-Hybrid tensor-core grouped MXFP4 W1/W2 prefill (`sm_80+`, so includes
  `sm_89`; 128 threads, K_TILE=64, 4-tile weight reuse over ≤64 tokens); exact
  precomputed-scalar 4-row/warp GDP prefill recurrence with `sm<90` WY threshold raised to
  8192; parallel causal GDP conv1d (no TF32); grouped MoE decode with register-halved MXFP4
  decode (`MAX_TC` 3/4/8 specialization, reg 128→78–80) and E8P row packing (−20% W1 latency
  claimed); MQA decode with warp-uniform softmax (4.4× claimed at short ctx); auto chunk=2048
  for `.strata` when experts fit with ≥6 GiB headroom [S8 `4f80835` message]. All speedups are
  the author's 2×RTX 3090 claims unless stated; none is a 4090 measurement.
- **Exact WY GDP prefill + tiled tensor-core MQA + streaming GEMV + zero-sync MTP verify**
  (`5ae3aa8`, Dec 18), and **zero-barrier warp-vectorized GDP recurrence + gated RMSNorm**
  (`09d0ced`), **WMMA tensor-core DSA Lightning Indexer prefill** 32×32 tiled (`65a773185`),
  **fused MoE W1 ReLU²+Q8_1 epilogues to T≤6** (`49812f9`) [S8 commit subjects].
- **`--cuda-graph` GDP decode/verify capture + one-kernel MTP rollback** (`0aad1b8`); PR body
  claims +10% decode on 2×RTX 3090 [S7 PR body; S8]. At batch=1 on one GPU this targets
  launch overhead in the 72-sublayer chain — plausibly the single biggest fixed cost at
  short context, but unmeasured on 4090 in primary sources.
- **Cold-expert PCIe streaming**: host-RAM experts streamed to GPU tensor cores during
  prefill (`da98c61`), auto-gated by measured H2D bandwidth + CPU cores (`a31f10f`),
  opt-in pinned host arenas/DMA promotions (`655888e`, `c1a08e4`), auto-`STRATA_NC_PIN_COLD`
  when cold staging is active (`37cad7f`) [S8]. Relevant to 4090: prefill can afford
  streaming (compute-heavy, grouped), decode generally cannot at batch=1.
- **Dec 19 limited-VRAM / CPU-pool work**: "Lossless NemoChonk prefill/decode optimizations
  for limited VRAM" (`29a0703`, merged #81); opt-in `STRATA_NC_CPU_ZEROCOPY` (decode reads
  CPU-expert output over PCIe instead of an H2D behind promotions, `cc9a35f`),
  `STRATA_NC_CPU_SIGNAL` (GPU stream waits on mapped CPU-pool flag, `6acfac9`),
  `STRATA_NC_POOL_TILE0/1`, `STRATA_NC_NUMA_SPLIT`/`NUMA_ROWS` (`c3c3755`, `91b0799`),
  lock-free 3-stage hybrid wait in `CpuMxfp4Pool` with `hc−2` workers (`ffff58d`), and
  `NC_PROF_HOST/WARM/THREADS` + `NC_KL_DUMP` diagnostics (#78) [S8]. These are the mechanisms
  a 24 GiB 4090 serving a 47.9 GB expert set would actually live or die by; all are opt-in.
- **`STRATA_NC_KCOPY` opt-in** (`693deb0`, Dec 19): router D2H and group-packet H2D copied
  by a kernel through mapped memory — directly attacks per-layer router sync latency at
  batch=1 decode [S8].
- **Conversation cache in host RAM** (`a95569c`, #101): `--conversation-cache-mib` parks DSA
  K/V + indexer-K rows per checkpoint (LRU by byte budget; off with MTP/images). Report:
  RTX 4070 Ti, 11,335-token conversation restored in 12 ms after overwrite; follow-up 1.9 s
  vs ~31 s [S8 `a95569c` message]. This is the concrete fix for the B.4 corruption pattern
  in the multi-turn case.
- **Peer-read guard regression fix** (`373f6be`): guarding peer reads cost −14.1% prefill on
  2×3090; fixed by capping guarded `k_add_f32` grid and packing wait/status into one 64-bit
  load, plus skipping a redundant MTP-rollback sync [S8]. Mostly multi-GPU, but the
  "skip redundant rollback sync" item is single-GPU relevant.
- **Warp-divergence shuffle fix** (`1f3cedc`, #110, current HEAD~1): early return before
  full-mask `__shfl_xor_sync` in MXFP4 W1 kernels was UB on CUDA; fixed with a valid-flag
  pattern + an `inter_dim=97` test. Same pattern in `nc_strata_kernels.cu` explicitly
  deferred [S8 `1f3cedc` message]. HEAD is the merge of that fix (`2215db7`) [S7 API].
- **`sm_120a`-only items (not available on 4090):** BF16 WMMA grouped MXFP4 prefill enablement
  (`d23fdf3`) and native `mxf8f6f4` block-scaled MMA prefill claiming 6.06× (`9512621`)
  [S8]. Do not budget these gains for `sm_89`.
- **Quant scope completion (Dec 18):** native GGUF kernels for IQ2_XXS/IQ2_XS/IQ3_XXS
  (`f9d6472`), Q2_K/IQ1_S/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS (`f6a455d`), IQ1_M/Q4_0/Q4_1/Q5_0/Q5_1
  (`9619ffc`); `--kv q5_0` added (`6056afb`, on top of `bf16|q8_0|q4_0` from `c09449a`);
  opt-in load-time FP8 (QAT-qscale) and Q8_0 conversion of BF16 dense linears (`7a6f4e9` —
  this is the mechanism behind B.5 item 2); `.strata` v3.1 compact format with variable-size
  expert packing claiming 76.6% VRAM use / 98% hit (`839c68d`, `f42e3ba`) and DMTP5
  speculative-MTP format (`e2b096c`) [S8]. Format claims are commit-message claims from
  RTX 5080/4060 Ti receipts in the thread; treat as unverified for 4090 (§D).

### C.4 Measured numbers in the thread since Dec 18 (all non-4090 except the KL audit)

- PR-body RTX 3090 table at `2800c85f4` (stale vs HEAD): single-GPU Q4_K_M MTP d=2 cold,
  tg 80.19 tok/s @2K → 53.23 @256K; single-GPU base 66.91 → 58.42; 2-GPU peer-direct base
  tg 108.38 @2K → 89.54 @256K; pp256K 393–662 tok/s depending on mode [S7 PR body].
- cobra91, Windows RTX 5080 (`sm_120`) + 4060 Ti (`sm_89`) peer hybrid, ~45–50% of
  14,336 experts resident: best pp 72.58 / tg 18.46 tok/s (reserve 0, 16 CPU threads);
  MTP *slower* than base in this residency regime (see B.3) [S7 comment 2026-12-18].
- ctlst, single RTX 3090 220 W, MXFP4_MOE GGUF, local vision prototype: decode 71.79 tok/s
  vs llama.cpp 44.76 on a game-building task, but 2.98× wall-clock gap explicitly includes
  client-side image-history and output-token differences — not a clean engine comparison
  [S7 comment 2026-12-18].
- randomchaos7800-hub, 2× GTX 1080 Ti (`sm_61`, FP32-SIMT prefill path): 41.5–41.9 tok/s
  decode @4K vs 22.9 llama.cpp; prefill slower (227 vs 259) [S7 comment 2026-12-18].
- Senavi, RTX 3070 8 GB (`sm_86`), IQ2_M GGUF: tg 3.4–3.8 tok/s, dense weights 4.62 GiB
  leaving 6–7% expert slots; CPU cold-expert path identified as bottleneck; IQ2_M
  reasoning loops reproduced on llama.cpp too (quant artefact, not engine) [S7 comment
  2026-12-19].
- noahark, 2× Tesla V100 (`sm_70`, community build not in fatbin): peer-direct + MTP d=2
  best arm, tg128 107.6–111.0 tok/s (+46–57% over base), acceptance 65.1–72.8%
  (2.20–2.42 tok/step), 100% VRAM experts; single-GPU arm held only ~50% experts
  (44.62 GiB host RAM) and MTP *cut* prefill 389–558 → 270–326 tok/s; WY prefill 0.53× the
  sequential path on `sm_70`; llama.cpp prefill ≈29% ahead extrapolated at 7,831 tokens
  [S7 comments 2026-12-19]. The engine also caps at 2 GPUs in documented modes
  (`--gpus 3` ran but was not faster).
- ppkrol, RX 7900 XTX HIP: MXFP4_MOE tg128 38–49 tok/s with `--promote 3` (86–88% VRAM hit)
  vs 21 tok/s at `--promote 0` (36% hit); Q3_K CPU experts ≈10× slower per job than MXFP4
  (4,500 µs vs 460 µs, compute-bound); MTP acceptance 79% MXFP4 / 66% Q3_K_M on real text
  [S7 comment 2026-12-19].
- Open audit items (sdroege, 2026-12-19, S7): inconsistent E8M0-255 handling across three
  decoders (`d_e8m0_to_f32` → Inf bit pattern; `ue8m0_to_f32_dev` and CPU plan → 0),
  inconsistent NaN handling in BF16 rounding paths, SM-capability cache falling back to
  `sm_80` on query failure (can wrongly enable BF16 tensor-core dispatch), unsynchronised
  static SM cache. No addressing commit exists after `2215db7` in the fetched history (§D
  for status). Maintainer guidance in-thread is otherwise limited to RubenTorney's Dec 18
  status comment (fixes landed via cobra91 #8/#10, `[TOOL_CALLS]` fix, resync to main
  v0.2.34) and his acceptance of the audit findings [S7 comments 2026-12-18].

---

## (d) Claims that could NOT be verified from primary sources

1. **GDP mathematics.** Recurrence equations, Householder transformation semantics, decay/
   beta gating, and the exact reason `wk`/`wv` are 3× wide are inferred from `num_householder=3`
   + shapes [S3/S5]; no primary source fetched states the equations. GDP state size in B.4 is
   a derived estimate.
2. **Wide-residual and shortcut-MoE topology.** Only the `[3]` reader/writer/discount logits,
   counts, and init constants are in S3/S5; how the 3 streams combine, and the exact shortcut
   branch topology (`shortcut_moe_pos1`), are not documented in the fetched sources.
3. **DSA `sharing="full"` semantics** and whether indexer scores/K are reused across sublayers;
   likewise how `rope_theta` interacts with `nope`/`match_nope` for the main MQA heads
   (indexer `rope_head_dim=0` is explicit; main-head RoPE application is not).
4. **"FP8-trained indexer"** as an end-to-end training claim (see A.7): config flags and
   on-disk qscale placement support FP8 quantization of the indexer Q path, but no fetched
   source states the indexer was trained natively in FP8 vs quantized for serving.
5. **"MXFP4 native" training.** Card says MXFP8 training + MXFP4 precision table [S1];
   `experts_fake_quant` wording [S3/S4] suggests simulated quantization. The exact QAT
   recipe is not in primary sources fetched.
6. **Activation quantization granularity at serve time.** `qdynamic_act=true`, BLOCK,
   fp8_e4m3 [S3/S4] — but per-token vs per-block activation scaling in Mistral's reference
   serving path was not fetched (the PR comment's `model.py` citation is second-hand here).
7. **Expert routing distribution / hot-expert skew.** No router statistics in S1–S6; PR
   `--expert-profile` existence implies skew is measured at runtime, but no distribution
   table was in the fetched sources. Cache hit rates quoted in §C are per-rig measurements.
8. **MTP acceptance on RTX 4090.** No 4090 acceptance/speed measurement exists in the thread;
   only the 4090 KL correctness audit (C.1). All acceptance numbers in §B.3/§C.4 are other
   GPUs/quants and are content-dependent.
9. **Isolated indexer cost at 262k.** Derived MAC/byte figures in B.2 are arithmetic;
   no primary source decomposes indexer time on any GPU.
10. **Active-parameter accounting (6.7B).** A rough derived sum from accessible shapes does
    not obviously reproduce 6.7B; Mistral's accounting convention (embeddings? MTP? vision?)
    is not stated in S1/S3.
11. **"Derisked" provenance and weight identity.** Local `params.json` is identical to
    upstream, but safetensors weight bytes were not hashed against upstream (per-file
    upstream sizes unavailable; HF tree query returned 400). What was changed to make the
    local copy "Derisked", if anything beyond repacking, is undocumented in the local files.
12. **PR fix completeness.** `b0881a2` and later commits *claim* to fix the Dec 18 audit
    items and pass `tools/check`/`nc_unit_test` [S8]; this research did not build or run the
    PR branch, so those claims are reported, not verified. sdroege's Dec 19 numeric-edge-case
    findings (E8M0-255, NaN rounding, SM cache) have no addressing commit in fetched history.
13. **Round-5 and format speedups on `sm_89`.** 2.1× prefill, +23% pp, −20% W1 latency,
    4.4× short-ctx MQA, `.strata` 76.6%/98% packing figures are author claims measured on
    other hardware (2×3090, 5080+4060 Ti) [S8]; no 4090 measurement confirms transfer to
    `sm_89`.
14. **Native vision correctness.** Multiple Dec 18–19 commits fix Pixtral preprocessing/
    RoPE/GELU issues [S8], and noahark notes a reported native-vision bug in the thread
    without retesting it [S7]; final vision parity vs Mistral reference is not established
    by a primary source fetched here.
15. **PR-body benchmark provenance.** Long-context table numbers [S7 PR body] were produced
    at `2800c85f4` under a bench protocol described only inside the PR; raw logs were not
    fetched, and HEAD has since moved to `2215db7` with kernel changes that invalidate
    direct comparison.

---

*End of research note. Sources: S1–S8 as cited inline. Derived arithmetic is labelled as such
throughout; everything else traces to the model card, upstream/local `params.json`,
safetensors headers, `tekken.json`, or PR #10138 / its commits.*
