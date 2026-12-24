# Mistral 5 NemoChonk (`strata-nemochonk`)

Native Strata multi-SM CUDA + cross-ISA CPU inference engine for the Mistral 5 NemoChonk architecture, loading both Hugging Face sharded safetensors (`params.json`, `tekken.json`, `consolidated-*.safetensors`) and multi-shard native GGUF across all 19 quant formats (`Q4_K`, `Q6_K`, `Q5_K`, `Q3_K`, `Q2_K`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, plus `MXFP4`, `F16`, `BF16`, `F32`) directly with zero external runtime dependencies.

Supports both preview scales natively from `params.json` or GGUF metadata:
- **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (95.2B total, 6.7B active: 63.33 GB native BF16 + MXFP4 safetensors, 49.72 GiB Unsloth `UD-Q4_K_XL` native MXFP4 + dynamic K-quant GGUF + standalone `mtp-Q8_0.gguf` + `mmproj-BF16.gguf`, or 55.00 GiB `Q4_K_M` GGUF)
- **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** (422B total, 24B active, including mixed-precision FP8-block32 + MXFP4 + Strata `S4_K`/`S3_K`/`S2_K` checkpoints)

Author: Ruben Torney

Full `512 -> 256K` RTX 3090 (`PL 280W`) benchmark report: [2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md).

---

## Multi-GPU, Multi-SM CUDA & Cross-CPU Compatibility Matrix

`strata-nemochonk` builds a unified 6-SM release fatbin matching Strata's conventions with **0 bytes stack, 0 bytes local memory, and 0 register spills across all 6 architectures**:

| GPU Family | SM Arch | Tensor Core Path | CUDA Toolkit | Status |
|---|---|---|---|---|
| RTX 2060 / 2070 / 2080 / 2080 Ti / T4 (Turing) | `sm_75` | Auto FP16-TC (`CUDA_R_16F` + FP32 acc) + bit-exact BF16 ALU | 11.8, 12.x, 13.x | Verified fatbin (0 spills) |
| A100 / A30 (Ampere DC) | `sm_80` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) + WMMA MXFP4 grouped prefill | 11.8, 12.x, 13.x | Verified fatbin (0 spills) |
| RTX 3060 / 3080 / 3090 / A6000 (Ampere) | `sm_86` | Native BF16-TC + WMMA MXFP4 grouped prefill (`3.80x` saturated) | 11.8, 12.x, 13.x | Silicon verified (1x & 2x RTX 3090, PL 280W) |
| RTX 4060 Ti / 4070 / 4080 / 4090 / L4 / L40S (Ada) | `sm_89` | Native BF16-TC + WMMA MXFP4 grouped prefill (`3.82x` saturated) | 11.8, 12.x, 13.x | Silicon verified (RTX 5080 + 4060 Ti peer) |
| H100 / H200 (Hopper) | `sm_90` | Native BF16-TC + WMMA MXFP4 grouped prefill | 12.x, 13.x | Verified fatbin (0 spills) |
| RTX 5070 / 5080 / 5090 / RTX PRO 6000 (Blackwell) | `sm_120a` | Native BF16-TC + WMMA MXFP4 grouped prefill (`4.39x` saturated) | 12.8+, 13.x | Silicon verified (RTX 5080, 0 spills) |

Additional platform and topology compatibility:
- **CUDA 11.8 / 12.x / 13.x auto-selection**: standalone CMake auto-selects `75;80;86;89;90;120a` on CUDA >= 12.8, `75;80;86;89;90` on CUDA 12.0-12.7, and `75;80;86;89` on CUDA 11.8 unless overridden via `-DCMAKE_CUDA_ARCHITECTURES` or `CUDAARCHS`.
- **Windows / MSVC**: links `CUDA_RUNTIME_LIBRARY Shared` (matching Strata `#585`), links `ws2_32` for the built-in HTTP+SSE server, applies `/arch:AVX2` per-TU with MSVC FMA guard (`defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))`), and invokes `strata_utf8_manifest`.
- **Three Multi-GPU Topologies**:
  - **1 GPU (`--gpus 1`)**: full trunk + KV + hot LRU VRAM experts on GPU 0, cold experts on multi-threaded CPU AVX2/NEON.
  - **Symmetric Pipeline (`--gpus 2`)**: block-split pipeline across GPUs (`20/20` Base or `21/19` MTP) with 100% dynamic LRU VRAM experts across both GPUs and 50/50 split KV cache for 256K+ context.
  - **Asymmetric 3-Way Parallel Peer-Direct (`--gpus 1 --peer-device 1 --peer-direct 1`)**: all dense layers, KV cache, and dynamic LRU experts on Primary GPU 0; a second VRAM expert tier on Peer GPU 1 joined via hardware system-scope mapped-flag signaling (`nc_peer_copy_and_signal` + `nc_wait_flag_ge`, zero per-layer `cudaStreamSynchronize`); cold experts overlapped on CPU AVX2. Cuts Host RAM expert usage by ~44% (`29.09 GiB` vs `51.89 GiB` on `Q4_K_M`, `21.79 GiB` on `BF16+MXFP4`).
- **Elastic CUDA VMM (`--elastic 1`) & Expert Profile (`--expert-profile`)**: dynamically borrows unused long-context KV VRAM for extra MoE expert slots via `cuMemCreate`/`cuMemMap`, and caches hot expert profiles across runs with 1:1 balanced placement across GPU 0 and Peer GPU 1.
- **Cross-CPU cold-expert ISA**: baseline-ISA coordinator (`nc_cpu_mxfp4.cpp`) with 3-stage hybrid wait (`0%` idle CPU) and zero-SIGILL runtime CPUID dispatch to isolated `nc_cpu_mxfp4_avx2.cpp` (`AVX2+FMA+F16C`, zero static initializers), native **ARM64 NEON**, and portable scalar fallback.

---

## Native Nano defaults on this fork

The Linux **Ada build** (`NEMOCHONK_ADA=ON`) enables PP8, K23 and
G14 automatically for Nano safetensors on one sm_89 GPU without a
peer, elastic experts, MTP, a neural drafter, disk slots or a vision
projector. With local Nano Code weights, compatible runs instead use
[Q4 drafting](#native-nano-full-local-q4-drafting-and-disk-slots).
Use `--dflash2 off` to keep the three defaults. This is a fork
preference, not a release recommendation. The comparison build
(`OFF`), other models and `ncx` do not inherit these defaults.

To turn them off, start a fresh process with `STRATA_NC_EDIT_PP8=0`,
`STRATA_NC_K23=0` and `STRATA_NC_RAM_CACHE=0`. Set
`--conversation-cache-mib 0` to disable parking. Remove or edit any
profile that sets these options. An unset switch inherits the build's
policy. Of explicit switch values only `1` requests the feature.

Other options, including signed W1 and KV staging, remain separate.

- `STRATA_NC_SIGNED_W1=1` uses an AVX-512 lookup for four MXFP4 W1 rows
  at a time when a CPU expert has one token and input width 768. Other
  widths, groups, W2 and unsupported CPUs keep the existing dispatch.
  The order of floating-point additions changes. The startup label
  `avx512-signed-w1` reports availability, not how often the path ran.
- **PP8 is experimental.** It changed top predictions in testing.
  Its general effect on answer quality is unknown.
  [Quality and timing results](#pp8-quality-and-timing).
  When enabled, the `--serve` text pipe can replace up to
  eight experts per layer after a fresh prompt. It uses the prompt's
  route counts. The prompt must fit one chunk and at most 32,768 tokens.
  Use Nano safetensors, one GPU, `--elastic 0`, `--mtp 0` and `--promote 3`
  or `--promote 6`. It needs a fixed cache with VRAM slots and host
  copies. Reused prefixes and interrupted prompts do not trigger swaps.
  Check `edit_pp8` on stderr for the number of swaps.
- `--kv-resident N` keeps the first N K/V rows in VRAM, rounded up to
  whole mappings. Later rows use pinned system RAM. The index stays
  in VRAM and grows with the context. Leave space for it, especially
  with a fixed expert cache. This needs a CUDA 12.6+ build, host VMM
  support, Nano safetensors on one GPU, `--kv q8_0` and `--mtp 0`.
  `--kv-init` sets the initial mapped length, not the split. Allocation
  failure is an error. Zero or omitted keeps all K/V on the device.
- `STRATA_NC_KV_STAGE=1` copies the active K/V prefix into existing GPU
  scratch before attention when the prefill has at least 128 rows and
  reaches host-backed pages. If the prefix does not fit, attention reads
  the original cache. The first staged read logs `KV staging` on stderr.

### PP8 quality and timing

**Numerical checks failed.** In a native Nano development comparison
with a stricter W1 clamp, switching only PP8 on changed the top token
at two positions. In total, 16 of 390 positions failed the top-token
or KL check. Worst KL divergence was 0.02460 nats (required: below
0.008 in both directions). The model weights were unchanged. These
were next-token distributions on fixed text, not 390 graded answers.

On a separate native build, PP8 on and off passed the same three of
six short greedy tasks in both rounds. One wrong answer changed to
another. Both settings passed the same nine sampled checks across
three seeds. This small test does not establish general equivalence.

**Historical timing only.** On an RTX 4090 and Ryzen 7 9800X3D with
CUDA 13.5.79 Release sm_89, older builds saved 0.74% (R1, saved placement
plus lookup) and 2.19% (R2, core settings) in median paired time to
the last token across three edits. In A19 the configuration edit saved
1.62%, but the first token took 37 ms longer. These gains depend on the
workload and build. The current cumulative benefit is unknown. There
is no guaranteed speedup.

### Experimental Nano builds on Linux

The Ada build is for testing, not a recommended preset. Use two build
directories and the same CUDA toolkit (12.6 or newer). Use Linux x86-64
and an NVIDIA GPU with compute capability 8.9. From the checkout root:

```sh
for mode in OFF ON; do
  cmake -S engine/src/nemochonk -B "build/nano-$mode" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DNEMOCHONK_ADA="$mode"
  cmake --build "build/nano-$mode" --target strata-nemochonk ncx nc_unit_test
done
```

`OFF` is this branch without the Ada changes, **not** a stock release.
For a stock comparison, build the unmodified release separately.
`ON` changes shared CUDA kernels used by both executables. It also
changes how the native engine divides a large prefill into smaller tiles,
groups routed experts, and schedules transfers. Rebuild the whole target;
do not mix objects from the two builds. Setting `STRATA_NC_SM89_FAST=0`
does not undo all of these changes.

For native safetensors:

- `STRATA_NC_CPU_AVX512=1` selects the wider CPU expert path if both
  the processor and OS support it. It works with either build and with
  `STRATA_NC_SIGNED_W1=1`. The wider tier requires AVX-512 VNNI as well
  as F, BW, VL and DQ. Unsupported CPUs keep the existing fallback.
  Separately, `STRATA_NC_SM89_THREAD_PIN=1` asks Linux to pin each CPU
  expert worker to a logical CPU. It works with either build.
- G14 lets the `--serve` text pipe park inactive conversations in
  process RAM and share older checkpoints. The Ada Nano default is
  512 MiB, two slots and a 16-token minimum. Explicit
  `--conversation-cache-mib`, `--conversation-cache-slots` and
  `--conversation-cache-min-tokens` take precedence. Zero budget or
  zero slots disables parking. Elsewhere the defaults remain 0 MiB,
  four slots and 1,024 tokens. No disk spill. MTP, GGUF and a loaded
  vision projector exclude this path.
- In the Ada build, `STRATA_NC_SM89_COLD_FIRST=1` queues the first cold
  expert copy before hot work when PCIe cold prefill is active.
  `STRATA_NC_SM89_KCOPY=1` maps small routing packets.
  `STRATA_NC_CPU_SIGNAL=1` lets the GPU wait for CPU expert completion
  during decode. `STRATA_NC_CPU_ZEROCOPY=1` reads eligible CPU results
  from mapped memory instead of copying them first. The broader switch
  `STRATA_NC_SM89_CPU_ZEROCOPY=1` includes larger, non-compacted groups.
  `STRATA_NC_SM89_PREQUANT_A` requests activation prequantization for
  eligible MXFP4 experts (`w1` for the first projection, `both` for
  both projections, `off` by default).
- Set `STRATA_NC_PROFILE=1` for diagnostics only. On the `--serve` text
  pipe, `dispatch phase=pp` and `phase=tg` on stderr count mapped packets,
  first batches consumed from prefetch, stream waits and mapped adds.
  These are submissions, not token counts. The separate `lookup` line
  reports steps, accepted and drafted tokens and LRU promotions during
  generation. `DONE` still reports only MTP in its draft fields.
  Check PP8 and staged K/V separately. PP8 in the Ada
  build also requires completed host registration and no spare slots.
  Keep profiling off for timing.
- The Ada build leaves optional weight conversions off. `--kv q8_0`
  controls the cache, not the weights. `STRATA_NC_SM89_Q8_PLANAR=1`
  selects a layout only for converted weights. It does not convert them.
  Leave `STRATA_NC_SM89_DENSE_Q8`, `STRATA_NC_SM89_DENSE_Q8_HEAD`,
  `STRATA_NC_SM89_GDP_Q8` and `STRATA_NC_SM89_IDX_FP8` unset for native
  storage. The experimental kernels can still change numerical results.

For `.strata` packs, use `ncx`. With either build,
`STRATA_NCX_KV_RESIDENT=32768` keeps a page-rounded prefix of K/V on
the device and uses pinned host memory beyond it. The index stays on the
GPU. This requires a longer context, one CUDA GPU, elastic KV, BF16 or
Q8_0 KV and host VMM support. Unsupported configurations fail at startup.
Unset it or use `0` to disable it. This does not enable native KV staging.

### Cumulative native integration check (not a release preset)

The standalone Linux sm_89 Release build above with `NEMOCHONK_ADA=ON`
has a separate target for the 4090 / 9800X3D diagnostic configuration:

```sh
# First verify the original expert profile against the frozen input manifest.
NC_PROFILE_SEED_SHA256="$verified_digest" cmake --build build/nano-ON --target nc_native_carry
```

This builds `strata-nemochonk` and writes `native-carry.json` in the
build directory. It does not run, install or change defaults. The file
binds the binary digest and the supplied seed digest, not model weights.
Rebuild this target after relinking. The harness must verify both files
and the native Nano safetensors separately, use a fresh writable **copy**
of the seed for `{profile}`, and substitute `{image}` and `{model}` as
single arguments. Use the listed environment in a clean process, not
on top of other experiments. Never substitute `ncx` or a stock binary.

* **Carried for integration:** native CPU AVX-512 and signed W1, PCIe
  cold prefill, cold-first, small routing packets, CPU signal and mapped
  results; saved expert placement, lookup 3, promotion threshold 6 and
  GDP CUDA graphs. Synchronous registration is a setup control. Use
  1,048,576 capacity, 32,768 initial/resident/chunk and staged Q8_0 KV
  with the GPU index. This is not a claim that those many tokens fit
  under a given VRAM cap. Keep the external memory guard.
* **Included on this fork:** PP8, K23 and G14. Keep them out of stock
  comparisons. Set all three switches explicitly when comparing profiles.
* **Held out:** `ncx` host-tail KV. The earlier snapshot prefault result used a different
  writer. Do not combine it with checkpoint sharing. Do not count graph
  setup or a CPU dispatch label as proof of use. Check actual dispatch,
  lookup and staging as described above.
* **Not applied:** dense/head/GDP weight conversion, FP8 index, MTP,
  alternative drafters and sparse KV. Planar layout
  does not enable conversion. The historical fixed-width Q8 decode
  specialization is not a native-weight optimization in this profile.

The combined settings remain unqualified. This target does not replace
the fixed comparison tiers. Omit the target and start without the
profile to return to the ordinary branch configuration.

### Checking the three defaults

With the same binary and seed, `nc_native_trio` writes the same
settings to `native-trio.json` as `nc_native_carry` writes to
`native-carry.json`. Neither target is required for automatic use.
K23 splits index selection across GPU blocks only
on eligible fast prefill tiles ending beyond 524,288 tokens and at or
below 1,048,576. It uses the existing attention scratch on one GPU.
Short tiles, insufficient space, graph capture, MTP and other
unsupported configurations keep the original selector.

With `STRATA_NC_PROFILE=1`, check `edit_pp8` swaps, `k23` prefill
tiles and rows, and nonzero `shared_checkpoints` followed by an
actual cache restore. A short fresh request cannot exercise all three.
PP8 and K23 missed prior numerical checks. Those checks do not score
answers. On the Ada build, one 14-question greedy check produced
identical answers (8/14) with the defaults and with all three switches
off (RTX 4090, CUDA 13.5 Release, Nano Derisked safetensors, 74 expert
slots per layer). K23 did not run on these short prompts. This check
does not establish general equivalence or a speedup.

## Native Nano Full: local Q4 drafting and disk slots

Fresh Linux Ada builds enable `NEMOCHONK_FULL` by default when
`NEMOCHONK_ADA=ON`. For an existing build cache, enable it explicitly.
Use a separate build directory. These are fork defaults, not a claim
of faster inference or general answer parity.

```sh
cmake -S engine/src/nemochonk -B build/nano-full -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DNEMOCHONK_ADA=ON -DNEMOCHONK_FULL=ON
cmake --build build/nano-full
ctest --test-dir build/nano-full --output-on-failure
```

**Native greedy drafting.** Start with one GPU, Nano 95B-A7B
safetensors and text. The examples assume a clean environment, a
matching local drafter and enough VRAM for both models. Adjust the
expert allowance for your card.

```sh
build/nano-full/strata-nemochonk --serve \
  --model "$NANO" --gpus 1 --ctx 32768 --kv q8_0 --chunk 2048 \
  --vram-experts-gb 6.5 --vram-reserve-gb 1.9 --expert-profile off \
  --elastic 0 --cuda-graph 0 --lookup 0 --mtp 0 --mtp-depth 5
```

- The native engine first looks in
  `${STRATA_DATA_DIR:-$HOME/Strata-data}/dflash2/nano-code-c3c0150-q4`
  for `model.safetensors`, then in `nano-code-c3c0150` beside it.
  It loads the packed Q4 body directly or converts the original BF16
  weights at load time. It does not download anything. Use `--dflash2 DIR`
  to choose a directory or `--dflash2 off` to disable discovery.
  Missing auto-discovered weights or incompatible settings leave the
  normal path in place. A bad file or incompatible explicit request fails.
- Q4 covers 35 draft matrices. The selector, K/V and input projection
  stay BF16. The target is unchanged and verifies the proposals. Packed
  files replace each selected weight with a flat U8 tensor named
  `<weight>.df15_q4_g64`: all signed nibble pairs (even low), then
  little-endian FP32 scales, one per 64 weights. For BF16 or Q8 use
  the original directory with `DF15_Q4=off` or `DF14_Q8=body`, not both.
- `--df-adaptive` uses draft probabilities and measured draft and
  verification times to pick zero to five proposals. Omit the flag
  for fixed depth. `--df-copy-first` requires depth five. It tries to
  copy five tokens when complete matches of the last eight tokens in
  the prompt agree. Otherwise it runs DFlash2.
- For native DMTP-5, remove the DFlash2 flags and its environment
  settings. Use `--dmtp5 "$DMTP_PACK" --dmtp5-head "$DMTP_HEAD"`
  instead. The `.strata` block and matching 32K head sidecars are
  separate from the target. This is not `ncx --spec`.
- With either drafter, positive temperature uses ordinary target
  sampling. Check `draft=`, `steps=`, `copy_first=`, `accepted=` and
  `proposed=` on pipe stderr. No sampled neural speculation is enabled.
  An exact append can reuse live state; a rewind starts over.
- Neural drafting requires an automatic chunk or 33–2048, depth 1–5 and a context
  of at most 1,048,576. It cannot run with peer GPUs, vision, MTP,
  lookup, RAM parking, disk sessions, target weight/index conversions,
  PP8, graphs, elastic or host-backed KV. Automatic drafting takes
  precedence over implicit PP8 and RAM parking, not explicit settings.
  The 1M host-backed profile keeps its existing path.

**Explicit disk sessions.** Create a dedicated directory with mode
`0700`. Start the native text pipe with `--serve --snapshot-dir DIR
--snapshot-mib 1024`. Use one GPU, the same immutable target and
settings, no drafters, no vision, no RAM parking and no target
conversions. After a `GEN` completes, send one command per line:

```text
SAVE branch_a
RESTORE branch_a
ERASE branch_a
```

Wait for `SAVED`, `RESTORED` or `ERASED` before continuing. `SERR`
indicates failure. A slot is 1–64 ASCII letters, digits, `_` or `-`.
The quota covers stored `.bin` files. Replacing a slot needs temporary
space for the new copy. A snapshot records the processed prefix, not
the pending last output token or a sampler's RNG. Send the full next
prompt and check `RESUME`. Files contain private, unencrypted state.
The checksum detects corruption and a changed model path, not modified
weights at the same path. Never import untrusted files. This is not
automatic spill from the RAM cache.

**HTTP.** In the full build, streaming completions send SSE headers and
a `: keepalive` comment before prefill. At prefill chunk boundaries
the server checks for disconnects and sends another comment if at least
five seconds have passed. This is not a five-second deadline inside a
single long chunk. After the headers, a prefill error is an SSE error,
not a second HTTP status.

For rollback, stop the process and use a separate `NEMOCHONK_FULL=OFF`
build without the extra flags. These experiments are not release presets.

## Architecture Coverage

| Component | Nano-95B | Flash-422B | Native Strata Implementation |
|---|---:|---:|---|
| Hybrid Layer Pattern | 72 sublayers (40 fused blocks: 32 GDP, 8 DSA, 28 MoE, 4 Dense) | 92 sublayers (52 fused blocks) | Parsed dynamically from `params.json` or GGUF `nemochonk.*` metadata (auto-scales `--chunk 256..4096` by VRAM headroom) |
| Wide Residual | 3 streams, `max_forget=0.1` | 3 streams, `max_forget=0.1` | Single-pass `float4` register-cached read+RMSNorm (with fused Q8_1 epilogue) & vectorized `float4` discounted write |
| Gated Delta Product (GDP) | 24 heads, `dk=128`, `dv=64`, `conv_k=4`, `num_householder=3` | 40 heads, `dk=128`, `dv=64`, `decay_lower_bound=-20.0` | Fused 6-in-1 stacked input projection, 3-in-1 fused `conv1d+SiLU` QKV, high-occupancy `128x8` Householder-3 recurrence, `RMSNormGated(norm_before_gate=False)` with `T<=6` Q8_1 epilogue, on-device 4-slot MTP rollback history |
| DeepSeek Sparse Attention (DSA) | 16 Q / 1 KV (MQA, NoPE, `d=256`), 4 indexer heads, top-2048 | 32 Q / 1 KV (MQA, NoPE, `d=256`), 8 indexer heads, top-2048 | Fused 5-in-1 stacked input projection, 128-bit vectorized Lightning Indexer, 256-thread parallel 11-bit radix top-2048 (supports 256K+ context cleanly), 16-warp Shared-KV MQA decode + Split-KV prefill |
| Latent Shortcut MoE | 512 experts, top-10, `latent=768`, `inter=4096`, `scale=3.16`, bias in `score` space | 512 experts, top-10, `latent=1536`, `inter=7168`, bias in `logit` space | 256-thread parallel `NORMALIZED_SIGMOID` top-10 router, exact `ClampedReLU2(16.0)`, 0B-smem `uint4` + `sm_120a` `mxf8f6f4` / WMMA TC MXFP4 and fused W1 `ReLU^2+Q8_1` 19-quant GGUF GPU kernels, async pinned-ring `copy_stream` LRU, affinity-aware 0%-idle persistent CPU overlap pool |
| Dense Linear Precision | Native BF16 or quantized GGUF (19 quant formats) kept quantized in VRAM | Native BF16 or FP8-E4M3 block-32 UE8M0 | Unified `NcLinearWeight`: `M<=6` DP4A / `uint4` decode GEMV + Tensor Core prefill GEMM + opportunistic BF16 dense prefill cache |
| Speculative Decoding | MTP depth 1..5 (`d=2` optimal, `--mtp-adaptive`) + `--lookup` N-gram suffix drafter | Depth 1..5 + `--lookup` | Embedded GGUF NextN MTP (`--mtp 1`), external Safetensors/GGUF MTP (`--mtp-dir` / `--mtp-gguf`), suffix lookup (`--lookup 3`), bit-exact greedy + exact speculative sampling for `--temp > 0` (`--mtp-sample 1`) |
| Vision, KV & Sampling | Pixtral `mmproj` GGUF (`--mmproj` / `--image`), `--kv bf16\|q8_0\|q4_0`, GPU sampling | Pixtral `mmproj` GGUF, quantized DSA KV, GPU sampling | Zero-permanent-VRAM Pixtral vision encoder (`--mmproj` + CLI `--image` + HTTP `data:image/`), block-32 quantized DSA K/V cache (up to `3.55x` smaller), GPU Gumbel-Max / compact `min_p` sampling (`4 B` D2H vs `1 MiB/tok`) |
| Tokenizer & Serving | Tekken v15 (262,144 vocab) | Tekken v15 (262,144 vocab) | Native `tekken.json` AND embedded GGUF metadata tokenizer; Strata `--serve` protocol (`terminal/serve/nemochonk_kind.py`) + OpenAI HTTP+SSE `--port` server with `tools`/`tool_calls` and Prefix Cache |

---

## Build

Standalone build (auto-selects multi-SM architectures for CUDA 11.8 / 12.x / 13.x):

```sh
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemochonk -j
./build-nemochonk/nc_unit_test
```

Explicit 6-SM fatbin with `ptxas` register/spill verification:

```sh
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;120a" -DNEMOCHONK_PTXAS_VERBOSE=ON
cmake --build build-nemochonk -j
```

Or integrated into the main Strata engine build (`-DSTRATA_BUILD_NEMOCHONK=ON`).

---

## Quick Usage

### 1. Native GGUF (`Q4_K_M`, 55 GiB) with 2x RTX 3090 Peer-Direct, Elastic VMM, or Pipeline

```sh
# 2x GPU Asymmetric Peer-Direct + Elastic VMM + MTP (lowest Host RAM: 30.7 GiB, up to 147.6 tok/s @ ctx 256K)
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --mtp-dir /path/to/NemoChonk-Nano-95B-A7B-Preview --mtp-depth 2 \
  --gpus 1 --peer-device 1 --peer-direct 1 --ctx 262272 --elastic 1 --promote 3 \
  --chat "Explain Gated Delta Product recurrence in three bullets." --gen 256

# 2x GPU Symmetric Pipeline Base (94.70 tok/s sustained at full 256K context)
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --gpus 2 --ctx 262272 --promote 3 \
  --chat "Write a Python LRU cache." --gen 512
```

### 2. Built-In OpenAI HTTP+SSE Server & Strata Web UI

`strata-nemochonk --port` serves `/v1/chat/completions` (streaming SSE with `[THINK]...[/THINK]` -> `reasoning_content`, OpenAI `tools`/`tool_calls`, `data:image/` multimodal input with `--mmproj`, multi-turn Prefix Cache, UTF-8 boundary buffering, `usage`, and `timings`), `/v1/models`, `/props`, and `/health` with zero third-party dependencies:

```sh
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --mtp-dir /path/to/NemoChonk-Nano-95B-A7B-Preview --mtp-depth 2 \
  --gpus 1 --peer-device 1 --peer-direct 1 --ctx 32768 --elastic 1 --promote 3 \
  --port 8081 --host 127.0.0.1 --served-model-name nemochonk-nano-95b-q4km
```

In **Strata Web UI**, add an OpenAI-compatible connection pointing to `http://127.0.0.1:8081/v1` (or launch via Strata TUI / `strata serve`, which speaks the native `--serve` stdin/stdout protocol wired in `terminal/serve/nemochonk_kind.py`).

### 3. Choosing the primary GPU in Peer-Direct

In Peer-Direct the primary card runs every dense layer, holds the KV cache, takes the LRU promotions and pays the per-layer routing reads, while the peer only holds a static expert tier. When the two cards sit on host links of different speed (an M.2 or x16 slot next to a Thunderbolt / USB4 eGPU or an x4 riser), the card on the faster link should be the primary. `--peer-auto 1` measures both links at start (pinned 64 MiB H2D, 4 KiB D2H round trip) and swaps the two when the peer's link is clearly faster (>= 1.4x the bandwidth, latency at most 10% higher, twice in a row) and both cards have the same SM and VRAM within 5%. Without it the order given is used.

2x RTX 3090 (one on M.2 PCIe 4.0 x4: 6.1 GB/s, 6 us; one on Thunderbolt PCIe 3.0 x4: 2.4 GB/s, 14 us), i7-12700H, Windows 11, AtomicChat `MXFP4_MOE` GGUF, `--gpu-ids 0 --peer-device 1 --peer-direct 1 --ctx 8192 --mtp-dir <official> --mtp-depth 2 --vram-reserve-gb 0.5 --promote 16`, same expert profile for every run, `--bench --pp 512,4096 --tg 256 --repeats 2`:

| Primary | pp 512 / 4096 (tok/s) | tg (tok/s) |
|---|---:|---:|
| Thunderbolt card | 839-1,160 / 1,473-1,475 | 79.6-87.7 |
| Thunderbolt card first, `--peer-auto 1` (swapped) | 911-1,395 / 1,728-1,739 | 103.6-119.2 |
| M.2 card | 902-1,417 / 1,723-1,738 | 104.3-123.0 |

---

## Verification & Quality Gates

- **Unit tests (`nc_unit_test`)**: **33/33 suites PASS** across MXFP4, GDP Householder-3 + exact FP32 WY chunked prefill (`cos=1.0000000`), tiled `cp.async` + BF16 `mma.sync` MQA prefill (`cos=1.0000000`), DSA 256K parallel radix top-2048 (`bad=0` over 65,536 scores), FP8-E4M3 block-32, BF16/F16 prefill parity, Strata `S4_K`/`S3_K`/`S2_K` CUDA DP4A (`cos=1.0000000`), all 19 GGUF quant formats (`cos=0.999983-1.000000`), `T<=6` fused Q8_1 epilogues (7 kernels, `0` byte diff), MQA-16 Shared-KV (`cos=0.9999987`), AVX2 `f32->bf16` Peer staging (`bad=0`), Peer Direct Signal (`L=768` & `L=4096`, timeout/abort), Q8_1 subnormal guards, non-finite router top-k, Prefix KV invalidation, Elastic CUDA VMM borrow/return, 1:1 Peer balanced placement, GPU-side sampling, WMMA TC grouped MXFP4 (`cos=1.0000000`, `3.81x` on RTX 3090), DSA Indexer WMMA TC (`2.95x`), Dense BF16 prefill cache, DSA KV quant parity, MTP speculative sampling, Tekken v15 normalization, HTTP UTF-8 JSON sanitization, and `mmproj` guard.
- **TUI & serve unit tests**: `PYTHONPATH=terminal python3 -m unittest tests.test_setup_nemochonk -v` -> **23/23 PASS**.
- **Exact numerical & KL parity**: `block_00..04` real-weight taps vs FP32 NumPy verified at `cos = 0.9999943 - 0.9999951`; exact-kernel refresh (`a31f10fdb` vs `baf8bbfc0`, 192-tok prompt) verified at `KL = 2.11e-08` (`Q4_K_M`) and `KL = 4.33e-08` (`BF16+MXFP4`) with identical `top1` token; bit-exact greedy parity (`0` diff) verified for `eprof=0` vs `eprof=1`, `1x` vs `2x` Peer-Direct, and Base vs MTP.
- **Live Pixtral Vision & HTTP `tools` / Prefix Cache**: verified live multimodal output on `UD-Q4_K_XL` + `mmproj-BF16.gguf` (`54 vision tokens, nans=0`), `finish_reason: "tool_calls"`, and `71.4x` prefill speedup on a `10,818`-token multi-turn prompt.
- **Strata CI gates**: `check_no_ggml.py` (sources + both binaries CLEAN), `check_no_mmq.py` (CLEAN across 2,154 device functions), `check_isa_guard.py` (`0` wide-ISA violations), `check_links.py` (CLEAN across 142 pages), and **0 register spills across `sm_75;80;86;89;90;120a`** (plus opt-in Pascal `sm_61` FP32-SIMT prefill on CUDA 12.x).

---

## Benchmarks Summary (1x & 2x RTX 3090, PL 280W)

All measurements on 2x NVIDIA GeForce RTX 3090 (`sm_86`, **enforced power limit `PL 280W` per GPU**), AMD Ryzen Threadripper PRO 3945WX (22 AVX2 threads, `0%` idle CPU), 125 GiB DDR4, CUDA 13.2.86, driver `595.112.07`. Full context tables (`512 -> 262,144`) and commands are in [docs/benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md).

### Complete 1x & 2x RTX 3090 (`PL 280W`) Summary (`--ctx 262272`, 512 -> 256K)

| Model & Configuration (`PL 280W`) | Hardware | Host RAM | pp 16K | pp 256K | tg 2K | tg 64K | tg 128K | tg 256K |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` Peer MTP `d=2` + Elastic (`eprof=1`) | 2x RTX 3090 | 30.71 GiB | 1,144.4 | 609.3 | **141.30** | **102.70** | 95.60 | 69.80 |
| `Q4_K_M` Pipeline MTP `d=2` (`--gpus 2 --mtp-dir`) | 2x RTX 3090 | 53.48 GiB | 813.8 | 551.4 | 127.55 | 100.02 | 94.87 | 73.35 |
| `Q4_K_M` Pipeline Base (`--gpus 2`) | 2x RTX 3090 | 51.89 GiB | 892.5 | 585.7 | 100.47 | 98.38 | **97.16** | **94.70** |
| `Q4_K_M` Peer-Direct Base (`eprof=1` / cold) | 2x RTX 3090 | 29.09 GiB | **1,176.8** | 661.8 | 108.38 | 93.24 | 90.87 | 89.54 |
| `Q4_K_M` Single-GPU MTP `d=2` (`--gpus 1 --mtp-dir`) | 1x RTX 3090 | 53.48 GiB | 474.3 | 393.3 | **80.19** | 65.45 | 67.03 | 53.23 |
| `Q4_K_M` Single-GPU Base (`--gpus 1`) | 1x RTX 3090 | 51.89 GiB | 565.9 | 448.0 | 66.91 | 60.01 | 59.10 | **58.42** |
| `BF16+MXFP4` Peer-Direct MTP `d=2` (`--mtp 1`) | 2x RTX 3090 | 23.38 GiB | 1,023.5 | 609.5 | 91.06 | 87.13 | 67.87 | 68.13 |
| `BF16+MXFP4` Peer-Direct Base (`eprof=1` / cold) | 2x RTX 3090 | **21.79 GiB** | 1,151.5 | **662.3** | 69.28 | 64.76 | 63.87 | 62.93 |

Peak highlights (`PL 280W`, commit `a31f10fdb`, `--ctx 32768`, `eprof=1`):
- **`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`UD-Q4_K_XL`, 49.72 GiB, native MXFP4 experts + `mtp-Q8_0.gguf`)**:
  - **2x RTX 3090 Peer-Direct**: **`1,948.69 tok/s` pp4K** / **`105.39 tok/s` Base decode** (`99.9%` VRAM hit, `21.88 GiB` Host RAM) and **`1,885.47 tok/s` pp4K** / **`148.77 tok/s` MTP `d=2` decode** (`99.4%` VRAM hit, `23.47 GiB` Host RAM).
  - **1x RTX 3090**: **`758.65 tok/s` pp4K Base** (`72.50 tok/s` Base decode) and **`96.35 tok/s` MTP `d=2` decode** (`678.94 tok/s` pp4K, `85.6%` VRAM hit).
- **Official `BF16 + MXFP4` (63.33 GB safetensors, 2x RTX 3090 Peer-Direct)**: **`1,955.99 tok/s` pp4K Base** (`21.88 GiB` Host RAM) and **`1,850.55 tok/s` pp4K / `1,844.47 tok/s` pp16K MTP `d=2`** (`105.71 - 110.73 tok/s` decode, up to `121.60 tok/s` at 82.7% accept).
- **`AtomicChat Q4_K_M` (55.00 GiB GGUF)**: **2x RTX 3090 Peer-Direct** **`1,631.32 tok/s` pp4K Base** and **`1,502.03 tok/s` pp4K / `147.84 tok/s` MTP `d=2` decode** (`146.21 tok/s` at 16K); **1x RTX 3090** **`617.67 tok/s` pp2K / `92.37 tok/s` MTP `d=2` decode**.
- **Multi-turn HTTP Prefix Cache (`10,818`-token context)**: **`71.4x` faster prefill** (`9,521 ms -> 133 ms`, `24.8x` faster total turn wall time).
