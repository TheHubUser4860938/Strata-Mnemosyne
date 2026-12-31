# Mistral 5 NemoChonk (`strata-nemochonk`)

## Concurrent text requests on one NVIDIA GPU

Use matching versions of the server and CUDA ncx engine that support concurrent requests. The default is one request.
To let four clients generate at once, choose **Concurrent requests** in the app or use
`--parallel 4` with an installed NemoChonk pack. The other choices are 1, 2 and 3.
With an Ultra pack installed and a compatible engine selected, run

```sh
strata launch --family nemochonk --model Ultra --parallel 4
```

Each slot has its own context and sampling state. Allow more GPU memory for longer contexts.
Concurrent requests grow their key and value cache on the GPU. Use one request if you need
`--no-kv-grow` or a positive `--kv-resident` setting.
When a read crosses a 4,096-token checkpoint while other replies are decoding, active replies
normally advance between chunks of up to 512 tokens. Solo reads with no other active decoder
can borrow space from the expert cache to advance in checkpoint windows of up to 4,096 tokens,
and shorter turns can use the same prefill window as a single request.
If a slot is free, a waiting prompt can start at a chunk boundary when it needs at most half
as much reading as the current prompt has left. A cached conversation counts only its new tokens.
The long prompt resumes where it stopped. It can give way twice before it finishes reading.
Picture requests wait for all text slots to finish and run alone.

Each active reply normally gets one step between chunks. To try two or four steps, set
`NCX_BATCH_BURST=2` or `NCX_BATCH_BURST=4`. This can delay the long prompt. The engine checks
for a yield or cancellation between steps and starts no extra step after 32 ms.

With multiple slots and vision off, the engine normally reserves workspace for up to 512 rows.
Loading a vision pack keeps the card's usual size because picture requests use that workspace
directly. An explicit `--tmax` or `NCX_TMAX` still sets the size, subject to memory limits.
For a turn that fits up to the next checkpoint, or for a long read with no active decoder, the
engine can borrow space from the expert cache to read in windows of up to 4,096 tokens. This
avoids extra splits that can change the generated text and keeps solo prompts fast. While other
slots are decoding, long reads drop back to 512-token chunks. Set `NCX_PP_CHUNK=512` to limit
those pauses or `NCX_PP_CHUNK=4096` to allow larger windows on concurrent long reads too. A
larger window can delay other requests. The engine returns the space before it runs another
slot. Different memory limits and prefill boundaries can still produce different replies.

When comparing the same prefix in prompts of different lengths, set
`NCX_PREFILL_NO_SPLIT_K=1` on an NVIDIA Ampere or newer GPU. Set it for both runs.
This keeps each cuBLASLt dot product in a single reduction during BF16 prefill.
Splitting the sum can change rounding when the prompt length changes. The option applies
to single and concurrent requests and to `ncx golden`. Kernels for eight or fewer rows
stay the same.
The option is off by default. It can change the generated text and does not guarantee
identical results across different chunk boundaries, GPU models or CUDA versions.

With two or more slots, ncx disables speculative decoding and defaults conversation parking to off.
Pass `--conversation-cache-mib N` to opt into a shared host-RAM conversation cache behind the
independent slots. When a slot is evicted or replaced by another prompt, ncx parks its KV and
checkpoint state in host RAM and restores it onto any slot over PCIe on a later match.
A slot can reuse its own previous prefix, even when the next turn omits an empty thinking block.
That checkpoint uses about 27 MiB of system memory per slot on Nano.
Choose one slot to keep drafting and automatic parking available.
The setting applies to ncx packs on a single CUDA GPU with virtual memory support.
Other NemoChonk backends and multi-GPU runs still use one request.

On CUDA and HIP, use `--kv bf16`, `--kv q8_0` or `--kv q4_0` to choose a cache format. Leave it out
to let the engine choose. The memory plan includes the indexer keys in every format.
On CUDA with virtual memory support, the card maps memory in blocks as the prompt grows.
Cancelling a read releases its blocks. Under pressure the engine first lends tail hot experts
down to a 75% floor so cached contexts stay in memory, then releases the least-recently-used
idle slot if more space is needed, and restores surplus freed memory back to the hot expert
pool. It keeps active and paused requests.

To diagnose sampling, set `NCX_BATCH_SAMPLE=0` before launch to select sampled tokens
one request at a time. Greedy decoding still selects tokens together. `NCX_GDP_FUSE=0`
controls the single-stream recurrence. Batched CUDA decode always uses the fused
recurrence so each row updates the state of its own slot.

## Engine overview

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

For a DGX Spark (GB10) with CUDA 13, build `ncx` for `121a-real` to unpack
pairs of MXFP4 expert weights with a native instruction during decode.
The weights are exact in FP16. The dot product still accumulates in FP32.
The generic `121-real` build uses the portable unpacker.

```sh
cmake -S engine/src/nemochonk -B build-ncx-gb10 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a-real
cmake --build build-ncx-gb10 --target ncx -j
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

For JSON mode, use Strata's Python server (`strata serve`). The standalone `--port` endpoint accepts tool calls but returns HTTP 400 for `response_format` types `json_object` and `json_schema`. The Python server validates the generated output; this is not constrained decoding.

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

## Experimental Nano Ultra settings in this fork

These options are for the **NCX `.strata` runtime**. The CUDA packager
ships the `ncx` build target as `strata-nemochonk`. Building the native
executable of that name or editing a run file alone won't update the
installed component. Check the Nano selection with `strata components engine`.

This example is for Derisked Ultra on one Linux RTX 4090, with CUDA 13.5,
elastic BF16 K/V, automatic expert placement and DMTP-5 already configured.
It isn't a default or a memory budget for other systems. Stop the server,
merge these entries into the existing `env` object in the Terminal's
`strata-nemochonk-ultra.json`, then start `./run-nemochonk-ultra.sh` again.
Keep your model paths, context, reserve and other options. Values inside
`env` are strings.

For the two long-prompt slowdowns, see the [indexer walkthrough](NANO_INDEXER.md).
It explains the optional switches **not** in this example, how to tell
which path ran, and why tensor scoring is not a parity claim.

```json
{
  "env": {
    "STRATA_NCX_KV_RESIDENT": "16384", "STRATA_NCX_KV_STAGE": "1",
    "STRATA_NCX_DFLASH2": "0",
    "NCX_IDX_BATCH": "1", "NCX_IDX_TC64": "1", "NCX_IDX_PAR": "1",
    "NCX_IDX_SIEVE": "1", "NCX_IDX_EARLY": "1", "NCX_IDX_HOLD": "1",
    "NCX_IDX_WIDE": "1", "NCX_IDX_BITMAP": "1", "NCX_IDX_WIDEMASK": "1",
    "NCX_IDX_PAIR": "1", "NCX_IDX_FAN": "1",
    "NCX_I8_XPOSE": "1", "NCX_I8_W2PACK": "1",
    "NCX_POOL_HEAT": "1", "NCX_ROUTE_FIRST": "1",
    "NCX_ADMIT_MARGIN": "0.75", "NCX_SCRATCH_MAX": "128",
    "NCX_HEAT_DENSE": "1", "NCX_MISS_TAIL": "1",
    "NCX_MTP_IO": "1", "NCX_ROW_FREE": "1"
  }
}
```

* The first 16,384 K/V rows stay on the card, rounded to pages. Later rows
  use pinned RAM. The index stays on the GPU. Staging reuses GPU scratch
  for long prompts. Turn staging off too if you turn the split off.
* `--kv-resident` instead keeps hot K/V rows on the GPU and backs them
  with host memory, with optional SSD spill. Since v0.2.47 NCX also
  tries to keep the [full index](NANO_INDEXER.md#gguf-is-a-separate-experiment)
  on the GPU by default.
  To try it, remove `STRATA_NCX_KV_RESIDENT` and `STRATA_NCX_KV_STAGE`
  from `env`, then set `kv_resident` to `16384` at the top level of the
  config. Remove that key to let Strata choose automatically. Don't combine
  a split with a positive `--kv-resident` or `--no-kv-grow`.
* The split keeps this fork's short-window scoring choices. To try
  upstream's shared-key scorer on the same split, add `"NCX_IDX_WIN": "1"`.
  Remove the key to return to the fork's choice. Without a split, the
  upstream scorer is on by default; `"0"` disables it.
* For an experimental **Q8_0 cache** on the RTX 4090, add
  `"NCX_KV_TYPE": "q8_0"` with the 16,384-row prefix, staging and
  `NCX_ROW_FREE` enabled. This stages packed rows without converting
  them back to BF16. The smaller temporary buffer can leave more room
  for experts at 1M capacity, but the GPU prefix also takes space.
  Q8 can change answers. Remove `NCX_KV_TYPE` to return to BF16.
* For long prompts with new images, add `"NCX_IMG_SUPER": "1"` to
  `env` and restart. This lets Nano Ultra batch image and text rows
  together on the RTX 4090 with staging and `NCX_ROW_FREE` active.
  It does not enable MTP for new images. Look for `NCX_IMG_SUPER:`
  in the log to see how many image rows each batch used. Short prompts
  and DFlash2 keep their existing behavior. Remove the switch to undo.
* To keep **all persistent BF16 K/V in RAM**, change `STRATA_NCX_KV_RESIDENT`
  to `"host"`, not `"0"` (which keeps K/V on the GPU). The index and
  temporary buffers still use the GPU. Keep `STRATA_NCX_KV_STAGE` at `"1"`.
  In this mode, `"NCX_KV_FIRST": "1"` lets the RTX 4090 read the first
  9–4096 rows directly from the GPU projections during ordinary whole-row
  prefill. It still writes the cache. Look for `NCX_KV_FIRST:` in the log.
  Longer staged batches, cached continuations and decode don't use this
  shortcut. Remove `NCX_KV_FIRST` to test host-only without it, or return
  `STRATA_NCX_KV_RESIDENT` to `"16384"` to restore the example above.
* With host-only BF16 K/V and staging, `"NCX_KV_VERIFY": "1"` lets the
  RTX 4090 copy K/V into temporary score space for six-row draft checks
  starting at position 2048 or later and ending within 4096 tokens.
  Each layer gets a fresh copy. The cache in RAM stays authoritative.
  `NCX_KV_VERIFY_LAYERS:` counts layers staged per request, not accepted
  tokens. Remove the switch to return to direct reads during verification.
* With host-only BF16 K/V, staging and `NCX_ROW_FREE=1`, the experimental
  `NCX_PP_ROUTED=1` waits for both chunks' routing decisions before
  uploading expert weights. It covers fresh text prefills whose main
  round is exactly 4096 rows plus 1–4096 more on a single RTX 4090.
  It skips unused uploads, not expert calculations. Waiting can cost
  more than it saves. Look for `NCX_PP_ROUTED:` in the log. In these
  rounds expert lookups count distinct routed experts per layer rather
  than the whole staging plan. `NCX_PP_ROUTED=overlap` uses the same
  filter but queues work for experts already in VRAM before the CPU
  waits for routing decisions. Look for `NCX_PP_ROUTED: overlap` in
  the log. Remove the switch to disable either mode.
* `NCX_PP_FIRST=1` lets the server send the first token while it reloads
  expert weights after a borrowed prefill. This experiment targets text
  on a single RTX 4090 with host-only BF16 K/V. It waits for the reload
  before continuing generation. Look for `NCX_PP_FIRST:` in the log.
  Some wait time can move into the reported decode time. Compare time
  to first token and total request time, not just decode tokens/s.
* `NCX_IDX_*` selects scoring and lookup paths by request size. `FAN`
  needs `PAIR`; `EARLY` changes when `SIEVE` starts. `NCX_I8_*` changes
  grouped expert layouts, not K/V precision.
* `NCX_IDX_DEEPFAN=1` tests sharing key reads across six queries at
  a time on the single-target Linux `sm_89` build. It keeps the vector
  scorer's arithmetic. It needs staging and `NCX_IDX_BATCH=1`, a full
  merged tile starting at position 524288 or later, and an original
  tile width of 8–15. Leave `NCX_IDX_TC64_LONG` off. Look for
  `NCX_IDX_DEEPFAN:` once per active width. It doesn't change decode.
  Remove the switch and restart to use the original scorer.
* `NCX_IDX_STRIPE=1` changes the order of score tiles for the RTX 4090
  bitmap path between 262,144 and 524,288 positions. It groups two sets
  of queries that read the same keys. Look for `NCX_IDX_STRIPE:` in the
  log. Remove the switch to return to the usual order.
* `NCX_IDX_RADIXCUT=1` tests a shortcut in the same bitmap range.
  The selector skips the last selection pass only when every score in
  the cutoff group belongs in the result. `NCX_IDX_STRIPE` takes
  precedence. `NCX_IDX_RADIXCUT:` in the log confirms the selector ran,
  not how often it could skip that step. Remove the switch to disable it.
* `HEAT_DENSE` needs `POOL_HEAT`. `MISS_TAIL` also needs `ROUTE_FIRST`
  and eligible misses. `ROW_FREE` requires staging and the grouped INT8
  path. Leave `NCX_BW` and `NCX_I8_NT` unset for it.
* `NCX_I8_GROUPSCAN=1` tests a parallel count of expert work on the
  single RTX 4090 build. It needs `ROW_FREE` and an Ultra pool prefill
  chunk of 768–4096 rows. It doesn't change which experts run. Look
  for `NCX_I8_GROUPSCAN:` in the log. Remove the switch to disable it.
* `NCX_ROUTER_RED=1` tests warp reductions when selecting the target's
  ten experts. It needs a standalone Linux CUDA build for `sm_89` alone,
  serving Nano Ultra on one Ada GPU. It covers 1–4096 rows and leaves
  the draft router alone. Leave `NCX_TOPK_WARP` unset, even if its
  value is `"0"`. `NCX_ROUTER_RED:` logs submission, not graph replays.
  Remove the switch and restart to use the original router.
* To compare draft transfers, change only `NCX_MTP_IO` to `"0"` and
  restart. With `"1"`, look for `NCX_MTP_IO: replayed captured transfers`
  in the new log. A switch by itself doesn't prove it ran. The Monitor's
  acceptance rate is accepted proposals divided by offers since startup,
  not a speed measurement.
* `NCX_SCRATCH_MAX` caps temporary expert slots. This example keeps
  the usual cap of 128 for long prompts. A smaller cap leaves more room
  for resident experts but can require more transfer groups during prefill.
  Remove the numeric overrides rather than setting them to `"0"`.
  To undo the profile, restore your original `env` and restart. Recheck
  available memory before a long request.

### Experimental GGUF expert eviction

On a single RTX 4090 serving GGUF with a GPU expert pool and no CPU
experts, set `NCX_POOL_HEAT=1` and `NCX_HEAT_DENSE_GGUF=1` to cache
each expert's usage score per byte. These optional switches use that
cache during decode:

* `NCX_HEAT_BATCH_GGUF=1` finds up to four same-size slots per scan.
  A miss sent to scratch leaves its candidate available for the next miss.
* `NCX_HEAT_SIMD_GGUF=1` checks eight slots at once on supported x86
  CPUs with AVX2, AVX-512F and VL and a GCC or Clang build.
* `NCX_HEAT_ADMIT_GGUF=1` also uses cached scores when comparing an
  incoming expert with a potential eviction.

The first two keep the original search when it must prefer RAM-backed
experts or no exact-size slot is available. In the `heat GGUF:` log,
`reused` counts repeat searches avoided and `admissions` counts score
comparisons, not the number of experts moved. For debugging only,
`NCX_HEAT_CHECK_GGUF=1` checks the new choices against the original
picker and the cached admission scores against fresh calculations.
It stops the engine on a mismatch. Remove the switches and restart to
return to the original path.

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
