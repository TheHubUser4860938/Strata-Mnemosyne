# Strata Mnemosyne — a 180B model on one PC that remembers

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

An 180-billion-parameter model on a normal PC — one graphics card, some system RAM — that
**remembers**. Not in the client and not per app: the memory lives in the inference server, so
every client (OpenCode, Claude Code, Codex, the web app) shares one store and no harness has to
re-send history. The server remembers, and it remembers the same way no matter which app is
knocking.

This repository is the **memory-core** fork of [upstream Strata](https://github.com/Niko1221/Strata)
(MIT). It sits on **0.2.26** and adds three things, described in their own sections below:

- **The memory system** — facts, documents and a concept map in the server, recalled into every
  conversation. [How it works](#the-memory-system)
- **Cartridges** — a page of knowledge seeded once into the engine's K/V, so a conversation starts
  warm. [How it works](#cartridges-knowledge-that-rides-the-kv)
- **The reason dial** — 41 framings on DavidAU's model families, steerable from any door.
  [How it works](#the-reason-dial)

Everything else is upstream Strata, byte for byte, and `"memory": { "enabled": false }` returns
every path to it. This checkout builds its own engine from source. Upstream is at
**0.2.27** (app, host and Terminal 0.2.27, Control and the Qwen4 engine 0.1.74.2; the Qwen, Inkling
and Ling engines stay 0.1.73): **Qwen4-35B-A3B** is in Strata, with its own engine
(`strata-q4-lite`) next to the one you have — one download, two programs. Both the `.strata` tiers
(Compact, Balanced, Ultra, to 512K context) and the eight GGUF quants (Unsloth's three and SC117's
five abliterated ones, to 1M) are pickable in the app and the Terminal, on NVIDIA, AMD, Intel Arc
and Apple Silicon, with an optional MTP draft file, an optional Loop that re-reads the model's
reasoning, and a [choosable n-gram table](#the-n-gram-table-a-bigger-one-is-optional). Full list:
[release notes](https://github.com/Niko1221/Strata/releases/latest).

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

## The two names, and they are not decoration

The project is **Strata**. Its built-in memory system is **Strata Mnemosyne** — Mnemosyne being
the Titaness of memory, mother of the Muses, and the literal root of *mnemonic*: the store is
named after memory itself. The assistant that recalls it is **Clio** (KLEE-oh), the Muse of
history: the one who decides what gets recorded and what gets repeated. The split is
architectural, not window dressing — storage is passive and curated, recall has rules, budgets and
judgement. The mythology *is* the spec: a store that never forgets, and a retriever with taste.

## Try it

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth GGUF:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS. **Abliterated GGUF (SC117 — the same model
with refusals ablated, on Unsloth's quants):** UD-Q2_K_XL, UD-Q3_K_XL, UD-Q4_K_M, UD-Q5_K_XL,
UD-Q8_K_XL. Each quant ships with one n-gram table and takes a bigger one:
`--ple iq4_nl|q5_1|q8_0|bf16`.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

```sh
git clone -b memory-core https://github.com/TheHubUser4860938/Strata-Mnemosyne.git
cd Strata-Mnemosyne && ./setup.sh
```

**At least 32 GB of memory: RAM and graphics memory (VRAM) together** — on a Mac or a Ryzen AI Max
that is the unified memory. A 32 GB PC with a 12-16 GB card runs the smaller sizes; 64 GB runs
every size. You also need about 80 GB of free SSD, Windows 10 / 11, Linux or macOS, and a current
driver. Two or three cards of the same make can share a
model ([multi-GPU](docs/MULTI_GPU.md)).

| Works on | Guide |
| --- | --- |
| **NVIDIA** GeForce RTX 20, 30, 40 and 50 series, 12 GB or more | [Install](#install) |
| **AMD** Radeon RX 6800 and newer, Radeon AI PRO R9700 | [AMD cards](docs/AMD_HIP.md) |
| **Intel** Arc | [Intel Arc](docs/INTEL_ARC.md) |
| **Apple Silicon Mac**, M1 or newer, macOS 15 or newer | [Mac](docs/MAC.md) |
| **AMD Ryzen AI Max (Strix Halo)** and other unified-memory PCs | [Strix Halo](docs/STRIX_HALO.md) |
| Older cards and processors | [Older GPUs](docs/OLDER_GPUS.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

### 1. The app (easiest)

Download the file for your computer, open it, press install on the model it recommends. The app
picks the engine for your card by itself; the model download is 40-70 GB and resumes if it stops.

**Windows** [![Windows](https://img.shields.io/badge/Windows-10%20%2F%2011-0078D4?style=for-the-badge&logo=windows&logoColor=white)](https://github.com/Niko1221/Strata/releases/latest/download/Strata-0.2.27-windows-x64-setup.exe)
**Linux** [![Linux](https://img.shields.io/badge/Linux-AppImage-FCC624?style=for-the-badge&logo=linux&logoColor=black)](https://github.com/Niko1221/Strata/releases/latest/download/Strata-0.2.27-linux-x86_64.AppImage)
**Mac** [![Mac](https://img.shields.io/badge/Mac-Apple%20Silicon-333333?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/Niko1221/Strata/releases/latest/download/Strata-0.2.27-macos-arm64.dmg)

| First start | What to do |
| --- | --- |
| **Windows** | Run the `.exe`. No administrator rights. If Windows says "Windows protected your PC", choose **More info**, then **Run anyway**. |
| **Linux** | `chmod +x` the file and start it. It needs FUSE 2: `sudo apt install libfuse2t64` (Ubuntu 24.04+) or `libfuse2` (22.04). |
| **Mac** | Open the `.dmg` and drag Strata onto Applications. |

<sub>Files: `Strata-0.2.27-windows-x64-setup.exe` · `Strata-0.2.27-linux-x86_64.AppImage` · `Strata-0.2.27-macos-arm64.dmg`</sub>

All files: [releases](https://github.com/Niko1221/Strata/releases/latest). Chat, a **Monitor** of
model and GPU, a **Models** page and **Settings**; the chat can work in a folder on your PC, and
in **Manual** mode it asks before it changes a file. It searches the web when asked (DuckDuckGo or
Bing — the search words are the one thing that leaves your PC).

<p align="center"><img src="docs/media/app-chat.png" width="900" alt="The Strata app: a chat where the agent built a small voxel pagoda garden, with the page open in the preview on the right"><br>
<sub>The agent wrote a voxel pagoda garden as one HTML file, and the page opens in the preview next to the chat</sub></p>

### 2. The Terminal (one line)

The `strata` command, for scripts, servers and AI agents.

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh    # Linux, Mac
```

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex                                                       # Windows
```

Then `strata launch` asks one question at a time (model, context, pictures, who may connect),
downloads what it needs and starts serving. No admin rights; every download's SHA-256 is checked.

```sh
strata launch                              # guided: model, context, pictures, access, then serve
strata launch --model q2_0 --yes --no-tui  # no questions: serve and print the address
strata launch --status                     # what is being served now
strata monitor                             # watch speed, GPU, memory and requests
strata update                              # get the newest engine
strata doctor                              # check the installed files
```

`strata launch --access lan` reaches your phone or another PC and makes an API key for you.
`strata --help` lists everything; [docs/TERMINAL.md](docs/TERMINAL.md) explains it.

<p align="center"><img src="docs/media/terminal-monitor.png" width="900" alt="The Strata Terminal monitor overview while the model writes a reply"><br>
<sub><code>strata monitor</code> while the model writes a reply: speed, GPU, memory and the recent requests</sub></p>

### 3. Let your AI set it up

Paste this into Claude Code, Cursor, Codex or Copilot:

```text
Set up Strata with its built-in memory (Strata Mnemosyne) on this PC for me:
https://github.com/TheHubUser4860938/Strata-Mnemosyne - use the memory-core branch, follow
docs/AI_SETUP.md in that repository. The memory is ON by default on that branch, and setup
fetches its embedder as part of the install.
Before reporting done, verify the boot banner says "memory core on" (and, on a DavidAU
install, "reason modes on"), and /memory-ui answers.
```

An agent can also drive install/start/stop through Strata's [MCP server](docs/MCP_SERVER.md).
Repository rules for agents: [AGENTS.md](AGENTS.md).

### 4. Connect your apps

| Your app speaks | Base URL |
| --- | --- |
| OpenAI API (most apps and agents) | `http://127.0.0.1:8005/v1` (any API key, any model name) |
| Anthropic API (Claude Code) | `http://127.0.0.1:8005`, without `/v1` |
| OpenAI Responses API (Codex CLI) | `http://127.0.0.1:8005/v1/responses` ([setup](docs/DETAILS.md#the-responses-api-and-codex-cli)) |

`strata connect` prints the exact settings for OpenCode, Codex CLI, Claude Code, oh-my-pi, pi,
Hermes Agent and OpenClaw, and `strata connect opencode --write` writes them for you (with a
backup).

## The memory system

The store lives in the server, in its own PostgreSQL database, and every app that connects shares
it. It remembers three kinds of thing.

- **Facts.** One claim per row, filed on a subject shelf (`TECH`, `POL`, `USR/PREF`). A row knows
  when it was said and how often it has been served. A correction supersedes the old row rather
  than deleting it, so the chain stays visible.
- **Documents.** Point the store at a folder of text and it indexes it: one drawer per book, cut
  at the headings the book itself writes. A hit carries where it came from, and you can read the
  passage back out of the file.
- **A concept map.** The store asks the model which facts belong with which and keeps the graph
  beside the rows. It is used for recall — facts near the ones you asked about — and the Memory
  page draws it.

**Recall.** Each turn, the server looks the conversation up against the store: words and meaning
together, the meaning arm being a small CPU-only embedder that never touches the GPU your model
owns. What it finds is injected as one hidden system block. Your client sends nothing extra, and
every app gets the same memory because the server does the work.

**The store feeds itself.** Every turn is journaled. In the gaps between requests a curation loop
asks the model what in the journal is worth keeping, scores the candidates, files them on shelves,
merges duplicates, and retires the rows a newer fact replaces. The clerk is the served model
itself, so the store costs nothing but the idle time it uses.

**The model can look things up.** Give it the tool and the assistant browses its own store
mid-answer: `memory_search`, one tool, no client wiring.

| Verb | What it does |
| --- | --- |
| `q` | Ask with words |
| `class` | Walk one shelf, newest first |
| `catalog` | Read the map of the shelves |
| `cites` | Prove what an answer leaned on |
| `page` | Read a standing answer to a question the store is asked a lot |
| `code` | Ask what was decided about a file in the repo |

**The page.** `http://127.0.0.1:8005/memory-ui` is the store's own window: search, stats, forget,
the cartridge, the graph. The same surface answers JSON at `POST /memory`.

**What to expect.** On LongMemEval's oracle set the built-in memory answers about 72% of questions
correctly, and with memory muted nearly every answer is `idk` — the model is recalling, not
inventing. The weak spot is dates: temporal arithmetic lands near 0.43, and writing facts with
absolute dates is the one fix measured to move it. Every run, protocol and log:
[docs/MEMORY_CORE.md](docs/MEMORY_CORE.md).

## Cartridges: knowledge that rides the K/V

A cart is a page of knowledge the engine keeps as state instead of text. The standing cart is the
persona's files — soul, agent, skill, user, the box map, the voice notes — seeded once as an engine
session file. Every conversation starts on it, and the bytes are never re-sent. Its name is a
content hash of those files, so it only changes when a hand edits one.

Two headers, both optional:

- `X-Strata-Carts: name` carries a cart from the ledger into this conversation.
- `X-Strata-Carts-Graft: name` starts a new request on the cached prefix of a conversation you
  saved earlier, so the second lane begins warm while the first one keeps running.

Send neither and the prompt is exactly what it was. A cart is a cache, not a library: text plus
routing is how a corpus works, and a cart is what you keep warm because it gets asked about.

One idea is still research, not a result: knowledge stored as model-produced K/V with no source
text in the prompt at all (the AKBASCORE MAM / NIRVANA cognitive cartridge,
[ceceli33/titan-cognitive-core-v2](https://github.com/ceceli33/titan-cognitive-core-v2)). The
authors claim no semantic transfer, and neither do we; positive and negative results land in
[docs/MEMORY_CORE.md](docs/MEMORY_CORE.md).

## The reason dial

DavidAU's re-quants of Qwen3.8-Flash-Next ship a chat template that answers to a `{REASON:name}`
tag, and the cast reads like a convention badge: **DevOracle**, an architect who cannot resist
proposing a refactor; **House**, who diagnoses first and is pleasant later; **Curie**, lab notebook
before opinions; **Socrates**, who would rather ask you a better question; **Every Joe**, who never
met a jargon term he didn't translate; **einstein+pkd**, who suspects the cartridge is a simulation.

**41 framings**, and this fork turned the tag into a steering system:

- **Pairs.** `joe+comedy` thinks like the first and answers like the second; `stark+coder` draws
  the architecture and ships the files. The server splices both constructs mechanically, so the
  grammar works through any door: a client tag, the `reason_mode` tool (an agent steers itself
  mid-task), or the Settings menu — which applies live, no restart.
- **Autonomous mode — the default.** `auto` picks a construct per request against the template
  author's own use-case map. No confident match, no pick; it never guesses. A conversation can pin
  a mode over it, a client tag outranks everything, and `GET /reason` shows what framed each
  conversation, including when a tag overruled the picker.
- **It steers the voice, not the scores.** Three sweeps over the published suites found no mode
  that beats the default on accuracy by more than noise. Pick a framing because you want that
  framing.

The dial rides the families whose chat template carries the grammar — **`dau`** and **`daureg`**.
Every other model answers to `reasoning_effort` (off, low, medium, high) and reports `plain` at
`GET /reason`. To hear the cast at full volume, the staff room wrote a second README —
[docs/README_MASHUP.md](docs/README_MASHUP.md) — neo thinking, House diagnosing, Vader commanding.

## Models

The app and `strata launch` recommend a size for your memory. Smaller sizes are faster, larger
sizes are a bit smarter. Setup's menu lists these families, in this order:

| Family | What it is |
| --- | --- |
| `qwen` | Qwen3.8-Flash-Next, ISTA-DASLab's GSQ-RCO quants — the original, the default recommendation |
| `swift` | Swift 1.5 (UkisAI's fine-tune): thinks much shorter, same sizes |
| `coder` | ISTA-DASLab's expert-pruned Coder: half the experts, ~32 GB of RAM, faster, weaker outside code |
| `dau` | Turbo-Brilliance, abliterated (DavidAU, on SC117's transplant): the `{REASON:}` model |
| `daureg` | The same dial without the abliteration |
| `unsloth` | Unsloth Dynamic, UD-IQ1_M to Q8_0 (68 to 188 GB downloads) |
| `huihui` | huihui-ai's abliterated v2 in the Dynamic sizes: answers plainly where the original declines |
| `heretic` | trubisky's quants of jeffpeng3's heretic v2 of Swift 1.5: the short-thinking fine-tune with refusals ablated, three sizes (85, 95, 109 GB), bits following the activations |
| `gyro` | Gyro by agentionai: the smallest way to run the model, on NVIDIA, AMD, Arc and Apple Silicon |
| `nvfp4` | NVFP4 packs (NVIDIA only): native FP4 on RTX 50 |
| `qwen36` | Qwen3.6-35B-A3B (Unsloth's MTP GGUFs): smaller, several requests at once |
| `ornith` | Ornith-1.5-35B-A3B (MIT): same architecture and engine path as `qwen36` |
| `hy4-flash` | Tencent Hy4-Flash (220B-A12B): SQ-64, SQ-96, SQ-128, named for the RAM the pack is made for |
| `inkling-2-mini` | Inkling 2 Mini (Thinking Machines): 26.4B-A3.4B, multimodal, DFlash 2 drafter, 1-64 slots |
| `ling-3.2-air` | Ling-3.2-Air (Inclusion AI): 104B-A7.4B, thinking on or off, tool calls, reads pictures; one file, from an 8 GB card up, with `--tier` deciding whether the rest sits in RAM or on the SSD |
| `qwen4-35b-a3b` | Qwen4-35B-A3B on its own engine (`strata-q4-lite`): three Strata packs (Compact, Balanced, Ultra) plus eight GGUF quants — Unsloth's UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS and SC117's five abliterated ones — each with a choosable n-gram table |

### Qwen3.8-Flash-Next sizes

| Your memory (RAM + VRAM) | Take | Why |
| --- | --- | --- |
| **32 GB** | **Gyro-S**, or the **[Coder](docs/MODELS.md#coder)** for code | The Coder keeps the experts that code uses |
| **40 GB** | **Swift 1.5** IQ2_XS (39.2 GB) or **Gyro-M** | Swift thinks for a shorter time before it answers |
| **48 GB** | **IQ3_XXS** (47.0 GB), or Unsloth's **UD-IQ1_M** | Slower, better |
| **64 GB** | **IQ3_S** (54.8 GB) | Matches the full model on the published tests |
| **96 GB or more** | Unsloth's **UD-IQ4_XS** to **Q8_0** | Closest to the full model |

Less RAM than a row says can still work, only slower: Strata switches to its
[low-RAM mode](docs/MODELS.md#a-big-graphics-card-and-little-ram) by itself. Every size, download
and what fits where: [docs/MODELS.md](docs/MODELS.md). Also available:
[NVFP4](docs/NVFP4.md) for NVIDIA cards, [Qwen3.6-35B-A3B](docs/QWEN36.md),
[OrcaRouter's Uncensored IQ3_XXS](docs/MODELS.md#orcarouter-uncensored-iq3_xxs), and
[Hy4-Flash packs](https://huggingface.co/strata-engine/Hy4-Flash-Strata).

### Inkling 2 Mini

A fast 26.4B-A3.4B multimodal reasoning model with a DFlash 2 drafter sidecar, one to sixty-four
concurrent slots, and vision. This fork offers eight builds: Strata's native SQ-20 (24 GiB card),
SQ-15 (16 GiB) and SQ-10 (12 GiB), each also as SC117's abliterated pack, plus ISTA-DASLab's
GSQ-RCO IQ3_S and Unsloth's UD-Q4_K_XL. A 4 GiB card is enough to start, and the nine older
Unsloth quants keep working on an install that has one.
[Inkling-2-Mini-Strata on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata).

### The n-gram table: a bigger one is optional

Every file of Qwen3.8-Flash-Next carries its n-gram lookup table at IQ4_NL, and the Q8_0 version of
that same tensor is far truer to the model's original. It is one file per family tree, so setup can
offer it beside whatever quant you choose — **`--ple-q8 on`** (an interactive setup asks; `--yes`
and the app take the bundled table).

- On the two-file families (`qwen`, `coder`, `dau`, `daureg`) the Q8_0 table downloads **in place
  of** the IQ4_NL file: 54.4 GB instead of 28.8, and nothing else changes.
- On the four-file families (`unsloth`, `huihui`) every file stays and the table rides beside them,
  read by `--ple-gguf`.
- One file per tree, pinned by size and SHA-256. A PC that already owns a table of that size links
  it instead of downloading it twice.

`swift`, `heretic`, `gyro` and `nvfp4` bring their own tables and are never asked. To point a Swift
model at a Q8 table by hand, the run config's `"args"` list takes:

```json
"args": [
  "--native",            "Strata-data/models/swift-IQ3_S/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
  "--native-dense-gguf", "Strata-data/models/swift-IQ3_S/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
  "--native-dense-gguf", "Strata-data/models/swift-IQ3_S/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
  "--ple-gguf",          "Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-Q8PLETable.gguf"
]
```

Where your PC has RAM to spare, setup does not lock the table into RAM by itself: it asks. Locked
in RAM (`--ple-io ram`) a fresh 4K prompt arrives about 18% sooner on a fast card (measured) — at
the table's own size in RAM the experts cannot use. Read from the SSD (the engine's default) and
only the rows each batch needs come off the drive. The answer is saved in the model's config
(`user_args`), so a later setup run rewrites nothing, and `--ple-io ram|ssd` answers for you.

**Qwen4-35B-A3B takes the same idea with four rungs to pick from.** Its n-gram table is the model's
second file, and Unsloth publishes it at four precisions in its `engram/` folder:

| Table | Download | Error against the lossless table (relative RMSE, Unsloth's own measure) |
| --- | --- | --- |
| `iq4_nl` | 11.52 GB | 0.0758 |
| `q5_1` | 15.36 GB | 0.0377 |
| `q8_0` | 21.76 GB | 0.0053 |
| `bf16` | 40.96 GB | 0 — the checkpoint's own rows |

Each GGUF quant ships with one of them (`iq4_nl` from UD-IQ1_S through UD-Q4_K_M, `q5_1` for
UD-Q5_K_XL, `q8_0` for UD-Q8_K_XL), and `--ple` names another:

```sh
strata launch --family qwen4-35b-a3b --model UD-Q4_K_M --ple q8_0
```

Pick a table that is not the quant's own and the download is that quant's experts shard plus this
one engram file — the bundled table is not fetched. The table lives in RAM, so a bigger one costs
RAM, not video memory. `--ple` with no word lets Strata pick the most precise rung the PC's RAM
keeps beside the experts that spill: on a 24 GB card with 125 GB of RAM that is BF16, measured. The
`.strata` packs keep their own two words, `q4` and `q8`.

## How fast is it?

Based on a 12 GB graphics card (RTX 5070, 64 GB RAM). Other cards:
[speed of each model](docs/MODELS.md#how-fast-is-each-size) and
[community results](docs/COMMUNITY_BENCHMARKS.md).

| Model | Answers appear at | Reads your prompt at |
| --- | --- | --- |
| **Q2_0** | `████████████` 94 tokens/s | `████████████` 2,650 tokens/s |
| **IQ2_XS** | `██████████░░` 79 tokens/s | `█████████░░░` 2,090 tokens/s |
| **IQ3_XXS** | `████████░░░░` 62 tokens/s | `████████░░░░` 1,750 tokens/s |
| **IQ3_S** | `███████░░░░░` 53 tokens/s | `███████░░░░░` 1,620 tokens/s |
| **Coder** | `███████░░░░░` 55 tokens/s | `██████████░░` 2,180 tokens/s |

On a 16 GB AMD card (RX 9070 XT, 47 GB RAM):

| Model | Answers appear at | Reads your prompt at |
| --- | --- | --- |
| **Q2_0** | `████████░░░░` 60 tokens/s | `█████░░░░░░░` 1,160 tokens/s |
| **IQ2_XS** | `███████░░░░░` 52 tokens/s | `█████░░░░░░░` 1,110 tokens/s |
| **Coder** | `██████░░░░░░` 44 tokens/s | `██████░░░░░░` 1,420 tokens/s |

A token is about ¾ of a word, so 60 tokens per second is faster than you can read. "Reads your
prompt" is how fast Strata takes in a long document, code or chat history.

## How does it work?

Models like this one usually run on servers with hundreds of gigabytes of graphics memory. Your
graphics card has 12-24 GB. Strata makes the model fit by sharing the work across your whole PC.
Picture a library.

- The model is a team of 24,576 small specialists ("experts"), like 24,576 reference books. Each
  word needs only 10 of them.
- **Your graphics card is the desk.** Small and fast: the roughly 4,000 books used most often lie
  open on it.
- **Your RAM is the shelves in the reading room.** All 24,576 books are there. When a word needs a
  book that is not on the desk, your processor reads it from the shelf at once, while the card
  keeps working.
- **Your SSD is the archive.** It holds a 29 GB lookup table. The model reads a few rows of it per
  word, so it does not need to sit in RAM.

<p align="center"><img src="docs/media/how-it-works.svg" width="860" alt="The model's 24,576 experts: the busiest on the graphics card, all of them in RAM, a lookup table on the SSD"></p>

A small helper also guesses the next few words. The big model checks all of them at once and keeps
the right ones. You get the same answer, 1.6-1.8x sooner. Long texts are read in big pieces, up to
8,192 tokens at a time, at over 1,000 tokens per second.

<p align="center"><img src="docs/media/guess-and-check.svg" width="860" alt="A small helper guesses the next words; the big model checks them all at once and keeps the right ones"></p>

The longer explanation: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md), every part and its numbers in
[docs/DETAILS.md](docs/DETAILS.md#how-it-works), and the [paper](docs/paper/Strata-Paper.pdf).

## Good to know

- **Pictures** are on for every model that can read them. Attach or paste one in the chat, or send
  it from your app. [docs/IMAGES.md](docs/IMAGES.md).
- **Thinking** can be off, low, medium or high, in the chat menu or your app's "reasoning effort".
  Off is fastest. On a DavidAU model the same control takes the 41 framings above.
- **The first message** of a chat is read in full, about 1 minute per 30,000 tokens. Follow-ups
  start in seconds.
- **One request at a time** by default. For more, use `--parallel N` ([BATCHING.md](docs/BATCHING.md));
  on a 12 GB card each answer gets slower.
- **Free and private.** MIT license, no account, no cloud, no telemetry
  ([what it downloads and when](docs/SAFETY.md)).

## Build from source

The repository's layout (since the 0.2.16 restructure): the Terminal, the server, setup and their
tests live under **`terminal/`** (`terminal/setup.py`, `terminal/serve/`, `terminal/tools/`,
`terminal/tests/terminal/`); the C++/CUDA/HIP/SYCL engine under **`engine/`** with `metal/` and
`sycl/` beside it; the app under **`app/`** (`app/desktop` is the Tauri shell, `app/host` the Node
host and web UI).

```sh
./setup.sh            # Linux and Mac: first run installs, later runs just start
START-HERE.bat        # Windows
./update.sh           # update the code, the engine and the packages without starting
```

Setup finds your card, asks the model, context, pictures and access questions (Enter takes the
recommended answer), downloads the model, compiles the engine for your backend, and starts serving
at `http://127.0.0.1:8005`. On a Mac, install Apple's Command Line Tools once
(`xcode-select --install`); the engine builds on your Mac in about 7 minutes. While the model
loads, your PC can be slow for 1-3 minutes — it is moving 35-55 GB into RAM.

> Updating, Docker, several cards, where the files go and every option:
> [docs/INSTALL.md](docs/INSTALL.md). To measure your PC: `tools/BENCH.bat` (`tools/bench.sh`),
> 5-10 minutes, and it writes a report you can share
> ([how](docs/COMMUNITY_BENCHMARKS.md#run-the-benchmark)).

**Tests** need no GPU and no downloads:

```sh
cd terminal && .venv/bin/python -m unittest discover -s serve -p 'test_*.py'   # the server and the memory system
python -m pytest terminal/tests/terminal                                       # the Terminal and Control
cd app/host && npm test                                                        # the app's UI
.venv/bin/python tools/test_setup_menu.py                                      # setup's own screens (from terminal/)
```

**Two opt-in settings** help on one card when the whole model fits in RAM (Q2_0 or IQ3_XXS on a
64 GB PC). Add to `strata-<model>.json` in the data folder, then restart:

- `"--adapt-async", "1"` in `"args"` — the expert cache updates on a helper thread instead of
  pausing the answer. Measured on an RTX 5070 (Windows, Q2_0): +4-5% decode, +7-10% on code and
  long documents.
- `"STRATA_PIN_BY_NEED": "1"` in `"env"` (Windows) — locks the experts the card needs first.
  Measured on the same card: +4.4% prompt reading.

## Status

In daily use — the find-more-bugs phase. The memory system, the cartridges and the dial run every
day on one box: an RTX 4090 with 125 GB of RAM. Most of the code was typed by AI coding agents
under a human's direction: the human picks the direction, owns the claims, and runs the
measurements on real hardware, so the numbers here are re-checkable rather than remembered.

Engine and server changes live on the `memory-core` branch; `main` stays a near-mirror of
[upstream Strata](https://github.com/Niko1221/Strata). MAM-derived code carries the attribution and
license terms of the AkbasCore repository (Copyright © 2026 Mustafa Akbaş).

## Something went wrong?

- **My PC froze the first time Strata started.** It is loading the model into RAM. Wait, and don't
  close the window. Still frozen after 10 minutes? Restart, close other programs, pick a smaller
  size.
- **It stopped while downloading or installing.** Start the app or `strata launch` again. It
  continues where it stopped.
- **It is very slow, or it says "the engine stopped unexpectedly".** Your PC is short on free RAM.
  Close other programs (browsers use a lot), or pick a smaller size such as Q2_0.
- **It says there is no engine for this PC.** In the app: **Settings → Engine → Update engine**. In
  the Terminal: `strata update`.
- **It says port 8005 is already in use.** Strata is already running. Look for its window.
- **The store answers "idk" to everything.** The memory block is off for that request, and the
  prompt says so. Check `GET /memory?stats=1` — the embedder tile shows whether the meaning arm
  loaded.

More fixes: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). Still stuck? Open an
[issue](https://github.com/Niko1221/Strata/issues) with the logs: in the app from
**Settings → Engine → Diagnostics → Save logs**, in the Terminal the output of `strata doctor`.
For a security problem, report it privately: [SECURITY.md](.github/SECURITY.md).

## All the guides

| Start here | Deeper |
| --- | --- |
| [Memory system, every measurement](docs/MEMORY_CORE.md) | [Models, sizes and what fits](docs/MODELS.md) |
| [The reason cast, at full volume](docs/README_MASHUP.md) | [How it works](docs/HOW_IT_WORKS.md) · [the paper](docs/paper/Strata-Paper.pdf) |
| [Terminal: every screen and flag](docs/TERMINAL_LAUNCH.md) | [Install, updates, where files go](docs/INSTALL.md) |
| [Set Strata up for a user (for agents)](docs/AI_SETUP.md) | [MCP server](docs/MCP_SERVER.md) · [Glossary](GLOSSARY.md) |

## Credits and license

The model is [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team,
compressed by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
UkisAI (Swift 1.5), agentionai (Gyro), Unsloth, trubisky and jeffpeng3 (heretic), huihui-ai, and
[DavidAU](https://huggingface.co/DavidAU) — whose Turbo-Brilliance re-quants,
[regular](https://huggingface.co/DavidAU/Qwen3.8-Flash-Next-Turbo-Brilliance-50x-Reasoning-Instruct-GSQ-RCO-GGUF)
and [abliterated](https://huggingface.co/DavidAU/Qwen3.8-Flash-Next-Abliterated-Uncensored-Turbo-Brilliance-50x-Reasoning-Instruct-GSQ-RCO-GGUF)
(built on [SC117](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)'s
abliterated GSQ-RCO transplant, which carries
[orcarouter](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF)'s abliterated
weights), are the models the reason dial rides. ISTA-DASLab also made the Hy4-Flash sets. Strata
uses parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). All credits and every
model's license: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits). Strata is open source under
the [MIT License](LICENSE).

## Contributing

Found a bug, or want to send a change or a benchmark? Read
[CONTRIBUTING.md](.github/CONTRIBUTING.md) first: it says what to include so others can check your
work, and every issue and pull request title leads with its area (`[Engine]`, `[GUI]`, `[TUI]`,
`[Benchmark]`, `[Docs]`, `[Other]`). Open test requests and wanted hardware:
[docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee funds development and
testing on more hardware. Strata is free and MIT-licensed; it is built and tested on whatever
hardware the maintainers can get. Using it and reporting what you find helps just as much.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

All supporters: [SUPPORTERS.md](SUPPORTERS.md) · [MIT license](LICENSE) ·
[Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com),
or reach the maintainers on [GitHub](https://github.com/Niko1221).

<a id="the-other-sizes"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>
