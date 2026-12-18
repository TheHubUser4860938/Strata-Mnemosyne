"""ukisai's Swift-Qwen4-35B-A3B GGUFs (owner ruling 2026-12-12: "offer them"): the eleven public quantizations of UkisAI's reasoning-efficient
fine-tune of Qwen4-35B-A3B, offered beside the qwen4 family's builds on the SAME engine (the shape q4_lite, component strata-q4-lite — nothing new engine-side).

Two Hugging Face repos, both pinned by revision (fetched 2026-12-12, tree API):
  ukisai/Swift-Qwen4-35B-A3B-GGUF          the nine standard quants (each: shard 1 the weights + shard 2 the bundled PLE / n-gram table) and mmproj-BF16.gguf;
  ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF  the three GSQ-RCO quants (shard 1 with the MTP layer blk.40 IN the file, a shared BF16 shard 2) and its own mmproj.

The PLE tables are byte-identical across the Qwen4-35B-A3B repos (the three engram oids 419b9385 / 93667399 / 537fac73 are qwen4_family.GGUF_PLE_SHARDS' own, and the GSQ repo's shared
shard 2, oid 7acac59c, is qwen4_family.GGUF_PLE_EXTRA's BF16 table = ISTA's ngram file), so a swapped table is fetched from qwen4_family's pins exactly as for the qwen4 family.

MTP: the GSQ-RCO repo's README states the MTP layer (0.49 GB) is embedded and loads with spec decoding, so those builds have the draft layer in their file (mtp_in_file).  The standard
repo's README says the MTP head is "preserved in the BF16 parent" and the repo holds no MTP/ folder and no claim that shard 1 carries blk.40 — not clearly in the file, so the standard
builds run WITHOUT the draft layer (no sidecar fetch, no in-file runtime; see the comment on GGUF_QUANTS' standard rows).

Download sources: the shipped list is data/swift-qwen4-sources.json (released: true, owner ruling 2026-12-12).  Pure data and small helpers; the fit rule is swift_qwen4_fit.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from strata_control import qwen4_family

FAMILY = "swift-qwen4-35b-a3b"
TAG = "swift-qwen4-35b-a3b-"                       # run config file: strata-swift-qwen4-35b-a3b-q4_k_xl.json
#: the run config's "arch": the SAME shape engine as the qwen4 family (component strata-q4-lite, strata_control/shape_engine.py); the arch is the same word so serve and Control tell the model by it
ARCH = qwen4_family.ARCH                           # "qwen4exp_q4_lite"
SHAPE = qwen4_family.SHAPE                         # "q4_lite"
TITLE = "Swift-Qwen4-35B-A3B"
BY = "ukisai (Swift fine-tune of Qwen4-35B-A3B)"
LICENSE_NOTE = "Apache 2.0 (the repo's LICENSE; a derivative of Qwen4-35B-A3B)"
DEFAULT_VISION = True                              # pictures are in the default download set (each repo's mmproj)
#: the builds, in the order the lists show them: the nine standard quants (the first is the default pick), then the three GSQ-RCO builds.  Never recommended by the rule (match the qwen4 GGUF behavior).
GGUF_BUILDS = ("Q4_K_XL", "IQ4_XS", "IQ3_XXS", "Q2_K_XL", "Q3_K_XL", "Q4_K_M", "Q5_K_XL", "Q6_K_XL", "Q8_K_XL", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
GSQ_BUILDS = ("GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
DEFAULT_BUILD = "Q4_K_XL"
ALL_BUILDS = GGUF_BUILDS
GGUF_BUILD = DEFAULT_BUILD

#: the two repos at their pinned revisions (fetched 2026-12-12; every file address is built from repo + revision + path, never `main`)
GGUF_REPO = "ukisai/Swift-Qwen4-35B-A3B-GGUF"
GGUF_REVISION = "6624417f9e53f5e33891e4b17a391799e92a0f61"
GSQ_REPO = "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF"
GSQ_REVISION = "e7d39139c8de44ba535ae9b10c56bfa34870f160"

#: the picture reader, per repo (each repo carries its own; the qwen4 family's single mmproj is not shared: these are the repos' own files)
MMPROJ = {
    "standard": ("mmproj-BF16.gguf", 902_822_016, "1cc9c43b7d4eaa61d72849cd96ea6c9d3728ddaf4b021ef5cb5a0afe010e013c"),
    "gsq": ("mmproj-Qwen4-35B-A3B-BF16.gguf", 902_822_048, "93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a"),
}

#: THE per-quant table, mirroring qwen4_family.GGUF_QUANTS' keys.  Sizes and sha256 (the HF LFS oids) are fetched 2026-12-12 from the two repos' tree APIs.  NOT measured: trunk_view,
#: pack, vram_min_gib, extra_gb and top1/kl.  trunk_view for the standard rows is the shard 1 size (the qwen4 family's UD rows cut 97.2-97.6 % of shard 1 for the 40-block view; not
#: measured on these files, so the estimate is the file itself, documented here rather than invented); for the GSQ rows it is shard 1 less the MTP span (486,792,192 B = ISTA's
#: shard1 - mtp_patch offset, the same tensor set) plus the 6,176 B header (ISTA's offset + 6176 = trunk_view pattern), which lands 64 B under ISTA's measured views (these files are
#: 64 B smaller).  vram_min_gib / extra_gb mirror the qwen4 family's row of the same quant (standard) or ISTA's (GSQ).  top1 / kl are None: the golden probe has not been run (nothing
#: is claimed).
GGUF_QUANTS = {
    "Q4_K_XL": {"title": "Q4_K_XL (Swift GGUF)", "source": "ukisai", "repo": GGUF_REPO, "revision": GGUF_REVISION, "ple": "IQ4_NL", "hint": "the default Swift pick", "top1": None, "kl": None,
                "vram_min_gib": 22.0, "extra_gb": 27.0, "trunk_view": 24_719_106_016, "pack": 800_000_000,
                "shard2_remote": "Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf",
                "shard2": ("Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf", 11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
                "shard1": ("Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf", 24_719_106_016, "c0b1a1570b8bb9bc44d91f6b7782e509ca9dedd73da0858c1530a78b507df712")},
    "IQ4_XS": {"title": "IQ4_XS (Swift GGUF)", "source": "ukisai", "repo": GGUF_REPO, "revision": GGUF_REVISION, "ple": "IQ4_NL", "hint": "faster, fits fully on a 24 GB card", "top1": None, "kl": None,
               "vram_min_gib": 20.0, "extra_gb": 23.0, "trunk_view": 20_516_282_336, "pack": 800_000_000,
               "shard2_remote": "IQ4_XS/Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf",
               "shard2": ("Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf", 11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
               "shard1": ("Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf", 20_516_282_336, "5789d454f5edafd01ad383212d223d30ed7c6859c1525f98f8c251adb45bb2b3")},
    "IQ3_XXS": {"title": "IQ3_XXS (Swift GGUF)", "source": "ukisai", "repo": GGUF_REPO, "revision": GGUF_REVISION, "ple": "IQ4_NL", "hint": "the smallest, for 12 to 16 GB cards", "top1": None, "kl": None,
                "vram_min_gib": 16.0, "extra_gb": 19.5, "trunk_view": 17_214_963_680, "pack": 800_000_000,
                "shard2_remote": "IQ3_XXS/Swift-Qwen4-35B-A3B-IQ3_XXS-00002-of-00002.gguf",
                "shard2": ("Swift-Qwen4-35B-A3B-IQ3_XXS-00002-of-00002.gguf", 11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
                "shard1": ("Swift-Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf", 17_214_963_680, "2cbb0c6a120f6e893e1e1f542cf1568068839faaae4f34928d56456e99e05740")},
    "Q2_K_XL": {"title": "Q2_K_XL (Swift GGUF)", "source": "ukisai", "repo": GGUF_REPO, "revision": GGUF_REVISION, "ple": "IQ4_NL", "hint": "the smallest 2-bit, for 12 to 16 GB cards", "top1": None, "kl": None,
                "vram_min_gib": 15.0, "extra_gb": 18.6, "trunk_view": 16_161_538_016, "pack": 800_000_000,
                "shard2_remote": "Q2_K_XL/Swift-Qwen4-35B-A3B-Q2_K_XL-00002-of-00002.gguf",
                "shard2": ("Swift-Qwen4-35B-A3B-Q2_K_XL-00002-of-00002.gguf", 11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
                "shard1": ("Swift-Qwen4-35B-A3B-Q2_K_XL-00001-of-00002.gguf", 16_161_538_016, "643956455b5084210e58643072411bae8c511d905be5c68b19beb6000b60ca9f")},
    "Q3_K_XL": {"title": "Q3_K_XL (Swift GGUF)", "source": "ukisai", "repo": GGUF_REPO, "revision": GGUF_REVISION, "ple": "IQ4_NL", "hint": "the small-middle size, the trunk fits a 16 GB card", "top1": None, "kl": None,
                "vram_min_gib": 18.0, "extra_gb": 21.7, "trunk_view": 19_360_743_392, "pack": 800_000_000,
                "shard2_remote": "Q3_K_XL/Swift-Qwen4-35B-A3B-Q3_K_XL-00002-of-00002.gguf",
                "shard2": ("Swift-Qwen4-35B-A3B-Q3_K_XL-00002-of-00002.gguf", 11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
                "shard1": ("Swift-Qwen4-35B-A3B-Q3_K_XL-00001-of-00002.gguf", 19_360_743_392, "b4a2853067e44bfda4148b6025c38e3cebbfe63da64825054d4414f8d092bcc5")},
    "Q4_K_M": {"title": "Q4_K_M (Swift GGUF)", "source": "ukisai", "repo": GGUF_REPO, "revision": GGUF_REVISION, "ple": "IQ4_NL", "hint": "the 4-bit middle of the range, the trunk fits a 24 GB card", "top1": None, "kl": None,
               "vram_min_gib": 22.0, "extra_gb": 25.9, "trunk_view": 23_664_328_672, "pack": 800_000_000,
               "shard2_remote": "Q4_K_M/Swift-Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf",
               "shard2": ("Swift-Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf", 11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
               "shard1": ("Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf", 23_664_328_672, "0ff258f1acaa79f95d713c1e2b9fdb20bbe8d149ec5928cb4d30a5882916961a")},
    "Q5_K_XL": {"title": "Q5_K_XL (Swift GGUF)", "source": "ukisai", "repo": GGUF_REPO, "revision": GGUF_REVISION, "ple": "Q5_1", "hint": "more quality than a 24 GB card holds, so part streams from RAM", "top1": None, "kl": None,
                "vram_min_gib": 26.0, "extra_gb": 30.0, "trunk_view": 27_838_636_512, "pack": 800_000_000,
                "shard2_remote": "Q5_K_XL/Swift-Qwen4-35B-A3B-Q5_K_XL-00002-of-00002.gguf",
                "shard2": ("Swift-Qwen4-35B-A3B-Q5_K_XL-00002-of-00002.gguf", 15_360_344_256, "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"),
                "shard1": ("Swift-Qwen4-35B-A3B-Q5_K_XL-00001-of-00002.gguf", 27_838_636_512, "11ca43e5dde00db9f9249f20ccf2215b2781161c6487a26d7352c0f9c01bd1f4")},
    "Q6_K_XL": {"title": "Q6_K_XL (Swift GGUF)", "source": "ukisai", "repo": GGUF_REPO, "revision": GGUF_REVISION, "ple": "Q8_0", "hint": "near-lossless, the highest quality below Q8", "top1": None, "kl": None,
                "vram_min_gib": 48.0, "extra_gb": 32.5, "trunk_view": 30_450_999_264, "pack": 800_000_000,
                "shard2_remote": "Q6_K_XL/Swift-Qwen4-35B-A3B-Q6_K_XL-00002-of-00002.gguf",
                "shard2": ("Swift-Qwen4-35B-A3B-Q6_K_XL-00002-of-00002.gguf", 21_760_487_616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
                "shard1": ("Swift-Qwen4-35B-A3B-Q6_K_XL-00001-of-00002.gguf", 30_450_999_264, "f9b59c41bfce41578a0b5b2fcce34d2f6cd4969afc10caabd5c78e6d92c21a30")},
    "Q8_K_XL": {"title": "Q8_K_XL (Swift GGUF)", "source": "ukisai", "repo": GGUF_REPO, "revision": GGUF_REVISION, "ple": "Q8_0", "hint": "the best of the range, for a card of 32 GB and more", "top1": None, "kl": None,
                "vram_min_gib": 38.0, "extra_gb": 42.3, "trunk_view": 40_530_169_824, "pack": 800_000_000,
                "shard2_remote": "Q8_K_XL/Swift-Qwen4-35B-A3B-Q8_K_XL-00002-of-00002.gguf",
                "shard2": ("Swift-Qwen4-35B-A3B-Q8_K_XL-00002-of-00002.gguf", 21_760_487_616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
                "shard1": ("Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf", 40_530_169_824, "675e133e7850524d1101b8dd97f560882558e2ca9a420222b350e17285845968")},
    # The GSQ-RCO builds (ukisai's own GSQ repo, 2026-12-12): the draft layer is blk.40 of shard 1 (the repo's README: "MTP layer 0.49 GB embedded, loads with spec decoding"), so
    # qwen4_family's in-file drafter tool builds it with nothing fetched; the PLE table is the shared Q8_0 shard qwen4_family pins (same bytes) plus the BF16 extra, whose bytes ARE
    # this repo's shard 2 (oid 7acac59c = qwen4_family.GGUF_PLE_EXTRA's BF16 = ISTA's ngram file).  run_env mirrors ISTA's per-quant STRATA_SPEC_COST decision (positive on IQ2_S and
    # IQ3_S, mixed on IQ3_XXS: ISTA's R9700 / RTX 5090 measurements on these same tensor types, not re-measured here).
    "GSQ-RCO-IQ2_S": {"title": "GSQ-RCO-IQ2_S (GSQ-RCO GGUF)", "source": "ukisai", "repo": GSQ_REPO, "revision": GSQ_REVISION, "hint": "ukisai's smallest, 2.75 bits per weight, with its own draft layer",
                      "top1": None, "kl": None, "vram_min_gib": 14.0, "extra_gb": 15.5, "trunk_view": 12_899_605_760, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 2.75,
                      "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20, "split_args": [], "backends": ("cuda", "hip"), "ple_extra": ("BF16",), "remote": "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", "run_env": {"STRATA_SPEC_COST": "1"},
                      # the oid below is the GSQ repo's own shard 1 as the tree API answered 2026-12-12 (ede972df...); the audit note's 9c7e754f... prefix is the root single-file
                      # Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S.gguf of the Swift-GGUF repo (the other file the note warns about), same size, different bytes
                      "shard1": ("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13_386_391_776, "ede972df797c4b04be5bda5da2061659e2cd2254f02fdad20a13bde3e605c351")},
    "GSQ-RCO-IQ3_XXS": {"title": "GSQ-RCO-IQ3_XXS (GSQ-RCO GGUF)", "source": "ukisai", "repo": GSQ_REPO, "revision": GSQ_REVISION, "hint": "ukisai's 3.25 bits per weight, with its own draft layer",
                        "top1": None, "kl": None, "vram_min_gib": 16.0, "extra_gb": 17.5, "trunk_view": 15_051_128_064, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 3.25,
                        "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20, "split_args": [], "backends": ("cuda", "hip"), "ple_extra": ("BF16",), "remote": "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                        "shard1": ("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15_537_914_080, "f16bc2bd2fec98d1b9157920e7d02cd7aa7aa5f6d7fa950d97e5a02ca3ec1a8c")},
    "GSQ-RCO-IQ3_S": {"title": "GSQ-RCO-IQ3_S (GSQ-RCO GGUF)", "source": "ukisai", "repo": GSQ_REPO, "revision": GSQ_REVISION, "hint": "ukisai's largest GSQ build, 3.50 bits per weight, with its own draft layer",
                      "top1": None, "kl": None, "vram_min_gib": 18.0, "extra_gb": 19.5, "trunk_view": 16_127_163_648, "pack": 1_800_000_000, "ple": "Q8_0", "bpw": 3.50,
                      "mtp_in_file": True, "mtp_bytes": 576 * 2 ** 20, "split_args": [], "backends": ("cuda", "hip"), "ple_extra": ("BF16",), "remote": "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", "run_env": {"STRATA_SPEC_COST": "1"},
                      "shard1": ("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16_613_949_664, "b1e11fac9c155611f1815ef5e7c1e5fc375a7864184326e544e711fa6b310de3")},
}
#: the standard builds: no draft layer (see the module docstring: the repo's README puts the MTP head in the BF16 parent and never claims it in the GGUF shards, and the repo has no
#: MTP/ folder), so no mtp key at all — setup must not fetch or build one for them.
STANDARD_BUILDS = tuple(b for b in GGUF_BUILDS if b not in GSQ_BUILDS)
GGUF_DEFAULT = "Q4_K_XL"
BUILD_ABOUT = {
    "Q4_K_XL": "ukisai's Swift Q4_K_XL GGUF of the model (community-supported): the default Swift pick, the best all-around 4-bit; prepared for the engine at install",
    "IQ4_XS": "ukisai's Swift IQ4_XS GGUF of the model (community-supported): faster, fits fully on a 24 GB card; prepared for the engine at install",
    "IQ3_XXS": "ukisai's Swift IQ3_XXS GGUF of the model (community-supported): the smallest, for 12 to 16 GB cards; prepared for the engine at install",
    "Q2_K_XL": "ukisai's Swift Q2_K_XL GGUF of the model (community-supported): the smallest 2-bit, for 12 to 16 GB cards; prepared for the engine at install",
    "Q3_K_XL": "ukisai's Swift Q3_K_XL GGUF of the model (community-supported): the small-middle size; prepared for the engine at install",
    "Q4_K_M": "ukisai's Swift Q4_K_M GGUF of the model (community-supported): the 4-bit middle of the range; prepared for the engine at install",
    "Q5_K_XL": "ukisai's Swift Q5_K_XL GGUF of the model (community-supported): more quality than a 24 GB card holds, so part streams from RAM; prepared for the engine at install",
    "Q6_K_XL": "ukisai's Swift Q6_K_XL GGUF of the model (community-supported): near-lossless, the highest quality below Q8; prepared for the engine at install",
    "Q8_K_XL": "ukisai's Swift Q8_K_XL GGUF of the model (community-supported): the best of the range, for a card of 32 GB and more; prepared for the engine at install",
    "GSQ-RCO-IQ2_S": "ukisai's GSQ-RCO IQ2_S GGUF of the model, 2.75 bits per weight (community-supported): the smallest, with its own draft layer; prepared for the engine at install",
    "GSQ-RCO-IQ3_XXS": "ukisai's GSQ-RCO IQ3_XXS GGUF of the model, 3.25 bits per weight (community-supported): with its own draft layer; prepared for the engine at install",
    "GSQ-RCO-IQ3_S": "ukisai's GSQ-RCO IQ3_S GGUF of the model, 3.50 bits per weight (community-supported): the largest GSQ build, with its own draft layer; prepared for the engine at install",
}

# ---- the helpers: the same shapes as qwen4_family's, over this family's table; the engine, KV, program and PLE-kind facts are qwen4_family's (the same engine) ----

#: the PLE tables a build reads, the kinds the fit rule walks (qwen4_family's: the tables are byte-identical across the repos)
GGUF_PLE_KINDS = qwen4_family.GGUF_PLE_KINDS
GGUF_PLE_DEFAULT = qwen4_family.GGUF_PLE_DEFAULT
GGUF_TRUNK_VIEW = qwen4_family.GGUF_TRUNK_VIEW                  # "trunk40.gguf" for the default build, trunk40-<build>.gguf for the others (gguf_trunk_view)
GGUF_MTP_RT = qwen4_family.GGUF_MTP_RT                          # not used by the standard builds (no drafter); the GSQ builds' in-file runtime name is GGUF_MTP_RT_FILE
GGUF_MTP_RT_FILE = qwen4_family.GGUF_MTP_RT_FILE                # "mtp-rt-blk40": blk.40 of shard 1, packed by qwen4_family.GGUF_MTP_FILE_TOOL
GGUF_MTP_FILE_TOOL = qwen4_family.GGUF_MTP_FILE_TOOL            # tools/qwen4_mtp_rt.py --experts native
GGUF_SPLIT_TOOL = qwen4_family.GGUF_SPLIT_TOOL
GGUF_PROFILE_FILE = qwen4_family.GGUF_PROFILE_FILE
GGUF_RUN_ARGS = qwen4_family.GGUF_RUN_ARGS
DEFAULT_VISION = True


def _quant(build) -> str:
    """An unknown or empty build is the default build (the old single name)."""
    return build if build in GGUF_QUANTS else GGUF_DEFAULT


def model_key(build: str) -> str:
    """"Q4_K_XL" -> the run config's model_name: swift-qwen4-35b-a3b-q4_k_xl."""
    if build not in GGUF_BUILDS:
        raise KeyError(build)
    return TAG + build.lower()


def build_of_model_name(model_name: str | None) -> str | None:
    """"swift-qwen4-35b-a3b-q4_k_xl" -> "Q4_K_XL", None for anything else."""
    low = str(model_name or "").lower()
    for b in GGUF_BUILDS:
        if low == TAG + b.lower():
            return b
    return None


def gguf_repo(build=None) -> str:
    return GGUF_QUANTS[_quant(build)]["repo"]


def gguf_revision(build=None) -> str:
    return GGUF_QUANTS[_quant(build)]["revision"]


def gguf_vendor(build=None) -> str:
    return GGUF_QUANTS[_quant(build)].get("source") or "ukisai"


def gguf_bundled_ple(build=None) -> str:
    return GGUF_QUANTS[_quant(build)].get("ple") or GGUF_PLE_DEFAULT


def gguf_ple_kind(build=None, ple=None) -> str:
    w = str(ple or "").strip().upper()
    return w if w in GGUF_PLE_KINDS else gguf_bundled_ple(build)


def gguf_ple_bytes(build=None, ple=None):
    n = qwen4_family.GGUF_PLE[gguf_ple_kind(build, ple)]["file"][1]
    return int(n) if n else None


def gguf_mmproj(build=None) -> tuple:
    """(local name, bytes, sha256) of this build's picture reader: the standard builds' is the Swift repo's root file, the GSQ builds' the GSQ repo's own (each repo's file; same size to
    32 bytes, different oids)."""
    return MMPROJ["gsq" if _quant(build) in GSQ_BUILDS else "standard"]


def gguf_files(build=None, ple=None) -> dict:
    """role -> (local name, bytes, sha256), the same shape as qwen4_family.gguf_files: shard 1 the weights, shard 2 the table the quant ships with (its own file for the standard
    builds, the shared Q8_0 shard for the GSQ builds) or the engram file a swap chose, mmproj this build's picture reader."""
    q = _quant(build)
    kind = gguf_ple_kind(q, ple)
    shard2 = (GGUF_QUANTS[q]["shard2"] if kind == gguf_bundled_ple(q) and "shard2" in GGUF_QUANTS[q]
              else qwen4_family.GGUF_PLE_SHARDS[kind][:3] if kind == gguf_bundled_ple(q)
              else qwen4_family.GGUF_PLE[kind]["file"])
    return {"shard1": GGUF_QUANTS[q]["shard1"], "shard2": shard2, "mmproj": gguf_mmproj(q)}


def gguf_shard2_remote(build=None, ple=None) -> str:
    """The path of the chosen table inside its repo: a swap is qwen4_family's engram file (byte-identical, Unsloth's repo); a standard build's own table sits in its own folder; a GSQ
    build's Q8_0 table is the shared shard qwen4_family pins (its folder in the GSQ repo holds only shard 1)."""
    q = _quant(build)
    kind = gguf_ple_kind(q, ple)
    if kind != gguf_bundled_ple(q):
        return qwen4_family.GGUF_PLE[kind]["remote"]
    if q in GSQ_BUILDS:
        return qwen4_family.GGUF_PLE_SHARDS[kind][3]
    return GGUF_QUANTS[q].get("shard2_remote") or q + "/" + gguf_files(q, kind)["shard2"][0]


def gguf_remote(build=None, ple=None) -> dict:
    q = _quant(build)
    kind = gguf_ple_kind(q, ple)
    return {"shard1": GGUF_QUANTS[q].get("remote") or q + "/" + GGUF_QUANTS[q]["shard1"][0],
            "shard2": gguf_shard2_remote(q, kind),
            "mmproj": gguf_mmproj(q)[0]}


def gguf_source(build=None, role="shard1", ple=None) -> tuple:
    """(repo, revision) a file is fetched from: shard 1 and the picture reader from the build's own repo; a standard build's own shard 2 from its own repo too; a swapped table from
    qwen4_family's repo (the engram/ folder lives there); a GSQ build's Q8_0 table is the SHARED shard, which lives in qwen4_family's repo (its GSQ repo folder holds only shard 1)."""
    q = _quant(build)
    if role == "shard2":
        if gguf_ple_kind(q, ple) != gguf_bundled_ple(q) or q in GSQ_BUILDS:
            return qwen4_family.GGUF_REPO, qwen4_family.GGUF_REVISION
    return GGUF_QUANTS[q]["repo"], GGUF_QUANTS[q]["revision"]


def gguf_url(role: str, build=None, ple=None) -> str:
    remote = gguf_remote(build, ple).get(role, gguf_files(build, ple)[role][0])
    repo, rev = gguf_source(build, role, ple)
    return f"https://huggingface.co/{repo}/resolve/{rev or 'main'}/{remote}"


def gguf_mtp_in_file(build=None) -> bool:
    return bool(GGUF_QUANTS[_quant(build)].get("mtp_in_file"))


def gguf_mtp_rt_name(build=None) -> str:
    """The draft layer's runtime folder: `mtp-rt-blk40` for the GSQ builds (blk.40 of shard 1); the standard builds have no drafter (None: setup skips the whole layer for them)."""
    return GGUF_MTP_RT_FILE if gguf_mtp_in_file(build) else None


def gguf_split_args(build=None) -> list[str]:
    return [str(a) for a in (GGUF_QUANTS[_quant(build)].get("split_args") or [])]


def gguf_run_env(build=None) -> dict:
    """The run config's "env" entries setup writes for this build ({} for the standard builds and GSQ-RCO-IQ3_XXS): STRATA_SPEC_COST=1 on the IQ2_S and IQ3_S rows, mirroring ISTA's
    R9700 / RTX 5090 measurements on these same tensor types."""
    return {str(k): str(v) for k, v in (GGUF_QUANTS[_quant(build)].get("run_env") or {}).items()}


def gguf_ple_files_of(build=None) -> list:
    """Every PLE table file the engine reads for this build, the pinned one first: [(name, bytes, sha256)] (the row's "ple" shard, then its "ple_extra" tables)."""
    q = _quant(build)
    out = [qwen4_family.GGUF_PLE_SHARDS[gguf_ple_kind(q)][:3]]
    out += [qwen4_family.GGUF_PLE_EXTRA[k][:3] for k in GGUF_QUANTS[q].get("ple_extra") or ()]
    return out


def gguf_pack_name(build=None) -> str:
    return "pack-" + _quant(build)


def gguf_trunk_view(build=None) -> str:
    """The prepared trunk view's file name: `trunk40.gguf` for the default build, `trunk40-<build>.gguf` for the others (the same rule as qwen4_family's)."""
    q = _quant(build)
    return GGUF_TRUNK_VIEW if q == GGUF_DEFAULT else GGUF_TRUNK_VIEW.replace(".gguf", "-" + q + ".gguf")


def gguf_title(build=None) -> str:
    return GGUF_QUANTS[_quant(build)]["title"]


def gguf_about(build=None) -> str:
    q = _quant(build)
    if q in GSQ_BUILDS:
        return f"ukisai's {q} GGUF of the model, community-supported, with the draft layer that is in the file; prepared for the engine at install, which takes a few minutes"
    return f"ukisai's {q} GGUF of the model, community-supported; prepared for the engine at install, which takes a few minutes"


def build_of_gguf_file(path) -> str | None:
    """"Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf" (or the trunk view) -> "IQ4_XS"; shard 2, the picture reader and the engram files name no quant; None for anything else."""
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
    for b in GGUF_BUILDS:
        if name == GGUF_QUANTS[b]["shard1"][0] or name == gguf_trunk_view(b):
            return b
    return None


def gguf_files_of(vision: bool = DEFAULT_VISION, build=None, ple=None) -> list:
    """The file names of a build, in download order: shard 1, the PLE table, the picture reader (the standard builds have no drafter file; the GSQ builds' is in shard 1)."""
    files = gguf_files(build, ple)
    return [files[r][0] for r in (["shard1", "shard2"] + (["mmproj"] if vision else []))]


def gsq_hidden(build, backend=None, components=None) -> str | None:
    """Why a GSQ-RCO build is not offered here, one plain sentence, or None when it is (and for every standard build: never hidden).  The same rule as qwen4_family.gsq_hidden over
    this family's backends: the engine holds the IQ2/IQ3 types on NVIDIA and AMD only, and needs ENGINE_FEATURE_MIN["gsq_rco"] (qwen4_family's table)."""
    if build not in GSQ_BUILDS:
        return None
    be = str(backend or "cuda").lower()
    if be not in GGUF_QUANTS[build].get("backends", (be,)):
        return f"{GGUF_QUANTS[build]['title']} is not offered on {qwen4_family._BACKEND_WORDS.get(be, be)}: its engine has no kernels for these files' expert types"
    if qwen4_family.app_too_old("gsq_rco"):
        return f"GSQ-RCO builds need Strata app {qwen4_family.APP_FEATURE_MIN['gsq_rco']} or newer"
    try:
        version = qwen4_family.installed_engine_version(components)
        from strata_control import engine_component as ec
        if version and ec._version_key(version) < ec._version_key(qwen4_family.ENGINE_FEATURE_MIN["gsq_rco"]):
            return f"{GGUF_QUANTS[build]['title']} needs engine {qwen4_family.ENGINE_FEATURE_MIN['gsq_rco']} or newer (this PC has {version}); update the engine to use it"
    except Exception:                                        # noqa: BLE001 - not judged: offered
        pass
    return None


#: the quants a Mac offers only with an engine that has the metal_q5_q8 fixes (qwen4_family.METAL_NEW_ENGINE_QUANTS' counterparts: the same tensor sizes, the same faults of the
#: released Metal engine); METAL_STREAM_FREE_GB is qwen4_family's (the RAM a Mac keeps beyond the quant's own files)
METAL_NEW_ENGINE_QUANTS = ("Q5_K_XL", "Q6_K_XL", "Q8_K_XL")
METAL_STREAM_FREE_GB = qwen4_family.METAL_STREAM_FREE_GB


def metal_hidden(build, backend, ram_gb, components=None) -> bool:
    """Is this quant hidden on this Mac (qwen4_family.metal_ud_hidden's rule over this family's files: the released Metal engine's streaming path is broken, so a quant that does
    not fit the RAM resident is not offered)?"""
    if str(backend or "").lower() != "metal" or not ram_gb or qwen4_family.engine_has("metal_q5_q8", components):
        return False
    row = GGUF_QUANTS[build]
    files_gb = (row["shard1"][1] + qwen4_family.GGUF_PLE[row.get("ple") or GGUF_PLE_DEFAULT]["file"][1]) / 1e9
    return float(ram_gb) < files_gb + METAL_STREAM_FREE_GB


def offered_builds(backend=None, components=None, ram_gb=None) -> tuple:
    """The builds this backend can run, in the order the lists show them (the standard builds everywhere; the GSQ builds where gsq_hidden says none; the Mac's released-engine
    gates mirror the qwen4 family's: Q5 / Q6 / Q8 need metal_q5_q8, and a quant that would stream on a small-RAM Mac is not offered)."""
    be = str(backend or "").lower()
    out = []
    for b in GGUF_BUILDS:
        if gsq_hidden(b, be, components):
            continue
        if be == "metal" and not qwen4_family.engine_has("metal_q5_q8", components) and (b in METAL_NEW_ENGINE_QUANTS or metal_hidden(b, be, ram_gb, components)):
            continue
        out.append(b)
    return tuple(out)


def default_build_for(backend=None, components=None) -> str:
    offered = offered_builds(backend, components)
    return GGUF_DEFAULT if GGUF_DEFAULT in offered else offered[0]


# ---- the download sources (data/swift-qwen4-sources.json; released: true, owner ruling 2026-12-12) ----

SOURCES_FILE = Path(__file__).resolve().parents[1] / "data" / "swift-qwen4-sources.json"
SOURCE_ENV = "STRATA_SWIFT_QWEN4_SOURCE"
SHOW_ENV = "STRATA_SWIFT_QWEN4_SHOW"


def sources(env: dict | None = None, cfg: dict | None = None, shipped: Path | None = None) -> list:
    """The download sources in the order they are tried (the same shape as qwen4_family.sources): the config's "swift_qwen4_source", the environment's STRATA_SWIFT_QWEN4_SOURCE, then
    the shipped list when `released` is true."""
    env = os.environ if env is None else env
    out: list = []
    out += qwen4_family._normalise((cfg or {}).get("swift_qwen4_source"))
    if env.get(SOURCE_ENV):
        out += qwen4_family._normalise(env[SOURCE_ENV])
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("released") is True:
            out += qwen4_family._normalise(data.get("sources"))
    except (OSError, ValueError):
        pass
    return out


def released(shipped: Path | None = None) -> bool:
    """Is this family released: the one word `released` in data/swift-qwen4-sources.json."""
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("released") is True
    except (OSError, ValueError):
        return False


def shown(env: dict | None = None) -> bool:
    """STRATA_SWIFT_QWEN4_SHOW=1: list the family without a source or a file."""
    return (os.environ if env is None else env).get(SHOW_ENV) == "1"


def local_files(folder: str | os.PathLike) -> dict:
    """The family's shard 1 files already in `folder` (by name, at their pinned size): the model is offered even with no source."""
    found: dict = {}
    base = Path(folder)
    for b in GGUF_BUILDS:
        name, size, _sha = GGUF_QUANTS[b]["shard1"]
        p = base / name
        try:
            if p.is_file() and p.stat().st_size == size:
                found[name] = p
        except OSError:
            continue
    return found


def offered(folder: str | os.PathLike | None = None, env: dict | None = None, cfg: dict | None = None) -> bool:
    """Is the family in the model lists: released, a source set by hand, STRATA_SWIFT_QWEN4_SHOW=1, or a model file already in `folder`."""
    if released() or sources(env, cfg) or shown(env):
        return True
    return bool(folder is not None and local_files(folder))
