"""ukisai's Swift-Qwen4-35B-A3B GGUFs (the two repos of 2026-12-12, owner ruling: offer them): the twelve rows of swift_qwen4_family.GGUF_QUANTS, where their files come from
(and where they do NOT — the swapped engram tables and the GSQ builds' Q8_0 shard are qwen4_family's files, byte-identical), the release switch, the backend gates, and the install
flow the qwen4 family's GGUF builds run (the same engine, the same preparation tools).

    python -m unittest tools.test_swift_qwen4
"""
from __future__ import annotations

import argparse
import re
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
from strata_control import qwen4_family, swift_qwen4_family as SF  # noqa: E402

STD = ("Q4_K_XL", "IQ4_XS", "IQ3_XXS", "Q2_K_XL", "Q3_K_XL", "Q4_K_M", "Q5_K_XL", "Q6_K_XL", "Q8_K_XL")
GSQ = ("GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
HEX64, HEX40 = re.compile(r"^[0-9a-f]{64}$"), re.compile(r"^[0-9a-f]{40}$")
BLOB = b"STRATA\x00\x01" + b"q4" * 40


def engine(version):
    """installed_engine_version pinned (None = no engine installed)."""
    return mock.patch.object(qwen4_family, "installed_engine_version", lambda components=None: version)


def ns(**kw):
    base = dict(thinking=None, effort=None, ple=None, loop=None, mtp=None, vision=None, gguf_dir=None, models_dir=None, model=None, context=None, yes=True, no_start=True,
                vision_tokens=None)
    base.update(kw)
    return argparse.Namespace(**base)


class Rows(unittest.TestCase):
    def test_the_builds_and_the_repos(self):
        self.assertEqual(SF.GGUF_BUILDS, STD + GSQ)
        self.assertEqual(SF.GSQ_BUILDS, GSQ)
        self.assertEqual(SF.ALL_BUILDS, SF.GGUF_BUILDS)
        self.assertEqual(SF.GGUF_BUILD, "Q4_K_XL")
        self.assertEqual((SF.FAMILY, SF.TAG, SF.TITLE, SF.BY, SF.ARCH),
                         ("swift-qwen4-35b-a3b", "swift-qwen4-35b-a3b-", "Swift-Qwen4-35B-A3B", "ukisai (Swift fine-tune of Qwen4-35B-A3B)", "qwen4exp_q4_lite"))
        self.assertEqual(SF.ARCH, qwen4_family.ARCH)                       # the same engine, the same arch word
        self.assertEqual((SF.GGUF_REPO, SF.GGUF_REVISION), ("ukisai/Swift-Qwen4-35B-A3B-GGUF", "6624417f9e53f5e33891e4b17a391799e92a0f61"))
        self.assertEqual((SF.GSQ_REPO, SF.GSQ_REVISION), ("ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF", "e7d39139c8de44ba535ae9b10c56bfa34870f160"))
        for b in SF.GGUF_BUILDS:
            self.assertRegex(SF.gguf_revision(b), HEX40)                   # every quant is pinned to a commit, never to `main`

    def test_every_row_is_pinned(self):
        # the oids below are the HF LFS oids of the two repos at their pinned revisions (tree API, fetched 2026-12-12; the 16-hex prefixes of the audit's PLAN.md)
        pins = {
            "Q4_K_XL": ("Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf", 24_719_106_016, "c0b1a1570b8bb9bc44d91f6b7782e509ca9dedd73da0858c1530a78b507df712"),
            "IQ4_XS": ("Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf", 20_516_282_336, "5789d454f5edafd01ad383212d223d30ed7c6859c1525f98f8c251adb45bb2b3"),
            "IQ3_XXS": ("Swift-Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf", 17_214_963_680, "2cbb0c6a120f6e893e1e1f542cf1568068839faaae4f34928d56456e99e05740"),
            "Q2_K_XL": ("Swift-Qwen4-35B-A3B-Q2_K_XL-00001-of-00002.gguf", 16_161_538_016, "643956455b5084210e58643072411bae8c511d905be5c68b19beb6000b60ca9f"),
            "Q3_K_XL": ("Swift-Qwen4-35B-A3B-Q3_K_XL-00001-of-00002.gguf", 19_360_743_392, "b4a2853067e44bfda4148b6025c38e3cebbfe63da64825054d4414f8d092bcc5"),
            "Q4_K_M": ("Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf", 23_664_328_672, "0ff258f1acaa79f95d713c1e2b9fdb20bbe8d149ec5928cb4d30a5882916961a"),
            "Q5_K_XL": ("Swift-Qwen4-35B-A3B-Q5_K_XL-00001-of-00002.gguf", 27_838_636_512, "11ca43e5dde00db9f9249f20ccf2215b2781161c6487a26d7352c0f9c01bd1f4"),
            "Q6_K_XL": ("Swift-Qwen4-35B-A3B-Q6_K_XL-00001-of-00002.gguf", 30_450_999_264, "f9b59c41bfce41578a0b5b2fcce34d2f6cd4969afc10caabd5c78e6d92c21a30"),
            "Q8_K_XL": ("Swift-Qwen4-35B-A3B-Q8_K_XL-00001-of-00002.gguf", 40_530_169_824, "675e133e7850524d1101b8dd97f560882558e2ca9a420222b350e17285845968"),
            "GSQ-RCO-IQ2_S": ("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13_386_391_776, "ede972df797c4b04be5bda5da2061659e2cd2254f02fdad20a13bde3e605c351"),
            "GSQ-RCO-IQ3_XXS": ("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15_537_914_080, "f16bc2bd2fec98d1b9157920e7d02cd7aa7aa5f6d7fa950d97e5a02ca3ec1a8c"),
            "GSQ-RCO-IQ3_S": ("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16_613_949_664, "b1e11fac9c155611f1815ef5e7c1e5fc375a7864184326e544e711fa6b310de3"),
        }
        for b, pin in pins.items():
            self.assertEqual(SF.GGUF_QUANTS[b]["shard1"], pin, b)
            self.assertRegex(pin[2], HEX64)
            self.assertIsNone(SF.GGUF_QUANTS[b]["top1"])                   # nothing measured on these files: no quality claim
            self.assertIsNone(SF.GGUF_QUANTS[b]["kl"])
        for b in GSQ:
            self.assertEqual(SF.GGUF_QUANTS[b]["repo"], SF.GSQ_REPO)
            self.assertEqual(SF.GGUF_QUANTS[b]["mtp_in_file"], True)       # the repo's README: the MTP layer is embedded
            self.assertEqual(SF.GGUF_QUANTS[b]["mtp_bytes"], 576 * 2 ** 20)
            self.assertEqual(SF.GGUF_QUANTS[b]["backends"], ("cuda", "hip"))
            self.assertEqual(SF.GGUF_QUANTS[b]["ple_extra"], ("BF16",))
            self.assertEqual(SF.GGUF_QUANTS[b]["split_args"], [])
        for b in STD:
            self.assertEqual(SF.GGUF_QUANTS[b]["repo"], SF.GGUF_REPO)
            self.assertNotIn("mtp_in_file", SF.GGUF_QUANTS[b])             # the repo's README puts the MTP head in the BF16 parent and names no MTP file: the builds run without a draft layer

    def test_the_tables_are_the_ones_already_pinned(self):
        # every standard quant's shard 2 is one of the three engram tables qwen4_family pins (same oids: the cross-repo identity, fetched 2026-12-12)
        shards = {k: v[:3] for k, v in qwen4_family.GGUF_PLE_SHARDS.items()}
        for b in STD:
            kind = SF.GGUF_QUANTS[b]["ple"]
            self.assertEqual(SF.gguf_files(b)["shard2"][1:], shards[kind][1:], b)
            self.assertEqual(SF.gguf_files(b)["shard2"][0], SF.GGUF_QUANTS[b]["shard1"][0].replace("-00001-", "-00002-"), b)   # its own folder's copy, its own name
        for b in GSQ:
            self.assertEqual(SF.gguf_files(b)["shard2"], qwen4_family.GGUF_PLE_SHARDS["Q8_0"][:3], b)   # the shared Q8_0 shard, as ISTA's rows do
            self.assertEqual(qwen4_family.GGUF_PLE_EXTRA["BF16"][1], 40_960_917_696)
            self.assertRegex(qwen4_family.GGUF_PLE_EXTRA["BF16"][2], HEX64)

    def test_the_picture_readers_are_each_repos_own(self):
        self.assertEqual(SF.gguf_mmproj("Q4_K_XL"), ("mmproj-BF16.gguf", 902_822_016, "1cc9c43b7d4eaa61d72849cd96ea6c9d3728ddaf4b021ef5cb5a0afe010e013c"))
        self.assertEqual(SF.gguf_mmproj("GSQ-RCO-IQ3_S"), ("mmproj-Qwen4-35B-A3B-BF16.gguf", 902_822_048, "93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a"))
        for b in SF.GGUF_BUILDS:
            self.assertEqual(SF.gguf_files(b)["mmproj"], SF.gguf_mmproj(b))

    def test_names_do_not_collide_and_round_trip(self):
        names = [SF.gguf_trunk_view(b) for b in SF.GGUF_BUILDS]
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(SF.gguf_trunk_view("Q4_K_XL"), "trunk40.gguf")
        self.assertEqual(SF.gguf_trunk_view("GSQ-RCO-IQ2_S"), "trunk40-GSQ-RCO-IQ2_S.gguf")
        for b in SF.GGUF_BUILDS:
            self.assertEqual(SF.gguf_pack_name(b), "pack-" + b)
            self.assertEqual(SF.build_of_gguf_file("/x/" + SF.GGUF_QUANTS[b]["shard1"][0]), b)
            self.assertEqual(SF.build_of_gguf_file("C:\\models\\" + SF.gguf_trunk_view(b)), b)
            self.assertEqual(SF.model_key(b), SF.TAG + b.lower())
            self.assertEqual(SF.build_of_model_name(SF.model_key(b)), b)
        self.assertIsNone(SF.build_of_gguf_file("/x/mmproj-BF16.gguf"))
        # the shard 1 names never collide with the qwen4 family's (the trunk views live in each family's own folder, so a shared view name is fine there)
        self.assertFalse({SF.GGUF_QUANTS[b]["shard1"][0] for b in SF.GGUF_BUILDS} & {qwen4_family.GGUF_QUANTS[g]["shard1"][0] for g in qwen4_family.GGUF_BUILDS})
        self.assertEqual(SF.build_of_gguf_file("/x/" + qwen4_family.GGUF_QUANTS["UD-Q4_K_XL"]["shard1"][0]), None)

    def test_the_urls_point_at_the_right_repo_and_commit(self):
        for b in STD:
            u = SF.gguf_url("shard1", b)
            self.assertTrue(u.startswith(f"https://huggingface.co/{SF.GGUF_REPO}/resolve/{SF.GGUF_REVISION}/"), u)
            self.assertIn("/" + b + "/", u)
            u2 = SF.gguf_url("shard2", b)
            self.assertTrue(u2.startswith(f"https://huggingface.co/{SF.GGUF_REPO}/resolve/{SF.GGUF_REVISION}/"), u2)   # the bundled table: its own folder
            self.assertTrue(SF.gguf_url("mmproj", b).startswith(f"https://huggingface.co/{SF.GGUF_REPO}/resolve/{SF.GGUF_REVISION}/mmproj-BF16.gguf"))
        for b in GSQ:
            self.assertTrue(SF.gguf_url("shard1", b).startswith(f"https://huggingface.co/{SF.GSQ_REPO}/resolve/{SF.GSQ_REVISION}/Swift-Qwen4-35B-A3B-GSQ-RCO-"), b)
            self.assertTrue(SF.gguf_url("mmproj", b).startswith(f"https://huggingface.co/{SF.GSQ_REPO}/resolve/{SF.GSQ_REVISION}/mmproj-Qwen4-35B-A3B-BF16.gguf"), b)
        self.assertEqual(SF.gguf_url("shard2", "GSQ-RCO-IQ2_S"),                                    # the shared Q8_0 shard: qwen4 family's repo (the GSQ repo's folder holds shard 1 only)
                         f"https://huggingface.co/{qwen4_family.GGUF_REPO}/resolve/{qwen4_family.GGUF_REVISION}/{qwen4_family.GGUF_PLE_SHARDS['Q8_0'][3]}")
        self.assertEqual(SF.gguf_url("shard2", "Q4_K_XL", "bf16"),                                 # a swapped table: qwen4 family's engram folder (the same bytes)
                         f"https://huggingface.co/{qwen4_family.GGUF_REPO}/resolve/{qwen4_family.GGUF_REVISION}/engram/Qwen4-35B-A3B-engram-BF16.gguf_file")

    def test_build_about_and_run_env(self):
        for b in SF.GGUF_BUILDS:
            about = SF.gguf_about(b)
            self.assertIn("ukisai", about)
            self.assertIn("community-supported", about)
            self.assertIn(b, about)
        self.assertEqual(SF.gguf_run_env("GSQ-RCO-IQ2_S"), {"STRATA_SPEC_COST": "1"})               # mirrored from ISTA's R9700 / 5090 measurements on these tensor types
        self.assertEqual(SF.gguf_run_env("GSQ-RCO-IQ3_S"), {"STRATA_SPEC_COST": "1"})
        self.assertEqual(SF.gguf_run_env("GSQ-RCO-IQ3_XXS"), {})                                    # ISTA measured mixed on IQ3_XXS: nothing
        self.assertEqual(SF.gguf_run_env("Q4_K_XL"), {})


class Offering(unittest.TestCase):
    def test_cuda_and_hip_offer_everything_on_a_new_or_missing_engine(self):
        for version in (None, "0.1.76", "0.2.0"):
            with engine(version):
                for be in ("cuda", "hip", None):
                    self.assertEqual(SF.offered_builds(be), SF.GGUF_BUILDS, (version, be))
                    self.assertIsNone(SF.gsq_hidden("GSQ-RCO-IQ2_S", be))

    def test_the_older_engines_hide_the_gsq_builds(self):
        for version in ("0.1.74", "0.1.75", "0.1.75.2"):
            with engine(version):
                for be in ("cuda", "hip"):
                    self.assertEqual(SF.offered_builds(be), STD, (version, be))
                    self.assertIn("needs engine 0.1.76", SF.gsq_hidden("GSQ-RCO-IQ3_XXS", be))

    def test_mac_and_intel_arc_never_offer_the_gsq_builds_and_the_metal_gates_mirror_qwen4(self):
        with engine("0.1.74"):
            self.assertEqual(SF.offered_builds("sycl"), STD)
            self.assertIn("not offered on a Mac", SF.gsq_hidden("GSQ-RCO-IQ2_S", "metal"))
            self.assertIn("not offered on an Intel Arc card", SF.gsq_hidden("GSQ-RCO-IQ3_XXS", "sycl"))
            self.assertEqual(SF.offered_builds("metal", ram_gb=64.0), tuple(b for b in STD if b not in SF.METAL_NEW_ENGINE_QUANTS))
        with engine("0.1.74.1"):
            self.assertEqual(SF.offered_builds("metal", ram_gb=64.0), STD)

    def test_the_app_gate(self):
        with engine(None), mock.patch.dict(os.environ, {"STRATA_APP_VERSION": "0.2.28"}):
            self.assertIn("0.2.29", SF.gsq_hidden("GSQ-RCO-IQ2_S", "cuda"))
        with engine(None), mock.patch.dict(os.environ, {"STRATA_APP_VERSION": "0.2.29"}):
            self.assertIsNone(SF.gsq_hidden("GSQ-RCO-IQ2_S", "cuda"))

    def test_the_release_switch_and_the_sources(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "swift-qwen4-sources.json"
            f.write_text(json.dumps({"released": True, "sources": [{"kind": "http", "base": "https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/6624417f9e53f5e33891e4b17a391799e92a0f61"}]}), encoding="utf-8")
            self.assertTrue(SF.released(f))
            self.assertEqual([s["base"] for s in SF.sources(shipped=f)], ["https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/6624417f9e53f5e33891e4b17a391799e92a0f61"])
            f.write_text(json.dumps({"released": False}), encoding="utf-8")
            self.assertFalse(SF.released(f))
            self.assertFalse(SF.sources(env={}, cfg={}, shipped=f))
        # what ships: released (owner ruling 2026-12-12), the two repos at their pinned commits
        self.assertTrue(SF.released())
        bases = [s["base"] for s in SF.sources()]
        self.assertIn(f"https://huggingface.co/{SF.GGUF_REPO}/resolve/{SF.GGUF_REVISION}", bases)
        self.assertIn(f"https://huggingface.co/{SF.GSQ_REPO}/resolve/{SF.GSQ_REVISION}", bases)
        self.assertEqual(SF.SHOW_ENV, "STRATA_SWIFT_QWEN4_SHOW")
        self.assertEqual(SF.SOURCE_ENV, "STRATA_SWIFT_QWEN4_SOURCE")


class Wiring(unittest.TestCase):
    def test_the_family_table_and_the_display_names(self):
        fam = setup.SWIFT_FAMILIES["swift-qwen4-35b-a3b"]
        self.assertEqual((fam["tag"], fam["arch"], fam["qwen4"]), ("swift-qwen4-35b-a3b-", "qwen4exp_q4_lite", True))
        self.assertEqual(list(fam["models"]), list(SF.GGUF_BUILDS))
        self.assertTrue(all(isinstance(d["ram_gb"], int) and d["ram_gb"] > 0 for d in fam["models"].values()))
        from strata_control import custom_models
        self.assertEqual(custom_models.FAMILY_TAGS["swift-qwen4-35b-a3b"], "swift-qwen4-35b-a3b-")
        self.assertEqual(custom_models.DISPLAY_FAMILY["swift-qwen4-35b-a3b"], "Swift-Qwen4-35B-A3B")
        from strata_cli.launch import adopt
        self.assertIn("swift-qwen4-35b-a3b", adopt.FAMILIES)

    def test_the_cli_takes_the_family(self):
        r = subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--family", "swift-qwen4-35b-a3b", "--help"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0)
        self.assertIn("swift-qwen4-35b-a3b", r.stdout)
        bad = subprocess.run([sys.executable, str(HERE.parent / "setup.py"), "--family", "swift-qwen4-35b-a3b", "--model", "NOPE", "--yes", "--no-start"],
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("argument --model", bad.stderr)


class Install(unittest.TestCase):
    """The install flow, as test_setup_qwen4 runs it: the downloads and the tools are faked, the files are a few bytes."""

    def run_install(self, *, model="Q4_K_XL", tools=("split",), vram_gb=24.0, ram=64, **kw):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_root = root / "src"
            (fake_root / "tools").mkdir(parents=True)
            if "split" in tools:
                (fake_root / qwen4_family.GGUF_SPLIT_TOOL).write_text("# fake", encoding="utf-8")
            if "mtp" in tools:
                (fake_root / "tools" / "qwen4_mtp_rt.py").write_text("# fake", encoding="utf-8")
            gpu = {"index": 0, "name": "Test card", "vram_gb": vram_gb, "count": 1, "arch": "86"}
            a = ns(model=model, context=65536, models_dir=str(root / "models"), kv=None, resident_budget_gib=None, low_ram=None, backend=None, gpu=None,
                   host=None, api_key=None, browser=None, **kw)
            eng = root / "engine"
            eng.mkdir()
            (eng / setup.VEXE).write_bytes(b"vision")
            downloaded, ran, says = [], [], []
            ple = kw.pop("ple", SF.gguf_bundled_ple(model).lower())

            def fake_download(url, dst, what=None, **x):
                downloaded.append(url)
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(BLOB)

            def fake_run(cmd, *x, **y):
                ran.append([str(c) for c in cmd])
                tool = Path(next(c for c in cmd if str(c).endswith(".py"))).name
                out = Path(str(cmd[cmd.index("--out") + 1]))
                if tool == "qwen4_split_gguf.py":
                    out.write_bytes(b"trunk")
                elif tool == "iq_pack.py":
                    (out / "tokenizer").mkdir(parents=True, exist_ok=True)
                    (out / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
                    (out / "native_experts.txt").write_text("x", encoding="utf-8")
                elif tool == "qwen4_mtp_rt.py":
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "dense.bin").write_bytes(b"rt")

            written = {}
            patches = dict(say=lambda *x, **y: says.append(" ".join(map(str, x))), ok=lambda t="": says.append("ok " + t), warn=lambda t="", *x: says.append("warn " + t),
                           step=lambda *x: None, pip_install=lambda *x, **y: None, runtime_packages=lambda: [],
                           engine_step=lambda *x, **y: (None, eng, {"version": "9"}, [], gpu, "none"),
                           data_folder_for=lambda *x, **y: (root / "data", None), free_gb=lambda p: 1000.0, run=fake_run, download=fake_download,
                           write_setup_config=lambda path, cfg, *x, **y: written.update(path=path, cfg=cfg),
                           write_run_script=lambda *x, **y: root / "start.bat", engine_exe=lambda e: "component:strata-q4-lite",
                           run_tag=lambda a_, family, fam, m: fam["tag"] + m.lower(), hy4_pc=lambda g, r: (g.get("vram_gb"), float(r), False),
                           explicit_args=lambda a_: [])
            unpinned = {b: {k: ((SF.GGUF_QUANTS[b]["shard1"][0], SF.GGUF_QUANTS[b]["shard1"][1], None) if k == "shard1" else
                                (SF.GGUF_QUANTS[b]["shard2"][0], SF.GGUF_QUANTS[b]["shard2"][1], None) if k == "shard2" else v)
                            for k, v in SF.GGUF_QUANTS[b].items()} for b in SF.GGUF_BUILDS}      # the fixtures are a few bytes: the sizes stay (the disk check and the fit rule read them), the sha256s go
            rungs = {k: {**v, "file": (v["file"][0], v["file"][1], None)} for k, v in qwen4_family.GGUF_PLE.items()}          # a swapped table's pin goes too: the fixture is a few bytes
            shards = {k: (v[0], v[1], None, v[3]) for k, v in qwen4_family.GGUF_PLE_SHARDS.items()}                            # and the shared shards a GSQ build reads
            with mock.patch.multiple(setup, **patches), mock.patch.dict(os.environ, {"STRATA_SOURCE": "huggingface"}), \
                    mock.patch.object(SF, "GGUF_QUANTS", unpinned), mock.patch.object(SF, "SOURCES_FILE", Path(d) / "none.json"), \
                    mock.patch.object(SF, "MMPROJ", {k: (v[0], v[1], None) for k, v in SF.MMPROJ.items()}), \
                    mock.patch.dict(qwen4_family.GGUF_PLE, rungs), mock.patch.dict(qwen4_family.GGUF_PLE_SHARDS, shards):
                rc = setup.install_swift_qwen4(a, "swift-qwen4-35b-a3b", gpu, False, [], None, False, 8080, ram, None)
            return rc, written, says, ran, downloaded, root, ple

    def test_a_standard_build_installs_with_the_shared_engine_flow(self):
        rc, w, says, ran, downloaded, root, ple = self.run_install(model="Q4_K_XL")
        self.assertEqual(rc, 0)
        cfg = w["cfg"]
        folder = root / "models" / "swift-qwen4-35b-a3b"
        self.assertEqual(cfg["model_name"], "swift-qwen4-35b-a3b-q4_k_xl")
        self.assertEqual(cfg["arch"], "qwen4exp_q4_lite")
        self.assertEqual(w["path"].name, "strata-swift-qwen4-35b-a3b-q4_k_xl.json")
        self.assertEqual(cfg["args"], qwen4_family.gguf_engine_args(folder / "trunk40.gguf", folder / "Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf",
                                                                    pack=root / "data" / "packs" / "swift-qwen4-35b-a3b-q4_k_xl", profile=folder / "expert-profile-40x256.bin",
                                                                    vision=folder / "mmproj-BF16.gguf", ctx=65536, kv="int8", vram_gb=24.0, ram_gb=64, unified=False, backend="cuda"))
        self.assertEqual(len(downloaded), 3)                                                      # shard 1, the bundled table, the picture reader
        for u in downloaded:
            self.assertTrue(u.startswith(f"https://huggingface.co/{SF.GGUF_REPO}/resolve/{SF.GGUF_REVISION}/"), u)
            self.assertEqual(len(u.split("/resolve/")[1].split("/")[0]), 40)                       # at a pinned commit, never `main`
        tools = [Path(next(x for x in c if x.endswith(".py"))).name for c in ran]
        self.assertEqual(tools, ["qwen4_split_gguf.py", "iq_pack.py"])                             # no draft layer: nothing fetched or built for it
        self.assertNotIn(qwen4_family.MTP_CONFIG_KEY, cfg)
        self.assertEqual(cfg.get("env") or {}, {})

    def test_a_gsq_build_builds_the_draft_layer_from_its_own_file(self):
        rc, w, says, ran, downloaded, root, ple = self.run_install(model="GSQ-RCO-IQ2_S", tools=("split", "mtp"))
        self.assertEqual(rc, 0)
        cfg = w["cfg"]
        folder = root / "models" / "swift-qwen4-35b-a3b"
        self.assertEqual(cfg["model_name"], "swift-qwen4-35b-a3b-gsq-rco-iq2_s")
        self.assertEqual(cfg[qwen4_family.MTP_CONFIG_KEY], str(folder / "mtp-rt-blk40"))
        self.assertEqual(cfg[qwen4_family.MTP_MODE_KEY], "auto")
        self.assertEqual(cfg["env"], {"STRATA_SPEC_COST": "1"})
        tools = [Path(next(x for x in c if x.endswith(".py"))).name for c in ran]
        self.assertEqual(tools, ["qwen4_split_gguf.py", "iq_pack.py", "qwen4_mtp_rt.py"])
        mtp_cmd = next(c for c in ran if any(x.endswith("qwen4_mtp_rt.py") for x in c))
        self.assertIn("--experts", mtp_cmd)
        self.assertEqual(mtp_cmd[mtp_cmd.index("--experts") + 1], "native")
        self.assertIn(f"https://huggingface.co/{SF.GSQ_REPO}/resolve/{SF.GSQ_REVISION}/", downloaded[0])
        self.assertTrue(any(u.startswith(f"https://huggingface.co/{qwen4_family.GGUF_REPO}/resolve/{qwen4_family.GGUF_REVISION}/") for u in downloaded), downloaded)   # the shared Q8_0 shard comes from qwen4 family's repo
        self.assertIn(f"https://huggingface.co/{SF.GSQ_REPO}/resolve/{SF.GSQ_REVISION}/mmproj-Qwen4-35B-A3B-BF16.gguf", downloaded)

    def test_a_swapped_table_is_the_engram_file_and_the_own_shard_is_never_fetched(self):
        rc, w, says, ran, downloaded, root, ple = self.run_install(model="Q4_K_XL", ple="q8_0")
        self.assertEqual(rc, 0)
        own = SF.GGUF_QUANTS["Q4_K_XL"]["shard2"][0]
        self.assertFalse(any(u.endswith(own) for u in downloaded))
        self.assertTrue(any(u.endswith("Qwen4-35B-A3B-engram-Q8_0.gguf_file") for u in downloaded), downloaded)
        self.assertEqual(w["cfg"]["args"][w["cfg"]["args"].index("--ple-gguf") + 1],
                         str(root / "models" / "swift-qwen4-35b-a3b" / "Qwen4-35B-A3B-engram-Q8_0.gguf"))      # its local name (the repo file is the _file twin)


if __name__ == "__main__":
    unittest.main()
