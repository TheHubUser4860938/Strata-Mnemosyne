"""Update verdicts read each config's own engine as left on disk: no invented 0.1.12 for shape programs, a
known-stale shape engine is named per model (never blamed on the generic engine/internet), a stale generic
engine is still reported, and probes are deduped per exe/backend/env.

    python -m unittest tools.test_setup_update_engine_version
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


def generic_binary(version: str) -> bytes:
    return b"\x00engine=" + version.encode() + b"\n\x00"


def nemochonk_binary(version: str | None = None) -> bytes:
    # The shape program's literal --version line.
    return b"\x00strata-nemochonk " + (version.encode() + b"\n" if version else b"%s\n") + b"\x00"


class EngineVersionDetection(unittest.TestCase):
    def exe(self, d: Path, name: str, data: bytes) -> Path:
        p = d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def test_the_generic_build_record_wins_over_the_binary(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            exe = self.exe(d, "strata", generic_binary("0.1.40"))
            (d / "BUILD.json").write_text(json.dumps({"version": "0.1.93"}), encoding="utf-8")
            self.assertEqual(setup.engine_version(exe), (0, 1, 93))

    def test_malformed_stamps_fall_through_only_strict_3_or_4_groups_count(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            exe = self.exe(d, "strata", generic_binary("0.1.44"))
            for stamp, want in (("foo.1.2", (0, 1, 44)), ("0.1", (0, 1, 44)), ("0.1.93.4.5", (0, 1, 44)),
                                (" 0.1.93 ", (0, 1, 93)), ("0.1.40.2", (0, 1, 40, 2))):
                (d / "BUILD.json").write_text(json.dumps({"version": stamp}), encoding="utf-8")
                self.assertEqual(setup.engine_version(exe), want, stamp)

    def test_a_generic_binary_without_any_version_is_the_old_default(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self.assertEqual(setup.engine_version(self.exe(d, "strata", b"no version anywhere")), (0, 1, 12))
            self.assertEqual(setup.engine_version(self.exe(d, "strata.exe", b"no version anywhere")), (0, 1, 12))

    def test_a_missing_or_unreadable_generic_binary_is_unknown_not_the_old_default(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self.assertEqual(setup.engine_version(d / "strata"), ())
            exe = self.exe(d, "strata", generic_binary("0.1.44"))
            with mock.patch.object(Path, "read_bytes", side_effect=PermissionError("denied")):
                self.assertEqual(setup.engine_version(exe), ())

    def test_a_nemochonk_literal_version_is_read(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self.assertEqual(setup.engine_version(self.exe(d, "strata-nemochonk", nemochonk_binary("0.1.87"))), (0, 1, 87))
            self.assertEqual(setup.engine_version(self.exe(d, "strata-nemochonk.exe", nemochonk_binary("0.1.93"))), (0, 1, 93))

    def test_a_nemochonk_without_a_literal_is_unknown_never_0_1_12(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            self.assertEqual(setup.engine_version(self.exe(d, "strata-nemochonk", nemochonk_binary())), ())
            # Adjacency in the binary is not extrapolated: only the literal counts.
            adj = self.exe(d / "adj", "strata-nemochonk", b"\x000.1.87\x00strata-nemochonk %s\n\x00")
            self.assertEqual(setup.engine_version(adj), ())
            self.assertEqual(setup.engine_version(d / "strata-nemochonk"), ())

    def test_a_literal_program_version_is_read(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(setup.engine_version(self.exe(Path(t), "strata-hy4", b"strata-hy4 0.1.44\n")), (0, 1, 44))

    def test_the_component_manifest_beside_a_path_exe_says_it(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            exe = self.exe(d, "strata-nemochonk", nemochonk_binary())
            (d / "engine-component.json").write_text(json.dumps({"id": "strata-nemochonk", "version": "0.1.51"}), encoding="utf-8")
            self.assertEqual(setup.engine_version(exe), (0, 1, 51))

    def test_a_local_stamp_does_not_mask_the_manifest_or_the_binary(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            exe = self.exe(d, "strata-nemochonk", nemochonk_binary("0.1.87"))
            (d / "BUILD.json").write_text(json.dumps({"version": "local", "source": "local"}), encoding="utf-8")
            self.assertEqual(setup.engine_version(exe), (0, 1, 87))
            (d / "engine-component.json").write_text(json.dumps({"version": "0.1.51"}), encoding="utf-8")
            self.assertEqual(setup.engine_version(exe), (0, 1, 51))

    def test_a_bad_build_record_falls_through(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            exe = self.exe(d, "strata", generic_binary("0.1.44"))
            (d / "BUILD.json").write_text('{"version": ', encoding="utf-8")
            self.assertEqual(setup.engine_version(exe), (0, 1, 44))
            (d / "BUILD.json").write_text("[1, 2]", encoding="utf-8")
            self.assertEqual(setup.engine_version(exe), (0, 1, 44))

    def test_an_empty_exe_is_unknown(self):
        self.assertEqual(setup.engine_version(""), ())
        self.assertEqual(setup.engine_version(Path("")), ())


class ConfigEngineVersion(unittest.TestCase):
    def test_a_missing_exe_in_a_config_is_unknown(self):
        self.assertEqual(setup.config_engine_version({}), ())
        self.assertEqual(setup.config_engine_version({"exe": None}), ())
        self.assertEqual(setup.config_engine_version({"exe": "  "}), ())
        self.assertEqual(setup.config_engine_version(None), ())

    def test_a_component_reference_resolves_to_its_own_package(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            exe = d / "strata-nemochonk"
            exe.write_bytes(nemochonk_binary())
            (d / "engine-component.json").write_text(json.dumps({"version": "0.1.51"}), encoding="utf-8")
            cfg = {"exe": "component:strata-nemochonk", "backend": "cuda", "gpu": [1]}
            with mock.patch.object(setup.engine_component, "expand", return_value=str(exe)) as expand:
                self.assertEqual(setup.config_engine_version(cfg), (0, 1, 51))
            expand.assert_called_once_with(cfg["exe"], cfg, full=False)

    def test_a_reference_without_a_package_never_reads_the_cwd_build_record(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "BUILD.json").write_text(json.dumps({"version": "0.1.93"}), encoding="utf-8")   # the generic engine's record, in the cwd
            self.addCleanup(os.chdir, Path.cwd())
            os.chdir(d)
            with mock.patch.object(setup.engine_component, "expand",
                                   side_effect=setup.engine_component.ComponentProblem("no engine")):
                self.assertEqual(setup.config_engine_version({"exe": "component:strata-q4-lite"}), ())
                self.assertEqual(setup.engine_version("component:strata-q4-lite"), ())
                self.assertEqual(setup.engine_version(Path("component:strata-q4-lite")), ())

    def test_a_shape_config_is_read_in_its_own_folder_not_the_generic_one(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "engine").mkdir()
            (d / "engine" / "BUILD.json").write_text(json.dumps({"version": "0.1.93"}), encoding="utf-8")
            nano = d / "build" / "strata-nemochonk"
            nano.parent.mkdir()
            nano.write_bytes(nemochonk_binary("0.1.87"))
            with mock.patch.object(setup, "ROOT", d):
                self.assertEqual(setup.config_engine_version({"exe": str(nano), "arch": "nemochonk"}), (0, 1, 87))

    def test_the_sycl_launcher_still_reads_the_stamp(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "sycl" / "serve").mkdir(parents=True)
            (d / "sycl" / "serve" / "strata-sycl.sh").write_text("#!/bin/sh\nexec strata\n", encoding="utf-8")
            (d / "engine-sycl").mkdir()
            (d / "engine-sycl" / "BUILD.json").write_text(json.dumps({"version": "0.1.60"}), encoding="utf-8")
            cfg = {"exe": str(d / "sycl" / "serve" / "strata-sycl.sh"), "backend": "sycl", "args": []}
            with mock.patch.object(setup, "ROOT", d):
                self.assertEqual(setup.config_engine_version(cfg), (0, 1, 60))

    def test_a_malformed_sycl_stamp_falls_through_to_the_binary(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "sycl" / "serve").mkdir(parents=True)
            (d / "sycl" / "serve" / "strata-sycl.sh").write_text("#!/bin/sh\nexec strata\n", encoding="utf-8")
            (d / "engine-sycl").mkdir()
            (d / "engine-sycl" / "BUILD.json").write_text(json.dumps({"version": "foo.1.2"}), encoding="utf-8")
            binary = d / "build-sycl-aot" / "strata"
            binary.parent.mkdir()
            binary.write_bytes(generic_binary("0.1.60"))
            cfg = {"exe": str(d / "sycl" / "serve" / "strata-sycl.sh"), "backend": "sycl", "args": []}
            with mock.patch.object(setup, "ROOT", d):
                self.assertEqual(setup.config_engine_version(cfg), (0, 1, 60))

    def test_a_sycl_config_with_its_own_binary_reads_that_binary(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "engine-sycl").mkdir()
            (d / "engine-sycl" / "BUILD.json").write_text(json.dumps({"version": "0.1.40"}), encoding="utf-8")
            exe = d / "build-sycl" / "strata"
            exe.parent.mkdir()
            exe.write_bytes(generic_binary("0.1.93"))
            cfg = {"exe": str(exe), "backend": "sycl", "args": []}
            with mock.patch.object(setup, "ROOT", d):
                self.assertEqual(setup.config_engine_version(cfg), (0, 1, 93))


class UpdateInstallReporting(unittest.TestCase):
    def write_cfg(self, d: Path, name: str, cfg: dict) -> Path:
        p = d / f"strata-{name}.json"
        p.write_text(json.dumps({"args": [], "state_epoch": setup.state_epoch.CURRENT, **cfg}), encoding="utf-8")
        return p

    def run_update(self, paths: list, upgrade=None) -> str:
        out = io.StringIO()
        a = argparse.Namespace(prebuilt="URL", build=False)
        with contextlib.ExitStack() as stack:
            for p in (mock.patch.object(setup, "pip_install"), mock.patch.object(setup, "update_installed_engine"),
                      mock.patch.object(setup, "refresh_shared_draft_vocab"),
                      mock.patch.object(setup.drafter_source, "refresh_needed", return_value=False),
                      mock.patch.object(setup, "inkling_dflash2_for_config"),
                      mock.patch.object(setup, "live_local_servers", return_value=[])):
                stack.enter_context(p)
            self.version_calls = stack.enter_context(
                mock.patch.object(setup, "config_engine_version", wraps=setup.config_engine_version))
            if upgrade is not None:
                stack.enter_context(mock.patch.object(setup, "upgrade_config", side_effect=upgrade))
            with contextlib.redirect_stdout(out):
                self.assertEqual(setup.update_install(paths, a), 0)
        return out.getvalue()

    def nano_and_generic(self, d: Path, *, nano_version: str | None, generic_version: str) -> list:
        nano_dir = d / "build-nano"
        nano_dir.mkdir()
        nano = nano_dir / "strata-nemochonk"
        nano.write_bytes(nemochonk_binary(nano_version))
        eng = d / "engine"
        eng.mkdir()
        (eng / setup.EXE).write_bytes(generic_binary(generic_version))
        (eng / "BUILD.json").write_text(json.dumps({"version": generic_version}), encoding="utf-8")
        nano_cfg = self.write_cfg(d, "nemochonk", {"model_name": "NemoChonk-Nano-95B-A7B", "exe": str(nano), "arch": "nemochonk"})
        generic_cfg = self.write_cfg(d, "iq4_xs", {"model_name": "Qwen IQ4_XS", "exe": str(eng / setup.EXE)})
        return [nano_cfg, generic_cfg]          # the Nano first: it was the last model started

    def test_the_last_models_shape_engine_does_not_condemn_the_generic_one(self):
        with tempfile.TemporaryDirectory() as t:
            out = self.run_update(self.nano_and_generic(Path(t), nano_version=None, generic_version="0.1.93"))
            self.assertIn("Strata is updated (engine 0.1.93)", out)
            self.assertNotIn("the engine was NOT", out)
            self.assertNotIn("0.1.12", out)

    def test_a_stale_generic_engine_is_still_reported_after_a_nano(self):
        with tempfile.TemporaryDirectory() as t:
            out = self.run_update(self.nano_and_generic(Path(t), nano_version=None, generic_version="0.1.40"))
            self.assertIn("the engine was NOT", out)
            self.assertIn("still 0.1.40", out)
            self.assertNotIn("[ok] Strata is updated", out)

    def test_a_stale_shape_engine_is_named_per_model_not_blamed_on_the_generic_one(self):
        with tempfile.TemporaryDirectory() as t:
            out = self.run_update(self.nano_and_generic(Path(t), nano_version="0.1.20", generic_version="0.1.93"))
            self.assertIn("NemoChonk-Nano-95B-A7B: its engine is version 0.1.20", out)
            self.assertIn("the Strata engine itself is up to date", out)
            self.assertIn("Strata is updated (engine 0.1.93)", out)
            self.assertNotIn("the engine was NOT", out)
            self.assertNotIn("internet", out)

    def test_a_shape_only_install_reports_its_own_current_engine(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            nano = d / "strata-nemochonk"
            nano.write_bytes(nemochonk_binary("0.1.51"))
            cfg = self.write_cfg(d, "nemochonk", {"model_name": "NemoChonk-Nano-95B-A7B", "exe": str(nano), "arch": "nemochonk"})
            out = self.run_update([cfg])
            self.assertIn("Strata is updated (engine 0.1.51)", out)
            self.assertNotIn("the engine was NOT", out)

    def test_a_genuinely_stale_shape_only_engine_is_named_not_blamed_on_the_generic_one(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            nano = d / "strata-nemochonk"
            nano.write_bytes(nemochonk_binary("0.1.20"))
            cfg = self.write_cfg(d, "nemochonk", {"model_name": "NemoChonk-Nano-95B-A7B", "exe": str(nano), "arch": "nemochonk"})
            out = self.run_update([cfg])
            self.assertIn("NemoChonk-Nano-95B-A7B: its engine is version 0.1.20", out)
            self.assertIn("Strata is updated.", out)
            self.assertNotIn("(engine 0.1.20)", out)
            self.assertNotIn("the engine was NOT", out)
            self.assertNotIn("internet", out)

    def test_no_readable_engine_anywhere_is_plain_updated(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            nano = d / "strata-nemochonk"
            nano.write_bytes(nemochonk_binary())
            cfg = self.write_cfg(d, "nemochonk", {"model_name": "NemoChonk-Nano-95B-A7B", "exe": str(nano), "arch": "nemochonk"})
            out = self.run_update([cfg])
            self.assertIn("Strata is updated", out)
            self.assertNotIn("the engine was NOT", out)
            self.assertNotIn("0.1.12", out)

    def test_probes_are_deduplicated_per_exe(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            paths = self.nano_and_generic(d, nano_version="0.1.20", generic_version="0.1.93")
            nano_exe = json.loads(paths[0].read_text(encoding="utf-8"))["exe"]
            second = self.write_cfg(d, "nemochonk2", {"model_name": "Nano Two", "exe": nano_exe, "arch": "nemochonk"})
            out = self.run_update([paths[0], second, paths[1]])
            self.assertEqual(self.version_calls.call_count, 2)   # one probe for the shared Nano exe, one for the generic
            self.assertIn("NemoChonk-Nano-95B-A7B: its engine is version 0.1.20", out)
            self.assertIn("Nano Two: its engine is version 0.1.20", out)

    def test_the_verdict_reads_the_config_as_left_on_disk_not_the_pre_refresh_dict(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            paths = self.nano_and_generic(d, nano_version=None, generic_version="0.1.93")
            stale_dir = d / "stale-engine"
            stale_dir.mkdir()
            stale_exe = stale_dir / setup.EXE
            stale_exe.write_bytes(generic_binary("0.1.40"))
            (stale_dir / "BUILD.json").write_text(json.dumps({"version": "0.1.40"}), encoding="utf-8")
            out = self.run_update(paths, upgrade=lambda p, c: {**c, "exe": str(stale_exe)})
            self.assertIn("Strata is updated (engine 0.1.93)", out)
            self.assertNotIn("the engine was NOT", out)
            self.assertEqual(self.version_calls.call_args_list[-1].args[0]["exe"],
                             json.loads(paths[1].read_text(encoding="utf-8"))["exe"])


if __name__ == "__main__":
    unittest.main()
