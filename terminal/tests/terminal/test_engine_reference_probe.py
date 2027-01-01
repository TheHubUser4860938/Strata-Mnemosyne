"""The component-reference probe: engine_component.resolve_reference, and the two v0.2.29 callers that need it.

Upstream 0.2.29 added a DFlash2 capability probe that resolves a run config's `exe` when that exe is a component
reference (`component:strata-q4-lite`, how this box's Qwen4-35B-A3B is configured). It calls
`engine_component.resolve_reference` by name - a function upstream defines nowhere, at the tag or at main - so the
first start that asked the question died:

    AttributeError: module 'strata_control.engine_component' has no attribute 'resolve_reference'

The suites missed it because their fixtures pass plain paths, and a plain path never enters the reference branch.
These tests drive the reference branch: the helper's three answers, and the probe end to end through a reference.

Run: cd terminal && .venv/bin/python -m unittest discover -s tests/terminal -p 'test_engine_reference_probe.py'
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import drafting, engine_component as ec


class ResolveReference(unittest.TestCase):
    def test_a_reference_answers_the_binary_it_names(self):
        with mock.patch.object(ec, "expand", lambda value, cfg=None, *, root=None, full=True: "/opt/lane/strata"):
            self.assertEqual(ec.resolve_reference("component:strata-q4-lite"), Path("/opt/lane/strata"))

    def test_the_probe_resolve_is_the_quick_check_not_the_start_hash(self):
        seen = {}

        def expand(value, cfg=None, *, root=None, full=True):
            seen["full"] = full
            return "/opt/lane/strata"
        with mock.patch.object(ec, "expand", expand):
            ec.resolve_reference("component:strata-q4-lite")
        self.assertFalse(seen["full"], "a capability probe must not hash every file of the engine")

    def test_a_lane_that_does_not_answer_is_None_not_a_raised_start(self):
        for boom in (ec.EngineMissing("nothing matched", Path("/tmp")),
                     ec.EngineIntegrityError("a file changed", Path("/tmp")),
                     ec.ComponentProblem("the reference is malformed")):
            with self.subTest(reason=type(boom).__name__):
                with mock.patch.object(ec, "expand", side_effect=boom):
                    self.assertIsNone(ec.resolve_reference("component:strata-q4-lite"))

    def test_a_plain_path_is_not_a_reference(self):
        with mock.patch.object(ec, "expand", side_effect=AssertionError("expand must not run")):
            self.assertIsNone(ec.resolve_reference("/opt/lane/strata"))


class Dflash2ProbeThroughAReference(unittest.TestCase):
    """The two callers that regressed: both hand the resolved binary to the capability probe."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.exe = Path(self._tmp.name) / "strata"
        self.exe.write_bytes(b"\x7fELF stub\n")
        self.ref = mock.patch.object(ec, "expand", lambda value, cfg=None, *, root=None, full=True: str(self.exe))
        self.ref.start()
        self.addCleanup(self.ref.stop)
        drafting._qwen4_df2_caps.clear()          # the probe caches on (path, size, mtime)

    def test_the_q4_lite_lane_answers_the_features_switch(self):
        with mock.patch("serve.qwen4_kind.features", lambda exe, cfg=None: {"dflash2": "1", "vision": "1"}):
            self.assertTrue(drafting.engine_reads_qwen4_dflash2("component:strata-q4-lite", strata_tier=True))

    def test_an_engine_that_does_not_report_the_switch_is_not_ready(self):
        with mock.patch("serve.qwen4_kind.features", lambda exe, cfg=None: {"vision": "1"}):
            self.assertFalse(drafting.engine_reads_qwen4_dflash2("component:strata-q4-lite", strata_tier=True))

    def test_no_lane_at_all_is_no_binary_to_reject(self):
        with mock.patch.object(ec, "expand", side_effect=ec.EngineMissing("the lane is empty", Path("/tmp"))):
            self.assertTrue(drafting.engine_reads_qwen4_dflash2("component:strata-q4-lite", strata_tier=True))

    def test_the_serve_lane_resolves_the_reference_to_a_file_it_can_ask(self):
        from serve import qwen4_kind
        self.assertEqual(qwen4_kind._resolve_exe_path("component:strata-q4-lite"), str(self.exe))

    def test_the_serve_lane_says_none_for_a_reference_with_nothing_behind_it(self):
        from serve import qwen4_kind
        with mock.patch.object(ec, "expand", side_effect=ec.EngineMissing("the lane is empty", Path("/tmp"))):
            self.assertIsNone(qwen4_kind._resolve_exe_path("component:strata-q4-lite"))


class TheBoxsOwnConfiguration(unittest.TestCase):
    """The start this box runs: a Qwen4 GGUF run config whose exe is a reference and whose drafting is dflash2.
    The chain is server.engine_args -> drafting.apply -> drafting.decide -> engine_reads_qwen4_dflash2(reference)."""

    def test_decide_survives_a_reference_exe(self):
        """The GGUF branch of the probe reads the binary's own markers, not --features: this is the box's
        build (UD-Q8_K_XL runs on the `strata` program), so the stub carries what 0.1.77 carries."""
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "strata"
            exe.write_bytes(b"\x7fELF " + drafting._MARK_QWEN4_GEOM + b" " + drafting._MARK_DRAFT_TAP + b"\n")
            with mock.patch.object(ec, "expand", lambda value, cfg=None, *, root=None, full=True: str(exe)), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(drafting.engine_reads_qwen4_dflash2("component:strata-q4-lite"))


class SelectorQ4ThroughAReference(unittest.TestCase):
    """The same reference-blindness in the sibling probe. `qwen4_engine_reads_selq4` asks the `strata` binary
    whether it reads Q4_0 selector codebooks; given `component:strata-q4-lite` it stats a file of that literal
    name, answers False, and the start asks for the stock pack - a second download of a drafter that is already
    on this box as the converted selq4 pack (222 MB)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        drafting._selq4.clear()
        self.ref = mock.patch.object(ec, "expand", lambda value, cfg=None, *, root=None, full=True: str(self.exe))
        self.ref.start()
        self.addCleanup(self.ref.stop)

    def test_the_marker_in_the_resolved_binary_is_the_answer(self):
        self.exe = Path(self._tmp.name) / "strata"
        self.exe.write_bytes(b"\x7fELF " + drafting._MARK_SELQ4 + b"\n")
        self.assertTrue(drafting.engine_reads_selector_q4("component:strata-q4-lite"))
        self.assertTrue(drafting.qwen4_engine_reads_selq4("component:strata-q4-lite"))

    def test_an_engine_without_the_marker_gets_the_bf16_selector_pack(self):
        self.exe = Path(self._tmp.name) / "strata"
        self.exe.write_bytes(b"\x7fELF an older engine\n")
        self.assertFalse(drafting.engine_reads_selector_q4("component:strata-q4-lite"))

    def test_the_selq4_answer_drives_the_packed_drafter_choice(self):
        """The readiness the start asks: the converted pack counts as ready only when the engine reads it."""
        self.exe = Path(self._tmp.name) / "strata"
        self.exe.write_bytes(b"\x7fELF " + drafting._MARK_SELQ4 + b"\n")
        data = Path(self._tmp.name)
        (data / drafting.FOLDER).mkdir()
        blob = b"p" * 4096
        (data / drafting.FOLDER / drafting.QWEN4_CONVERTED_NAME).write_bytes(blob)
        with mock.patch.object(drafting, "QWEN4_CONVERTED_BYTES", len(blob)), \
                mock.patch.object(drafting, "QWEN4_CONVERTED_SHA256", hashlib.sha256(blob).hexdigest()), \
                mock.patch.object(drafting, "QWEN4_CONVERTED_SHA256_ACCEPTED", (hashlib.sha256(blob).hexdigest(),)):
            self.assertTrue(drafting.qwen4_converted_ok(data))
            self.assertTrue(drafting.qwen4_pack_ready(data, "component:strata-q4-lite"))
            self.assertEqual(drafting.qwen4_pack_path(data, "component:strata-q4-lite").name,
                             drafting.QWEN4_CONVERTED_NAME)


if __name__ == "__main__":
    unittest.main(verbosity=2)
