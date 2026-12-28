"""ncx (nc-cuda's runtime for our .strata packs: engine/src/nemochonk/ncx/ncx_serve.inc) speaks serve's line protocol with an INFO line that has no `tier=` / `kv=` / expert tier counts and a DONE line of 11 fields
(`DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups>`).  serve's reader and NemoChonk's stats view take both as they are."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import nemochonk_kind
from serve import server

NCX_INFO = ("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=262144 chunk=512 vram_experts=9120/14336 expert_slots=9120 experts=14336 "
            "expert_cache_mib=26000 mtp=0 images=0 prefix_cache=1")
NCX_DONE = "DONE 37 812 143.50 512.25 stop 0 0 700 8123 9456"


class Done(unittest.TestCase):
    def test_eleven_field_done(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, NCX_DONE)
        self.assertEqual((eng.last["generated"], eng.last["prompt_tokens"], eng.last["finish"]), (37, 812, "stop"))
        self.assertEqual((eng.last["drafts_accepted"], eng.last["drafts_offered"], eng.last["reused"]), (0, 0, 700))
        self.assertEqual((eng.last["hits"], eng.last["lookups"]), (8123, 9456))

    def test_eight_field_done_of_the_pr_engine_still_parses(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, "DONE 5 100 12.0 40.0 stopped 0 0 64")
        self.assertEqual((eng.last["finish"], eng.last["reused"]), ("cancel", 64))
        self.assertNotIn("hits", eng.last)

    def test_stopped_and_length(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, "DONE 0 12 3.00 0.00 length 0 0 0 0 0")
        self.assertEqual(eng.last["finish"], "length")


class Info(unittest.TestCase):
    def info(self, line):
        return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)

    def test_the_stats_view_takes_ncx_info_with_no_tier_keys(self):
        info = self.info(NCX_INFO)
        self.assertNotIn("tier", info)
        last = {"hits": 8123, "lookups": 9456, "generated": 37}
        view = nemochonk_kind.stats_view(info, last, None)
        self.assertEqual((view["experts"]["vram"], view["experts"]["total"]), (9120, 14336))
        self.assertEqual(view["images"], False)                                    # images=0: the pack's picture reader is not loaded
        self.assertFalse(view["drafting"]["on"])
        self.assertEqual(view["last_request"]["expert_hit_rate"], round(8123 / 9456, 3))

    def test_images_one_is_read_as_pictures_on(self):
        self.assertTrue(nemochonk_kind.stats_view(self.info(NCX_INFO.replace("images=0", "images=1")), None, None)["images"])

    def test_neural_draft_counts_exclude_prediction_tokens(self):
        eng = object.__new__(server.StrataEngine)
        eng.nemochonk_engine = True
        eng._parse_done("DONE 6 100 30 12 length 3 5 10 12 20 4 1")
        info = self.info(NCX_INFO + " dflash2=1")
        view = nemochonk_kind.stats_view(info, eng.last, {}, eng.last)
        self.assertTrue(view["drafting"]["on"])
        self.assertEqual(view["drafting"]["acceptance_total"], 0.6)
        self.assertEqual((eng.last["pred_drafted"], eng.last["pred_accepted"]), (4, 1))

    def test_empty_info_never_raises(self):
        view = nemochonk_kind.stats_view({}, {}, {})
        self.assertIsNone(view["images"])


@unittest.skipIf(os.name == "nt", "the test engine is a POSIX script")
class NcxStart(unittest.TestCase):
    def start(self, info, name="strata-nemochonk-fixture", **settings):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        exe = Path(tmp.name) / name
        exe.write_text(f"#!/bin/sh\necho '{info}'\necho 'READY 1048576 stop hold'\nread cmd\n", encoding="utf-8")
        exe.chmod(0o700)
        env = {"STRATA_NCX_KV_RESIDENT": "0", "STRATA_NCX_KV_STAGE": "0", "STRATA_NCX_DFLASH2": "0", **settings}
        env = {k: v for k, v in env.items() if v is not None}
        eng = server.StrataEngine(str(exe), ["--model", "test.strata"], env=env)
        self.addCleanup(eng.close)
        return eng.info

    def test_active_engine_wins_over_launcher_defaults(self):
        info = self.start(NCX_INFO + " dflash2=1 kv_resident=16384",
                          STRATA_NCX_DFLASH2="/local/draft", STRATA_NCX_KV_RESIDENT="16384")
        self.assertEqual(info["drafting"], "dflash2")
        self.assertEqual(str(info["kv_resident"]), "16384")
        self.assertEqual(self.start(NCX_INFO.replace("mtp=0", "mtp=1"))["drafting"], "mtp")
        self.assertEqual(self.start(NCX_INFO)["drafting"], "off")

    def test_old_or_mismatched_engine_cannot_silently_ignore_opt_ins(self):
        with self.assertRaisesRegex(server.EngineDied, "STRATA_NCX_DFLASH2"):
            self.start(NCX_INFO.replace("mtp=0", "mtp=1"), STRATA_NCX_DFLASH2="1")
        with self.assertRaisesRegex(server.EngineDied, "STRATA_NCX_KV_RESIDENT"):
            self.start(NCX_INFO + " kv_resident=32768", STRATA_NCX_KV_RESIDENT="16384")

    def test_stage_requires_split_and_engine_confirmation(self):
        info = NCX_INFO + " kv_resident=16384"
        opts = {"STRATA_NCX_KV_RESIDENT": "16384", "STRATA_NCX_KV_STAGE": "1"}
        with self.assertRaisesRegex(server.EngineDied, "STRATA_NCX_KV_STAGE"):
            self.start(info, **opts)
        with self.assertRaisesRegex(server.EngineDied, "STRATA_NCX_KV_STAGE"):
            self.start(NCX_INFO + " kv_stage=1", STRATA_NCX_KV_STAGE="1")
        self.assertEqual(str(self.start(info + " kv_stage=1", **opts)["kv_stage"]), "1")

    def test_small_split_requires_explicit_prefix_and_stage(self):
        info = NCX_INFO + " kv_resident=4096"
        for stage in ("0", "1"):
            opts = {"STRATA_NCX_KV_RESIDENT": "4096", "STRATA_NCX_KV_STAGE": stage}
            with self.subTest(stage=stage):
                got = self.start(info + f" kv_stage={stage}", **opts)
                self.assertEqual(str(got["kv_resident"]), "4096")
                self.assertEqual(str(got["kv_stage"]), stage)
            for reported in ("", " kv_stage=" + ("0" if stage == "1" else "1")):
                with self.subTest(stage=stage, reported=reported), self.assertRaisesRegex(server.EngineDied, "STRATA_NCX_KV_STAGE"):
                    self.start(info + reported, **opts)
        for suffix in ("", " kv_resident=0 kv_stage=0", " kv_resident=16384 kv_stage=0"):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(server.EngineDied, "STRATA_NCX_KV_RESIDENT"):
                self.start(NCX_INFO + suffix, STRATA_NCX_KV_RESIDENT="4096")

    def test_split_allowlist_preserves_legacy_confirmation(self):
        for prefix in ("16384", "32768"):
            self.start(NCX_INFO + f" kv_resident={prefix}", STRATA_NCX_KV_RESIDENT=prefix)
        with self.assertRaisesRegex(server.EngineDied, "STRATA_NCX_KV_RESIDENT"):
            self.start(NCX_INFO + " kv_resident=8192 kv_stage=0", STRATA_NCX_KV_RESIDENT="8192")
        with self.assertRaisesRegex(server.EngineDied, "STRATA_NCX_KV_STAGE"):
            self.start(NCX_INFO + " kv_resident=4096 kv_stage=2", STRATA_NCX_KV_RESIDENT="4096", STRATA_NCX_KV_STAGE="2")

    def test_host_only_requires_confirmed_mode_and_stage(self):
        info = NCX_INFO + " kv_host_only=1 kv_resident=0"
        for stage, opposite in (("0", "1"), ("1", "0")):
            opts = {"STRATA_NCX_KV_RESIDENT": "host", "STRATA_NCX_KV_STAGE": stage}
            with self.subTest(stage=stage):
                got = self.start(info + f" kv_stage={stage}", **opts)
                self.assertEqual((got["kv_host_only"], got["kv_resident"], got["kv_stage"]), (1, 0, int(stage)))
            for suffix in ("", f" kv_stage={opposite}"):
                with self.subTest(stage=stage, suffix=suffix), self.assertRaisesRegex(server.EngineDied, "STRATA_NCX_KV_STAGE"):
                    self.start(info + suffix, **opts)

    def test_unpacked_ncx_must_also_confirm_host_only(self):
        opts = {"name": "ncx", "STRATA_NCX_KV_RESIDENT": "host", "STRATA_NCX_KV_STAGE": None}
        info = NCX_INFO + " kv_resident=0 kv_stage=0"
        with self.assertRaisesRegex(server.EngineDied, "STRATA_NCX_KV_RESIDENT"):
            self.start(info, **opts)
        self.start(info + " kv_host_only=1", **opts)
        for prefix in ("0", "4096", "16384", "32768"):
            self.start(NCX_INFO + f" kv_host_only=0 kv_resident={prefix} kv_stage=0", STRATA_NCX_KV_RESIDENT=prefix)

    def test_host_only_rejects_legacy_zero_or_unrequested_mode(self):
        host = " kv_host_only=1 kv_resident=0 kv_stage=0"
        for request, suffix in (
            ("host", ""),
            ("host", " kv_resident=0 kv_stage=0"),
            ("host", " kv_host_only=1 kv_stage=0"),
            ("host", " kv_host_only=0 kv_resident=0 kv_stage=0"),
            ("host", " kv_host_only=1 kv_resident=4096 kv_stage=0"),
            ("host", " kv_host_only=2 kv_resident=0 kv_stage=0"),
            ("0", " kv_host_only=bad kv_resident=0 kv_stage=0"),
            ("0", host),
            (None, host),
            ("16384", " kv_host_only=1 kv_resident=16384 kv_stage=0"),
            ("hostx", host),
        ):
            with self.subTest(request=request, suffix=suffix), self.assertRaisesRegex(server.EngineDied, "STRATA_NCX_KV_RESIDENT"):
                self.start(NCX_INFO + suffix, STRATA_NCX_KV_RESIDENT=request)


class ContextMemoryError(unittest.TestCase):
    """P08: ERR context_memory returns a clear ValueError without marking the engine dead."""

    def test_context_memory_err_message_and_engine_stays_alive(self):
        msg = server.StrataEngine._err_message("context_memory")
        self.assertIn("context cache", msg)
        self.assertIn("--ctx", msg)
        self.assertIn("extra", server.StrataEngine._err_message("context_memory extra"))
        self.assertEqual(server.StrataEngine._err_message("prompt too long"), "prompt too long")
        # _raise_if_fatal_gpu must NOT mark ended on ERR context_memory
        eng = object.__new__(server.StrataEngine)
        eng.ended = False
        eng.last_err = None
        server.StrataEngine._raise_if_fatal_gpu(eng, "ERR context_memory")
        self.assertFalse(eng.ended)
        self.assertIsNone(eng.last_err)


if __name__ == "__main__":
    unittest.main()
