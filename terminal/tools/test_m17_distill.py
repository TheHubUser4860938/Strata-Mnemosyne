"""Offline tests for tools/m17_distill_skills.py (everos-port 1.3): eligibility, clustering
gates, JSON validation, the fail-closed idle gate, and the distill write payload. No server,
no engine: ask/post/wait seams are faked."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import m17_distill_skills as D                                      # noqa: E402


def case(cid, scope="fw", v=(1.0, 0.0), verified=True, quality=0.9, **kw):
    d = {"memory_id": cid, "scope": scope, "text": "", "task_intent": f"task {cid}",
         "approach": "did the thing", "outcome": f"outcome {cid}", "key_insight": "insight",
         "quality": quality, "verified": verified, "evidence": {}, "file_refs": ["serve/memory.py"],
         "git_sha": "abc", "v": list(v)}
    d.update(kw)
    return d


class EligibilityAndGroups(unittest.TestCase):
    def test_eligible_requires_verified_and_quality(self):
        self.assertTrue(D.eligible(case(1)))
        self.assertFalse(D.eligible(case(1, verified=False)))
        self.assertFalse(D.eligible(case(1, quality=0.59)))
        self.assertTrue(D.eligible(case(1, quality=0.6)))

    def test_candidate_groups_need_min_cases_same_scope(self):
        near = (0.995, 0.0995)
        cases = [case(1), case(2, v=near), case(3, v=(0.99, 0.141)),
                 case(4, v=(0.0, 1.0)),                                   # far away
                 case(5, scope="other"), case(6, scope="other", v=near, verified=False)]
        groups = D.candidate_groups(cases, 0.82, 3)
        self.assertEqual([[c["memory_id"] for c in g] for g in groups], [[1, 2, 3]])
        self.assertEqual(D.candidate_groups(cases, 0.999, 3), [])

    def test_pair_calibration_reports_same_scope_distribution(self):
        cases = [case(1), case(2, v=(0.995, 0.0995)), case(3, scope="x", v=(0.0, 1.0))]
        stats = D.pair_calibration(cases)
        self.assertEqual(stats["pairs"], 1, "only the same-scope pair counts")
        self.assertGreater(stats["mean"], 0.99)
        self.assertEqual(D.pair_calibration([case(1)])["pairs"], 0)


class ParseSkillJson(unittest.TestCase):
    GOOD = {"name": "fix-x", "description": "Repair x", "trigger": "when x stalls",
            "steps": ["stop writers", "rebuild"], "key_insight": "locks first",
            "confidence": 0.8, "source_ids": [1, 2, 3]}

    def parse(self, text):
        return D.parse_skill_json(text, [1, 2, 3])

    def test_fenced_and_bare_json(self):
        self.assertEqual(self.parse("```json\n" + json.dumps(self.GOOD) + "\n```")["name"], "fix-x")
        self.assertEqual(self.parse("here: " + json.dumps(self.GOOD) + " done")["steps"],
                         ["stop writers", "rebuild"])

    def test_validation_refuses(self):
        for bad in ({**self.GOOD, "name": " "}, {**self.GOOD, "steps": []},
                    {**self.GOOD, "trigger": ""},
                    {**self.GOOD, "source_ids": [1, 2, 99]},      # cites a case it was not given
                    {**self.GOOD, "source_ids": [1, 2]}):         # fewer than the cluster
            with self.assertRaises(ValueError, msg=str(bad)):
                self.parse(json.dumps(bad))

    def test_confidence_clamps_and_string_steps_number_stripped(self):
        got = self.parse(json.dumps({**self.GOOD, "confidence": 7, "steps": "1. stop\n- rebuild"}))
        self.assertEqual(got["confidence"], 1.0)
        self.assertEqual(got["steps"], ["stop", "rebuild"])


class QuarantineWarning(unittest.TestCase):
    def test_apply_help_warns_about_quarantine_bypass(self):
        # item 34: --apply writes active rows via op=skill, bypassing proposals review;
        # the bypass must be loud in help + module docstring, not silent.
        self.assertIn("quarantine", D.APPLY_HELP)
        self.assertIn("BYPASSES", D.APPLY_HELP)
        self.assertIn("quarantine", (D.__doc__ or "").lower())


class IdleGate(unittest.TestCase):
    def test_busy_then_idle_opens(self):
        calls = {"n": 0}

        def fake_get(url):
            calls["n"] += 1
            if calls["n"] == 1:
                return 200, {"activity": {"in_flight": 1, "last_request_at": 900.0}}
            return 200, {"activity": {"in_flight": 0, "last_request_at": 900.0}}

        ok = D.wait_for_idle("http://x", idle_window=60, max_wait=600, interval=10,
                             _get=lambda url: fake_get(url), _sleep=lambda s: None,
                             _now=lambda: 1000.0)
        self.assertTrue(ok)

    def test_fail_closed_on_status_error_and_timeout(self):
        # a sick status endpoint never opens the gate
        state = {"t": 1000.0}

        def fake_now():
            state["t"] += 100.0
            return state["t"]

        ok = D.wait_for_idle("http://x", idle_window=60, max_wait=250, interval=10,
                             _get=lambda url: (0, {"error": "down"}),
                             _sleep=lambda s: None, _now=fake_now)
        self.assertFalse(ok)
        ok = D.wait_for_idle("http://x", idle_window=60, max_wait=250, interval=10,
                             _get=lambda url: (200, {"nouser": {}}),
                             _sleep=lambda s: None, _now=fake_now)
        self.assertFalse(ok, "a reply with no activity block is not idle either")


class DistillGroup(unittest.TestCase):
    def group(self):
        return [case(1), case(2, v=(0.995, 0.0995)), case(3, v=(0.99, 0.141))]

    def test_dry_run_parses_and_writes_nothing(self):
        seen = {}

        def fake_ask(url, prompt):
            seen["prompt"] = prompt
            return json.dumps({"name": "fix-x", "description": "Repair x", "trigger": "when x stalls",
                               "steps": ["stop", "rebuild"], "confidence": 0.7,
                               "source_ids": [1, 2, 3]})

        def boom(url, payload):                                       # pragma: no cover
            raise AssertionError("dry run must not write")

        out = D.distill_group("http://x", self.group(), apply=False, ask_fn=fake_ask, post_fn=boom)
        self.assertIsNone(out["written"])
        self.assertEqual(out["skill"]["name"], "fix-x")
        self.assertIn("NEVER infer", seen["prompt"])

    def test_apply_posts_unverified_skill_with_case_evidence(self):
        sent = {}

        def fake_ask(url, prompt):
            return json.dumps({"name": "fix-x", "description": "Repair x", "trigger": "when x stalls",
                               "steps": ["stop", "rebuild"], "confidence": 0.7,
                               "source_ids": [1, 2, 3],
                               "key_insight": "locks <think>secret</think> first"})

        def fake_post(url, payload):
            sent.update(payload)
            return {"id": 42, "updated": False, "cluster_key": "k1"}

        out = D.distill_group("http://x", self.group(), apply=True, ask_fn=fake_ask,
                              post_fn=fake_post, today="2026-12-16")
        self.assertEqual(out["written"], 42)
        self.assertEqual(sent["op"], "skill")
        self.assertEqual(sent["source"], "reflect-2026-12-16")
        self.assertFalse(sent["verified"], "a distilled skill is not itself evidence-verified")
        self.assertEqual(sent["evidence"]["kind"], "distilled_from_cases")
        self.assertEqual(sent["source_ids"], [1, 2, 3])
        self.assertEqual(sent["file_refs"], ["serve/memory.py"])
        self.assertNotIn("secret", sent["key_insight"], "think noise never reaches the write")


if __name__ == "__main__":
    unittest.main()
