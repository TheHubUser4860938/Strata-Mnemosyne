"""Decision 3A tests: episode grouping, strict case parsing (verified only from a
verbatim transcript quote), covered-turn idempotence, and proposal filing."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import m18_cases as M                                      # noqa: E402
from serve.memory import MemoryService                     # noqa: E402

T0 = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)


def turn(i, scope="fw", mins=0, user="fix the pool", assistant="pytest pool tests 12 passed"):
    return {"id": i, "scope": scope, "user_text": user, "assistant_text": assistant,
            "created_at": T0 + timedelta(minutes=mins)}


def group(*turns):
    return {"scope": turns[0]["scope"], "turn_ids": [t["id"] for t in turns],
            "turns": list(turns)}


class Grouping(unittest.TestCase):
    def test_gap_and_scope_split_groups(self):
        turns = [turn(1, mins=0), turn(2, mins=10), turn(3, mins=90),
                 turn(4, scope="other", mins=95), turn(5, scope="other", mins=100)]
        groups = M.group_turns(turns, gap_min=30)
        self.assertEqual([g["turn_ids"] for g in groups], [[1, 2], [3], [4, 5]])
        self.assertEqual(groups[0]["scope"], "fw")

    def test_transcript_strips_think_noise(self):
        g = group(turn(1, assistant="done <think>secret plan</think> pytest passed"))
        self.assertNotIn("secret", M.transcript(g))

    def test_prompt_keeps_tail_outcome_of_long_episode(self):
        # item 35: the old head-only cap hid end-of-episode outcomes from the model.
        turns = [turn(i, mins=i * 10, user="x" * 500,
                      assistant=f"outcome-{i} " + "y" * 500) for i in range(30)]
        g = group(*turns)
        self.assertGreater(len(M.transcript(g)), M.TRANSCRIPT_CAP)
        prompt = M.build_prompt(g)
        self.assertIn("outcome-0", prompt)
        self.assertIn("outcome-29", prompt, "tail (the outcome) must survive the cap")
        self.assertIn("truncated", prompt)


class ParseCase(unittest.TestCase):
    def test_null_case(self):
        self.assertIsNone(M.parse_case('{"case": null}', group(turn(1))))

    def test_verified_only_from_verbatim_quote(self):
        g = group(turn(1))
        good = json.dumps({"case": {"task_intent": "Fix the pool", "outcome": "pool tests pass",
                                    "evidence_kind": "test",
                                    "evidence_quote": "pytest pool tests 12 passed"}})
        out = M.parse_case(good, g)
        self.assertTrue(out["verified"], out)
        self.assertEqual(out["evidence"]["kind"], "test")

        fake = json.dumps({"case": {"task_intent": "Fix the pool", "outcome": "pool tests pass",
                                    "evidence_kind": "test",
                                    "evidence_quote": "all tests passed with flying colors"}})
        out = M.parse_case(fake, g)
        self.assertFalse(out["verified"], "a quote not in the transcript never verifies")
        self.assertEqual(out["evidence"], {})

    def test_sprawling_multi_task_intent_returns_none(self):
        sprawl = " ".join(["do task %d thoroughly" % i for i in range(20)])
        out = M.parse_case(json.dumps({"case": {"task_intent": sprawl, "outcome": "done"}}),
                           group(turn(1)))
        self.assertIsNone(out, "multi-task sprawl is no-case, not a case")

    def test_missing_outcome_refuses(self):
        with self.assertRaises(ValueError):
            M.parse_case(json.dumps({"case": {"task_intent": "x", "outcome": ""}}),
                         group(turn(1)))


class ProposeAll(unittest.TestCase):
    def test_payload_shape_and_covered_ids(self):
        sent = []
        items = [(group(turn(1), turn(2, mins=5)),
                  {"task_intent": "Fix the pool", "outcome": "pool tests pass",
                   "approach": "restarted the writer", "key_insight": "locks",
                   "evidence": {"kind": "test", "ref": "pytest pool tests 12 passed"}})]
        out = M.propose_all("http://unused", items,
                            post_fn=lambda b: sent.append(b) or {"ok": True},
                            today="2026-12-17")
        self.assertEqual(len(out), 1)
        body = sent[0]
        self.assertEqual(body["kind"], "case")
        self.assertTrue(body["payload"]["text"].startswith("CASE: Fix the pool"), body)
        self.assertEqual(body["evidence"]["turn_ids"], [1, 2])
        # item 3: the filing unit is named explicitly so m14 counts episodes, not turns
        self.assertEqual(body["evidence"]["episodes"], [[1, 2]])
        self.assertEqual(body["evidence"]["filings"], 1)
        covered = M.covered_turn_ids([{"evidence": {"turn_ids": [1, 2]}}])
        self.assertEqual(covered, {1, 2})


class LoadTurnsPaging(unittest.TestCase):
    def test_pages_past_one_batch_and_honors_explicit_limit(self):
        class FakeCur:
            def __init__(self, rows):
                self._rows = rows

            def fetchall(self):
                return self._rows

        class FakeConn:
            def __init__(self, allrows):
                self.allrows = allrows

            def execute(self, sql, params):
                _days, lim, off = params
                return FakeCur(self.allrows[off:off + lim])

        allrows = [(i, "fw", f"u{i}", f"a{i}", T0) for i in range(2500)]
        got = M.load_turns(FakeConn(allrows), days=14, limit=0)
        self.assertEqual(len(got), 2500)
        self.assertEqual(got[-1]["id"], 2499)
        got = M.load_turns(FakeConn(allrows), days=14, limit=7)
        self.assertEqual([g["id"] for g in got], list(range(7)))


class MainDryRun(unittest.TestCase):
    def test_dry_run_counts_groups_without_model(self):
        tmp = tempfile.TemporaryDirectory()
        mem = MemoryService(tmp.name)
        try:
            with mem.lock:
                for i, mins in enumerate((0, 10, 200)):
                    mem.conn.execute(
                        "insert into turns(scope,user_text,assistant_text,created_at,processed) "
                        "values('fw',%s,%s,now() - (%s * interval '1 minute'),1)",
                        (f"user {i}", f"assistant {i}", 200 - mins))
                mem.conn.commit()
            rc = M.main(["--dir", tmp.name, "--dry-run", "--days", "14"])
            self.assertEqual(rc, 0)
        finally:
            mem.close()
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
