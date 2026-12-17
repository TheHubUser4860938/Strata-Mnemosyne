"""Tests for the Phase 1 procedural (CASE/SKILL) side table (everos-port 1.1/1.2)."""

from __future__ import annotations

import shutil
import tempfile
import unittest

from serve import memory_procedural as P
from serve.test_memory import MemoryService


def _case(mem, scope="fw", **kw):
    fields = dict(task_intent="Repair the poisoned index", outcome="index rebuilt and queries pass",
                  approach="dropped the stale cache then rebuilt", key_insight="locks serialize the rebuild")
    fields.update(kw.pop("fields", {}))
    text = P.case_text(fields["task_intent"], fields["outcome"], fields["approach"], fields["key_insight"])
    row = mem.remember(text, scope=scope, klass="CASE", guard=False, exact=False, **kw)
    return row["id"]


def _skill(mem, scope="fw", source_ids=(1, 2, 3), **kw):
    text = P.skill_text("fix-index", "Repair a poisoned index", "queries time out after a crash",
                        ["stop writers", "drop the stale cache", "rebuild", "verify with EXPLAIN"],
                        "locks serialize the rebuild")
    row = mem.remember(text, scope=scope, klass="SKILL", guard=False, exact=False, **kw)
    return row["id"]


class TestMemoryProcedural(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemoryService(self.tmp)
        P.ensure_schema(self.mem.conn)

    def tearDown(self):
        self.mem.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ---------------------------------------------------------------- sanitization

    def test_sanitize_strips_think_and_tool_noise_closed_and_unclosed(self):
        self.assertEqual(P.sanitize_case_text("keep <think>secret plan</think> this"), "keep  this")
        self.assertEqual(P.sanitize_case_text("keep <think>never closed"), "keep")
        self.assertEqual(P.sanitize_case_text("a <tool_call>{\"x\": 1}" ), "a")
        self.assertEqual(P.sanitize_case_text('a <function=get>secret</function> b'), "a  b")
        self.assertEqual(P.sanitize_case_text("one\n\n\n\ntwo"), "one\n\ntwo")
        self.assertEqual(P.sanitize_case_text("plain text, no tags"), "plain text, no tags")

    def test_evidence_verified_law(self):
        self.assertTrue(P.evidence_verified({"kind": "test", "ref": "pytest x 42 passed"}))
        self.assertTrue(P.evidence_verified({"kind": "test_passed", "ref": "suite green"}))
        self.assertTrue(P.evidence_verified({"kind": "command_exit_0", "ref": "make check -> 0"}))
        self.assertTrue(P.evidence_verified({"kind": "user_confirmed", "ref": "turn 7: user said it worked"}))
        self.assertFalse(P.evidence_verified({"kind": "test"}))                    # no ref
        self.assertFalse(P.evidence_verified({"kind": "test", "ref": "  "}))       # blank ref
        self.assertFalse(P.evidence_verified({"kind": "model_said", "ref": "trust me"}))
        self.assertFalse(P.evidence_verified({"kind": "self_reported", "ref": "tests pass"}))
        self.assertFalse(P.evidence_verified(None))
        self.assertFalse(P.evidence_verified([{"kind": "test", "ref": "x"}]))

    def test_case_and_skill_text_formats(self):
        self.assertEqual(P.case_text("Fix the DB", "queries pass", "rebuilt", "watch locks"),
                         "CASE: Fix the DB -> queries pass\nAPPROACH: rebuilt\nINSIGHT: watch locks")
        self.assertEqual(P.case_text("Fix the DB", "queries pass"), "CASE: Fix the DB -> queries pass")
        self.assertEqual(P.skill_text("fix-index", "Repair it", "when slow",
                                      ["1. stop writers", "- drop cache", "2. rebuild"], "locks first"),
                         "SKILL fix-index: Repair it\nWHEN: when slow\n"
                         "STEPS: 1. stop writers 2. drop cache 3. rebuild\nWHY: locks first")
        # review fix: think/tool noise in name/description is stripped too
        got = P.skill_text("fix <think>x</think>index", "Repair <tool_call>noise", "when slow",
                           ["rebuild"], "")
        self.assertEqual(got.splitlines()[0], "SKILL fix index: Repair")

    def test_cluster_key_names_sources_not_title(self):
        self.assertEqual(P.cluster_key("fw", [3, 1, 3]), P.cluster_key("fw", [1, 3]))
        self.assertNotEqual(P.cluster_key("fw", [1, 3]), P.cluster_key("other", [1, 3]))
        self.assertNotEqual(P.cluster_key("fw", []), P.cluster_key("fw", [1]))

    # ---------------------------------------------------------------- upsert law

    def test_ensure_schema_idempotent(self):
        P.ensure_schema(self.mem.conn)
        P.ensure_schema(self.mem.conn)
        self.assertEqual(self.mem.conn.execute("select count(*) from procedural").fetchone()[0], 0)

    def test_upsert_case_verified_only_from_evidence(self):
        cid = _case(self.mem)
        row = P.upsert(self.mem.conn, memory_id=cid, kind="case", task_intent="Repair the poisoned index",
                       outcome="index rebuilt and queries pass", approach="dropped cache",
                       key_insight="locks serialize", quality=0.9, verified=True, evidence={},
                       file_refs=["./serve/memory.py"], git_sha="abc123")
        self.assertFalse(row["verified"], "a caller flag without evidence never verifies")
        self.assertEqual(row["file_refs"], ["serve/memory.py"])
        self.assertEqual(row["git_sha"], "abc123")

        row = P.upsert(self.mem.conn, memory_id=cid, kind="case", task_intent="Repair the poisoned index",
                       outcome="index rebuilt and queries pass",
                       evidence={"kind": "test", "ref": "pytest serve/test_memory.py 489 passed"})
        self.assertTrue(row["verified"], "valid evidence verifies even when the flag is absent")
        self.assertEqual(row["quality"], 0.5, "re-upsert replaces the descriptive fields wholesale")

    def test_upsert_rejects_mismatch_missing_and_bad_refs(self):
        cid = _case(self.mem)
        sid = _skill(self.mem)
        with self.assertRaises(ValueError):
            P.upsert(self.mem.conn, memory_id=cid, kind="skill", task_intent="x")       # CASE row, skill kind
        with self.assertRaises(ValueError):
            P.upsert(self.mem.conn, memory_id=sid, kind="case", task_intent="x", outcome="y")
        with self.assertRaises(ValueError):
            P.upsert(self.mem.conn, memory_id=999999, kind="case", task_intent="x", outcome="y")
        with self.assertRaises(ValueError):
            P.upsert(self.mem.conn, memory_id=cid, kind="case", task_intent="", outcome="y")
        with self.assertRaises(ValueError):
            P.upsert(self.mem.conn, memory_id=cid, kind="case", task_intent="x", outcome="")
        with self.assertRaises(ValueError):
            P.upsert(self.mem.conn, memory_id=cid, kind="case", task_intent="x", outcome="y",
                     file_refs=["../escape.py"])
        with self.assertRaises(ValueError):
            P.upsert(self.mem.conn, memory_id=cid, kind="case", task_intent="x", outcome="y",
                     file_refs=["/abs/path.py"])
        with self.assertRaises(ValueError):
            P.upsert(self.mem.conn, memory_id=cid, kind="bogus")
        # the shared connection survived every refusal (no poisoned transaction)
        self.assertEqual(self.mem.conn.execute("select 1").fetchone()[0], 1)

    def test_upsert_update_preserves_uses_and_touch_counts(self):
        cid = _case(self.mem)
        P.upsert(self.mem.conn, memory_id=cid, kind="case", task_intent="t", outcome="o")
        self.assertEqual(P.touch_used(self.mem.conn, [cid]), 1)
        self.assertEqual(P.touch_used(self.mem.conn, [cid, 999999]), 1)
        row = P.upsert(self.mem.conn, memory_id=cid, kind="case", task_intent="t2", outcome="o2")
        self.assertEqual(row["uses"], 2)
        self.assertEqual(row["task_intent"], "t2", "uses/last_used survive a re-upsert")
        self.assertIsNotNone(row["last_used"])
        self.assertEqual(P.touch_used(self.mem.conn, []), 0)

    def test_skill_cluster_default_and_by_cluster_active_only(self):
        sid = _skill(self.mem)
        row = P.upsert(self.mem.conn, memory_id=sid, kind="skill", task_intent="fix-index",
                       source_ids=[3, 1, 2], quality=0.8)
        self.assertEqual(row["cluster_key"], P.cluster_key("fw", [1, 2, 3]),
                         "default key names scope + sources")
        self.assertEqual(row["source_ids"], [1, 2, 3])
        found = P.by_cluster(self.mem.conn, row["cluster_key"])
        self.assertEqual(found["memory_id"], sid)
        with self.mem.lock:
            self.mem.conn.execute("update memories set invalid_at = now() where id = %s", (sid,))
            self.mem.conn.commit()
        self.assertIsNone(P.by_cluster(self.mem.conn, row["cluster_key"]),
                          "invalidated rows are not live skills")
        self.assertEqual(P.by_cluster(self.mem.conn, row["cluster_key"], active_only=False)["memory_id"], sid)
        self.assertEqual(P.touch_used(self.mem.conn, [sid]), 0, "an invalidated row cannot accrue uses")

    def test_list_rows_filters_and_for_ids(self):
        cid = _case(self.mem)
        sid = _skill(self.mem)
        P.upsert(self.mem.conn, memory_id=cid, kind="case", task_intent="t", outcome="o",
                 evidence={"kind": "command_exit_0", "ref": "check -> 0"})
        P.upsert(self.mem.conn, memory_id=sid, kind="skill", task_intent="fix-index", source_ids=[cid])
        self.assertEqual(set(P.for_ids(self.mem.conn, [cid, sid])), {cid, sid})
        self.assertEqual(P.for_ids(self.mem.conn, []), {})
        rows = P.list_rows(self.mem.conn, kind="case")
        self.assertEqual([r["memory_id"] for r in rows], [cid])
        self.assertEqual(rows[0]["scope"], "fw")
        self.assertTrue(rows[0]["verified"])
        self.assertEqual(rows[0]["class"], "CASE")
        self.assertEqual([r["memory_id"] for r in P.list_rows(self.mem.conn, verified=True)], [cid])
        self.assertEqual(P.list_rows(self.mem.conn, scope="nowhere"), [])

    def test_cascade_delete_takes_the_side_row(self):
        cid = _case(self.mem)
        P.upsert(self.mem.conn, memory_id=cid, kind="case", task_intent="t", outcome="o")
        with self.mem.lock:
            self.mem.conn.execute("delete from memories where id = %s", (cid,))
            self.mem.conn.commit()
        self.assertIsNone(P.get(self.mem.conn, cid))


if __name__ == "__main__":
    unittest.main()
