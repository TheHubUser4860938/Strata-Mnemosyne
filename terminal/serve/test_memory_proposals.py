"""Tests for the memory proposals quarantine table."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest

from serve.memory_proposals import (
    counts,
    decide,
    ensure_schema,
    expire_old,
    list_proposals,
    normalize,
    propose,
)
from serve.test_memory import MemoryService


class TestMemoryProposals(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemoryService(self.tmp)
        ensure_schema(self.mem.conn)

    def tearDown(self):
        self.mem.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    @property
    def conn(self):
        return self.mem.conn

    def test_ensure_schema_idempotent(self):
        ensure_schema(self.conn)
        self.assertEqual(self.conn.execute("select count(*) from proposals").fetchone()[0], 0)

    def test_normalize(self):
        self.assertEqual(normalize("  Hello, World!  "), "hello world")
        self.assertEqual(normalize("FOO--bar"), "foo bar")
        self.assertEqual(normalize("a  b   c"), "a b c")

    def test_propose_insert_and_validation(self):
        res = propose(self.conn, "fact", "s1", {"text": "hello"}, {"src": "x"}, 0.9, "note")
        self.assertFalse(res["deduped"])
        self.assertEqual(res["status"], "proposed")
        self.assertIsInstance(res["id"], int)

        with self.assertRaises(ValueError):
            propose(self.conn, "bogus", "s1", {"text": "x"})
        with self.assertRaises(ValueError):
            propose(self.conn, "fact", "s1", {})
        with self.assertRaises(ValueError):
            propose(self.conn, "fact", "s1", {"text": "x"}, confidence="abc")

        propose(self.conn, "fact", "s1", {"text": "clamp"}, confidence=5.0)
        confs = {r["payload"]["text"]: r["confidence"] for r in list_proposals(self.conn, status=None)}
        self.assertEqual(confs["clamp"], 1.0)

    def test_dedupe_same_normalized_text(self):
        propose(self.conn, "fact", "s", {"text": "Hello World"}, {"a": 1, "turn_id": 5})
        res = propose(self.conn, "fact", "s", {"text": "hello   world!"}, {"b": 2, "turn_id": 9})
        self.assertTrue(res["deduped"])
        rows = list_proposals(self.conn, status=None)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["evidence"]["a"], 1)
        self.assertEqual(rows[0]["evidence"]["b"], 2)
        self.assertEqual(rows[0]["evidence"]["turn_id"], 9)
        self.assertEqual(rows[0]["evidence"]["turn_ids"], [5, 9],
                         "distinct turns accumulate for rule (a)")
        res = propose(self.conn, "fact", "s", {"text": "HELLO world"}, {"turn_id": 5})
        self.assertTrue(res["deduped"])
        self.assertEqual(self.conn.execute("select evidence->'turn_ids' from proposals").fetchone()[0],
                         [5, 9])

    def test_dedupe_different_scope_kind(self):
        propose(self.conn, "fact", "s1", {"text": "same"})
        propose(self.conn, "fact", "s2", {"text": "same"})
        propose(self.conn, "case", "s1", {"text": "same"})
        self.assertEqual(len(list_proposals(self.conn, status=None)), 3)

    def test_list_filters_order_limit_json(self):
        propose(self.conn, "fact", "s1", {"text": "one"})
        propose(self.conn, "case", "s2", {"text": "two"})
        propose(self.conn, "fact", "s1", {"text": "three"})

        self.assertTrue(all(r["kind"] == "fact" for r in list_proposals(self.conn, kind="fact")))
        self.assertTrue(all(r["scope"] == "s1" for r in list_proposals(self.conn, scope="s1")))

        rows = list_proposals(self.conn, status=None)
        self.assertEqual(rows[0]["payload"]["text"], "three")
        self.assertEqual(len(list_proposals(self.conn, limit=2)), 2)
        self.assertEqual(len(list_proposals(self.conn, limit=1000)), 3)

        blob = json.dumps(rows)
        self.assertTrue(blob)
        for r in rows:
            self.assertIn("T", r["created_at"])

    def test_decide(self):
        pid = propose(self.conn, "fact", "s", {"text": "decide me"})["id"]
        self.assertEqual(decide(self.conn, pid, "approved", "ok"),
                         {"id": pid, "status": "approved", "changed": True})
        out2 = decide(self.conn, pid, "rejected")
        self.assertFalse(out2["changed"])
        self.assertEqual(out2["status"], "approved")
        out3 = decide(self.conn, 999999, "approved")
        self.assertFalse(out3["changed"])
        self.assertIsNone(out3["status"])
        with self.assertRaises(ValueError):
            decide(self.conn, pid, "expired")

    def test_expire_old(self):
        pid = propose(self.conn, "fact", "s", {"text": "old"})["id"]
        self.conn.execute("update proposals set created_at = now() - interval '40 days' where id = %s", (pid,))
        self.conn.commit()
        pid2 = propose(self.conn, "fact", "s", {"text": "old approved"})["id"]
        decide(self.conn, pid2, "approved")
        self.conn.execute("update proposals set created_at = now() - interval '40 days' where id = %s", (pid2,))
        self.conn.commit()

        self.assertEqual(expire_old(self.conn, days=30), 1)
        by_text = {r["payload"]["text"]: r for r in list_proposals(self.conn, status=None)}
        self.assertEqual(by_text["old"]["status"], "expired")
        self.assertEqual(by_text["old approved"]["status"], "approved")

    def test_counts(self):
        propose(self.conn, "fact", "s", {"text": "a"})
        propose(self.conn, "case", "s", {"text": "b"})
        pid = propose(self.conn, "skill", "s", {"text": "c"})["id"]
        decide(self.conn, pid, "approved")
        c = counts(self.conn)
        self.assertEqual(c["proposed"], 2)
        self.assertEqual(c["approved"], 1)
        self.assertEqual(c["rejected"], 0)
        self.assertEqual(c["expired"], 0)
        self.assertEqual(c["by_kind"], {"fact": 1, "case": 1, "skill": 1, "profile": 0})


if __name__ == "__main__":
    unittest.main()
