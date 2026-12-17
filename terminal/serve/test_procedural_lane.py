"""Phase 1 (everos-port) integration tests: CASE/SKILL write paths, the gated retrieval
lane, its flag-off byte parity, and the op=case/op=skill HTTP doors. The side-table unit
law lives in test_memory_procedural.py; this file proves the store-level behaviour."""

from __future__ import annotations

import http.client
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve import memory_procedural as P                                      # noqa: E402
from serve.frontend import ChatTemplate                                      # noqa: E402
from serve.memory import MemoryService, service_from_config, tool_remember   # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

TEST_EVIDENCE = {"kind": "test", "ref": "pytest tools/test_pool.py 12 passed"}


def make_case(mem, scope="fw", intent="Repair the poisoned zygost index",
              outcome="index rebuilt and the timing query passes", verified=True):
    return mem.remember_case(
        scope=scope, task_intent=intent, outcome=outcome,
        approach="dropped the stale cache then rebuilt the index", key_insight="locks serialize the rebuild",
        quality=0.9, evidence=TEST_EVIDENCE if verified else {},
        file_refs=["serve/memory.py"], git_sha="abc123")


def make_skill(mem, scope="fw", source_ids=(), name="fix-the-zygost-index"):
    return mem.remember_skill(
        scope=scope, name=name, description="Repair a poisoned zygost index",
        trigger="the timing query stalls after a crash",
        steps=["stop the writers", "drop the stale cache", "rebuild the index",
               "verify with EXPLAIN ANALYZE"],
        key_insight="locks serialize the rebuild", source_ids=source_ids, quality=0.85)


class WritePaths(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_remember_case_writes_row_and_side_together(self):
        out = make_case(self.mem)
        self.assertTrue(out["procedural_attached"], out)
        self.assertTrue(out["procedural"]["verified"])
        self.assertEqual(out["procedural"]["file_refs"], ["serve/memory.py"])
        with self.mem.lock:
            row = self.mem.conn.execute(
                "select class, text, source from memories where id=%s", (out["id"],)).fetchone()
            self.mem.conn.commit()
        self.assertEqual(row[0], "CASE")
        self.assertTrue(row[1].startswith("CASE: Repair the poisoned zygost index ->"), row[1])

    def test_unverified_case_can_exist_but_flag_alone_never_verifies(self):
        out = make_case(self.mem, verified=False)
        self.assertTrue(out["procedural_attached"])
        self.assertFalse(out["procedural"]["verified"])

    def test_bad_case_writes_nothing(self):
        before = self.mem.stats()["memories"]
        with self.assertRaises(ValueError):
            self.mem.remember_case(scope="fw", task_intent="x", outcome="")
        with self.assertRaises(ValueError):
            self.mem.remember_case(scope="fw", task_intent="", outcome="y")
        self.assertEqual(self.mem.stats()["memories"], before, "no orphan CASE row landed")

    def test_think_noise_is_stripped_from_case_fields(self):
        out = self.mem.remember_case(
            scope="fw", task_intent="Fix it <think>secret plan</think> now", outcome="it works")
        self.assertNotIn("secret", out["procedural"]["task_intent"])
        with self.mem.lock:
            text = self.mem.conn.execute(
                "select text from memories where id=%s", (out["id"],)).fetchone()[0]
            self.mem.conn.commit()
        self.assertNotIn("secret", text)

    def test_remember_skill_rename_updates_never_duplicates(self):
        ids = [make_case(self.mem, intent=f"Repair zygost case {i}")["id"] for i in range(3)]
        first = make_skill(self.mem, source_ids=ids)
        self.assertFalse(first["updated"])
        renamed = make_skill(self.mem, source_ids=list(reversed(ids)), name="zygost-index-repair")
        self.assertTrue(renamed["updated"], renamed)
        self.assertEqual(renamed["cluster_key"], first["cluster_key"],
                         "the key names the source cases, so a rename keeps it")
        self.assertNotEqual(renamed["id"], first["id"], "the rename supersedes, it does not edit in place")
        st = self.mem.stats()["procedural"]
        self.assertEqual(st["skills"], 1, "exactly one active skill after the rename")
        side = P.by_cluster(self.mem.conn, first["cluster_key"])
        self.assertEqual(side["memory_id"], renamed["id"])
        self.assertEqual(side["task_intent"], "zygost-index-repair")

    def test_tool_remember_structured_case_verifies_from_evidence_only(self):
        out = tool_remember(self.mem, {
            "class": "CASE", "task_intent": "Repair the pool", "outcome": "pool tests pass",
            "approach": "restarted the writer", "verification": dict(TEST_EVIDENCE),
        }, "fw", {"scope": "fw", "user": "we repaired the pool", "user_all": "we repaired the pool"})
        self.assertTrue(out["ok"], out)
        stored = json.loads(out["text"])
        self.assertTrue(stored["verified"], stored)
        row = P.get(self.mem.conn, stored["id"])
        self.assertIsNotNone(row)
        self.assertTrue(row["verified"])

        out2 = tool_remember(self.mem, {
            "class": "CASE", "task_intent": "Repair the cache", "outcome": "cache warm again",
        }, "fw", {"scope": "fw", "user": "x", "user_all": "x"})
        self.assertTrue(out2["ok"], out2)
        self.assertFalse(json.loads(out2["text"])["verified"],
                         "no verification evidence -> unverified, however good the outcome sounds")


class RetrievalLane(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name, recall_limit=8, max_block_chars=6000)
        self.case_ids = [make_case(self.mem, intent=f"Repair the poisoned zygost index variant {i}")
                         ["id"] for i in range(3)]
        self.skill = make_skill(self.mem, source_ids=self.case_ids)
        self.mem.remember("The user prefers tabs over spaces in Go files", scope="fw", klass="USR/PREF")
        self.mem.remember("zygost timing query stall note for the index", scope="fw", klass="MEM")
        self.q = "the timing query stalls after a crash, how do I rebuild the zygost index"

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_flag_off_is_byte_identical_and_unmarked(self):
        hits = self.mem.search(self.q, scope="fw", limit=8)
        self.assertTrue(hits)
        for h in hits:
            self.assertNotIn("procedural_kind", h)
            self.assertNotIn("procedural", h)
        self.mem._blocks.clear()
        block, _shown, _q = self.mem.block_for(
            [{"role": "user", "content": self.q}], "fw")
        self.assertNotIn("[skill]", block or "")

    def test_lane_on_surfaces_skill_first_and_marks_it(self):
        self.mem.procedural = True
        hits = self.mem.search(self.q, scope="fw", limit=8)
        self.assertEqual(hits[0]["id"], self.skill["id"], "the skill takes the lane's front slot")
        self.assertEqual(hits[0]["procedural_kind"], "skill")
        self.assertIn("source_ids", hits[0]["procedural"])
        self.assertEqual(hits[0]["procedural"]["source_ids"], sorted(self.case_ids))
        # credited search accrued a use on the shown skill
        side = P.get(self.mem.conn, self.skill["id"])
        self.assertGreaterEqual(side["uses"], 1)

    def test_kind_filter_restricts_and_scope_isolates(self):
        self.mem.procedural = True
        skill_hits = self.mem.search(self.q, scope="fw", limit=8, kind="skill")
        self.assertTrue(skill_hits)
        self.assertTrue(all(h["id"] == self.skill["id"] for h in skill_hits))
        case_hits = self.mem.search("zygost index rebuild locks", scope="fw", limit=8, kind="case")
        self.assertTrue(case_hits)
        self.assertTrue(all(h["procedural_kind"] == "case" for h in case_hits))
        other = self.mem.search(self.q, scope="elsewhere", limit=8, kind="skill")
        self.assertEqual(other, [], "a skill in another scope never crosses the wall")

    def test_kind_filter_holds_when_the_lane_finds_nothing(self):
        self.mem.procedural = True
        hits = self.mem.search("tabs spaces Go files indentation", scope="fw", limit=8,
                               kind="skill")
        self.assertEqual(hits, [], "kind=skill must never return ordinary facts")

    def test_kind_filter_holds_with_zero_lane_limit(self):
        self.mem.procedural = True
        self.mem.procedural_limit = 0
        hits = self.mem.search(self.q, scope="fw", limit=8, kind="skill")
        self.assertTrue(hits, "the skill itself is in the main pool and kind must keep it")
        self.assertTrue(all(h["id"] == self.skill["id"] for h in hits), hits)

    def test_block_renders_skill_prefix_with_separate_budget(self):
        self.mem.procedural = True
        self.mem._blocks.clear()
        block, shown, _q = self.mem.block_for([{"role": "user", "content": self.q}], "fw")
        self.assertIn("[skill]", block)
        ids = [h["id"] for h in shown]
        self.assertIn(self.skill["id"], ids)
        # a one-char procedural budget shows NO procedure but keeps the facts
        self.mem.procedural_chars = 1
        self.mem._blocks.clear()
        hits = self.mem.search(self.q, scope="fw", limit=8)
        rendered, shown2 = self.mem._render_block(hits, 6000, "fw", query=self.q,
                                                  procedural_budget=1)
        self.assertNotIn("[skill]", rendered)
        self.assertTrue(shown2, "facts still render when the procedure budget refuses the skill")
        self.assertNotIn(self.skill["id"], [h["id"] for h in shown2])

    def test_config_plumbing(self):
        svc = service_from_config(os.path.join(self.tmp.name, "cfg"),
                                  {"procedural": True, "skill_weight": 0.9, "case_weight": 0.4,
                                   "procedural_limit": 3, "procedural_chars": 2222})
        try:
            self.assertTrue(svc.procedural)
            self.assertEqual(svc.skill_weight, 0.9)
            self.assertEqual(svc.procedural_limit, 3)
            self.assertEqual(svc.stats()["procedural"]["chars"], 2222)
        finally:
            svc.close()


class HttpDoors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "the mock answer", max_context=131072)
        self.svc = Service(self.engine, self.tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.memory = MemoryService(self.tmp.name, tool=True)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.memory.close()
        self.tmp.cleanup()

    def post(self, **body):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/memory", json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read().decode()
        conn.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data

    def test_op_case_and_op_skill_roundtrip_and_menu(self):
        st, body = self.post(op="case", scope="fw", task_intent="Repair the zygost index",
                             outcome="index rebuilt", evidence=dict(TEST_EVIDENCE), quality=0.9)
        self.assertEqual(st, 200, body)
        self.assertTrue(body["procedural_attached"], body)
        self.assertTrue(body["procedural"]["verified"])
        cid = body["id"]
        st, body = self.post(op="case", scope="fw", task_intent="x", outcome="")
        self.assertEqual(st, 400, "a case without an outcome is refused whole")
        st, body = self.post(op="skill", scope="fw", name="fix-zygost", trigger="stalls",
                             steps=["rebuild"], source_ids=[cid])
        self.assertEqual(st, 200, body)
        self.assertFalse(body["updated"])
        st, body = self.post(op="skill", scope="fw", name="fix-zygost-v2", trigger="stalls",
                             steps=["rebuild", "verify"], source_ids=[cid])
        self.assertEqual(st, 200, body)
        self.assertTrue(body["updated"], "same sources -> same cluster -> rename updates")
        st, body = self.post(op="nope")
        self.assertEqual(st, 400)
        self.assertIn('"case"', body["error"]["message"])
        self.assertIn('"skill"', body["error"]["message"])

    def test_proposed_case_promotes_with_its_side_row(self):
        st, body = self.post(op="propose", kind="case", scope="fw",
                             payload={"task_intent": "Repair the zygost index",
                                      "outcome": "index rebuilt and queries pass",
                                      "evidence": dict(TEST_EVIDENCE), "quality": 0.9},
                             evidence={"turn_id": 7})
        self.assertEqual(st, 200, body)
        pid = body["proposal"]["id"]
        st, body = self.post(op="promote", id=pid)
        self.assertEqual(st, 200, body)
        mid = body["proposal"]["memory_id"]
        side = P.get(self.svc.memory.conn, mid)
        self.assertIsNotNone(side, "promotion landed the side row too")
        self.assertEqual(side["kind"], "case")
        self.assertTrue(side["verified"])


if __name__ == "__main__":
    unittest.main()
