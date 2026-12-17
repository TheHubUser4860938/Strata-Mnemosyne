"""Phase 2.1/2.2 tests: reflection parsing law, pending accumulation, proposal-only
filing, profile page merge/promotion, and m14's profile auto-promote rules."""

from __future__ import annotations

import http.client
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import m12_reflect as R                                             # noqa: E402
from m14_proposals import classify_proposal                        # noqa: E402
from serve.frontend import ChatTemplate                            # noqa: E402
from serve.memory import MemoryService                             # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

FACTS = {1, 2, 3}
CASES = {10, 11, 12}


def reflection(**over):
    doc = {"profile_items": [], "pending": [], "do_not_record": [], "skill_updates": []}
    doc.update(over)
    return json.dumps(doc)


class ParseReflection(unittest.TestCase):
    def parse(self, text):
        return R.parse_reflection(text, FACTS, CASES)

    def test_explicit_profile_kept_sensitive_dropped(self):
        out = self.parse(reflection(profile_items=[
            {"section": "Standing preferences", "kind": "explicit_info",
             "text": "Prefers tabs in Go files", "evidence_ids": [1]},
            {"section": "Who", "kind": "explicit_info",
             "text": "The user is a practising Catholic", "evidence_ids": [2]},
        ]))
        self.assertEqual(len(out["profile"]), 1)
        self.assertEqual(out["dropped_sensitive"], 1)

    def test_implicit_trait_needs_two_observations(self):
        one = self.parse(reflection(profile_items=[
            {"section": "Who", "kind": "implicit_traits", "text": "Works nights",
             "evidence_ids": [1]}]))
        self.assertEqual(one["profile"], [])
        self.assertEqual(len(one["pending"]), 1)
        two = self.parse(reflection(profile_items=[
            {"section": "Who", "kind": "implicit_traits", "text": "Works nights",
             "evidence_ids": [1, 2]}]))
        self.assertEqual(len(two["profile"]), 1)

    def test_evidence_law_and_shape_refusals(self):
        # review fix (live run): a hallucinated evidence id drops ONLY its item, counted -
        # one bad id must not zero a whole weekly reflection.
        out = self.parse(reflection(profile_items=[
            {"section": "Who", "kind": "explicit_info", "text": "x", "evidence_ids": [99]},
            {"section": "Who", "kind": "explicit_info", "text": "y", "evidence_ids": [1]}]))
        self.assertEqual([i["text"] for i in out["profile"]], ["y"])
        self.assertEqual(out["dropped_evidence"], 1)
        out = self.parse(reflection(profile_items=[
            {"section": "Who", "kind": "explicit_info", "text": "x", "evidence_ids": []}]))
        self.assertEqual(out["profile"], [])
        self.assertEqual(out["dropped_evidence"], 1)
        with self.assertRaises(ValueError):      # bad section
            self.parse(reflection(profile_items=[
                {"section": "Secrets", "kind": "explicit_info", "text": "x", "evidence_ids": [1]}]))

    def test_sparsity_caps_enforced(self):
        items = [{"section": "Who", "kind": "explicit_info", "text": f"trait {i}",
                  "evidence_ids": [1]} for i in range(25)]
        out = self.parse(reflection(profile_items=items))
        self.assertEqual(len(out["profile"]), 10)
        self.assertEqual(out["dropped_cap"], 15)

    def test_do_not_record_keeps_sensitive_topic(self):
        out = self.parse(reflection(do_not_record=[
            {"text": "home address and religion", "evidence_ids": [1]}]))
        self.assertEqual(len(out["do_not_record"]), 1)
        self.assertEqual(out["dropped_sensitive"], 0)

    def test_do_not_record_requires_explicit_request_in_evidence(self):
        # the live-precision fix: sensitive facts merely existing is NOT a DNR request
        out = R.parse_reflection(
            reflection(do_not_record=[{"text": "religion", "evidence_ids": [1]}]),
            FACTS, CASES, evidence_texts={1: "The user is a practising Catholic"})
        self.assertEqual(out["do_not_record"], [])
        self.assertEqual(out["dropped_evidence"], 1)
        out = R.parse_reflection(
            reflection(do_not_record=[{"text": "home address", "evidence_ids": [1]}]),
            FACTS, CASES, evidence_texts={1: "The user said: do not record my home address"})
        self.assertEqual(len(out["do_not_record"]), 1)

    def test_bad_skill_update_refuses_whole_reflection(self):
        with self.assertRaises(ValueError):
            self.parse(reflection(skill_updates=[
                {"name": "x", "description": "d", "trigger": "t", "steps": ["s"],
                 "source_ids": [10, 11, 99], "confidence": 0.5}]))


class MergePendingAndPropose(unittest.TestCase):
    def test_merge_pending_unions_evidence_across_runs(self):
        existing = [{"text": "Works nights", "section": "Who", "item_kind": "implicit_traits",
                     "pending": True, "evidence_ids": [1]}]
        merged = R.merge_pending(existing, {"text": "works  nights", "evidence_ids": [2]})
        self.assertEqual(merged["evidence_ids"], [1, 2])
        self.assertEqual(merged["kind"], "implicit_traits")

    def test_propose_all_files_proposals_only_and_honors_pending(self):
        sent = []

        def fake_post(body):
            sent.append(body)
            return {"proposal": {"id": len(sent)}}

        cases_by_id = {10: {"scope": "fw"}, 11: {"scope": "fw"}, 12: {"scope": "other"}}
        parsed = {
            "profile": [{"text": "Prefers tabs", "section": "Standing preferences",
                         "kind": "explicit_info", "evidence_ids": [1]}],
            "pending": [{"text": "Works nights", "section": "Who", "kind": "implicit_traits",
                         "evidence_ids": [2]}],
            "do_not_record": [{"text": "home address", "evidence_ids": [1]}],
            "skill_updates": [
                {"name": "fix-x", "description": "d", "trigger": "t", "steps": ["s1"],
                 "key_insight": "", "confidence": 0.7, "source_ids": [10, 11, 12]}],
            "dropped_sensitive": 0,
        }
        results = R.propose_all("http://unused", parsed, cases_by_id, post_fn=fake_post,
                                today="2026-12-16")
        self.assertEqual(len(sent), 3, sent)
        self.assertTrue(all(b["op"] == "propose" for b in sent))
        self.assertEqual([b["kind"] for b in sent], ["profile", "profile", "profile"])
        self.assertTrue(sent[1]["payload"]["pending"], "one observation stays pending")
        self.assertEqual(sent[1]["payload"]["observations"], 1)
        self.assertEqual(results[-1].get("skipped"), "mixed-scope sources",
                         "the mixed-scope skill update was skipped, not filed")

    def test_merged_pending_sends_union_in_evidence(self):
        # item 33 client side: server dedupe never updates the payload, so the merged
        # union must ride evidence.memory_ids + observations (m14 trusts >=2 there).
        sent = []
        parsed = {"profile": [], "pending": [{"text": "Works nights", "section": "Who",
                                               "kind": "implicit_traits", "evidence_ids": [2]}],
                  "do_not_record": [], "skill_updates": [], "dropped_sensitive": 0}
        existing = [{"text": "Works nights", "section": "Who", "item_kind": "implicit_traits",
                     "pending": True, "evidence_ids": [1]}]
        R.propose_all("http://unused", parsed, {}, existing_pending=existing,
                      post_fn=lambda b: sent.append(b) or {})
        self.assertEqual(sent[0]["evidence"]["memory_ids"], [1, 2])
        self.assertEqual(sent[0]["evidence"]["observations"], 2)
        self.assertEqual(sent[0]["payload"]["evidence_ids"], [1, 2])

    def test_pending_with_two_observations_files_as_profile(self):
        sent = []
        parsed = {"profile": [], "pending": [{"text": "Works nights", "section": "Who",
                                              "kind": "implicit_traits", "evidence_ids": [2]}],
                  "do_not_record": [], "skill_updates": [], "dropped_sensitive": 0}
        existing = [{"text": "Works nights", "section": "Who", "item_kind": "implicit_traits",
                     "pending": True, "evidence_ids": [1]}]
        R.propose_all("http://unused", parsed, {}, existing_pending=existing,
                      post_fn=lambda b: sent.append(b) or {})
        self.assertNotIn("pending", sent[0]["payload"])
        self.assertEqual(sent[0]["payload"]["observations"], 2)


class LoadInputs(unittest.TestCase):
    def test_sensitive_facts_never_enter_the_prompt_inputs(self):
        tmp = tempfile.TemporaryDirectory()
        mem = MemoryService(tmp.name)
        try:
            mem.remember("The user prefers tabs over spaces", scope="user", klass="USR/PREF")
            mem.remember("The user is a practising Catholic", scope="user", klass="USR")
            mem.remember_case(scope="fw", task_intent="Fix the pool", outcome="pool works",
                              evidence={"kind": "test", "ref": "pool tests pass"})
            inputs = R.load_inputs(mem.conn)
            texts = [f["text"] for f in inputs["facts"]]
            self.assertTrue(any("tabs" in t for t in texts), texts)
            self.assertFalse(any("Catholic" in t for t in texts), "sensitive fact leaked into inputs")
            self.assertEqual(len(inputs["cases"]), 1)
        finally:
            mem.close()
            tmp.cleanup()

    def test_sensitive_cases_never_enter_the_prompt_inputs(self):
        # item 32: the docstring promised the gate on procedural text too; the code
        # only filtered facts. A sensitive outcome must not reach CASES either.
        tmp = tempfile.TemporaryDirectory()
        mem = MemoryService(tmp.name)
        try:
            mem.remember_case(scope="fw", task_intent="Fix the pool",
                              outcome="pool works", evidence={"kind": "test", "ref": "pool tests pass"})
            mem.remember_case(scope="fw", task_intent="Arrange the parish rota",
                              outcome="the user is a practising Catholic and confirmed the rota",
                              evidence={"kind": "user_confirmed", "ref": "user confirmed the rota"})
            inputs = R.load_inputs(mem.conn)
            case_texts = [c["outcome"] for c in inputs["cases"]]
            self.assertTrue(any("pool works" in t for t in case_texts), case_texts)
            self.assertFalse(any("Catholic" in t for t in case_texts),
                             "sensitive case leaked into inputs")
        finally:
            mem.close()
            tmp.cleanup()


class ProfilePage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_merge_sections_order_idempotency_and_source_union(self):
        self.mem.merge_profile_item("Standing preferences", "Prefers tabs in Go", [7])
        out = self.mem.merge_profile_item("Who", "Builds database tooling", [3])
        answer = self.mem.page(name="profile")["page"]["answer"]
        self.assertLess(answer.index("## Who"), answer.index("## Standing preferences"))
        self.assertIn("- Prefers tabs in Go (evidence: 7)", answer)
        self.assertEqual(self.mem.page(name="profile")["page"]["source"], [3, 7])
        rev = self.mem.page(name="profile")["page"]["rev"]
        again = self.mem.merge_profile_item("Standing preferences", "Prefers tabs in Go", [7])
        self.assertFalse(again["changed"])
        self.assertEqual(self.mem.page(name="profile")["page"]["rev"], rev,
                         "re-merging the same bullet does not churn the page")
        with self.assertRaises(ValueError):
            self.mem.merge_profile_item("Secrets", "x")

    def test_m14_profile_rules(self):
        base = {"kind": "profile", "payload": {"text": "Prefers tabs", "section": "Standing preferences",
                                               "evidence_ids": [1, 2]},
                "evidence": {"memory_ids": [1, 2]}}
        self.assertEqual(classify_proposal(base)[0], "promote")
        pending = {"kind": "profile", "payload": {**base["payload"], "pending": True},
                   "evidence": {"memory_ids": [1]}}
        self.assertEqual(classify_proposal(pending)[0], "hold")
        dnr = {"kind": "profile", "payload": {"text": "home address", "section": "Do not record",
                                              "evidence_ids": [1]},
               "evidence": {"memory_ids": [1]}}
        self.assertEqual(classify_proposal(dnr)[0], "hold")


class HttpProfilePromote(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "the mock answer", max_context=131072)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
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

    def test_profile_promotion_merges_without_a_memory_row(self):
        before = self.svc.memory.stats()["facts"]
        st, body = self.post(op="propose", kind="profile", scope="user",
                             payload={"text": "Prefers tabs in Go files",
                                      "section": "Standing preferences", "item_kind": "explicit_info",
                                      "evidence_ids": [11]},
                             evidence={"memory_ids": [11]})
        self.assertEqual(st, 200, body)
        pid = body["proposal"]["id"]
        st, body = self.post(op="promote", id=pid)
        self.assertEqual(st, 200, body)
        self.assertTrue(body["proposal"]["profile_changed"], body)
        self.assertEqual(self.svc.memory.stats()["facts"], before,
                         "a profile promotion writes a page, not a fact row")
        page = self.svc.memory.page(name="profile")["page"]
        self.assertIn("Prefers tabs in Go files (evidence: 11)", page["answer"])
        self.assertEqual(page["source"], [11])

    def test_sensitive_profile_item_refuses_promotion(self):
        st, body = self.post(op="propose", kind="profile", scope="user",
                             payload={"text": "The user is a practising Catholic",
                                      "section": "Who", "evidence_ids": [1]})
        pid = body["proposal"]["id"]
        st, body = self.post(op="promote", id=pid)
        self.assertEqual(st, 400, body)


if __name__ == "__main__":
    unittest.main()
