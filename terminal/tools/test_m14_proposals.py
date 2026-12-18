#!/usr/bin/env python3
"""tools/test_m14_proposals.py - the pre-registered auto-promotion rules, offline.

    python3 tools/test_m14_proposals.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m14_proposals import classify_proposal, _fetch_all_proposals, store_mismatch


def prop(text, klass="USR", prov=None, evidence=None, scope="fw"):
    return {"id": 1, "kind": "fact", "scope": scope, "status": "proposed",
            "payload": {"text": text, "class": klass, "provenance": prov or {}},
            "evidence": evidence or {}}


class AutoPromotionRules(unittest.TestCase):
    def test_user_stated_decision_with_quote_promotes(self):
        p = prop("The user decided: Postgres is the base of Strata.", "DEC",
                 {"attribution": "user", "source_quote": "decide Postgres is the base",
                  "quote_ok": True, "lane": "fact"})
        self.assertEqual(classify_proposal(p), ("promote", "user-stated decision/taboo"))

    def test_taboo_lane_with_user_quote_promotes(self):
        p = prop("The user never wants the assistant to restart the server.", "USR/TABOO",
                 {"attribution": "user", "source_quote": "never restart the server yourself",
                  "quote_ok": True, "lane": "taboo"})
        self.assertEqual(classify_proposal(p), ("promote", "user-stated decision/taboo"))

    def test_two_turns_promotes_a_plain_fact(self):
        p = prop("The Quillon cache is 64 MB", "TECH",
                 {"attribution": "observed", "lane": "fact"},
                 {"turn_id": 9, "turn_ids": [4, 9]})
        self.assertEqual(classify_proposal(p), ("promote", "seen in >=2 turns"))

    def test_one_observation_holds(self):
        p = prop("The Quillon cache is 64 MB", "TECH",
                 {"attribution": "observed", "lane": "fact"}, {"turn_id": 9, "turn_ids": [9]})
        self.assertEqual(classify_proposal(p)[0], "hold")

    def test_task_state_never_promotes(self):
        p = prop("The user plans to implement the router after rebooting", "DEC",
                 {"attribution": "user", "source_quote": "I plan to implement the router",
                  "quote_ok": True, "lane": "fact"},
                 {"turn_id": 1, "turn_ids": [1, 2]})
        self.assertEqual(classify_proposal(p), ("skip", "task-state"))

    def test_sensitive_never_auto_promotes_even_user_stated_or_repeated(self):
        for text, klass, prov in (
            ("The user voted Green in the last election", "POL",
             {"attribution": "user", "source_quote": "I voted Green", "quote_ok": True}),
            ("The user was diagnosed with cancer", "USR",
             {"attribution": "user", "source_quote": "I was diagnosed with cancer", "quote_ok": True}),
            ("The user's salary is 120k", "USR",
             {"attribution": "observed", "lane": "fact"}),
            ("The user is Catholic", "USR", {"attribution": "observed", "lane": "fact"}),
        ):
            p = prop(text, klass, prov, {"turn_id": 1, "turn_ids": [1, 2, 3]})
            self.assertEqual(classify_proposal(p)[0], "skip", text)
            self.assertTrue(classify_proposal(p)[1].startswith("sensitive:"), text)

    def test_session_lane_and_empty_text_skip(self):
        self.assertEqual(classify_proposal(prop("today we tested the venue", "USR",
                                                {"lane": "session"},
                                                {"turn_id": 1, "turn_ids": [1, 2]})),
                         ("skip", "task-state"))
        self.assertEqual(classify_proposal(prop("Today the user rebooted the box", "USR",
                                                {"lane": "session"},
                                                {"turn_id": 1, "turn_ids": [1, 2]})),
                         ("skip", "session-lane"))
        self.assertEqual(classify_proposal(prop("   ", "USR")), ("skip", "no-text"))

    def test_quote_ok_false_blocks_rule_b(self):
        p = prop("The user decided to retire the router", "DEC",
                 {"attribution": "user", "source_quote": "retire the router", "quote_ok": False})
        self.assertEqual(classify_proposal(p)[0], "hold")

    def test_quote_ok_absent_is_not_grounded(self):
        # item 37: absent quote_ok used to default True - a filer that never verified
        # the quote auto-promoted on DEC. Absent must fail closed.
        p = prop("The user decided to retire the router", "DEC",
                 {"attribution": "user", "source_quote": "retire the router"})
        self.assertEqual(classify_proposal(p)[0], "hold")

    def test_case_one_episode_many_turns_holds(self):
        # item 3: m18 files ONE proposal carrying a whole episode's turn_ids - that
        # list length must not satisfy rule (a).
        p = prop("CASE: fix the pool -> pool tests pass", "",
                 {"lane": "fact"}, {"turn_ids": [10, 11, 12, 13, 14, 15]})
        p["kind"] = "case"
        self.assertEqual(classify_proposal(p)[0], "hold")

    def test_case_two_episodes_promotes(self):
        p = prop("CASE: fix the pool -> pool tests pass", "", {"lane": "fact"},
                 {"turn_ids": [10, 11, 20, 21], "episodes": [[10, 11], [20, 21]], "filings": 2})
        p["kind"] = "case"
        self.assertEqual(classify_proposal(p), ("promote", "seen in >=2 episodes"))

    def test_case_one_explicit_episode_holds(self):
        p = prop("CASE: fix the pool -> pool tests pass", "", {"lane": "fact"},
                 {"turn_ids": [10, 11, 12], "episodes": [[10, 11, 12]], "filings": 1})
        p["kind"] = "case"
        self.assertEqual(classify_proposal(p)[0], "hold")

    def test_separate_duplicate_proposals_promote(self):
        # Two distinct proposal rows, same normalized text: distinct filings.
        a = prop("CASE: fix the pool -> pool tests pass", "", {}, {"turn_ids": [10, 11]})
        a["kind"] = "case"
        b = prop("case: fix the pool pool tests pass", "", {}, {"turn_ids": [20]})
        b["kind"] = "case"
        b["id"] = 2
        act, _why = classify_proposal(a, peers=[a, b])
        self.assertEqual(act, "promote")

    def test_stale_pending_with_two_evidence_observations_promotes(self):
        # item 33: server dedupe never updates the payload, so payload.pending stays
        # True after m12 re-files merged; evidence.memory_ids carries the union.
        p = {"id": 5, "kind": "profile", "scope": "user", "status": "proposed",
             "payload": {"text": "Works nights", "section": "Who", "pending": True,
                         "evidence_ids": [1]},
             "evidence": {"memory_ids": [1, 2], "observations": 2}}
        self.assertEqual(classify_proposal(p), ("promote", "profile: >=2 evidence observations"))

    def test_stale_pending_with_one_observation_still_holds(self):
        p = {"id": 5, "kind": "profile", "scope": "user", "status": "proposed",
             "payload": {"text": "Works nights", "section": "Who", "pending": True,
                         "evidence_ids": [1]},
             "evidence": {"memory_ids": [1]}}
        self.assertEqual(classify_proposal(p)[0], "hold")


class PagingAndStoreGuard(unittest.TestCase):
    def test_fetch_pages_by_offset_until_short_page(self):
        # item 37: the scan used to stop at the newest 200, hiding the older queue.
        allrows = [{"id": i} for i in range(450)]

        def fake_http(url, body):
            off, lim = body.get("offset", 0), body["limit"]
            return 200, {"proposals": allrows[off:off + lim], "counts": {"proposed": 450}}

        rows, counts, st, _ = _fetch_all_proposals("http://x", "", 0, http_fn=fake_http)
        self.assertEqual(st, 200)
        self.assertEqual(len(rows), 450)
        rows, _c, _s, _r = _fetch_all_proposals("http://x", "", 250, http_fn=fake_http)
        self.assertEqual(len(rows), 250)

    def test_explicit_url_and_dir_warns_when_unverifiable(self):
        msg, hard = store_mismatch("http://127.0.0.1:8006", "/tank/store/memory-eval", True, None)
        self.assertFalse(hard)
        self.assertIn("WARNING", msg)

    def test_reported_store_mismatch_is_a_hard_error(self):
        stats = {"memory": {"dir": "/somewhere/else/memory-eval"}}
        msg, hard = store_mismatch("http://127.0.0.1:8006", "/tank/store/memory-eval", True, stats)
        self.assertTrue(hard)
        self.assertIn("/somewhere/else", msg)

    def test_matching_reported_store_is_quiet(self):
        stats = {"dir": "/tank/store/memory-eval"}
        msg, hard = store_mismatch("http://127.0.0.1:8006", "/tank/store/memory-eval", True, stats)
        self.assertEqual((msg, hard), ("", False))


if __name__ == "__main__":
    unittest.main()
