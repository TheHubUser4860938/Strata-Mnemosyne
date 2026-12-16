#!/usr/bin/env python3
"""tools/test_m14_proposals.py - the pre-registered auto-promotion rules, offline.

    python3 tools/test_m14_proposals.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m14_proposals import classify_proposal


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


if __name__ == "__main__":
    unittest.main()
