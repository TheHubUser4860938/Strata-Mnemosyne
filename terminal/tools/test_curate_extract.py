#!/usr/bin/env python3
"""tools/test_curate_extract.py - the ATTR/QUOTE extractor honesty (audit 09 finding 4,
Grok Q3 spec, 2026-10-18). Pure parse + grounding law: no engine, no store, no GPU.

    python3 tools/test_curate_extract.py

The exhibit is the live laundering this change exists to stop: a voting-rights position
harvested from a debate turn and stored as "the user believes X". Every string below is
real or modeled on real; TURN_* is the exhibit shape.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curate_loop
from curate_loop import (parse_extract_line, extract_lines, fact_class, _state_pick, state_text,
                         EXTRACT_PROMPT, EXTRACT_PROMPT_UNDATED)

TURN_U = ("we replayed the debate clip in class - Maria argued that women should not "
          "have the right to vote, and the room pushed back hard")
TURN_A = "Noted: Maria's position was anti-suffrage; the class disagreed."


class ExtractHonesty(unittest.TestCase):
    NEW = ("FACT: Maria argued against women's suffrage in the class debate || "
           "PROBE: what did Maria argue in the class debate? || GOLD: against women's "
           "suffrage || SCOPE: project || ATTR: attributed || "
           "QUOTE: Maria argued that women should not have the right to vote")

    def test_new_line_parses_with_attribution_and_verbatim_quote(self):
        c = parse_extract_line(self.NEW, TURN_U, TURN_A)
        self.assertIsNotNone(c)
        self.assertEqual(c["attr"], "attributed")
        self.assertTrue(c["quote_ok"], "the quote is a contiguous span of the turn")

    def test_attributed_never_becomes_a_belief(self):
        c = parse_extract_line(self.NEW, TURN_U, TURN_A)
        self.assertNotEqual(c["attr"], "user", "a discussed position is not a held belief")

    def test_user_attr_without_a_matching_quote_is_demoted(self):
        ln = ("FACT: the user believes women should not have the right to vote || "
              "PROBE: what does the user believe about voting? || GOLD: against suffrage || "
              "SCOPE: user || ATTR: user || QUOTE: the user firmly believes in no votes for women")
        c = parse_extract_line(ln, TURN_U, TURN_A)   # the quote is a PARAPHRASE of Maria's words
        self.assertFalse(c["quote_ok"], "the model's rewrite is not a contiguous span")
        self.assertEqual(c["attr"], "unverified", "ATTR=user without grounding loses the claim")

    def test_old_format_still_parses_honestly(self):
        ln = ("FACT: the box runs Strata on one RTX card || PROBE: what hardware runs Strata? || "
              "GOLD: one RTX card || SCOPE: project")
        c = parse_extract_line(ln, "the box runs Strata on one RTX card", "ok")
        self.assertIsNotNone(c, "pre-ATTR lines must not start vanishing from the queue")
        self.assertEqual(c["attr"], "unverified")
        self.assertFalse(c["quote_ok"])

    def test_garbled_attr_falls_to_unverified(self):
        ln = self.NEW.replace("ATTR: attributed", "ATTR: probably")
        c = parse_extract_line(ln, TURN_U, TURN_A)
        self.assertEqual(c["attr"], "unverified")

    def test_idk_gold_still_dies(self):
        ln = ("FACT: the flibber reads torque || PROBE: what does the flibber read? || "
              "GOLD: idk || SCOPE: project || ATTR: user || QUOTE: the flibber reads torque")
        self.assertIsNone(parse_extract_line(ln, "the flibber reads torque", "x"))

    def test_assistant_side_quote_never_becomes_a_user_belief(self):
        # Grok round-3 Q1a: the soul speaks, the soul speaks gets journaled, the journaled
        # soul gets re-extracted - and a quote from the ASSISTANT side of the turn is not
        # the user's words no matter how verbatim it is.
        ln = ("FACT: the assistant insists the apparatus is not the text || "
              "PROBE: what does the assistant insist about texts? || GOLD: the apparatus "
              "is not the text || SCOPE: project || ATTR: user || "
              "QUOTE: the apparatus is not the text")
        c = parse_extract_line(ln, "please log my standing rule about quotes",
                               "Understood: the apparatus is not the text.")
        self.assertEqual(c["quote_side"], "assistant", "the span is real but it is the agent's own line")
        self.assertEqual(c["attr"], "unverified", "ATTR=user loses the claim on the side check")
        # the same span under observed is honest - it IS behavior the conversation shows
        ln2 = ln.replace("ATTR: user", "ATTR: observed")
        c2 = parse_extract_line(ln2, "please log my standing rule about quotes",
                                "Understood: the apparatus is not the text.")
        self.assertEqual(c2["attr"], "observed")
        self.assertEqual(c2["quote_side"], "assistant")

    def test_user_attr_with_verbatim_quote_survives(self):
        ln = ("FACT: the owner reboots the box personally || PROBE: who reboots the box? || "
              "GOLD: the owner || SCOPE: user || ATTR: user || "
              "QUOTE: I always reboot it myself")
        c = parse_extract_line(ln, "I always reboot it myself, never you", "ok")
        self.assertTrue(c["quote_ok"])
        self.assertEqual(c["attr"], "user")

    def test_a_user_stated_name_the_user_never_said_is_flagged_ungrounded(self):
        """The Dustin leak on the sweep path: parse carries the deterministic
        verdict (memory_gate.ungrounded_names against the TURN's user text), and
        the extraction loop skips attr=user candidates carrying it."""
        ln = ("FACT: Dustin prefers tabs over spaces || PROBE: what does Dustin prefer? || "
              "GOLD: tabs || SCOPE: user || ATTR: user || QUOTE: I prefer tabs")
        c = parse_extract_line(ln, "I prefer tabs over spaces", "noted")
        self.assertIsNotNone(c)
        self.assertEqual(c["ungrounded_names"], ["Dustin"])
        grounded = parse_extract_line(
            ln.replace("Dustin prefers", "Eugene prefers"),
            "Eugene here - I prefer tabs over spaces", "noted")
        self.assertEqual(grounded["ungrounded_names"], [])


class Lanes(unittest.TestCase):
    """The item-4 lanes (2026-10-23): taboo = the user's negative constraints, state = the
    machine's self-reported condition. Grammar, shelves, and the same-key supersede - all pure,
    no engine, no store. Both lanes fit the existing axes: they ride provenance (trust), a
    decimal SUBCLASS of an existing top (class), and a named durability rule - no fifth axis."""

    def line(self, f, s="user", a="user", l="fact", q="the room pushed back hard"):
        return (f"FACT: {f} || PROBE: p? || GOLD: g || SCOPE: {s} || ATTR: {a} || LANE: {l} || "
                f"QUOTE: {q}")

    def test_taboo_lane_parses_and_shelves_a_rule(self):
        c = parse_extract_line(self.line("The user never wants the server restarted unasked",
                                         l="taboo"), TURN_U, TURN_A)
        self.assertEqual(c["lane"], "taboo")
        self.assertEqual(fact_class(c["fact"], c["scope"], c["lane"]), "USR/TABOO")

    def test_ops_taboo_when_the_rule_governs_operations(self):
        self.assertEqual(fact_class("never run a second server for probing", "project", "taboo"),
                         "OPS/TABOO")

    def test_state_lane_carries_a_key_and_shelves_ops_state(self):
        c = parse_extract_line(self.line("engine = 0.1.48 (2026-10-23)", s="project",
                                         a="observed", l="state:engine", q="engine 0.1.48"),
                               TURN_U, TURN_A)
        self.assertEqual((c["lane"], c["state_key"]), ("state", "engine"))
        self.assertEqual(fact_class(c["fact"], c["scope"], c["lane"]), "OPS/STATE")

    def test_pre_lane_line_stays_facts_byte_unchanged(self):
        c = parse_extract_line("FACT: the room pushed back || PROBE: p? || GOLD: g || "
                               "SCOPE: project || ATTR: observed || QUOTE: pushed back",
                               TURN_U, TURN_A)
        self.assertEqual(c["lane"], "fact")
        self.assertEqual(c["state_key"], "")

    def test_garbled_lane_demotes_never_drops(self):
        c = parse_extract_line(self.line("the room pushed back", l="wisdom"), TURN_U, TURN_A)
        self.assertIsNotNone(c)
        self.assertEqual(c["lane"], "fact")

    def test_state_without_a_key_is_an_ordinary_fact(self):
        c = parse_extract_line(self.line("engine = 0.1.48", s="project", a="observed",
                                         l="state", q="engine 0.1.48"), TURN_U, TURN_A)
        self.assertEqual(c["lane"], "fact", "a key that cannot match a future key earns no rule")

    def test_state_pick_supersedes_the_oldest_canonical_pre_batch_row(self):
        rows = [(7, "engine = 0.1.43 (2026-10-16)", 100.0),
                (9, "Engine: 0.1.44", 200.0),
                (11, "engine = 0.1.46", 300.0),                # this batch: guard excludes it
                (13, "the engine, 0.1.40, was still young", 50.0),   # prose: no key, no claim
                (15, "port = 8005", 60.0)]                     # other key
        self.assertEqual(_state_pick("engine", rows, min_created=250.0), 7,
                         "oldest pre-batch canonical row first - the chain heals one hop per look")
        self.assertIsNone(_state_pick("ram", rows, min_created=0.0), "no canonical row, no supersede")


class TheReasonField(unittest.TestCase):
    """WHY, added 2026-10-29 from the Mind survey's Name/What/Why/Where standard. The law it has to
    obey is the one ATTR and LANE already obey: a field the model has not learned yet must cost a
    REASON, never a fact - optional in the regex, absent in the dict, and the control arm of the
    extract prompt stays byte-identical so the date experiment keeps exactly one variable."""

    WITH = ("FACT: the graft ships only where RAM proved no start of its own || "
            "PROBE: when does a graft win over the cached prefix? || GOLD: when RAM is empty || "
            "SCOPE: project || ATTR: observed || QUOTE: RAM proved no start of its own || "
            "WHY: cache hits must keep their bytes, measured on the standing root")

    def test_a_why_lands_on_the_candidate(self):
        c = parse_extract_line(self.WITH, "the graft needs RAM to be empty", "noted")
        self.assertEqual(c["why"][:11], "cache hits "), "the reason rides to the row's provenance"

    def test_a_line_without_a_why_still_parses_and_states_nothing(self):
        old = self.WITH.rsplit(" || WHY:", 1)[0]
        c = parse_extract_line(old, "the graft needs RAM to be empty", "noted")
        self.assertIsNotNone(c, "a pre-WHY line never vanishes from the queue")
        self.assertEqual(c["why"], "", "absence, not a fabricated reason")

    def test_a_garbled_why_demotes_and_never_drops_the_fact(self):
        c = parse_extract_line(self.WITH + " || ", "x", "y")
        self.assertIsNotNone(c)
        self.assertTrue(c["fact"].startswith("the graft ships"), "the fact survives its bad appendix")

    def test_the_control_arm_still_does_not_ask_for_it(self):
        self.assertIn("WHY:", EXTRACT_PROMPT, "the shipped shape asks for the reason")
        self.assertNotIn("WHY:", EXTRACT_PROMPT_UNDATED,
                         "and the control arm is untouched: one variable, byte for byte")


class TailGrammar(unittest.TestCase):
    """The 2026-11-22 pair: the tail fields are read BY NAME, and a wrapped candidate is one
    candidate. Both come from the live store, both used to cost facts permanently - a line that
    parsed to nothing is a turn marked processed with nothing written. 84 of 618 extracts (13.6%)
    stored nothing; on the four pending turns probed at temp 0.8 only 4 of 16 emitted lines
    became candidates."""
    HEAD = ("FACT: the engine on this box is 0.1.64 || PROBE: which engine runs here? || "
            "GOLD: 0.1.64 || SCOPE: project")

    def test_lane_written_before_attr_parses(self):
        # the verbatim shape of live turn 42991: LANE first, ATTR second. The positional regex
        # could not consume it and dropped both of the turn's lines.
        ln = self.HEAD + " || LANE: state:version || ATTR: observed || QUOTE: the engine is 0.1.64"
        c = parse_extract_line(ln, "the engine is 0.1.64 now", "noted")
        self.assertIsNotNone(c, "field order is not a contract the model has to honour")
        self.assertEqual((c["lane"], c["state_key"]), ("state", "version"))
        self.assertEqual(c["attr"], "observed")
        self.assertTrue(c["quote_ok"], "and the quote still grounds")

    def test_the_fields_in_any_order_carry_the_same_fields(self):
        ordered = self.HEAD + " || ATTR: user || LANE: taboo || QUOTE: the graft needs RAM || WHY: because the pool is full"
        shuffled = self.HEAD + " || WHY: because the pool is full || QUOTE: the graft needs RAM || LANE: taboo || ATTR: user"
        a, b = parse_extract_line(ordered, "the graft needs RAM", "noted"), \
            parse_extract_line(shuffled, "the graft needs RAM", "noted")
        self.assertIsNotNone(a) and self.assertIsNotNone(b)
        self.assertEqual(a, b, "the grammar is a set of named fields, not a sequence")

    def test_a_wrapped_candidate_keeps_its_grounding(self):
        # live turn 42993 emitted one candidate as three lines.
        reply = (self.HEAD + "\nATTR: attributed\nLANE: fact\n"
                 + self.HEAD.replace("0.1.64", "0.1.63"))
        lines = extract_lines(reply)
        self.assertEqual(len(lines), 2, "two candidates, not four lines")
        c = parse_extract_line(lines[0], "the engine is 0.1.64 now", "noted")
        self.assertIsNotNone(c)
        self.assertEqual(c["attr"], "attributed", "the fact keeps the fields that were on the next line")
        self.assertEqual(c["lane"], "fact")

    def test_a_bare_tail_line_joins_the_candidate_above(self):
        # live turn 42992's second line: a tail with no FACT of its own.
        reply = self.HEAD + "\nATTR: observed || LANE: fact || QUOTE: the engine is 0.1.64"
        lines = extract_lines(reply)
        self.assertEqual(len(lines), 1)
        c = parse_extract_line(lines[0], "the engine is 0.1.64 now", "noted")
        self.assertEqual(c["attr"], "observed")
        self.assertTrue(c["quote_ok"])

    def test_a_quote_that_carries_the_separator_survives(self):
        ln = self.HEAD + " || ATTR: user || QUOTE: a || b || WHY: it is written that way"
        c = parse_extract_line(ln, "a || b", "noted")
        self.assertIsNotNone(c)
        self.assertEqual(c["why"], "it is written that way", "the join stops at the next known key")
        self.assertTrue(c["quote_ok"], "the re-joined quote is the span the turn carries")

    def test_an_unknown_key_costs_the_key_not_the_fact(self):
        ln = self.HEAD + " || TAG: shiny || ATTR: observed"
        c = parse_extract_line(ln, "x", "y")
        self.assertIsNotNone(c)
        self.assertEqual(c["attr"], "observed")

    def test_the_ordered_line_parses_as_it_always_did(self):
        # the byte-identical law: the canonical order reads exactly as before the tail became a set.
        ln = self.HEAD + " || ATTR: observed || LANE: state:engine || QUOTE: the engine is 0.1.64 || WHY: the boot says so"
        c = parse_extract_line(ln, "the engine is 0.1.64", "noted")
        self.assertEqual((c["attr"], c["lane"], c["state_key"], c["why"]),
                         ("observed", "state", "engine", "the boot says so"))
        self.assertTrue(c["quote_ok"])


class StateLaneKey(unittest.TestCase):
    """The row must wear the key it is matched by (2026-11-22). The lane supersedes BY KEY and
    _state_pick reads the shape out of the text; measured on the live store, 0 of 366 active
    lane=state rows carried the canonical form, so the durability law retired nothing - key
    `engine` had 18 active rows, `path` 14, `suite` 7."""

    def test_a_prose_state_row_gets_its_key_prefix(self):
        t = state_text("hotpath", "The Vulkan renderer's CPU hot path measured 31-36 ms")
        self.assertTrue(t.startswith("hotpath = "), "the row leads with the key it will be found by")
        self.assertIn("31-36 ms", t, "and keeps the observation, the part a reader wants")

    def test_the_key_round_trips_through_the_matcher(self):
        t = state_text("engine", "The engine on this box is 0.1.61")
        self.assertEqual(_state_pick("engine", [(7, t, 100.0)]), 7,
                         "the next observation retires this one")

    def test_a_row_that_already_leads_with_the_key_is_untouched(self):
        self.assertEqual(state_text("engine", "engine = 0.1.61 (2026-11-22)"),
                         "engine = 0.1.61 (2026-11-22)")
        self.assertEqual(state_text("", "no key, no prefix"), "no key, no prefix")


class AttrSubclass(unittest.TestCase):
    """everos-port 0.5 (2026-12-16): fact_class reads ATTR - a personal claim is shelved by
    whose words ground it. ATTR: attributed never lands on plain USR (the third-party
    family/religion row that was laundered into USR); observed carries USR/OBS; user-stated
    facts keep their USR / USR/PREF subclasses; non-USR shelves are untouched."""

    def test_attributed_family_claim_never_plain_usr(self):
        text = "The user's family and daughter follow the Catholic religion"
        self.assertEqual(fact_class(text, "user", "fact"), "USR", "keyword law alone lands on USR")
        self.assertEqual(fact_class(text, "user", "fact", "attributed"), "USR/ATTRIB")

    def test_attributed_preference_is_not_a_user_preference(self):
        self.assertEqual(fact_class("The user prefers tabs over spaces", "user", "fact", "attributed"),
                         "USR/ATTRIB")

    def test_observed_personal_fact_is_usr_obs(self):
        self.assertEqual(fact_class("The user's family moved house", "user", "fact", "observed"),
                         "USR/OBS")
        self.assertEqual(fact_class("The user prefers tabs over spaces", "user", "fact", "observed"),
                         "USR/OBS")

    def test_user_attr_keeps_the_user_subclasses(self):
        self.assertEqual(fact_class("The user prefers tabs over spaces", "user", "fact", "user"),
                         "USR/PREF")
        self.assertEqual(fact_class("The user's family lives in a house", "user", "fact", "user"),
                         "USR")

    def test_non_usr_shelves_are_untouched_by_attr(self):
        self.assertEqual(fact_class("decided to ship the router", "project", "fact", "attributed"),
                         "DEC")


class ScopeRowsPaging(unittest.TestCase):
    """Item 31: the picker pages by the (updated_at, id) cursor its sort uses, not
    by id< over an updated_at order (that skipped/repeated rows)."""

    def test_scope_rows_pages_by_updated_at_cursor(self):
        calls = []
        pages = [
            [{"id": 1, "updated_at": 300.0}, {"id": 9, "updated_at": 200.0}],
            [{"id": 2, "updated_at": 100.0}],
        ]

        def fake_http(u, payload=None, headers=None, timeout=960):
            calls.append(u)
            return 200, {"memories": pages[len(calls) - 1]}

        orig = curate_loop.http
        curate_loop.http = fake_http
        curate_loop._SCOPE_CACHE.pop(("http://x", "user"), None)
        try:
            rows = curate_loop._scope_rows("http://x", "user", lambda d: None,
                                           pages=8, page=2, refresh=True)
        finally:
            curate_loop.http = orig
        self.assertEqual([r["id"] for r in rows], [1, 9, 2])
        self.assertIn("before_updated_at=200.0", calls[1])
        self.assertIn("before_id=9", calls[1])
        self.assertNotIn("before_id=2", calls[1])

    def test_injection_threshold_comes_from_status_with_cache(self):
        calls = []

        def fake_http(u, payload=None, headers=None, timeout=960):
            calls.append(u)
            return 200, {"decision_model": {"injection_threshold": 0.77}}

        orig = curate_loop.http
        curate_loop.http = fake_http
        curate_loop._INJ_TH_CACHE.pop("http://y", None)
        try:
            self.assertEqual(curate_loop.injection_threshold("http://y"), 0.77)
            self.assertEqual(curate_loop.injection_threshold("http://y"), 0.77)
        finally:
            curate_loop.http = orig
        self.assertEqual(len(calls), 1, "one status read per sweep, cached")


if __name__ == "__main__":
    sys.exit(unittest.main(verbosity=2))
