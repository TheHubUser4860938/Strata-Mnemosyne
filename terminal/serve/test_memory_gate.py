"""serve/test_memory_gate.py - the pure write-policy gate behind memory_remember (everos-port 0.2).

    cd terminal && .venv/bin/python -m unittest serve.test_memory_gate -v
"""
import shutil
import tempfile
import unittest

from serve import memory_gate as G


class TestMemoryGate(unittest.TestCase):
    def test_remember_class_allowlist_is_exact(self):
        self.assertEqual(G.REMEMBER_CLASSES, ("USR", "USR/PREF", "DEC", "POL", "SKILL", "CASE"))
        for bad in ("DOC", "MEM", "TECH", "OPS", "USR/OBS", "REL"):
            self.assertNotIn(bad, G.REMEMBER_CLASSES)

    def test_task_state_rejects_session_plan_progress_narration(self):
        for s in (
            "The user plans to implement the router after rebooting",
            "During this session the user is testing the router",
            "This session we are testing the new sweep",
            "The current task is to wire memory_remember into the server",
            "The remaining work is the proposals table",
            "Next steps: add memory_remember tests",
            "The user asked me to implement the router",
            "Today we are testing the venue harness",
            "The user requested to derive idempotency keys from task ids",
            "The tests pass on the new branch",
            "The store currently contains 2,655 active rows.",
            "The project state was pushed as commit 24c0c909",
            "The assistant is building a query-shelf router.",
        ):
            self.assertTrue(G.is_task_state(s), s)
            self.assertTrue(G.reject_reason(s), s)

    def test_task_state_keeps_durable_rules_decisions_and_dated_census(self):
        for s in (
            "The user requires exclusive control over server restarts.",
            "The user prefers tabs over spaces in Go files.",
            "Decided 2026-10-16: PostgreSQL is the base of Strata Mnemosyne.",
            "The user performs all server reboots personally; the assistant signals ready or HOLD.",
            "The store's row ceiling is 4,000 characters.",
            "The store keeps 35,581 active rows on 86 shelves on 2026-11-09.",
            "The harvest drains 2 windows of 60 turns per tick.",
            "The user's preferred editor is Neovim.",
        ):
            self.assertFalse(G.is_task_state(s), s)
            self.assertEqual(G.reject_reason(s), "", s)

    def test_sensitive_kind_by_class_and_by_text(self):
        self.assertEqual(G.sensitive_kind("anything at all", "POL"), "politics")
        self.assertEqual(G.sensitive_kind("anything at all", "POL/VIEWS"), "politics")
        self.assertEqual(G.sensitive_kind("anything at all", "REL"), "religion")
        self.assertEqual(G.sensitive_kind("The user is Catholic"), "religion")
        self.assertEqual(G.sensitive_kind("The user was diagnosed with cancer"), "health")
        self.assertEqual(G.sensitive_kind("The user's salary is 120k"), "finance")
        self.assertEqual(G.sensitive_kind("The user's daughter plays violin"), "family")
        self.assertEqual(G.sensitive_kind("The user prefers tabs over spaces", "USR/PREF"), "")
        self.assertEqual(G.sensitive_kind("Strata stores embeddings as bytea", "DEC"), "")

    def test_quote_in_accepts_verbatim_and_refuses_paraphrase_or_stub(self):
        self.assertTrue(G.quote_in("I voted Green in the last election",
                                   "Earlier we talked. I voted Green in the last election, and I prefer tabs."))
        self.assertTrue(G.quote_in("i VOTED green, in the last election!",
                                   "I voted Green in the last election"))
        self.assertFalse(G.quote_in("the user is a devout catholic", "I like tea in the morning"))
        self.assertFalse(G.quote_in("yes", "yes"))
        self.assertFalse(G.quote_in("", "anything"))


class TestUngroundedNames(unittest.TestCase):
    """Attribution grounding (the journal's write-gate finding, 2026-12-16): the model invented
    the user name "Dustin" in a stated write. A user-stated fact may carry a name only when the
    user said it in this conversation."""

    def test_recalled_name_is_ungrounded_grounded_name_is_not(self):
        said = "I live in Claypool, Indiana and I go by Eugene"
        self.assertEqual(G.ungrounded_names("Dustin goes by Eugene in Claypool", said), ["Dustin"])
        self.assertEqual(G.ungrounded_names("Eugene lives in Claypool, Indiana", said), [])

    def test_stopwords_and_short_tokens_are_not_candidates(self):
        said = "I prefer tabs"
        self.assertEqual(G.ungrounded_names("The user prefers tabs over spaces", said), [])

    def test_empty_user_text_means_nothing_to_ground_against(self):
        self.assertEqual(G.ungrounded_names("Dustin lives anywhere", ""), [])

    def test_possessive_base_grounds_and_case_does_not_matter(self):
        said = "i use Neovim daily"
        self.assertEqual(G.ungrounded_names("Dustin's editor is Neovim", said), ["Dustin's"])
        self.assertEqual(G.ungrounded_names("The user's editor is Neovim", said), [])


class TestRememberGroundingE2E(unittest.TestCase):
    """The gate wired into tool_remember: a recalled name in a USR write is refused, a grounded
    one stores."""

    def setUp(self):
        from serve.test_memory import MemoryService
        self.tmp = tempfile.mkdtemp()
        self.m = MemoryService(self.tmp)

    def tearDown(self):
        self.m.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_recalled_name_refused_grounded_name_stored(self):
        from serve import memory as M
        said = "I go by Eugene and I live in Claypool, Indiana"
        ctx = {"user_all": said, "user": said}
        r = M.tool_remember(self.m, {"text": "Dustin goes by Eugene", "class": "USR"}, ctx=ctx)
        self.assertFalse(r.get("ok"), r)
        self.assertIn("Dustin", str(r))
        r2 = M.tool_remember(self.m,
                             {"text": "Eugene lives in Claypool, Indiana", "class": "USR"},
                             ctx=ctx)
        self.assertTrue(r2.get("ok"), r2)


if __name__ == "__main__":
    unittest.main()
