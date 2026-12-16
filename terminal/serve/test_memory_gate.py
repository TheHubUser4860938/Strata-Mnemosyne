"""serve/test_memory_gate.py - the pure write-policy gate behind memory_remember (everos-port 0.2).

    python -m pytest serve/test_memory_gate.py -q
"""
from serve import memory_gate as G


def test_remember_class_allowlist_is_exact():
    assert G.REMEMBER_CLASSES == ("USR", "USR/PREF", "DEC", "POL", "SKILL", "CASE")
    for bad in ("DOC", "MEM", "TECH", "OPS", "USR/OBS", "REL"):
        assert bad not in G.REMEMBER_CLASSES


def test_task_state_rejects_session_plan_progress_narration():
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
        assert G.is_task_state(s), s
        assert G.reject_reason(s), s


def test_task_state_keeps_durable_rules_decisions_and_dated_census():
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
        assert not G.is_task_state(s), s
        assert G.reject_reason(s) == "", s


def test_sensitive_kind_by_class_and_by_text():
    assert G.sensitive_kind("anything at all", "POL") == "politics"
    assert G.sensitive_kind("anything at all", "POL/VIEWS") == "politics"
    assert G.sensitive_kind("anything at all", "REL") == "religion"
    assert G.sensitive_kind("The user is Catholic") == "religion"
    assert G.sensitive_kind("The user was diagnosed with cancer") == "health"
    assert G.sensitive_kind("The user's salary is 120k") == "finance"
    assert G.sensitive_kind("The user's daughter plays violin") == "family"
    assert G.sensitive_kind("The user prefers tabs over spaces", "USR/PREF") == ""
    assert G.sensitive_kind("Strata stores embeddings as bytea", "DEC") == ""


def test_quote_in_accepts_verbatim_and_refuses_paraphrase_or_stub():
    assert G.quote_in("I voted Green in the last election",
                      "Earlier we talked. I voted Green in the last election, and I prefer tabs.")
    assert G.quote_in("i VOTED green, in the last election!",
                      "I voted Green in the last election")
    assert not G.quote_in("the user is a devout catholic", "I like tea in the morning")
    assert not G.quote_in("yes", "yes")
    assert not G.quote_in("", "anything")
