"""Tests for the Phase 1 procedural (CASE/SKILL) side table (everos-port 1.1/1.2)."""

from __future__ import annotations

import shutil
import tempfile

import pytest

from serve import memory_procedural as P
from serve.test_memory import MemoryService


@pytest.fixture
def mem():
    tmp = tempfile.mkdtemp()
    m = MemoryService(tmp)
    P.ensure_schema(m.conn)
    try:
        yield m
    finally:
        m.close()
        shutil.rmtree(tmp, ignore_errors=True)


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


# ---------------------------------------------------------------- sanitization

def test_sanitize_strips_think_and_tool_noise_closed_and_unclosed():
    assert P.sanitize_case_text("keep <think>secret plan</think> this") == "keep  this"
    assert P.sanitize_case_text("keep <think>never closed") == "keep"
    assert P.sanitize_case_text("a <tool_call>{\"x\": 1}" ) == "a"
    assert P.sanitize_case_text('a <function=get>secret</function> b') == "a  b"
    assert P.sanitize_case_text("one\n\n\n\ntwo") == "one\n\ntwo"
    assert P.sanitize_case_text("plain text, no tags") == "plain text, no tags"


def test_evidence_verified_law():
    assert P.evidence_verified({"kind": "test", "ref": "pytest x 42 passed"})
    assert P.evidence_verified({"kind": "test_passed", "ref": "suite green"})
    assert P.evidence_verified({"kind": "command_exit_0", "ref": "make check -> 0"})
    assert P.evidence_verified({"kind": "user_confirmed", "ref": "turn 7: user said it worked"})
    assert not P.evidence_verified({"kind": "test"})                    # no ref
    assert not P.evidence_verified({"kind": "test", "ref": "  "})       # blank ref
    assert not P.evidence_verified({"kind": "model_said", "ref": "trust me"})
    assert not P.evidence_verified({"kind": "self_reported", "ref": "tests pass"})
    assert not P.evidence_verified(None)
    assert not P.evidence_verified([{"kind": "test", "ref": "x"}])


def test_case_and_skill_text_formats():
    assert P.case_text("Fix the DB", "queries pass", "rebuilt", "watch locks") == (
        "CASE: Fix the DB -> queries pass\nAPPROACH: rebuilt\nINSIGHT: watch locks")
    assert P.case_text("Fix the DB", "queries pass") == "CASE: Fix the DB -> queries pass"
    assert P.skill_text("fix-index", "Repair it", "when slow",
                        ["1. stop writers", "- drop cache", "2. rebuild"], "locks first") == (
        "SKILL fix-index: Repair it\nWHEN: when slow\n"
        "STEPS: 1. stop writers 2. drop cache 3. rebuild\nWHY: locks first")
    # review fix: think/tool noise in name/description is stripped too
    got = P.skill_text("fix <think>x</think>index", "Repair <tool_call>noise", "when slow",
                       ["rebuild"], "")
    assert got.splitlines()[0] == "SKILL fix index: Repair"


def test_cluster_key_names_sources_not_title():
    assert P.cluster_key("fw", [3, 1, 3]) == P.cluster_key("fw", [1, 3])
    assert P.cluster_key("fw", [1, 3]) != P.cluster_key("other", [1, 3])
    assert P.cluster_key("fw", []) != P.cluster_key("fw", [1])


# ---------------------------------------------------------------- upsert law

def test_ensure_schema_idempotent(mem):
    P.ensure_schema(mem.conn)
    P.ensure_schema(mem.conn)
    assert mem.conn.execute("select count(*) from procedural").fetchone()[0] == 0


def test_upsert_case_verified_only_from_evidence(mem):
    cid = _case(mem)
    row = P.upsert(mem.conn, memory_id=cid, kind="case", task_intent="Repair the poisoned index",
                   outcome="index rebuilt and queries pass", approach="dropped cache",
                   key_insight="locks serialize", quality=0.9, verified=True, evidence={},
                   file_refs=["./serve/memory.py"], git_sha="abc123")
    assert row["verified"] is False, "a caller flag without evidence never verifies"
    assert row["file_refs"] == ["serve/memory.py"]
    assert row["git_sha"] == "abc123"

    row = P.upsert(mem.conn, memory_id=cid, kind="case", task_intent="Repair the poisoned index",
                   outcome="index rebuilt and queries pass",
                   evidence={"kind": "test", "ref": "pytest serve/test_memory.py 489 passed"})
    assert row["verified"] is True, "valid evidence verifies even when the flag is absent"
    assert row["quality"] == 0.5, "re-upsert replaces the descriptive fields wholesale"


def test_upsert_rejects_mismatch_missing_and_bad_refs(mem):
    cid = _case(mem)
    sid = _skill(mem)
    with pytest.raises(ValueError):
        P.upsert(mem.conn, memory_id=cid, kind="skill", task_intent="x")       # CASE row, skill kind
    with pytest.raises(ValueError):
        P.upsert(mem.conn, memory_id=sid, kind="case", task_intent="x", outcome="y")
    with pytest.raises(ValueError):
        P.upsert(mem.conn, memory_id=999999, kind="case", task_intent="x", outcome="y")
    with pytest.raises(ValueError):
        P.upsert(mem.conn, memory_id=cid, kind="case", task_intent="", outcome="y")
    with pytest.raises(ValueError):
        P.upsert(mem.conn, memory_id=cid, kind="case", task_intent="x", outcome="")
    with pytest.raises(ValueError):
        P.upsert(mem.conn, memory_id=cid, kind="case", task_intent="x", outcome="y",
                 file_refs=["../escape.py"])
    with pytest.raises(ValueError):
        P.upsert(mem.conn, memory_id=cid, kind="case", task_intent="x", outcome="y",
                 file_refs=["/abs/path.py"])
    with pytest.raises(ValueError):
        P.upsert(mem.conn, memory_id=cid, kind="bogus")
    # the shared connection survived every refusal (no poisoned transaction)
    assert mem.conn.execute("select 1").fetchone()[0] == 1


def test_upsert_update_preserves_uses_and_touch_counts(mem):
    cid = _case(mem)
    P.upsert(mem.conn, memory_id=cid, kind="case", task_intent="t", outcome="o")
    assert P.touch_used(mem.conn, [cid]) == 1
    assert P.touch_used(mem.conn, [cid, 999999]) == 1
    row = P.upsert(mem.conn, memory_id=cid, kind="case", task_intent="t2", outcome="o2")
    assert row["uses"] == 2 and row["task_intent"] == "t2", "uses/last_used survive a re-upsert"
    assert row["last_used"] is not None
    assert P.touch_used(mem.conn, []) == 0


def test_skill_cluster_default_and_by_cluster_active_only(mem):
    sid = _skill(mem)
    row = P.upsert(mem.conn, memory_id=sid, kind="skill", task_intent="fix-index",
                   source_ids=[3, 1, 2], quality=0.8)
    assert row["cluster_key"] == P.cluster_key("fw", [1, 2, 3]), "default key names scope + sources"
    assert row["source_ids"] == [1, 2, 3]
    found = P.by_cluster(mem.conn, row["cluster_key"])
    assert found["memory_id"] == sid
    with mem.lock:
        mem.conn.execute("update memories set invalid_at = now() where id = %s", (sid,))
        mem.conn.commit()
    assert P.by_cluster(mem.conn, row["cluster_key"]) is None, "invalidated rows are not live skills"
    assert P.by_cluster(mem.conn, row["cluster_key"], active_only=False)["memory_id"] == sid
    assert P.touch_used(mem.conn, [sid]) == 0, "an invalidated row cannot accrue uses"


def test_list_rows_filters_and_for_ids(mem):
    cid = _case(mem)
    sid = _skill(mem)
    P.upsert(mem.conn, memory_id=cid, kind="case", task_intent="t", outcome="o",
             evidence={"kind": "command_exit_0", "ref": "check -> 0"})
    P.upsert(mem.conn, memory_id=sid, kind="skill", task_intent="fix-index", source_ids=[cid])
    assert set(P.for_ids(mem.conn, [cid, sid])) == {cid, sid}
    assert P.for_ids(mem.conn, []) == {}
    rows = P.list_rows(mem.conn, kind="case")
    assert [r["memory_id"] for r in rows] == [cid] and rows[0]["scope"] == "fw"
    assert rows[0]["verified"] is True and rows[0]["class"] == "CASE"
    assert [r["memory_id"] for r in P.list_rows(mem.conn, verified=True)] == [cid]
    assert P.list_rows(mem.conn, scope="nowhere") == []


def test_cascade_delete_takes_the_side_row(mem):
    cid = _case(mem)
    P.upsert(mem.conn, memory_id=cid, kind="case", task_intent="t", outcome="o")
    with mem.lock:
        mem.conn.execute("delete from memories where id = %s", (cid,))
        mem.conn.commit()
    assert P.get(mem.conn, cid) is None
