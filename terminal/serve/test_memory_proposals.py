"""Tests for the memory proposals quarantine table."""

from __future__ import annotations

import json
import shutil
import tempfile

import pytest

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


@pytest.fixture
def conn():
    tmp = tempfile.mkdtemp()
    mem = MemoryService(tmp)
    try:
        ensure_schema(mem.conn)
        yield mem.conn
    finally:
        mem.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_ensure_schema_idempotent(conn):
    ensure_schema(conn)
    assert conn.execute("select count(*) from proposals").fetchone()[0] == 0


def test_normalize():
    assert normalize("  Hello, World!  ") == "hello world"
    assert normalize("FOO--bar") == "foo bar"
    assert normalize("a  b   c") == "a b c"


def test_propose_insert_and_validation(conn):
    res = propose(conn, "fact", "s1", {"text": "hello"}, {"src": "x"}, 0.9, "note")
    assert res["deduped"] is False
    assert res["status"] == "proposed"
    assert isinstance(res["id"], int)

    with pytest.raises(ValueError):
        propose(conn, "bogus", "s1", {"text": "x"})
    with pytest.raises(ValueError):
        propose(conn, "fact", "s1", {})
    with pytest.raises(ValueError):
        propose(conn, "fact", "s1", {"text": "x"}, confidence="abc")

    propose(conn, "fact", "s1", {"text": "clamp"}, confidence=5.0)
    confs = {r["payload"]["text"]: r["confidence"] for r in list_proposals(conn, status=None)}
    assert confs["clamp"] == 1.0


def test_dedupe_same_normalized_text(conn):
    propose(conn, "fact", "s", {"text": "Hello World"}, {"a": 1, "turn_id": 5})
    res = propose(conn, "fact", "s", {"text": "hello   world!"}, {"b": 2, "turn_id": 9})
    assert res["deduped"] is True
    rows = list_proposals(conn, status=None)
    assert len(rows) == 1
    assert rows[0]["evidence"]["a"] == 1 and rows[0]["evidence"]["b"] == 2
    assert rows[0]["evidence"]["turn_id"] == 9
    assert rows[0]["evidence"]["turn_ids"] == [5, 9], "distinct turns accumulate for rule (a)"
    res = propose(conn, "fact", "s", {"text": "HELLO world"}, {"turn_id": 5})
    assert res["deduped"] is True
    assert conn.execute("select evidence->'turn_ids' from proposals").fetchone()[0] == [5, 9]


def test_dedupe_different_scope_kind(conn):
    propose(conn, "fact", "s1", {"text": "same"})
    propose(conn, "fact", "s2", {"text": "same"})
    propose(conn, "case", "s1", {"text": "same"})
    assert len(list_proposals(conn, status=None)) == 3


def test_list_filters_order_limit_json(conn):
    propose(conn, "fact", "s1", {"text": "one"})
    propose(conn, "case", "s2", {"text": "two"})
    propose(conn, "fact", "s1", {"text": "three"})

    assert all(r["kind"] == "fact" for r in list_proposals(conn, kind="fact"))
    assert all(r["scope"] == "s1" for r in list_proposals(conn, scope="s1"))

    rows = list_proposals(conn, status=None)
    assert rows[0]["payload"]["text"] == "three"
    assert len(list_proposals(conn, limit=2)) == 2
    assert len(list_proposals(conn, limit=1000)) == 3

    blob = json.dumps(rows)
    assert blob
    for r in rows:
        assert "T" in r["created_at"]


def test_decide(conn):
    pid = propose(conn, "fact", "s", {"text": "decide me"})["id"]
    assert decide(conn, pid, "approved", "ok") == {"id": pid, "status": "approved", "changed": True}
    out2 = decide(conn, pid, "rejected")
    assert out2["changed"] is False
    assert out2["status"] == "approved"
    out3 = decide(conn, 999999, "approved")
    assert out3["changed"] is False
    assert out3["status"] is None
    with pytest.raises(ValueError):
        decide(conn, pid, "expired")


def test_expire_old(conn):
    pid = propose(conn, "fact", "s", {"text": "old"})["id"]
    conn.execute("update proposals set created_at = now() - interval '40 days' where id = %s", (pid,))
    conn.commit()
    pid2 = propose(conn, "fact", "s", {"text": "old approved"})["id"]
    decide(conn, pid2, "approved")
    conn.execute("update proposals set created_at = now() - interval '40 days' where id = %s", (pid2,))
    conn.commit()

    assert expire_old(conn, days=30) == 1
    by_text = {r["payload"]["text"]: r for r in list_proposals(conn, status=None)}
    assert by_text["old"]["status"] == "expired"
    assert by_text["old approved"]["status"] == "approved"


def test_counts(conn):
    propose(conn, "fact", "s", {"text": "a"})
    propose(conn, "case", "s", {"text": "b"})
    pid = propose(conn, "skill", "s", {"text": "c"})["id"]
    decide(conn, pid, "approved")
    c = counts(conn)
    assert c["proposed"] == 2
    assert c["approved"] == 1
    assert c["rejected"] == 0
    assert c["expired"] == 0
    assert c["by_kind"] == {"fact": 1, "case": 1, "skill": 1, "profile": 0}
