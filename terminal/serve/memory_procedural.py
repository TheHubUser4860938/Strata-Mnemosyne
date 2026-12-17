"""Strata-Mnemosyne procedural side table for CASE/SKILL memories.

The memories row (class CASE or SKILL) holds the searchable text; this table
holds the structured extraction fields (EverOS AgentCase/AgentSkill model).

Upstream: https://github.com/EverMind-AI/EverOS (Apache-2.0) @6ddd190
Strata-native reimplementation of the case/skill model, not vendored code.
"""

from __future__ import annotations

import hashlib
import re

from psycopg.types.json import Jsonb

KINDS = ("case", "skill")
VERIFIED_KINDS = ("test", "command_exit_0", "user_confirmed")

_EVIDENCE_KIND_ALIASES = {
    "test_passed": "test",
    "exit_0": "command_exit_0",
    "command": "command_exit_0",
    "user_confirmation": "user_confirmed",
    "user": "user_confirmed",
}

# Unclosed tags run to end of string (\Z), matching extractor noise.
_THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.IGNORECASE | re.DOTALL)
_TOOL_RE = re.compile(r"<tool_call>.*?(?:</tool_call>|\Z)", re.IGNORECASE | re.DOTALL)
_FUNC_RE = re.compile(r"<function[^>]*>.*?(?:</function>|\Z)", re.IGNORECASE | re.DOTALL)
_STEP_PREFIX_RE = re.compile(r"^(?:\d+[.)]|-)\s+")

_COLS = ("memory_id", "kind", "cluster_key", "task_intent", "approach", "outcome",
         "key_insight", "quality", "maturity", "source_ids", "verified", "evidence",
         "file_refs", "git_sha", "uses", "last_used")
_INSERT_COLS = ", ".join(_COLS[:-2])  # uses/last_used are runtime state, never upserted
_SELECT_COLS = ", ".join(f"p.{c}" for c in _COLS)
_MEM_COLS = ", ".join(f"m.{c}" for c in ("scope", "class", "text", "source", "created_at", "updated_at"))


def sanitize_case_text(text: str) -> str:
    """Strip reasoning/tool noise from case/extraction INPUT text."""
    text = _THINK_RE.sub("", text)
    text = _TOOL_RE.sub("", text)
    text = _FUNC_RE.sub("", text)
    out: list[str] = []
    prev_blank = False
    for line in text.splitlines():
        line = line.rstrip()
        blank = line == ""
        if blank and prev_blank:
            continue
        out.append(line)
        prev_blank = blank
    return "\n".join(out).strip()


def _collapse(text: str) -> str:
    return " ".join(sanitize_case_text(text).split())


def evidence_verified(evidence) -> bool:
    """True only for a dict with a recognized kind AND a non-empty ref."""
    if not isinstance(evidence, dict):
        return False
    kind = str(evidence.get("kind", "")).casefold()
    kind = _EVIDENCE_KIND_ALIASES.get(kind, kind)
    if kind not in VERIFIED_KINDS:
        return False
    ref = evidence.get("ref")
    return isinstance(ref, str) and bool(ref.strip())


def case_text(task_intent, outcome, approach="", key_insight="") -> str:
    lines = [f"CASE: {_collapse(task_intent)} -> {_collapse(outcome)}"]
    ap = _collapse(approach)
    if ap:
        lines.append(f"APPROACH: {ap}")
    ki = _collapse(key_insight)
    if ki:
        lines.append(f"INSIGHT: {ki}")
    return "\n".join(lines)


def _clean_step(step) -> str:
    return _STEP_PREFIX_RE.sub("", _collapse(str(step)), count=1)


def skill_text(name, description, trigger, steps, key_insight="") -> str:
    raw = steps.splitlines() if isinstance(steps, str) else list(steps)
    cleaned = [c for c in (_clean_step(s) for s in raw) if c]
    # Review fix (2026-12-16): name/description/trigger ride the same one-line-per-field
    # format, so they take the same sanitize+collapse as every other field - an unclosed
    # <tool_call> in a description otherwise survives into the searchable text.
    lines = [
        f"SKILL {_collapse(name)}: {_collapse(description)}",
        f"WHEN: {_collapse(trigger)}",
        "STEPS: " + " ".join(f"{i}. {s}" for i, s in enumerate(cleaned, 1)),
    ]
    why = _collapse(key_insight)
    if why:
        lines.append(f"WHY: {why}")
    return "\n".join(lines)


def cluster_key(scope: str, source_ids) -> str:
    """Deterministic key naming the source cases, so renames keep the key."""
    ids = sorted({int(x) for x in source_ids})
    payload = scope.strip() + "\n" + ",".join(str(i) for i in ids)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


# Alias so upsert's cluster_key parameter does not shadow the function.
_cluster_key = cluster_key


def _row(row) -> dict:
    return {
        "memory_id": int(row[0]), "kind": row[1], "cluster_key": row[2],
        "task_intent": row[3], "approach": row[4], "outcome": row[5],
        "key_insight": row[6], "quality": float(row[7]), "maturity": float(row[8]),
        "source_ids": [int(x) for x in row[9]] if row[9] else [], "verified": bool(row[10]),
        "evidence": dict(row[11]) if row[11] is not None else {},
        "file_refs": [str(x) for x in row[12]] if row[12] is not None else [],
        "git_sha": row[13], "uses": int(row[14]),
        "last_used": row[15].isoformat() if row[15] is not None else None,
    }


def _row_mem(row) -> dict:
    d = _row(row)
    d["scope"], d["class"], d["text"], d["source"] = row[16], row[17], row[18], row[19]
    d["created_at"] = row[20].isoformat() if row[20] is not None else None
    d["updated_at"] = row[21].isoformat() if row[21] is not None else None
    return d


def ensure_schema(conn) -> None:
    # One statement per execute, then a single commit (sibling style).
    conn.execute(
        """
        create table if not exists procedural(
          memory_id bigint primary key references memories(id) on delete cascade,
          kind text not null check (kind in ('case','skill')),
          cluster_key text not null default '',
          task_intent text not null default '',
          approach text not null default '',
          outcome text not null default '',
          key_insight text not null default '',
          quality double precision not null default 0.5,
          maturity double precision not null default 0.6,
          source_ids bigint[] not null default '{}',
          verified boolean not null default false,
          evidence jsonb not null default '{}'::jsonb,
          file_refs jsonb not null default '[]'::jsonb,
          git_sha text not null default '',
          uses integer not null default 0,
          last_used timestamptz
        )
        """
    )
    conn.execute("create index if not exists procedural_kind_verified on procedural (kind, verified)")
    conn.execute("create index if not exists procedural_cluster_key on procedural (cluster_key) where cluster_key <> ''")
    conn.commit()


def upsert(conn, *, memory_id, kind, cluster_key="", task_intent="", approach="", outcome="",
           key_insight="", quality=0.5, maturity=0.6, source_ids=(), verified=False,
           evidence=None, file_refs=(), git_sha="") -> dict:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    memory_id = int(memory_id)

    # One SELECT before writing: a failed FK would poison the shared transaction.
    try:
        mem = conn.execute("select class, scope from memories where id = %s", (memory_id,)).fetchone()
    except Exception:
        conn.rollback()
        raise
    if mem is None:
        raise ValueError(f"memories row {memory_id} does not exist")
    scope = mem[1] or ""
    if (mem[0] or "").split("/", 1)[0].strip().upper() != kind.upper():
        raise ValueError(f"memories row {memory_id} is not class {kind.upper()}")

    task_intent, approach, outcome, key_insight = (
        _collapse(t) for t in (task_intent, approach, outcome, key_insight)
    )
    if kind == "case" and (not task_intent or not outcome):
        raise ValueError("case rows require non-empty task_intent and outcome")

    quality = min(1.0, max(0.0, float(quality)))
    maturity = min(1.0, max(0.0, float(maturity)))
    ids = sorted({int(x) for x in source_ids})
    if any(i < 0 for i in ids):
        raise ValueError("source_ids must be non-negative")

    if evidence is None:
        evidence = {}
    if not isinstance(evidence, dict):
        raise ValueError("evidence must be a dict or None")

    refs = []
    for ref in file_refs:
        ref = str(ref).strip()
        if ref.startswith("./"):
            ref = ref[2:]
        if not ref:
            continue
        if ref.startswith("/") or ".." in re.split(r"[/\\]", ref):
            raise ValueError(f"file_refs must be relative paths without '..': {ref!r}")
        refs.append(ref)

    # Verification law: the caller-set `verified` flag exists only for
    # call-site readability; WITHOUT valid evidence it never verifies.
    verified_final = evidence_verified(evidence)

    if not cluster_key and kind == "skill" and ids:
        cluster_key = _cluster_key(scope, ids)

    try:
        cur = conn.execute(
            f"""
            insert into procedural as p ({_INSERT_COLS})
            values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            on conflict (memory_id) do update set
                kind = excluded.kind, cluster_key = excluded.cluster_key,
                task_intent = excluded.task_intent, approach = excluded.approach,
                outcome = excluded.outcome, key_insight = excluded.key_insight,
                quality = excluded.quality, maturity = excluded.maturity,
                source_ids = excluded.source_ids, verified = excluded.verified,
                evidence = excluded.evidence, file_refs = excluded.file_refs,
                git_sha = excluded.git_sha
            returning {_SELECT_COLS}
            """,
            (memory_id, kind, cluster_key, task_intent, approach, outcome, key_insight,
             quality, maturity, ids, verified_final, Jsonb(evidence), Jsonb(refs), git_sha),
        )
        row = cur.fetchone()
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return _row(row)


def get(conn, memory_id) -> dict | None:
    row = conn.execute(f"select {_SELECT_COLS} from procedural p where p.memory_id = %s",
                       (int(memory_id),)).fetchone()
    conn.commit()   # review fix: end the read transaction (the stats() idle-in-transaction law)
    return _row(row) if row is not None else None


def for_ids(conn, memory_ids) -> dict[int, dict]:
    ids = [int(m) for m in memory_ids]
    if not ids:
        return {}
    cur = conn.execute(f"select {_SELECT_COLS} from procedural p where p.memory_id = any(%s)", (ids,))
    out = {int(r[0]): _row(r) for r in cur.fetchall()}
    conn.commit()   # review fix: end the read transaction, as get() above
    return out


def by_cluster(conn, key, kind="skill", active_only=True) -> dict | None:
    sql = (f"select {_SELECT_COLS} from procedural p join memories m on m.id = p.memory_id "
           "where p.cluster_key = %s and p.kind = %s")
    args = [key, kind]
    if active_only:
        sql += " and m.invalid_at is null"
    sql += " order by m.updated_at desc, p.memory_id desc limit 1"
    row = conn.execute(sql, tuple(args)).fetchone()
    conn.commit()   # review fix: end the read transaction (see get)
    return _row(row) if row is not None else None


def list_rows(conn, kind=None, scope=None, verified=None, active_only=True, limit=200) -> list[dict]:
    limit = max(1, min(1000, int(limit)))
    sql = f"select {_SELECT_COLS}, {_MEM_COLS} from procedural p join memories m on m.id = p.memory_id"
    where, args = [], []
    if kind is not None:
        where.append("p.kind = %s"); args.append(kind)
    if scope is not None:
        where.append("m.scope = %s"); args.append(scope)
    if verified is not None:
        where.append("p.verified = %s"); args.append(bool(verified))
    if active_only:
        where.append("m.invalid_at is null")
    if where:
        sql += " where " + " and ".join(where)
    sql += " order by m.updated_at desc, p.memory_id desc limit %s"
    args.append(limit)
    cur = conn.execute(sql, tuple(args))
    rows = cur.fetchall()
    conn.commit()   # review fix: end the read transaction (see get)
    return [_row_mem(r) for r in rows]


def touch_used(conn, memory_ids) -> int:
    ids = [int(m) for m in memory_ids]
    if not ids:
        return 0
    cur = conn.execute(
        """
        update procedural p
        set uses = uses + 1, last_used = now()
        where p.memory_id = any(%s)
          and exists (select 1 from memories m where m.id = p.memory_id and m.invalid_at is null)
        """,
        (ids,),
    )
    conn.commit()
    return cur.rowcount