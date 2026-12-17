"""Quarantine table for unreviewed memory writes (Phase 0.4 of the EverOS->Strata port).

Upstream: https://github.com/EverMind-AI/EverOS (Apache-2.0) @6ddd190.
Strata-native reimplementation of the proposals/quarantine idea; no upstream file is
vendored here, so there is no per-file path to cite.

Memory writes land here as proposals before they are approved/rejected, so the
server can quarantine unreviewed content instead of mutating the live store.
Kept standalone (no serve.memory import) so it can be tested in isolation.
"""

from __future__ import annotations

from psycopg.types.json import Jsonb

PROPOSAL_STATUSES = ("proposed", "approved", "rejected", "expired")
PROPOSAL_KINDS = ("fact", "case", "skill", "profile")

# One statement per entry: psycopg3's extended protocol rejects multiple commands in one
# execute(), and `with conn:` in psycopg3 CLOSES the connection at exit (the server shares one
# long-lived connection, so the schema helper must commit, never close). Found in review of the
# :8006 delegation, 2026-12-16.
_SCHEMA_STATEMENTS = (
    """create table if not exists proposals (
  id bigint generated always as identity primary key,
  kind text not null check (kind in ('fact','case','skill','profile')),
  scope text not null default 'default',
  payload jsonb not null,
  evidence jsonb not null default '{}'::jsonb,
  confidence double precision not null default 0.5,
  status text not null default 'proposed' check (status in ('proposed','approved','rejected','expired')),
  note text not null default '',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  decided_at timestamptz
)""",
    "create index if not exists proposals_status_idx on proposals(status, created_at)",
    "create index if not exists proposals_kind_scope_idx on proposals(kind, scope)",
)


def ensure_schema(conn) -> None:
    """Create the proposals table and indexes idempotently, then commit (never close conn)."""
    for stmt in _SCHEMA_STATEMENTS:
        conn.execute(stmt)
    conn.commit()


def normalize(text: str) -> str:
    """Casefold, replace non-alphanumeric/non-space with space, collapse, strip."""
    cleaned = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in text.casefold())
    return " ".join(cleaned.split())


def propose(conn, kind, scope, payload, evidence=None, confidence=0.5, note=""):
    """Insert a proposal, or merge into an existing proposed row with the same text."""
    if kind not in PROPOSAL_KINDS:
        raise ValueError(f"kind must be one of {PROPOSAL_KINDS}")
    scope = (scope or "").strip()
    if not scope:
        scope = "default"
    if len(scope) > 200:
        raise ValueError("scope too long (max 200 chars)")
    if not isinstance(payload, dict) or not payload:
        raise ValueError("payload must be a non-empty dict")
    if evidence is None:
        evidence = {}
    if not isinstance(evidence, dict):
        raise ValueError("evidence must be a dict or None")
    confidence = max(0.0, min(1.0, float(confidence)))

    text = payload.get("text")
    if isinstance(text, str) and text.strip():
        norm = normalize(text)
        rows = conn.execute(
            """
            select id, evidence, payload->>'text' as text, payload from proposals
            where status = 'proposed' and kind = %s and scope = %s
              and jsonb_exists(payload, 'text')
            """,
            (kind, scope),
        ).fetchall()
        for row in rows:
            if normalize(row[2]) == norm:
                # evidence merge: keys from the new sighting win, but the TURN IDS accumulate in
                # `turn_ids` - auto-promotion rule (a) ("same normalized fact seen in >=2 turns")
                # counts distinct turns, and `evidence || new` alone would overwrite the earlier
                # turn_id every time (review fix 2026-12-16).
                old_ev = row[1] if isinstance(row[1], dict) else {}
                merged = {**old_ev, **evidence}
                ids = []
                for ev in (old_ev, evidence):
                    if ev.get("turn_id") is not None:
                        ids.append(ev["turn_id"])
                    ids.extend(ev.get("turn_ids") or [])
                if ids:
                    try:
                        merged["turn_ids"] = sorted({int(t) for t in ids})
                    except (TypeError, ValueError):
                        merged["turn_ids"] = sorted({str(t) for t in ids})
                # Bug 33 (audit): the payload must merge too, or m12's pending union
                # (evidence_ids / observations / episodes) never lands and the
                # "seen >=2" rules freeze on the first filing.
                old_pl = row[3] if len(row) > 3 and isinstance(row[3], dict) else {}
                new_pl = {**old_pl, **payload}
                def _union(key, srcs):
                    out = []
                    for s in srcs:
                        for v in (s.get(key) or []):
                            if v not in out:
                                out.append(v)
                    return out
                ev_ids = _union("evidence_ids", (old_pl, payload))
                if ev_ids:
                    new_pl["evidence_ids"] = ev_ids
                if len(ev_ids) >= 2:
                    new_pl.pop("pending", None)
                # episodes/filings accumulate like turn_ids (bug 3)
                eps = []
                for s in (old_ev, evidence):
                    for e in (s.get("episodes") or []):
                        if e not in eps:
                            eps.append(e)
                if eps:
                    merged["episodes"] = eps
                if isinstance(old_ev.get("filings"), int) or isinstance(evidence.get("filings"), int):
                    merged["filings"] = int(old_ev.get("filings") or 0) + int(evidence.get("filings") or 0)
                mids = _union("memory_ids", (old_ev, evidence))
                if mids:
                    merged["memory_ids"] = mids
                conn.execute(
                    """
                    update proposals
                    set confidence = greatest(confidence, %s),
                        evidence = %s,
                        payload = %s,
                        updated_at = now()
                    where id = %s
                    """,
                    (confidence, Jsonb(merged), Jsonb(new_pl), row[0]),
                )
                conn.commit()
                return {"id": row[0], "deduped": True, "status": "proposed"}

    cur = conn.execute(
        """
        insert into proposals (kind, scope, payload, evidence, confidence, status, note)
        values (%s, %s, %s, %s, %s, 'proposed', %s)
        returning id
        """,
        (kind, scope, Jsonb(payload), Jsonb(evidence), confidence, note),
    )
    new_id = cur.fetchone()[0]
    conn.commit()
    return {"id": new_id, "deduped": False, "status": "proposed"}


def list_proposals(conn, status="proposed", kind=None, scope=None, limit=50, offset=0):
    """Return proposals as plain JSON-serializable dicts, newest first."""
    if status is not None and status not in PROPOSAL_STATUSES:
        raise ValueError(f"status must be one of {PROPOSAL_STATUSES} or None")
    limit = max(1, min(200, int(limit)))
    offset = max(0, int(offset))
    clauses = []
    params = []
    if status is not None:
        clauses.append("status = %s")
        params.append(status)
    if kind is not None:
        clauses.append("kind = %s")
        params.append(kind)
    if scope is not None:
        clauses.append("scope = %s")
        params.append(scope)
    where = (" where " + " and ".join(clauses)) if clauses else ""
    sql = (
        "select id, kind, scope, payload, evidence, confidence, status, note, "
        "created_at, updated_at, decided_at "
        f"from proposals{where} "
        "order by created_at desc, id desc limit %s offset %s"
    )
    params.extend([limit, offset])
    rows = conn.execute(sql, params).fetchall()
    return [_as_dict(row) for row in rows]


def _as_dict(row) -> dict:
    return {
        "id": int(row[0]),
        "kind": row[1],
        "scope": row[2],
        "payload": row[3],
        "evidence": row[4],
        "confidence": float(row[5]),
        "status": row[6],
        "note": row[7],
        "created_at": row[8].isoformat() if row[8] else None,
        "updated_at": row[9].isoformat() if row[9] else None,
        "decided_at": row[10].isoformat() if row[10] else None,
    }


def get_proposal(conn, proposal_id: int):
    """One proposal by id in the same dict shape as list_proposals, or None."""
    row = conn.execute(
        "select id, kind, scope, payload, evidence, confidence, status, note, "
        "created_at, updated_at, decided_at from proposals where id = %s",
        (int(proposal_id),),
    ).fetchone()
    return _as_dict(row) if row is not None else None


def decide(conn, proposal_id, status, note=None):
    """Approve or reject a proposed row; no-op if missing or already decided."""
    if status not in ("approved", "rejected"):
        raise ValueError("status must be 'approved' or 'rejected'")
    row = conn.execute("select status from proposals where id = %s", (proposal_id,)).fetchone()
    if row is None or row[0] != "proposed":
        return {"id": int(proposal_id), "status": row[0] if row else None, "changed": False}
    if note is None:
        conn.execute(
            """
            update proposals
            set status = %s, decided_at = now(), updated_at = now()
            where id = %s and status = 'proposed'
            """,
            (status, proposal_id),
        )
    else:
        conn.execute(
            """
            update proposals
            set status = %s, decided_at = now(), updated_at = now(), note = %s
            where id = %s and status = 'proposed'
            """,
            (status, note, proposal_id),
        )
    conn.commit()
    return {"id": int(proposal_id), "status": status, "changed": True}


def expire_old(conn, days=30):
    """Expire proposed rows older than `days`; returns the number expired."""
    days = int(days)
    if days <= 0:
        raise ValueError("days must be > 0")
    cur = conn.execute(
        """
        update proposals
        set status = 'expired', decided_at = now(), updated_at = now()
        where status = 'proposed'
          and created_at < now() - (%s * interval '1 day')
        """,
        (days,),
    )
    conn.commit()
    return cur.rowcount


def counts(conn):
    """Return per-status and per-kind counts over all rows."""
    result = {s: 0 for s in PROPOSAL_STATUSES}
    result["by_kind"] = {k: 0 for k in PROPOSAL_KINDS}
    for status, n in conn.execute("select status, count(*) from proposals group by status").fetchall():
        result[status] = int(n)
    for kind, n in conn.execute("select kind, count(*) from proposals group by kind").fetchall():
        result["by_kind"][kind] = int(n)
    return result
