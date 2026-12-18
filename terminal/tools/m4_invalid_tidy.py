#!/usr/bin/env python3
"""m4_invalid_tidy.py - retire the superseded/invalid dead weight (everos-port Phase 0.6).

Invalid rows (invalid_at stamped) are kept for the version chain, but an invalid row that
nothing points at (no other row's superseded_by names it), is not pinned, and has been dead
for more than --days is junk that only bloats the store (measured 2026-12-16: 1,300 invalid
rows, 718 of them old + unreferenced). Tidy removes those, recording each one in the
`purges` ledger first (sha256 + 200-char head) so the scar survives the delete.

    python3 tools/m4_invalid_tidy.py --dry-run
    python3 tools/m4_invalid_tidy.py --apply --days 30       # delete + VACUUM ANALYZE
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from serve.memory import attach                                   # noqa: E402

PURGE_REASON = "superseded/invalid junk row, no scar value (tidy)"
ACTOR = "strata-tidy"


# The delete-time guard (item 9): re-evaluated by the DELETE itself, so a pin (or a new
# superseded_by / pages.source reference) landing between candidate selection and the delete
# still wins. pages.source is the jsonb evidence-id array a page was written from.
_GUARD = ("not pinned"
          " and not exists (select 1 from memories b where b.superseded_by = m.id)"
          " and not exists (select 1 from pages p where jsonb_typeof(p.source) = 'array'"
          "                 and p.source @> jsonb_build_array(m.id))")


def purgable_invalid(conn, days: int = 30) -> list[tuple[int, str]]:
    """(id, text) of invalid rows older than `days` that are not pinned and not referenced by
    any surviving row's superseded_by (a chain target is a scar, not junk) nor by any page's
    source evidence list."""
    rows = conn.execute(
        "select m.id, m.text from memories m"
        " where m.invalid_at is not null"
        " and m.invalid_at < now() - (%s * interval '1 day')"
        f" and {_GUARD}"
        " order by m.id", (int(days),)).fetchall()
    return [(int(r[0]), r[1] or "") for r in rows]


def purge_invalid(conn, days: int = 30, apply: bool = False, limit: int = 0) -> dict:
    """Delete purgable invalid rows, ledgering each row this pass actually removed
    (the DELETE re-checks pinned/references at delete time). No vacuum here."""
    days = int(days)
    if days < 0:
        raise ValueError("days must be >= 0")
    rows = purgable_invalid(conn, days)
    if limit and limit > 0:
        rows = rows[:limit]
    if not apply:
        return {"candidates": len(rows), "purged": 0, "ids": [r[0] for r in rows],
                "skipped_raced": 0}
    ids, skipped = [], 0
    for rid, text in rows:
        # Guarded delete FIRST (the guard is re-checked by this statement, at delete time):
        # only a row this delete actually removed earns a purges-ledger entry. The old
        # order (ledger + embedding delete, then an unguarded delete) erased the vector of
        # a row that a last-second pin had just saved, and ledgered rows never purged.
        # (On a non-autocommit connection both statements share the closing transaction;
        # on the CLI's autocommit connection a crash in between loses only the ledger line.)
        gone = conn.execute(
            f"delete from memories m where m.id = %s and m.invalid_at is not null"
            f" and {_GUARD} returning m.id", (rid,)).fetchall()
        if not gone:
            skipped += 1        # pinned / referenced / revived after selection - its guard won
            continue
        conn.execute(
            "insert into purges(mem_id,text_hash,text_head,reason,actor,ts)"
            " values(%s,%s,%s,%s,%s,now())",
            (rid, hashlib.sha256(text.encode("utf-8", "replace")).hexdigest(),
             text[:200], PURGE_REASON, ACTOR))
        conn.execute("delete from embeddings where id = %s", (rid,))   # cascade already took it; belt and braces
        ids.append(rid)
    if not conn.autocommit:
        conn.commit()
    return {"candidates": len(rows), "purged": len(ids), "ids": ids,
            "skipped_raced": skipped}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=os.environ.get("STRATA_STORE", "/tank/store/memory-eval"))
    ap.add_argument("--days", type=int, default=30, help="invalid rows dead longer than N days")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--no-vacuum", action="store_true")
    a = ap.parse_args()
    conn = attach(a.dir, autocommit=True)
    try:
        res = purge_invalid(conn, a.days, apply=a.apply, limit=a.limit)
        if a.apply and res["purged"] and not a.no_vacuum:
            conn.execute("vacuum analyze memories")
            conn.execute("vacuum analyze embeddings")
            res["vacuumed"] = True
        else:
            res["vacuumed"] = False
    finally:
        conn.close()
    if a.apply:
        print(f"invalid tidy: purged {res['purged']} rows dead >{a.days}d "
              f"({res.get('skipped_raced', 0)} candidate(s) spared by the delete-time pin/reference guard; "
              f"vacuum {res['vacuumed']})")
    else:
        print(f"dry run: {res['candidates']} invalid rows dead >{a.days}d are purgable "
              f"(unreferenced, not pinned); --apply deletes them with purges-ledger entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
