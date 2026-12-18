#!/usr/bin/env python3
"""m15_prune_turns.py - turn-journal retention (everos-port Phase 0.6).

The `turns` table is the curation journal: every completed exchange, with its text. Processed
turns stay there forever (measured 2026-12-16: 47,518 turns, 63 MB, oldest 2026-10-11). Only
PENDING turns (processed = 0) still need to be read by the sweep; a processed turn older than
--days is done and is deleted. The `purges` ledger and every memory row are untouched.

Horizon alignment (item 38): m14_proposals expires proposed rows after 30 days
(EXPIRE_DAYS_DEFAULT there). Pruning turns at the same 30 days raced that expiry - a
turn could vanish while a proposal citing it was still live/undecided. The default
retention is therefore expiry + 15 days margin (45d), AND the delete additionally
spares any turn still referenced by a proposed proposal's evidence (turn_id/turn_ids),
whatever --days says. An explicit --days <= 30 warns: it undercuts the expiry horizon.

    python3 tools/m15_prune_turns.py --dry-run
    python3 tools/m15_prune_turns.py --days 45          # delete + VACUUM ANALYZE turns
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from serve.memory import attach                                   # noqa: E402

PROPOSAL_EXPIRY_DAYS = 30     # mirror of m14_proposals.EXPIRE_DAYS_DEFAULT - keep in sync
RETENTION_MARGIN_DAYS = 15
DEFAULT_DAYS = PROPOSAL_EXPIRY_DAYS + RETENTION_MARGIN_DAYS   # 45: turns outlive proposals

# A processed turn still cited by a live proposal is evidence, not journal junk - sparing
# it at ANY --days is what makes the 45d default a belt over the guard's suspenders.
_REFERENCED = ("not exists (select 1 from proposals p where p.status = 'proposed'"
               " and (p.evidence->>'turn_id' = turns.id::text"
               "      or (jsonb_typeof(p.evidence->'turn_ids') = 'array'"
               "          and exists (select 1 from jsonb_array_elements_text(p.evidence->'turn_ids') t"
               "                      where t = turns.id::text))))")


def prune_turns(conn, days: int = DEFAULT_DAYS, dry_run: bool = False, vacuum: bool = False) -> dict:
    """Delete processed turns older than `days` (default: proposal expiry + margin);
    return counts. Pending turns are never deleted, and neither is a processed turn
    still referenced by a proposed proposal's evidence."""
    days = int(days)
    if days < 1:
        raise ValueError("days must be >= 1")
    total = conn.execute("select count(*) from turns").fetchone()[0]
    stale = conn.execute(
        "select count(*) from turns where processed <> 0"
        f" and {_REFERENCED}"
        " and created_at < now() - (%s * interval '1 day')", (days,)).fetchone()[0]
    pending_old = conn.execute(
        "select count(*) from turns where processed = 0"
        " and created_at < now() - (%s * interval '1 day')", (days,)).fetchone()[0]
    out = {"days": days, "turns_total": int(total), "processed_old": int(stale),
           "pending_old_kept": int(pending_old), "deleted": 0, "vacuumed": False}
    if dry_run or not stale:
        return out
    cur = conn.execute(
        "delete from turns where processed <> 0"
        f" and {_REFERENCED}"
        " and created_at < now() - (%s * interval '1 day')",
        (days,))
    out["deleted"] = int(cur.rowcount or 0)
    if not conn.autocommit:
        conn.commit()
    if vacuum:
        conn.execute("vacuum analyze turns")
        out["vacuumed"] = True
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=os.environ.get("STRATA_STORE", "/tank/store/memory-eval"))
    ap.add_argument("--days", type=int, default=int(os.environ.get("STRATA_TURN_DAYS", str(DEFAULT_DAYS))),
                    help=f"delete processed turns older than N days (default {DEFAULT_DAYS} = "
                         f"m14 proposal expiry {PROPOSAL_EXPIRY_DAYS}d + {RETENTION_MARGIN_DAYS}d margin; "
                         "turns still cited by a live proposal are kept at any setting)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-vacuum", action="store_true", help="skip VACUUM ANALYZE turns after a delete")
    a = ap.parse_args()
    if a.days <= PROPOSAL_EXPIRY_DAYS:
        print(f"WARNING: --days {a.days} <= proposal expiry ({PROPOSAL_EXPIRY_DAYS}d): turns "
              "can be pruned while proposals citing them are still live (the delete guard "
              "spares cited turns, but uncited evidence ages out with the proposal)", file=sys.stderr)
    conn = attach(a.dir, autocommit=True)
    try:
        res = prune_turns(conn, a.days, dry_run=a.dry_run, vacuum=not a.no_vacuum)
    finally:
        conn.close()
    if a.dry_run:
        print(f"dry run: turns total {res['turns_total']}; would delete {res['processed_old']} processed "
              f"older than {a.days}d (keeping {res['pending_old_kept']} pending old turns)")
    else:
        print(f"pruned {res['deleted']} processed turns older than {a.days}d "
              f"(pending old turns kept: {res['pending_old_kept']}; vacuum: {res['vacuumed']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
