#!/usr/bin/env python3
"""m14_proposals.py - review and auto-promote the proposals quarantine (everos-port Phase 0.4).

The curation sweep no longer writes scored candidates straight into memories: it files them
in the `proposals` table (op=propose). This tool is the reviewed exit.

    python tools/m14_proposals.py              # report only: what would promote / hold / skip
    python tools/m14_proposals.py --apply      # promote eligible rows (op=promote) + expire old

Auto-promote rules (pre-registered in the 2026-12-16 port plan):
  (a) the same normalized fact was seen in >= 2 distinct turns (evidence.turn_ids);
  (b) user-stated (ATTR user + a verbatim quote that grounded) DEC or taboo-lane fact.
Never auto-promoted: sensitive subjects (politics/religion/health/finance/family), task or
session state, session-lane rows, or anything with no text. Everything else HOLDS for human
review, and proposed rows older than --expire-days expire unanswered.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from serve import memory_gate                                      # noqa: E402
from serve.memory_proposals import expire_old                      # noqa: E402


def classify_proposal(p: dict) -> tuple[str, str]:
    """Pure law: one proposal row -> ('promote'|'hold'|'skip', reason)."""
    payload = p.get("payload") if isinstance(p.get("payload"), dict) else {}
    prov = payload.get("provenance") if isinstance(payload.get("provenance"), dict) else {}
    text = str(payload.get("text") or "")
    klass = str(payload.get("class") or "")
    lane = str(prov.get("lane") or payload.get("lane") or "fact")
    if not text.strip():
        return ("skip", "no-text")
    if memory_gate.is_task_state(text):
        return ("skip", "task-state")
    p_kind = str(p.get("kind") or payload.get("kind") or "fact").strip().lower()
    if p_kind == "profile" and str(payload.get("section") or "") == "Do not record":
        # everos-port 2.1: recording a veto retires matching rows - a person's review
        # call in the weekly report, never an unattended auto-promote. (Checked before
        # the sensitive skip: naming the topic to exclude it is the point.)
        return ("hold", "do-not-record needs human review")
    kind = memory_gate.sensitive_kind(text, klass)
    if kind:
        return ("skip", f"sensitive:{kind}")
    if lane == "session":
        return ("skip", "session-lane")
    if p_kind == "profile":
        # everos-port 2.1: a profile item promotes on >=2 distinct evidence observations
        # (pending items hold by construction until reflection re-files them merged);
        # one observation always waits for review, however confident it reads.
        if payload.get("pending"):
            return ("hold", "pending: needs a second observation")
        ev0 = p.get("evidence") if isinstance(p.get("evidence"), dict) else {}
        ev_ids = {int(i) for i in (payload.get("evidence_ids") or [])} | \
                 {int(i) for i in (ev0.get("memory_ids") or [])}
        if len(ev_ids) >= 2:
            return ("promote", "profile: >=2 evidence observations")
        return ("hold", "profile: one observation; needs a second or review")
    attr = str(prov.get("attribution") or payload.get("attr") or "").strip().lower()
    quote = str(prov.get("source_quote") or payload.get("quote") or "").strip()
    quote_ok = prov.get("quote_ok", True) is not False
    if attr == "user" and quote and quote_ok and (klass.upper().startswith("DEC") or lane == "taboo"):
        return ("promote", "user-stated decision/taboo")
    ev = p.get("evidence") if isinstance(p.get("evidence"), dict) else {}
    turns = {t for t in (ev.get("turn_ids") or []) if t is not None}
    if ev.get("turn_id") is not None:
        turns.add(ev["turn_id"])
    if len(turns) >= 2:
        return ("promote", "seen in >=2 turns")
    return ("hold", "one observation; needs a second or review")


def _http(url: str, payload: dict, timeout: float = 60.0):
    req = urllib.request.Request(
        url.rstrip("/") + "/memory", data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}")
        except Exception:                                          # noqa: BLE001
            return e.code, {}
    except Exception as e:                                         # noqa: BLE001 - transport
        return 0, {"error": {"message": f"transport: {type(e).__name__}: {e}"[:160]}}


def _expire(store_dir: str, days: int) -> int:
    from serve.memory import attach                             # lazy: report mode needs no DB
    conn = attach(store_dir)
    try:
        return expire_old(conn, days)
    finally:
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=os.environ.get("STRATA_URL", "http://127.0.0.1:8005"))
    ap.add_argument("--dir", default=os.environ.get("STRATA_STORE", "/home/eugene/Strata-data/memory-eval"))
    ap.add_argument("--apply", action="store_true",
                    help="promote eligible proposals and expire proposed rows older than --expire-days")
    ap.add_argument("--limit", type=int, default=200, help="max proposed rows to scan (1-200)")
    ap.add_argument("--scope", default="", help="only proposals in this scope")
    ap.add_argument("--expire-days", type=int, default=30)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    body = {"op": "proposals", "status": "proposed", "limit": max(1, min(200, a.limit))}
    if a.scope:
        body["scope"] = a.scope
    st, r = _http(a.url, body)
    if st != 200:
        print(f"m14: op=proposals failed HTTP {st}: {str(r)[:200]}", file=sys.stderr)
        return 2
    rows = r.get("proposals") or []
    counts = r.get("counts") or {}
    promote, hold, skip = [], [], []
    for p in rows:
        act, why = classify_proposal(p)
        (promote if act == "promote" else hold if act == "hold" else skip).append((p, why))

    if not a.quiet:
        print(f"proposals: {len(rows)} proposed scanned · counts {json.dumps(counts, sort_keys=True)}")
        for p, why in promote:
            payload = p.get("payload") or {}
            print(f"  PROMOTE #{p['id']} [{why}] {payload.get('class', '')} ({p.get('scope', '')}) "
                  f"{str(payload.get('text', ''))[:100]}")
        reasons = {}
        for _, why in skip:
            reasons[why] = reasons.get(why, 0) + 1
        print(f"  hold={len(hold)} skip={len(skip)}"
              + (f" ({', '.join(f'{k}={v}' for k, v in sorted(reasons.items()))})" if reasons else ""))
    if not a.apply:
        print(f"dry run: would promote {len(promote)}, hold {len(hold)}, skip {len(skip)}; "
              "re-run with --apply to promote and expire")
        return 0

    done = failed = 0
    for p, why in promote:
        st, r = _http(a.url, {"op": "promote", "id": p["id"]})
        prop = (r or {}).get("proposal") or {}
        if st == 200 and prop.get("status") == "approved":
            done += 1
            if not a.quiet:
                print(f"  promoted #{p['id']} -> memory {prop.get('memory_id')} ({why})")
        else:
            failed += 1
            print(f"  promote #{p['id']} failed HTTP {st}: {str(r)[:160]}", file=sys.stderr)
    expired = _expire(a.dir, a.expire_days)
    print(f"m14: promoted {done}, failed {failed}, expired {expired} (older than {a.expire_days}d)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
