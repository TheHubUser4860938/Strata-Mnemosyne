#!/usr/bin/env python3
"""m14_proposals.py - review and auto-promote the proposals quarantine (everos-port Phase 0.4).

The curation sweep no longer writes scored candidates straight into memories: it files them
in the `proposals` table (op=propose). This tool is the reviewed exit.

    python tools/m14_proposals.py              # report only: what would promote / hold / skip
    python tools/m14_proposals.py --apply      # promote eligible rows (op=promote) + expire old

Auto-promote rules (pre-registered in the 2026-12-16 port plan):
  (a) the same normalized fact was seen in >= 2 distinct filing EPISODES - not merely
      >= 2 turn ids inside ONE filing. m18_cases files a whole work episode's turn_ids
      in a single case proposal, so counting len(turn_ids) auto-promoted a case off one
      episode. Rule (a) therefore counts distinct episodes (explicit `episodes` /
      `filings` evidence, or >= 2 separate proposal rows with the same normalized text);
      the legacy fact path (curate_loop files ONE turn per filing and the server dedupe
      accumulates turn_ids across re-filings) still counts accumulated turns;
  (b) user-stated (ATTR user + a verbatim quote that grounded: quote_ok must be present
      and true - absent means NOT grounded) DEC or taboo-lane fact.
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
from serve.memory_proposals import expire_old, normalize           # noqa: E402

EXPIRE_DAYS_DEFAULT = 30        # shared horizon: m15_prune_turns keeps turns past this + margin
PAGE_SIZE = 200                 # the server caps one op=proposals page at 200; we page by offset


def _episode_evidence(p: dict) -> tuple[int, bool]:
    """(distinct filing episodes, explicit?) from a proposal's evidence.

    Explicit schema (m18_cases, fixed): evidence.episodes = [[turn ids of episode 1], ...]
    and/or evidence.filings = number of separate filings the server dedupe merged. One
    episode carrying 30 turn_ids is ONE episode - that is the whole point of counting
    episodes instead of turn ids. Returns (0, False) when no explicit episode evidence
    is present, so the caller falls back to the legacy turn count.
    """
    ev = p.get("evidence") if isinstance(p.get("evidence"), dict) else {}
    payload = p.get("payload") if isinstance(p.get("payload"), dict) else {}
    pev = payload.get("evidence") if isinstance(payload.get("evidence"), dict) else {}
    sources = [ev, pev]
    for src in sources:
        for key in ("episodes", "filing_episodes", "turn_episodes", "episode_turn_ids"):
            v = src.get(key)
            if isinstance(v, (list, tuple)) and v:
                eps = {tuple(x) if isinstance(x, (list, tuple)) else (x,)
                       for x in v}
                return len(eps), True
        for key in ("episode_ids",):
            v = src.get(key)
            if isinstance(v, (list, tuple)) and v:
                return len(set(v)), True
        filings = src.get("filings") or src.get("filing_count")
        if isinstance(filings, bool):
            filings = None
        if isinstance(filings, int) and filings >= 1:
            return filings, True
    return 0, False


def _peer_proposal_count(p: dict, peers) -> int:
    """Separate proposal rows (besides p itself) with the same kind/scope/normalized text:
    distinct filings that did NOT dedupe into one row also count as distinct sightings."""
    if not peers:
        return 0
    payload = p.get("payload") if isinstance(p.get("payload"), dict) else {}
    key = (str(p.get("kind") or ""), str(p.get("scope") or ""), normalize(str(payload.get("text") or "")))
    n = 0
    for q in peers:
        if q is p or q.get("id") == p.get("id"):
            continue
        qp = q.get("payload") if isinstance(q.get("payload"), dict) else {}
        if (str(q.get("kind") or ""), str(q.get("scope") or ""),
                normalize(str(qp.get("text") or ""))) == key:
            n += 1
    return n


def classify_proposal(p: dict, peers=None) -> tuple[str, str]:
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
        ev0 = p.get("evidence") if isinstance(p.get("evidence"), dict) else {}
        try:
            ev_mem = {int(i) for i in (ev0.get("memory_ids") or [])}
        except (TypeError, ValueError):
            ev_mem = set()
        # Stale-pending path (m12 item 33): the server dedupe merges evidence but never
        # the payload, so a re-filed pending proposal keeps payload.pending=True forever
        # while its evidence.memory_ids carries the merged union m12 sent. >=2 there is a
        # real second observation - promote despite the stale flag. A still-pending row
        # (evidence < 2) holds exactly as before.
        if len(ev_mem) >= 2:
            return ("promote", "profile: >=2 evidence observations")
        if payload.get("pending"):
            return ("hold", "pending: needs a second observation")
        try:
            ev_ids = {int(i) for i in (payload.get("evidence_ids") or [])} | ev_mem
        except (TypeError, ValueError):
            ev_ids = ev_mem
        if len(ev_ids) >= 2:
            return ("promote", "profile: >=2 evidence observations")
        return ("hold", "profile: one observation; needs a second or review")
    attr = str(prov.get("attribution") or payload.get("attr") or "").strip().lower()
    quote = str(prov.get("source_quote") or payload.get("quote") or "").strip()
    # quote_ok absent means NOT grounded (fail closed): only an explicit true counts.
    # The old default-True let a filer that never checked the quote auto-promote on DEC.
    quote_ok = prov.get("quote_ok", payload.get("quote_ok")) is True
    if attr == "user" and quote and quote_ok and (klass.upper().startswith("DEC") or lane == "taboo"):
        return ("promote", "user-stated decision/taboo")
    ev = p.get("evidence") if isinstance(p.get("evidence"), dict) else {}
    turns = {t for t in (ev.get("turn_ids") or []) if t is not None}
    if ev.get("turn_id") is not None:
        turns.add(ev["turn_id"])
    episodes, explicit = _episode_evidence(p)
    if explicit and episodes >= 2:
        return ("promote", "seen in >=2 episodes")
    if _peer_proposal_count(p, peers) >= 1:
        return ("promote", "seen in >=2 proposals")
    if explicit:
        return ("hold", "one episode; needs a second episode or review")
    if p_kind == "case":
        # Legacy m18 row: one proposal = one whole episode, however many turn_ids it
        # carries. Without explicit episode evidence (or a second proposal row) a case
        # never auto-promotes off a single episode's turn list.
        return ("hold", "case: one episode; needs a second episode or review")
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


def _fetch_all_proposals(url: str, scope: str = "", total_limit: int = 0, http_fn=None):
    """Page op=proposals by offset until a short page (the server caps one page at 200,
    newest first - scanning only the newest 200 silently hid the older queue from expiry
    and review). total_limit <= 0 means all. Returns (rows, counts, status, raw)."""
    http_fn = http_fn or _http
    rows, counts, offset = [], {}, 0
    while True:
        want = PAGE_SIZE
        if total_limit and total_limit > 0:
            want = min(PAGE_SIZE, total_limit - len(rows))
            if want <= 0:
                break
        body = {"op": "proposals", "status": "proposed", "limit": want, "offset": offset}
        if scope:
            body["scope"] = scope
        st, r = http_fn(url, body)
        if st != 200:
            return rows, counts, st, r
        page = r.get("proposals") or []
        counts = r.get("counts") or counts
        rows.extend(page)
        offset += len(page)
        if len(page) < want:
            break
    return rows, counts, 200, {}


def _stats_store_paths(stats) -> list[str]:
    """Path-looking store values anywhere in a stats payload (the wire carries no canonical
    dir today, so this finds one only if a future server reports it)."""
    out: list[str] = []
    if isinstance(stats, dict):
        for k, v in stats.items():
            if isinstance(v, str) and "/" in v and any(s in str(k).lower()
                                                      for s in ("dir", "store", "pgdata", "path")):
                out.append(v)
            else:
                out.extend(_stats_store_paths(v))
    elif isinstance(stats, (list, tuple)):
        for v in stats:
            out.extend(_stats_store_paths(v))
    return out


def store_mismatch(url: str, store_dir: str, explicit_both: bool, stats=None) -> tuple[str, bool]:
    """(message, hard_error). --url talks to a server (promote) while --dir is read directly
    (expire): if both were handed over explicitly they can point at DIFFERENT stores and the
    tool would promote in one and expire in the other. When the server's stats name its store
    and it differs, that is a hard error; when the wire cannot say (today), warn loudly."""
    if stats:
        want = os.path.abspath(os.path.expanduser(str(store_dir)))
        for p in _stats_store_paths(stats):
            if os.path.abspath(os.path.expanduser(p)) != want:
                return (f"--url {url} reports store {p!r} but --dir is {store_dir!r}: "
                        "refusing to promote in one store and expire in another", True)
        return ("", False)
    if explicit_both:
        return (f"WARNING: both --url ({url}) and --dir ({store_dir}) were given explicitly; "
                "promote goes through the URL while expire reads --dir directly, and the "
                "server does not report its store on the wire - make sure both name the "
                "same store", False)
    return ("", False)


def _get_stats(url: str):
    try:
        req = urllib.request.Request(url.rstrip("/") + "/memory")
        with urllib.request.urlopen(req, timeout=10) as r:
            body = json.loads(r.read().decode() or "{}")
        return body.get("stats") if isinstance(body, dict) else None
    except Exception:                                          # noqa: BLE001 - best effort
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=None,
                    help="server URL (default: $STRATA_URL or http://127.0.0.1:8006)")
    ap.add_argument("--dir", default=None,
                    help="store dir for direct expiry (default: $STRATA_STORE or /tank/store/memory-eval)")
    ap.add_argument("--apply", action="store_true",
                    help="promote eligible proposals and expire proposed rows older than --expire-days")
    ap.add_argument("--limit", type=int, default=0,
                    help="max proposed rows to scan, paged 200 at a time (0 = all)")
    ap.add_argument("--scope", default="", help="only proposals in this scope")
    ap.add_argument("--expire-days", type=int, default=EXPIRE_DAYS_DEFAULT)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    a.url = a.url or os.environ.get("STRATA_URL") or "http://127.0.0.1:8006"
    a.dir = a.dir or os.environ.get("STRATA_STORE") or "/tank/store/memory-eval"

    explicit_both = (any(x == "--url" or x.startswith("--url=") for x in sys.argv[1:])
                     and any(x == "--dir" or x.startswith("--dir=") for x in sys.argv[1:]))
    stats = _get_stats(a.url) if explicit_both else None
    msg, hard = store_mismatch(a.url, a.dir, explicit_both, stats)
    if msg:
        print(f"m14: {msg}", file=sys.stderr)
        if hard:
            return 2

    rows, counts, st, r = _fetch_all_proposals(a.url, a.scope, a.limit)
    if st != 200:
        print(f"m14: op=proposals failed HTTP {st}: {str(r)[:200]}", file=sys.stderr)
        return 2
    promote, hold, skip = [], [], []
    for p in rows:
        act, why = classify_proposal(p, peers=rows)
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
