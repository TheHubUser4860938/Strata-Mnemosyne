#!/usr/bin/env python3
"""m18_cases.py — everos-port 1.2 deferred pass (decision 3A).

Group journal turns into work episodes and propose CASES from groups that show a
real outcome. Weekly, idle-gated, dry-run by default.

Pipeline:
  load_turns (last N days) -> group_turns (scope change / gap) -> per group:
  build_prompt -> ask (m17 xhigh model) -> parse_case (strict JSON, evidence
  quote verified against the transcript) -> propose_all (POST /memory op=propose).

A case PROMOTES server-side via op=promote into remember_case; this tool only
ever files proposals. Nothing here writes memory directly.
"""

import argparse
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

# m17-style import bootstrap: tools dir (for m17_distill_skills) + ROOT (for serve.*).
# ROOT is parents[1] of this file (terminal/), so serve.memory / serve.memory_procedural
# resolve regardless of the caller's cwd.
TOOLS = Path(__file__).resolve().parent
ROOT = Path(__file__).parents[1]
for _p in (str(TOOLS), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m17_distill_skills import ask, wait_for_idle  # noqa: E402

import serve.memory_procedural as P  # noqa: E402
from serve.memory import attach  # noqa: E402

# Evidence kinds that count as a real outcome. "none" is the fallback when the
# model cannot back its claim with a verbatim transcript quote.
ALLOWED_KINDS = ("test", "command_exit_0", "user_confirmed")
# Hard cap on transcript chars fed to the model; long episodes get truncated
# rather than blowing the context window. The cap keeps HEAD + TAIL (outcomes live
# at the end of an episode - a head-only cut fed the model the asking and hid the
# result, so verified outcomes in long episodes could never be quoted back).
TRANSCRIPT_CAP = 12000
PAGE_SIZE = 1000          # load_turns pagination batch (the old LIMIT 5000 silently dropped the newest turns)
# Fixed quality/confidence for tool-filed proposals; server-side promotion is the
# real gate, so we do not try to score here.
QUALITY = 0.7
CONFIDENCE = 0.7


def load_turns(conn, days=14, limit=0):
    """Pull recent journal turns, ordered so grouping is a single pass.

    ORDER BY scope, created_at, id is the contract group_turns relies on: a new
    group starts whenever scope changes or the gap exceeds gap_min. Dicts are
    returned as-is (created_at stays a datetime).

    limit <= 0 means ALL turns in the window, paged by OFFSET in PAGE_SIZE batches.
    The old single `LIMIT 5000` cut the NEWEST turns silently (the ordering is
    oldest-first per scope, so the cap ate the recent episodes - exactly the ones
    carrying fresh outcomes). A positive limit is still honored as an explicit cap.
    """
    out = []
    offset = 0
    while True:
        want = PAGE_SIZE if not limit or limit <= 0 else min(PAGE_SIZE, limit - len(out))
        if want <= 0:
            break
        cur = conn.execute(
            "SELECT id,scope,user_text,assistant_text,created_at FROM turns "
            "WHERE created_at >= now() - (%s * interval '1 day') "
            "ORDER BY scope, created_at, id LIMIT %s OFFSET %s",
            (days, want, offset),
        )
        rows = cur.fetchall()
        for r in rows:
            if isinstance(r, dict):
                out.append(dict(r))
            else:
                # Tuple rows (psycopg default): map positionally to the SELECT order.
                out.append({
                    "id": r[0],
                    "scope": r[1],
                    "user_text": r[2],
                    "assistant_text": r[3],
                    "created_at": r[4],
                })
        offset += len(rows)
        if len(rows) < want:
            break
    return out


def group_turns(turns, gap_min=30):
    """Split an ordered turn list into work episodes.

    New group when scope changes OR the gap from the previous turn in the same
    scope exceeds gap_min minutes. Sorted input is assumed (load_turns orders).
    """
    groups = []
    cur = None
    prev_scope = None
    prev_ts = None
    for t in turns:
        scope = t.get("scope")
        ts = t.get("created_at")
        if (cur is None
                or scope != prev_scope
                or (ts - prev_ts) > timedelta(minutes=gap_min)):
            cur = {
                "scope": scope,
                "turn_ids": [],
                "turns": [],
                "started_at": ts,
                "ended_at": ts,
            }
            groups.append(cur)
        cur["turn_ids"].append(t.get("id"))
        cur["turns"].append(t)
        cur["ended_at"] = ts
        prev_scope = scope
        prev_ts = ts
    return groups


def transcript(group):
    """Render a group as USER/ASSISTANT turns, sanitized for case text."""
    parts = []
    for t in group["turns"]:
        u = P.sanitize_case_text(t.get("user_text") or "")
        a = P.sanitize_case_text(t.get("assistant_text") or "")
        parts.append(f"USER: {u}\nASSISTANT: {a}")
    return "\n\n".join(parts)


def _norm_span(s):
    """Normalize for substring checks (mirrors memory_gate): casefold,
    non-alnum/non-space -> space, collapse whitespace runs."""
    s = (s or "").casefold()
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s)
    return " ".join(s.split())


def build_prompt(group):
    """Strict-JSON extraction prompt for one episode.

    The model is told to record ONLY what the transcript states; the evidence
    quote is later verified server-of-truth-style against the transcript itself,
    so a hallucinated outcome fails verification and degrades to kind=none.
    """
    header = (
        "You extract worked cases from a work-session transcript. Record ONLY what the transcript "
        "states. NEVER infer times, versions, results, names, or success no turn states.\n"
        'Return STRICT JSON only: {"case": {"task_intent":"...","outcome":"...","approach":"...",\n'
        '"key_insight":"...","evidence_kind":"test|command_exit_0|user_confirmed|none",\n'
        '"evidence_quote":"verbatim words from the transcript proving the outcome, or empty"}}\n'
        'If the group shows no completed task with an outcome, return {"case": null}.\n'
        "task_intent must name ONE concrete completed task in under 200 characters; if the group "
        "contains many unrelated tasks, return null instead of blending them.\n"
        "evidence_kind is test/command_exit_0/user_confirmed ONLY when evidence_quote is a verbatim "
        "transcript substring proving it; otherwise none with an empty quote."
    )
    t = transcript(group)
    if len(t) > TRANSCRIPT_CAP:
        # Head + tail, not head only: the outcome evidence sits at the END of an
        # episode, and parse_case verifies the quote against the full transcript -
        # a head-only cap made long episodes unverifiable by construction.
        head_n = TRANSCRIPT_CAP // 2
        tail_n = TRANSCRIPT_CAP - head_n
        t = (t[:head_n]
             + f"\n\n[...truncated {len(t) - TRANSCRIPT_CAP} chars from the middle...]\n\n"
             + t[-tail_n:])
    ids = ", ".join(str(i) for i in group["turn_ids"])
    return f"{header}\n\nSCOPE: {group['scope']}\nTURN IDS: {ids}\n\n{t}"


def _extract_json(raw):
    """Fence-strip then json.loads, with a first{-/last} substring fallback.

    Models sometimes wrap JSON in ``` fences or add prose; the substring fallback
    rescues the common cases. Raises ValueError if nothing parses (main treats
    that as FAILED for the group and moves on).
    """
    m = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
    if m:
        raw = m.group(1)
    try:
        return json.loads(raw)
    except Exception:
        pass
    i, j = raw.find("{"), raw.rfind("}")
    if i >= 0 and j > i:
        return json.loads(raw[i:j + 1])
    raise ValueError("no JSON object in model output")


def parse_case(text, group):
    """Parse model output into a case dict, or None for {"case": null}.

    task_intent/outcome are sanitized+collapsed and must be non-empty (else
    ValueError). evidence_kind is casefolded and forced to "none" when invalid.
    verified requires a real kind, a normalized quote of >=8 chars, and that the
    quote is a normalized substring of the transcript — this is what keeps
    unbacked "success" claims from becoming evidence.
    """
    raw = (text or "").strip()
    obj = _extract_json(raw)
    case = obj.get("case") if isinstance(obj, dict) else None
    if case is None:
        return None
    if not isinstance(case, dict):
        raise ValueError("case is not an object")

    def clean(v):
        return " ".join(P.sanitize_case_text(str(v or "")).split())

    task_intent = clean(case.get("task_intent"))
    outcome = clean(case.get("outcome"))
    if not task_intent or not outcome:
        raise ValueError("case missing task_intent/outcome")
    # Review fix from the first live sample: whole-day agent sessions produced sprawling
    # multi-task intents (300+ chars naming five tasks). One concrete case or none.
    if len(task_intent) > 200 or len(outcome) > 300:
        return None
    approach = clean(case.get("approach"))
    key_insight = clean(case.get("key_insight"))

    kind = str(case.get("evidence_kind") or "").strip().casefold()
    if kind not in ALLOWED_KINDS and kind != "none":
        kind = "none"
    quote = clean(case.get("evidence_quote"))
    nq = _norm_span(quote)
    verified = (
        kind in ALLOWED_KINDS
        and len(nq) >= 8
        and nq in _norm_span(transcript(group))
    )
    return {
        "task_intent": task_intent,
        "outcome": outcome,
        "approach": approach,
        "key_insight": key_insight,
        "verified": verified,
        "evidence": {"kind": kind, "ref": quote} if verified else {},
    }


def covered_turn_ids(proposals):
    """Union of turn_ids already covered by proposed case proposals.

    Reads evidence.turn_ids on the proposal row, and payload.evidence turn_ids
    if present (older rows may have stashed them there).
    """
    covered = set()
    for p in proposals or []:
        if not isinstance(p, dict):
            continue
        ev = p.get("evidence") or {}
        for tid in (ev.get("turn_ids") or []):
            try:
                covered.add(int(tid))
            except (TypeError, ValueError):
                continue
        payload = p.get("payload") or {}
        pev = payload.get("evidence") or {}
        for tid in (pev.get("turn_ids") or []):
            try:
                covered.add(int(tid))
            except (TypeError, ValueError):
                continue
    return covered


def propose_all(url, items, post_fn=None, today=None):
    """File one op=propose body per (group, parsed_case); return the bodies.

    post_fn(body)->body dict; defaults to _post bound to url. today defaults to
    the current date for provenance.
    """
    post = post_fn or (lambda body: _post(url, body))
    today = today or datetime.now().strftime("%Y-%m-%d")
    bodies = []
    for group, parsed in items:
        body = {
            "op": "propose",
            "kind": "case",
            "scope": group["scope"],
            "payload": {
                "text": P.case_text(
                    parsed["task_intent"], parsed["outcome"],
                    parsed["approach"], parsed["key_insight"],
                ),
                "task_intent": parsed["task_intent"],
                "outcome": parsed["outcome"],
                "approach": parsed["approach"],
                "key_insight": parsed["key_insight"],
                "quality": QUALITY,
                "evidence": parsed["evidence"],
                "provenance": {"tool": "m18_cases", "date": today},
            },
            # episodes/filings name the filing unit explicitly: m14's rule (a) counts
            # distinct EPISODES, not the turn_ids of this one episode. turn_ids stays
            # for covered-turn idempotence (covered_turn_ids) and the server dedupe.
            # NOTE: server dedupe (serve/memory_proposals.propose) today accumulates
            # turn_ids but overwrites other evidence keys, so a second filing's
            # episodes list replaces this one - m14 then holds (safe) until the server
            # accumulates episodes/filings like it accumulates turn_ids.
            "evidence": {"turn_ids": group["turn_ids"],
                         "episodes": [list(group["turn_ids"])],
                         "filings": 1},
            "confidence": CONFIDENCE,
        }
        post(body)
        bodies.append(body)
    return bodies


def _post(url, body):
    """POST one JSON body to <url>/memory; RuntimeError on any failure.

    Full URL is required (the m12 ':8006' lesson): the default carries the port.
    """
    target = url.rstrip("/") + "/memory"
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        target, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except Exception as e:
        raise RuntimeError(f"POST {target} failed: {e}") from e
    try:
        out = json.loads(raw)
    except Exception as e:
        raise RuntimeError(f"POST {target} returned non-JSON: {e}") from e
    if not isinstance(out, dict):
        raise RuntimeError(f"POST {target} returned unexpected shape: {out!r}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Group journal turns into episodes and propose worked cases.")
    ap.add_argument("--dir", default=os.environ.get("STRATA_STORE", "/tank/store/memory-eval"),
                    help="memory store dir (default: $STRATA_STORE or /tank/store/memory-eval)")
    ap.add_argument("--url", default=os.environ.get("STRATA_URL", "http://127.0.0.1:8006"),
                    help="FULL server URL incl. port (default: $STRATA_URL or http://127.0.0.1:8006)")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--turn-limit", type=int, default=0,
                    help="max journal turns to load in the window (0 = all, paged; "
                         "the old hard 5000 silently dropped the newest turns)")
    ap.add_argument("--gap-min", type=int, default=30)
    ap.add_argument("--limit-groups", type=int, default=20)
    ap.add_argument("--apply", action="store_true", help="file proposals (default: dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="load+group counts only")
    ap.add_argument("--idle-window", type=int, default=240)
    ap.add_argument("--max-wait", type=int, default=1800)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--no-idle-gate", action="store_true")
    args = ap.parse_args(argv)

    # Load turns, then close immediately: the rest of the run is HTTP-only and
    # should not hold the store open across model calls.
    conn = attach(args.dir)
    try:
        turns = load_turns(conn, days=args.days, limit=args.turn_limit)
    finally:
        conn.close()
    groups = group_turns(turns, gap_min=args.gap_min)

    # Skip episodes already covered by a proposed case (idempotent weekly runs).
    existing = []
    if not args.dry_run:
        existing = _post(args.url, {
            "op": "proposals", "status": "proposed", "kind": "case", "limit": 200,
        }).get("proposals") or []
    covered = covered_turn_ids(existing)
    # Mega-sessions (>40 turns chained by <30-min gaps) dilute into multi-task mush and
    # burned three sample asks on the first live run; they are skipped, not truncated.
    todo = [g for g in groups
            if not set(g["turn_ids"]) <= covered and len(g["turns"]) <= 40][:args.limit_groups]

    print(f"turns={len(turns)} groups={len(groups)} to-process={len(todo)}")
    if args.dry_run:
        print("dry-run: no model calls, no proposals")
        return 0

    items = []
    for g in todo:
        ids = ",".join(str(i) for i in g["turn_ids"])
        if not args.no_idle_gate:
            # Idle gate is fail-closed: never disturb an active session.
            if not wait_for_idle(args.url, args.idle_window, args.max_wait, args.interval):
                print(f"idle gate timeout after {args.max_wait}s; aborting "
                      f"(scope={g['scope']} turns={ids})")
                return 1
        text = ask(args.url, build_prompt(g))
        try:
            parsed = parse_case(text, g)
        except ValueError as e:
            # One bad group must not kill the weekly run; log and move on.
            print(f"FAILED scope={g['scope']} turns={ids}: {e}")
            continue
        if parsed is None:
            print(f"no-case scope={g['scope']} turns={ids}")
            continue
        items.append((g, parsed))

    if not args.apply:
        print(f"would-propose {len(items)}")
        for g, p in items:
            print(f"- [{g['scope']}] {p['task_intent']}")
        return 0

    results = propose_all(args.url, items)
    print(f"filed {len(results)} case proposals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())