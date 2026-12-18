#!/usr/bin/env python3
"""m17_distill_skills - distill verified case clusters into SKILL rows.

WARNING - QUARANTINE BYPASS (item 34): with --apply this tool posts op=skill straight to
/memory, and the server writes an ACTIVE skill row (verified=False, but live in recall).
That bypasses the proposals quarantine every other curation writer goes through
(op=propose -> human/m14 review): a distilled skill is recall-visible the moment this
tool files it, with no review step. m12's skill_updates file proposals instead. The
bypass is KEPT deliberately for now (the sources are >=3 verified cases, gated above),
but it is documented here and warned on every --apply run; routing op=skill through the
quarantine is a server change (serve/server.py op=skill + memory_proposals), out of
scope for this tool - see the --apply help.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
# m4_fold supplies cluster/norm/unpack; serve lives one level up. Keep both importable.
for p in (str(TOOLS), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from serve.memory import attach
from serve import memory_procedural as P
from m4_fold import cluster, norm, unpack


def _clean_ws(x) -> str:
    # Review fix: sanitize first (think/tool blocks out), then collapse - a raw _clean_ws let
    # <think>secret</think> ride into steps/key_insight and on to the write.
    return " ".join(P.sanitize_case_text(str(x or "")).split())


def _as_int(x) -> int:
    try:
        return int(x or 0)
    except (TypeError, ValueError):
        return 0


def load_cases(conn) -> list[dict]:
    # One dominant embedding stamp keeps cosine math comparable; mixed models would poison clusters.
    cur = conn.cursor()
    try:
        cur.execute("SELECT model FROM embeddings GROUP BY model ORDER BY count(*) DESC LIMIT 1")
        row = cur.fetchone()
        if not row:
            return []
        stamp = row[0]
        # Review fix: zip keys must be the SHORT names every consumer reads (memory_id, scope,
        # ...), not the qualified select expressions - as delegated, distill_group KeyErrored.
        cols = [
            "p.memory_id", "m.scope", "m.text", "p.task_intent", "p.approach", "p.outcome",
            "p.key_insight", "p.quality", "p.verified", "p.evidence", "p.file_refs", "p.git_sha", "e.vec",
        ]
        keys = [c.split(".", 1)[1] for c in cols]
        cur.execute(
            f"SELECT {', '.join(cols)} "
            "FROM procedural p "
            "JOIN memories m ON m.id = p.memory_id AND m.invalid_at IS NULL "
            "JOIN embeddings e ON e.id = p.memory_id AND e.model = %s "
            "WHERE p.kind = 'case' ORDER BY p.memory_id",
            (stamp,),
        )
        out = []
        for tup in cur.fetchall():
            r = dict(zip(keys, tup))
            try:
                v = norm(unpack(r["vec"])) if r["vec"] is not None else []
            except Exception:
                v = []
            if not v:
                continue
            r["v"] = v
            out.append(r)
        return out
    finally:
        cur.close()


def eligible(case: dict) -> bool:
    return bool(case.get("verified")) and float(case.get("quality") or 0) >= 0.6


def pair_calibration(cases: list[dict]) -> dict:
    by = {}
    for c in cases:
        by.setdefault(c.get("scope"), []).append(c)
    vals = []
    for rows in by.values():
        if len(rows) < 2:
            continue
        for i in range(len(rows)):
            vi = rows[i]["v"]
            for j in range(i + 1, len(rows)):
                vals.append(float(np.dot(vi, rows[j]["v"])))
    if not vals:
        return {"pairs": 0}
    p10, p25, p50, p75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])
    r4 = lambda x: round(float(x), 4)
    return {
        "pairs": len(vals),
        "min": r4(min(vals)),
        "max": r4(max(vals)),
        "mean": r4(float(np.mean(vals))),
        "p10": r4(p10),
        "p25": r4(p25),
        "p50": r4(p50),
        "p75": r4(p75),
        "p90": r4(p90),
    }


def candidate_groups(cases, min_cos, min_cases=3) -> list[list[dict]]:
    pool = [c for c in cases if eligible(c)]
    groups = cluster(pool, min_cos)
    out = []
    for idxs in groups:
        if len(idxs) < min_cases:
            continue
        g = [pool[i] for i in idxs]
        g.sort(key=lambda c: c["memory_id"])
        out.append(g)

    def avg_quality(g):
        return sum(float(c.get("quality") or 0) for c in g) / len(g)

    out.sort(key=lambda g: (-avg_quality(g), g[0]["memory_id"]))
    return out


def build_prompt(group) -> str:
    def s(x):
        return P.sanitize_case_text(str(x or ""))

    header = (
        "Write ONE reusable skill... Record ONLY what the cases state. NEVER infer clock times, "
        "versions, results, names, or steps no case took. If cases disagree on a step, say so in "
        "key_insight instead of picking silently."
    )
    lines = [
        header,
        "Return STRICT JSON only with exactly this schema:",
        '{"name": slug, "description": one sentence, "trigger": when to use it, '
        '"steps": ["...", ...], "key_insight": "...", "confidence": 0.0-1.0, "source_ids": [ids]}',
        "CASES:",
    ]
    for c in group:
        lines.append(f"[{c['memory_id']}] CASE: {s(c.get('task_intent'))} -> {s(c.get('outcome'))}")
        lines.append(f"APPROACH: {s(c.get('approach'))}")
        lines.append(f"INSIGHT: {s(c.get('key_insight'))}")
    return "\n".join(lines)


def parse_skill_json(text, allowed_ids) -> dict:
    t = (text or "").strip()
    if t.startswith("```"):
        parts = t.splitlines()
        if parts and parts[0].startswith("```"):
            parts = parts[1:]
        if parts and parts[-1].strip() == "```":
            parts = parts[:-1]
        t = "\n".join(parts).strip()
    try:
        obj = json.loads(t)
    except Exception:
        i = t.find("{")
        j = t.rfind("}")
        if i < 0 or j <= i:
            raise ValueError(f"model did not return JSON object: {text[:160]!r}")
        try:
            obj = json.loads(t[i:j + 1])
        except Exception as e:
            raise ValueError(f"model JSON invalid: {e}; head={text[:160]!r}") from e
    if not isinstance(obj, dict):
        raise ValueError("model JSON must be an object")

    name = _clean_ws(obj.get("name"))
    description = _clean_ws(obj.get("description"))
    trigger = _clean_ws(obj.get("trigger"))
    if not name:
        raise ValueError("name required")
    if not description:
        raise ValueError("description required")
    if not trigger:
        raise ValueError("trigger required")

    raw_steps = obj.get("steps") or []
    if isinstance(raw_steps, str):
        steps = []
        for ln in raw_steps.splitlines():
            ln = _clean_ws(re.sub(r"^(?:\d+\.\s+|-\s+)", "", ln.strip()))
            if ln:
                steps.append(ln)
    elif isinstance(raw_steps, list):
        steps = [s for s in (_clean_ws(x) for x in raw_steps) if s]
    else:
        raise ValueError("steps must be list or string")
    if not steps:
        raise ValueError("steps required: at least one step")

    key_insight = _clean_ws(obj.get("key_insight"))
    try:
        confidence = float(obj.get("confidence", 0.5))
    except Exception:
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))

    raw_ids = obj.get("source_ids")
    if not isinstance(raw_ids, list):
        raise ValueError("source_ids must be a list")
    allowed = {int(x) for x in allowed_ids}
    ids = []
    for x in raw_ids:
        try:
            sid = int(x)
        except Exception:
            raise ValueError(f"source_ids must be ints: {x!r}")
        if sid not in allowed:
            raise ValueError(f"source_id {sid} not in case ids {sorted(allowed)}")
        ids.append(sid)
    ids = sorted(set(ids))     # review fix: [1, 1, 1] is one case said thrice, not three cases
    if len(ids) < 3:
        raise ValueError(f"need >=3 distinct source_ids, got {len(ids)}")

    return {
        "name": name,
        "description": description,
        "trigger": trigger,
        "steps": steps,
        "key_insight": key_insight,
        "confidence": confidence,
        "source_ids": ids,
    }


def ask(url, prompt, timeout=600) -> str:
    payload = {
        "model": os.environ.get("STRATA_MODEL", "strata"),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 65536,
        "reasoning_effort": "xhigh",
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Strata-Memory": "off"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8", "replace"))
    choices = obj.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        return ""
    return msg.get("content") or ""


def _status_get(url):
    req = urllib.request.Request(url.rstrip("/") + "/v1/status")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            return status, json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            obj = json.loads(raw)
        except Exception:
            obj = {"raw": raw[:200]}
        return e.code, obj


def wait_for_idle(url, idle_window=240, max_wait=1800, interval=60, _get=None, _sleep=None, _now=None) -> bool:
    _get = _get or _status_get
    _sleep = _sleep or time.sleep
    _now = _now or time.time
    start = _now()
    while True:
        status = None
        obj = None
        try:
            status, obj = _get(url)
        except Exception:
            pass
        if status == 200 and isinstance(obj, dict):
            activity = obj.get("activity")
            if isinstance(activity, dict):
                busy = _as_int(activity.get("in_flight")) > 0 or bool(obj.get("busy")) or _as_int(obj.get("queued")) > 0
                if not busy and idle_window <= 0:
                    return True
                last = activity.get("last_request_at")
                quiet = 0.0
                if last is not None:
                    try:
                        quiet = _now() - float(last)
                    except Exception:
                        quiet = 0.0
                if not busy and quiet >= idle_window:
                    return True
        if _now() - start >= max_wait:
            return False
        _sleep(interval)


def post_skill(url, payload: dict, timeout=120) -> dict:
    req = urllib.request.Request(
        url.rstrip("/") + "/memory",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            body = json.loads(raw)
        except Exception:
            raise RuntimeError(raw[:300]) from e
    if not isinstance(body, dict):
        raise RuntimeError(str(body)[:300])
    if body.get("ok") is False or body.get("error"):
        raise RuntimeError(str(body)[:300])
    result = body.get("result")
    if not isinstance(result, dict):
        result = {}
    rid = body.get("id") or result.get("id")
    if not rid:
        raise RuntimeError(str(body)[:300])
    return body


APPLY_HELP = ("distill and write ACTIVE skill rows via op=skill - BYPASSES the proposals "
              "quarantine (no human/m14 review; skills are recall-visible immediately). "
              "Kept deliberately: sources are >=3 verified cases, but know what you are bypassing")


def distill_group(url, group, *, apply=False, ask_fn=None, post_fn=None, today=None) -> dict:
    """apply=True writes through op=skill (post_skill) - an active row, NOT a proposal.
    See the module docstring's quarantine-bypass warning."""
    ask_fn = ask_fn or ask
    post_fn = post_fn or post_skill
    ids = sorted(c["memory_id"] for c in group)
    prompt = build_prompt(group)
    skill = parse_skill_json(ask_fn(url, prompt), ids)
    if not apply:
        return {"ids": ids, "skill": skill, "written": None, "dry": True}

    refs = set()
    for c in group:
        fr = c.get("file_refs")
        if isinstance(fr, list):
            refs.update(str(x) for x in fr)
    shas = {str(c.get("git_sha") or "") for c in group}
    git_sha = next(iter(shas)) if len(shas) == 1 else ""
    payload = {
        "op": "skill",
        "scope": group[0]["scope"],
        "source": f"reflect-{today or date.today().isoformat()}",
        "confidence": skill["confidence"],
        "name": skill["name"],
        "description": skill["description"],
        "trigger": skill["trigger"],
        "steps": skill["steps"],
        "key_insight": skill["key_insight"],
        "source_ids": ids,
        "quality": skill["confidence"],
        "maturity": 0.6,
        "verified": False,
        "evidence": {"kind": "distilled_from_cases", "ref": ",".join(str(i) for i in ids)},
        "file_refs": sorted(refs),
        "git_sha": git_sha,
    }
    body = post_fn(url, payload)
    result = body.get("result") if isinstance(body.get("result"), dict) else body
    return {
        "ids": ids,
        "skill": skill,
        "written": result.get("id"),
        "updated": bool(result.get("updated")),
        "cluster_key": result.get("cluster_key"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Distill verified case clusters into SKILL rows.")
    ap.add_argument("--dir", default=os.environ.get("STRATA_STORE") or "/tank/store/memory-eval")
    ap.add_argument("--url", default=os.environ.get("STRATA_URL") or "http://127.0.0.1:8006")
    ap.add_argument("--min-cos", type=float, default=0.82)
    ap.add_argument("--min-cases", type=int, default=3)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--apply", action="store_true", help=APPLY_HELP)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--idle-window", type=int, default=240)
    ap.add_argument("--max-wait", type=int, default=1800)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--no-idle-gate", action="store_true")
    a = ap.parse_args(argv)

    conn = attach(a.dir)
    try:
        cases = load_cases(conn)
    finally:
        conn.close()

    pool = [c for c in cases if eligible(c)]
    print(f"cases {len(cases)} eligible {len(pool)} (verified+quality>=0.6)")
    if a.calibrate:
        print(json.dumps(pair_calibration(pool), indent=1))
        return 0

    groups = candidate_groups(cases, a.min_cos, a.min_cases)[:a.limit]
    print(f"groups {len(groups)} at min_cos={a.min_cos} min_cases={a.min_cases}")
    for n, g in enumerate(groups, 1):
        ids = [c["memory_id"] for c in g]
        intents = [str(c.get("task_intent") or "")[:80] for c in g]
        print(f"group {n}: ids={ids} intents={intents}")
    if not groups:
        print("no cluster reaches --min-cases at this threshold")
        return 0
    if not a.apply and not a.calibrate:
        print("dry run - pass --apply to distill")
        return 0
    if a.apply:
        print("WARNING: --apply writes ACTIVE skill rows via op=skill, bypassing the "
              "proposals quarantine (no review step before recall). See module docstring.")

    wrote = 0
    failed = 0
    for g in groups:
        ids = [c["memory_id"] for c in g]
        if not a.no_idle_gate:
            if not wait_for_idle(a.url, idle_window=a.idle_window, max_wait=a.max_wait, interval=a.interval):
                print("idle gate timed out - stopping")
                return 1
        try:
            out = distill_group(a.url, g, apply=True)
        except Exception as e:
            failed += 1
            print(f"group {ids}: FAILED {e}")
            continue
        wrote += 1
        print(f"group {ids}: written={out.get('written')} updated={out.get('updated')} cluster_key={out.get('cluster_key')}")
    print(f"summary: wrote {wrote}/{len(groups)} groups, failed {failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())