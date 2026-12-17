#!/usr/bin/env python3
"""m4_fold.py — fold near-duplicate facts into one row, and keep the scar.

The clerk files a fact in a drawer; the law supersedes a restatement of the SAME claim.
Neither of them handles the shape the owner keeps hitting: a dozen rows that are each true,
each slightly different, and each useless alone —

    #1482  prefers sequential completion of work orders
    #1483  long-running tasks first
    #1484  efficiency during sleep periods
    #1485  the 2026-11-11 output format for the ordering task
    #1486  task 2 before task 1

A search for "work orders" returns five hits where one composite fact should do. Folding
groups rows by the store's OWN embeddings (no new index, no new model) and asks the served
model to write one fact that carries every distinct claim, dated where dated. The composite
lands as a NEW row through op=correct: the most-used member is the row it supersedes, so the
version chain reads through the survivor's shelf, and every other member is invalidated
pointing at the same composite.

    python tools/m4_fold.py --dry-run --limit 5         # show the groups, write nothing
    python tools/m4_fold.py --shelf USR                 # fold one family
    python tools/m4_fold.py --min-cos 0.86 --limit 50

Cost: one LLM call per group, temp 0.8, 420 tokens out. The clustering is free.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from serve.memory import attach                                     # noqa: E402

MERGE_PROMPT = """Write ONE memory fact that carries every distinct claim below.
Rules: keep numbers, ids, dates and file paths exactly as written; drop duplicated claims;
no preamble, no bullets; 70 words maximum; state it as a fact, not as a request.

FACTS
%s

ONE FACT:"""


def ask(url, prompt, temperature=0.8, max_tokens=420):
    body = json.dumps({"model": os.environ.get("STRATA_MODEL", "strata"),
                       "messages": [{"role": "user", "content": prompt}],
                       "temperature": temperature, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    return ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def post(url, payload):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url.rstrip("/") + "/memory", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def get(url, qs):
    with urllib.request.urlopen(url.rstrip("/") + "/memory?" + qs, timeout=120) as r:
        return json.load(r)


def _apply_fold(url, keep, others, merged, post_fn=None):
    """One group's writes: op=correct (composite + supersede keep), then invalidate every
    other member pointing at the composite. Returns (ok, folded_ids, held_ids, err).

    Abort-on-first-failure (item 8): the caller must not count a group as folded unless
    EVERY member confirmed. A pinned member answers HTTP 200 {"invalidated": false,
    "pinned": true} - that is a HELD row, never a fold. Invalidations that already landed
    before the failure stay landed (there is no server transaction to roll back), so the
    caller reports them in `folded_ids` while still refusing to count the group whole.
    Transport/HTTP errors raise and are the caller's to catch per group.
    """
    post_fn = post_fn or post
    res = post_fn(url, {"op": "correct", "id": keep["id"], "text": merged,
                        "class": keep["class"], "scope": keep["scope"],
                        "provenance": {"folded": [f["id"] for f in others]},
                        "why": f"folded {len(others) + 1} rows"})
    new_id = ((res or {}).get("result") or res or {}).get("id") if isinstance(res, dict) else None
    if not new_id:
        raise RuntimeError(f"op=correct returned no id: {str(res)[:160]}")
    folded, held = [], []
    for f in others:
        r = post_fn(url, {"op": "invalidate", "id": f["id"], "by": new_id})
        if isinstance(r, dict) and r.get("invalidated"):
            folded.append(f["id"])
        elif isinstance(r, dict) and r.get("pinned"):
            held.append(f["id"])
            return (False, folded, held,
                    f"pinned member #{f['id']} held (composite #{new_id} landed; "
                    f"group NOT counted as folded)")
        else:
            return (False, folded, held,
                    f"invalidate #{f['id']} not confirmed ({str(r)[:120]}); "
                    f"group NOT counted as folded")
    return True, folded, held, ""


def unpack(blob):
    """`embeddings.vec` is packed little-endian float32 — 3,072 of them."""
    if not blob:
        return []
    import struct
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob[: n * 4]))


def norm(v):
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v] if n else v


def cluster(rows, min_cos):
    """Anchor-anchor grouping on the store's own vectors, in numpy.

    Each anchor claims every later row that (a) shares its scope — not its class: one topic's
    rows sit on three shelves — and (b) clears `min_cos` against IT, so a group is one theme,
    not a similarity chain. The vectors arrive normalized, so a dot product IS a cosine.
    Measured 2026-11-16: this loop in pure Python over 3,000 rows × 3,072 dims ran minutes;
    one float32 matrix multiply per anchor runs seconds.
    """
    import numpy as np

    n = len(rows)
    if n == 0:
        return []
    V = np.asarray([r["v"] for r in rows], dtype=np.float32)
    scopes = [r["scope"] for r in rows]
    groups: list[list[int]] = []
    used = [False] * n
    for i in range(n):
        if used[i]:
            continue
        used[i] = True
        cand = [j for j in range(i + 1, n) if not used[j] and scopes[j] == scopes[i]]
        if not cand:
            continue
        hits = np.nonzero(V[cand] @ V[i] >= min_cos)[0]
        if hits.size:
            grp = [i] + [cand[h] for h in hits.tolist()]
            for j in grp:
                used[j] = True
            groups.append(grp)
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=os.environ.get("STRATA_STORE", "/tank/store/memory-eval"))
    ap.add_argument("--url", default=os.environ.get("STRATA_URL") or "http://127.0.0.1:8006")
    ap.add_argument("--shelf", default="", help="fold one shelf family (prefix match), e.g. USR")
    ap.add_argument("--min-cos", type=float, default=0.82)
    ap.add_argument("--session-days", type=int, default=0,
                    help="retire lane=session facts older than N days (a session fact is true "
                         "for the conversation that wrote it: 'the user requested X', 'today we "
                         "are testing Y'), then return")
    ap.add_argument("--limit", type=int, default=20, help="max groups per run")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.session_days:
        # A session fact is true for the conversation that wrote it. "The user requested to
        # derive idempotency keys from task ids" describes a boot, not a rule, and a month
        # later it is noise that costs a slot in the recall block. Retire it; the chain keeps
        # the row visible under `superseded` so the scar survives.
        conn = attach(a.dir)
        # The lane rides in the jsonb `provenance` (`provenance->>'lane'`), written by the harvest — the same expression the
        # shelf census counts by, so the two agree.
        stale = conn.execute(
            "SELECT id, text, created_at FROM memories "
            "WHERE invalid_at IS NULL AND provenance->>'lane' = 'session' "
            "AND created_at < now() - (%s * interval '1 day') ORDER BY created_at",
            (a.session_days,)).fetchall()
        conn.close()
        print(f"session facts older than {a.session_days} days: {len(stale)}")
        retired = held = failed = 0
        for rid, text, created in stale[:max(1, a.limit)]:
            print(f"  #{rid} {str(created)[:10]} · {(text or '')[:90]}")
            if not a.dry_run:
                try:
                    r = post(a.url, {"op": "invalidate", "id": rid})
                except Exception as e:                              # noqa: BLE001 - one row must not kill the pass
                    failed += 1
                    print(f"    ! invalidate #{rid} failed: {type(e).__name__}: {e}")
                    continue
                if isinstance(r, dict) and r.get("invalidated"):
                    retired += 1
                elif isinstance(r, dict) and r.get("pinned"):
                    held += 1
                    print(f"    ! #{rid} is pinned - held, not retired")
                else:
                    failed += 1
                    print(f"    ! invalidate #{rid} not confirmed: {str(r)[:120]}")
        if not a.dry_run:
            print(f"session retire: {retired} retired, {held} held (pinned), {failed} failed")
            if len(stale) > a.limit:
                print(f"  … and {len(stale) - a.limit} more")
        return

    conn = attach(a.dir)
    # Vectors live in ONE table as packed float32 in a bytea (`embeddings(id, vec, model)`),
    # one model stamp per row — so the fold reads the stamp the store is serving and unpacks.
    stamp = conn.execute("SELECT model FROM embeddings GROUP BY model ORDER BY count(*) DESC LIMIT 1"
                         ).fetchone()[0]
    rows = conn.execute(
        "SELECT m.id, m.class, m.scope, m.text, m.hits, e.vec FROM memories m "
        "JOIN embeddings e ON e.id = m.id AND e.model = %s "
        "WHERE m.invalid_at IS NULL AND m.source NOT LIKE 'doc-index%%' ORDER BY m.id",
        (stamp,)).fetchall()
    conn.close()
    facts = [{"id": r[0], "class": r[1], "scope": r[2], "text": (r[3] or "").strip(),
              "hits": r[4] or 0, "v": norm(unpack(r[5]))} for r in rows]
    facts = [f for f in facts if f["v"]]
    if a.shelf:
        facts = [f for f in facts if (f["class"] or "").upper().startswith(a.shelf.upper())]

    groups = cluster(facts, a.min_cos)[:a.limit]
    if not groups:
        print("no groups at this threshold")
        return
    total, composites, failed_groups = 0, 0, 0
    for grp in groups:
        members = [facts[i] for i in grp]   # cluster returns positions in `facts`
        members.sort(key=lambda f: f["id"])
        # Survive the most-used row when one is clearly the workhorse: a fact recalled 90 times
        # carries the shelf's reading of the topic, and folding it into a fresh row resets that.
        keep = max(members, key=lambda f: (f["hits"], -f["id"]))
        others = [f for f in members if f["id"] != keep["id"]]
        print(f"\ngroup {len(members)} · keep #{keep['id']} · fold {[f['id'] for f in others]}")
        for f in members:
            print(f"   #{f['id']} {f['text'][:100]}")
        if a.dry_run:
            continue
        prompt = MERGE_PROMPT % "\n".join(f"- {f['text']}" for f in members)
        try:
            merged = ask(a.url, prompt).strip()
            if not merged:
                print("   (empty answer, group left alone)")
                continue
            # op=correct writes a NEW row and points the old one at it, so the chain and the
            # provenance ride the mechanism the store already has. The merged row names its parts.
            ok, folded_ids, held_ids, err = _apply_fold(a.url, keep, others, merged)
        except Exception as e:                                      # noqa: BLE001 - abort THIS group, keep the pass alive
            failed_groups += 1
            print(f"   ! group aborted ({type(e).__name__}: {e}); NOT counted as folded, "
                  "members left as they stand - re-run re-clusters what is still active")
            continue
        if not ok:
            failed_groups += 1
            print(f"   ! {err}; already folded {folded_ids}, held {held_ids} - "
                  "group NOT counted as folded")
            continue
        print(f"   → folded {[f['id'] for f in others]}: {merged[:120]}")
        total += len(folded_ids)
        composites += 1
    print(f"\nfolded {total} rows into {composites} composites"
          + (f", {failed_groups} group(s) failed/aborted (not counted)" if failed_groups else "")
          + (" (dry run, nothing written)" if a.dry_run else ""))


if __name__ == "__main__":
    main()
