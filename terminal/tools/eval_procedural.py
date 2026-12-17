#!/usr/bin/env python3
"""eval_procedural - Phase 1 acceptance eval (everos-port 1.6) on a THROWAWAY store.

Seeds fictional verified cases (plus one unverified twin that must never distill), clusters
them over the store's own embeddinggemma-2 vectors, calibrates the pair cosines, distills a
skill through the live model (xhigh/64k, memory muted), and asserts the acceptance law:
a skill distilled from 3 similar verified cases is retrieved top-3 for a held-out phrasing
of the task - while the unverified case never reaches the skill's source_ids.

    python tools/eval_procedural.py [--min-cos 0.82] [--url http://127.0.0.1:8006]
    python tools/eval_procedural.py --calibrate-only     # seed + pair stats, no model call

The store lives under /tank/Memory-Tests (memtest_paths): test data stays on the HDD array.
It refuses to reuse a non-empty store unless --reuse is passed, so a stray run can never
silently grow (or wipe) a real store.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from memtest_paths import path as memtest_path                     # noqa: E402
import m17_distill_skills as D                                      # noqa: E402
from serve.memory import MemoryService                             # noqa: E402
from strata_control.datafolder import data_dir                     # noqa: E402

SCOPE = "evalpool"
CASES = [
    # (task_intent, outcome, approach, key_insight, evidence, quality)
    ("Repair the poisoned zygost index after a crash",
     "index rebuilt and the timing query passes in 40 ms",
     "stopped the writers, dropped the stale cache, then rebuilt the index",
     "locks serialize the rebuild, so writers must pause first",
     {"kind": "test", "ref": "eval timing query 40 ms after rebuild"}, 0.9),
    ("Recover the zygost index that keeps returning stale rows",
     "a full rebuild restored fresh reads",
     "paused writers, dropped the stale cache, and rebuilt the index from scratch",
     "a partial repair keeps serving stale rows; rebuild whole",
     {"kind": "command_exit_0", "ref": "verify_zygost_index.sh exit 0"}, 0.85),
    ("Fix zygost index bloat that makes scans slow",
     "rebuilt index brought scan times back down",
     "dropped the stale cache and rebuilt the bloated index while writers were paused",
     "bloat only clears on a full rebuild, not on vacuum alone",
     {"kind": "test", "ref": "eval scan benchmark after rebuild"}, 0.8),
]
UNVERIFIED = ("Repair the poisoned zygost index after a crash",
              "probably fixed by restarting something",
              "restarted things until it looked better",
              "restarting seemed to help",
              {}, 0.95)   # high quality, NO evidence: must never distill
UNRELATED = ("Proof the sourdough starter on Tuesdays",
             "starter doubled in four hours",
             "fed it equal parts flour and water at room temperature",
             "the kitchen runs warm in summer",
             {"kind": "user_confirmed", "ref": "user confirmed the starter doubled"}, 0.9)

HELD_OUT = "the zygost index returns stale rows and scans crawl after the crash"


def seed(mem: MemoryService) -> dict:
    ids = {}
    for i, (t, o, a, k, ev, q) in enumerate(CASES):
        out = mem.remember_case(scope=SCOPE, task_intent=t, outcome=o, approach=a, key_insight=k,
                                quality=q, evidence=ev)
        assert out["procedural"]["verified"], out
        ids[f"case{i}"] = out["id"]
    t, o, a, k, ev, q = UNVERIFIED
    ids["unverified"] = mem.remember_case(scope=SCOPE, task_intent=t, outcome=o, approach=a,
                                          key_insight=k, quality=q, evidence=ev)["id"]
    t, o, a, k, ev, q = UNRELATED
    ids["unrelated"] = mem.remember_case(scope=SCOPE, task_intent=t, outcome=o, approach=a,
                                         key_insight=k, quality=q, evidence=ev)["id"]
    return ids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=memtest_path("everos-port", "phase1-eval-store"))
    ap.add_argument("--url", default="http://127.0.0.1:8006")
    ap.add_argument("--min-cos", type=float, default=0.82)
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse an existing seeded store instead of refusing it")
    a = ap.parse_args(argv)

    emb_dir = data_dir(ROOT) / "embeddings" / "embeddinggemma-2"
    from serve.embedder import EmbeddingGemma2
    mem = MemoryService(a.dir, embedder=EmbeddingGemma2(str(emb_dir), threads=4),
                        procedural=True, recall_limit=8)
    failures = []
    try:
        existing = (mem.stats().get("procedural") or {}).get("verified_cases", 0)
        if existing and not a.reuse:
            print(f"store {a.dir} already seeded ({existing} verified cases) - pass --reuse")
            return 2
        # Re-seeding is idempotent (exact-text dedupe + upsert on the same carrier id), so a
        # --reuse run re-derives the same ids instead of asserting against an empty map.
        ids = seed(mem)
        cases = D.load_cases(mem.conn)
        print(f"seeded case ids: {json.dumps(ids)}")
        print(f"pair calibration (eligible pool): {json.dumps(D.pair_calibration([c for c in cases if D.eligible(c)]))}")
        groups = D.candidate_groups(cases, a.min_cos, 3)
        print(f"groups at min_cos={a.min_cos}: {[[c['memory_id'] for c in g] for g in groups]}")
        if a.calibrate_only:
            return 0
        if not groups:
            print("FAIL no cluster reached 3 verified cases at this threshold")
            return 1
        group = groups[0]
        group_ids = sorted(c["memory_id"] for c in group)

        def post_in_process(url, payload):
            payload = dict(payload)
            payload.pop("op", None)
            out = mem.remember_skill(**payload)
            return {"id": out["id"], "updated": out.get("updated"),
                    "cluster_key": out.get("cluster_key")}

        # Item 41: a down :8006 must be a graceful message + exit code, not a traceback
        # (URLError/KeyError) - probe the model endpoint before the one expensive call.
        try:
            probe_status, _probe = D._status_get(a.url)
        except Exception as e:                                    # noqa: BLE001
            probe_status, _probe = 0, {"error": f"{type(e).__name__}: {e}"}
        if probe_status != 200:
            print(f"EVAL FAIL: model server unreachable at {a.url} (status {probe_status}: "
                  f"{str(_probe)[:160]}) - start the server or pass --url; "
                  "use --calibrate-only to seed/calibrate without it", file=sys.stderr)
            return 2
        try:
            result = D.distill_group(a.url, group, apply=True, post_fn=post_in_process)
        except Exception as e:                                    # noqa: BLE001
            print(f"EVAL FAIL: distill call failed ({type(e).__name__}: {e}) - "
                  f"is the model server up at {a.url}?", file=sys.stderr)
            return 2
        print(f"distilled: {json.dumps(result, default=str)[:600]}")
        skill_id = result["written"]
        if not skill_id:
            failures.append("no skill written")
            skill_id = -1
        if set(group_ids) != {ids.get(f"case{i}") for i in range(3)}:
            failures.append(f"cluster is not exactly the 3 verified cases: {group_ids}")
        if ids.get("unverified") in group_ids or ids.get("unrelated") in group_ids:
            failures.append("an unverified/unrelated case reached the cluster")

        hits = mem.search(HELD_OUT, scope=SCOPE, limit=8, kind="skill")
        top_ids = [h["id"] for h in hits]
        print(f"held-out kind=skill hits: {top_ids}")
        if not top_ids or top_ids[0] != skill_id:
            failures.append("skill is not top-1 for the held-out phrasing (kind=skill)")
        hits_all = mem.search(HELD_OUT, scope=SCOPE, limit=8)
        top3 = [h["id"] for h in hits_all[:3]]
        print(f"held-out mixed top3: {top3}")
        if skill_id not in top3:
            failures.append("skill outside top-3 in the mixed lane")
        block, shown, _q = mem.block_for([{"role": "user", "content": HELD_OUT}], SCOPE)
        if "[skill]" not in (block or ""):
            failures.append("block does not render the [skill] lane")
        print(f"stats.procedural: {json.dumps(mem.stats()['procedural'])}")
    finally:
        mem.close()
    if failures:
        print("EVAL FAIL:")
        for f in failures:
            print(f" - {f}")
        return 1
    print("EVAL PASS: skill from 3 verified cases retrieved top-3 for held-out task; "
          "unverified twin excluded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
