#!/usr/bin/env python3
"""m4_venue_rebuild - the venue store back offline: no server boot, no engine, no second instance.

The venue store (the LongMemEval haystacks, ~11k verbatim rows in lme_<qid> scopes) lives in /tmp
and dies with every reboot; rebuilding it used to mean a venue-day boot of the dev server - a
process the no-second-instance rule forbids spending on a benchmark cache. This tool runs the SAME
ingest laws as lme_harness.ingest, IN-PROCESS against a fresh store dir: same day prefix (the
day_of fix of 2026-10-15 makes it real), same assistant-role lead, same chunk_turn caps with gold
riding every piece, same guard=False evidence law (a haystack is evidence, not proposals - the
semantic guard must not move the gold), same first-session/OR-of-gold map merge, same sidecar
format - so a retrieval sweep (m4_blockrule, lme_retrieval_ab --offline, a rerank probe) sees
exactly the store the venue would have served. Auto-shelve mirrors the venue-day server's ingest
law at write time (2026-10-24) - though the first census showed the venue cannot exercise the
shelf router either way: 0 of 10,978 rows match the domain's enumerative taxonomy, the haystacks
are wild by design, the vote has no shelves, and router-ab exits 2 with cause. The venue's role
for the router is the no-harm outcome gate, never the win measure.

Embedding rides the write (the hybrid arm needs it): the filed ~40 min for 11k rows on the CPU
embedder is the cost, paid once per reboot, in the background, while the live server works.
RESUMABLE: scopes already ingested are skipped (the map is the resume journal - a question lands
in the map only after all its rows are in), so an interrupted rebuild continues where it stopped.

    python3 tools/m4_venue_rebuild.py [--dir /tank/Memory-Tests/lme/venue]
        [--data /tank/Memory-Tests/lme/data/longmemeval_oracle.json]
        [--map DIR/venue.map] [--limit N] [--model Strata-data/embeddings/embeddinggemma-2]
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from strata_control.datafolder import data_dir                    # noqa: E402  the one data folder (2026-10-23)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import lme_harness as H                                       # noqa: E402  day_of, chunk_turn - the laws
from memtest_paths import LME_DATA, lme_path                  # noqa: E402
from serve.memory import MemoryService                        # noqa: E402
from serve.embedder import create as _create_emb, create as embedder_create  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=lme_path("venue"))
    ap.add_argument("--data", default=str(LME_DATA))
    ap.add_argument("--map", dest="map_path", default="")
    ap.add_argument("--model", default=str(data_dir(ROOT) / "embeddings/embeddinggemma-2"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke)")
    a = ap.parse_args()
    map_path = Path(a.map_path) if a.map_path else Path(a.dir) / "venue.map"
    Path(a.dir).mkdir(parents=True, exist_ok=True)

    done = set()
    try:
        for line in open(map_path):
            done.add(json.loads(line)["question_id"])
    except FileNotFoundError:
        pass

    # create() picks the class by directory name (bge vs embeddinggemma-2): the bge files on
    # this box are now .done stubs, and the shipped embedder is embeddinggemma-2 (Phase 3 polish).
    # everos-port Phase 3 polish: BOTH caps 0 = unlimited on a venue store (owner, 2026-12-16).
    # The constructor default max_facts=2000 silently evicted haystack rows past 2,000 on the
    # 2026-12-16 rebuild (retrieval copy opened with exactly 2,000 active rows) - the venue
    # protocol's max_memories=0 law now covers max_facts too.
    svc = MemoryService(a.dir, embedder=embedder_create(a.model, a.threads),
                        auto_shelve=True, max_memories=0, max_facts=0)   # ingest-law parity with the venue-day server (2026-10-24);
                                            # the first census kept ALL 10,978 rows wild - the taxonomy
                                            # enumerates our domain, so the shelf router stays mute here
    data = json.load(open(a.data))
    if a.limit:
        data = data[:a.limit]
    todo = [q for q in data if q["question_id"] not in done]
    print(f"[venue] {len(done)} questions already ingested, {len(todo)} to go; "
          f"store {a.dir}", flush=True)
    t0, rows_now = time.time(), svc.conn.execute(
        "select count(*) from memories where invalid_at is null").fetchone()[0]
    with open(map_path, "a") as mapf:
        for qi, q in enumerate(todo, 1):
            qid, scope = q["question_id"], f"lme_{q['question_id']}"
            where: dict[int, tuple[bool, str]] = {}
            for si, session in enumerate(q["haystack_sessions"]):
                sid = q["haystack_session_ids"][si]
                day = H.day_of(q["haystack_dates"][si])
                for turn in session:
                    text = turn.get("content") or ""
                    if not text.strip():
                        continue
                    lead = f"[{day}] " if day else ""
                    if turn.get("role") != "user":
                        lead += "The assistant told the user: "
                    for piece in H.chunk_turn(lead + text):
                        r = svc.remember(piece, scope=scope, source="ingest-2026-10-16", guard=False)
                        if r.get("deduped") == "semantic":
                            raise RuntimeError(                       # same law as H.ingest: the map
                                f"{qid}: guard=False did not stand aside, gold would shuffle")
                        rid = r.get("id")
                        if rid is not None:
                            prev = where.get(rid)
                            gold = bool(turn.get("has_answer")) or bool(prev and prev[0])
                            where[rid] = (gold, prev[1] if prev else sid)
            mapf.write(json.dumps({"question_id": qid,
                                   "where": {str(k): [v[0], v[1]] for k, v in where.items()}}) + "\n")
            mapf.flush()
            if qi % 25 == 0 or qi == len(todo):
                n = svc.conn.execute("select count(*) from memories where invalid_at is null").fetchone()[0]
                rate = (n - rows_now) / max(1.0, time.time() - t0)
                print(f"[venue] {len(done) + qi}/{len(data)} questions | {n} rows | {rate:.1f} rows/s "
                      f"| eta {(len(todo) - qi) * 22 / max(1, qi):.0f} min", flush=True)
    svc.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
