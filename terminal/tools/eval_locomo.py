#!/usr/bin/env python3
"""Retrieval-only LoCoMo eval (everos-port Phase 3): ingest haystacks in-process,
recall top-k, score with the shared harness metrics. No engine, no server."""
import sys
from pathlib import Path

# m17-style path bootstrap: this file lives at terminal/tools/, so repo root is
# one level up (terminal/); tools/ holds bench_adapters + lme_harness.
# (Review fix: the delegate had parents[2], which is the repo root, breaking serve imports.)
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import datetime
import json

import bench_adapters as A
import lme_harness as H
from memtest_paths import path as memtest_path
from serve.embedder import create as embedder_create
from serve.memory import MemoryService
from strata_control.datafolder import data_dir

# Metric keys aggregated over rows; abstention rows yield None from
# recall_metrics and must be skipped (same convention as the harness).
METRICS = ("turn_top1", "turn_top3", "session_top1", "session_top3",
           "row_coverage", "session_coverage")


def ingest_question(mem, q) -> dict[int, tuple[bool, str]]:
    """Ingest one question's haystack under its own scope; return the gold map.

    Review rewrite (the delegate invented a flat q["turns"] shape and fake row ids,
    which would have scored a fictional map): this is lme_harness.ingest's law over
    haystack_sessions - date lead per session, assistant lead for non-user turns,
    chunk_turn pieces remembered guard=False, semantic dedupe fatal, and the gold map
    keyed by the ACTUAL row ids remember() returned (OR of gold over turns sharing a
    row, first session kept).
    """
    qid = q["question_id"]
    scope = f"lme_{qid}"
    where: dict[int, tuple[bool, str]] = {}
    for si, session in enumerate(q.get("haystack_sessions") or []):
        sid = (q.get("haystack_session_ids") or [])[si]
        day = H.day_of((q.get("haystack_dates") or [])[si])
        for turn in session:
            text = turn.get("content") or ""
            if not text.strip():
                continue
            lead = f"[{day}] " if day else ""
            if turn.get("role") != "user":
                lead += "The assistant told the user: "
            for piece in H.chunk_turn(lead + text):
                # exact=False is load-bearing here (review fix from the first live run):
                # remember()'s exact dedupe is GLOBAL across scopes, and every LoCoMo
                # question re-ingests the SAME conversation - with exact dedupe on, questions
                # 2+ fold into question 1's scope rows and their own scopes stay empty
                # (top1=None across the board). One row per chunk per scope, like doc-index.
                res = mem.remember(piece, scope=scope, guard=False, exact=False)
                if isinstance(res, dict) and res.get("deduped") == "semantic":
                    raise RuntimeError(f"semantic dedupe while ingesting {scope}")
                rid = res.get("id") if isinstance(res, dict) else None
                if rid is not None:
                    prev = where.get(rid)
                    gold = bool(turn.get("has_answer")) or bool(prev and prev[0])
                    where[rid] = (gold, prev[1] if prev else sid)
    return where


def _aggregate(rows: list[dict]) -> dict:
    """Mean of each metric over non-None values (abstention nulls skipped)."""
    out = {}
    for mk in METRICS:
        vals = [r[mk] for r in rows if r.get(mk) is not None]
        out[mk] = round(sum(vals) / len(vals), 3) if vals else None
    return out


def evaluate(mem, questions, k=10) -> dict:
    rows = []
    for n, q in enumerate(questions, 1):
        qid = q["question_id"]
        where = ingest_question(mem, q)
        hits = mem.search(q["question"], scope=f"lme_{qid}", limit=k)
        ids = [h["id"] for h in hits]
        # _abs suffix marks abstention questions; recall_metrics nulls their
        # coverage metrics, which _aggregate then skips.
        abstain = qid.endswith("_abs")
        m = H.recall_metrics(ids, where, set(q.get("answer_session_ids") or []),
                             abstain, k)
        rows.append({"question_id": qid,
                     "type": q.get("question_type"),
                     "category": q.get("locomo_category", q.get("category")),
                     **m})
        if n % 10 == 0:
            print(f"  evaluated {n}/{len(questions)}", flush=True)

    overall = _aggregate(rows)
    by_category: dict[str, dict] = {}
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(r.get("category")), []).append(r)
    for cat, rs in groups.items():
        d = _aggregate(rs)
        d["n"] = len(rs)
        by_category[cat] = d
    return {"questions": len(rows), "overall": overall,
            "by_category": by_category, "rows": rows}


def _report_path(out: Path, now=None) -> Path:
    """Never overwrite a previous report (item 41): the requested path is used only when
    free; otherwise a timestamped sibling (name.YYYYMMDD-HHMMSS.json) carries this run."""
    if not out.exists():
        return out
    stamp = (now or datetime.datetime.now()).strftime("%Y%m%d-%H%M%S")
    return out.with_name(f"{out.stem}.{stamp}{out.suffix}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(memtest_path("locomo", "data", "locomo10.json")))
    ap.add_argument("--store", default=str(memtest_path("locomo", "venue-store")))
    # Embedder resolved like eval_procedural (item 41): data_dir()/embeddings/embeddinggemma-2,
    # never a hardcoded home path - an install whose data folder moved still resolves.
    ap.add_argument("--model", default=str(data_dir(ROOT) / "embeddings" / "embeddinggemma-2"))
    ap.add_argument("--limit", type=int, default=20, help="first N questions overall")
    ap.add_argument("--sample-ids", default="", help="comma-separated sample_ids to convert from raw json")
    ap.add_argument("--out", default=str(memtest_path("locomo", "retrieval_report.json")))
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args(argv)

    if a.sample_ids:
        # Sample filter: load raw conversations, convert only the requested
        # sample_ids (load_locomo would convert everything).
        wanted = {s.strip() for s in a.sample_ids.split(",") if s.strip()}
        raw = json.loads(Path(a.data).read_text())
        questions = []
        for conv in raw:
            if conv.get("sample_id") in wanted:
                questions.extend(A.convert_conversation(conv))
    else:
        questions = A.load_locomo(a.data)
    questions = questions[:a.limit]

    # Throwaway store under /tank/Memory-Tests; procedural=False keeps the
    # store memory-only, matching the retrieval-only eval intent.
    mem = MemoryService(a.store, embedder=embedder_create(a.model, 4), procedural=False)
    try:
        report = evaluate(mem, questions, a.k)
    finally:
        mem.close()

    out = _report_path(Path(a.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"report -> {out}")
    # Console gets the summary only; full rows live in the report file.
    print(json.dumps({"questions": report["questions"],
                      "overall": report["overall"],
                      "by_category": report["by_category"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())