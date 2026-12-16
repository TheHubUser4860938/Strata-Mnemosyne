"""Phase 0.5 regression harness for the write-policy gate against the 2026-12-16 purge ledger.

Why: the task-progress purge was a one-off sweep of long-term memory. Before the gate is
trusted on live writes we need a frozen, replayable answer to "would is_task_state() have
refused exactly those purged rows, and would it have left durable facts alone?". This tool
replays the out-of-git corpus through the gate and prints the two numbers that matter:
reject recall and accept false-positive rate. It never writes to the store, so it is safe
to run anywhere the corpus is mounted.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from serve.memory_gate import is_task_state, sensitive_kind  # noqa: E402
from memtest_paths import EVEROS                              # noqa: E402

DEFAULT_DIR = str(EVEROS / "corpus")
REJECT_FILE = "purge-ledger-2026-12-16.reject.jsonl"
ACCEPT_FILE = "purge-ledger-2026-12-16.accept.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    """Read a jsonl ledger; a missing file is an empty ledger, not a crash."""
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def row_text(row: dict) -> str:
    """Prefer the full text; reject rows only carry a 200-char head."""
    return row.get("text") or row.get("text_head") or ""


def row_class(row: dict) -> str:
    return row.get("class") or ""


def _rate(flagged: int, total: int) -> float:
    return round(flagged / total, 4) if total else 0.0


def summarize(reject_rows: Iterable[dict], accept_rows: Iterable[dict]) -> dict[str, Any]:
    """Score gate behaviour over ledger rows; pure so tests need no files."""
    reject_total = 0
    reject_flagged = 0
    accept_total = 0
    accept_flagged = 0
    sensitive_accept = 0
    false_positives: Counter[str] = Counter()

    for row in reject_rows:
        reject_total += 1
        if is_task_state(row_text(row)):
            reject_flagged += 1

    for row in accept_rows:
        accept_total += 1
        text = row_text(row)
        klass = row_class(row)
        if is_task_state(text):
            accept_flagged += 1
            false_positives[klass or "(none)"] += 1
        if sensitive_kind(text, klass):
            sensitive_accept += 1

    return {
        "reject_total": reject_total,
        "reject_flagged": reject_flagged,
        "reject_rate": _rate(reject_flagged, reject_total),
        "accept_total": accept_total,
        "accept_flagged": accept_flagged,
        "accept_false_positive_rate": _rate(accept_flagged, accept_total),
        "sensitive_accept": sensitive_accept,
        "false_positive_classes": dict(false_positives.most_common(10)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score the write-policy gate against the 2026-12-16 purge ledger."
    )
    parser.add_argument("--dir", default=DEFAULT_DIR, help="corpus directory (default: %(default)s)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="print one JSON object")
    parser.add_argument("--limit", type=int, default=0, help="sample first N rows per ledger (0 = all)")
    args = parser.parse_args(argv)

    corpus = Path(args.dir)
    reject_path = corpus / REJECT_FILE
    accept_path = corpus / ACCEPT_FILE
    reject_rows = load_jsonl(reject_path)
    accept_rows = load_jsonl(accept_path)
    if args.limit > 0:
        reject_rows = reject_rows[: args.limit]
        accept_rows = accept_rows[: args.limit]

    summary = summarize(reject_rows, accept_rows)
    summary["dir"] = str(corpus)
    summary["limit"] = args.limit
    summary["missing"] = [
        name
        for name, path in ((REJECT_FILE, reject_path), (ACCEPT_FILE, accept_path))
        if not path.exists()
    ]

    if args.as_json:
        print(json.dumps(summary, sort_keys=True))
    else:
        print(
            "purge-ledger: reject {reject_total}, flagged {reject_flagged} ({reject_rate}); "
            "accept {accept_total}, flagged {accept_flagged} ({accept_false_positive_rate}); "
            "sensitive_accept {sensitive_accept}".format(**summary)
        )
        if summary["missing"]:
            print("missing: " + ", ".join(summary["missing"]))
        classes = summary["false_positive_classes"]
        if classes:
            print(
                "accept false positives by class: "
                + ", ".join(f"{name}={count}" for name, count in classes.items())
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
