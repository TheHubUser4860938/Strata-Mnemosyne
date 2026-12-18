#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# m17-style local import: this adapter lives beside tools/memtest_paths.py in the
# terminal/tools tree, but also tolerate being launched from a repo root that has
# a sibling tools/ directory. The import must happen after sys.path is patched.
_HERE = Path(__file__).resolve().parent
_TOOLS_CANDIDATES = [_HERE]
if len(_HERE.parents) >= 2:
    _TOOLS_CANDIDATES.append(_HERE.parents[1] / "tools")
if len(_HERE.parents) >= 3:
    _TOOLS_CANDIDATES.append(_HERE.parents[2] / "tools")
for _tools_dir in _TOOLS_CANDIDATES:
    if _tools_dir.is_dir() and str(_tools_dir) not in sys.path:
        sys.path.insert(0, str(_tools_dir))

from memtest_paths import LME_DATA, lme_path, path

REQUIRED_LME_KEYS = (
    "question_id",
    "question_type",
    "question",
    "answer",
    "question_date",
    "haystack_session_ids",
    "answer_session_ids",
    "haystack_dates",
    "haystack_sessions",
)

# Category mapping law: the harness judge only knows these question types. LoCoMo's
# five categories are collapsed into the supported vocabulary; category 5 still gets
# the _abs id suffix so run() can force abstention without changing the type table.
CATEGORY_TYPE = {
    1: "multi-session",
    2: "temporal-reasoning",
    3: "single-session-user",
    4: "single-session-user",
    5: "single-session-user",
}

_DATE_FORMATS = (
    "%I:%M %p on %d %B, %Y",
    "%d %B, %Y",
)
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SESSION_KEY_RE = re.compile(r"^session_(\d+)$")
_DIA_SESSION_RE = re.compile(r"^D(\d+)(?::\d+)?$")


def parse_locomo_date(s) -> str:
    """Convert LoCoMo date strings to ISO YYYY-MM-DD without inventing dates.

    Date parse law: only the documented LoCoMo shapes and already-ISO dates are
    normalized. Anything else passes through unchanged so the harness day_of logic
    sees the raw string and yields "" rather than a fabricated date.
    """
    raw = s if isinstance(s, str) else str(s or "")
    text = raw.strip()
    if not text:
        return raw
    if _ISO_DATE_RE.fullmatch(text):
        return text
    # Review fix (real data): LoCoMo writes lowercase "1:56 pm on ..." and %p is
    # case-sensitive, so every date silently fell through to "".
    text = re.sub(r"\b(am|pm)\b", lambda m: m.group(1).upper(), text, flags=re.I)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw


def _session_numbers(conv: dict) -> list[int]:
    # Session selection law: only exact session_N keys count; session_N_date_time is
    # metadata and must not be mistaken for a conversation session.
    nums: set[int] = set()
    for key in conv:
        match = _SESSION_KEY_RE.match(str(key))
        if match:
            nums.add(int(match.group(1)))
    return sorted(nums)


def _dia_to_session_number(dia_id) -> int | None:
    # Evidence law: LoCoMo evidence ids look like D3:2; the session number is the D3 part.
    if not isinstance(dia_id, str):
        return None
    match = _DIA_SESSION_RE.match(dia_id.strip())
    if not match:
        return None
    return int(match.group(1))


def convert_conversation(conv: dict) -> list[dict]:
    """Convert one locomo10.json conversation into harness question dicts.

    INGEST CAVEAT (measured on the first live retrieval run): lme_harness.ingest writes
    op=remember with exact dedupe ON, and remember()'s exact dedupe is global across
    scopes - every LoCoMo question re-ingests the SAME conversation, so questions 2+
    fold into question 1's scope and their own scopes stay empty. Retrieval evals use
    tools/eval_locomo.py (exact=False, the doc-index pattern). An answer-level LoCoMo
    run through lme_harness needs the same exact=False ingest path before its numbers
    mean anything; LME haystacks are per-question unique, so the filed protocol is
    unaffected there.
    """
    sample_id = conv.get("sample_id", "unknown")
    qa_list = conv.get("qa") or []
    # Review fix (real data): locomo10 wraps the dialogues under conv["conversation"]
    # (speaker_a/session_N/...); the delegate read them at the top level and produced
    # empty haystacks. Accept either shape so synthetic fixtures stay simple.
    body = conv.get("conversation") or conv
    nums = _session_numbers(body)
    session_ids = [f"s{n}" for n in nums]
    haystack_dates = [
        parse_locomo_date(body.get(f"session_{n}_date_time", ""))
        for n in nums
    ]
    last_date = (
        parse_locomo_date(body.get(f"session_{nums[-1]}_date_time", ""))
        if nums
        else ""
    )

    questions: list[dict] = []
    for qi, qa in enumerate(qa_list, start=1):
        evidence = qa.get("evidence") or []
        evidence_set = {str(item) for item in evidence}

        # Speaker-prefix law: ingest writes role != user turns with an assistant lead,
        # so both LoCoMo speakers ride as role="user" with the speaker name prefixed.
        haystack_sessions: list[list[dict]] = []
        for n in nums:
            turns: list[dict] = []
            for turn in body.get(f"session_{n}", []) or []:
                dia_id = str(turn.get("dia_id") or "")
                speaker = turn.get("speaker") or ""
                text = turn.get("text") or ""
                turns.append(
                    {
                        "role": "user",
                        "content": f"{speaker}: {text}",
                        "has_answer": dia_id in evidence_set,
                    }
                )
            haystack_sessions.append(turns)

        evidence_sessions = sorted(
            {
                n
                for n in (_dia_to_session_number(item) for item in evidence)
                if n is not None
            }
        )
        answer_session_ids = [f"s{n}" for n in evidence_sessions]

        try:
            category = int(qa.get("category", 4))
        except (TypeError, ValueError):
            category = 4
        question_type = CATEGORY_TYPE.get(category, "single-session-user")

        # _abs suffix law: category 5 is adversarial/abstention; the harness selects
        # abstention by question_id ending in _abs, so the suffix is mandatory.
        suffix = "_abs" if category == 5 else ""
        question_id = f"locomo_{sample_id}_q{qi}{suffix}"

        questions.append(
            {
                "question_id": question_id,
                "question_type": question_type,
                "question": str(qa.get("question") or ""),
                "answer": str(
                    qa.get("answer") or qa.get("adversarial_answer") or "Not mentioned"
                ),
                "question_date": last_date,
                "haystack_session_ids": session_ids,
                "answer_session_ids": answer_session_ids,
                "haystack_dates": haystack_dates,
                "haystack_sessions": haystack_sessions,
                "locomo_category": category,
            }
        )
    return questions


def load_locomo(path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path}: locomo JSON must be a list of conversations")
    questions: list[dict] = []
    for conv in data:
        questions.extend(convert_conversation(conv))
    return questions


def load_lme(path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path}: lme JSON must be a list of question dicts")
    for index, question in enumerate(data):
        if not isinstance(question, dict):
            raise ValueError(f"{path}: question {index} is not an object")
        missing = [key for key in REQUIRED_LME_KEYS if key not in question]
        if missing:
            raise ValueError(f"{path}: question {index} missing required keys: {missing}")
        question["answer"] = str(question["answer"])
    return data


def write_mapped(questions, out_path) -> str:
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(questions, handle, indent=1, ensure_ascii=False)
    return str(out_path)


def summarize(questions) -> dict:
    by_type = Counter(str(q.get("question_type", "")) for q in questions)
    by_category = Counter(
        q.get("locomo_category") for q in questions if "locomo_category" in q
    )
    return {
        "questions": len(questions),
        "by_type": dict(sorted(by_type.items())),
        "by_category": dict(sorted(by_category.items())),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Map LoCoMo or LME oracle JSON into Strata harness question dicts."
    )
    parser.add_argument("--benchmark", required=True, choices=("locomo", "lme"))
    parser.add_argument("--data", default=None, help="input JSON path")
    parser.add_argument("--out", default=None, help="mapped JSON output path")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="keep first N mapped questions; 0 means no limit",
    )
    parser.add_argument(
        "--sample-ids",
        default="",
        help="locomo only: comma-separated sample_id filter applied before mapping",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="compatibility flag; this mapper only prints the next harness command",
    )
    args = parser.parse_args(argv)

    sample_ids = [item.strip() for item in args.sample_ids.split(",") if item.strip()]
    if args.benchmark == "locomo":
        data_path = args.data or str(path("locomo", "data", "locomo10.json"))
        out_path = args.out or str(lme_path("locomo_mapped.json"))
        if sample_ids:
            with open(data_path, encoding="utf-8") as handle:
                conversations = json.load(handle)
            if not isinstance(conversations, list):
                raise ValueError(f"{data_path}: locomo JSON must be a list")
            wanted = set(sample_ids)
            conversations = [
                conv
                for conv in conversations
                if str(conv.get("sample_id")) in wanted
            ]
            questions: list[dict] = []
            for conv in conversations:
                questions.extend(convert_conversation(conv))
        else:
            questions = load_locomo(data_path)
    else:
        if sample_ids:
            parser.error("--sample-ids is only supported for --benchmark locomo")
        data_path = args.data or str(LME_DATA)
        out_path = args.out or str(lme_path("lme_mapped.json"))
        questions = load_lme(data_path)

    if args.limit > 0:
        questions = questions[: args.limit]

    write_mapped(questions, out_path)
    print(json.dumps(summarize(questions), indent=2, ensure_ascii=False))
    next_cmd = [
        "python",
        "tools/lme_harness.py",
        "--data",
        out_path,
        "--url",
        "http://127.0.0.1:8006",
        "--repeats",
        "3",
    ]
    print("next:", shlex.join(next_cmd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())