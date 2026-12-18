"""Unit tests for the purge-ledger evaluation harness.

Why: this harness is the only replayable check that the write-policy gate still refuses
task state and still spares durable facts, so its counting rules (rates, false-positive
breakdown, missing ledgers, --limit sampling) are pinned here with synthetic rows and a
stubbed gate instead of the real /tank corpus.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_purge_ledger as tool  # noqa: E402
from eval_purge_ledger import ACCEPT_FILE, REJECT_FILE, load_jsonl, main, summarize  # noqa: E402


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture()
def gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deterministic stand-ins so tests do not depend on the live gate's regexes."""
    monkeypatch.setattr(tool, "is_task_state", lambda text: "task state" in text.lower())
    monkeypatch.setattr(
        tool,
        "sensitive_kind",
        lambda text, klass="": "health" if "blood pressure" in text.lower() else "",
    )


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    write_jsonl(
        tmp_path / REJECT_FILE,
        [
            {"label": "reject", "text_head": "task state: step 3 of 9 done", "text_hash": "h1"},
            {"label": "reject", "text_head": "task state: cursor rewound to 42", "text_hash": "h2"},
        ],
    )
    write_jsonl(
        tmp_path / ACCEPT_FILE,
        [
            {"label": "accept", "text": "Ada Lovelace annotated the analytical engine", "class": "people"},
            {"label": "accept", "text": "task state: step 3 of 9 done", "class": "ops"},
            {"label": "accept", "text": "blood pressure medication is lisinopril 10mg", "class": "health"},
        ],
    )
    return tmp_path


def test_summarize_counts_and_rates(gate: None) -> None:
    reject_rows = [
        {"text_head": "task state: step 3 of 9 done"},
        {"text_head": "session cursor at 42"},
    ]
    accept_rows = [
        {"text": "Ada Lovelace annotated the analytical engine", "class": "people"},
        {"text": "task state: step 3 of 9 done", "class": "ops"},
        {"text": "blood pressure medication is lisinopril 10mg", "class": "health"},
    ]
    summary = summarize(reject_rows, accept_rows)
    assert summary["reject_total"] == 2
    assert summary["reject_flagged"] == 1
    assert summary["reject_rate"] == 0.5
    assert summary["accept_total"] == 3
    assert summary["accept_flagged"] == 1
    assert summary["accept_false_positive_rate"] == round(1 / 3, 4)
    assert summary["sensitive_accept"] == 1
    assert summary["false_positive_classes"] == {"ops": 1}


def test_summarize_empty_ledgers_are_zero_not_nan(gate: None) -> None:
    summary = summarize([], [])
    assert summary["reject_rate"] == 0.0
    assert summary["accept_false_positive_rate"] == 0.0
    assert summary["false_positive_classes"] == {}


def test_load_jsonl_missing_file_is_empty(tmp_path: Path) -> None:
    assert load_jsonl(tmp_path / "absent.jsonl") == []


def test_load_jsonl_skips_blank_and_broken_lines(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\nnot json\n{"a": 2}\n', encoding="utf-8")
    assert load_jsonl(path) == [{"a": 1}, {"a": 2}]


def test_cli_json_reports_expected_keys(corpus: Path, gate: None, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--dir", str(corpus), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["reject_total"] == 2
    assert payload["reject_flagged"] == 2
    assert payload["reject_rate"] == 1.0
    assert payload["accept_total"] == 3
    assert payload["accept_flagged"] == 1
    assert payload["sensitive_accept"] == 1
    assert payload["false_positive_classes"] == {"ops": 1}
    assert payload["missing"] == []


def test_cli_missing_ledgers_are_noted(tmp_path: Path, gate: None, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--dir", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["reject_total"] == 0
    assert payload["accept_total"] == 0
    assert sorted(payload["missing"]) == sorted([REJECT_FILE, ACCEPT_FILE])


def test_cli_limit_samples_first_rows(corpus: Path, gate: None, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--dir", str(corpus), "--limit", "1", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["reject_total"] == 1
    assert payload["accept_total"] == 1
    assert payload["limit"] == 1


def test_human_report_names_the_ledger(corpus: Path, gate: None, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--dir", str(corpus)]) == 0
    out = capsys.readouterr().out
    assert "purge-ledger" in out
    assert "sensitive_accept 1" in out
    assert "ops=1" in out


def test_summarize_labels_recall_and_fp(gate: None) -> None:
    rows = [
        {"text": "task state one", "label": "TASK"},
        {"text": "task state two", "label": "TASK"},
        {"text": "a durable fact", "label": "DURABLE"},
        {"text": "task state durable?", "label": "DURABLE"},
        {"text": "no label row", "label": "OTHER"},
    ]
    out = tool.summarize_labels(rows)
    assert out == {"task_total": 2, "task_flagged": 2, "recall": 1.0,
                   "durable_total": 2, "durable_flagged": 1,
                   "false_positive_rate": 0.5}
