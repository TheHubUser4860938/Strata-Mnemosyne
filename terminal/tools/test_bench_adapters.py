"""Phase 3 adapter tests: LoCoMo mapping law (nesting, dates, _abs suffix, evidence
sessions) on synthetic data shaped like the real locomo10.json."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import bench_adapters as A                                      # noqa: E402


def synthetic():
    return {
        "sample_id": "conv-1",
        "qa": [
            {"question": "When did Caroline go to the group?", "answer": "7 May 2023",
             "evidence": ["D1:2"], "category": 2},
            {"question": "What did Caroline realize?", "adversarial_answer": "self-care",
             "evidence": ["D2:1"], "category": 5},
        ],
        "conversation": {
            "speaker_a": "Caroline", "speaker_b": "Melanie",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [{"speaker": "Caroline", "dia_id": "D1:1", "text": "hi"},
                          {"speaker": "Melanie", "dia_id": "D1:2", "text": "hello"}],
            "session_2_date_time": "3:00 PM on 9 May, 2023",
            "session_2": [{"speaker": "Caroline", "dia_id": "D2:1", "text": "I realized a thing"}],
        },
    }


class ConvertConversation(unittest.TestCase):
    def test_real_shape_nesting_and_dates(self):
        qs = A.convert_conversation(synthetic())
        self.assertEqual(len(qs), 2)
        q = qs[0]
        self.assertEqual(q["question_type"], "temporal-reasoning")
        self.assertEqual(q["haystack_dates"], ["2023-05-08", "2023-05-09"],
                         "lowercase pm must parse (review fix)")
        self.assertEqual(q["question_date"], "2023-05-09")
        self.assertEqual(q["answer_session_ids"], ["s1"])
        turns = [t for s in q["haystack_sessions"] for t in s]
        self.assertEqual([t["has_answer"] for t in turns], [False, True, False])
        self.assertTrue(turns[0]["content"].startswith("Caroline:"))
        self.assertEqual(q["locomo_category"], 2)

    def test_adversarial_gets_abs_suffix_and_answer(self):
        qs = A.convert_conversation(synthetic())
        self.assertTrue(qs[1]["question_id"].endswith("_abs"))
        self.assertEqual(qs[1]["answer"], "self-care")

    def test_parse_locomo_date_passthrough(self):
        self.assertEqual(A.parse_locomo_date("2023-05-08"), "2023-05-08")
        self.assertEqual(A.parse_locomo_date("someday"), "someday")
        self.assertEqual(A.parse_locomo_date(""), "")


if __name__ == "__main__":
    unittest.main()
