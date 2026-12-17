#!/usr/bin/env python3
"""tools/test_m4_fold.py - group-write honesty (item 8): a pinned member (HTTP 200
{"invalidated": false}) never counts as folded, and a failure aborts the group
instead of half-folding it in silence.

    python3 tools/test_m4_fold.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m4_fold import _apply_fold                                          # noqa: E402

KEEP = {"id": 1, "class": "USR", "scope": "fw", "text": "keeper fact"}
OTHERS = [{"id": 2, "class": "USR", "scope": "fw", "text": "twin one"},
          {"id": 3, "class": "USR", "scope": "fw", "text": "twin two"}]


def fake_post(responses):
    calls = []

    def post(url, payload):
        calls.append(payload)
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    post.calls = calls
    return post


class ApplyFold(unittest.TestCase):
    def test_all_confirmed_counts_the_group(self):
        post = fake_post([{"id": 99}, {"invalidated": True}, {"invalidated": True}])
        ok, folded, held, err = _apply_fold("http://x", KEEP, OTHERS, "merged", post_fn=post)
        self.assertTrue(ok, err)
        self.assertEqual(folded, [2, 3])
        self.assertEqual(held, [])

    def test_pinned_member_aborts_group_and_does_not_count(self):
        post = fake_post([{"id": 99}, {"invalidated": True},
                          {"invalidated": False, "pinned": True}])
        ok, folded, held, err = _apply_fold("http://x", KEEP, OTHERS, "merged", post_fn=post)
        self.assertFalse(ok)
        self.assertEqual(held, [3])
        self.assertIn("NOT counted", err)

    def test_http_failure_raises_for_caller_to_abort_group(self):
        post = fake_post([{"id": 99}, RuntimeError("connection reset")])
        with self.assertRaises(RuntimeError):
            _apply_fold("http://x", KEEP, OTHERS, "merged", post_fn=post)

    def test_correct_without_id_is_a_failure_not_a_fold(self):
        post = fake_post([{"error": "boom"}])
        with self.assertRaises(RuntimeError):
            _apply_fold("http://x", KEEP, OTHERS, "merged", post_fn=post)


if __name__ == "__main__":
    unittest.main()
