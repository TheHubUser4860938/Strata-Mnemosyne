#!/usr/bin/env python3
"""tools/test_m7_consolidate.py - cluster() survivor law (item 4).

    python3 tools/test_m7_consolidate.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m7_consolidate import cluster                                       # noqa: E402


def vec():
    v = np.zeros(8, dtype=np.float32)
    v[0] = 1.0
    return v.tobytes()


class ClusterSurvivor(unittest.TestCase):
    def test_seed_not_fullest_still_exactly_one_survivor(self):
        # Newest id (3) seeds the cluster but carries the SHORTEST text; the fullest
        # row (1) keeps. The seed must retire too - the old `keep != i` removal left
        # BOTH seed and keeper active (two survivors, one cluster).
        rows = [(1, "a much longer fuller text about the engine version here", vec()),
                (2, "medium length text about engine", vec()),
                (3, "short", vec())]
        out = cluster(rows, 0.85)
        self.assertEqual(len(out), 1, out)
        keep_id, _text, drops = out[0]
        self.assertEqual(keep_id, 1)
        self.assertEqual(sorted(drops), [2, 3], "seed 3 retires with the cluster")

    def test_seed_fullest_retires_all_members(self):
        rows = [(1, "short one", vec()),
                (2, "a much longer fuller text about the engine version here", vec()),
                (3, "tiny", vec())]
        out = cluster(rows, 0.85)
        self.assertEqual(len(out), 1, out)
        keep_id, _text, drops = out[0]
        self.assertEqual(keep_id, 2)
        self.assertEqual(sorted(drops), [1, 3])

    def test_unrelated_rows_form_no_cluster(self):
        v2 = np.zeros(8, dtype=np.float32)
        v2[1] = 1.0
        rows = [(1, "alpha fact", vec()), (2, "beta fact", v2.tobytes())]
        self.assertEqual(cluster(rows, 0.85), [])


if __name__ == "__main__":
    unittest.main()
