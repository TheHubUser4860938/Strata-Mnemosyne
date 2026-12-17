#!/usr/bin/env python3
"""tools/test_m15_prune_turns.py - turn retention (everos-port 0.6).

    python3 tools/test_m15_prune_turns.py
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from m15_prune_turns import (DEFAULT_DAYS, PROPOSAL_EXPIRY_DAYS, prune_turns)
from serve.test_memory import MemoryService


class PruneTurns(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemoryService(self.tmp)
        self.conn = self.mem.conn

    def tearDown(self):
        self.mem.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _turn(self, user, processed, age_days):
        tid = self.mem.journal_turn("fw", user, "ok", "m")
        self.conn.execute("update turns set processed=%s, created_at = now() - (%s * interval '1 day')"
                          " where id=%s", (processed, age_days, tid))
        self.conn.commit()
        return tid

    def test_only_processed_old_turns_are_deleted(self):
        old_done = self._turn("old processed", 1, 40)
        old_pending = self._turn("old pending", 0, 40)
        new_done = self._turn("new processed", 1, 2)
        dry = prune_turns(self.conn, 30, dry_run=True)
        self.assertEqual(dry["processed_old"], 1)
        self.assertEqual(dry["pending_old_kept"], 1)
        self.assertEqual(dry["deleted"], 0)
        self.assertEqual(self.conn.execute("select count(*) from turns").fetchone()[0], 3)
        res = prune_turns(self.conn, 30, vacuum=False)
        self.assertEqual(res["deleted"], 1)
        ids = {r[0] for r in self.conn.execute("select id from turns").fetchall()}
        self.assertEqual(ids, {old_pending, new_done})
        self.assertNotIn(old_done, ids)
        # memory rows and the purges ledger are untouched
        self.assertEqual(self.conn.execute("select count(*) from purges").fetchone()[0], 0)

    def test_days_must_be_positive(self):
        with self.assertRaises(ValueError):
            prune_turns(self.conn, 0)

    def test_default_horizon_outlives_proposal_expiry(self):
        # item 38: m14 expires proposals at 30d; the turn default must sit past it.
        self.assertGreater(DEFAULT_DAYS, PROPOSAL_EXPIRY_DAYS)

    def test_turn_cited_by_live_proposal_is_spared(self):
        cited = self._turn("cited old processed", 1, 40)
        uncited = self._turn("uncited old processed", 1, 40)
        from psycopg.types.json import Jsonb
        self.conn.execute(
            "insert into proposals(kind,scope,payload,evidence,confidence,status)"
            " values('fact','fw',%s,%s,0.5,'proposed')",
            (Jsonb({"text": "a cited fact"}), Jsonb({"turn_id": cited})))
        self.conn.commit()
        res = prune_turns(self.conn, 30, vacuum=False)
        self.assertEqual(res["deleted"], 1, res)
        ids = {r[0] for r in self.conn.execute("select id from turns").fetchall()}
        self.assertIn(cited, ids)
        self.assertNotIn(uncited, ids)


if __name__ == "__main__":
    unittest.main()
