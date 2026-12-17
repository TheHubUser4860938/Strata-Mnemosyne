#!/usr/bin/env python3
"""tools/test_m4_invalid_tidy.py - tidy's invalid-row retention (everos-port 0.6).

    python3 tools/test_m4_invalid_tidy.py
"""
import hashlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import m4_invalid_tidy as tidy
from m4_invalid_tidy import purge_invalid
from serve.test_memory import MemoryService


class InvalidTidy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemoryService(self.tmp)
        self.conn = self.mem.conn

    def tearDown(self):
        self.mem.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_old_unreferenced_invalid_purged_with_ledger_chain_kept(self):
        active = self.mem.remember("an active fact", scope="fw")["id"]
        junk = self.mem.remember("old unreferenced junk", scope="fw")["id"]
        chain_target = self.mem.remember("chain target still referenced", scope="fw")["id"]
        recent = self.mem.remember("recently invalidated", scope="fw")["id"]
        self.conn.execute("update memories set invalid_at = now() - interval '40 days' where id=%s",
                          (junk,))
        self.conn.execute("update memories set invalid_at = now() - interval '40 days' where id=%s",
                          (chain_target,))
        # another (recently invalidated) row points AT chain_target: that makes chain_target a
        # chain scar, keep it; `recent` itself is younger than 30d, so it is not purged either.
        self.conn.execute("update memories set invalid_at = now(), superseded_by=%s where id=%s",
                          (chain_target, recent))
        self.conn.commit()
        dry = purge_invalid(self.conn, 30, apply=False)
        self.assertEqual(dry["candidates"], 1)
        self.assertEqual(dry["ids"], [junk])
        res = purge_invalid(self.conn, 30, apply=True)
        self.assertEqual(res["purged"], 1)
        live = {r[0] for r in self.conn.execute("select id from memories").fetchall()}
        self.assertNotIn(junk, live)
        self.assertIn(active, live)
        self.assertIn(chain_target, live)
        self.assertIn(recent, live)
        led = self.conn.execute("select mem_id, text_hash, reason, actor from purges").fetchall()
        self.assertEqual(len(led), 1)
        self.assertEqual(led[0][0], junk)
        self.assertEqual(led[0][1], hashlib.sha256(b"old unreferenced junk").hexdigest())
        self.assertEqual(led[0][3], "strata-tidy")
        # second pass is a no-op
        self.assertEqual(purge_invalid(self.conn, 30, apply=True)["purged"], 0)

    def test_page_source_reference_is_kept(self):
        # item 9: a page written FROM this row cites it in pages.source - chain scar.
        rid = self.mem.remember("page evidence fact", scope="fw")["id"]
        self.conn.execute("update memories set invalid_at = now() - interval '40 days' where id=%s",
                          (rid,))
        self.mem.page(name="profile", question="q", answer="ans", scope="user", source=[rid])
        self.conn.commit()
        self.assertEqual(purge_invalid(self.conn, 30, apply=False)["candidates"], 0)

    def test_pin_landing_after_selection_wins_the_delete(self):
        # item 9 race: candidate selected, then the row is pinned before the delete.
        rid = self.mem.remember("raced pin fact", scope="fw")["id"]
        self.conn.execute("update memories set invalid_at = now() - interval '40 days' where id=%s",
                          (rid,))
        self.conn.commit()
        real = tidy.purgable_invalid

        def select_then_pin(conn, days=30):
            rows = real(conn, days)
            conn.execute("update memories set pinned=true where id=%s", (rid,))
            conn.commit()
            return rows

        tidy.purgable_invalid = select_then_pin
        try:
            res = purge_invalid(self.conn, 30, apply=True)
        finally:
            tidy.purgable_invalid = real
        self.assertEqual(res["purged"], 0, res)
        self.assertEqual(res["skipped_raced"], 1, res)
        live = {r[0] for r in self.conn.execute("select id from memories").fetchall()}
        self.assertIn(rid, live)
        self.assertEqual(self.conn.execute("select count(*) from purges").fetchone()[0], 0,
                         "a spared row earns no ledger entry")

    def test_pinned_invalid_is_kept(self):
        rid = self.mem.remember("pinned dead fact", scope="fw")["id"]
        self.conn.execute("update memories set invalid_at = now() - interval '90 days',"
                          " pinned = true where id=%s", (rid,))
        self.conn.commit()
        self.assertEqual(purge_invalid(self.conn, 30, apply=False)["candidates"], 0)


if __name__ == "__main__":
    unittest.main()
