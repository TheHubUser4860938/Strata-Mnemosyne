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

    def test_pinned_invalid_is_kept(self):
        rid = self.mem.remember("pinned dead fact", scope="fw")["id"]
        self.conn.execute("update memories set invalid_at = now() - interval '90 days',"
                          " pinned = true where id=%s", (rid,))
        self.conn.commit()
        self.assertEqual(purge_invalid(self.conn, 30, apply=False)["candidates"], 0)


if __name__ == "__main__":
    unittest.main()
