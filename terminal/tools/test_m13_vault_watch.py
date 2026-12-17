"""Phase 4.2 watcher tests: human edits import by supersession, DB wins conflicts,
deletes propose deprecations, tombstones never resurrect, CASE/SKILL/page notes are
read-only, human-owned notes are untouched, and dry-run writes nothing."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import m13_vault_watch as W                                      # noqa: E402
import m10_vault as V                                            # noqa: E402
from serve.frontend import ChatTemplate                          # noqa: E402
from serve.memory import MemoryService                           # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402


class Watcher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "vault"
        self.mem = MemoryService(self.tmp.name + "/store")
        self.fid = self.mem.remember("the sweep drains the queue nightly",
                                     scope="fw", klass="OPS/SWEEP")["id"]
        self.cid = self.mem.remember_case(
            scope="fw", task_intent="Fix the pool", outcome="pool works",
            evidence={"kind": "test", "ref": "pool tests"})["id"]
        rows = []
        with self.mem.lock:
            got = self.mem.conn.execute(
                "select id,text,class,scope,confidence,extract(epoch from updated_at) "
                "from memories where invalid_at is null order by id").fetchall()
            self.mem.conn.commit()
        for rid, text, klass, scope, conf, epoch in got:
            head = (klass or "").split("/", 1)[0].upper()
            rows.append({"id": rid, "text": text, "class": klass, "scope": scope,
                         "confidence": conf, "when": "2026-12-16 10:00", "proof": 0,
                         "stale": False, "why": "", "scar": [], "supersedes": "",
                         "superseded_by": "", "filed": "",
                         "kind": head.lower() if head in ("CASE", "SKILL") else "fact",
                         "status": "active", "updated_epoch": int(epoch or 0)})
        profile = ("---\nkind: \"page\"\nname: \"profile\"\nshelf: \"PAGE\"\n"
                   "scope: \"user\"\nwhen: \"2026-12-16 10:00\"\nupdated: 1\n"
                   "status: \"active\"\n---\n## Who\n\n- someone\n")
        V.project(self.out, rows, {}, extra={"profile.md": profile,
                                             "_CONCEPT widgets.md": "---\nconcept: \"widgets\"\nfacts: 1\n---\n# widgets\n",
                                             "code/widget.md": "# widget\n"})
        self.note = self.out / "OPS" / V.note_name(self.fid, "the sweep drains the queue nightly")
        self.case_note = self.out / "CASE" / V.note_name(self.cid, got[1][1] if len(got) > 1 else "")

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def row(self, rid):
        with self.mem.lock:
            r = self.mem.conn.execute(
                "select text, invalid_at from memories where id=%s", (rid,)).fetchone()
            self.mem.conn.commit()
        return r

    def edit_note(self, path, new_body):
        head, _, _tail = path.read_text().partition("\n---\n")
        path.write_text(head + "\n---\n" + new_body + "\n", encoding="utf-8")
        return path

    def test_unchanged_run_counts_and_writes_nothing(self):
        res = W.watch(self.out, self.mem, apply=True)
        self.assertEqual(res["corrected"], 0, res)
        self.assertGreaterEqual(res["unchanged"], 1)
        # CASE + profile + concept + code + Home.md + facts.base + chain.base (item 40d:
        # m10 now manifests its generated files; the watcher treats them read-only)
        self.assertEqual(res["read_only"], 7, res)
        self.assertEqual(res["errors"], [], res)

    def test_human_edit_imports_by_supersession(self):
        self.edit_note(self.note, "the sweep drains the queue hourly now")
        res = W.watch(self.out, self.mem, apply=True)
        self.assertEqual(res["corrected"], 1, res)
        old = self.row(self.fid)
        self.assertIsNotNone(old)
        self.assertTrue(old[0].startswith("the sweep drains"), old)
        with self.mem.lock:
            new = self.mem.conn.execute(
                "select text, source from memories where invalid_at is null and text like '%hourly%'"
            ).fetchone()
            self.mem.conn.commit()
        self.assertEqual(new, ("the sweep drains the queue hourly now", "vault"))

    def test_dry_run_counts_without_writing(self):
        self.edit_note(self.note, "edited in dry run only")
        res = W.watch(self.out, self.mem, apply=False)
        self.assertEqual(res["corrected"], 1, res)
        self.assertEqual(self.row(self.fid)[0], "the sweep drains the queue nightly")

    def test_conflict_db_newer_wins_and_writes_conflict_copy(self):
        self.edit_note(self.note, "a conflicting human edit")
        with self.mem.lock:
            self.mem.conn.execute(
                "update memories set updated_at = now() + interval '1 day' where id=%s",
                (self.fid,))
            self.mem.conn.commit()
        res = W.watch(self.out, self.mem, apply=True)
        self.assertEqual(res["conflicted"], 1, res)
        self.assertEqual(self.row(self.fid)[0], "the sweep drains the queue nightly")
        conflicts = list(self.out.rglob("*.conflict.md"))
        self.assertEqual(len(conflicts), 1)
        self.assertIn("conflicting human edit", conflicts[0].read_text())

    def test_deleted_note_files_a_deprecate_proposal(self):
        self.note.unlink()
        res = W.watch(self.out, self.mem, apply=True)
        self.assertEqual(res["proposed_deletes"], 1, res)
        with self.mem.lock:
            props = self.mem.conn.execute(
                "select kind, payload->>'action', payload->>'memory_id' from proposals "
                "where status='proposed'").fetchall()
            self.mem.conn.commit()
        self.assertIn(("fact", "deprecate", str(self.fid)), [(a, b, c) for a, b, c in props])

    def test_status_flip_files_proposal_and_row_stays_active(self):
        text = self.note.read_text().replace('status: "active"', 'status: "deprecated"')
        self.note.write_text(text, encoding="utf-8")
        res = W.watch(self.out, self.mem, apply=True)
        self.assertEqual(res["proposed_deletes"], 1, res)
        self.assertIsNone(self.row(self.fid)[1], "proposal only - the row is not retired unattended")

    def test_case_note_edit_is_read_only(self):
        # find the case note by glob (slug depends on the case text)
        cases = list(self.out.glob("CASE/*.md"))
        self.assertEqual(len(cases), 1, list(self.out.rglob("*.md")))
        self.edit_note(cases[0], "CASE: totally rewritten -> no")
        res = W.watch(self.out, self.mem, apply=True)
        self.assertGreaterEqual(res["read_only"], 1)
        self.assertIn("Fix the pool", self.row(self.cid)[0])

    def test_tombstoned_row_never_resurrects(self):
        self.mem.invalidate(self.fid)
        self.edit_note(self.note, "the sweep drains the queue nightly - resurrected?")
        res = W.watch(self.out, self.mem, apply=True)
        self.assertEqual(res["skipped_tombstone"], 1, res)
        with self.mem.lock:
            active = self.mem.conn.execute(
                "select count(*) from memories where invalid_at is null and text like '%resurrected%'"
            ).fetchone()[0]
            self.mem.conn.commit()
        self.assertEqual(active, 0)

    def test_human_note_untouched_and_inbox_imports(self):
        human = self.out / "OPS" / "my own note.md"
        human.write_text("---\nid: 99999\nshelf: \"TECH\"\n---\nhuman words\n", encoding="utf-8")
        inbox = self.out / "inbox"
        inbox.mkdir()
        (inbox / "new fact.md").write_text(
            '---\nshelf: "TECH"\nscope: "fw"\n---\nthe vault inbox fact landed\n', encoding="utf-8")
        res = W.watch(self.out, self.mem, apply=True)
        self.assertGreaterEqual(res["skipped_human"], 1, res)
        self.assertEqual(res["imported"], 1, res)
        # item 36: an applied inbox import CONSUMES its file - no re-import every run
        self.assertFalse((inbox / "new fact.md").exists())
        self.assertEqual(W.watch(self.out, self.mem, apply=True)["imported"], 0)
        self.assertEqual(human.read_text(), "---\nid: 99999\nshelf: \"TECH\"\n---\nhuman words\n")
        with self.mem.lock:
            got = self.mem.conn.execute(
                "select source, class from memories where text like '%inbox fact%'").fetchone()
            self.mem.conn.commit()
        self.assertEqual(got, ("vault", "TECH"))

    def test_wild_shelf_inbox_imports(self):
        # item 36: WILD was missing from VAULT_CLASSES, so wild-shelf notes (the very
        # rows m10 exports into a WILD folder) could never import back.
        self.assertIn("WILD", W.VAULT_CLASSES)
        inbox = self.out / "inbox"
        inbox.mkdir(exist_ok=True)
        (inbox / "wild fact.md").write_text(
            '---\nshelf: "WILD"\nscope: "fw"\n---\na wild inbox fact landed\n', encoding="utf-8")
        res = W.watch(self.out, self.mem, apply=True)
        self.assertEqual(res["imported"], 1, res)
        with self.mem.lock:
            got = self.mem.conn.execute(
                "select class from memories where text like '%wild inbox fact%'").fetchone()
            self.mem.conn.commit()
        self.assertEqual(got, ("WILD",))

    def test_inbox_dry_run_does_not_consume(self):
        inbox = self.out / "inbox"
        inbox.mkdir(exist_ok=True)
        f = inbox / "dry fact.md"
        f.write_text('---\nshelf: "TECH"\nscope: "fw"\n---\ndry inbox fact\n', encoding="utf-8")
        res = W.watch(self.out, self.mem, apply=False)
        self.assertEqual(res["imported"], 1, res)
        self.assertTrue(f.exists(), "dry run must leave the inbox file in place")


class DeprecatePromote(unittest.TestCase):
    """The promotion half of a vault deletion proposal (server op=promote)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "the mock answer", max_context=131072)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.memory = MemoryService(self.tmp.name, tool=True)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.fid = self.svc.memory.remember("a fact the vault deleted", scope="fw",
                                             klass="OPS")["id"]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.memory.close()
        self.tmp.cleanup()

    def post(self, **body):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/memory", json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read().decode()
        conn.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data

    def test_deprecate_promotion_retires_the_row_once(self):
        st, body = self.post(op="propose", kind="fact", scope="fw",
                             payload={"text": "a fact the vault deleted", "action": "deprecate",
                                      "memory_id": self.fid},
                             evidence={"memory_ids": [self.fid]})
        self.assertEqual(st, 200, body)
        pid = body["proposal"]["id"]
        st, body = self.post(op="promote", id=pid)
        self.assertEqual(st, 200, body)
        self.assertEqual(body["proposal"]["deprecated"], [self.fid])
        with self.svc.memory.lock:
            inv = self.svc.memory.conn.execute(
                "select invalid_at is not null from memories where id=%s", (self.fid,)).fetchone()[0]
            self.svc.memory.conn.commit()
        self.assertTrue(inv)
        active = self.svc.memory.search("fact the vault deleted", scope="fw", limit=5)
        self.assertNotIn(self.fid, [h["id"] for h in active])


if __name__ == "__main__":
    unittest.main()
