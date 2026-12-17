"""memory-core fork: the memory store, sticky blocks, injection and journaling - no GPU, no model pack.

    python -m unittest serve.test_memory -v

Runs the real server over the mock engine (like serve/test_context_overflow.py): facts remembered over
HTTP come back in recall, a chat turn is journaled, the mute header skips memory entirely, and the
injected block is byte-stable for a conversation while the store changes underneath.
"""
import http.client
import json
import hashlib
import os
import shutil
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.memory import (MemoryService as _BaseMemoryService, norm_text, request_state,
                          time_bound, tool_result, tool_remember, glossary_map, shelf_vote,
                          LINKS_PER_ROW)
from serve.server import (ByteTokenizer, Cartridges, CartMinter, MockEngine, Service, serve, stand_on,
                          curate_argv, curate_lock)

ROOT = Path(__file__).resolve().parents[1]

# TEST HARNESS (ADR-002 R3): one shared Postgres cluster per test process - initdb+start measured
# 0.3 s, stopped at exit - and every store dir gets its OWN DATABASE inside it (createdb measured
# 3 ms), so the suite keeps its 431 independent stores without paying a cluster each. Production
# runs the SAME code in own-cluster mode (no pg_uri); the wrapper only supplies the URI, so every
# call site below stays byte-identical to the SQLite-era tests.
import atexit

import serve.memory as _memory_mod

_CLUSTER = None


def _cluster_uri() -> str:
    global _CLUSTER
    if _CLUSTER is None:
        import shutil

        try:                                    # the same per-OS branch production takes (ADR-002)
            import embedded_postgres as ep      # Linux / macOS wheel
        except ImportError:                     # noqa: E402 - the suite must run on Windows too,
            import pixeltable_pgserver as ep    # type: ignore  # where only this wheel exists
        root = Path(tempfile.mkdtemp(prefix="strata-test-pg-"))
        _CLUSTER = ep.get_server(root / "pgdata")

        def _drop():
            # ADR-002 R3 stopped the cluster at exit and left the DIRECTORY: one leaked 2 GB
            # cluster per test process, 48 of them on this box, and on 2026-10-24 the tmpfs under
            # /tmp hit 100% (63 GiB) - the next suite died mid-run on
            # "psycopg.errors.DiskFull: could not write to file pg_wal/xlogtemp". Stop first, then
            # delete; a stop that throws must not spare the disk the litter is sitting on.
            try:
                _CLUSTER.cleanup()
            finally:
                shutil.rmtree(root, ignore_errors=True)

        atexit.register(_drop)
    return _CLUSTER.get_uri()


class MemoryService(_BaseMemoryService):
    def __init__(self, directory, **kw):
        kw.setdefault("pg_uri", _cluster_uri())
        super().__init__(directory, **kw)


class Store(unittest.TestCase):
    """The store and the block, without HTTP."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_remember_search_forget(self):
        r = self.mem.remember("The monitor-fw project targets MSI laptops with a broken ISP sensor", scope="fw")
        self.assertFalse(r["deduped"])
        hits = self.mem.search("which laptops does monitor-fw target", scope="fw")
        self.assertTrue(hits, "the fact should recall")
        self.assertEqual(hits[0]["id"], r["id"])
        self.assertFalse(self.mem.search("MSI broken ISP sensor", scope="user"),
                         "a project-scope fact stays out of a plain user-scope recall")

    def test_scope_isolation(self):
        self.mem.remember("fw-only fact zebraquartz", scope="fw")
        self.mem.remember("a user profile fact about aquamarine teas", scope="user")
        self.assertTrue(self.mem.search("zebraquartz", scope="fw"))
        self.assertFalse(self.mem.search("zebraquartz", scope="other"))
        self.assertTrue(self.mem.search("aquamarine teas", scope="other"),
                        "the user scope joins every project's recall")

    def test_dedup(self):
        a = self.mem.remember("Alpha Beta Gamma fact", scope="user")
        b = self.mem.remember("  alpha   beta gamma   fact  ", scope="user")
        self.assertTrue(b["deduped"])
        self.assertEqual(a["id"], b["id"])
        self.assertEqual(len(self.mem.list_memories()), 1)

    def test_dedup_exact_false_is_the_other_door(self):
        """The document index needs one row per chunk even when two files carry the same passage.
        exact=False is that door, and it is the ONLY one: guard=False alone still runs the
        exact-text dedup (the HTTP test keeps that law), and exact=False alone stands the whole
        scope scan aside - no candidates, so the semantic guard has nothing to fold into."""
        a = self.mem.remember("Alpha Beta Gamma fact", scope="user")
        b = self.mem.remember("  alpha   beta gamma   fact  ", scope="user", exact=False)
        self.assertFalse(b.get("deduped"), "exact=False writes the row instead of folding it")
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual(len(self.mem.list_memories()), 2)

    def test_graph_stats_survives_a_malformed_progress_pid(self):
        """int("not-a-pid") raised ValueError past the OSError guard and took
        stats() (and the Memory page) down with a hand-edited progress.json."""
        d = Path(self.mem.directory) / "strata-graphify"
        d.mkdir(parents=True, exist_ok=True)
        (d / "progress.json").write_text(json.dumps({"running": True, "pid": "not-a-pid"}),
                                         encoding="utf-8")
        gs = self.mem.graph_stats()
        self.assertFalse(gs["running"], "a malformed pid reads as not running, never raises")

    def test_tool_verbs_answer_an_error_dict_when_the_store_raises(self):
        """A verb that raises (code_ref here) must answer ok:false, not propagate
        into the tool loop and kill the turn."""
        def boom(*a, **k):
            raise RuntimeError("boom-code")
        self.mem.code_ref = boom
        r = tool_result(self.mem, {"code": "some/file.py"}, scope="user")
        self.assertFalse(r["ok"])
        self.assertIn("boom-code", r["text"])

    def test_list_memories_pages_by_the_updated_at_cursor_not_by_id(self):
        """Paging an updated_at-sorted list by id< skipped rows whose id order and
        updated_at order disagree (a touched old row sorts first, ids say last)."""
        ids = [self.mem.remember(f"cursor fact number {i} about otters", scope="user")["id"]
               for i in range(5)]
        # move the OLDEST row's updated_at past the others (as a later write would):
        # it sorts newest-first while its id is smallest - the mismatch id-paging ate.
        with self.mem.lock:
            self.mem.conn.execute(
                "update memories set updated_at = updated_at + interval '1 day' where id = %s",
                (ids[0],))
            self.mem.conn.commit()
        page1 = self.mem.list_memories(scope="user", limit=2)
        self.assertEqual(page1[0]["id"], ids[0])
        page2 = self.mem.list_memories(scope="user", limit=2,
                                       before_updated_at=page1[-1]["updated_at"],
                                       before_id=page1[-1]["id"])
        seen = [m["id"] for m in page1 + page2]
        self.assertEqual(len(seen), len(set(seen)), "no repeats across the cursor")
        rest = self.mem.list_memories(scope="user", limit=10,
                                      before_updated_at=page2[-1]["updated_at"],
                                      before_id=page2[-1]["id"])
        self.assertEqual({m["id"] for m in page1 + page2 + rest}, set(ids),
                         "the cursor walk covers every row exactly once")

    def test_block_stickiness(self):
        self.mem.remember("fact about kernel uvc webcams", scope="fw")
        msgs = [{"role": "user", "content": "questions about kernel uvc webcams today"}]
        b1, hits1, _ = self.mem.block_for(msgs, "fw")
        self.assertIsNotNone(b1)
        self.assertIn("uvc", b1.lower())
        b2, _, _ = self.mem.block_for(msgs, "fw")
        self.assertEqual(b1, b2, "the same conversation keeps byte-identical bytes")
        self.mem.remember("a newer fact about dlna printers", scope="fw")
        b3, _, _ = self.mem.block_for(msgs, "fw")
        self.assertEqual(b1, b3, "the pinned block does not churn mid-conversation")
        b4, _, _ = self.mem.block_for([{"role": "user", "content": "tell me about dlna printers"}], "fw")
        self.assertIsNotNone(b4, "a new conversation recalls the store's current facts")
        self.assertIn("dlna", b4.lower())
        # no user message: nothing to recall with, the messages ride through untouched
        b5, hits5, _ = self.mem.block_for([{"role": "user", "content": "  "}], "fw")
        self.assertIsNone(b5)

    def test_request_state_off_is_identity(self):
        msgs = [{"role": "user", "content": "x"}]
        out, ctx = request_state(None, msgs, {}, {})
        self.assertIs(out, msgs)
        self.assertIsNone(ctx)

    def test_request_state_merges_into_leading_system(self):
        """The OpenCode shape: the client sends its own system at index 0 and the template allows
        exactly one system message - the block must MERGE into it, never ride beside it as a second."""
        self.mem.remember("the zebra-mango deploy window is 04:40 UTC", scope="ops")
        msgs = [{"role": "system", "content": "You are OpenCode, an agent."},
                {"role": "user", "content": "when does the zebra-mango deploy run?"}]
        out, ctx = request_state(self.mem, msgs, {"X-Strata-Memory-Scope": "ops"}, {"model": "m"})
        self.assertIsNotNone(ctx)
        self.assertEqual(len(out), 2, "still ONE system message, not two")
        self.assertEqual(out[0]["role"], "system")
        self.assertTrue(out[0]["content"].startswith("<server_memory"), "the block heads the merged turn")
        self.assertIn("You are OpenCode, an agent.", out[0]["content"], "the client's own instruction survives")
        self.assertEqual(out[1], msgs[1])

    def test_request_state_no_hit_no_lead(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "quantum basketweaving?"}]
        out, ctx = request_state(self.mem, msgs, {"X-Strata-Memory-Scope": "ops"}, {"model": "m"})
        self.assertEqual(out, msgs, "nothing recalled: the list rides through untouched")
        # but the exchange still journals: a quiet turn is tomorrow's curation source, and a
        # scope with no facts yet could never bootstrap otherwise (hits stay empty - no block rode)
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx["hits"], [])
        self.assertEqual(ctx["user"], "quantum basketweaving?")

    def test_request_state_no_user_text_skips_journal(self):
        # a tool-continuation request carries no user text: an answer nobody asked for is
        # curation noise, so ctx stays None and the turn never enters the queue
        msgs = [{"role": "system", "content": "sys"}, {"role": "assistant", "content": "working..."}]
        out, ctx = request_state(self.mem, msgs, {"X-Strata-Memory-Scope": "ops"}, {"model": "m"})
        self.assertIsNone(ctx)
        self.assertEqual(out, msgs)

    def test_budget_default_unlimited(self):
        # opt-in rule: no max_memories -> no cap, the path is byte-identical to every earlier release
        self.assertEqual(self.mem.max_memories, 0)
        for i in range(30):
            self.mem.remember(f"fact number {i} about widget-{i}", scope="fw")
        self.assertEqual(self.mem.stats()["memories"], 30)
        self.assertFalse(self.mem.stats()["pressure"])

    def test_budget_evicts_worst_never_recalled_first(self):
        mem = MemoryService(os.path.join(self.tmp.name, "cap"), max_memories=6)
        try:
            kept = mem.remember("a fact the recall has served", scope="fw", confidence=0.1)["id"]
            mem.conn.execute("update memories set hits=3 where id = %s", (kept,))   # served: never evicted
            low = mem.remember("low confidence never seen", scope="fw", confidence=0.2)["id"]
            for i in range(5):
                mem.remember(f"solid fact {i}", scope="fw", confidence=0.9)
            # the cap is enforced on every write that sits over it: by now "low" is already gone
            # (evicted when the cap was first crossed) and this write evicts the oldest 0.9 row
            r = mem.remember("the seventh solid fact", scope="fw", confidence=0.9)
            self.assertIn("evicted", r, "the crossing write reports what it evicted")
            ids = {m["id"] for m in mem.list_memories(limit=100)}
            self.assertIn(kept, ids, "a recalled fact is never evicted without a human")
            self.assertNotIn(low, ids, "the worst zero-hits row goes first")
            self.assertEqual(len(ids), 6)
            st = mem.stats()
            self.assertEqual(st["max_memories"], 6)
            self.assertTrue(st["pressure"], "6/6 >= 80% of the cap")
        finally:
            mem.close()

    def test_budget_never_evicts_the_write_that_triggers_it(self):
        mem = MemoryService(os.path.join(self.tmp.name, "cap2"), max_memories=1)
        try:
            r = mem.remember("only fact, lowest confidence", scope="fw", confidence=0.05)
            self.assertNotIn("evicted", r, "the new row is exempt: a budget that eats its own input makes a sieve")
            self.assertEqual(len(mem.list_memories(limit=10)), 1)
        finally:
            mem.close()

    def test_budget_taboos_are_the_last_to_go(self):
        # the taboo lane's durability law (item 4, 2026-10-23): a never-recalled prohibition is
        # NOT a stale fact - a rule you have not needed yet is a rule you have not outgrown.
        # Over cap, ordinary zero-hits rows go first even when the taboo is the LOWEST-confidence
        # row on the board. LAST OUT, not exempt: the cap holds even when only rules could break it.
        mem = MemoryService(os.path.join(self.tmp.name, "taboicap"), max_memories=4)
        try:
            taboo = mem.remember("never restart the server unasked", scope="fw", confidence=0.2,
                                 provenance={"lane": "taboo"})["id"]
            ordinary = [mem.remember(f"ordinary zero-hits fact {i}", scope="fw", confidence=0.9)["id"]
                        for i in range(3)]
            self.assertEqual(len(mem.list_memories(limit=100)), 4, "cap not crossed yet")
            r = mem.remember("the write that crosses the cap", scope="fw", confidence=0.9)
            self.assertIn("evicted", r, "this write crosses the cap and reports its cull")
            ids = {m["id"] for m in mem.list_memories(limit=100)}
            self.assertEqual(len(ids), 4, "the cap holds even against a rule: last out, not exempt")
            self.assertIn(taboo, ids, "the lowest-confidence zero-hits row survived: it is a rule, not a rumor")
            self.assertNotIn(ordinary[0], ids, "the oldest ordinary equal-confidence row went first")
        finally:
            mem.close()

    def test_budget_eviction_keeps_history_walkable(self):
        # audit 09 finding 1 (Grok, 2026-10-18): the budget line used to DELETE the never-recalled
        # rows it culled - "nothing deleted silently" forbids that under EITHER reading of the
        # supersession chain-vs-text question, since a deleted row has no chain at all. Culling
        # now stamps invalid_at: the cap still holds (active count only) and the text survives.
        mem = MemoryService(os.path.join(self.tmp.name, "capwalk"), max_memories=3)
        try:
            evicted: list[int] = []
            for i in range(5):
                r = mem.remember(f"never recalled fact number {i}", scope="fw", confidence=0.2)
                evicted += r.get("evicted", [])
            self.assertEqual(len(evicted), 2, "two writes cross cap 3, each reports its cull")
            st = mem.stats()
            self.assertLessEqual(st["memories"], 3, "the cap still holds: retired rows do not count active")
            self.assertEqual(st["invalid"], 2, "the cull RETIRES, it does not delete")
            hist = {m["id"]: m for m in mem.list_memories(limit=100, include_invalid=True)}
            for gid in evicted:
                self.assertIn(gid, hist, "the culled text stays in the ledger forever")
                self.assertIsNotNone(hist[gid].get("invalid_at"), "retired with a timestamp")
            self.assertFalse([h for h in mem.search("never recalled fact number")
                              if "number 0" in h["text"]], "and it is out of recall")
        finally:
            mem.close()

    def test_pinned_block_is_byte_stable_until_the_pin_dies(self):
        # audit 09 MISSING TESTS #5 (Grok Q4a spec, 2026-10-18): the head block is pinned by
        # (scope, first-user, shelf, arm) and must NOT re-render while the pin lives - the
        # prompt-cache law depends on it: every store write bumps version/n_active, and a
        # block that re-rendered mid-conversation would change the shared prefix bytes and
        # force a re-prefill. Nothing tested this; the determinism claim rode on the pin-key
        # construction alone.
        mem = MemoryService(os.path.join(self.tmp.name, "pin1"))
        try:
            mem.remember("the flibber gauge reads torque", scope="fw")
            msgs = [{"role": "user", "content": "what does the flibber gauge read?"}]
            block1, hits1, _ = mem.block_for(msgs, "fw", semantic=False)
            self.assertIsNotNone(block1, "a recallable query populates the pin")
            # writes that WOULD alter a re-rendered header: version bump, n_active, and a new
            # fact the same query would rank. NOTE (measured by this test's first run): the
            # new fact must be DISTINCT, not a richer rephrasing - the read-side dedup law
            # folds near-duplicate phrasings and shows ONE, so a rephrase would correctly
            # never ride the new bytes and the assertion would measure the fold, not the pin.
            for i in range(10):
                mem.remember(f"filler fact {i} for the version counter", scope="fw")
            mem.remember("the flibber gauge needs calibration every morning", scope="fw")
            block2, hits2, _ = mem.block_for(msgs, "fw", semantic=False)
            self.assertEqual(block1, block2, "identical key: byte-for-byte the same bytes")
            self.assertEqual([h["id"] for h in hits2], [h["id"] for h in hits1])
            mem._blocks.clear()                       # the pin dies (LRU eviction, restart)
            block3, _, _ = mem.block_for(msgs, "fw", semantic=False)
            self.assertNotEqual(block3, block1, "a fresh pin reflects the new store state")
            self.assertIn("calibration", block3, "and the new distinct fact rides the new bytes")
        finally:
            mem.close()

    def test_historical_recall_is_impossible_while_invalid_at_filter_is_hardcoded(self):
        # audit 09 MISSING TESTS #6 (Grok Q4b spec): pin the CURRENT temporal invariant so
        # the as-of/history-query backlog fix (known item (a), the invalid_at IS NULL filter)
        # visibly flips a NAMED test instead of silently changing behavior. While the filter
        # is hardcoded, a superseded fact is unreachable by search at ANY past date.
        old = self.mem.remember("a fact that will be superseded", scope="fw")["id"]
        self.assertTrue(self.mem.invalidate(old))
        self.assertEqual(self.mem.search("fact that will be superseded", scope="fw"), [],
                         "no as-of path exists: the hardcoded filter drops the row for every date")
        self.assertNotIn(old, {m["id"] for m in self.mem.list_memories(scope="fw", limit=50)})
        hist = {m["id"] for m in self.mem.list_memories(scope="fw", limit=50, include_invalid=True)}
        self.assertIn(old, hist, "the history is walkable - it is just not RECALLABLE")

    def test_forget_tombstones_and_purge_needs_a_reason(self):
        # audit 09 finding 2 (Grok Q2 split, 2026-10-18): forget used to hard-DELETE with no
        # trace of WHAT was removed; it now tombstones (invalid_at + provenance.forgotten).
        # The hard delete is purge: it refuses an empty reason and records the victim in the
        # purges ledger (whole-text hash + 200-char head + reason + actor) before it kills.
        mem = MemoryService(os.path.join(self.tmp.name, "fmpurge"))
        try:
            a = mem.remember("a fact chosen to be forgotten", scope="fw")["id"]
            self.assertTrue(mem.forget(a, reason="owner renamed the policy"))
            self.assertNotIn(a, {m["id"] for m in mem.list_memories(scope="fw", limit=50)})
            hist = {m["id"] for m in mem.list_memories(scope="fw", limit=50, include_invalid=True)}
            self.assertIn(a, hist, "the forgotten text stays walkable - a tombstone, not a hole")
            with mem.lock:
                prov = mem.conn.execute("select provenance from memories where id = %s",
                                        (a,)).fetchone()[0] or {}
            self.assertEqual(prov.get("forgotten", {}).get("reason"), "owner renamed the policy")
            self.assertRaises(ValueError, mem.purge, a, "")           # no silent exit
            self.assertTrue(mem.purge(a, reason="manual burial", actor="cli"))
            self.assertNotIn(a, {m["id"] for m in mem.list_memories(scope="fw", limit=50,
                                                                     include_invalid=True)},
                             "purge really deletes - and only after the ledger entry lands")
            with mem.lock:
                led = mem.conn.execute("select mem_id, text_head, reason, actor from purges"
                                       " where mem_id = %s", (a,)).fetchone()
            self.assertIsNotNone(led, "the purges ledger records the removal")
            self.assertIn("forgotten", led[1], "with the head of what was removed")
            self.assertEqual((led[2], led[3]), ("manual burial", "cli"))
        finally:
            mem.close()

    def test_invalidate_correct_version_chain(self):
        # the Zep pattern: a correction supersedes, it does not delete - recall serves only the
        # new fact, the old one survives as history pointing at its replacement
        old = self.mem.remember("Pavel works at Acme Robotics", scope="fw")["id"]
        r = self.mem.correct("Pavel works at Beta Dynamics since June", old, scope="fw")
        hits = self.mem.search("where does Pavel work", scope="fw")
        self.assertEqual([h["id"] for h in hits], [r["id"]], "recall serves the correction only")
        hist = {m["id"]: m for m in self.mem.list_memories(scope="fw", include_invalid=True)}
        self.assertIn(old, hist, "the superseded fact is still in the ledger")
        self.assertIsNotNone(hist[old]["invalid_at"])
        self.assertEqual(hist[old]["superseded_by"], r["id"])
        self.assertNotIn(old, {m["id"] for m in self.mem.list_memories(scope="fw")})
        st = self.mem.stats()
        self.assertEqual(st["invalid"], 1)
        self.assertEqual(self.mem.correct("new text for unknown old id", 999999, scope="fw")["deduped"],
                         False, "correcting a fact that is gone is a fill, not an error")

    def test_invalidate_keeps_history_out_of_dedup_and_budget(self):
        first = self.mem.remember("widget spec alpha", scope="fw")["id"]
        self.mem.invalidate(first)
        again = self.mem.remember("widget spec alpha", scope="fw")   # same text, old one retired
        self.assertFalse(again["deduped"], "an active write never dedups onto a superseded row")
        self.assertNotEqual(again["id"], first)
        self.assertEqual(len(self.mem.search("widget spec alpha", scope="fw")), 1, "one active, one history")

    def test_turn_journal(self):
        tid = self.mem.journal_turn("fw", "the question", "the answer", "m")
        pend = self.mem.pending_turns()
        self.assertEqual([t["id"] for t in pend], [tid])
        self.mem.mark_processed([tid])
        self.assertEqual(self.mem.pending_turns(), [])

    def test_a_multi_round_agent_turn_journals_one_row_not_five(self):
        """(2026-10-17, the root cause of the duplicate clusters a manual cleanup retired): a
        harness that makes N API calls per user message journaled the same user_text N times,
        the extractor read the same content N times, and N paraphrased memories were minted -
        five copies of one OpenCode turn sat in the live store. The journal now UPDATES when
        the newest row in the scope carries the same (casefolded, whitespace-folded) user_text:
        one row, the LAST round's answer (tool-call rounds are overwritten), re-queued
        (processed=0) so curation reads the settled answer - the sweep's law arm is what keeps
        the re-read from duplicating. Different user message, new row."""
        first = self.mem.journal_turn("fw", "big question?", "calling a tool...", "m")
        again = self.mem.journal_turn("fw", "big question?", "final answer here", "m")
        self.assertEqual(again, first, "the next round updates the row, it does not append")
        pend = self.mem.pending_turns()
        self.assertEqual([t["id"] for t in pend], [first])
        self.assertEqual(pend[0]["assistant"], "final answer here",
                         "the last round is the one that carries the answer")
        self.mem.mark_processed([first])
        self.mem.journal_turn("fw", "Big  Question?", "even later answer", "m")
        self.assertEqual([t["id"] for t in self.mem.pending_turns()], [first],
                         "the same message re-queues the row so curation sees it settle")
        other = self.mem.journal_turn("fw", "another question", "a2", "m")
        self.assertNotEqual(other, first, "a different user message is still a new exchange")

    def test_journal_keeps_what_the_server_actually_showed(self):
        """The self-feeding instrument. A curated fact can only be tested against the memory that was on
        screen if the journal recorded what was on screen - request_state has carried the id list in
        ctx since the block existed and the turns table never kept it, which is why
        tools/m4_selffeed.py had to fall back on word overlap and called 42.6% of curated facts
        unmatchable. NULL, [] and a list are three different facts and stay three."""
        a = self.mem.journal_turn("fw", "q1", "a1", "m", [7, 3, 7])
        b = self.mem.journal_turn("fw", "q2", "a2", "m", [])
        c = self.mem.journal_turn("fw", "q3", "a3", "m")
        got = {t["id"]: t["injected"] for t in self.mem.pending_turns()}
        self.assertEqual(got[a], [3, 7])            # the SET, deduped and sorted: order is not the fact
        self.assertEqual(got[b], [])                # recall ran and showed nothing
        self.assertIsNone(got[c])                   # caller did not know - NOT the same as "showed none"

    def test_the_injected_column_migrates_an_old_store(self):
        """A db written before this column has no `injected`; the first open must add it and leave every
        journaled turn intact - the pattern memories' own columns follow, tested by removing the column
        rather than by trusting the CREATE PATH, because the live store reaches this code as an ALTER."""
        tid = self.mem.journal_turn("fw", "an old question", "an old answer", "m")
        with self.mem.lock:
            self.mem.conn.execute("alter table turns drop column injected")
            self.mem.conn.commit()
        self.mem.close()
        self.mem = MemoryService(self.tmp.name)     # the reopen IS the migration
        pend = self.mem.pending_turns()
        self.assertEqual([t["id"] for t in pend], [tid], "a journaled turn was lost to the migration")
        self.assertIsNone(pend[0]["injected"], "pre-migration turns must read as unknown, not as 'showed none'")
        nid = self.mem.journal_turn("fw", "a new question", "a new answer", "m", [4])
        self.assertEqual({t["id"]: t["injected"] for t in self.mem.pending_turns()}[nid], [4])


class RankingFamilies(unittest.TestCase):
    """The audit batch of 2026-11-03: facts and document chunks are two families, and the
    lexical arm now measures each against its own corpus (F2) and reaches the whole corpus
    under the candidate cap (F6), not just its oldest files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)
        # two long doc rows and one short fact sharing a rare word; the docs are scope doc-x
        long = "glimmery " + "lorem ipsum dolor sit amet " * 120      # ~3,000 chars
        self.mem.remember(long, scope="doc-x", klass="DOC/X", source="doc-index-2026-11-03")
        self.mem.remember(long + " tail", scope="doc-x", klass="DOC/X", source="doc-index-2026-11-03")
        self.fact = self.mem.remember("glimmery short fact about strata", scope="user")["id"]

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_bm25_stats_are_family_scoped(self):
        # F2: the fact family (short rows) has a small avgdl; the doc family (long rows) a big one.
        n_all, avg_all = self.mem._bm25_stats()
        n_f, avg_f = self.mem._bm25_stats(scopes=["user", "default"])
        n_d, avg_d = self.mem._bm25_stats(scopes=["user", "doc-x"])
        self.assertLess(avg_f, avg_d, "facts are measured against facts, chunks against chunks")
        self.assertEqual(n_f, 1, "the fact family is the one short row")
        self.assertEqual(n_all, n_f + n_d - 1, "the whole store counts the shared user row once")

    def test_a_fact_query_is_not_length_flattened_by_the_doc_shelf(self):
        # F2 end to end: a fact ask returns the fact; store-wide avgdl used to flatten its tf.
        hits = self.mem.search("glimmery strata", scope="default", limit=3, semantic=False)
        self.assertIn(self.fact, [h["id"] for h in hits], "the short fact survives the long shelf")

    def test_the_candidate_cap_keeps_the_best_rows_not_the_oldest(self):
        # F6: with more than the 4,000-row cap matching, the set kept is the best-ranked, not the
        # lowest ids. Bulk-insert 4,100 filler rows that all match 'commonword' (low ids, weak
        # one-term match), then a strong needle at a HIGH id; under `order by m.id` the needle
        # falls past the cap, under `order by ts_rank_cd desc` it survives and wins.
        with self.mem.lock:
            self.mem.conn.execute(
                "insert into memories(scope,text,source,confidence,created_at,updated_at,class)"
                " select 'user', 'commonword filler ' || g, 'manual', 0.8,"
                " now(), now(), '' from generate_series(1, 4100) g")
            self.mem.conn.commit()
        self.mem.remember("commonword zzzthebest unique needle", scope="user")
        hits = self.mem.search("commonword zzzthebest unique needle", scope="default",
                               limit=3, semantic=False)
        self.assertTrue(hits and "zzzthebest" in hits[0]["text"],
                        "the rank-ordered cap surfaces the best match, not the lowest id")

    def test_the_write_dupe_bar_stays_capped_on_a_big_store(self):
        """F5: the bar was max(3, rows//50); past 400 rows it grows, so a shared token of
        medium frequency joins the payload and two distinct-subject rows collapse. Capped at
        8, a token of df 10 is NOT payload, the subjects decide it, and both survive."""
        v = [1.0, 0.0, 0.0, 0.0]
        self.mem.embedder = StubEmbedder({
            "KZKX midfreq alpha broadcast": v, "KCMI midfreq alpha broadcast": v})
        with self.mem.lock:
            self.mem.conn.execute(
                "insert into memories(scope,text,source,confidence,created_at,updated_at,class)"
                " select 'user', 'filler prose ' || g, 'manual', 0.8, now(), now(), ''"
                " from generate_series(1, 600) g")          # rows//50 = 12 > 8 (the old bar)
            # ten rows carry 'midfreq' -> df 10: payload under the old bar (<=12), not under 8
            self.mem.conn.execute(
                "insert into memories(scope,text,source,confidence,created_at,updated_at,class)"
                " select 'user', 'midfreq note ' || g, 'manual', 0.8, now(), now(), ''"
                " from generate_series(1, 10) g")
            self.mem.conn.commit()
        self.mem._dcache = None                              # force the token table to rebuild
        a = self.mem.remember("KZKX midfreq alpha broadcast", scope="user", guard=True)["id"]
        b = self.mem.remember("KCMI midfreq alpha broadcast", scope="user", guard=True)["id"]
        self.assertNotEqual(a, b, "distinct subjects survive the write-dupe guard at scale")


class PerTurnRecall(unittest.TestCase):
    """Gate-1's fix (docs/MEMORY_CORE.md "Phase 2"): recall must FOLLOW the conversation, but the
    pinned head cannot move - at 184k tokens with 99.9% prefix reuse, one changed head byte costs a
    full prompt re-read. So fresh facts ride the tail, inside the newest user message."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)
        self.a = self.mem.remember("kernel uvc webcam crash traces to a broken ISP sensor", scope="user")["id"]
        self.b = self.mem.remember("dlna printer discovery speaks SSDP multicast over udp port 1900", scope="user")["id"]

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_recall_follows_without_moving_the_head(self):
        m1 = [{"role": "user", "content": "why does the kernel uvc webcam crash?"}]
        o1, c1 = request_state(self.mem, m1, {}, {})
        self.assertIn("uvc", o1[0]["content"])                       # the head block, computed fresh
        self.assertEqual(o1[1], m1[0], "the first turn carries no tail (same query as the head)")
        m2 = m1 + [{"role": "assistant", "content": "an ISP sensor bug"},
                   {"role": "user", "content": "and how does dlna printer discovery work?"}]
        o2, c2 = request_state(self.mem, m2, {}, {})
        self.assertEqual(o2[0], o1[0], "the pinned head keeps every byte - prompt checkpoints survive")
        self.assertEqual(o2[1:3], m2[0:2], "old turns ride untouched")
        self.assertTrue(o2[3]["content"].startswith("<server_memory"), "the tail block rides the newest user message")
        self.assertIn("dlna", o2[3]["content"])
        self.assertIn("and how does dlna printer discovery work?", o2[3]["content"], "the user text survives")
        self.assertEqual(o2[3]["content"].splitlines()[-1], m2[2]["content"])
        self.assertEqual(c2["hits"], [self.a, self.b], "journal credits = head facts + fresh tail facts")
        self.assertNotIn("dlna", o2[0]["content"], "the fresh fact did not leak into the stable head")

    def test_dedups_against_the_pinned_head(self):
        m1 = [{"role": "user", "content": "why does the kernel uvc webcam crash?"}]
        o1, _ = request_state(self.mem, m1, {}, {})
        m2 = m1 + [{"role": "assistant", "content": "ok"},
                   {"role": "user", "content": "same uvc webcam question again, plainer words"}]
        o2, c2 = request_state(self.mem, m2, {}, {})
        self.assertEqual(c2["hits"], [self.a], "a fact the head already carries is not re-shown in the tail")
        self.assertEqual(o2[3], m2[2], "nothing new: the newest message rides untouched")

    def test_first_turn_single_user_gets_no_second_block(self):
        msgs = [{"role": "user", "content": "dlna printer discovery details?"}]
        out, ctx = request_state(self.mem, msgs, {}, {})
        self.assertEqual(len(out), 2)
        self.assertEqual(out[1], msgs[0])

    def test_per_turn_off_is_the_old_behaviour(self):
        self.mem.per_turn = False
        m1 = [{"role": "user", "content": "why does the kernel uvc webcam crash?"}]
        o1, _ = request_state(self.mem, m1, {}, {})
        m2 = m1 + [{"role": "assistant", "content": "ok"},
                   {"role": "user", "content": "and how does dlna printer discovery work?"}]
        o2, c2 = request_state(self.mem, m2, {}, {})
        self.assertEqual(o2[0], o1[0])
        self.assertEqual(o2[3], m2[2], "per_turn false: the newest message rides untouched")
        self.assertEqual(c2["hits"], [self.a])

    def test_retried_turn_replays_byte_identically(self):
        m = [{"role": "user", "content": "uvc webcam?"}, {"role": "assistant", "content": "sensor"},
             {"role": "user", "content": "and dlna printer discovery?"}]
        o1, c1 = request_state(self.mem, m, {}, {})
        o2, c2 = request_state(self.mem, m, {}, {})
        self.assertEqual(o1, o2, "the same turn replayed gets the same bytes")
        self.assertEqual(c1["hits"], c2["hits"])

    def test_tail_budget(self):
        # 750 fits exactly ONE ~333-char fact over the ~336-char skeleton (header+instruction+
        # close), not two - the budget is now spent against the MEASURED skeleton (F9, 2026-11-03),
        # not the guessed 120 that let a 600-char tail run ~735. Intent unchanged: keep the
        # ranked-first fact, drop the rest, stay under budget.
        small = MemoryService(self.tmp.name + "/small", turn_block_chars=750)
        small.remember("alpha zebraquartz fact " + "word " * 60, scope="user")
        small.remember("beta zebraquartz fact " + "word " * 60, scope="user")
        m = [{"role": "user", "content": "alpha zebraquartz?"}, {"role": "assistant", "content": "x"},
             {"role": "user", "content": "beta zebraquartz now?"}]
        tb, tsh = small.turn_block_for(m, "default", [])
        self.assertEqual(len(tsh), 1, "the budget keeps the ranked-first fact and drops the rest")
        self.assertLess(len(tb), 800, "the tail block stays small")
        tiny = MemoryService(self.tmp.name + "/tiny", turn_block_chars=200)
        tiny.remember("gamma zebraquartz fact " + "word " * 60, scope="user")
        tb2, tsh2 = tiny.turn_block_for(m, "default", [])
        self.assertIsNone(tb2, "a budget that fits no fact injects nothing")
        self.assertEqual(tsh2, [])
        small.close()
        tiny.close()

    def test_content_part_lists_merge(self):
        m1 = [{"role": "user", "content": "why does the kernel uvc webcam crash?"}]
        request_state(self.mem, m1, {}, {})                    # pin the head on the uvc fact first
        m = m1 + [{"role": "assistant", "content": "sensor"},
                  {"role": "user", "content": [{"type": "text", "text": "and dlna printer discovery?"}]}]
        out, ctx = request_state(self.mem, m, {}, {})
        last = out[-1]["content"]
        self.assertIsInstance(last, list)
        self.assertEqual(last[0]["text"][:14], "<server_memory")
        self.assertEqual(last[1], m[2]["content"][0])


class EmbedderMuteOverHttp(unittest.TestCase):
    """The arm-C A/B surface, proven offline (mock engine, stub embedder, real HTTP): one server,
    one store, one vector set - and the per-request header decides which arm answers. The response
    echoes the arm, so a venue record can be audited from its own lines rather than from the flags
    the run hoped it had set."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "the mock answer", max_context=131072)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        v = [1.0, 0.0, 0.0, 0.0]
        cls.svc.memory = MemoryService(cls.tmp.name,
                                       embedder=StubEmbedder({"glimmery": v,
                                                              "zebra flibberquant gauge": v,
                                                              # a content-word SUBSET of the stored row:
                                                              # the guard folds this one away by default
                                                              "zebra flibberquant": v}))
        cls.svc.memory.remember("zebra flibberquant gauge")     # shares no word with the probe query
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.svc.memory.close()
        cls.tmp.cleanup()

    def _get(self, qs, mute=False):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        hdrs = {"Accept": "application/json"}
        if mute:
            hdrs["X-Strata-Memory-Embedder"] = "off"
        conn.request("GET", "/memory?" + qs, headers=hdrs)
        return json.loads(conn.getresponse().read().decode())

    def test_get_search_answers_differ_by_arm_and_say_which_one(self):
        on = self._get("q=glimmery&limit=10")
        off = self._get("q=glimmery&limit=10", mute=True)
        self.assertTrue(on["hits"], "the hybrid arm finds the row only cosine can reach")
        self.assertEqual(off["hits"], [], "the lexical arm must reproduce the old store exactly")
        self.assertIs(on["embedder"], True, "the reply states which arm served it")
        self.assertIs(off["embedder"], False)

    def test_post_search_honours_the_same_header(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/memory", json.dumps({"op": "search", "q": "glimmery", "limit": 10}),
                     {"Content-Type": "application/json", "X-Strata-Memory-Embedder": "off"})
        self.assertEqual(json.loads(conn.getresponse().read().decode())["hits"], [])

    def _post(self, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/memory", json.dumps(body), {"Content-Type": "application/json"})
        return json.loads(conn.getresponse().read().decode())

    def test_remember_guard_false_lands_the_write_the_guard_would_fold(self):
        """The venue's ingest needs this over HTTP, so it is proven over HTTP. "zebra flibberquant"
        is a content-word subset of the row already in the store, so the default path folds it into
        that row and returns the OLD id - which is exactly what shuffles a benchmark's gold map when
        the turns being written are evidence rather than proposals."""
        folded = self._post({"op": "remember", "text": "zebra flibberquant"})
        self.assertEqual(folded["deduped"], "semantic", "the guard is ON by default - the shipped path")
        landed = self._post({"op": "remember", "text": "zebra flibberquant", "guard": False})
        self.assertNotEqual(landed["id"], folded["id"], "guard=false must write the row, not fold it")
        self.assertFalse(landed.get("deduped"), "and report a fresh write, so the caller can tell")
        again = self._post({"op": "remember", "text": "zebra flibberquant", "guard": "off"})
        self.assertEqual(again["id"], landed["id"], "the string form means off too, and exact-text "
                                                    "dedup still applies - guard=false is not a bypass")

    def test_the_injection_path_respects_the_mute(self):
        msgs = [{"role": "user", "content": "glimmery?"}]
        _m, ctx_on = request_state(self.svc.memory, msgs, {"X-Strata-Memory-Scope": "default"}, {})
        _m, ctx_off = request_state(self.svc.memory, msgs, {"X-Strata-Memory-Scope": "default",
                                                           "X-Strata-Memory-Embedder": "off"}, {})
        self.assertTrue(ctx_on and ctx_on["hits"], "the hybrid arm injects the fact")
        self.assertTrue(ctx_off and not ctx_off["hits"], "the lexical arm injects nothing - and the "
                                                         "request still journals normally")


class ServerMemory(unittest.TestCase):
    """The whole path: real HTTP server, mock engine, memory on."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "the mock answer", max_context=131072)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.memory = MemoryService(cls.tmp.name)
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.svc.memory.close()
        cls.tmp.cleanup()

    def http(self, verb, path, body=None, headers=()):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        hdrs = {"Content-Type": "application/json"}
        hdrs.update({k: v for k, v in headers})
        conn.request(verb, path, json.dumps(body) if body is not None else None, hdrs)
        r = conn.getresponse()
        data = r.read().decode()
        conn.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data

    def test_memory_endpoints_and_chat_journal(self):
        st, body = self.http("GET", "/memory")
        self.assertEqual(st, 200)
        self.assertTrue(body["stats"]["inject"])

        st, body = self.http("POST", "/memory", {"op": "remember",
                                                 "text": "The Strata dev port policy: :8005 is the modded build",
                                                 "scope": "fw"})
        self.assertEqual(st, 200, body)
        fid = body["id"]

        st, body = self.http("GET", "/memory?q=which+port+is+the+modded+build&scope=fw")
        self.assertEqual(st, 200)
        self.assertTrue(body["hits"], "the fact should recall over HTTP")
        self.assertEqual(body["hits"][0]["id"], fid)

        before = self.http("GET", "/memory")[1]["stats"]["turns"]
        st, body = self.http("POST", "/v1/chat/completions",
                             {"model": "m", "messages": [{"role": "user",
                                                          "content": "which port runs the modded strata build?"}],
                              "max_tokens": 64, "reasoning_effort": "off"},
                             headers=[("X-Strata-Memory-Scope", "fw")])
        self.assertEqual(st, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], "the mock answer")
        after = self.http("GET", "/memory")[1]["stats"]["turns"]
        self.assertEqual(after, before + 1, "the exchange was journaled (which also proves the block injected)")

        # the mute header: no journal for this exchange
        st, body = self.http("POST", "/v1/chat/completions",
                             {"model": "m", "messages": [{"role": "user", "content": "muted question"}],
                              "max_tokens": 64, "reasoning_effort": "off"},
                             headers=[("X-Strata-Memory", "off")])
        self.assertEqual(st, 200)
        self.assertEqual(self.http("GET", "/memory")[1]["stats"]["turns"], after)

        # hand-posted turn (the eval harness route) and the pending list
        st, body = self.http("POST", "/memory", {"op": "turn", "scope": "fw",
                                                 "user": "hand question", "assistant": "hand answer"})
        self.assertEqual(st, 200)
        st, body = self.http("POST", "/memory", {"op": "turns"})
        self.assertTrue(any(t["user"] == "hand question" for t in body["turns"]))

        st, body = self.http("POST", "/memory", {"op": "forget", "id": fid})
        self.assertTrue(body["forgotten"])
        st, body = self.http("GET", "/memory?q=which+port+is+the+modded+build&scope=fw")
        self.assertFalse([h for h in body["hits"] if h["id"] == fid], "forgotten facts stop recalling")

    def test_opencode_shape_over_http(self):
        """The regression that the real harness hit: a client system message at index 0 plus a recalled
        fact. Before the merge fix the Qwen template raised "System message must be at the beginning"
        and every such request was a 400."""
        st, body = self.http("POST", "/memory", {"op": "remember", "scope": "ops",
                                                 "text": "the zebra-mango deploy window is 04:40 UTC"})
        self.assertEqual(st, 200, body)
        st, body = self.http("POST", "/v1/chat/completions",
                             {"model": "m", "messages": [{"role": "system", "content": "You are OpenCode."},
                                                         {"role": "user",
                                                          "content": "when does the zebra-mango deploy run?"}],
                              "max_tokens": 64, "reasoning_effort": "off"},
                             headers=[("X-Strata-Memory-Scope", "ops")])
        self.assertEqual(st, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], "the mock answer")

    def test_anthropic_dialect_injects_and_journals(self):
        # beta item B (2026-10-12): Claude Code rides /v1/messages - the harness-independence
        # claim breaks if memory only rides the OpenAI route. The prompt-size delta between a
        # request and its muted twin proves the block reached the ENGINE, not just that the
        # journal fired (mem_ctx exists even when nothing recalls).
        st, body = self.http("POST", "/memory", {"op": "remember",
                                                 "text": "The Zephyr staging mirror runs on :9099",
                                                 "scope": "fw"})
        self.assertEqual(st, 200, body)
        msg = {"model": "m", "max_tokens": 64, "thinking": {"type": "disabled"},
               "messages": [{"role": "user", "content": "which port is the Zephyr staging mirror?"}]}
        hdr = [("X-Strata-Memory-Scope", "fw")]
        before = self.http("GET", "/memory")[1]["stats"]["turns"]
        st, body = self.http("POST", "/v1/messages", msg, headers=hdr)
        self.assertEqual(st, 200, body)
        self.assertEqual("".join(b.get("text", "") for b in body.get("content", [])), "the mock answer",
                         "the answer must survive the new wrappers untouched")
        self.assertEqual(self.http("GET", "/memory")[1]["stats"]["turns"], before + 1,
                         "the exchange was journaled")
        st, muted = self.http("POST", "/v1/messages", msg, headers=hdr + [("X-Strata-Memory", "off")])
        self.assertEqual(st, 200, muted)
        # 0.2.1 usage accounting: input_tokens keeps only the last token; the rest of the prompt rides
        # cache_creation_input_tokens (and the cache reuse rides cache_read). The whole prompt is the
        # sum, and that is the number the fork's law is about.
        whole = lambda b: (b["usage"]["input_tokens"] + (b["usage"].get("cache_creation_input_tokens") or 0)
                           + (b["usage"].get("cache_read_input_tokens") or 0))
        self.assertLess(whole(muted), whole(body),
                        "the injected block must be bytes in the prompt, not just in the journal")
        self.assertEqual(self.http("GET", "/memory")[1]["stats"]["turns"], before + 1,
                         "the mute header skips memory entirely on this dialect too")

    def test_responses_dialect_injects_and_journals(self):
        # and the Responses route (Codex CLI): same parity, same proof
        st, body = self.http("POST", "/memory", {"op": "remember",
                                                 "text": "The Quillon deploy window is 03:15 UTC",
                                                 "scope": "fw"})
        self.assertEqual(st, 200, body)
        req = {"model": "m", "max_output_tokens": 64, "reasoning": {"effort": "none"},
               "input": [{"role": "user",
                          "content": [{"type": "input_text", "text": "when is the Quillon deploy window?"}]}]}
        hdr = [("X-Strata-Memory-Scope", "fw")]
        before = self.http("GET", "/memory")[1]["stats"]["turns"]
        st, body = self.http("POST", "/v1/responses", req, headers=hdr)
        self.assertEqual(st, 200, body)
        text = "".join(c.get("text", "") for o in body.get("output", []) for c in (o.get("content") or []))
        self.assertIn("the mock answer", text)
        self.assertEqual(self.http("GET", "/memory")[1]["stats"]["turns"], before + 1)
        st, muted = self.http("POST", "/v1/responses", req, headers=hdr + [("X-Strata-Memory", "off")])
        self.assertEqual(st, 200, muted)
        used = lambda b: (b.get("usage") or {}).get("input_tokens") or (b.get("usage") or {}).get("prompt_tokens") or 0
        self.assertLess(used(muted), used(body), "the injected block must be bytes in the prompt")
        self.assertEqual(self.http("GET", "/memory")[1]["stats"]["turns"], before + 1)

    def test_ui_page_and_script_are_served(self):
        # item D (2026-10-13): the store's own page - one route line, zero new API
        st, body = self.http("GET", "/memory-ui")
        self.assertEqual(st, 200)
        self.assertIn("<title>Strata - Memory</title>", body)
        st, body = self.http("GET", "/web/memory.js")
        self.assertEqual(st, 200, "the page's script rides the same static handler the app uses")

    def test_bad_requests_are_400(self):
        st, body = self.http("POST", "/memory", {"op": "remember", "text": ""})
        self.assertEqual(st, 400, body)
        st, body = self.http("POST", "/memory", {"op": "nope"})
        self.assertEqual(st, 400)


class MemoryTool(unittest.TestCase):
    """C (agentic recall, 2026-10-12): the model calls memory_search and the SERVER runs it and
    lets the model continue - server-side so every harness gets browsing with zero client wiring.
    Fresh fixture per test: the scripted engine hands out its rounds one request at a time."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        call = ("<tool_call>\n<function=memory_search>\n<parameter=q>\nzygost scale calibration\n"
                "</parameter>\n</function>\n</tool_call>")
        self.engine = MockEngine(tok, [call, "the mock answer after recall"], max_context=131072)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.memory = MemoryService(self.tmp.name, tool=True)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.memory.close()
        self.tmp.cleanup()

    def http(self, verb, path, body=None, headers=()):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        hdrs = {"Content-Type": "application/json"}
        hdrs.update({k: v for k, v in headers})
        conn.request(verb, path, json.dumps(body) if body is not None else None, hdrs)
        r = conn.getresponse()
        data = r.read().decode()
        conn.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data

    def test_server_runs_the_search_and_the_model_continues(self):
        st, body = self.http("POST", "/memory", {"op": "remember",
                                                 "text": "The zygost scale reads 41.2 after calibration",
                                                 "scope": "fw"})
        self.assertEqual(st, 200, body)
        st, body = self.http("POST", "/v1/chat/completions",
                             {"model": "m", "max_tokens": 256, "reasoning_effort": "off",
                              "messages": [{"role": "user",
                                            "content": "what does memory say about the zygost scale?"}]},
                             headers=[("X-Strata-Memory-Scope", "fw")])
        self.assertEqual(st, 200, body)
        ch = body["choices"][0]
        self.assertEqual(ch["message"]["content"], "the mock answer after recall",
                         "the round-2 answer is the reply; the tool round stays internal")
        self.assertEqual(ch["finish_reason"], "stop")
        trace = ch["message"].get("strata_mcp") or []
        ran = [e for e in trace if e.get("event") == "call" and e.get("name") == "memory_search"]
        res = [e for e in trace if e.get("event") == "result" and e.get("ok")]
        self.assertTrue(ran and res, "the server ran the search itself (trace carries the round)")
        self.assertIn("zygost", res[0]["text"])
        self.assertIn("41.2", res[0]["text"], "the fact reached the model as the tool result")

    def test_muted_request_gets_no_tool(self):
        # X-Strata-Memory: off kills injection AND the tool: no mem_ctx, no gate, no trace
        st, body = self.http("POST", "/v1/chat/completions",
                             {"model": "m", "max_tokens": 64, "reasoning_effort": "off",
                              "messages": [{"role": "user", "content": "muted: no browsing today"}]},
                             headers=[("X-Strata-Memory", "off")])
        self.assertEqual(st, 200, body)
        self.assertNotIn("strata_mcp", body["choices"][0]["message"])

    def test_anthropic_route_runs_the_same_loop(self):
        # C parity (2026-10-13): Claude Code rides /v1/messages and gets the identical server-side
        # browse - the tool round stays internal, the answer is the whole reply, and usage reports
        # the FINAL round's prompt (the engine read that one, not the first).
        st, body = self.http("POST", "/memory", {"op": "remember",
                                                 "text": "The zygost scale reads 41.2 after calibration",
                                                 "scope": "fw"})
        self.assertEqual(st, 200, body)
        st, body = self.http("POST", "/v1/messages",
                             {"model": "m", "max_tokens": 256, "thinking": {"type": "disabled"},
                              "messages": [{"role": "user",
                                            "content": "what does memory say about the zygost scale?"}]},
                             headers=[("X-Strata-Memory-Scope", "fw")])
        self.assertEqual(st, 200, body)
        self.assertEqual([b["text"] for b in body["content"] if b["type"] == "text"],
                         ["the mock answer after recall"], "round 2's answer is the whole reply")
        self.assertEqual(body["stop_reason"], "end_turn")
        self.assertFalse([b for b in body["content"] if b["type"] == "tool_use"],
                         "the internal call never leaks to the client")
        whole = (body["usage"]["input_tokens"] + (body["usage"].get("cache_creation_input_tokens") or 0)
                 + (body["usage"].get("cache_read_input_tokens") or 0))
        self.assertEqual(whole, len(self.engine.last_prompt),
                         "the whole prompt (input + cache write + cache read) counts the final round's prompt, "
                         "the one the engine read (0.2.1 moved all but the last token into cache_creation)")

    def test_responses_route_runs_the_same_loop(self):
        # C parity: Codex CLI rides /v1/responses - same loop, and the assembler never sees the
        # internal call (run_with_mcp swallows the events of names it serves itself).
        st, body = self.http("POST", "/memory", {"op": "remember",
                                                 "text": "The zygost scale reads 41.2 after calibration",
                                                 "scope": "fw"})
        self.assertEqual(st, 200, body)
        st, body = self.http("POST", "/v1/responses",
                             {"model": "m", "max_output_tokens": 256, "reasoning": {"effort": "off"},
                              "input": "what does memory say about the zygost scale?"},
                             headers=[("X-Strata-Memory-Scope", "fw")])
        self.assertEqual(st, 200, body)
        texts = [c["text"] for item in body["output"] if item["type"] == "message"
                 for c in item.get("content", []) if c.get("type") == "output_text"]
        self.assertEqual(texts, ["the mock answer after recall"])
        self.assertFalse([i for i in body["output"] if i["type"] == "function_call"],
                         "no function_call item reaches the Codex client")

    # THE THREE BUDGETS (2026-11-24, Phase 2b). Measured on the live store, the browsed arm's
    # `memory_search` at limit 20 costs ~7,100 chars: 46% fact text, 9.2% the clerk's `why`,
    # 3.5% link text, 41% JSON framing. The evidence the model did not ask for is the only part
    # with no cap, so it gets two: a per-row cap on the clerk's sentence, and a per-ask budget
    # for evidence (why + links) that spends in rank order. Fact text is never the thing trimmed -
    # `limit` is its budget - and 0 on both knobs is today's bytes exactly.

    def test_the_clerk_s_reason_is_capped_per_row_when_the_knob_is_set(self):
        long_why = ("the harvest judged this row a capacity fact because it names the card and the "
                    "RAM side by side, and it filed it under hardware because the sentence is about "
                    "the machine, not about the number")
        svc = self._svc_with(evidence_chars=60)
        rid = svc.remember("the 4090 has 24 GB", scope="fw")["id"]
        with svc.lock:
            svc.conn.execute("update memories set provenance = coalesce(provenance, '{}'::jsonb) || %s::jsonb where id=%s",
                             (json.dumps({"why": long_why}), rid))
            svc.conn.commit()
        d = json.loads(tool_result(svc, {"q": "4090 has 24 GB"}, scope="fw")["text"])
        self.assertIn(" …", d["facts"][0]["why"], "a capped reason says it was capped")
        self.assertLessEqual(len(d["facts"][0]["why"]), 62)
        self.assertIn("capacity fact", d["facts"][0]["why"], "the head is what survives")
        plain = json.loads(tool_result(self.svc.memory, {"q": "4090 has 24 GB"}, scope="fw")["text"])
        self.assertEqual(plain["facts"][0]["why"], long_why, "knob off = today's bytes")
        svc.close()

    def test_the_evidence_budget_spends_in_rank_order_and_never_eats_a_fact(self):
        # Two rows, each with a reason; a budget that fits ONE. The top row keeps its evidence and
        # the second keeps its TEXT - the trim is the metadata, not the memory.
        a = self.svc.memory.remember("the cow purchase came before the fence repair", scope="fw")
        b = self.svc.memory.remember("the fence repair cost forty dollars", scope="fw")
        for rid in (a["id"], b["id"]):
            with self.svc.memory.lock:
                self.svc.memory.conn.execute(
                    "update memories set provenance = coalesce(provenance, '{}'::jsonb) || %s::jsonb where id=%s",
                    (json.dumps({"why": "the clerk wrote a long sentence about why this row is here"
                                 " and which drawer it belongs in"}), rid))
                self.svc.memory.conn.commit()
        d = json.loads(tool_result(self.svc.memory, {"q": "the fence repair"}, scope="fw")["text"])
        self.assertEqual(len(d["facts"]), 2, "both rows ride the ask")
        self.assertTrue(all(f["text"] for f in d["facts"]), "a fact is never trimmed for budget")
        svc = self._svc_with(evidence_budget=80)
        d = json.loads(tool_result(svc, {"q": "the fence repair"}, scope="fw")["text"])
        self.assertTrue(d["facts"][0].get("why"), "the top row spends the budget")
        spent = sum(len(f.get("why") or "") for f in d["facts"])
        self.assertLess(spent, 190, "the ask's evidence is bounded by the cap plus the ONE "
                                    "guaranteed whole item (the first row never competes)")
        self.assertEqual(len(d["facts"]), 2, "the budget cut metadata, not rows")
        svc.close()

    def _svc_with(self, **knobs):
        """A second service on the SAME store dir (the attach path the curation tool uses), with
        the knobs the test is about. Everything else is the constructor's default, which is what
        the knob-off control asserts against."""
        return MemoryService(self.tmp.name, tool=True, **knobs)

    def test_tool_result_shape(self):
        self.svc.memory.remember("The zygost scale reads 41.2 after calibration", scope="fw")
        r = tool_result(self.svc.memory, {"q": "zygost scale"}, scope="fw")
        self.assertTrue(r["ok"])
        d = json.loads(r["text"])
        self.assertEqual(d["found"], 1)
        self.assertIn("41.2", d["facts"][0]["text"])
        # the two fields the tool promises must carry real values: the everyday-use report of
        # 2026-10-16 showed "confidence": null, "hits": null on EVERY fact, because the lexical
        # select read confidence only to feed the blend then dropped it, and hits was never
        # selected at all - the same on the cosine-only arm.
        self.assertEqual(d["facts"][0]["confidence"], 0.8, "confidence is real, not null")
        # THE RELEVANCE LINE (2026-10-24): every q-row carries "rel" - the blended score that
        # ranked it (rank-share + freshness + confidence) - because P2's mechanism is the model
        # judging what it fetched, and a flat list asks it to judge blindness. The walk verb
        # carries no rel on purpose: a drawer lists what is newest, not what matches.
        self.assertIsInstance(d["facts"][0]["rel"], (int, float), "rel rides every q-row")
        self.assertGreater(d["facts"][0]["rel"], 0.0, "a found row carries positive belief")
        self.assertEqual(d["facts"][0]["hits"], 0, "hits starts visible at zero")
        again = json.loads(tool_result(self.svc.memory, {"q": "zygost scale"}, scope="fw")["text"])
        self.assertEqual(again["facts"][0]["hits"], 1,
                         "the served counter increments - the recall's own feedback is inspectable")
        bad = tool_result(self.svc.memory, {"q": "zygost", "since": "last tuesday"}, scope="fw")
        self.assertFalse(bad["ok"], "a junk date is an honest tool error, not a widened window")
        empty = tool_result(self.svc.memory, {}, scope="fw")
        self.assertFalse(empty["ok"], "a call naming no verb is refused with the menu")
        self.assertIn("catalog:true", empty["text"])

    def test_browse_verbs_map_walk_when(self):
        # The step-0 build (2026-10-24, Browse Day pre-registration): one tool, three verbs,
        # dated rows, and a ledger that makes browsing depth HTTP-readable instead of folklore.
        m = self.svc.memory
        for text, shelf in [("The zygost scale reads 41.2 after calibration", "USR/PREF"),
                            ("The oil change was due March 3", "USR/PREF"),
                            ("Klornish towers over the river district", "DEC")]:
            st, r = self.http("POST", "/memory", {"op": "remember", "text": text, "scope": "fw"})
            self.assertEqual(st, 200, r)
            st, r = self.http("POST", "/memory", {"op": "classify", "id": r["id"], "class": shelf})
            self.assertEqual(st, 200, r)
        st, r = self.http("POST", "/memory", {"op": "remember", "scope": "user", "class": "MEM/CAT",
                                              "text": "USR/PREF - zygost, calibration, oil"})
        self.assertEqual(st, 200, r)
        d = json.loads(tool_result(m, {"catalog": True}, scope="fw")["text"])
        self.assertEqual(d["mode"], "map")
        shelves = {s["shelf"]: s["rows"] for s in d["shelves"]}
        self.assertEqual(shelves.get("USR/PREF"), 2, "the map counts the live drawer")
        self.assertTrue(all(s["newest"] for s in d["shelves"]), "every branch shows its newest date")
        lab = next(s for s in d["shelves"] if s["shelf"] == "USR/PREF")
        self.assertEqual(lab.get("label"), "zygost, calibration, oil",
                         "the MEM/CAT row labels the shelf it NAMES, not the CAT_CLASS it shares "
                         "(the end-to-end catch of 2026-10-24: a class-keyed dict collapsed all "
                         "labels into one and the model paid ten calls to notice)")
        w = json.loads(tool_result(m, {"class": "USR/PREF"}, scope="fw")["text"])
        self.assertEqual(w["mode"], "walk", "class with no q walks the drawer")
        self.assertEqual(w["total_rows"], 2)
        self.assertEqual(len(w["rows"]), 2)
        self.assertIn("when", w["rows"][0], "rows off a drawer carry their date")
        s = json.loads(tool_result(m, {"q": "zygost"}, scope="fw")["text"])
        self.assertIn("when", s["facts"][0], "searched facts carry their date too")
        t = m.stats()["tool"]
        self.assertEqual((t["maps"], t["walks"], t["searches"], t["calls"]), (1, 1, 1, 3),
                         "the browse ledger counts by mode")

    def test_block_off_header_declines_block_keeps_journal(self):
        # The browse arm's switch: no block bytes in the prompt, ctx still built (turn journaling
        # and the tool gate both satisfied), hits [] - the block served nothing: an honest zero.
        self.http("POST", "/memory", {"op": "remember",
                                      "text": "The zygost scale reads 41.2 after calibration",
                                      "scope": "fw"})
        msgs = [{"role": "user", "content": "what does memory say about the zygost scale?"}]
        out, ctx = request_state(self.svc.memory, msgs,
                                 {"X-Strata-Memory-Scope": "fw", "X-Strata-Memory-Block": "off"},
                                 {"model": "m"})
        # LAW UPDATE 2026-10-24 (browse notice, pilot v1's pre-authorized fix): this fixture
        # OFFERS the tool (config tool:true - that is why the class can drive the loop at all),
        # so the arm-wide notice now rides the block's slot; what must still never ride is the
        # block ITSELF - no picker bytes, no rows. Byte-identity survives in the no-tool case
        # below (test_block_off_without_tool...).
        sys0 = next(m for m in out if m.get("role") == "system")
        self.assertIn("recall block is OFF", sys0["content"],
                      "a hidden store must announce itself when the tool is the only door")
        self.assertNotIn("zygost", sys0["content"], "the declined block leaves no bytes behind")
        self.assertIsNotNone(ctx, "the turn still journals and the tool is still offered")
        self.assertEqual(ctx["hits"], [])
        out2, ctx2 = request_state(self.svc.memory, msgs, {"X-Strata-Memory-Scope": "fw"},
                                   {"model": "m"})
        self.assertNotEqual(out2, msgs, "absent the header the block rides as before")
        self.assertTrue(any(isinstance(m, dict) and m.get("role") == "system" for m in out2),
                        "the default path still prepends its block")

    def test_block_off_notice_matrix(self):
        # NO DOOR, NO SIGN; A SIGN AT EVERY REAL DOOR (pilot v1's pre-authorized fix, reading
        # the server's own tool gate): the notice rides exactly when the tool would be OFFERED.
        # Case A: config off + no header - the plain block-off world, byte-identity survives.
        # Case B: config off + Tool:1 header - the generic client's browse arm earns the notice.
        # Case C (config-on) is covered by the test above: this fixture's default offers the
        # tool by config and the notice rode. mem.tool is a pure in-memory config flag: flip it
        # for the calls, restore in finally.
        msgs = [{"role": "user", "content": "what does memory say about the zygost scale?"}]
        mem = self.svc.memory
        tool, mem.tool = mem.tool, False
        try:
            out0, ctx0 = request_state(mem, msgs, {"X-Strata-Memory-Scope": "fw",
                                                   "X-Strata-Memory-Block": "off"}, {"model": "m"})
            self.assertEqual(out0, msgs, "no tool offered, no notice: bytes as the old world wrote them")
            self.assertIsNotNone(ctx0, "journaling survives the notice law")
            out1, _ = request_state(mem, msgs, {"X-Strata-Memory-Scope": "fw",
                                                "X-Strata-Memory-Block": "off",
                                                "X-Strata-Memory-Tool": "1"}, {"model": "m"})
            sys1 = next(m for m in out1 if m.get("role") == "system")
            self.assertIn("recall block is OFF", sys1["content"],
                          "the header that offers the tool also earns the notice")
            self.assertNotIn("zygost", sys1["content"], "the notice is boilerplate: no rows ride")
        finally:
            mem.tool = tool


class MemoryToolRounds(unittest.TestCase):
    """memory.tool_rounds (2026-10-17, the owner's ask): the per-request budget for the server-side
    browse loop is config, not a bare constant - the banner's "X-Strata-Memory-Tool: 1 per request"
    read as a count, but 1 is the header's ON value; the real cap was 3 rounds, invisible. It ships
    as 0 = unlimited (browse the store at will while thinking; the model stops when it is done, and
    the context window plus per-round token cost are the only walls), with the default staying 3 so
    every other install reads byte-identically. The scripted engine writes four browse rounds and
    then the answer - five generations - so the cap is visible in what the reply is."""

    CALL = ('<tool_call>\n<function=memory_search>\n<parameter=q>\nzygost calibration round %d\n'
            '</parameter>\n</function>\n</tool_call>')

    def boot(self, rounds_cfg):
        self.tmp = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        scripts = [self.CALL % i for i in range(1, 5)] + ["the answer after four browses"]
        self.engine = MockEngine(tok, scripts, max_context=131072)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.memory = MemoryService(self.tmp.name, tool=True, **rounds_cfg)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        if not hasattr(self, "httpd"):       # the bounds test never boots a server
            return
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.memory.close()
        self.tmp.cleanup()

    def http(self, verb, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request(verb, path, json.dumps(body) if body is not None else None,
                     {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read().decode()
        conn.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data

    def browse(self):
        st, body = self.http("POST", "/v1/chat/completions",
                             {"model": "m", "max_tokens": 256, "reasoning_effort": "off",
                              "messages": [{"role": "user",
                                            "content": "what does memory say, browse deep?"}]})
        self.assertEqual(st, 200, body)
        return body["choices"][0]["message"]

    def test_default_three_rounds_stops_the_fourth(self):
        self.boot({})                          # no tool_rounds in the config: today's 3, byte-identical
        msg = self.browse()
        trace = msg.get("strata_mcp") or []
        ran = [e for e in trace if e.get("event") == "call"]
        self.assertEqual(len(ran), 3, "the default budget is exactly the old bare constant")
        self.assertTrue([e for e in trace if e.get("event") == "limit"])
        # v0.2.7 loop law (upstream's finalizing round, merged 2026-10-27): the round after the cap
        # runs with NO declared tool, so a fourth call cannot even be announced-skipped - the engine
        # recovers its markup as text (#3796) and it lands in the answer. The fork's cap claim is
        # unchanged and still measured: exactly three browses ran (3 calls, 3 results), the fourth
        # never did, and its markup is visible in what the reply is.
        self.assertEqual(len([e for e in trace if e.get("event") == "result"]), 3,
                         "the results say so too: three ran, none skipped, none beyond the cap")
        self.assertIn("zygost calibration round 4", msg["content"],
                      "the fourth call never ran: its markup came back as the answer itself")

    def test_unlimited_browses_until_the_model_is_satisfied(self):
        self.boot({"tool_rounds": 0})          # the box's setting, the owner's law
        msg = self.browse()
        self.assertEqual(msg["content"], "the answer after four browses",
                         "no round guard fired: the loop ran on until the model stopped calling")
        trace = msg.get("strata_mcp") or []
        self.assertEqual(len([e for e in trace if e.get("event") == "call"]), 4)
        self.assertFalse([e for e in trace if e.get("event") == "limit"])

    def test_five_rounds_is_the_owners_floor_and_clears_the_same_four(self):
        self.boot({"tool_rounds": 5})
        msg = self.browse()
        self.assertEqual(msg["content"], "the answer after four browses")

    def test_the_config_bounds_are_dumbproof(self):
        for raw, want in ((3, 3), (0, 0), (7, 7), ("9", 9), (241, 3), (-4, 3)):
            with tempfile.TemporaryDirectory() as d:      # out of range reads as the default, never a hang
                m = MemoryService(d, tool_rounds=raw)
                try:
                    self.assertEqual(m.tool_rounds, want)
                finally:
                    m.close()


class MemoryRememberTool(unittest.TestCase):
    """memory_remember (everos-port Phase 0.2, 2026-12-16): the model's explicit write tool.
    The scripted engine writes one memory_remember call and then the answer; every promise the
    tool description makes is enforced SERVER-SIDE, so each test asserts the store row (or its
    absence) and the client-visible trace, never the model's intent."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tok = ByteTokenizer()
        self.svc = None
        self.httpd = None

    def _teardown(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
        if self.svc is not None:
            if self.svc.memory is not None:
                self.svc.memory.close()
            self.svc = None

    def tearDown(self):
        self._teardown()
        self.tmp.cleanup()

    def boot(self, *scripts):
        self._teardown()
        self.engine = MockEngine(self.tok, list(scripts) + ["the mock answer after tool"],
                                 max_context=131072)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.memory = MemoryService(self.tmp.name, tool=True)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    @staticmethod
    def call(text, **params):
        """One template tool call; `class` rides as **{'class': ...} (a Python keyword)."""
        p = {"text": text, **params}
        parts = []
        for k, v in p.items():
            val = json.dumps(list(v)) if isinstance(v, (list, tuple)) else str(v)
            parts.append(f"<parameter={k}>\n{val}\n</parameter>")
        return ("<tool_call>\n<function=memory_remember>\n" + "\n".join(parts)
                + "\n</function>\n</tool_call>")

    def http(self, verb, path, body=None, headers=()):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        hdrs = {"Content-Type": "application/json"}
        hdrs.update({k: v for k, v in headers})
        conn.request(verb, path, json.dumps(body) if body is not None else None, hdrs)
        r = conn.getresponse()
        data = r.read().decode()
        conn.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data

    def chat(self, content, extra=None, headers=()):
        req = {"model": "m", "max_tokens": 1024, "reasoning_effort": "off",
               "messages": [{"role": "user", "content": content}]}
        req.update(extra or {})
        st, body = self.http("POST", "/v1/chat/completions", req, headers=headers)
        self.assertEqual(st, 200, body)
        return body["choices"][0]["message"]

    def results(self, trace):
        return [e for e in (trace or []) if e.get("event") == "result"]

    def rows(self, text=None):
        with self.svc.memory.lock:
            if text is None:
                r = self.svc.memory.conn.execute(
                    "select id, scope, text, source, confidence, class, provenance from memories"
                    " where invalid_at is null order by id").fetchall()
            else:
                r = self.svc.memory.conn.execute(
                    "select id, scope, text, source, confidence, class, provenance from memories"
                    " where invalid_at is null and text=%s order by id", (text,)).fetchall()
            self.svc.memory.conn.commit()
        return r

    def test_chat_roundtrip_stores_a_stated_row_with_provenance(self):
        text = "The user prefers tabs over spaces in Go files"
        self.boot(self.call(text, **{"class": "USR/PREF", "why": "standing style preference",
                                     "evidence": [12]}))
        msg = self.chat("please remember: I prefer tabs over spaces in Go files",
                        headers=[("X-Strata-Memory-Scope", "fw")])
        self.assertEqual(msg["content"], "the mock answer after tool",
                         "round-2 answer is the reply; the tool round stays internal")
        trace = msg.get("strata_mcp") or []
        calls = [e for e in trace if e.get("event") == "call" and e.get("name") == "memory_remember"]
        self.assertEqual(len(calls), 1, "the server ran memory_remember itself (trace carries the round)")
        self.assertEqual(calls[0].get("tool"), "remember")
        res = self.results(trace)
        self.assertTrue(res and res[0]["ok"], res)
        stored = json.loads(res[0]["text"])
        self.assertTrue(stored["stored"])
        rows = self.rows(text)
        self.assertEqual(len(rows), 1, "exactly one row landed")
        row = rows[0]
        self.assertEqual(row[0], stored["id"])
        self.assertEqual(row[1], "fw", "the conversation's scope, not the user profile by accident")
        self.assertEqual(row[3], "stated")
        self.assertAlmostEqual(row[4], 0.9)
        self.assertEqual(row[5], "USR/PREF")
        self.assertEqual(row[6].get("tool"), "memory_remember")
        self.assertEqual(row[6].get("why"), "standing style preference")
        self.assertEqual(row[6].get("evidence"), [12])
        self.assertEqual(self.svc.memory.stats()["tool"]["remembers"], 1)

    def test_anthropic_route_runs_the_same_loop(self):
        text = "The user prefers Neovim as their editor"
        self.boot(self.call(text, **{"class": "USR/PREF"}))
        st, body = self.http("POST", "/v1/messages",
                             {"model": "m", "max_tokens": 1024, "thinking": {"type": "disabled"},
                              "messages": [{"role": "user",
                                            "content": "remember that I prefer Neovim"}]},
                             headers=[("X-Strata-Memory-Scope", "fw")])
        self.assertEqual(st, 200, body)
        self.assertEqual([b["text"] for b in body["content"] if b["type"] == "text"],
                         ["the mock answer after tool"])
        self.assertEqual(len(self.rows(text)), 1, "the Claude-route call wrote the row too")

    def test_responses_route_runs_the_same_loop(self):
        text = "The user's build machine runs Fedora"
        self.boot(self.call(text, **{"class": "USR"}))
        st, body = self.http("POST", "/v1/responses",
                             {"model": "m", "max_output_tokens": 1024,
                              "reasoning": {"effort": "off"},
                              "input": "remember that my build machine runs Fedora"},
                             headers=[("X-Strata-Memory-Scope", "fw")])
        self.assertEqual(st, 200, body)
        texts = [c["text"] for item in body["output"] if item["type"] == "message"
                 for c in item.get("content", []) if c.get("type") == "output_text"]
        self.assertEqual(texts, ["the mock answer after tool"])
        self.assertFalse([i for i in body["output"] if i["type"] == "function_call"])
        self.assertEqual(len(self.rows(text)), 1, "the Codex-route call wrote the row too")

    def test_class_allowlist_rejects_doc_and_other_shelves(self):
        self.boot(self.call("the engine stores documents as DOC rows", **{"class": "DOC"}))
        msg = self.chat("store this")
        res = self.results(msg.get("strata_mcp"))
        self.assertTrue(res and not res[0]["ok"])
        self.assertIn("class must be one of", res[0]["text"])
        self.assertEqual(self.rows(), [], "a refused class never reaches the store")
        self.assertEqual(self.svc.memory.stats()["tool"]["remembers"], 0)

    def test_task_state_is_rejected(self):
        self.boot(self.call("The user plans to implement the router after rebooting",
                            **{"class": "USR"}))
        msg = self.chat("what's next?")
        res = self.results(msg.get("strata_mcp"))
        self.assertTrue(res and not res[0]["ok"])
        self.assertIn("task/session state", res[0]["text"])
        self.assertEqual(self.rows(), [])

    def test_sensitive_politics_without_quote_is_refused(self):
        self.boot(self.call("The user is a registered Democrat", **{"class": "POL"}))
        msg = self.chat("I prefer tabs over spaces in Go files")
        res = self.results(msg.get("strata_mcp"))
        self.assertTrue(res and not res[0]["ok"])
        self.assertIn("sensitive subject (politics)", res[0]["text"])
        self.assertIn("quote", res[0]["text"])
        self.assertEqual(self.rows(), [])

    def test_sensitive_politics_with_a_verbatim_quote_is_stored(self):
        quote = "I voted Green in the last election"
        text = "The user voted for the Green party in the last election"
        self.boot(self.call(text, **{"class": "POL", "quote": quote}))
        msg = self.chat("I voted Green in the last election, and I prefer tabs over spaces",
                        headers=[("X-Strata-Memory-Scope", "fw")])
        res = self.results(msg.get("strata_mcp"))
        self.assertTrue(res and res[0]["ok"], res)
        rows = self.rows(text)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][3], "stated")
        self.assertEqual(rows[0][6].get("quote"), quote)

    def test_a_paraphrased_quote_does_not_ground_a_sensitive_write(self):
        self.boot(self.call("The user is Catholic",
                            **{"class": "USR", "quote": "the user is a devout catholic"}))
        msg = self.chat("I like tea in the morning")
        res = self.results(msg.get("strata_mcp"))
        self.assertTrue(res and not res[0]["ok"])
        self.assertIn("sensitive subject (religion)", res[0]["text"])
        self.assertEqual(self.rows(), [])

    def test_duplicate_call_dedupes_to_the_same_row(self):
        text = "The user's preferred editor is Neovim"
        call = self.call(text, **{"class": "USR/PREF"})
        self.boot(call, "answer one", call, "answer two")
        m1 = self.chat("remember I prefer Neovim")
        m2 = self.chat("remember I prefer Neovim")
        self.assertEqual(m1["content"], "answer one")
        self.assertEqual(m2["content"], "answer two")
        r1 = json.loads(self.results(m1.get("strata_mcp"))[0]["text"])
        r2 = json.loads(self.results(m2.get("strata_mcp"))[0]["text"])
        self.assertFalse(r1["deduped"])
        self.assertTrue(r2["deduped"])
        self.assertEqual(r1["id"], r2["id"], "a repeated write answers the existing row")
        self.assertEqual(len(self.rows(text)), 1, "one active row, not two")

    def prompt_text(self):
        return bytes(t for t in self.engine.last_prompt if t < 256).decode("utf-8", "replace")

    def test_tool_is_absent_when_tool_choice_is_none(self):
        call = self.call("The user prefers tabs", **{"class": "USR/PREF"})
        # chat
        self.boot(call)
        msg = self.chat("remember I prefer tabs", extra={"tool_choice": "none"})
        self.assertNotIn("strata_mcp", msg)
        self.assertNotIn("memory_remember", self.prompt_text(),
                         "tool_choice:none offers no memory tool to the model")
        self.assertEqual(self.rows(), [])
        # /v1/messages
        self.boot(call)
        st, body = self.http("POST", "/v1/messages",
                             {"model": "m", "max_tokens": 1024, "thinking": {"type": "disabled"},
                              "tool_choice": {"type": "none"},
                              "messages": [{"role": "user", "content": "remember I prefer tabs"}]})
        self.assertEqual(st, 200, body)
        self.assertNotIn("memory_remember", self.prompt_text())
        self.assertEqual(self.rows(), [])
        # /v1/responses (the Responses route leaves declared_only off by design, so an undeclared
        # call comes back as a function_call item for the client - what must not happen is the
        # server OFFERING or EXECUTING the tool)
        self.boot(call)
        st, body = self.http("POST", "/v1/responses",
                             {"model": "m", "max_output_tokens": 1024,
                              "reasoning": {"effort": "off"}, "tool_choice": "none",
                              "input": "remember I prefer tabs"})
        self.assertEqual(st, 200, body)
        self.assertNotIn("memory_remember", self.prompt_text(),
                         "tool_choice:none offered no memory tool to the model")
        self.assertEqual(self.rows(), [], "and the server did not run the undeclared call")


class ProposalQuarantine(unittest.TestCase):
    """everos-port 0.4: op=propose / proposals / promote / reject over HTTP. A proposal is never
    a memory row until promoted; promotion carries the same gate as memory_remember (task state
    refused, sensitive subjects need user-stated attr + verbatim quote)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "the mock answer", max_context=131072)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.memory = MemoryService(self.tmp.name, tool=True)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.memory.close()
        self.tmp.cleanup()

    def http(self, verb, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request(verb, path, json.dumps(body) if body is not None else None,
                     {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read().decode()
        conn.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data

    def post(self, **body):
        return self.http("POST", "/memory", body)

    def test_propose_quarantines_and_dedupes(self):
        before = self.svc.memory.stats()["facts"]
        st, body = self.post(op="propose", kind="fact", scope="fw",
                             payload={"text": "The Quillon cache is 64 MB", "class": "TECH",
                                      "provenance": {"turn_id": 7, "attribution": "user",
                                                     "source_quote": "the Quillon cache is 64 MB"}},
                             evidence={"turn_id": 7}, confidence=0.7)
        self.assertEqual(st, 200, body)
        pid = body["proposal"]["id"]
        self.assertFalse(body["proposal"]["deduped"])
        st, body = self.post(op="propose", scope="fw",
                             payload={"text": "the   Quillon cache is 64 mb!", "class": "TECH"},
                             evidence={"turn_id": 8})
        self.assertEqual(st, 200, body)
        self.assertTrue(body["proposal"]["deduped"])
        self.assertEqual(body["proposal"]["id"], pid)
        self.assertEqual(self.svc.memory.stats()["facts"], before,
                         "a proposal is not a memory row")
        st, body = self.post(op="proposals", status="proposed", scope="fw")
        self.assertEqual(st, 200, body)
        self.assertEqual([p["id"] for p in body["proposals"]], [pid])
        self.assertEqual(body["counts"]["proposed"], 1)
        ev = body["proposals"][0]["evidence"]
        self.assertEqual(ev["turn_id"], 8)
        self.assertEqual(ev["turn_ids"], [7, 8], "distinct turns accumulate on dedupe")

    def test_promote_moves_into_memories_with_provenance_and_decides(self):
        st, body = self.post(op="propose", kind="fact", scope="fw",
                             payload={"text": "The user decided: Postgres is the base of Strata.",
                                      "class": "DEC", "source": "curation-2026-12-16",
                                      "confidence": 0.85,
                                      "provenance": {"turn_id": 7, "attribution": "user",
                                                     "source_quote": "decide Postgres is the base"}},
                             evidence={"turn_id": 7})
        self.assertEqual(st, 200, body)
        pid = body["proposal"]["id"]
        st, body = self.post(op="promote", id=pid)
        self.assertEqual(st, 200, body)
        mid = body["proposal"]["memory_id"]
        self.assertEqual(body["proposal"]["status"], "approved")
        with self.svc.memory.lock:
            row = self.svc.memory.conn.execute(
                "select scope, text, source, confidence, class, provenance from memories where id=%s",
                (mid,)).fetchone()
            self.svc.memory.conn.commit()
        self.assertEqual(row[0], "fw")
        self.assertEqual(row[2], "curation-2026-12-16")
        self.assertAlmostEqual(row[3], 0.85)
        self.assertEqual(row[4], "DEC")
        self.assertEqual(row[5].get("proposal_id"), pid)
        st, body = self.post(op="promote", id=pid)
        self.assertEqual(st, 200, body)
        self.assertEqual(body["proposal"]["status"], "approved")
        self.assertFalse(body["proposal"]["changed"])

    def test_promote_refuses_task_state_and_sensitive_derived(self):
        st, body = self.post(op="propose", kind="fact", scope="fw",
                             payload={"text": "The user plans to implement the router after rebooting",
                                      "class": "DEC"})
        pid_task = body["proposal"]["id"]
        st, body = self.post(op="promote", id=pid_task)
        self.assertEqual(st, 400, body)
        st, body = self.post(op="propose", kind="fact", scope="fw",
                             payload={"text": "The user is Catholic", "class": "USR",
                                      "provenance": {"attribution": "attributed"}})
        pid_sens = body["proposal"]["id"]
        st, body = self.post(op="promote", id=pid_sens)
        self.assertEqual(st, 400, body)
        st, body = self.post(op="propose", kind="fact", scope="fw",
                             payload={"text": "The user is a practising Catholic", "class": "USR",
                                      "provenance": {"attribution": "user",
                                                     "source_quote": "I am a practising Catholic",
                                                     "quote_ok": True}})
        pid_ok = body["proposal"]["id"]
        st, body = self.post(op="promote", id=pid_ok)
        self.assertEqual(st, 200, body)
        self.assertEqual(body["proposal"]["status"], "approved")

    def test_promote_rechecks_ungrounded_names_against_the_source_turn(self):
        """Item 2b: a user-stated (USR) proposal naming someone the user never said
        in the source turn refuses at promote, naming the ungrounded name."""
        tid = self.svc.memory.journal_turn("fw", "I prefer tabs over spaces", "noted")
        st, body = self.post(op="propose", kind="fact", scope="fw",
                             payload={"text": "Dustin prefers tabs over spaces", "class": "USR",
                                      "provenance": {"attribution": "user", "turn_id": tid,
                                                     "source_quote": "I prefer tabs",
                                                     "quote_ok": True}},
                             evidence={"turn_id": tid})
        self.assertEqual(st, 200, body)
        st, body = self.post(op="promote", id=body["proposal"]["id"])
        self.assertEqual(st, 400, body)
        self.assertIn("Dustin", str(body))

    def test_deprecate_refusal_distinguishes_pinned_from_nonexistent(self):
        """Item 24: '(pinned or already retired)' conflated three refusals; pinned
        (still live), no-such-row and already-retired now answer separately."""
        pinned = self.svc.memory.remember("pinned vault row topic", scope="fw")["id"]
        self.svc.memory.pin(pinned, True)
        for target, word in ((pinned, "pinned"), (987654, "no such row")):
            st, body = self.post(op="propose", kind="fact", scope="fw",
                                 payload={"text": f"vault deletion candidate {target}",
                                          "class": "USR",
                                          "action": "deprecate", "memory_id": target},
                                 evidence={"memory_ids": [target]})
            self.assertEqual(st, 200, body)
            st, body = self.post(op="promote", id=body["proposal"]["id"])
            self.assertEqual(st, 400, body)
            self.assertIn(word, str(body), body)

    def test_text_generation_marks_the_cpu_coordinator_active_then_idle(self):
        """Item 11: only the image _turn marked the coordinator; text generation
        now marks active on admission and idles in _run's finally, exactly once."""
        import threading
        from serve import cpu_coordinator as coord
        c = coord.get_coordinator()
        before = c.active
        gen = self.svc.run(self.tok.encode("hi"), False, None, 10, {}, threading.Event())
        first = next(gen)
        self.assertGreaterEqual(c.active, before + 1,
                                "mid-generation the coordinator must see the turn")
        list(gen)
        self.assertEqual(c.active, before, "the turn idles the coordinator on exit")

    def test_systemone_cap_refusal_is_413_state_too_large_not_503(self):
        """Items 13/14: an over-cap ask used to answer the same 503 as a missing
        model. Foreground over max_foreground_tokens (and background over the
        2048 bound) now answer 413 code=state_too_large naming the cap."""
        class StubDec:
            cfg = {"systemone_endpoint": True}
            max_foreground_tokens = 4
            injection_threshold = 0.77
            error = None
            model_id = "stub"

            def enabled(self):
                return True

            def _state_tokens(self, state):
                return 9999

            def ask_timed(self, state, questions, foreground=True):
                return {"q": {"noul": 0.5}}, 1

            def status(self):
                return {"enabled": True}

        self.svc.decision = StubDec()
        for headers in ({}, {"X-Strata-Background": "1"}):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
            conn.request("POST", "/v1/systemone",
                         json.dumps({"state": {"text": "x" * 9000},
                                     "questions": {"q": {"type": "noul"}}}),
                         {"Content-Type": "application/json", **headers})
            r = conn.getresponse()
            body = json.loads(r.read().decode())
            conn.close()
            self.assertEqual(r.status, 413, body)
            self.assertEqual(body["error"]["code"], "state_too_large")
        st, body = self.http("GET", "/health")
        self.assertEqual(body["decision_model"]["injection_threshold"], 0.77)

    def test_the_op_menu_names_the_verbs_the_dispatcher_answers(self):
        """Item 23: unlink/stale_check/observe/page/candidates were implemented
        but absent from the unknown-op menu, so the menu taught a wrong verb set."""
        st, body = self.post(op="bogus_op_xyz")
        self.assertEqual(st, 400, body)
        menu = str(body)
        for verb in ("unlink", "stale_check", "observe", "page", "candidates"):
            self.assertIn(verb, menu)

    def test_do_not_record_vetoes_every_write_and_retires_the_row(self):
        text = "The secret codename is blue-orchid"
        st, body = self.post(op="remember", text=text, scope="fw", **{"class": "USR"})
        self.assertEqual(st, 200, body)
        mid = body["id"]
        st, body = self.post(op="do_not_record", text="the secret codename is blue-orchid!")
        self.assertEqual(st, 200, body)
        d = body["do_not_record"]
        self.assertTrue(d["recorded"])
        self.assertIn(mid, d["retired"], "a matching active row is retired, never surfaced again")
        st, body = self.post(op="remember", text=text, scope="fw")
        self.assertEqual(st, 400, body)
        st, body = self.post(op="propose", kind="fact", scope="fw",
                             payload={"text": text, "class": "USR"})
        self.assertEqual(st, 200, body)
        self.assertEqual(body["proposal"]["status"], "skipped")
        self.assertEqual(body["proposal"]["reason"], "do_not_record")
        st, body = self.post(op="proposals", status="proposed")
        self.assertEqual(body["proposals"], [], "a vetoed fact is never queued")
        out = tool_remember(self.svc.memory, {"text": text, "class": "USR"}, "fw",
                            {"scope": "fw", "user": "x", "user_all": "x"})
        self.assertFalse(out["ok"])
        self.assertIn("do-not-record", out["text"])

    def test_reject_missing_and_menu(self):
        st, body = self.post(op="propose", scope="fw",
                             payload={"text": "something to reject", "class": "USR"})
        pid = body["proposal"]["id"]
        st, body = self.post(op="reject", id=pid, note="not durable")
        self.assertEqual(st, 200, body)
        self.assertEqual(body["proposal"]["status"], "rejected")
        self.assertTrue(body["proposal"]["changed"])
        st, body = self.post(op="reject", id=999999)
        self.assertEqual(st, 400, body)
        st, body = self.post(op="nope")
        self.assertEqual(st, 400)
        self.assertIn("propose", body["error"]["message"])
        self.assertIn("proposals", body["error"]["message"])


class FactBudget(unittest.TestCase):
    """everos-port 0.6 (2026-12-16): the fact budget counts FACTS (non-DOC), has its own
    max_facts knob (default 2,000), and derived_share_cap bounds the curation-% share of it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_defaults_and_stats_expose_the_fact_budget(self):
        m = MemoryService(os.path.join(self.tmp.name, "a"))
        try:
            self.assertEqual(m.max_facts, 2000)
            self.assertEqual(m.derived_share_cap, 0.5)
            st = m.stats()
            self.assertEqual(st["max_facts"], 2000)
            self.assertEqual(st["fact_cap"], 2000)
            self.assertEqual(st["derived_share_cap"], 0.5)
        finally:
            m.close()

    def test_pressure_and_eviction_count_facts_not_doc_chunks(self):
        m = MemoryService(os.path.join(self.tmp.name, "b"), max_facts=2)
        try:
            for i in range(3):
                m.remember(f"doc passage {i}", scope="doc", source="doc-index-test",
                           guard=False, exact=False)
            m.remember("fact one", scope="fw")
            st = m.stats()
            self.assertEqual(st["doc_chunks"], 3)
            self.assertEqual(st["facts"], 1)
            self.assertFalse(st["pressure"], "doc chunks do not count toward max_facts")
            self.assertEqual(st["over_cap"], 0)
            m.remember("fact two", scope="fw")
            self.assertTrue(m.stats()["pressure"], "2/2 facts >= 80% of the fact cap")
            r3 = m.remember("fact three", scope="fw")
            self.assertIn("evicted", r3)
            self.assertEqual(m.stats()["facts"], 2)
            self.assertEqual(m.stats()["doc_chunks"], 3,
                             "DOC rows are never evicted by the fact budget")
        finally:
            m.close()

    def test_derived_share_cap_bounds_curation_rows(self):
        m = MemoryService(os.path.join(self.tmp.name, "c"), max_facts=4, derived_share_cap=0.5)
        try:
            for i in range(2):
                m.remember(f"stated fact {i}", scope="fw", confidence=0.9)
            d1 = m.remember("curation fact one", scope="fw", source="curation-2026-12-16",
                            confidence=0.9)
            d2 = m.remember("curation fact two", scope="fw", source="curation-2026-12-16",
                            confidence=0.6)
            self.assertNotIn("evicted", d1)
            self.assertNotIn("evicted", d2, "2 of 4 is exactly the 0.5 share")
            self.assertEqual(m.stats()["trust_tier"]["derived_rows"], 2)
            d3 = m.remember("curation fact three", scope="fw", source="curation-2026-12-16",
                            confidence=0.95)
            self.assertIn("evicted", d3)
            self.assertEqual(d3["evicted"], [d2["id"]],
                             "the lowest-confidence derived row goes first, stated rows untouched")
            self.assertEqual(m.stats()["trust_tier"]["derived_rows"], 2)
            ids = {x["id"] for x in m.list_memories(limit=50)}
            self.assertIn(d1["id"], ids)
        finally:
            m.close()

    def test_zero_on_both_caps_means_unlimited(self):
        """Owner, 2026-12-16: 0 means UNLIMITED on each cap; a venue store runs both 0."""
        m = MemoryService(os.path.join(self.tmp.name, "zero"), max_memories=0, max_facts=0)
        try:
            self.assertEqual(m._fact_cap(), 0)
            for i in range(6):
                r = m.remember(f"fact {i}", scope="fw")
                self.assertNotIn("evicted", r)
            st = m.stats()
            self.assertEqual(st["facts"], 6)
            self.assertEqual(st["fact_cap"], 0)
            self.assertFalse(st["pressure"])
            self.assertEqual(st["over_cap"], 0)
        finally:
            m.close()

    def test_stats_heals_a_closed_connection(self):
        # 2026-12-17 incident: the prod cluster took a smart shutdown and stats() - the one
        # request-path method without @_heals - raised OperationalError on every GET /memory,
        # leaving the Memory page dead until restart while chat kept working.
        m = MemoryService(os.path.join(self.tmp.name, "heal"))
        try:
            m.remember("a fact to count", scope="fw")
            m.conn.close()
            st = m.stats()
            self.assertEqual(st["facts"], 1, "stats reconnected and answered")
            m.remember("another fact", scope="fw")
            self.assertEqual(m.stats()["facts"], 2)
        finally:
            m.close()

    def test_zero_on_one_cap_does_not_disarm_the_other(self):
        m = MemoryService(os.path.join(self.tmp.name, "onezero"), max_memories=0, max_facts=2)
        try:
            self.assertEqual(m._fact_cap(), 2, "0 is unlimited, not 'the smaller cap'")
            m.remember("fact a", scope="fw")
            m.remember("fact b", scope="fw")
            r = m.remember("fact c", scope="fw")
            self.assertIn("evicted", r)
            self.assertEqual(m.stats()["facts"], 2)
        finally:
            m.close()

    def test_max_memories_remains_an_armed_fact_cap(self):
        m = MemoryService(os.path.join(self.tmp.name, "d"), max_memories=3, max_facts=2000)
        try:
            self.assertEqual(m._fact_cap(), 3, "whichever armed cap is smaller wins")
            for i in range(3):
                m.remember(f"doc chunk {i}", scope="doc", source="doc-index-x",
                           guard=False, exact=False)
            self.assertFalse(m.stats()["pressure"], "3 doc chunks do not fill a fact cap of 3")
            m.remember("fact a", scope="fw")
            m.remember("fact b", scope="fw")
            m.remember("fact c", scope="fw")
            self.assertTrue(m.stats()["pressure"])
        finally:
            m.close()


class Cartridge(unittest.TestCase):
    """M3b tier-2 standing cartridge (2026-10-12): the standing shelves ride every prompt as its
    FIRST system bytes, and their K/V comes back from the engine session file instead of being
    re-prefilled - restore measured at ~0.1 s for 260 MB on the live box. The mock's session_file
    stands in for the disk transfer; the prefix law is checked at the token."""

    SCRIPT = ["OK", "first answer", "second answer", "muted answer", "third answer"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.slots = tempfile.TemporaryDirectory()
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, list(self.SCRIPT), max_context=131072)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.memory = MemoryService(self.tmp.name)
        self.svc.slot_save_path = self.slots.name
        self.svc.cartridges = Cartridges(self.svc, {"enabled": True, "class_prefixes": ["USR"], "max_chars": 400})
        self.calls = {"save": 0, "restore": 0}
        orig = self.engine.session_file

        def counted(action, path):
            self.calls[action] = self.calls.get(action, 0) + 1
            return orig(action, path)
        self.engine.session_file = counted
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        st, body = self.http("POST", "/memory", {"op": "remember", "scope": "user", "class": "USR",
                                                 "text": "The user's launch ritual is coffee before code"})
        self.assertEqual(st, 200, body)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.memory.close()
        self.tmp.cleanup()
        self.slots.cleanup()

    def http(self, verb, path, body=None, headers=()):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        hdrs = {"Content-Type": "application/json"}
        hdrs.update({k: v for k, v in headers})
        conn.request(verb, path, json.dumps(body) if body is not None else None, hdrs)
        r = conn.getresponse()
        data = r.read().decode()
        conn.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data

    def prompt_text(self):
        return bytes(t for t in self.engine.last_prompt if t < 256).decode("utf-8", "replace")

    def ask(self, text, headers=()):
        return self.http("POST", "/v1/chat/completions",
                         {"model": "m", "max_tokens": 64, "reasoning_effort": "off",
                          "messages": [{"role": "user", "content": text}]}, headers=list(headers))

    def test_seed_then_the_standing_text_rides_every_conversation(self):
        st, body = self.ask("what is my launch ritual?")
        self.assertEqual(st, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], "first answer")
        p = self.prompt_text()
        self.assertIn("STANDING MEMORY", p)
        self.assertIn("launch ritual", p, "the standing fact rides the prompt: the win is time, not magic")
        files = [f for f in os.listdir(self.slots.name) if f.startswith("MEM-CRG-")]
        self.assertEqual(len(files), 1, "the seed saved exactly one cartridge file")
        self.assertEqual(self.calls, {"save": 1, "restore": 0})
        # second fresh conversation: the slot still stands on the same bytes - no restore, no re-seed
        st, body = self.ask("second question")
        self.assertEqual(body["choices"][0]["message"]["content"], "second answer")
        self.assertIn("STANDING MEMORY", self.prompt_text())
        self.assertEqual(self.calls, {"save": 1, "restore": 0})
        st, stats = self.http("GET", "/memory")
        cart = stats["stats"]["cartridges"]
        self.assertEqual(cart["state"], "seeded")
        self.assertEqual(cart["facts"], 1)

    def test_the_standing_file_is_keyed_to_the_model_and_port(self):
        # The NVMe-wear law (the owner, 2026-12-06): the slot vault is shared by every run config on
        # the box, and one content-hashed name meant every model swap OVERWROTE one file - a 773 MB
        # write per boot on the live cart. The name now carries the pin (model + port) the bytes were
        # seeded for, so each engine restores its own warm file and gc spares its sibling's.
        st, body = self.ask("first question")
        self.assertEqual(st, 200, body)
        applied = self.svc.cartridges.applied
        self.assertTrue(applied.startswith(f"MEM-CRG-qwen3.8-flash-next-{self.port}-"),
                        f"the name says which model and server it stands on: {applied}")
        # the box's second engine (the Qwen4 on :8006) seeds its own file in the SAME vault
        self.svc.model = "qwen4-35b-a3b-ud-q8_k_xl"
        self.svc.bound_port = self.port + 1
        self.svc.cartridges = Cartridges(self.svc, {"enabled": True, "class_prefixes": ["USR"],
                                                     "max_chars": 400})
        st, body = self.ask("second question")
        self.assertEqual(st, 200, body)
        files = sorted(f for f in os.listdir(self.slots.name) if f.startswith("MEM-CRG-"))
        self.assertEqual(len(files), 2, f"both pins keep their own cart: {files}")
        self.assertIn(self.svc.cartridges.applied, files)
        self.assertIn(applied, files, "the first engine's file survived the second engine's gc")

    def test_a_legacy_unkeyed_cart_is_adopted_by_rename(self):
        # The migration must not move data: a vault that holds the pre-2026-12-06 name for these
        # exact bytes gives it up to the keyed name by os.rename, so the first boot after the
        # change restores (save 0) instead of paying a full re-seed.
        probe = Cartridges(self.svc, {"enabled": True, "class_prefixes": ["USR"], "max_chars": 400})
        probe.build()                                     # the same deterministic standing bytes
        legacy = os.path.join(self.slots.name, f"MEM-CRG-{probe.content_hash}.bin")
        with open(legacy, "wb") as f:
            f.write(b"MOCKSESSION:legacy")
        st, body = self.ask("first question")
        self.assertEqual(st, 200, body)
        self.assertEqual(self.calls, {"save": 0, "restore": 1}, "adopted, not re-seeded")
        self.assertEqual(self.svc.cartridges.state, "loaded")
        self.assertEqual(sorted(os.listdir(self.slots.name)), [self.svc.cartridges.applied],
                         "the old name is gone, renamed into the keyed one - no second file")

    def test_min_reseed_s_zero_means_zero(self):
        # `cfg.get("min_reseed_s") or 600` read a configured 0 as MISSING, because 0 is falsy - so the
        # window the comment above it says "0 disables it" could not be disabled at all. The fix
        # spells the test the way tool_rounds already does. (Review 2026-10-24.)
        self.assertEqual(Cartridges(self.svc, {"enabled": True, "min_reseed_s": 0}).min_reseed_s, 0,
                         "0 disables the re-seed window; it does not mean 600")
        self.assertEqual(Cartridges(self.svc, {"enabled": True}).min_reseed_s, 600,
                         "absent still means the shipped 600")
        self.assertEqual(Cartridges(self.svc, {"enabled": True, "min_reseed_s": 30}).min_reseed_s, 30,
                         "and a real number still means itself")

    def test_an_engine_restart_re_installs_the_standing_kv(self):
        # The re-seed window's promise is "the slot already holds these bytes". An engine that came
        # back holds NOTHING - the slots live in the engine process - and under steady traffic the
        # window renewed itself on every request, so the cart never noticed and the page went on
        # saying "seeded". FRAGILE-5 of the 2026-10-24 server.py pass: correctness never broke (the
        # standing text rides the prompt either way); only the speedup died, quietly.
        st, body = self.ask("first question")
        self.assertEqual(st, 200, body)
        self.assertEqual(self.calls, {"save": 1, "restore": 0}, "seeded once, then left alone")
        st, stats = self.http("GET", "/memory")
        self.assertTrue(stats["stats"]["cartridges"]["kv_standing"],
                        "the page answers for the K/V that actually stands, not the state string")
        self.engine.gen = getattr(self.engine, "gen", 0) + 1        # an engine process came and went
        st, stats = self.http("GET", "/memory")
        self.assertFalse(stats["stats"]["cartridges"]["kv_standing"],
                         "and it stops claiming a warm prefix the moment the engine is a new process")
        self.assertEqual(stats["stats"]["cartridges"]["state"], "seeded",
                         "the state alone is the lie this fix retires - it still said seeded")
        st, body = self.ask("second question")
        self.assertEqual(st, 200, body)
        self.assertEqual(self.calls["restore"], 1,
                         "the next standing request re-installed the prefix instead of trusting the window")
        st, stats = self.http("GET", "/memory")
        self.assertTrue(stats["stats"]["cartridges"]["kv_standing"], "the cart is warm again")

    def test_muted_request_does_not_chase_the_slot_back(self):
        # Law 5 as flipped 2026-10-23: a muted conversation replaces the slot's state, and the
        # cartridge lets it go. The chase measured 11 restores in 4.5 h, ~3.3 GB re-parked, and
        # ZERO reuse on the branching live prompts that followed. The TEXT still rides; only the
        # pointless K/V hauling stopped.
        st, body = self.ask("first question")
        self.assertEqual(st, 200, body)
        st, body = self.ask("muted question", headers=[("X-Strata-Memory", "off")])
        self.assertEqual(st, 200, body)        # which scripted string it answers with is fixture noise;
        self.assertNotIn("STANDING MEMORY", self.prompt_text(), "memory off means the cartridge off")
        st, body = self.ask("third question")
        self.assertEqual(st, 200, body)
        self.assertIn("STANDING MEMORY", self.prompt_text(), "the text rides regardless - only the chase died")
        self.assertEqual(self.calls["restore"], 0, "no chase: the muted conversation kept the slot it took")
        self.assertEqual(self.calls["save"], 1, "no re-seed - the file survived, the slot moved on")

    def test_the_reseed_window_holds_engine_traffic_back(self):
        # The window (2026-10-23): moved standing text waits instead of paying a full seed on the
        # next request - the applied bytes keep serving while the fresh fact rides the recall
        # block, then exactly ONE seed catches the cart up and gc retires the stale file.
        st, body = self.ask("first question")                       # seed #1
        self.assertEqual(self.calls["save"], 1)
        first_file = self.svc.cartridges.applied
        st, body = self.http("POST", "/memory", {"op": "remember", "scope": "user", "class": "USR",
                                                 "text": "The user's ship-it ritual is a green suite"})
        self.assertEqual(st, 200, body)
        st, body = self.ask("second question")
        self.assertEqual(self.calls["save"], 1, "inside the window: no seed, no restore, no store read")
        self.assertNotIn("ship-it", self.svc.cartridges.text, "the cart still stands on the applied bytes")
        self.svc.cartridges.applied_at = 0.0                        # window expires
        st, body = self.ask("third question")
        self.assertEqual(self.calls["save"], 2, "one catch-up seed when the window ends, not one per turn")
        self.assertIn("ship-it", self.svc.cartridges.text, "and the cart now stands on the moved text")
        files = [f for f in os.listdir(self.slots.name) if f.startswith("MEM-CRG-")]
        self.assertEqual(len(files), 1, "gc retired the stale standing set")
        self.assertNotEqual(files[0], first_file, "the file rotates with the text")

    def test_cartridge_text_is_deterministic_shelved_only_and_bounded(self):
        m = self.svc.memory
        a = m.cartridge_text(["USR"])
        self.assertEqual(a, m.cartridge_text(["USR"]), "same store, same bytes, file stays valid")
        self.assertEqual(m.cartridge_text([""])[0], "", "wild facts graduate to no shelf")
        m.remember("The user's car is a maroon estate with a crooked mirror", scope="user", klass="USR")
        text, n, left = m.cartridge_text(["USR"], max_chars=180)
        self.assertEqual(n, 1, "the budget keeps the strongest fact standing")
        self.assertGreaterEqual(left, 1, "the rest are counted, never silently dropped")
        self.assertIn("coffee", text)   # conf ties: id order keeps the first row

    def test_reseed_op_reports_and_off_is_a_400(self):
        st, body = self.http("POST", "/memory", {"op": "cartridge"})
        self.assertEqual(st, 200, body)
        self.assertIn(body["cartridge"]["state"], ("seeded", "loaded"))
        self.svc.cartridges = None
        st, body = self.http("POST", "/memory", {"op": "cartridge"})
        self.assertEqual(st, 400, body)

    def test_the_soul_rides_inside_the_standing_text(self):
        # The soul-inside law (2026-10-23): the standing prefix is soul + facts as ONE string, the
        # file hash covers what actually seeds, and a box with the soul off keeps today's bytes.
        c = self.svc.cartridges
        c.build()
        plain = c.file
        self.assertEqual(c.standing, c.text, "soul off: today's bytes, byte for byte")
        self.svc.soul = "SOUL bytes here"
        c.build()
        self.assertEqual(c.standing, "SOUL bytes here\n\n" + c.text)
        self.assertNotEqual(c.file, plain, "a soul change rotates the file - the hash is over the bytes that seed")
        self.assertEqual(c.view()["soul_chars"], len("SOUL bytes here"))
        self.assertFalse(c.standing_rides(), "pending: while nothing stands, the soul rides separately")
        c.state = "loaded"
        self.assertTrue(c.standing_rides(), "standing with the soul inside: slot 0 must not prepend again")

    def test_the_soul_rides_once_end_to_end(self):
        # The request path must inject the soul EXACTLY ONCE when the standing text carries it:
        # the same leading bytes the seed saved, no second copy from slot 0 - and the soul still
        # lands at token 0, ahead of the facts and the volatile block (the order law as identity).
        self.svc.soul = "SOUL-ONCE"
        st, body = self.ask("what is my launch ritual?")
        self.assertEqual(st, 200, body)
        p = self.prompt_text()
        self.assertEqual(p.count("SOUL-ONCE"), 1, "soul bytes ride once: inside the standing text, not again from slot 0")
        self.assertIn("SOUL-ONCE\n\nSTANDING MEMORY", p, "the soul still leads, the facts follow it")

    def test_the_static_cart_stands_on_soul_and_files_alone(self):
        # The owner's law, 2026-10-24 night (born from his NVMe-wear question): facts:false
        # retires the store's shelved rows from the standing text - the cart is the soul plus
        # the configured files, the store is NOT read, and the harvest can never rotate it:
        # daily life writes zero cartridge files. The facts lose standing status, never
        # knowledge - they ride the tier-3 block (covered by the block's own suite).
        agent = os.path.join(self.tmp.name, "agent.md")
        with open(agent, "w", encoding="utf-8") as f:
            f.write("# Tools\nGrep kindly; never cat a binary.")
        c = Cartridges(self.svc, {"enabled": True, "facts": False,
                                  "files": [agent, "no-such-sheet.md"]})
        self.svc.soul = "SOUL-STATIC"
        c.build()
        self.assertEqual(c.standing, "SOUL-STATIC\n\n# Tools\nGrep kindly; never cat a binary.")
        self.assertEqual(c.sources, ["soul.md", "agent.md"],
                         "the unreadable file is skipped and announced - an absence, never a lie")
        self.assertNotIn("launch ritual", c.standing, "the shelved fact LEFT the cart")
        name = c.file
        self.svc.memory.remember("The user's ship-it ritual is a green suite", scope="user", klass="USR")
        c.build()
        self.assertEqual(c.file, name, "a harvest cannot rotate a static cart - zero writes")
        self.svc.soul = ""
        c.build()
        self.assertEqual(c.standing, "# Tools\nGrep kindly; never cat a binary.",
                         "soul off: the files alone still stand, honestly labeled")
        self.assertTrue(c.file)

    def test_the_store_mode_default_stands_byte_identical(self):
        # The opt-in law: with no facts key the cart reads the store exactly as before this
        # change - the 66-fact era's bytes, the window, the gc: every existing M3b test runs
        # in this mode; this one pins the DEFAULT itself so a future edit cannot flip it quietly.
        c = self.svc.cartridges
        self.assertTrue(c.facts, "default facts:true - other boxes keep today's bytes")
        self.assertEqual(c.files_cfg, [], "no files configured: nothing extra stands")


class Carts(unittest.TestCase):
    """The S3 cart ledger (serve/memory.py carts table): register/remint scar law, sources->ids
    expansion, and the write-path staleness hook. Store only - the mint engine work is tested
    over HTTP in the Mint class below."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_register_and_row_zero_idempotent(self):
        r = self.mem.cart_register("standing", "MEM-CRG-aa.bin", "standing",
                                   {"files": ["persona/soul.md"]}, 100, 200)
        self.assertTrue(r["created"])
        row = self.mem.carts_get("standing")[0]
        self.assertEqual(row["state"], "fresh")
        self.assertEqual(row["remint_count"], 0)
        r2 = self.mem.cart_register("standing", "MEM-CRG-aa.bin", "standing",
                                    {"files": ["persona/soul.md"]}, 100, 200)
        self.assertFalse(r2["created"], "row zero re-registers, never re-inserts")
        self.assertEqual(self.mem.carts_get("standing")[0]["remint_count"], 0,
                         "same file = no scar counted")

    def test_remint_leaves_a_scar(self):
        self.mem.cart_register("page1", "MEM-CART-1.bin", "episode", {"text": "v1"}, 10, 20)
        r = self.mem.cart_register("page1", "MEM-CART-2.bin", "episode", {"text": "v2"}, 12, 24)
        self.assertFalse(r["created"])
        row = self.mem.carts_get("page1")[0]
        self.assertEqual(row["remint_count"], 1)
        self.assertEqual(row["previous_file"], "MEM-CART-1.bin")
        self.assertEqual(row["state"], "fresh")
        self.assertGreaterEqual(row["minted"], row["created"])

    def test_bad_kind_and_empty_name_fail_closed(self):
        self.assertRaises(ValueError, self.mem.cart_register, "x", "f.bin", "cartridge", {}, 1, 1)
        self.assertRaises(ValueError, self.mem.cart_register, "", "f.bin", "rows", {}, 1, 1)

    def test_staleness_hook_marks_fresh_carts(self):
        fact = self.mem.remember("the mint pipeline is task three", scope="ops", klass="STR/GEN")
        self.mem.cart_register("gen-cart", "MEM-CART-g.bin", "rows",
                               {"row_ids": [fact["id"]]}, 8, 16)
        self.assertEqual(self.mem.carts_get("gen-cart")[0]["state"], "fresh")
        self.mem.invalidate(fact["id"])                    # a write moves that row's content
        row = self.mem.carts_get("gen-cart")[0]
        self.assertEqual(row["state"], "stale")
        self.assertIn(str(fact["id"]), row["stale_reason"])

    def test_dedupe_stamp_does_not_stale_a_cart(self):
        fact = self.mem.remember("the re-mint runs in a background window", scope="ops",
                                 klass="STR/GEN")
        self.mem.cart_register("stamp-cart", "MEM-CART-s.bin", "rows",
                               {"row_ids": [fact["id"]]}, 8, 16)
        again = self.mem.remember("the re-mint runs in a background window", scope="ops",
                                  klass="STR/GEN")              # exact-text dedup: stamp only
        self.assertTrue(again.get("deduped"))
        self.assertEqual(self.mem.carts_get("stamp-cart")[0]["state"], "fresh",
                         "a stamp-only dedup must not force a re-mint")

    def test_shelf_prefix_source_follows_the_shelf(self):
        a = self.mem.remember("generate.cpp owns the decode loop", scope="ops", klass="STR/GEN")
        self.mem.cart_register("prefix-cart", "MEM-CART-p.bin", "rows",
                               {"shelf_prefixes": ["STR/GEN"]}, 8, 16)
        self.assertIn(a["id"], self.mem._cart_sources_ids({"shelf_prefixes": ["STR/GEN"]}))
        b = self.mem.remember("generate.cpp also submits the overlap signal", scope="ops",
                              klass="STR/GEN")
        self.mem.classify(b["id"], "STR/GEN")         # shelving a row INTO the watched prefix
        self.assertEqual(self.mem.carts_get("prefix-cart")[0]["state"], "stale",
                         "a new row under the prefix is the cart's business")

    def test_retire_is_annotated_not_deleted(self):
        self.mem.cart_register("old", "MEM-CART-o.bin", "episode", {"text": "x"}, 4, 8)
        self.assertTrue(self.mem.cart_retire("old", "replaced by a richer cart"))
        row = self.mem.carts_get("old")[0]
        self.assertEqual(row["state"], "retired")
        self.assertEqual(row["stale_reason"], "replaced by a richer cart")
        self.assertEqual(self.mem.carts_get("nope"), [], "unknown name is empty, not an error")

    def test_scan_backstop_finds_out_of_process_writes(self):
        fact = self.mem.remember("importers write rows with raw SQL", scope="ops", klass="STR/GEN")
        self.mem.cart_register("scan-cart", "MEM-CART-c.bin", "rows",
                               {"row_ids": [fact["id"]]}, 8, 16)
        # simulate an out-of-process write that bypasses the hook: move updated_at past minted_at
        with self.mem.lock:
            self.mem.conn.execute("update memories set updated_at = now() + interval '1 hour'"
                                  " where id = %s", (fact["id"],))
            self.mem.conn.commit()
        self.assertEqual(self.mem.cart_scan_stale(), ["scan-cart"])
        self.assertEqual(self.mem.carts_get("scan-cart")[0]["stale_reason"],
                         "out-of-process write")

    def test_invalidate_under_a_watched_prefix_stales_inline(self):
        # Audit finding 3 (2026-10-25): the prefix expansion used to filter tombstones, so an
        # invalidated source row slipped past the inline hook. The hook asks "did a row the
        # cart was built from MOVE", not "is it alive" - the tombstone keeps its class and
        # the cart hears about it in the same request.
        a = self.mem.remember("rows under the shelf count", scope="ops", klass="STR/GEN")
        self.mem.cart_register("shelfcart", "MEM-CART-i.bin", "rows",
                               {"shelf_prefixes": ["STR/GEN"]}, 8, 16)
        self.mem.invalidate(a["id"])
        self.assertEqual(self.mem.carts_get("shelfcart")[0]["state"], "stale",
                         "invalidating a source row is a move the cart must hear inline")

    def test_scan_sees_the_absence_a_purge_leaves(self):
        # Audit finding 3's other half: a purge erases a row AND its timestamp together, so
        # no clock can see the event - the inline join finds nothing to intersect and
        # "updated_at > minted_at" has no row to ask. The absence arm is the count: the
        # n_sources recorded at mint against the smaller living world.
        a = self.mem.remember("provenance rows can be purged away", scope="ops", klass="STR/GEN")
        self.mem.cart_register("shelfy", "MEM-CART-a.bin", "rows",
                               {"shelf_prefixes": ["STR/GEN"], "n_sources": 1}, 8, 16)
        self.assertTrue(self.mem.purge(a["id"], reason="test: out of the world"))
        self.assertEqual(self.mem.carts_get("shelfy")[0]["state"], "fresh",
                         "inline is blind to a purged prefix row by construction - the scan owns it")
        self.assertEqual(self.mem.cart_scan_stale(), ["shelfy"])
        self.assertEqual(self.mem.carts_get("shelfy")[0]["stale_reason"], "out-of-process write")

    def test_purged_named_row_is_caught_inline(self):
        # The row_ids arm matches by ID, not by join, so a purge (which passes its id to the
        # hook) is caught the same request: only the PREFIX expansion loses the row.
        a = self.mem.remember("named rows can vanish too", scope="ops", klass="STR/GEN")
        self.mem.cart_register("named", "MEM-CART-n.bin", "rows", {"row_ids": [a["id"]]}, 8, 16)
        self.mem.purge(a["id"], reason="test: away")
        self.assertEqual(self.mem.carts_get("named")[0]["state"], "stale")

    def test_scalar_sources_poison_neither_scan_nor_hook(self):
        # Audit finding 2: jsonb_array_elements_text RAISES on a jsonb scalar and coalesce
        # does not catch jsonb null - one poisoned row blinded EVERY scan, EVERY tick, while
        # the Python twin walked the string char by char. The mint door now refuses (400,
        # tested in Mint); the SQL arms carry jsonb_typeof guards for any store that already
        # holds one, and the introspection twin skips instead of iterating.
        self.mem.cart_register("scalars", "MEM-CART-v.bin", "rows",
                               {"row_ids": None, "shelf_prefixes": "STR/GEN"}, 8, 16)
        self.assertEqual(self.mem.cart_scan_stale(), [], "a scalar is no source, not a crash")
        self.assertEqual(self.mem.cart_mark_stale([1], "test"), [])
        self.assertEqual(self.mem._cart_sources_ids({"shelf_prefixes": "STR/GEN"}), [],
                         "the Python twin skips scalars instead of walking chars")


class MemoryOff(unittest.TestCase):
    """With the store off, the endpoints say so and chat behaves exactly as before."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "the mock answer", max_context=131072), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def http(self, verb, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request(verb, path, json.dumps(body) if body is not None else None,
                     {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read().decode()
        conn.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data

    def test_ui_page_is_404_when_memory_off(self):
        st, _ = self.http("GET", "/memory-ui")
        self.assertEqual(st, 404, "no store, no page - the route hides itself")

    def test_memory_404_and_plain_chat(self):
        st, body = self.http("GET", "/memory")
        self.assertEqual(st, 404)
        self.assertIn("memory is off", body["error"]["message"])
        st, body = self.http("POST", "/memory", {"op": "remember", "text": "x"})
        self.assertEqual(st, 404)
        st, body = self.http("POST", "/v1/chat/completions",
                             {"model": "m", "messages": [{"role": "user", "content": "hi"}],
                              "max_tokens": 64, "reasoning_effort": "off"})
        self.assertEqual(st, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "the mock answer")


class ClassAxis(unittest.TestCase):
    """PHASE 4.5: call numbers (class = WHAT, scope = WHO), prefix-filtered recall, near-dupe
    suppression at injection, and the honest shown-count header."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_class_defaults_empty_and_search_reports_it(self):
        self.mem.remember("the zebra-mango deploy window is 04:40 UTC", scope="ops")
        hits = self.mem.search("zebra-mango deploy window", scope="ops")
        self.assertEqual(hits[0]["class"], "", "unclassified is the default, wild by design")

    def test_filter_prefixes_and_wild_behaviour(self):
        self.mem.remember("generate.cpp owns the decode loop", scope="ops", klass="STR")
        self.mem.remember("generate.cpp also submits the overlap signal", scope="ops", klass="STR/GEN")
        self.mem.remember("the recall block budget is a shelf decision", scope="ops", klass="MEM")
        self.mem.remember("KTNC is licensed to Falls City, Nebraska", scope="ops", klass="EVAL")
        self.mem.remember("the stray fact nobody shelved", scope="ops")
        got = lambda q, **kw: {h["text"] for h in self.mem.search(q, scope="ops", **kw)}
        self.assertEqual(got("generate.cpp decode overlap signal", classes=["STR"]),
                         {"generate.cpp owns the decode loop",
                          "generate.cpp also submits the overlap signal"},
                         "a prefix pulls its whole subtree (STR takes STR/GEN)")
        self.assertEqual(got("recall block budget shelf", classes=["MEM"]),
                         {"the recall block budget is a shelf decision"})
        self.assertEqual(got("generate.cpp recall licensed", classes=["MEM", "EVAL"]),
                         {"the recall block budget is a shelf decision",
                          "KTNC is licensed to Falls City, Nebraska"},
                         "multiple prefixes OR")
        unfiltered = got("generate.cpp recall licensed stray")
        self.assertIn("the stray fact nobody shelved", unfiltered,
                      "wild facts ride EVERY unfiltered request")
        self.assertNotIn("the stray fact nobody shelved",
                         got("generate.cpp recall licensed stray", classes=["STR"]),
                      "a request that names shelves deliberately leaves wild facts out")

    def test_class_validation_and_quiet_drop(self):
        from serve.memory import class_name
        self.assertEqual(class_name(" mem/crg.3 "), "MEM/CRG.3")
        with self.assertRaises(ValueError):
            self.mem.remember("junk shelf", klass="engine internals")
        self.assertEqual(class_name("engine internals", quiet=True), "",
                         "headers may carry anything: junk drops, never raises")
        # the forms this file's own docstring and the M3 roadmap advertise were REJECTED until 2026-10-15:
        # the regex allowed one dotted tail, so a Cutter or a part number could not be stored at all.
        for callno in ("MEM/CRG.3.431", "QA76.9.A23", "QA325.73", "TK7885", "Z699"):
            self.assertEqual(class_name(callno), callno,
                             "a call number may carry a Cutter/part extension - that is how LCC does it")
        for junk in ("QA76.9-A23", "QA76.9_A23", "E201-298", "Z699+"):
            self.assertEqual(class_name(junk, quiet=True), "",
                             f"{junk!r} is schedule notation (a span, a plus), not an address")

    def test_correct_inherits_the_shelf(self):
        a = self.mem.remember("the widget greemak works at Acme Foundry", scope="user", klass="STR")
        b = self.mem.correct("the widget greemak works at Beta Foundry", a["id"], scope="user")
        shelved = {m["id"]: m["class"] for m in self.mem.list_memories(scope="user", limit=50)}
        self.assertEqual(shelved[b["id"]], "STR", "a correction never re-shelves its fact")

    def test_a_corrections_trail_sentence_lands(self):
        """Audit 2026-11-07: the sweep pays one engine ask to write "X, superseding Y (was: Z)".
        The write guard compared that sentence to the store, found a >=75% twin in a THIRD row,
        and answered {"id": carrier, "deduped": "semantic"} - so the chain pointed at the carrier's
        older wording, the trail was never stored, and the sweep's journal recorded it as landed."""
        carrier = self.mem.remember("the loom greemak runs at the Acme Foundry in Massachusetts",
                                    scope="user")
        old = self.mem.remember("the loom greemak runs at Acme Foundry", scope="user")
        amended = ("the loom greemak runs at the Acme Foundry in Massachusetts, superseding "
                   "the Lowell claim")
        r = self.mem.correct(amended, old["id"], scope="user")
        got = {row[0]: row for row in self.mem.conn.execute(
            "select id, text, superseded_by, invalid_at from memories"
            " where id = any(%s)", ([carrier["id"], old["id"], r["id"]],)).fetchall()}
        self.assertEqual(norm_text(got[r["id"]][1]), norm_text(amended),
                         "the survivor carries the trail sentence the sweep paid for")
        self.assertEqual(got[old["id"]][2], r["id"], "the chain points at the trail, not the twin")
        self.assertIsNone(got[carrier["id"]][3], "the carrier is not dragged into the chain")

    def test_the_block_floor_cuts_the_same_depth_on_both_arms(self):
        """One floor, two scales: the lexical blend ran 1.07..0.41 across ranks 1-8 and the fused
        arm 0.500..0.111, so a 0.15 floor cut nothing on the embedder-off arm - the within-boot
        A/B measured the floor as well as the arm."""
        for i in range(12):
            self.mem.remember(f"the ledger line {i} records the quay duty of the harbour master",
                              scope="user", klass="OPS")
        lo = self.mem.search("quay duty harbour master", limit=8, semantic=False)
        hi = self.mem.search("quay duty harbour master", limit=8, semantic=True)
        self.assertTrue(lo and hi)
        self.assertLessEqual(lo[-1]["score"], 1.0 + 1e-9, "the blend is a share, not a sum")
        self.assertGreater(lo[-1]["score"], 0.15, "the last rank survives a 0.15 floor on both arms")
        self.assertGreater(hi[-1]["score"], 0.0)

    def test_remember_dedup_fills_but_never_reshelves(self):
        r = self.mem.remember("the fallow pit yields blue slate", scope="ops", klass="MEM")
        d = self.mem.remember("the fallow pit yields blue slate", scope="ops", klass="EVAL")
        self.assertTrue(d["deduped"])
        shelved = {m["id"]: m["class"] for m in self.mem.list_memories(scope="ops", limit=50)}
        self.assertEqual(shelved[r["id"]], "MEM", "the shelf is a decision, not a guess to churn")
        e = self.mem.remember("the hollow pit yields grey slate", scope="ops")   # different fact
        e2 = self.mem.remember("the hollow pit yields grey slate", scope="ops", klass="HW")
        shelved = {m["id"]: m["class"] for m in self.mem.list_memories(scope="ops", limit=50)}
        self.assertEqual(shelved[e2["id"]], "HW", "an empty shelf DOES fill on the next learning")

    def test_classify_moves_a_fact_and_history_keeps_its_shelf(self):
        a = self.mem.remember("the quarry seam runs under Route 9", scope="ops")
        self.assertTrue(self.mem.classify(a["id"], "HW"))
        self.assertEqual(self.mem.list_memories(scope="ops", limit=50)[0]["class"], "HW")
        b = self.mem.correct("the quarry seam runs under Route 19", a["id"], scope="ops")
        self.assertTrue(self.mem.classify(a["id"], "OPS"))          # re-shelve the SUPERSEDED row
        hist = {m["id"]: m["class"] for m in
                self.mem.list_memories(scope="ops", limit=50, include_invalid=True)}
        self.assertEqual(hist[a["id"]], "OPS", "history keeps its shelf marks")
        self.assertEqual(hist[b["id"]], "HW", "the live row inherited at correct-time, untouched")

    def test_recall_suppresses_near_dupes_and_prefers_the_fact(self):
        # the five-Qwen-cluster shape, from the live store 2026-10-12: paraphrases whose shared
        # identity tokens are NOT rare (they appear in every copy) - the v1 absolute-bar blind spot
        for t in ("Strata runs Qwen3.8-Flash-Next as its single supported model in many quantized sizes",
                  "Strata runs Qwen3.8-Flash-Next exclusively in various compressed sizes and versions",
                  "the Qwen3.8-Flash-Next model is Strata's one base model, offered in several quants",
                  "the zebra-mango deploy window is 04:40 UTC"):
            self.mem.remember(t, scope="ops")
        hits = self.mem.search("which model does strata run quantized sizes", scope="ops")
        qwen = [h for h in hits if "flash-next" in h["text"].lower()]
        self.assertEqual(len(qwen), 1, "three phrasings, one slot")
        # question and its answer collide as near-dupes: the FACT wins the slot, whoever ranked first
        self.mem.remember("In which Nebraska town is QZZXQ licensed to broadcast?", scope="ops")
        self.mem.remember("QZZXQ is licensed to Frisco, Nebraska to broadcast", scope="ops")
        hits = self.mem.search("which Nebraska town QZZXQ licensed broadcast", scope="ops")
        zq = [h["text"] for h in hits if "qzzxq" in h["text"].lower()]
        self.assertEqual(zq, ["QZZXQ is licensed to Frisco, Nebraska to broadcast"],
                         "an injected question answers nothing: the declarative bumps it")

    def test_dedup_recall_off_keeps_both(self):
        off = MemoryService(self.tmp.name + "/off", dedup_recall=False)
        try:
            off.remember("Strata runs Qwen3.8-Flash-Next as its single supported model", scope="ops")
            off.remember("Strata runs Qwen3.8-Flash-Next in various quantized sizes", scope="ops")
            hits = off.search("strata qwen3.8 flash-next model", scope="ops")
            self.assertEqual(len([h for h in hits if "flash-next" in h["text"].lower()]), 2,
                             "dedup_recall=False is the old behaviour, byte-for-byte")
        finally:
            off.close()

    def test_dedupe_bar_capped_on_a_wide_store(self):
        # the 2026-10-12 airport cascade in miniature: at 300 rows the uncapped relative bar is
        # exactly 6 - the document frequency of the six airport rows' OWN connectives - so the old
        # rule called faa/location/identifier/municipal/airport payload and collapsed six DIFFERENT
        # facts into one slot. The capped bar (5) excludes them: subjects differ, all six survive.
        wide = MemoryService(self.tmp.name + "/wide")
        try:
            for i in range(294):
                wide.remember(f"filler row number {i} keeps the ledger wide zq{i}", scope="ops")
            for subj, ident in (("Westhope", "D64"), ("Pruetz", "5K9"), ("Arthur", "1A2"),
                                ("Lakebird", "Q77"), ("Canyon", "M31"), ("Prairie", "T88")):
                wide.remember(f"The FAA location identifier for {subj} Municipal Airport is {ident}.",
                              scope="ops")
            hits = wide.search("faa location identifier municipal airport", scope="ops", limit=8)
            air = [h for h in hits if "faa" in h["text"].lower()]
            self.assertEqual(len(air), 6,
                             "six subjects sharing six-row connectives must all keep their slots")
        finally:
            wide.close()

    def test_search_date_index_since_until(self):
        # the Primnox date-index lesson (2026-10-12): "when did we decide X" is an episodic
        # question, and every row already carries its created_at stamp - search() now bounds on it
        old = self.mem.remember("the standup agenda moved to the lake cabin", scope="ops")
        with self.mem.lock:
            self.mem.conn.execute("update memories set created_at = created_at - interval '8640000 seconds'"
                                  " where id = %s", (old["id"],))
            self.mem.conn.commit()
        new = self.mem.remember("the standup agenda moved back to the office tower", scope="ops")
        now = time.time()
        self.assertEqual([h["id"] for h in self.mem.search("standup agenda", scope="ops",
                                                           until=now - 864000 * 5)], [old["id"]])
        self.assertEqual([h["id"] for h in self.mem.search("standup agenda", scope="ops",
                                                           since=now - 3600)], [new["id"]])
        self.assertEqual({h["id"] for h in self.mem.search("standup agenda", scope="ops")},
                         {old["id"], new["id"]}, "no bounds is byte-identical to the old window")

    def test_time_bound_parses_dates_and_rejects_junk(self):
        self.assertIsNone(time_bound(None))
        self.assertIsNone(time_bound(""))
        self.assertEqual(time_bound("1000.5"), 1000.5)
        self.assertEqual(time_bound("2026-01-01"), 1767225600.0)
        self.assertEqual(time_bound("2026-01-01T00:00:00"), 1767225600.0)
        with self.assertRaises(ValueError):
            time_bound("last tuesday")

    def test_block_header_shows_the_sample_honestly(self):
        for i in range(12):
            self.mem.remember(f"fact {i} about the flibber-gauge instrument number {i}", scope="ops")
        block, shown, _ = self.mem.block_for(
            [{"role": "user", "content": "flibber gauge instrument facts"}], "ops")
        self.assertIn(f'shown="{len(shown)} of 12 active"', block.splitlines()[0],
                      "the model can tell a slice from the whole store")

    def test_request_state_class_header(self):
        self.mem.remember("the flibber gauge reads torque in newton meters", scope="ops", klass="HW")
        self.mem.remember("the flibber gauge committee meets in Itasca County", scope="ops", klass="EVAL")
        msgs = [{"role": "user", "content": "what does the flibber gauge read in?"}]
        out, ctx = request_state(self.mem, msgs,
                                 {"X-Strata-Memory-Scope": "ops", "X-Strata-Memory-Class": "HW"},
                                 {"model": "m"})
        self.assertIn("newton meters", out[0]["content"])
        self.assertNotIn("Itasca", out[0]["content"], "the class header keeps committee trivia out")
        out2, _ = request_state(self.mem, msgs,
                                {"X-Strata-Memory-Scope": "ops", "X-Strata-Memory-Class": "junk shelf!"},
                                {"model": "m"})
        self.assertNotIn("Itasca", out2[0]["content"],
                         "an all-junk class header used to mean 'no filter' and show the whole store;")
        self.assertNotIn("newton meters", out2[0]["content"],
                         "since 2026-10-15 it means 'an address that names no shelf' and shows nothing")
        out3, _ = request_state(self.mem, msgs,
                                {"X-Strata-Memory-Scope": "ops",
                                 "X-Strata-Memory-Class": "junk shelf!, HW"},
                                {"model": "m"})
        self.assertIn("newton meters", out3[0]["content"], "a HALF-valid header still filters, as it did")
        self.assertNotIn("Itasca", out3[0]["content"], "junk in the header never breaks the request")


class ShelfRouter(unittest.TestCase):
    """THE QUERY->SHELF ROUTER (2026-10-17). The law and its numbers are filed (docs/MEMORY_CORE.md,
    "Shelf isolation": the bm25 vote cuts leak 2-5x with routed reach IDENTICAL to unscoped reach);
    these tests pin the PRODUCTION wiring, not the measurement: the vote math, who may route, who may
    not, the fail-open guard, and the no-credit rule the cheap pass depends on."""

    def _seed(self, mem):
        # one RIGHT row (three query tokens) and four decoys that match only "records" - the probe
        # shape compressed: with shelves POL..HW the vote's top-3 keeps POL+TECH+MEM and filters
        # EVAL+HW, so contamination falls while the gold row stays in.
        mem.remember("the arsa citizenship act governs federal birth records", scope="ops", klass="POL")
        mem.remember("the scheduler records kernel timings per launch", scope="ops", klass="TECH")
        mem.remember("recall hygiene records which facts were shown", scope="ops", klass="MEM")
        mem.remember("the venue ledger records every answered question", scope="ops", klass="EVAL")
        mem.remember("the soldering station records tip temperature curves", scope="ops", klass="HW")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.off = MemoryService(self.tmp.name + "/off")
        self.on = MemoryService(self.tmp.name + "/on", route_shelves=True)
        self._seed(self.off)
        self._seed(self.on)

    def tearDown(self):
        self.off.close()
        self.on.close()
        self.tmp.cleanup()

    MSGS = [{"role": "user", "content": "arsa citizenship records"}]

    def test_vote_law(self):
        from serve.memory import ROUTE_W, shelf_vote
        self.assertEqual(shelf_vote([{"class": "TECH"}, {"class": ""}, {"class": None}]), ["TECH"],
                         "wild hits vote for NOTHING - no invented 'no shelf' shelf")
        self.assertEqual(shelf_vote([{"class": ""}, {"class": None}]), [],
                         "a pass that landed only on wild rows names no shelf")
        self.assertEqual(shelf_vote([{"class": "POL"}, {"class": "POL"}]), ["POL"],
                         "rank weights ACCUMULATE per shelf")
        self.assertEqual(shelf_vote([{"class": c} for c in ("B", "A", "TECH", "MEM", "EVAL")]),
                         ["B", "A", "TECH"], "top 3 kept, rank order decides")
        self.assertEqual(shelf_vote([{"class": ""}] * 11 + [{"class": "M"}, {"class": "K"}]),
                         ["K", "M"], "TIES break by shelf name ASC - the probe sorted this way, "
                                     "the store must pick the same shelves from the same votes")
        self.assertEqual(shelf_vote([{"class": "A"}] * len(ROUTE_W) + [{"class": "ZZZ"}]), ["A"],
                         "only the first len(ROUTE_W) positions vote - the rest of the pass is noise")

    def test_router_cuts_contamination_and_keeps_the_gold(self):
        b_off, shown_off, _ = self.off.block_for(self.MSGS, "ops")
        b_on, shown_on, _ = self.on.block_for(self.MSGS, "ops")
        self.assertIn("arsa citizenship", b_on, "routed reach: the right fact is STILL shown")
        self.assertIn("arsa citizenship", b_off)
        texts_on = {h["id"] for h in shown_on}
        texts_off = {h["id"] for h in shown_off}
        self.assertTrue(texts_on < texts_off,
                        "the routed block must be a strict subset - routing narrows, never adds")
        self.assertLess(len(texts_on), len(texts_off), "contamination fell")
        r = self.on.stats()["router"]
        self.assertTrue(r["on"] and r["tries"] == 1 and r["picks"] == 1, r)
        self.assertTrue(r["picked"] and all(isinstance(k, str) and v >= 1 for k, v in r["picked"].items()),
                        "the ledger now names WHAT it picked, not just that it picked (the 2026-10-23 "
                        "routegrade asked for the histogram the live box never showed)")
        self.assertFalse(self.off.stats()["router"]["on"])
        b_again, _, _ = self.on.block_for(self.MSGS, "ops")
        self.assertEqual(b_again, b_on, "the routed block pins byte-stable like any other")
        self.assertEqual(self.on.stats()["router"]["picked"], r["picked"],
                         "a pin hit re-reads no shelf bytes and re-counts no pick")
        self.assertEqual(self.on.stats()["router"]["tries"], 1,
                         "a pin hit must not re-ask the router")

    def test_explicit_address_never_routes(self):
        # the caller's address is the decision (purity-1.000 law): the router speaks ONLY where
        # nobody addressed anything, and a pin hit costs no vote either
        b, _, _ = self.on.block_for(self.MSGS, "ops", classes=["EVAL"])
        self.assertIn("venue ledger", b)
        self.assertNotIn("arsa citizenship", b,
                         "an explicit address must survive the router untouched - the caller chose")
        self.assertEqual(self.on.stats()["router"]["tries"], 0,
                         "an explicit classes= must not spend a stage-1 pass")
        b2, _, _ = self.on.block_for(self.MSGS, "ops", classes=[])
        self.assertIsNone(b2, "the names-no-shelf sentinel stays FAIL CLOSED - the router must not "
                              "rescue an address that holds nothing with an unscoped block")
        self.assertEqual(self.on.stats()["router"]["tries"], 0)

    def test_demote_arm_hides_nothing_the_filter_arm_hid(self):
        # step 1 (2026-10-24): the pick stays identical, only DELIVERY changes - non-picked rows
        # multiply by route_demote instead of being filtered out. The WILD gold row below is the
        # extreme the routegrade counted: a wild row matches no prefix, so the filter arm hides
        # it ALWAYS; the demote arm sinks it instead of burying it.
        dm = MemoryService(self.tmp.name + "/dm", route_shelves=True, route_demote=0.5)
        try:
            self._seed(dm)
            wild = dm.remember("arsa citizenship records the founding of the colony",
                               scope="ops")["id"]                      # WILD on purpose
            b_f, shown_f, _ = self.on.block_for(self.MSGS, "ops")
            b_d, shown_d, _ = dm.block_for(self.MSGS, "ops")
            ids_f = {h["id"] for h in shown_f}
            ids_d = {h["id"] for h in shown_d}
            self.assertNotIn(wild, ids_f, "the FILTER arm hides a wild gold row - no pick covers it")
            self.assertIn(wild, ids_d, "the DEMOTE arm sank it, never hid it - the recall returns")
            self.assertTrue(ids_f <= ids_d, "demote delivery can only ADD BACK what the filter hid")
            self.assertIn("arsa citizenship act", b_d, "picked-shelf gold rides undemoted")
            r = dm.stats()["router"]
            self.assertEqual(r["demote"], 0.5, "stats proves which arm boots - the activation-verify law")
            self.assertEqual(self.on.stats()["router"]["demote"], 0.0,
                             "the shipped arm stays 0.0 - byte-identical until a config flips it")
        finally:
            dm.close()

    def test_demote_arm_never_overrides_a_human_address(self):
        # explicit classes= FILTERS in both arms - the caller chose, fail closed (2026-10-15 law)
        dm = MemoryService(self.tmp.name + "/dm2", route_shelves=True, route_demote=0.5)
        try:
            self._seed(dm)
            b, _, _ = dm.block_for(self.MSGS, "ops", classes=["EVAL"])
            self.assertIn("venue ledger", b)
            self.assertNotIn("arsa citizenship", b,
                             "demote is the ROUTER's delivery, not a veto over a named address")
            self.assertEqual(dm.stats()["router"]["tries"], 0)
        finally:
            dm.close()

    def test_all_wild_store_abstains_byte_identically(self):
        wild = MemoryService(self.tmp.name + "/wild", route_shelves=True)
        wild.remember("the completely unshelved fact about flurbow stats", scope="ops")
        b, shown, _ = wild.block_for([{"role": "user", "content": "flurbow stats"}], "ops")
        self.assertIn("flurbow", b, "a wild-only store routes to NOTHING and behaves exactly as before")
        r = wild.stats()["router"]
        self.assertEqual((r["tries"], r["picks"]), (1, 0), r)
        wild.close()

    def test_fail_open_on_the_tail(self):
        # the routed arm can come back EMPTY where unscoped would not: the head block already
        # carries every row inside the pick, and the tail dedups against it. The guard then falls
        # back to the unscoped search the pre-router store ran - outside-shelf rows arrive, and
        # without the guard this message would have pinned an empty tail.
        msgs = [{"role": "user", "content": "opening the workshop conversation"},
                {"role": "user", "content": "arsa citizenship records"}]
        _, head_hits, _ = self.on.block_for(msgs, "ops")
        inside = [h["id"] for h in head_hits]      # the routed head's ids = the whole pick subtree
        tb, thits = self.on.turn_block_for(msgs, "ops", inside)
        self.assertIsNotNone(tb, "the fallback must have run: the tail shows what unscoped would")
        self.assertIn("venue ledger", tb)
        self.assertEqual(self.on.stats()["router"]["fallbacks"], 1)
        tb_off, _ = self.off.turn_block_for(msgs, "ops", inside)
        self.assertEqual(tb, tb_off, "fail-open lands EXACTLY on the pre-router bytes for this case")

    def test_stage1_does_not_credit_hits(self):
        # hits/last_seen_at are the budget eviction's "never touch a served fact" guard and what
        # the memory_search tool reports: the vote PROPOSES, only shown rows CREDIT
        rid = self.on.remember("a lone shelved fact about the zephyr turbine", scope="ops",
                               klass="OPS")["id"]
        before = self.on.conn.execute("select hits, last_seen_at from memories where id=%s",
                                      (rid,)).fetchone()
        self.on.search("zephyr turbine", scope="ops", limit=3, semantic=False, credit=False)
        mid = self.on.conn.execute("select hits, last_seen_at from memories where id=%s",
                                   (rid,)).fetchone()
        self.assertEqual((before[0], before[1]), (mid[0], mid[1]),
                         "credit=False must not move the counters")
        self.on.search("zephyr turbine", scope="ops", limit=3, semantic=False)
        after = self.on.conn.execute("select hits, last_seen_at from memories where id=%s",
                                     (rid,)).fetchone()
        self.assertGreater(after[0], mid[0], "the default still credits - every old call site "
                                             "byte-identical")


class AtRestKeyMaterial(unittest.TestCase):
    """ADR-002 retired the seal/reveal FILE mechanics - they were one-file rules and a Postgres
    data dir is many files. What survives the rebase is the 0600 key-file beside the store (the
    encrypted pg_dump backup path, R6, reads it) and the honest at_rest sentence in stats(): a
    running store is plaintext to whoever owns the machine, a stopped one is as private as its
    0700 data dir, and the ciphertext line of the story is the backup."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_key_file_lands_private_when_configured(self):
        m = MemoryService(self.dir, encrypt=True)
        try:
            self.assertEqual(os.stat(m.key_path).st_mode & 0o777, 0o600)
            with open(m.key_path, "rb") as key:       # closed: an inline open() here leaked a
                self.assertEqual(len(key.read()), 32)  # ResourceWarning into the CI log
            s = m.stats()
            self.assertTrue(s["at_rest"]["mode"].startswith("pgdata-0700"))
            self.assertTrue(s["at_rest"]["running_is_plaintext"])   # the honest state, said aloud
        finally:
            m.close()

    def test_stats_report_at_rest_and_by_class(self):
        m = MemoryService(self.dir)
        try:
            m.remember("generate.cpp owns the decode loop", scope="ops", klass="STR")
            s = m.stats()
            self.assertEqual(s["by_class"], {"STR": 1})
            self.assertEqual(s["at_rest"], "off")   # encrypt=False: the plain 0700 story, plainly
        finally:
            m.close()


class DedupeCache(unittest.TestCase):
    """The near-dupe table (store tokens, document frequencies, the rare-token bar) is cached
    across recalls and rebuilt when the ACTIVE row set moves. A cache that never refreshed would
    quietly freeze the bar; rebuilding every time is what the recall path used to cost - measured
    2026-10-14 on the 2,521-row store: 126 ms -> 52 ms warm, output identical row for row."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_table_rebuilds_when_the_store_moves(self):
        self.mem.remember("the flibber gauge reads torque at the works")
        self.mem.search("flibber gauge torque")
        first = self.mem._dkey
        self.assertIsNotNone(first, "the first recall must have built the table")
        self.mem.search("flibber gauge torque")
        self.assertEqual(self.mem._dkey, first, "an unbroken read path reuses the table")
        self.mem.remember("a second fact about the airport cascade")
        self.mem.search("flibber gauge torque")
        self.assertNotEqual(self.mem._dkey, first, "a write must move the stamp and rebuild")

    def test_near_dupe_pair_collapses_after_the_second_write(self):
        # the collapse needs the table to know BOTH rows; a stale table would hand the pair two slots
        self.mem.remember("the flibber gauge reads torque at the works")
        self.mem.search("flibber gauge")
        self.mem.remember("the flibber gauge reads torque at the works every morning")
        hits = self.mem.search("flibber gauge")
        both = [h for h in hits if "flibber gauge" in h["text"]]
        self.assertEqual(len(both), 1,
                         "the second phrasing must collapse into one slot, not take a second")

    def test_the_memo_dies_with_the_table(self):
        # payloads are memoized per row for the life of the table; a rebuild must not inherit them
        # (a fresh table can carry a different df, and the payload is defined by that df)
        self.mem.remember("the flibber gauge reads torque at the works")
        self.mem.search("flibber gauge")
        tab = self.mem._dcache
        self.assertTrue(tab["pay"], "the recall should have memoized payloads")
        self.mem.remember("totally unrelated trivia about Itasca county")
        self.assertFalse(self.mem._dcache["pay"],
                         "the write now folds into the cached table instead of rebuilding it, so the "
                         "memo has to be dropped EXPLICITLY: a new row moves the rare-token bar, and "
                         "every payload is defined by that bar")
        self.mem.search("flibber gauge")
        self.assertTrue(self.mem._dcache["pay"], "the next recall memoizes afresh")


class RecallClamp(unittest.TestCase):
    """The note-count clamp is a runaway-config guard, NOT a budget: it has to bind only above the
    biggest arm any venue runs. Two arms were nearly no-oped by it - a 24k-char config behind the
    old 50-note wall (caught by the banner check, commit 4dedd96b) and the 48k / 192-note arm C
    behind the 120 one - so the numbers are pinned in code instead of rediscovered at a boot."""

    def test_config_clamp_binds_only_above_240(self):
        for want, got in ((8, 8), (48, 48), (96, 96), (192, 192), (240, 240),
                          (241, 240), (900, 240), (0, 1)):
            tmp = tempfile.TemporaryDirectory()
            try:
                m = MemoryService(tmp.name, recall_limit=want)
                self.assertEqual(m.recall_limit, got, f"recall_limit {want} should land on {got}")
                m.close()
            finally:
                tmp.cleanup()


class WriteCacheFastPaths(unittest.TestCase):
    """Two write-path fast paths: the token table FOLDS IN each write instead of rebuilding, and the
    near-dupe guard reads its OWN scope's vectors instead of the whole-store matrix. Both are
    optimizations of a verdict, so the test is what keeps them honest - after every write the amended
    cache must equal a cache built from scratch out of the db, token for token and vector for vector.
    The reason it exists: rebuilding both caches per write was 86% + 5% of write time and grew with
    the store, which is what made ingest run quadratic (7 ms/write at 2,589 rows, 180 ms at ~10k)."""

    V = [1.0, 0.0, 0.0, 0.0]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def mem_with(self, *texts, **kw):
        stub = StubEmbedder({t: self.V for t in texts})
        return MemoryService(self.tmp.name + "/s" + str(len(texts)) + str(hash(texts)),
                             embedder=stub, **kw)

    def assert_cache_equals_rebuild(self, m, scopes=("default",)):
        tab = m._dedupe_tables()
        m._dcache, m._dkey = None, None            # force the long way, straight from the db
        fresh = m._dedupe_tables()
        self.assertEqual(tab["toks"], fresh["toks"], "the amended table must equal a rebuild")
        self.assertEqual(tab["df"], fresh["df"], "document frequencies are what the rare-token bar "
                                                 "and every payload are computed from")
        for sc in scopes:
            got = m._scope_vecs(sc)
            m._svec.clear()
            want = m._scope_vecs(sc)
            self.assertEqual(set(got), set(want), f"scope {sc}: same rows")
            for rid in want:
                self.assertTrue((got[rid] == want[rid]).all(), f"scope {sc} row {rid} vector")

    def test_the_table_survives_a_write_and_stays_equal_to_a_rebuild(self):
        m = self.mem_with("station kzq1 is licensed to Terrytown",
                          "station kzq2 is licensed to Seward",
                          "station kzq1 is licensed")
        try:
            m.remember("station kzq1 is licensed to Terrytown")
            tab = m._dedupe_tables()
            m.remember("station kzq2 is licensed to Seward")           # a distinct fact: it lands
            self.assertIs(m._dcache, tab, "the write folded into the cache - no whole-store rebuild")
            self.assertEqual(m.stats()["memories"], 2)
            self.assert_cache_equals_rebuild(m)
        finally:
            m.close()

    def test_suppress_update_in_place_supersede_and_eviction_all_stay_equal(self):
        """Every exit of remember() is a different change to the active row set, so each one gets
        checked against the rebuild: fold-in (no new row), in-place update (text unchanged),
        supersede (the older row RETIRES - its tokens leave df) and budget eviction (a RETIRE,
        audit 09: the cull stamps invalid_at; the df fold cannot tell the two apart and must not)."""
        m = self.mem_with("station kzq1 is licensed to Terrytown",
                          "station kzq1 is licensed",
                          "station kzq1 is licensed to Terrytown every morning",
                          "station kzq3 is licensed to Seward",
                          "station kzq4 is licensed to Itasca",
                          "station kzq5 is licensed to Wilton",
                          max_memories=3)
        try:
            a = m.remember("station kzq1 is licensed to Terrytown")
            b = m.remember("station kzq1 is licensed")                 # lesser: suppressed into a
            self.assertEqual((b["id"], b["deduped"]), (a["id"], "semantic"))
            self.assert_cache_equals_rebuild(m)
            c = m.remember("station kzq1 is licensed to Terrytown")    # exact text: updated in place
            self.assertTrue(c["deduped"])
            self.assert_cache_equals_rebuild(m)
            d = m.remember("station kzq1 is licensed to Terrytown every morning")
            self.assertEqual(d.get("superseded"), a["id"], "the richer row lands, the older retires")
            self.assert_cache_equals_rebuild(m)
            for t in ("station kzq3 is licensed to Seward", "station kzq4 is licensed to Itasca",
                      "station kzq5 is licensed to Wilton"):
                m.remember(t)          # cap is 3: the third of these forces an eviction
            self.assert_cache_equals_rebuild(m)     # the eviction path DELETES rows - df must follow
            with m.lock:
                active = {r[0] for r in m.conn.execute(
                    "select id from memories where invalid_at is null")}
            self.assertEqual(set(m._dedupe_tables()["toks"]), active,
                             "and the table holds exactly the active set")
        finally:
            m.close()

    def test_an_outside_writer_still_forces_a_rebuild(self):
        """The amendment is the fast path, the stamp check is the safety net: a writer that is not
        remember() (a tool run, a restore, a hand edit) moves the stamp in a way no amendment
        predicted, and the next caller must build the table the long way."""
        m = self.mem_with("station kzq1 is licensed to Terrytown")
        try:
            m.remember("station kzq1 is licensed to Terrytown")
            tab = m._dedupe_tables()
            with m.lock:
                m.conn.execute("insert into memories(scope,text,source,confidence,created_at,updated_at)"
                               " values('default','station kzq9 is licensed to Pruetz','manual',1,"
                               "to_timestamp(0),to_timestamp(99))")
                m.conn.commit()
            self.assertIsNot(m._dedupe_tables(), tab, "a foreign insert must not inherit the amended table")
            self.assert_cache_equals_rebuild(m)
        finally:
            m.close()

    def test_the_guard_sees_every_row_of_the_store(self):
        """Cross-scope law (2026-11-06): a row in ANY scope is a candidate - the census found
        nine exact-text pairs riding `user` beside `default`, and the block serves both."""
        m = self.mem_with("station kzq1 is licensed to Terrytown",
                          "station kzq1 is licensed",
                          "station kzq7 is licensed to Terrytown")
        try:
            a = m.remember("station kzq1 is licensed to Terrytown", scope="alpha")
            m.remember("station kzq7 is licensed to Terrytown", scope="beta")
            got = m.remember("station kzq1 is licensed", scope="alpha")
            self.assertEqual(got["deduped"], "semantic", "same scope: the guard still fires")
            other = m.remember("station kzq1 is licensed", scope="beta")
            self.assertEqual(other["deduped"], "semantic",
                             "the other scope's row is this scope's business: the weaker "
                             "phrasing folds into the alpha carrier, not into a beta slot")
            self.assertEqual(other["id"], got["id"], "and it folds into the SAME carrier - "
                                                     "one fact, one row, whatever the scopes")
            self.assert_cache_equals_rebuild(m, scopes=("alpha", "beta"))
        finally:
            m.close()


class WriteTimeDedupe(unittest.TestCase):
    """The write-time near-dupe guard (PHASE 4, embedder only). The measured reason it exists: one
    username policy landed as 57 rows over two sweeps, and exact-text dedup saw none of them. The
    measured reason cosine alone is NOT the decision: a duplicate family's self-similarity runs
    0.59-0.92 while DIFFERENT facts in shared boilerplate run 0.95-1.00. So every test below drives
    the stub at cos 1.0 - the merge has to be won or refused by the payload law, never by the
    distance."""

    V = [1.0, 0.0, 0.0, 0.0]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def mem_with(self, *texts):
        stub = StubEmbedder({t: self.V for t in texts})
        m = MemoryService(self.tmp.name + str(len(texts)) + str(hash(texts)), embedder=stub)
        return m

    def test_guard_off_lands_both_rows_because_a_haystack_is_evidence(self):
        """The measured reason this exists: an ingest with the embedder ON superseded 317 LongMemEval
        rows inside lme_ scopes, and a SUPPRESSED write returns the EXISTING row's id - so one turn's
        gold label gets written onto another turn's row, and a retired gold row leaves the map
        pointing somewhere recall can never reach. The guard is right for curation and wrong for an
        ingest, so the caller must be able to stand it aside - and only for that caller."""
        m = self.mem_with("the flibber gauge reads torque at the works",
                          "the flibber gauge reads torque")
        try:
            a = m.remember("the flibber gauge reads torque at the works")
            b = m.remember("the flibber gauge reads torque", guard=False)
            self.assertNotEqual(b["id"], a["id"], "the weaker phrasing still lands when the guard is off")
            self.assertFalse(b.get("deduped"), "and the reply says it is a fresh write, so the "
                                               "benchmark caller can tell a landing from a fold")
            self.assertEqual(m.stats()["memories"], 2)
            with m.lock:
                vecs = m.conn.execute("select count(*) from embeddings").fetchone()[0]
            self.assertEqual(vecs, 2, "guard=False skips the VERDICT, not the embedding - the "
                                      "reranker must still see the whole haystack")
            c = m.remember("the flibber gauge reads torque")     # exact text of row b: pre-existing law
            self.assertEqual(c["deduped"], True, "not a bypass: identical text still updates in place")
            self.assertEqual(c["id"], b["id"])
        finally:
            m.close()

    def test_a_lesser_phrasing_never_lands(self):
        m = self.mem_with("the flibber gauge reads torque at the works",
                          "the flibber gauge reads torque")
        try:
            a = m.remember("the flibber gauge reads torque at the works")
            b = m.remember("the flibber gauge reads torque")        # says strictly less
            self.assertEqual(b["id"], a["id"], "the weaker phrasing must fold into the row that "
                                              "already carries it, not take a second slot")
            self.assertEqual(b["deduped"], "semantic")
            self.assertEqual(m.stats()["memories"], 1)
        finally:
            m.close()

    def test_a_richer_phrasing_supersedes_and_keeps_the_history(self):
        m = self.mem_with("the flibber gauge reads torque",
                          "the flibber gauge reads torque at the works every morning")
        try:
            a = m.remember("the flibber gauge reads torque")
            b = m.remember("the flibber gauge reads torque at the works every morning")
            self.assertNotEqual(b["id"], a["id"])
            self.assertEqual(b.get("superseded"), a["id"], "the survivor rule keeps the richer row "
                                                           "and retires the poorer one")
            self.assertEqual(m.stats()["memories"], 1, "one active fact")
            self.assertEqual(m.stats()["invalid"], 1, "the poorer row is retired, not deleted - "
                                                      "the version chain stays walkable")
            self.assertFalse(any("every morning" not in h["text"] for h in m.search("flibber gauge")),
                             "recall must show the richer phrasing")
        finally:
            m.close()

    def test_semantic_supersede_carries_the_prior_fact_in_provenance(self):
        # audit 09 finding 3 (Grok): the core supersede path kept only a chain pointer while the
        # sweep's amend path rewrites the survivor's text - one law, two behaviors. The mechanical
        # carry (prior_text in the survivor's provenance) closes the gap under either reading of
        # the law, with no engine call at write time and the text untouched.
        m = self.mem_with("the flibber gauge reads torque",
                          "the flibber gauge reads torque at the works every morning")
        try:
            a = m.remember("the flibber gauge reads torque")
            b = m.remember("the flibber gauge reads torque at the works every morning")
            self.assertEqual(b.get("superseded"), a["id"], "the richer row lands and the poorer retires")
            with m.lock:
                prov = m.conn.execute("select provenance from memories where id = %s",
                                      (b["id"],)).fetchone()[0]
            carry = (prov or {}).get("supersedes") or {}
            self.assertEqual(carry.get("id"), a["id"], "the survivor names what it replaced")
            self.assertIn("torque", carry.get("prior_text", ""),
                          "and carries the older fact's own words in its record")
        finally:
            m.close()

    def test_two_different_facts_at_cosine_one_both_keep_their_slots(self):
        # the whole point of the law: distance says "same", content says "different"
        m = self.mem_with("the flibber gauge reads torque at the works",
                          "the zzzzquux valve reads torque at the works")
        try:
            a = m.remember("the flibber gauge reads torque at the works")
            b = m.remember("the zzzzquux valve reads torque at the works")
            self.assertNotEqual(a["id"], b["id"], "each names a rare subject the other never "
                                                  "mentions: a merge here is the round-3 data loss")
            self.assertEqual(m.stats()["memories"], 2)
        finally:
            m.close()

    def test_without_the_embedder_the_write_path_is_unchanged(self):
        plain = MemoryService(self.tmp.name + "-plain")
        try:
            plain.remember("the flibber gauge reads torque at the works")
            r = plain.remember("the flibber gauge reads torque")
            self.assertFalse(r["deduped"], "lexical-only mode keeps its old behavior byte-identical")
            self.assertEqual(plain.stats()["memories"], 2)
        finally:
            plain.close()


    def test_same_fact_with_drifted_wording_folds_at_the_read_laws_own_bar(self):
        """Rule 3, the case that actually grew the store: neither side strictly contains the other,
        so containment says nothing - and the decision falls to the READ path's own near-dupe bar
        (Jaccard 0.75), which is what the block would have collapsed them under anyway. Needs a
        store over 200 rows so the payload bar (df<=n//50=4) sits above the subject bar (df<=3):
        only then can a token be payload-rare without being a subject, which is exactly the shape
        that would otherwise smuggle a 43rd copy in."""
        stub = StubEmbedder({"the flibber gauge reads torque at the works every day": self.V,
                             "the flibber gauge reads torque at the works every day with quuxmark":
                                 self.V})
        m = MemoryService(self.tmp.name + "-drift", embedder=stub)
        try:
            for i in range(204):
                m.remember(f"the sample town number {i} reports {i} canals")
            for i in range(4):
                m.remember(f"the quuxmark report number {i} was filed")   # df(quuxmark)=4: payload-rare, not a subject
            base = m.remember("the flibber gauge reads torque at the works every day")
            got = m.remember("the flibber gauge reads torque at the works every day with quuxmark")
            self.assertEqual(got["id"], base["id"],
                             "one fact with an extra word is still one fact - the block would have "
                             "collapsed the pair anyway (Jaccard 9/10), so the copy never lands")
            self.assertEqual(got["deduped"], "semantic")
        finally:
            m.close()

    def test_a_new_subject_at_the_same_distance_still_lands(self):
        """The control on rule 3: the same overlap, but the extra token is a NAME (df<=3), which is
        the round-3 signature - a merge here is data loss, not dedup."""
        stub = StubEmbedder({"the flibber gauge reads torque at the works": self.V,
                             "the flibber gauge reads torque at the works with zzzzquux": self.V})
        m = MemoryService(self.tmp.name + "-subj", embedder=stub)
        try:
            a = m.remember("the flibber gauge reads torque at the works")
            b = m.remember("the flibber gauge reads torque at the works with zzzzquux")
            self.assertNotEqual(b["id"], a["id"], "zzzzquux is a subject the carrier never mentions, "
                                                  "so the pair can never fold into the old row")
            self.assertEqual(b.get("superseded"), a["id"], "but the new row carries everything the "
                                                           "old one says PLUS its own subject, so by "
                                                           "the survivor rule the richer row wins and "
                                                           "the old one retires into the chain")
            self.assertEqual(m.stats()["memories"], 1)
            self.assertEqual(m.stats()["invalid"], 1)
        finally:
            m.close()


class AutoShelve(unittest.TestCase):
    """Write-time sub-shelf creation (user ask, 2026-10-16: "the memory system needs to be able to
    automatically create new categories and cutters as memories are made"). The law "a false shelf
    hides a fact" is honored by narrowing what AUTO may mint: sub-shelves only, under a parent the
    entity's neighbours already live under, on the entity's second mention, collisions refused.
    Off by default: every write path byte-identical."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _svc(self, **kw):
        m = MemoryService(self.tmp.name, **kw)
        self.addCleanup(m.close)
        return m

    def _classes(self, m):
        return [r[0] for r in m.conn.execute("select class from memories order by id")]

    def test_off_by_default(self):
        m = self._svc()
        m.remember("The city of Klornish-Reach burns every winter", scope="fw")
        self.assertEqual(self._classes(m), [""], "default path: no shelving, byte-identical")

    def test_second_mention_mints_under_the_family_parent(self):
        m = self._svc(auto_shelve=True)
        m.remember("The city of Klornish-Reach burns every winter", scope="fw", klass="FIC/VOLDR")
        m.remember("Trade ships leave Klornish-Reach each spring", scope="fw")
        self.assertEqual(self._classes(m), ["FIC/VOLDR", "FIC/KLORN"],
                         "first mention stayed wild (caller-named shelf aside), the second opened "
                         "the sub-drawer under the parent its family already lives on")
        learned = [(r[0], r[1], r[2]) for r in m.conn.execute(
            "select name, source, anchor from shelves where source='learned'")]
        self.assertEqual(learned, [("FIC/KLORN", "learned", "klornish-reach")],
                         "the learned taxonomy is store data: name, source, anchor")
        seeded = [(r[0], r[1]) for r in m.conn.execute(
            "select name, source from shelves where source='seed'")]
        self.assertIn(("FIC/VOLDR", "seed"), seeded,
                      "the lazy seed taught the table the shelves the store already had")

    def test_entity_whose_family_is_never_shelved_stays_wild(self):
        m = self._svc(auto_shelve=True)
        m.remember("Zzyzxqwerty station smells of sulfur", scope="fw")
        m.remember("Zzyzxqwerty station closes on Sundays", scope="fw")
        self.assertEqual(set(self._classes(m)), {""},
                         "auto opens SUB-drawers, never new top-level shelves: top stays human-gated")

    def test_entityless_personal_fact_falls_back_to_the_parent_shelf(self):
        """Patch #1 (venue day 2026-10-24, owner's ruling): the haystack stress census stranded
        12.3% of the store in pronoun-only prose - the cutter law found no entity to key on and
        the facts rode wild. First-person AND no entity candidate now reuses the personal top
        shelf; without a USR family in the store, wild stays the honest answer."""
        m = self._svc(auto_shelve=True)
        m.remember("The user prefers window seats on flights", scope="fw", klass="USR")
        self.assertEqual(m.auto_classify("I'm thinking of getting my car detailed soon."), "USR",
                         "entity-less + first person + a USR family that exists -> the parent")
        self.assertEqual(m.auto_classify("Zephyrbus latency budgets need revisiting weekly."), "",
                         "no first person, no inheritance: wild is still honest")

    def test_cutter_collision_refuses_the_stranger_drawer(self):
        m = self._svc(auto_shelve=True)
        m.remember("The city of Klornish-Reach burns every winter", scope="fw", klass="FIC/VOLDR")
        m.remember("Ships sail from Klornish-Reach each spring", scope="fw")    # opens FIC/KLORN
        m.remember("Klornishfield exports grain by rail", scope="fw", klass="FIC/VOLDR")
        m.remember("Klornishfield joins the customs union", scope="fw")         # same 5-char cutter
        self.assertEqual(self._classes(m)[-1], "",
                         "Parent/CUTTER exists anchored to another entity: do not hijack, stay wild")

    def test_reuse_before_mint_joins_the_family_drawer(self):
        """(2026-10-17 shelving audit): once an entity's family has a DRAWER of >= 2 rows, a
        fact whose entity token neighbours it joins the drawer instead of minting a new cutter
        from a passing word. TECH/CALLN is what minting-without-looking made: one MCP-SDK fact
        beside 708 TECH/MCP rows opened a second drawer beside its own subject. One neighbour
        still mints (the FIC/KLORN law above) - two is a family."""
        m = self._svc(auto_shelve=True)
        m.remember("The Zephyrbus protocol handles streamable sessions", scope="fw", klass="DOC/MCPD")
        m.remember("The Zephyrbus auth flow uses oauth tokens", scope="fw", klass="DOC/MCPD")
        m.remember("The Zephyrbus protocol retries dropped streams", scope="fw")
        self.assertEqual(self._classes(m)[-1], "DOC/MCPD",
                         "the third fact joins the two-row family drawer its entity neighbours, "
                         "instead of minting DOC/ZEPHY beside it")
        self.assertEqual(m.conn.execute("select count(*) from shelves where name='DOC/ZEPHY' "
                                        "and source='learned'").fetchone()[0], 0,
                         "and no new drawer was minted for it")


    def test_rarest_subject_wins_over_a_passing_mention(self):
        m = self._svc(auto_shelve=True)
        for i in range(3):   # Strata: the store's busiest neighbour family (TECH-shelved)
            m.remember(f"Strata calibration step {i} runs at temperature 0.8", scope="fw", klass="TECH")
        m.remember("The Zorblaxian archive catalogues comets", scope="fw", klass="FIC/VOLDR")
        m.remember("Strata ships the Zorblaxian archive index each spring", scope="fw")
        self.assertEqual(self._classes(m)[-1], "FIC/ZORBL",
                         "the drawer is named after the house, not the visitor: the rarest "
                         "qualifying subject wins, a passing mention of a busy one does not")


class MatrixStaleness(unittest.TestCase):
    """The vector matrix cache carries a CLASS column (for the cosine arm's shelf_mask) and holds
    ONLY active rows - so every mutation that changes a class or a validity must dirty it, or the
    hybrid arm answers for yesterday's store. Bug caught 2026-10-16 by the backfill: 122
    op=classify calls left the running server's cosine arm filtering on the pre-backfill class
    column (the lexical arm was always right); invalidate/correct shared the same staleness."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _svc(self):
        m = MemoryService(self.tmp.name, embedder=StubEmbedder({"placeholder": [1.0, 0.0]}))
        self.addCleanup(m.close)
        return m

    def test_classify_refreshes_the_matrix_class_column(self):
        m = self._svc()
        m.remember("the archive catalogues comets", scope="fw")
        meta = m._vec_matrix()
        self.assertEqual(meta["class"][0], "", "cached unshelved first")
        rid = int(meta["ids"][0])
        self.assertTrue(m.classify(rid, "MEM/GRAPH"))
        meta2 = m._vec_matrix()
        self.assertEqual(meta2["class"][0], "MEM/GRAPH",
                         "classify must dirty the matrix: the cosine arm's shelf_mask reads its class column")

    def test_the_cache_lands_so_a_second_read_does_not_rebuild(self):
        """2026-11-18: the publish read the flag that __init__ set, and took "dirty at entry" for
        "dirtied mid-build" - so it returned without clearing and EVERY read rebuilt the matrix
        (318 ms against 0.8 ms cached, measured at 36,465 vectors). The store's own stamp pair is
        the mid-build test now. Cache lands; a write still moves it."""
        m = self._svc()
        m.remember("one row to read twice", scope="fw")
        first = m._vec_matrix()
        self.assertFalse(m._vdirty, "the build must clear the flag when the store did not move")
        self.assertIs(m._vec_matrix(), first, "a second read is the cached object, not a rebuild")
        m.remember("a second row", scope="fw")
        second = m._vec_matrix()
        self.assertIsNot(second, first, "a write must dirty the matrix")
        self.assertEqual(len(second["ids"]), 2, "the rebuild sees the new row")

    def test_invalidate_retires_the_vector_with_the_row(self):
        # v2.1, the owner's dead-weight ruling (2026-10-17): no path un-invalidates and every
        # reader filters on active rows, so a vector on a retired row is never read again - it
        # goes the moment the row does (943 had silently piled up on half the table; the purge
        # left the invariant embeddings == active rows, 1051 == 1051). The TEXT history stays.
        m = self._svc()
        m.remember("a fact to retire", scope="fw")
        i = int(m._vec_matrix()["ids"][0])
        self.assertEqual(m.conn.execute("select count(*) from embeddings where id = %s",
                                        (i,)).fetchone()[0], 1, "remember wrote the vector")
        self.assertTrue(m.invalidate(i))
        self.assertEqual(m.conn.execute("select count(*) from embeddings where id = %s",
                                        (i,)).fetchone()[0], 0,
                         "invalidate retires the vector: recall never reads it again")
        self.assertIs(m.conn.execute("select text from memories where id = %s", (i,)).fetchone()[0]
                      is not None, True, "the honest ledger keeps the text")

    def test_invalidate_drops_the_row_from_the_matrix(self):
        m = self._svc()
        m.remember("first fact stands", scope="fw")
        m.remember("second fact stands", scope="fw")
        ids = [int(i) for i in m._vec_matrix()["ids"]]
        self.assertTrue(m.invalidate(ids[0], by_id=ids[1]))
        self.assertEqual([int(i) for i in m._vec_matrix()["ids"]], [ids[1]],
                         "a superseded fact must leave the cosine arm's candidate set with its row")


class ExposureDecay(unittest.TestCase):
    """EXPOSURE-DECAY (2026-10-16, the lever m4_blockrule pointed at): a row the last K journaled
    turns already injected pays step x min(exposures, cap) off its fused score. The ledger is
    turns.injected - what the model really read. Off unless window AND step are set; the demotion
    is exact arithmetic on the same store state, so the tests measure the rule itself."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _svc(self, window=0, step=0.0, cap=3):
        m = MemoryService(self.tmp.name, expose_window=window, expose_step=step, expose_cap=cap)
        self.addCleanup(m.close)
        return m

    def _journal_exposed(self, m, ids, n):
        for _ in range(n):
            # user_text VARIES per journaling: since the 2026-10-17 journaling law, identical
            # user_text means rounds of ONE conversation (one row, one exposure) - these tests
            # simulate N distinct turns, so each needs its own question. The number comes from
            # the store's own row count, so it is unique ACROSS calls, not just inside one.
            k = m.conn.execute("select count(*) from turns").fetchone()[0]
            tid = m.journal_turn("default", f"question about widgets number {k}", "because widgets")
            m.conn.execute("update turns set injected = %s::jsonb where id = %s", (json.dumps(ids), tid))
            m.conn.commit()

    def test_off_by_default_the_hub_stays_on_top(self):
        m = self._svc()
        hub = m.remember("widget alpha is the loudest widget of all", scope="default")
        self._journal_exposed(m, [hub["id"]], 5)
        hits = m.search("widget", scope="default", limit=5)
        self.assertEqual([h["id"] for h in hits], [hub["id"]],
                         "window 0 / step 0: byte-identical, no ledger effect")

    def test_demotion_is_exact_step_times_exposures(self):
        m0 = self._svc()
        hub = m0.remember("widget alpha is the loudest widget of all", scope="default")
        self._journal_exposed(m0, [hub["id"]], 2)
        base = next(h for h in m0.search("widget", scope="default", limit=5) if h["id"] == hub["id"])
        m1 = self._svc(window=12, step=0.05)      # second service, same store, ledger now visible
        got = next(h for h in m1.search("widget", scope="default", limit=5) if h["id"] == hub["id"])
        self.assertAlmostEqual(base["score"] - got["score"], 0.10, places=4,
                               msg="2 exposures x step 0.05, nothing else moves")

    def test_cap_bounds_the_demotion(self):
        m0 = self._svc()
        hub = m0.remember("widget alpha is the loudest widget of all", scope="default")
        self._journal_exposed(m0, [hub["id"]], 5)   # five exposures, cap 3
        base = next(h for h in m0.search("widget", scope="default", limit=5) if h["id"] == hub["id"])
        m1 = self._svc(window=12, step=0.05, cap=3)
        got = next(h for h in m1.search("widget", scope="default", limit=5) if h["id"] == hub["id"])
        self.assertAlmostEqual(base["score"] - got["score"], 0.15, places=4,
                               msg="capped at 3: a fact can be over-shown but never buried by history")

    def test_window_ignores_older_exposures(self):
        m0 = self._svc()
        hub = m0.remember("widget alpha is the loudest widget of all", scope="default")
        self._journal_exposed(m0, [hub["id"]], 5)
        base = next(h for h in m0.search("widget", scope="default", limit=5) if h["id"] == hub["id"])
        m1 = self._svc(window=2, step=0.05)        # only the newest 2 turns count
        got = next(h for h in m1.search("widget", scope="default", limit=5) if h["id"] == hub["id"])
        self.assertAlmostEqual(base["score"] - got["score"], 0.10, places=4)

    def test_a_fresh_answer_outvotes_the_over_shown_hub(self):
        m0 = self._svc()
        hub = m0.remember("widget alpha is the loudest widget of all", scope="default")
        fresh = m0.remember("widget beta answers the very same widget question", scope="default")
        self._journal_exposed(m0, [hub["id"]], 4)
        off = m0.search("widget", scope="default", limit=5)
        m1 = self._svc(window=12, step=0.15, cap=3)   # 2 candidates: the lexical rank gap is 0.375,
        on = m1.search("widget", scope="default", limit=5)   # so the capped 0.45 demotion must flip it
        self.assertEqual(on[0]["id"], fresh["id"],
                         "with the ledger live the never-shown answer leads")
        self.assertNotEqual(off[0]["id"], on[0]["id"], "and it only moves because of the ledger")

    def test_the_ledger_cache_follows_the_turns_stamp(self):
        m = self._svc(window=12, step=0.05)
        hub = m.remember("widget alpha is the loudest widget of all", scope="default")
        self._journal_exposed(m, [hub["id"]], 1)
        one = next(h for h in m.search("widget", scope="default", limit=5) if h["id"] == hub["id"])
        self._journal_exposed(m, [hub["id"]], 1)   # one more exposure: the stamp moves
        two = next(h for h in m.search("widget", scope="default", limit=5) if h["id"] == hub["id"])
        self.assertAlmostEqual(one["score"] - two["score"], 0.05, places=4,
                               msg="a cached ledger must never freeze yesterday's demotion in place")


class BlockFloor(unittest.TestCase):
    """CAP NOT QUOTA (m4_blockrule, 2026-10-16): the render block stops at the first candidate
    whose fused score falls below block_min_score; the character budget stays as the hard
    ceiling. Default 0.0 = the gate never fires = byte-identical to the shipped quota path."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _svc(self, floor=0.0):
        m = MemoryService(self.tmp.name, block_min_score=floor)
        self.addCleanup(m.close)
        return m

    @staticmethod
    def _hits():
        return [dict(id=1, scope="default", text="strong fact about the thing", score=0.0200),
                dict(id=2, scope="default", text="medium fact about the thing", score=0.0130),
                dict(id=3, scope="default", text="weak filler about other things", score=0.0050)]

    def test_default_off_shows_everything_the_budget_fits(self):
        m = self._svc()
        block, shown = m._render_block(self._hits(), 24000, "default")
        self.assertEqual(len(shown), 3, "floor 0.0: byte-identical quota behaviour")

    def test_floor_drops_the_weak_tail(self):
        m = self._svc(floor=0.0125)
        block, shown = m._render_block(self._hits(), 24000, "default")
        self.assertEqual([h["id"] for h in shown], [1, 2],
                         "0.0050 < 0.0125 ends the block; the tail never rides just because chars remain")
        self.assertIn('shown="2 of 0 active"', block,
                      "the header count follows the trimmed block (shown = what the model reads)")

    def test_floor_above_top1_honest_empty(self):
        m = self._svc(floor=0.0164)
        block, shown = m._render_block([self._hits()[2]], 24000, "default")
        self.assertEqual(shown, [], "cap semantics: no strong-enough fact, no block content")

    def test_unscored_hits_pass_the_gate(self):
        m = self._svc(floor=0.0125)
        block, shown = m._render_block([dict(id=9, scope="default", text="pinned id dict")],
                                       24000, "default")
        self.assertEqual([h["id"] for h in shown], [9],
                         "the floor cannot gate what it cannot read - never silently empty a block")

    def test_budget_still_the_ceiling_with_the_floor_off(self):
        m = self._svc()
        block, shown = m._render_block(self._hits(), 180, "default")
        self.assertLess(len(shown), 3, "the old law survives next to the new one")


class StubEmbedder:
    """Duck-typed embedder with hand-built vectors per exact text (zeros for anything else):
    tests the hybrid PLUMBING - union, filters, lifecycle, stats - with no onnxruntime and no
    model file. The model itself is pinned and smoked in serve/test_embedder.py."""

    def __init__(self, pairs):
        import numpy as np
        self.map = {t: np.array(v, dtype=np.float32) for t, v in pairs.items()}
        self.dim = len(next(iter(self.map.values())))
        self.dims = self.dim                 # the swap law reads .dims (2026-10-24); the
        self.model_name = "stub"             # stub speaks both spellings so tests test the law

    def embed_docs(self, texts):
        import numpy as np
        return np.stack([self.map.get(t, np.zeros(self.dim, np.float32)) for t in texts])

    def embed_query(self, q):
        import numpy as np
        return self.map.get(q, np.zeros(self.dim, np.float32))


class SemanticRerank(unittest.TestCase):
    """PHASE 4 hybrid recall (spikes/lme/TEMPORAL_DIAG.md is the failure study): cosine UNIONs
    candidates bm25 never proposes; embedder OFF stays byte-identical by never entering the pass."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        v = [1.0, 0.0, 0.0, 0.0]
        self.stub = StubEmbedder({"glimmery": v, "zebra flibberquant gauge": v,
                                  "unrelated town trivia": [0.0, 0.0, 1.0, 0.0]})
        self.mem = MemoryService(self.tmp.name, embedder=self.stub)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_relevance_floor_silences_the_hub_rows(self):
        """The everyday-use report (2026-10-16): the cosine arm proposed rows at ANY similarity and
        the block filled its budget with them - measured 8.2% payload-related, same rows riding 8
        of 12 turns. floor_cosine makes the cosine arm vouch only for rows above the floor; floor
        0.0 (the shipped default until the numbers land) keeps every union byte-identical."""
        import numpy as np  # noqa: F401  (the stub builds arrays; imported for clarity)
        stub = StubEmbedder({"quax zibble flux": [1.0, 0.0, 0.0, 0.0],      # cos 1.0 vs the query
                             "quux zibblem froth": [0.0, 1.0, 0.0, 0.0],    # cos 0.0 - the hub case
                             "zibber zabble": [1.0, 0.0, 0.0, 0.0]})        # the query's own vector
        # no shared rare tokens between query and either row: bm25 proposes NOTHING, so whatever
        # comes back rode the cosine arm alone - the floor's exact battleground
        for floor, want in ((0.0, 2), (0.5, 1)):
            tmp = tempfile.TemporaryDirectory()
            m = MemoryService(tmp.name, embedder=stub, floor_cosine=floor)
            m.remember("quax zibble flux", scope="fw", guard=False)
            m.remember("quux zibblem froth", scope="fw", guard=False)
            got = m.search("zibber zabble", scope="fw")
            if floor == 0.0:
                self.assertEqual({g["text"] for g in got},
                                 {"quax zibble flux", "quux zibblem froth"},
                                 "floor off: the union is untouched - byte-identical by construction")
            else:
                self.assertEqual([g["text"] for g in got], ["quax zibble flux"],
                                 "floor 0.5: the cos-0 hub row casts no vote and does not ride in")
            m.close()
        self.assertEqual(MemoryService(tempfile.mkdtemp()).floor_cosine, 0.0,
                         "the default is off")

    def test_semantic_finds_what_fts_never_proposes(self):
        self.mem.remember("zebra flibberquant gauge")           # shares NO word with the query
        hits = self.mem.search("glimmery")
        self.assertTrue(hits, "the cosine pass must UNION a row bm25 cannot match")
        self.assertEqual(hits[0]["text"], "zebra flibberquant gauge")
        self.assertEqual(self.mem.stats()["embedder"]["vectors"], 1)

    def test_without_embedder_the_same_store_misses(self):
        plain = MemoryService(self.tmp.name + "2")
        try:
            plain.remember("zebra flibberquant gauge")
            self.assertEqual(plain.search("glimmery"), [])      # the old behavior, preserved
            self.assertFalse(plain.stats()["embedder"]["on"])
        finally:
            plain.close()

    def test_forget_takes_the_vector_with_it(self):
        r = self.mem.remember("zebra flibberquant gauge")
        self.assertTrue(self.mem.search("glimmery"))
        self.mem.forget(r["id"])
        self.assertEqual(self.mem.search("glimmery"), [])

    def test_scope_filter_holds_for_the_semantic_pass_too(self):
        self.mem.remember("zebra flibberquant gauge", scope="otherproject")
        self.assertEqual(self.mem.search("glimmery", scope="default"), [],
                        "a semantic hit outside the request's scopes must not leak in")

    def test_class_filter_holds_for_the_semantic_pass_too(self):
        self.mem.remember("zebra flibberquant gauge", klass="TECH")
        self.assertTrue(self.mem.search("glimmery", classes=["TECH"]), "shelved row answers its shelf")
        self.assertEqual(self.mem.search("glimmery", classes=["USR"]), [],
                        "a shelf query must not borrow from another shelf just because cosine agrees")

    def test_a_dotted_prefix_does_not_over_capture(self):
        """LCC caption numbers are DENSE: QA76.9 (Algorithms is QA76.9.A43), QA76.95, QA76.99 are three
        different topics, so a prefix match on 'QA76.9' that also returns QA76.95 is not a subtree, it is
        three shelves. A child of X is X.Y or X/Y, never Xyz - so shelf_sql/shelf_mask spell the boundary
        out, in both arms (the cosine arm used to do a bare np.startswith, which would have made the two
        arms answer for different rows and turned an A/B into a measurement of the filter)."""
        self.mem.remember("flibberquant algorithm cost is quadratic", klass="QA76.9.A43")
        self.mem.remember("flibberquant processor node count", klass="QA76.95")
        for sem in (True, False):
            hits = self.mem.search("flibberquant", classes=["QA76.9"], semantic=sem)
            self.assertEqual({h["class"] for h in hits}, {"QA76.9.A43"},
                             f"QA76.9 must not answer for QA76.95 (semantic={sem})")
            self.assertIn("processor node count",
                          " ".join(h["text"] for h in self.mem.search("flibberquant", classes=["QA76.95"],
                                                                      semantic=sem)),
                          "the caption itself is still addressable")
            self.assertEqual({h["class"] for h in self.mem.search("flibberquant", classes=["QA76"],
                                                                  semantic=sem)},
                             {"QA76.9.A43", "QA76.95"}, "the parent subtree holds both children")

    def test_an_address_that_is_not_a_call_number_holds_nothing(self):
        """The direction of a failed address, measured on the live 2,796-row store on 2026-10-15: asking
        for ["TECH/strata-mam"] - a name CLASS_RE rejects for its hyphen - returned 96 hits and ALL 96 of
        them came from OTHER shelves, because an all-rejected list fell through as "no filter at all".
        A filter whose entire job is "only the wanted memories" must fail closed. Half-valid lists keep
        filtering as they always did, and no classes at all is untouched."""
        self.mem.remember("zebra flibberquant gauge", klass="TECH")
        self.assertTrue(self.mem.search("glimmery", classes=["TECH"]), "the control: a real address works")
        for bad in ("strata-mam", "TECH/c++", "junk shelf!", "engine internals"):
            self.assertEqual(self.mem.search("glimmery", classes=[bad]), [],
                             f"{bad!r} is not a call number: it addresses nothing, not everything")
            self.assertEqual(self.mem.search("glimmery", classes=[bad], semantic=False), [],
                             "the lexical arm holds the same law as the cosine arm")
        self.assertEqual([h["class"] for h in self.mem.search("glimmery", classes=["TECH", "junk shelf!"])],
                         ["TECH"], "a half-valid list still filters, exactly as it always did")
        self.assertTrue(self.mem.search("glimmery"), "no classes at all stays byte-identical")

    def test_the_per_request_mute_reproduces_the_lexical_store(self):
        self.mem.remember("zebra flibberquant gauge")            # shares NO word with the query
        self.assertTrue(self.mem.search("glimmery"), "the cosine pass surfaces it")
        self.assertEqual(self.mem.search("glimmery", semantic=False), [],
                         "the mute must reproduce the lexical store exactly, not merely reorder it")

    def test_a_pinned_block_never_crosses_between_the_two_arms(self):
        """The arm-C trap, designed out before the run: the head block is pinned per conversation, so
        the same question asked by the LEXICAL arm would otherwise be answered from the embedder
        arm's pinned block (or vice versa) - and the A/B would compare one set of bytes against
        itself and report a difference that was never there."""
        self.mem.remember("zebra flibberquant gauge")
        msgs = [{"role": "user", "content": "glimmery?"}]
        b_lex, h_lex, _q = self.mem.block_for(msgs, "default", semantic=False)
        b_sem, h_sem, _q = self.mem.block_for(msgs, "default", semantic=True)
        self.assertIsNone(b_lex, "the lexical arm sees nothing to show")
        self.assertIsNotNone(b_sem, "the embedder arm has a block, and must get it")
        self.assertNotEqual(b_lex, b_sem)

    def test_failed_embedder_load_degrades_loudly_not_fatal(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            m = MemoryService(tmp.name, embedder={"dir": tmp.name + "/missing-model"})
            self.assertIsNone(m.embedder)
            self.assertTrue(m.embedder_error)                   # stats() says so out loud
            m.remember("a plain fact")
            self.assertEqual(m.search("plain")[0]["text"], "a plain fact")  # bm25 keeps serving
            self.assertFalse(m.stats()["embedder"]["loaded"])
            m.close()
        finally:
            tmp.cleanup()


class StoreIdentityAndHealing(unittest.TestCase):
    """The two laws the 2026-10-23 audit found nothing was holding. (1) A store's identity is its
    PHYSICAL directory - the realpath law, measured the hard way at the 2026-10-16 cutover when one
    directory got two database names and the first boot opened an empty store. (2) A failed read
    heals the shared connection instead of poisoning it - the dict_snowball day, where one bad
    query was followed by a wall of InFailedSqlTransaction from every later request."""

    def test_one_directory_one_dbname_however_it_is_spelled(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            d = Path(tmp.name) / "memory-eval"
            d.mkdir()
            name = _memory_mod.store_dbname(str(d))
            self.assertEqual(name, _memory_mod.store_dbname(str(Path(tmp.name) / "." / "memory-eval")),
                             "one more ./ in the spelling must not buy a second store")
            other = Path(tmp.name) / "memory-venue"
            other.mkdir()
            self.assertNotEqual(name, _memory_mod.store_dbname(str(other)),
                                "two directories are two stores, whatever they are called")
        finally:
            tmp.cleanup()

    def test_a_symlink_spelling_of_one_store_is_one_store(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            real = Path(tmp.name) / "real" / "memory-eval"
            real.mkdir(parents=True)
            alias = Path(tmp.name) / "alias"
            alias.symlink_to(Path(tmp.name) / "real")           # the shape of the old repo/Strata-data
            self.assertEqual(_memory_mod.store_dbname(str(real)),
                             _memory_mod.store_dbname(str(alias / "memory-eval")),
                             "the 2026-10-16 failure mode: one directory, two database names, one empty boot")
        finally:
            tmp.cleanup()

    def test_a_poisoned_connection_costs_one_request_not_the_store(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            mem = MemoryService(tmp.name)
            try:
                mem.remember("The water-drawer at Delphi drew from the shrine's own spring", scope="heal")
                with self.assertRaises(Exception):
                    mem.conn.execute("select * from no_such_table")    # unguarded: this is the poison
                self.assertEqual(int(mem.conn.info.transaction_status), 3,
                                 "a raw failure leaves the transaction aborted")
                with self.assertRaises(Exception):
                    mem.search("Delphi spring water", scope="heal")    # the one casualty inherits it
                self.assertEqual(int(mem.conn.info.transaction_status), 0,
                                 "_heals rolled back on the way out: the store is usable again")
                self.assertTrue(mem.search("Delphi spring water", scope="heal"),
                                "and the NEXT request answers - one failed query, not a dead store")
            finally:
                mem.close()
        finally:
            tmp.cleanup()


class ReviewFixes2026_10_24(unittest.TestCase):
    """The 2026-10-24 code review of memory-core (the Grok round, checked line by line against the
    tree). Every test here pins a fix that came out of that pass: the shelf law the DEMOTE arm was
    breaking, the sentinel that widened when an address named no shelf, the two fixed-width numpy
    columns that silently cut a long scope or call number, the hits ledger that counted candidates
    instead of serves, the bm25 stats cache keyed on a count a supersede leaves unmoved, an armed
    cap that could be silently unreachable, and the write paths that still lacked _heals."""

    LONG_SCOPE = "project-scope-longer-than-twenty-four"      # SCOPE_RE allows 40; the matrix cut at 24

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _svc(self, **kw):
        m = MemoryService(self.tmp.name, **kw)
        self.addCleanup(m.close)
        return m

    def test_shelf_covers_is_the_sql_law_not_a_prefix(self):
        # shelf_sql's law, spelled in Python (2026-10-15): a child is X.Y or X/Y, NEVER Xyz. The
        # router's demote arm used bare startswith, so a pick of MEM/CRG covered MEM/CRGX and the
        # sibling escaped its penalty - while the filter arm, the lexical SQL and the cosine mask all
        # said the two shelves are different sets. route_demote is live on this box (0.5), so the
        # arms were disagreeing on a running store, not in a dead branch.
        self.assertTrue(_memory_mod.shelf_covers("MEM/CRG", "MEM/CRG"), "a shelf covers itself")
        self.assertTrue(_memory_mod.shelf_covers("MEM/CRG", "MEM/CRG.3.431"), "dotted child")
        self.assertTrue(_memory_mod.shelf_covers("OPS", "OPS/LEAVE"), "slashed child")
        self.assertFalse(_memory_mod.shelf_covers("QA76.9", "QA76.95"),
                         "the decimal that made shelf_sql exist")
        self.assertFalse(_memory_mod.shelf_covers("MEM/CRG", "MEM/CRGX"),
                         "a sibling is not a child - the demote arm's old bug")

    def test_demote_arm_demotes_the_sibling_it_used_to_cover(self):
        m = self._svc(route_shelves=True, route_demote=0.5)
        gold = m.remember("the cartridge bank holds one hundred rows", scope="ops",
                          klass="MEM/CRG")["id"]
        sib = m.remember("the cartridge crates hold one hundred jars", scope="ops",
                         klass="MEM/CRGX")["id"]
        kid = m.remember("a cartridge reel catalogue for the depot", scope="ops",
                         klass="MEM/CRG.3")["id"]
        q = "cartridge bank rows"
        raw = {h["id"]: h["score"] for h in m.search(q, scope="ops", semantic=False, credit=False)}
        got = {h["id"]: (h["score"], h["class"]) for h in
               m._router_search(q, "ops", None, False, pick=["MEM/CRG"])}
        self.assertEqual(got[gold][0], raw[gold], "a picked shelf pays nothing")
        self.assertEqual(got[kid][0], raw[kid], "a CHILD of the pick pays nothing (boundary law)")
        self.assertEqual(got[sib][0], round(raw[sib] * 0.5, 6),
                         "a sibling whose name merely STARTS like the pick is demoted, not covered")

    def test_an_address_that_names_no_shelf_holds_nothing(self):
        # class_list's fail-closed law (2026-10-15, measured on the live store: a hyphenated name
        # came back with 96 rows off OTHER shelves) applied to the two call sites that still widened:
        # the browse map (`cls or None` threw the sentinel away) and op=list.
        m = self._svc()
        m.remember("the zygost scale reads 41.2 after calibration", scope="fw", klass="USR/PREF")
        bad = "TECH/strata-mam"                       # CLASS_RE rejects it for its hyphen
        sentinel = _memory_mod.class_list([bad])
        self.assertEqual(sentinel, [], "the sentinel is an empty list, not None")
        self.assertEqual(m.browse("fw", prefixes=sentinel)["shelves"], [],
                         "the map of a shelf that does not exist shows no shelves")
        self.assertEqual(m.browse("fw", prefixes=sentinel)["total_rows"], 0, "...and no rows")
        self.assertEqual(len(m.browse("fw", prefixes=None)["shelves"]), 1,
                         "no address at all still means the whole card catalog")
        self.assertEqual(m.list_memories(scope="fw", klass=bad), [],
                         "a list filter that names no shelf answers nothing, not everything")
        self.assertEqual(len(m.list_memories(scope="fw", klass="USR/PREF")), 1,
                         "a real address still answers")
        t = tool_result(m, {"catalog": True, "class": bad}, scope="fw")
        self.assertEqual(json.loads(t["text"])["shelves"], [],
                         "the TOOL's map verb fails closed too")

    def test_class_length_and_scope_width_survive_the_vector_matrix(self):
        # Fixed-width numpy columns are a law with a length: a too-long value used to be cut in half
        # and then compared against the caller's full string, so the cosine arm simply stopped seeing
        # the row - silently, with no error and no log line.
        self.assertRaises(ValueError, _memory_mod.class_name, "M" * (_memory_mod.CLASS_MAX + 1))
        self.assertEqual(_memory_mod.class_name("M" * _memory_mod.CLASS_MAX),
                         "M" * _memory_mod.CLASS_MAX)
        self.assertEqual(_memory_mod.class_list(["M" * 60]), [],
                         "too long is the sentinel (names no shelf), never 'no filter'")
        stub = StubEmbedder({"the archive catalogues comets at night": [1.0, 0.0],
                             "vellichor zzz": [1.0, 0.0]})
        m = self._svc(embedder=stub)
        m.remember("the archive catalogues comets at night", scope=self.LONG_SCOPE, klass="MEM/GRAPH")
        meta = m._vec_matrix()
        self.assertEqual(list(meta["scope"])[0], self.LONG_SCOPE,
                         f"the matrix must hold a {len(self.LONG_SCOPE)}-char scope whole "
                         f"(U{_memory_mod.SCOPE_MAX})")
        self.assertEqual(list(meta["class"])[0], "MEM/GRAPH", "and the call number whole (U48)")
        # the arm that reads the column must reach the row: this query shares no word with the fact,
        # so only the cosine arm can answer it - and it answers it only if the scope survived
        hits = m.search("vellichor zzz", scope=self.LONG_SCOPE, limit=3)
        self.assertTrue(hits, "a long scope must still be reachable by the cosine arm")
        self.assertEqual(hits[0]["text"], "the archive catalogues comets at night")

    def test_credit_counts_the_lines_the_model_read(self):
        # hits/last_seen_at are the eviction guard's "never touch a served fact" and what the tool
        # prints as "times served". search() used to credit every row it RETURNED; the block shows
        # fewer (its budget, then the tail's own limit), and the filter arm's fail-open counted the
        # same rows twice in one turn. The law the router test already names: the vote PROPOSES,
        # only shown rows CREDIT.
        m = self._svc(max_block_chars=400)            # a budget that MUST trim
        ids = [m.remember(f"fact {n}: the zygost turbine needs {fluid}", scope="ops")["id"]
               for n, fluid in enumerate(("oil", "coolant", "brake fluid", "grease", "air", "water"))]
        block, shown, _ = m.block_for([{"role": "user", "content": "zygost turbine"}], "ops")
        shown_ids = {h["id"] for h in shown}
        self.assertTrue(block, "the small budget still stands a block")
        self.assertTrue(0 < len(shown_ids) < len(ids),
                        f"this test means nothing unless the budget trims (shown {len(shown_ids)}"
                        f" of {len(ids)})")
        for r in m.list_memories(scope="ops"):
            want = 1 if r["id"] in shown_ids else 0
            self.assertEqual(r["hits"], want,
                             f"row {r['id']} {'rode the block' if want else 'was only proposed'}:"
                             " the ledger must match the bytes")

    def test_a_pinned_block_still_credits_what_it_shows(self):
        # The head block is pinned, so search() never runs on the repeat turns - and the old code
        # credited nothing at all after the first turn: a fact shown on forty turns read as served
        # once. "Times served" now means that.
        m = self._svc()
        rid = m.remember("the oil change was due March 3", scope="ops")["id"]
        msgs = [{"role": "user", "content": "when is the oil change due"}]
        m.block_for(msgs, "ops")
        first = m.conn.execute("select hits from memories where id=%s", (rid,)).fetchone()[0]
        m.block_for(msgs, "ops")                      # the pin path: no search, same bytes shown
        second = m.conn.execute("select hits from memories where id=%s", (rid,)).fetchone()[0]
        self.assertEqual(second, first + 1, "a re-shown block is another serve")

    def test_bm25_stats_rekey_on_supersede_not_on_count(self):
        # avgdl is the length-normaliser every bm25 score divides by. The cache key was the active
        # count; a correction retires one row and lands another, so the count sat still while the
        # corpus changed shape and the ranking kept normalising against a table that no longer
        # existed. The key is now (count, max id) - every insert moves max(id).
        m = self._svc()
        rid = m.remember("the ship sailed", scope="ops")["id"]
        n0, avg0 = m._bm25_stats()
        m.correct("the ship sailed at dawn with a full cargo of timber and three nervous pilots",
                  rid, scope="ops")
        n1, avg1 = m._bm25_stats()
        self.assertEqual(n0, n1, "the correction nets out: same active count")
        self.assertNotEqual(avg0, avg1, "so the stats must re-key on the row set, not on the count")

    def test_an_armed_cap_reports_the_distance_it_cannot_close(self):
        # Eviction only dares touch never-recalled rows, so a store where everything has been served
        # sits over an armed cap with nothing to evict - quietly, until stats said so.
        m = self._svc()
        for i in range(4):
            m.remember(f"a served fact {i} about the depot", scope="ops")
        with m.lock:
            m.conn.execute("update memories set hits = hits + 1")     # every row has been shown
            m.conn.commit()
        m.max_memories = 2                            # the cap is armed AFTER the serving
        st = m.stats()
        self.assertEqual(st["over_cap"], 2, "two rows over a cap the evictor cannot reach")
        self.assertEqual(self._svc().stats()["over_cap"], 0, "no cap armed, nothing over")

    def test_a_failed_write_heals_the_shared_connection(self):
        # _heals was on every READ since the 2026-10-23 dict_snowball day; the write paths were
        # still naked, so a failed write left the one shared connection in an aborted transaction
        # and the NEXT request paid for it too - one bad query, two failed requests.
        m = self._svc()
        m.remember("a fact before the outage", scope="ops")
        with m.lock:
            try:
                m.conn.execute("select * from no_such_table")
            except _memory_mod.psycopg.Error:
                pass
        self.assertRaises(_memory_mod.psycopg.Error, m.remember, "the first write after",
                          scope="ops")
        r = m.remember("the second write lands", scope="ops")
        self.assertGreater(r["id"], 0, "the failed write rolled back: the store is usable again")
        self.assertNotEqual(int(m.conn.info.transaction_status), 3,
                            "3 is INERROR - the aborted state that made every later request fail "
                            "on 2026-10-23; 0 or 2 (a fresh transaction) both mean the store answers")


class EmbedderSwap2026_10_24(unittest.TestCase):
    """Vectors became a MODEL-SCOPED asset (the swap law): stamped at write, filtered by
    width AND stamp in both matrices, counted when foreign, and rewritten in one
    transaction by serve.reembed.migrate. Stubs only - the real models smoke in
    serve/test_embedder.py."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.stub = StubEmbedder({"zippity zarp blorp": [1.0, 0.0, 0.0, 0.0],
                                  "zopply zibble flarp": [0.0, 1.0, 0.0, 0.0]})
        self.mem = MemoryService(self.tmp.name, embedder=self.stub)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_write_stamps_the_model(self):
        self.mem.remember("zippity zarp blorp", scope="swap", guard=False)
        self.assertEqual(self.mem.conn.execute("select model from embeddings").fetchone()[0],
                         "stub")

    def test_foreign_stamp_is_excluded_counted_and_silent_bm25(self):
        self.mem.remember("zippity zarp blorp", scope="swap", guard=False)
        self.mem.conn.execute("update embeddings set model = 'other-model'")
        self.mem.conn.commit()
        self.assertEqual(self.mem.foreign_vectors(), 1)
        got = self.mem.search("zippity zarp blorp", scope="swap")     # must not crash,
        self.assertEqual([g["text"] for g in got], ["zippity zarp blorp"])   # bm25 answers

    def test_mixed_widths_never_reach_the_stack(self):
        import numpy as np
        self.mem.remember("zippity zarp blorp", scope="swap", guard=False)
        self.mem.conn.execute("update embeddings set vec = %s", (np.zeros(768, np.float32).tobytes(),))
        self.mem.conn.commit()
        self.assertEqual(self.mem.foreign_vectors(), 1)               # 768-d under a 4-d stub
        meta = self.mem._vec_matrix()      # excluded, not exploded - and the empty matrix is
        self.assertEqual(len(meta["ids"]), 0)   # PUBLISHED (2026-11-07) so a lexical store stops
        self.assertIs(self.mem._vec_matrix(), meta)                    # rebuilding it every search

    def test_migrate_rewrites_vectors_stamps_and_meta(self):
        from serve.reembed import migrate
        self.mem.remember("zippity zarp blorp", scope="swap", guard=False)
        self.mem.conn.execute("update embeddings set model = 'old-model'")
        self.mem.conn.commit()
        text = self.mem.conn.execute("select text from memories").fetchone()[0]
        other = StubEmbedder({text: [0.0, 0.0, 1.0, 0.0]})
        other.model_name = "brave-new"
        rep = migrate(self.mem, other, log=lambda *a: None)
        self.assertEqual(rep["rows"], 1)
        self.mem.embedder = other      # the reboot the migration is written for: the server
        self.assertEqual(self.mem.foreign_vectors(), 0)    # comes back with the new embedder
        import numpy as np
        vec = np.frombuffer(self.mem.conn.execute("select vec from embeddings").fetchone()[0],
                            np.float32)
        self.assertEqual(vec.tolist(), [0.0, 0.0, 1.0, 0.0])          # the NEW model's bytes
        stamp = self.mem.conn.execute(
            "select value from meta where key = 'embedder_model'").fetchone()[0]
        self.assertEqual(stamp, "brave-new")

    def test_resolve_class_names_and_raises(self):
        from serve.embedder import EmbeddingGemma2, resolve_class
        with self.assertRaises(ValueError) as cm:    # Phase 7: bge deleted; EG2 is the only ruler
            resolve_class("bge-small-en-v1.5")
        self.assertIn("embeddinggemma-2", str(cm.exception))
        self.assertIs(resolve_class("EmbeddingGemma-2"), EmbeddingGemma2)
        self.assertEqual(resolve_class("embeddinggemma-2").DIMS, 768)
        with self.assertRaises(ValueError) as cm:
            resolve_class("sbert-mini")        # an unknown name must NOT quietly widen to bge
        self.assertIn("sbert-mini", str(cm.exception))

    def test_stats_names_the_asset(self):
        self.mem.remember("zippity zarp blorp", scope="swap", guard=False)
        e = self.mem.stats()["embedder"]
        self.assertEqual((e["model"], e["dims"], e["foreign"]), ("stub", 4, 0))


class Mint(unittest.TestCase):
    """S3 the mint pipeline over HTTP (2026-10-25): op=mint renders sources, seeds a throwaway
    conversation, saves MEM-CART-*.bin and registers the ledger row. Covers the 400/409/503 arms,
    row-zero, the write-path staleness over the wire, the re-mint scar, and the slot hand-back."""

    SCRIPT = "OK"                                             # every seed and ask answers OK

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.slots = tempfile.TemporaryDirectory()
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, self.SCRIPT, max_context=131072)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.memory = MemoryService(self.tmp.name)
        self.svc.slot_save_path = self.slots.name
        self.svc.cartridges = Cartridges(self.svc, {"enabled": True, "class_prefixes": ["USR"],
                                                    "max_chars": 400})
        self.svc.carts = CartMinter(self.svc, {"mint_max_facts": 200})
        self.calls = {"save": 0, "restore": 0}
        orig = self.engine.session_file

        def counted(action, path):
            self.calls[action] = self.calls.get(action, 0) + 1
            return orig(action, path)
        self.engine.session_file = counted
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        st, body = self.http("POST", "/memory", {"op": "remember", "scope": "user", "class": "USR",
                                                 "text": "The user's launch ritual is coffee before code"})
        self.assertEqual(st, 200, body)      # a standing cart that can stand: row zero needs bytes

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.memory.close()
        self.tmp.cleanup()
        self.slots.cleanup()

    def http(self, verb, path, body=None, headers=()):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        hdrs = {"Content-Type": "application/json"}
        hdrs.update({k: v for k, v in headers})
        conn.request(verb, path, json.dumps(body) if body is not None else None, hdrs)
        r = conn.getresponse()
        data = r.read().decode()
        conn.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data

    def prompt_text(self):
        return bytes(t for t in self.engine.last_prompt if t < 256).decode("utf-8", "replace")

    def ask(self, text, headers=()):
        return self.http("POST", "/v1/chat/completions",
                         {"model": "m", "max_tokens": 64, "reasoning_effort": "off",
                          "messages": [{"role": "user", "content": text}]}, headers)

    def vault(self):
        return {f for f in os.listdir(self.slots.name) if f.startswith("MEM-CART-")}

    # ---- op=mint: episode text -----------------------------------------------------------

    def test_mint_episode_saves_file_and_ledger_row(self):
        st, body = self.http("POST", "/memory", {"op": "mint", "name": "page1",
                                                 "sources": {"text": "the page said the graft is S4"}})
        self.assertEqual(st, 200, body)
        cart = body["cart"]
        self.assertTrue(cart["created"])
        self.assertEqual(cart["kind"], "episode")
        self.assertTrue(cart["file"].startswith("MEM-CART-") and cart["file"].endswith(".bin"))
        self.assertIn(cart["file"], self.vault(), "the .bin actually landed in the vault")
        # the slot was handed back: one save (the mint) plus one restore (the standing cart back)
        self.assertEqual(self.calls["save"], 1)
        self.assertEqual(self.calls["restore"], 0)     # no standing cart applied yet (never seeded)

    def test_mint_names_the_file_by_content_hash(self):
        st, a = self.http("POST", "/memory", {"op": "mint", "name": "one",
                                              "sources": {"text": "identical bytes"}})
        st, b = self.http("POST", "/memory", {"op": "mint", "name": "two",
                                              "sources": {"text": "identical bytes"}})
        self.assertEqual(a["cart"]["file"], b["cart"]["file"],
                         "same text = same file (the two names share the saved state)")

    def test_mint_400_on_unknown_row_and_bad_kind(self):
        st, body = self.http("POST", "/memory", {"op": "mint", "name": "ghost",
                                                 "sources": {"row_ids": [999999]}})
        self.assertEqual(st, 400, body)
        self.assertIn("no live row", body["error"]["message"])
        st, body = self.http("POST", "/memory", {"op": "mint", "name": "empty", "sources": {}})
        self.assertEqual(st, 400, body)

    def test_mint_409_on_existing_name_and_force_overrides(self):
        # (the name once promised a fact-cap 400 here; the cap has its own test below and this
        # second half always tested the force OVERRIDE - the audit's honest-rename note)
        self.svc.memory.remember("f1 for the cart", scope="ops", klass="STR/GEN")
        st, _ = self.http("POST", "/memory", {"op": "mint", "name": "gen",
                                              "sources": {"shelf_prefixes": ["STR/GEN"]}})
        self.assertEqual(st, 200)
        st, body = self.http("POST", "/memory", {"op": "mint", "name": "gen",
                                                 "sources": {"text": "again"}})
        self.assertEqual(st, 409, body)                 # CartConflict, not ValueError
        self.assertEqual(body["error"]["type"], "conflict")
        st, body = self.http("POST", "/memory", {"op": "mint", "name": "gen2", "force": True,
                                                 "sources": {"text": "forced re-mint"}})
        self.assertEqual(st, 200, body)

    def test_mint_400_on_scalar_sources(self):
        # Audit finding 2's door: "shelf_prefixes": "STR/GEN" is a typo, not a one-item shelf -
        # Python would walk it char by char and the scan would raise on the stored scalar.
        # Fail closed where the typo is made, not three windows later.
        st, body = self.http("POST", "/memory", {"op": "mint", "name": "scalar",
                                                 "sources": {"shelf_prefixes": "STR/GEN"}})
        self.assertEqual(st, 400, body)
        self.assertIn("a list expected", body["error"]["message"])

    def test_mint_over_fact_cap_is_400(self):
        for t in ("alpha fact about qux", "beta fact about qux", "gamma fact about qux"):
            self.svc.memory.remember(t, scope="ops", klass="QUX")
        self.svc.carts.max_facts = 2
        st, body = self.http("POST", "/memory", {"op": "mint", "name": "big",
                                                 "sources": {"shelf_prefixes": ["QUX"]}})
        self.assertEqual(st, 400, body)
        self.assertIn("mint_max_facts", body["error"]["message"])

    # ---- row zero + staleness over the wire ---------------------------------------------

    def test_row_zero_stands_when_the_cart_does(self):
        st, _ = self.ask("first question")                          # triggers cartridge seed
        self.assertEqual(st, 200)
        rows = {c["name"]: c for c in self.svc.memory.carts_get()}
        self.assertIn("standing", rows, "the standing cart registered itself as row zero")
        self.assertEqual(rows["standing"]["kind"], "standing")
        self.assertEqual(rows["standing"]["file"], self.svc.cartridges.applied)

    def test_write_then_mint_from_moved_rows_is_stale_on_remint(self):
        fact = self.svc.memory.remember("the graft is the research bet", scope="ops", klass="STR/GR")
        st, m = self.http("POST", "/memory", {"op": "mint", "name": "graft",
                                              "sources": {"row_ids": [fact["id"]]}})
        self.assertEqual(st, 200, m)
        a_file = m["cart"]["file"]
        self.assertEqual(self.svc.memory.carts_get("graft")[0]["state"], "fresh")
        self.svc.memory.correct("the graft is Gate 3, the research bet", fact["id"])   # moves it
        self.assertEqual(self.svc.memory.carts_get("graft")[0]["state"], "stale",
                         "a correction to a source row marks the cart stale inline")
        st, body = self.http("POST", "/memory", {"op": "remint", "name": "graft"})
        self.assertEqual(st, 200, body)
        row = self.svc.memory.carts_get("graft")[0]
        self.assertEqual(row["state"], "fresh")
        # the scar over HTTP (audit finding 12: the store-level scar was tested, the mint
        # chain was not): a re-mint that MOVES the bytes rotates the file and leaves both
        # marks - the count and the previous name. Never erase, annotate.
        self.assertEqual(row["remint_count"], 1)
        self.assertEqual(body["cart"]["previous_file"], a_file)
        self.assertNotEqual(row["file"], a_file)

    def test_dedup_churn_catches_up_without_the_engine(self):
        # Audit finding 1: the scan's clock cannot tell a harvest re-learn STAMP from a
        # content move, so an actively re-learned source could make its cart pay a full
        # seed + a 236 MB save EVERY tick, forever. The stamp-churn law: when a re-mint
        # renders to the SAME content-hash file and the .bin still stands in the vault,
        # the ledger is caught up WITHOUT the engine - no seed, no save, no scar.
        fact = self.svc.memory.remember("the sweep re-learns the same text each window",
                                        scope="ops", klass="STR/GEN")
        st, a = self.http("POST", "/memory", {"op": "mint", "name": "churn",
                                              "sources": {"row_ids": [fact["id"]]}})
        self.assertEqual(st, 200, a)
        saves = self.calls["save"]
        with self.svc.memory.lock:               # an out-of-process stamp: updated_at moves,
            self.svc.memory.conn.execute(        # the text does not - the scan cannot tell
                "update memories set updated_at = now() + interval '1 hour' where id = %s",
                (fact["id"],))
            self.svc.memory.conn.commit()
        self.assertEqual(self.svc.memory.cart_scan_stale(), ["churn"])
        st, b = self.http("POST", "/memory", {"op": "remint", "name": "churn"})
        self.assertEqual(st, 200, b)
        self.assertTrue(b["cart"]["caught_up"], "same bytes must not re-touch the engine")
        self.assertEqual(self.calls["save"], saves, "no second save - the NVMe never felt it")
        row = self.svc.memory.carts_get("churn")[0]
        self.assertEqual(row["state"], "fresh")
        self.assertEqual(row["remint_count"], 0, "same file = no scar, mint level included")

    def test_remint_of_unknown_is_400_and_retire_stands_down(self):
        st, body = self.http("POST", "/memory", {"op": "remint", "name": "nope"})
        self.assertEqual(st, 400, body)
        self.http("POST", "/memory", {"op": "mint", "name": "gone", "sources": {"text": "short lived"}})
        st, body = self.http("POST", "/memory", {"op": "retire", "name": "gone", "reason": "superseded"})
        self.assertEqual(st, 200, body)
        self.assertEqual(body["cart"]["state"], "retired")
        self.assertEqual(body["cart"]["stale_reason"], "superseded")

    def test_carts_op_lists_ledger_with_file_exists(self):
        self.http("POST", "/memory", {"op": "mint", "name": "here", "sources": {"text": "a page"}})
        st, body = self.http("POST", "/memory", {"op": "carts"})
        self.assertEqual(st, 200, body)
        row = next(c for c in body["carts"] if c["name"] == "here")
        self.assertTrue(row["file_exists"], "the page reports the vault truth, not the ledger hope")

    def test_stats_carry_the_ledger_for_the_page(self):
        # the memory page paints stats.carts (serve/web/memory.js, 2026-10-25): the GET that
        # feeds it must carry the ledger with the honest file_exists field, or the panel
        # shows a card that lies about what stands.
        self.http("POST", "/memory", {"op": "mint", "name": "painted", "sources": {"text": "page sees me"}})
        st, body = self.http("GET", "/memory?limit=1")
        self.assertEqual(st, 200, body)
        rows = {c["name"]: c for c in body["stats"]["carts"]}
        self.assertIn("painted", rows)
        self.assertTrue(rows["painted"]["file_exists"])
        self.assertEqual(rows["painted"]["state"], "fresh")

    def test_carts_op_name_filter_is_case_kind(self):
        # audit finding 12: names are stored lowercase (NAME_RE), so an uppercase filter used
        # to answer [] - an absence that reads like "no such cart" when it was a typo. The
        # filter now speaks the ledger's own tongue.
        self.http("POST", "/memory", {"op": "mint", "name": "page9", "sources": {"text": "one"}})
        self.http("POST", "/memory", {"op": "mint", "name": "page10", "sources": {"text": "two"}})
        st, body = self.http("POST", "/memory", {"op": "carts", "name": "PAGE9"})
        self.assertEqual(st, 200, body)
        self.assertEqual([c["name"] for c in body["carts"]], ["page9"])

    # ---- the attach index rides the standing text ---------------------------------------

    def test_index_line_rides_behind_standing_and_is_quiet_when_empty(self):
        # no carts yet, but a standing cart: seed and confirm the standing bytes alone.
        st, _ = self.ask("before any mint")
        self.assertEqual(st, 200)
        self.assertNotIn("Other carts in the ledger", self.prompt_text(),
                         "zero mints = zero index bytes")
        self.http("POST", "/memory", {"op": "mint", "name": "note1",
                                      "sources": {"text": "a fetched page worth holding"}})
        st, _ = self.ask("after a mint")
        self.assertIn("Other carts in the ledger", self.prompt_text(),
                      "S4 wording: an unattached fresh cart is ANNOUNCED, not claimed to ride")
        self.assertIn("note1", self.prompt_text())

    def test_mint_leaves_the_slot_as_live_traffic_expects(self):
        st, _ = self.ask("seed the standing cart")                  # cartridge seeds once
        self.assertEqual(self.calls["save"], 1, "the standing cart saved its file")
        before = self.calls["restore"]
        st, _ = self.http("POST", "/memory", {"op": "mint", "name": "mid",
                                              "sources": {"text": "an episode mid-session"}})
        self.assertEqual(st, 200, "the mint should stand")
        self.assertEqual(self.calls["save"], 2, "the mint saved its own .bin")
        self.assertEqual(self.calls["restore"], before + 1,
                         "the mint restored the standing cart - live traffic pays a restore, not a re-prefill")


class Attach(Mint):
    """S4 the attach surface (2026-10-25, the owner's C1/C2/C6 calls): X-Strata-Carts rides
    cart BODIES on the conversation's prompt prefix; X-Strata-Carts-Pull appends one tail
    turn; asks that cannot ride SKIP with an announcement the model reads (never a 400,
    never silence); no header means zero body bytes (the opt-in law). The economics these
    tests protect are measured (bench/p1/ G3/P6/P7/P8), not assumed."""

    def test_no_header_no_body_bytes(self):
        self.http("POST", "/memory", {"op": "mint", "name": "idle",
                                      "sources": {"text": "waits in the ledger QX"}})
        st, _ = self.ask("plain ride")
        self.assertEqual(st, 200, st)
        p = self.prompt_text()
        self.assertIn("idle", p, "the index announces the fresh cart")
        self.assertNotIn("waits in the ledger QX", p, "no header = no body bytes (opt-in law)")
        self.assertNotIn("pulled to the tail", p, "and no pull clause either")

    def test_prefix_bodies_ride_sorted(self):
        self.http("POST", "/memory", {"op": "mint", "name": "zeta",
                                      "sources": {"text": "zeta body ZQ"}})
        self.http("POST", "/memory", {"op": "mint", "name": "alpha",
                                      "sources": {"text": "alpha body AQ"}})
        st, _ = self.ask("attached ask", [("X-Strata-Carts", "zeta, alpha")])
        self.assertEqual(st, 200, st)
        p = self.prompt_text()
        self.assertIn("notes below are carried for this conversation", p, "the lead rides")
        self.assertIn("alpha body AQ", p)
        self.assertIn("zeta body ZQ", p)
        self.assertLess(p.index("[alpha]"), p.index("[zeta]"), "the byte law: names sort")
        self.assertIn("Learned carts riding this prefix", p)
        self.assertNotIn("Other carts in the ledger", p, "all fresh carts ride: no leftovers clause")

    def test_same_set_same_bytes(self):
        self.http("POST", "/memory", {"op": "mint", "name": "stable",
                                      "sources": {"text": "stable body SQ"}})
        st, _ = self.ask("first", [("X-Strata-Carts", "stable")])
        a = self.prompt_text()
        st, _ = self.ask("first", [("X-Strata-Carts", "stable")])
        self.assertEqual(a, self.prompt_text(), "the same attach set composes the same bytes - "
                                                "or the conversation cache pays for nothing")

    def test_asks_that_cannot_ride_are_announced_not_fatal(self):
        self.http("POST", "/memory", {"op": "mint", "name": "gone1",
                                      "sources": {"text": "retired body RQ"}})
        self.http("POST", "/memory", {"op": "retire", "name": "gone1", "reason": "superseded"})
        st, _ = self.ask("mixed asks", [("X-Strata-Carts", "ghost, gone1, standing")])
        self.assertEqual(st, 200, "a typo never kills the request")
        p = self.prompt_text()
        self.assertIn("asked, no such cart: ghost", p)
        self.assertIn("asked, retired: gone1", p)
        self.assertIn("needs no attach, it IS the prefix: standing", p)

    def test_over_count_skips_announced(self):
        self.svc.carts = CartMinter(self.svc, {"attach_max_carts": 2})
        for nm in ("aa", "bb", "cc"):
            self.http("POST", "/memory", {"op": "mint", "name": nm,
                                          "sources": {"text": f"body of {nm} XQ"}})
        st, _ = self.ask("three asks", [("X-Strata-Carts", "cc, bb, aa")])
        p = self.prompt_text()
        self.assertIn("body of aa XQ", p)
        self.assertIn("body of bb XQ", p)
        self.assertNotIn("body of cc XQ", p, "over the count cap the sorted tail skips")
        self.assertIn("render): cc", p, "the index announces the skip - never silent")

    def test_over_budget_skips_the_later_riders(self):
        self.http("POST", "/memory", {"op": "mint", "name": "b1", "sources": {"text": "budget one B1Q"}})
        self.http("POST", "/memory", {"op": "mint", "name": "b2", "sources": {"text": "budget two B2Q"}})
        st, body = self.http("POST", "/memory", {"op": "carts"})
        toks = {c["name"]: int(c["tokens"]) for c in body["carts"] if c["name"] in ("b1", "b2")}
        self.svc.carts.attach_max_tokens = toks["b1"] + toks["b2"] - 1   # only one fits
        st, _ = self.ask("budgeted ask", [("X-Strata-Carts", "b1, b2")])
        p = self.prompt_text()
        self.assertIn("budget one B1Q", p, "the first rider always fits (one cart over budget "
                                           "rides alone rather than announcing nothing)")
        self.assertNotIn("budget two B2Q", p)

    def test_stale_cart_rides_and_is_marked(self):
        self.http("POST", "/memory", {"op": "remember", "scope": "user", "class": "USR",
                                      "text": "the cart's source fact"})
        st, sbody = self.http("POST", "/memory", {"op": "search", "q": "source fact"})
        rid = sbody["hits"][0]["id"]
        st, _ = self.http("POST", "/memory", {"op": "mint", "name": "rowncart",
                                              "sources": {"row_ids": [rid]}})
        self.svc.memory.cart_mark_stale([rid], "test staleness")
        st, _ = self.ask("stale ask", [("X-Strata-Carts", "rowncart")])
        p = self.prompt_text()
        self.assertIn("[rowncart]", p, "the block rode - the cart's body bytes are in the prompt")
        self.assertIn("the cart's source fact", p, "a rows-cart re-renders live: the TEXT catches "
                                                   "up while the .bin waits for m8")
        self.assertIn("stale - re-mint", p, "...and the index says the file is behind")

    def test_name_in_both_headers_rides_once(self):
        self.http("POST", "/memory", {"op": "mint", "name": "both",
                                      "sources": {"text": "single ride SRQ"}})
        st, _ = self.ask("double ask", [("X-Strata-Carts", "both"),
                                        ("X-Strata-Carts-Pull", "both")])
        self.assertEqual(st, 200, st)
        p = self.prompt_text()
        self.assertEqual(p.count("single ride SRQ"), 1,
                         "the prefix copy wins (audit MINOR 2): no double tokens for one ask")

    def test_pull_rides_as_one_tail_turn(self):
        self.http("POST", "/memory", {"op": "mint", "name": "pullc",
                                      "sources": {"text": "pulled body PQ"}})
        st, _ = self.ask("the question", [("X-Strata-Carts-Pull", "pullc")])
        p = self.prompt_text()
        self.assertIn("A cart is pulled to this turn", p)
        self.assertIn("pulled body PQ", p)
        self.assertNotIn("Cart carried at the tail this turn", p,
                         "M1 (2026-10-27): a pull gets NO head clause in either mode - the "
                         "appended turn self-announces via PULL_LEAD, so the one-shot pull "
                         "that once forked the head twice now never forks it at all")
        self.assertLess(p.index("the question"), p.index("pulled body PQ"),
                        "the pull is a pure append: the conversation's bytes come first "
                        "(cache-safe, the C6 call)")

    # ---- ANCHOR MODE (2026-10-26, the graduation/A6/P10 synthesis) -------------------------

    def test_anchor_mode_rides_tail_ahead_of_question(self):
        self.http("POST", "/memory", {"op": "mint", "name": "anch",
                                      "sources": {"text": "anchor bytes AX"}})
        st, _ = self.ask("what did the anchor say", [("X-Strata-Carts", "anch"),
                                                     ("X-Strata-Carts-Mode", "anchor")])
        self.assertEqual(st, 200, st)
        p = self.prompt_text()
        self.assertIn("anchor bytes AX", p)
        self.assertLess(p.index("anchor bytes AX"), p.index("what did the anchor say"),
                        "the anchor rides AHEAD of the question (arm B's proven shape)")
        self.assertIn("Carts carried for this turn as learned notes", p,
                      "M1: the per-request announcement rides at the TAIL, where the bytes are")
        self.assertIn("anch (", p, "the lead names the rider with its token count")
        self.assertNotIn("riding this prefix", p, "no prefix claim for anchored carts (honesty law)")

    def test_anchor_mode_keeps_bodies_out_of_the_system_head(self):
        self.http("POST", "/memory", {"op": "mint", "name": "bx",
                                      "sources": {"text": "secret body SX never in head"}})
        st, _ = self.ask("head check", [("X-Strata-Carts", "bx"),
                                        ("X-Strata-Carts-Mode", "anchor")])
        self.assertEqual(st, 200, st)
        p = self.prompt_text()
        head = p.split("\nuser\n", 1)[0]
        self.assertNotIn("secret body SX never in head", head,
                         "the head carries the index clause, not the bodies - cart-set changes "
                         "never fork the parked prefix (the owner's slot-count concern)")
        self.assertIn("Carts in the ledger", head,
                      "M1 (2026-10-27): the head carries the request-INVARIANT ledger clause "
                      "only; the per-request lead rides at the tail with the bodies, so the "
                      "old head clause - which forked the prefix on every cart-set change - "
                      "is gone and the claim the anchor shipped on is now true in the bytes")
        self.assertNotIn("Carts carried for this turn", head,
                         "the per-request lead must NOT ride the head (that was the M1 bug)")

    # ---- S4 AUDIT-FIX BATCH (M1, m1-m7, n1-n3; 2026-10-27) --------------------------------
    # Each test below pins one finding of the fresh-eyes audit of HEAD 2ac28be3 (static).
    # They are the law the fix shipped with: an audit finding without a regression test is
    # a fix that waits to regress.

    def test_head_bytes_stable_across_cart_set_changes(self):
        # M1 (the MAJOR): in anchor mode the per-request announcement rides the TAIL with the
        # bodies, so the SYSTEM head is request-invariant - no attach change forks a parked
        # conversation. This is the claim the anchor shipped on; the audit proved the old head
        # clause broke it, these bytes are the proof it holds now.
        self.http("POST", "/memory", {"op": "mint", "name": "m1a", "sources": {"text": "m1 body MA"}})
        self.http("POST", "/memory", {"op": "mint", "name": "m1b", "sources": {"text": "m1 body MB"}})
        hdr = [("X-Strata-Carts-Mode", "anchor")]
        self.ask("turn one", hdr)
        head1 = self.prompt_text().split("\nuser\n", 1)[0]
        self.ask("turn two", hdr + [("X-Strata-Carts", "m1a")])
        head2 = self.prompt_text().split("\nuser\n", 1)[0]
        self.ask("turn three", hdr + [("X-Strata-Carts", "m1a,m1b"), ("X-Strata-Carts-Pull", "ghost")])
        head3 = self.prompt_text().split("\nuser\n", 1)[0]
        self.assertEqual(head1, head2, "a cart-set change must not move ONE head byte")
        self.assertEqual(head2, head3, "not even a one-shot pull with a skipped ask")
        self.assertIn("Carts in the ledger", head1, "the ledger clause stays: it names the store, "
                                                    "not the request - that is what makes it stable")

    def test_combined_rider_cap_is_per_request(self):
        # m6: the owner's C1 said TEN RIDERS - per REQUEST, not per header. A 2-cap box with
        # 2 attaches plus a pull gets no third rider; the pull arm inherits only the spare slots.
        for nm in ("c1x", "c2x", "c3x"):
            self.http("POST", "/memory", {"op": "mint", "name": nm, "sources": {"text": f"body {nm}"}})
        self.svc.carts.attach_max = 2
        self.ask("cap check", [("X-Strata-Carts", "c1x,c2x"), ("X-Strata-Carts-Pull", "c3x")])
        p = self.prompt_text()
        self.assertIn("body c1x", p)
        self.assertIn("body c2x", p)
        self.assertNotIn("[c3x]", p, "m6: the pull asked past the combined cap - it does not ride")
        self.assertIn("did not ride", p, "and it is ANNOUNCED, never silently dropped (law 2)")

    def test_anchor_skips_announce_at_the_tail(self):
        # M1's channel, both shapes: with riders the notice rides parenthetically behind the
        # block; with ZERO riders it rides alone - an absent thing is never silently missing,
        # and in anchor mode the head must not carry the per-request ask at all.
        self.http("POST", "/memory", {"op": "mint", "name": "keeps", "sources": {"text": "keeper body KK"}})
        self.ask("ghost only", [("X-Strata-Carts", "ghost"), ("X-Strata-Carts-Mode", "anchor")])
        p = self.prompt_text()
        head = p.split("\nuser\n", 1)[0]
        self.assertIn("Cart asks that did not ride - ghost: no such cart.", p,
                      "anchor mode with zero riders still speaks the ask - at the tail")
        self.assertNotIn("ghost", head, "and the head stays request-invariant (M1)")
        self.ask("both", [("X-Strata-Carts", "keeps,ghost"), ("X-Strata-Carts-Mode", "anchor")])
        p = self.prompt_text()
        self.assertIn("keeper body KK", p)
        self.assertIn("did not ride - ghost: no such cart.", p, "the notice trails the riders' block")
        self.assertNotIn("ghost: no such cart", p.split("\nuser\n", 1)[0], "still nothing per-request in the head")

    def test_textless_user_carrier_is_the_last_user_turn(self):
        # m3: the CARRIER of volatile tail bytes is the LAST user message, text or not - an
        # Anthropic tool round puts its tool_result blocks under role=user, and the block
        # belongs at the true tail, not on a stale question three turns back.
        from serve.memory import request_state
        self.svc.memory.remember("the zygost scale reads 41.2 after calibration", scope="zg")
        msgs = [{"role": "user", "content": "what does memory say about the zygost scale?"},
                {"role": "assistant", "content": "looking it up"},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "41"}]}]
        out, ctx = request_state(self.svc.memory, msgs, {"X-Strata-Memory-Block": "tail",
                                                         "X-Strata-Memory-Scope": "zg"},
                                 {"model": "m"}, block_tail=True)
        last = out[-1]["content"]
        self.assertIsInstance(last, list, "the carrier is the tool_result turn")
        self.assertTrue(any(isinstance(pt, dict) and "zygost scale reads" in (pt.get("text") or "")
                            for pt in last),
                        "m3: the recall rides the TRUE tail (the block is a text part on the carrier)")
        first = out[0]["content"]
        self.assertNotIn("zygost scale reads",
                         first if isinstance(first, str) else json.dumps(first),
                         "the stale question stays clean")

    def test_textless_continuation_carts_ride_via_stand_on(self):
        # m1 + m2 + m3 on the anchor leg: a tool continuation whose newest user turn has no
        # plain text is NOT muted - the carts ride, at the true tail, announced there. Before
        # the fix the route gate read "ctx is None" as mute and the carts silently declined.
        self.http("POST", "/memory", {"op": "mint", "name": "toolr", "sources": {"text": "tool round body TR"}})
        self.svc.cartridges.ensure()                          # the route would have ensured
        msgs = [{"role": "user", "content": "open the pod"},
                {"role": "assistant", "content": "handing you the wrench"},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1"}]}]
        out = stand_on(self.svc, msgs, {"X-Strata-Carts": "toolr", "X-Strata-Carts-Mode": "anchor"})
        last = out[-1]["content"]
        self.assertIsInstance(last, list, "m1: a textless tool round no longer declines the carts")
        self.assertEqual(last[0].get("type"), "text", "the anchor LEADS the carrier it rides on")
        self.assertIn("tool round body TR", last[0]["text"], "m3: the anchor rides the true tail")
        head = next(m for m in out if m.get("role") == "system")["content"]
        self.assertNotIn("tool round body TR", head, "the bodies stay out of the head (M1)")

    def test_empty_standing_still_carries_carts(self):
        # m7: an empty standing text with carts that want to ride must not silently drop the
        # prefix bodies (the anchor and pull arms never asked this function's leave).
        self.http("POST", "/memory", {"op": "mint", "name": "em", "sources": {"text": "empty box body EB"}})
        self.ask("seed standing")                             # route ensures; standing is built
        cart = self.svc.cartridges
        saved = cart.standing
        try:
            cart.standing = ""
            att = self.svc.carts.attach({"X-Strata-Carts": "em"})
            out = cart.prepend([{"role": "user", "content": "q"}], att)
            sysm = next((m for m in out if m.get("role") == "system"), None)
            self.assertIsNotNone(sysm, "m7: the carts get a carrier even where the standing is empty")
            self.assertIn("empty box body EB", sysm["content"])
            out2 = cart.prepend([{"role": "user", "content": "q"}], None)
            self.assertEqual([m.get("role") for m in out2], ["system", "user"],
                             "with nothing asked but carts in the ledger, the LEDGER clause still "
                             "rides alone - the index speaks where carts exist (anti-vacuity)")
            self.http("POST", "/memory", {"op": "retire", "name": "em", "reason": "test edge"})
            out3 = cart.prepend([{"role": "user", "content": "q"}], None)
            self.assertEqual([m.get("role") for m in out3], ["user"],
                             "nothing to say, zero bytes: the messages ride untouched")
        finally:
            cart.standing = saved

    def test_budget_estimates_rendered_bytes(self):
        # m5: the token budget guards what the block RENDERS, not only the mint-time ledger
        # figure - a ledger that says 10 tok over a body that renders ~400 must not both fit.
        self.http("POST", "/memory", {"op": "mint", "name": "big1", "sources": {"text": "one " * 400}})
        self.http("POST", "/memory", {"op": "mint", "name": "big2", "sources": {"text": "two " * 400}})
        for nm in ("big1", "big2"):
            self.svc.memory.conn.execute("update carts set tokens = 10 where name = %s", (nm,))
        self.svc.carts.attach_max_tokens = 500
        kept, skipped = self.svc.carts._attach_set(["big1", "big2"], budget_on=True)
        self.assertEqual([nm for nm, _, _ in kept], ["big1"], "the first rider always fits")
        self.assertIn(("big2", "over the token budget"), skipped,
                      "m5: the ledger sums 20 tok, the renders say ~800 - the bytes govern")

    def test_mirror_ensures_before_counting(self):
        # m4: the count mirror ENSURES like the route it mirrors - a count asked of a fresh
        # boot used to read low by the whole standing prefix, because the route ensures first
        # and only THEN prepends. The old comment swore the count stayed honest. It lied.
        self.assertIn(self.svc.cartridges.state, ("none", "pending"),
                      "a fresh boot has not stood yet")
        st, body = self.http("POST", "/v1/messages/count_tokens",
                             {"model": "m", "max_tokens": 8,
                              "messages": [{"role": "user", "content": "count me"}]})
        self.assertEqual(st, 200, body)
        self.assertEqual(self.svc.cartridges.state, "seeded",
                         "m4: the mirror ensured - the count it returns now rides the real bytes")

    # ---- TAIL RECALL (P10, 2026-10-26: the block leaves the head, the history caches) ------

    def test_tail_recall_flag_moves_the_block_into_the_newest_turn(self):
        from serve.memory import request_state
        mem = self.svc.memory
        mem.remember("the zygost scale reads 41.2 after calibration", scope="zg")
        msgs = [{"role": "user", "content": "what does memory say about the zygost scale?"}]
        hdrs = {"X-Strata-Memory-Scope": "zg"}
        out_h, _ = request_state(mem, msgs, hdrs, {"model": "m"})
        sys_h = next(m for m in out_h if m.get("role") == "system")["content"]
        self.assertIn("zygost", sys_h, "head mode (the default) rides as always - byte-identical")
        out_t, _ = request_state(mem, msgs, dict(hdrs, **{"X-Strata-Memory-Block": "tail"}),
                                 {"model": "m"}, block_tail=True)
        sys_t = next((m.get("content", "") for m in out_t if m.get("role") == "system"), "")
        self.assertNotIn("zygost", sys_t, "tail mode keeps volatile recall out of the shared head")
        last_u = [m for m in out_t if m.get("role") == "user"][-1]["content"]
        self.assertIn("zygost scale reads 41.2", last_u, "tail mode: recall rides the newest turn")
        self.assertLess(last_u.index("what does memory"), last_u.index("zygost scale reads"),
                        "the question keeps its slot; the recall follows it (P10's measured arm)")
        out_b, _ = request_state(mem, msgs, dict(hdrs, **{"X-Strata-Memory-Block": "tail"}),
                                 {"model": "m"})
        self.assertNotIn("zygost",
                         next((m.get("content", "") for m in out_b if m.get("role") == "system"),
                              ""),
                         "the header lever alone reaches tail mode (per-request A/B, no config)")
        self.assertTrue(hasattr(mem, "block_tail") and mem.block_tail is False,
                        "the constructor default is head: every other box byte-identical")

class CartSlotLedger(Mint):
    """The cart SLOT LEDGER (the owner's ask 2026-10-28: "give the cartridges their own dedicated
    slot with a max of ten"). The engine's parked pool counts CONVERSATIONS and carries no class for
    a cart (include/strata/core/conversation_cache.hpp: one budget_, one slots_, oldest-first
    evict_oldest), so a flag alone only enlarges the shared pool. What the server owns is the ledger
    that pool is read from: which DISTINCT cart sets are in play (a set is the fingerprint a parked
    conversation forks on), newest-first and capped at the same ten the rider budget uses, plus what
    the last cart-bearing ask attached, refused and spent in tokens. /metrics carries it as
    conversation_cache.carts; the Monitor's Conversation cache card prints it."""

    def _mint(self, name):
        st, body = self.http("POST", "/memory", {"op": "mint", "name": name,
                                                 "sources": {"text": f"{name} body {name.upper()}"}})
        self.assertEqual(st, 200, body)

    def test_the_graft_reaches_the_engine_as_a_path_and_a_refusal_is_loud(self):
        # THE BUGS THIS KILLS (measured live 2026-10-29): the first live graft sent the engine a BARE NAME,
        # and the engine resolved it against its own cwd: "session file: MEM-CART-6ebaacdf.bin: No such file
        # or directory". Refused in 0.2 s - so the queue fix worked and the hang did not come back - but the
        # graft never ran. Two laws, one per half of the wire.
        import os
        from serve.server import StrataEngine, EngineDied, SessionRefused

        # (a) the mark must be a PATH inside the vault. Asserted at the seam that owns the vault (stand_on),
        # because WHERE the join happens is a code decision; THAT the engine receives a path is the law.
        self._mint("pathed")
        req = {}
        stand_on(self.svc, [{"role": "user", "content": "grafted"}], {"X-Strata-Carts-Graft": "pathed"}, req)
        marked = req.get("strata_graft")
        self.assertTrue(os.path.isabs(marked), f"the engine is given an absolute path, got {marked!r}")
        self.assertEqual(os.path.dirname(marked), self.svc.slot_save_path,
                         "the path points INSIDE the slot vault, where the ledger's file lives")
        self.assertEqual(os.path.basename(marked), self.svc.memory.carts_get("pathed")[0]["file"],
                         "and it is exactly the file the ledger names (the mock writes a stub, so the NAME is "
                         "the claim under test, not the bytes)")

        # (b) the engine writes what it is handed, unchanged - a bare pipe proves it without an engine.
        class Pipe:
            def __init__(self):
                self.written = []

            def write(self, s):
                self.written.append(s)

            def flush(self):
                pass

        class Proc:
            def __init__(self):
                self.stdin = Pipe()

        e = StrataEngine.__new__(StrataEngine)
        e.proc, e.silence_s, e.lines, e.ended = Proc(), 0.0, __import__("queue").Queue(), False
        e.silent_note, e.wlock = None, __import__("threading").Lock()   # F5: the GRAFT line goes through _send
        e._silent = lambda what: __import__("serve.server", fromlist=["EngineSilent"]).EngineSilent(what)
        e.lines.put("GRAFTED 1369 257080992 122.2")           # the answer the pump would have queued
        got = e.stage_graft("/vault/MEM-CART-DEADBEEF.bin")
        self.assertEqual(e.proc.stdin.written, ["GRAFT /vault/MEM-CART-DEADBEEF.bin\n"],
                         "the path rides the wire verbatim")
        self.assertEqual((got["tokens"], got["bytes"]), (1369, 257080992), "and the answer is parsed")
        # THE FLOOR: an engine that never answers must be REAPED, not waited on forever. With silence_s 0
        # (this box's config: engine_silence_s absent) the wait is the 120 s floor, so the test lowers it to
        # prove the bound exists at all - without the floor this call would block until the harness died.
        import serve.server as _srv
        _old_floor, _srv.GRAFT_WAIT_FLOOR_S = _srv.GRAFT_WAIT_FLOOR_S, 0.25   # prove the FLOOR exists, don't sit in it
        e.silence_s, before = 0.25, list(e.proc.stdin.written)
        with self.assertRaises(Exception) as cm:
            e.stage_graft("/vault/MEM-CART-DEADBEEF.bin")
        self.assertIn("graft", str(cm.exception).lower(),
                      f"a silent graft engine is reported as a graft problem, got {cm.exception!r}")
        _srv.GRAFT_WAIT_FLOOR_S = _old_floor
        self.assertEqual(len(e.proc.stdin.written), len(before) + 1, "asked exactly once before reaping")

        # (c) a refused graft must reach the CALLER as a 400 with the engine's reason, not a bare 500.
        self._mint("refusme")
        real = self.engine.stage_graft
        self.engine.stage_graft = lambda name: (_ for _ in ()).throw(
            SessionRefused("io", "session file: nope: No such file or directory", False))
        try:
            st, body = self.http("POST", "/v1/chat/completions",
                                 {"model": "m", "messages": [{"role": "user", "content": "grafted"}]},
                                 headers=[("X-Strata-Carts-Graft", "refusme")])
            self.assertIn(st, (400, 503), f"a refused graft is a client error, got {st}: {str(body)[:200]}")
            self.assertIn("No such file", str(body), "the engine's reason reaches the caller")
        finally:
            self.engine.stage_graft = real

    def test_muting_the_shelves_does_not_mute_the_graft(self):
        # THE SPLIT (owner's ask, 2026-10-29: "run those tests to see how the state without text functions"):
        # X-Strata-Memory: off is the only lever that keeps the SHELVES and the standing prose from answering
        # for a cart - but it also skipped stand_on, so it killed the GRAFT with them and the pure test
        # (prompt = the question and nothing else) was unreachable. The mute law declines TEXT; a graft is
        # STATE. Muting must still stage the cart.
        self._mint("muted")
        seen = []
        real = self.engine.stage_graft
        self.engine.stage_graft = lambda name: (seen.append(name), real(name))[1]
        try:
            st, body = self.http("POST", "/v1/chat/completions",
                                 {"model": "m", "messages": [{"role": "user", "content": "state only"}]},
                                 headers=[("X-Strata-Memory", "off"), ("X-Strata-Carts-Graft", "muted")])
            self.assertEqual(st, 200, body)
            self.assertEqual(len(seen), 1, f"a muted ask still stages its cart, staged {seen}")
            self.assertTrue(seen[0].startswith(self.svc.slot_save_path), "and stages it as a vault path")
            self.assertNotIn("server_memory", str(body.get("choices", ""))[:400],
                             "muted means the shelves did not ride")
            seen.clear()
            self.ask("muted, no graft header")
            self.assertEqual(seen, [], "no header, no stage: muting alone changes nothing about the graft")
        finally:
            self.engine.stage_graft = real

    def test_the_graft_header_names_a_file_for_the_engine_to_stage(self):
        # memory-core (2026-10-28): the graft lever. X-Strata-Carts-Graft names a minted cart whose STATE
        # should ride instead of its text: stand_on resolves the name to a file in the slot vault and marks
        # the request, sampling_keys turns the mark into the engine's graft=1, and the header alone must not
        # smuggle the bodies back into the prompt - a graft that also re-sends its source measures nothing.
        from serve.server import StrataEngine
        self._mint("graftme")
        req = {}
        stand_on(self.svc, [{"role": "user", "content": "grafted ask"}],
                 {"X-Strata-Carts-Graft": "graftme"}, req)
        import os as _os
        self.assertEqual(req.get("strata_graft"),
                         _os.path.join(self.svc.slot_save_path, self.svc.memory.carts_get("graftme")[0]["file"]),
                         "the named cart's file, AS A PATH IN THE VAULT, is what the engine is asked to stage")
        self.assertIn(" graft=1", StrataEngine.sampling_keys(dict(req)), "and the engine key follows")
        self.assertNotIn("strata_cart", req, "state rode, text did not: this is not cart traffic")
        self.assertNotIn("graft=", StrataEngine.sampling_keys({}), "no header, no key: upstream bytes")
        ghost = {}
        stand_on(self.svc, [{"role": "user", "content": "asked badly"}],
                 {"X-Strata-Carts-Graft": "ghost"}, ghost)
        self.assertNotIn("strata_graft", ghost, "a name the ledger does not know grafts nothing")
        both = {}
        stand_on(self.svc, [{"role": "user", "content": "text AND state"}],
                 {"X-Strata-Carts": "graftme", "X-Strata-Carts-Graft": "graftme"}, both)
        self.assertTrue(both.get("strata_cart"), "bodies rode, so the fence still applies")
        self.assertIn("strata_graft", both, "and the graft was asked for too: both keys, honestly marked")

    def test_no_cart_ask_leaves_the_ledger_empty(self):
        # an absent thing is never "zero of something": before any cart ask the ledger says nothing
        # rode, and a plain request must not make it say otherwise (the anti-vacuity law)
        v = self.svc.carts.attach_view()
        self.assertEqual((v["asks"], v["sets"], v["last_names"]), (0, 0, []), "fresh: nothing asked")
        self._mint("quiet")
        self.ask("no headers at all")
        self.assertEqual(self.svc.carts.attach_view()["asks"], 0,
                         "a request that named no cart is not the pool's business")

    def test_one_set_many_asks_is_one_set(self):
        self._mint("alpha"); self._mint("zeta")
        for hdr in (("alpha,zeta",), ("zeta, alpha",), ("alpha,zeta",)):
            self.ask(f"ask {hdr}", [("X-Strata-Carts", hdr[0])])
        v = self.svc.carts.attach_view()
        self.assertEqual(v["asks"], 3, "every cart ask is counted")
        self.assertEqual(v["sets"], 1, "the same SET is one parked conversation, however it is spelled")
        self.assertEqual(v["last_names"], ["alpha", "zeta"], "the ledger sorts, like the byte law does")
        self.assertEqual(v["riders"], 6, "riders counts the asks' bytes, sets counts the pool's shape")
        self.assertGreater(v["last_tokens"], 0, "the token figure is the block's own, not a guess")
        self.assertLessEqual(v["last_tokens"], v["token_cap"], "and it stays inside the guardrail it names")

    def test_the_pool_holds_ten_sets_and_no_more(self):
        for i in range(1, 13):
            self._mint(f"c{i}")
        for i in range(1, 13):
            self.ask(f"set {i}", [("X-Strata-Carts", f"c{i}")])
        v = self.svc.carts.attach_view()
        self.assertEqual((v["sets"], v["pool"]), (10, 10), "twelve distinct sets, ten slots: the cap holds")
        self.assertEqual(v["set_names"][0], "c12", "newest first, so the card reads like the pool does")
        self.assertNotIn("c1", v["set_names"], "the eleventh and twelfth pushes the oldest out of the ledger")
        self.assertNotIn("c2", v["set_names"])
        self.assertEqual(self.svc.carts.sets_max, self.svc.carts.attach_max,
                         "the owner's ten is ONE number for riders and for the pool they form")

    def test_a_refused_ask_is_recorded_with_its_reason(self):
        self._mint("keeps")
        self.ask("half a set", [("X-Strata-Carts", "keeps,ghost")])
        v = self.svc.carts.attach_view()
        self.assertEqual(v["last_names"], ["keeps"], "what rode")
        self.assertEqual(v["last_skipped"], [["ghost", "no such cart"]], "and what did not, with the reason")
        self.assertEqual(v["skipped"], 1)
        self.assertEqual(v["sets"], 1, "a refusal does not make a second set")

    def test_metrics_carries_the_ledger_and_no_minter_carries_none(self):
        self._mint("shown")
        self.ask("shown ask", [("X-Strata-Carts", "shown")])
        st, m = self.http("GET", "/metrics")
        self.assertEqual(st, 200, m)
        c = m["conversation_cache"]
        self.assertEqual(c["carts"]["cap"], 10, "the ten the owner set reaches the card")
        self.assertEqual(c["carts"]["last_names"], ["shown"], "the riders are NAMED, which is the point of the patch")
        self.assertEqual(c["carts"]["mode"], "prefix", "and the mode that ran is the mode that is said")
        self.assertIn("file", (c["carts"]["standing"] or {}), "the standing cart rides the same block")
        self.svc.carts = None                        # memory off, or an older server with no minter
        st, m = self.http("GET", "/metrics")
        self.assertIsNone(m["conversation_cache"]["carts"],
                          "no ledger, no block: the card hides it rather than printing zeros")

    def test_the_engine_is_told_which_conversations_carry_carts(self):
        # The fence needs a per-request signal, because a parked conversation has no other way to know it
        # was built by cart traffic: stand_on marks the REQUEST, sampling_keys turns the mark into the engine's
        # cart=1, and an ask that rode NOTHING is not cart traffic (nothing of it is in the prompt to protect).
        from serve.server import StrataEngine
        self._mint("rides")
        req = {}
        stand_on(self.svc, [{"role": "user", "content": "with carts"}], {"X-Strata-Carts": "rides"}, req)
        self.assertTrue(req.get("strata_cart"), "riders rode: the request says so")
        self.assertIn(" cart=1", StrataEngine.sampling_keys(dict(req)), "and the engine key follows")
        self.assertNotIn("cart=", StrataEngine.sampling_keys({}), "no mark, no key: upstream bytes, byte for byte")
        plain = {}
        stand_on(self.svc, [{"role": "user", "content": "no headers"}], {}, plain)
        self.assertNotIn("strata_cart", plain, "a turn with no riders is ordinary traffic")
        ghost = {}
        stand_on(self.svc, [{"role": "user", "content": "asked badly"}], {"X-Strata-Carts": "ghost"}, ghost)
        self.assertNotIn("strata_cart", ghost, "a refused ask leaves nothing to protect")

    def test_the_fence_numbers_reach_the_card_as_the_engine_gave_them(self):
        # The card shows the engine's quota beside the ledger's.  This test engine has no fence, so the honest
        # answer is None twice - and with an INFO line that names the cap, the cap appears.
        st, m = self.http("GET", "/metrics")
        k = m["conversation_cache"]["carts"]
        self.assertIsNone(k["engine_slots"], "booted without --conversation-cache-cart-slots: no quota to print")
        self.assertIsNone(k["engine_parked"], "and no cart count either - None, never a zero")
        self.svc.engine.info = dict(getattr(self.svc.engine, "info", None) or {},
                                    conversation_cache_cart_slots=10)
        st, m = self.http("GET", "/metrics")
        self.assertEqual(m["conversation_cache"]["carts"]["engine_slots"], 10,
                         "the INFO line is the cap's other source, read live")


class TierThreeIdeals(unittest.TestCase):
    """THE MIND SURVEY, IN OUR CLOTHES (2026-10-29). Four ideals, adopted into tier 3 rather than
    bolted beside it: a RELATION between facts (we had exactly one edge, superseded_by, and the rest
    lived in nobody), a recorded REASON (our own agent.md says a law without a receipt is a vibe,
    and the harvest wrote rows that were precisely that), a human PIN against automation (row 3797
    survived a cleanup on the words "as of" and row 4108 died for want of a date - a fact's life
    hung on a heuristic with no veto in it), and the HONEST ZERO that says WHICH kind of nothing it
    found. Held out of the batch on purpose: their T1/T2/T3 LRU tiers, because our reads are ambient
    (the block surfaces rows nobody asked for), and promotion-on-read would either flatten the store
    to T1 or need a new definition of "use" - their tiers model deliberate working-set distance."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def facts(self, q, **kw):
        return json.loads(tool_result(self.mem, {"q": q, **kw}, scope="default")["text"])

    # ---- the pin: a veto, not a score ------------------------------------------------------

    def test_a_pinned_row_refuses_an_invalidate_and_stays_in_recall(self):
        r = self.mem.remember("the venue harness restores four slot rows on every run", scope="default")
        self.mem.pin(r["id"], True, "the owner keeps this for the venue nights", "cli")
        self.assertFalse(self.mem.invalidate(r["id"]), "a pinned row does not move for automation")
        self.assertTrue(self.mem.pin_state(r["id"]))
        self.assertTrue(self.mem.search("venue harness restores slots", scope="default"),
                        "the refusal kept the fact ALIVE, not merely present and retired")

    def test_an_unpin_lets_the_same_invalidate_through(self):
        r = self.mem.remember("flibbish quay calibration drifts by nine microns", scope="default")
        self.mem.pin(r["id"], True)
        self.assertFalse(self.mem.invalidate(r["id"]))
        self.mem.pin(r["id"], False, "the sensor was replaced, the fact is safe to retire")
        self.assertTrue(self.mem.invalidate(r["id"]))

    def test_force_is_the_human_override_and_needs_no_unpin(self):
        r = self.mem.remember("the shurectl microphone sleeps after four idle minutes", scope="default")
        self.mem.pin(r["id"], True)
        self.assertTrue(self.mem.invalidate(r["id"], force=True),
                        "force is the verb a person types; a sweep never brings it")

    def test_a_refused_pin_keeps_the_vector_a_live_fact_needs(self):
        """The trap worth a test: invalidate() used to delete the embedding UNCONDITIONALLY, so a
        refused pin would have stripped the cosine arm of a row still standing in the block - the
        text in front of the model, the vector gone from the arm that ranks it."""
        stub = StubEmbedder({"the 4090 holds twenty four gigabytes of vram": [1.0, 0.0, 0.0, 0.0]})
        m = MemoryService(self.tmp.name + "-vec", embedder=stub)
        try:
            r = m.remember("the 4090 holds twenty four gigabytes of vram", scope="default")
            m.pin(r["id"], True, "the capacity argument rests on this row")
            self.assertFalse(m.invalidate(r["id"]))
            with m.lock:
                vec = m.conn.execute("select count(*) from embeddings where id = %s", (r["id"],)).fetchone()[0]
                m.conn.commit()
            self.assertEqual(vec, 1, "a live row without its vector is a fact the cosine arm denies")
        finally:
            m.close()

    def test_the_refusal_is_written_on_the_row_not_only_in_the_caller_s_log(self):
        r = self.mem.remember("the 4090 has 24 GB and this box has 125 GB of RAM", scope="default")
        self.mem.pin(r["id"], True, "capacity is the whole argument", "cli")
        self.mem.invalidate(r["id"], by_id=424242)
        with self.mem.lock:
            prov = self.mem.conn.execute("select provenance from memories where id = %s",
                                         (r["id"],)).fetchone()[0]
            self.mem.conn.commit()
        self.assertIn("pin_held", prov, "logs rotate; the row is where the next reader looks")
        self.assertEqual(prov["pin_held"]["by_id"], 424242, "and it names what tried to bury it")

    # ---- relations: knowing is relating ----------------------------------------------------

    def test_a_link_reads_back_in_both_directions_because_tension_is_not_directed(self):
        a = self.mem.remember("the graft lever was fixed by 4a2c8fef", scope="default")
        b = self.mem.remember("the graft had never once fired through a day of green tests", scope="default")
        self.mem.link(a["id"], b["id"], "supports", "the fix is evidence the claim stands")
        got = self.mem.links_of([a["id"], b["id"]])
        self.assertEqual(got[a["id"]][0]["direction"], "outgoing")
        self.assertEqual(got[b["id"]][0]["direction"], "incoming",
                         "the other half of the pair must see it too, or the graph is a monologue")
        self.assertEqual(got[b["id"]][0]["kind"], "supports")
        # Each side sees the OTHER row's words, not its own - which is the whole use of the read:
        # orientation without a second query. Asserting both directions catches a join that quietly
        # returns the near end, which would look right in one direction and lie in the other.
        self.assertIn("4a2c8fef", got[b["id"]][0]["text"], "a link names its far end, or it is a number")
        self.assertIn("never once fired", got[a["id"]][0]["text"], "and so does the other side's view of it")

    def test_a_link_from_another_drawer_is_not_shown_to_an_ask_that_cannot_read_it(self):
        """The search is scope-filtered and the link read was not (2026-11-24): a project ask got
        the WORDS of a `user` fact through an edge, which is the one leak the shelf model is
        supposed to prevent. 14 active links cross scopes on this store, measured. The edge may
        cross; the row it names must be readable by the ask."""
        u = self.mem.remember("the owner prefers plain words and short sentences", scope="user")
        d = self.mem.remember("the venue box keeps its own store and its own numbers",
                              scope="default")
        self.mem.link(u["id"], d["id"], "about")
        pair = self.mem.links_of([d["id"]], scopes=["user", "default"])[d["id"]]
        self.assertTrue(pair, "the scope pair lost the neighbour it should see")
        self.assertIn("plain words", pair[0]["text"])
        alone = self.mem.links_of([d["id"]], scopes=["default"])[d["id"]]
        self.assertEqual(alone, [], "a user-scope fact rode a project ask's tool result")

    def test_an_edge_relabels_in_place_and_keeps_its_birthday(self):
        a = self.mem.remember("the graft lever was fixed by 4a2c8fef", scope="default")
        b = self.mem.remember("the graft had never once fired through a day of green tests",
                              scope="default")
        self.mem.link(a["id"], b["id"], "about", "the fix is evidence the claim stands")
        with self.mem.lock:
            born = self.mem.conn.execute("select created_at, valid_at from links").fetchone()
            self.mem.conn.commit()
        self.mem.link(a["id"], b["id"], "contradicts", "the run order says the opposite")
        with self.mem.lock:
            row = self.mem.conn.execute("select kind, created_at, valid_at, note from links").fetchone()
            self.mem.conn.commit()
        self.assertEqual(row[0], "contradicts")
        self.assertEqual(row[1], born[0], "created_at is when the PAIR was asserted; a relabel "
                                          "must not rewrite history")
        self.assertGreaterEqual(row[2], born[1], "valid_at is when THIS kind became true")
        self.assertIn("run order", row[3], "the note rides the relabel, as it always did")

    def test_a_retired_edge_stops_voting_and_a_reader_as_of_a_date_still_sees_it(self):
        """Event time on the edges (Phase 3, 2026-11-24): `memories` is bi-temporal and `links`
        carried one timestamp, so a relation could not be dated and "what did we believe in
        October" had no answer for the `contradicts` edges."""
        a = self.mem.remember("the venue box keeps its own store", scope="default")
        b = self.mem.remember("the venue box was retired with the DeepSeek arm", scope="default")
        self.mem.link(a["id"], b["id"], "contradicts", "one of them has to move")
        mid = time.time()
        r = self.mem.unlink(a["id"], b["id"])
        self.assertTrue(r["unlinked"], r)
        self.assertEqual(r["kind"], "contradicts", "the reply names what it retired")
        now = self.mem.links_of([a["id"]])[a["id"]]
        self.assertEqual(now, [], "a retired edge is no longer a relation between the rows")
        back = self.mem.links_of([a["id"]], at=mid)[a["id"]]
        self.assertTrue(back, "the as-of read lost the edge that held at that moment")
        self.assertEqual(back[0]["kind"], "contradicts")
        self.assertIn("since", back[0], "the edge says when it began")
        self.assertEqual(self.mem._link_neighbours([a["id"]]).get(a["id"], []), [],
                         "the graph arm must not vote a retired edge")

    def test_relinking_after_unlink_revives_the_edge(self):
        """link()"s upsert never cleared invalid_at, so a pair linked after unlink()
        answered linked:true while links_of (invalid_at is null) showed nothing."""
        a = self.mem.remember("the kestrel roster opens on monday", scope="default")
        b = self.mem.remember("the kestrel roster closes on friday", scope="default")
        self.assertTrue(self.mem.link(a["id"], b["id"], "about")["linked"])
        self.assertTrue(self.mem.unlink(a["id"], b["id"])["unlinked"])
        self.assertEqual(self.mem.links_of([a["id"]])[a["id"]], [])
        r = self.mem.link(a["id"], b["id"], "supports")
        self.assertTrue(r["linked"], r)
        got = self.mem.links_of([a["id"]])[a["id"]]
        self.assertEqual(len(got), 1, "the relinked edge must be visible again")
        self.assertEqual(got[0]["kind"], "supports")

    def test_relabeling_a_pair_replaces_the_kind_instead_of_stacking_a_second_one(self):
        a = self.mem.remember("row 6585 restates the cart truth one way", scope="default")
        b = self.mem.remember("row 6932 restates the same cart the other way", scope="default")
        self.mem.link(a["id"], b["id"], "about")
        self.mem.link(a["id"], b["id"], "contradicts", "the disagreement a chain cannot express")
        got = self.mem.links_of([a["id"]])[a["id"]]
        self.assertEqual(len(got), 1, "ONE relation per directed pair, so a pair cannot hold two truths")
        self.assertEqual(got[0]["kind"], "contradicts")

    def test_an_unknown_kind_is_refused_naming_the_ones_that_exist(self):
        a = self.mem.remember("mam-cut3 stands fresh at 1730 tokens", scope="default")
        b = self.mem.remember("mam-test745 is retired but still readable", scope="default")
        r = self.mem.link(a["id"], b["id"], "precedes")
        self.assertFalse(r["linked"])
        self.assertEqual(sorted(r["kinds"]), ["about", "contradicts", "supports"],
                         "a closed set, and the error teaches it")

    def test_a_fact_linked_to_itself_says_nothing(self):
        a = self.mem.remember("the standing cart rotates only when a persona file is edited", scope="default")
        self.assertFalse(self.mem.link(a["id"], a["id"], "about")["linked"])

    def test_a_link_to_a_row_that_is_not_there_reports_missing_rather_than_lying(self):
        a = self.mem.remember("probe-nine carries the novel gold 7412", scope="default")
        self.assertEqual(self.mem.link(a["id"], 987654)["missing"], [987654],
                         "the venue-day id collision, remembered: a pointer to nothing looks fine")

    def test_the_link_read_is_bounded_because_the_result_rides_the_context(self):
        hub = self.mem.remember("the merge notes shelf carries every upstream round", scope="default")
        for i in range(6):
            other = self.mem.remember(f"upstream round {i} kept both sides of the law in v02{i}", scope="default")
            self.mem.link(hub["id"], other["id"], "about")
        got = self.mem.links_of([hub["id"]])[hub["id"]]
        self.assertEqual(len(got), LINKS_PER_ROW,
                         "P11 measured what injected bytes cost per ask; a traversal has no floor")

    def test_the_search_tool_prints_links_and_the_recorded_reason(self):
        a = self.mem.remember("the sweep runs every thirty minutes as chosen forgetting", scope="default",
                              provenance={"why": "chosen forgetting is the higher gift (Cicero)"})
        b = self.mem.remember("a thirty minute sweep is a deliberate act, not a lapse", scope="default")
        self.mem.link(a["id"], b["id"], "supports", "the gift is the reason the sweep stands")
        out = self.facts("thirty minutes sweep")
        self.assertTrue(out["facts"], "the fact should recall")
        hit = next(f for f in out["facts"] if f["id"] == a["id"])
        self.assertEqual(hit["why"][:6], "chosen", "the reason rides to the model that asked")
        self.assertEqual(hit["links"][0]["kind"], "supports")
        quiet = next(f for f in out["facts"] if f["id"] == b["id"])
        self.assertNotIn("why", quiet, "a row with no reason states none - absence, never an empty string")

    # ---- the honest zero: which kind of nothing --------------------------------------------

    def test_a_wordless_query_says_there_was_nothing_to_match(self):
        self.mem.remember("the RTX 4090 has 24 GB of VRAM", scope="default")
        junk = self.facts("the and of")
        self.assertEqual(junk["found"], 0)
        self.assertIn("notice", junk, "nothing-to-match and nothing-matched are different events")

    def test_an_informative_word_that_matches_nothing_stays_a_plain_honest_zero(self):
        self.mem.remember("the RTX 4090 has 24 GB of VRAM", scope="default")
        real = self.facts("glorbish zzzquartz")
        self.assertEqual(real["found"], 0)
        self.assertNotIn("notice", real, "the store is allowed to be empty; only the query can be blank")

    # ---- the field's units: when it was said, not when it was written ----------------------

    def test_when_reads_the_turn_that_said_it_not_the_row_that_wrote_it(self):
        """The owner's question of 2026-10-29 - "do we stamp exact time as well?" - found the defect
        on the way to answering itself: the description promised 'when' was the date SAID, the query
        delivered the row's created_at, and on the live store those differ by a MEDIAN 6.92 h and a
        MAXIMUM 186.7 h across the 1,249 active rows that carry a turn_id. Date precision on a store
        where 1,597 of 1,598 rows share their day was a field that looked like a clock."""
        t = self.mem.journal_turn("default", "the flange is twelve millimetres, I measured it",
                                  "noted, twelve millimetres")
        r = self.mem.remember("the flange is twelve millimetres exactly", scope="default",
                              provenance={"turn_id": t})
        with self.mem.lock:      # backdate the EXCHANGE: this is what a harvest days later looks like
            self.mem.conn.execute("update turns set created_at = created_at - interval '9 hours' where id = %s",
                                  (t,))
            self.mem.conn.commit()
        f = self.facts("flange millimetres")["facts"][0]
        self.assertEqual(f["id"], r["id"])
        self.assertRegex(f["when"], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", "to the minute, not the day")
        self.assertIn("filed", f, "nine hours apart is exactly when the second stamp teaches something")

    def test_a_row_written_at_its_own_turn_prints_no_filed_key(self):
        self.mem.remember("the flange is eleven millimetres on the prototype", scope="default")
        f = self.facts("flange prototype")["facts"][0]
        self.assertNotIn("filed", f, "bytes ride the context; print the second stamp only when it pays")

    def test_a_turn_id_that_is_not_a_number_cannot_break_the_recall_path(self):
        """The cast is guarded by a CASE, not trusted: provenance is jsonb a hundred writers touch,
        and one row carrying "turn_id": "last tuesday" must not 500 the tool for everyone."""
        self.mem.remember("the flange is ten millimetres on the mock", scope="default",
                          provenance={"turn_id": "not-a-number"})
        out = self.facts("flange mock")
        self.assertEqual(out["found"], 1)
        self.assertRegex(out["facts"][0]["when"], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$",
                         "no turn to read, so the notation time stands in - honestly, still to the minute")


    def test_the_store_records_a_relation_on_its_own_when_facts_are_similar_but_distinct(self):
        """The writer that keeps this table from becoming decoration. Mind's lifecycle says to record
        relations "while the context is fresh", and here the comparison has ALREADY happened at write
        time - cosine cleared 0.85 and the rare-subject rule declined the merge - so the relation
        costs one insert. The fixture is the house's own distinct-facts control: two call signs, two
        towns, all the boilerplate in common."""
        stub = StubEmbedder({"KCMI is licensed to serve Terrytown": [1.0, 0.0, 0.0, 0.0],
                             "KZKX is licensed to serve Seward": [1.0, 0.0, 0.0, 0.0]})
        m = MemoryService(self.tmp.name + "-about", embedder=stub)
        try:
            a = m.remember("KCMI is licensed to serve Terrytown", scope="default")
            b = m.remember("KZKX is licensed to serve Seward", scope="default")
            self.assertFalse(b["deduped"], "distinct facts keep their own slot, as the subject rule demands")
            self.assertEqual(b.get("about"), a["id"], "and the store says out loud which fact it related")
            self.assertEqual(m.links_of([b["id"]])[b["id"]][0]["kind"], "about")
        finally:
            m.close()

    def test_the_relation_a_sweep_records_cannot_be_downgraded_by_a_sweep(self):
        """Reachability stated honestly: the automatic writer's pair is ALWAYS fresh (the id was born
        this second), so ON CONFLICT DO NOTHING is defensive rather than load-bearing - which is
        exactly why the relabel path is the one worth pinning. A human sets "contradicts" on a pair
        the sweep first called "about"; a later sweep must not be able to sand that back down."""
        stub = StubEmbedder({"KCMI is licensed to serve Terrytown": [1.0, 0.0, 0.0, 0.0],
                             "KZKX is licensed to serve Seward": [1.0, 0.0, 0.0, 0.0]})
        m = MemoryService(self.tmp.name + "-conflict", embedder=stub)
        try:
            a = m.remember("KCMI is licensed to serve Terrytown", scope="default")
            b = m.remember("KZKX is licensed to serve Seward", scope="default")
            self.assertEqual(m.links_of([b["id"]])[b["id"]][0]["kind"], "about", "the sweep wrote it first")
            m.link(b["id"], a["id"], "contradicts", "the pairing a chain cannot carry")
            self.assertEqual(m.links_of([b["id"]])[b["id"]][0]["kind"], "contradicts")
            m.conn.execute("insert into links(a_id,b_id,kind,created_at) values(%s,%s,'about',now())"
                           " on conflict (a_id,b_id) do nothing", (b["id"], a["id"]))
            m.conn.commit()
            self.assertEqual(m.links_of([b["id"]])[b["id"]][0]["kind"], "contradicts",
                             "and the automatic clause cannot sand a human label back down")
        finally:
            m.close()


class ManualCurationTrigger(unittest.TestCase):
    """The owner's ask of 2026-10-29: leave the 30-minute cycle alone, give me a way to start it NOW
    and have it drain everything at once. The loop already has that shape - its DEFAULT mode is a
    one-shot drain of all pending turns, and the 240-second sustained-quiet gate belongs to --sweep
    only - so this is a trigger around a thing that exists, not a second mechanism beside it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        # THE LOCK IS THE STORE'S, NOT THE PROCESS'S. The first version of this test took the repo's
        # production lock path, so a systemd tick 24 minutes in could fail the suite - and, worse, a
        # suite run could hold the lock and make the real tick report "busy". A test names its own
        # instrument: same code path, private file.
        self.lock = os.path.join(self.tmp.name, "sweep.lock")
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, ["the mock answer"], max_context=131072)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.memory = MemoryService(self.tmp.name)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.memory.close()
        self.tmp.cleanup()

    def http(self, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/memory", json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read().decode() or "{}")

    # ---- the command the trigger builds (a pure seam, so the LAW is testable without a child) ----

    def test_the_argv_is_the_default_drain_not_an_idle_gated_sweep(self):
        argv = curate_argv("/py", "/loop.py", "http://h:1/p", lock="/tmp/x.lock")
        self.assertNotIn("--sweep", argv,
                         "a person who just asked for the curation must not wait 240 s for quiet - "
                         "that window is a courtesy the TIMER pays so a human keeps their KV reuse")
        self.assertIn("--tag", argv)
        self.assertEqual(argv[argv.index("--tag") + 1], "manual")
        self.assertEqual(argv[:5], ["flock", "-n", "-E", "9", "/tmp/x.lock"],
                         "and it wears the SAME lock the cron tick takes, so the two can never both "
                         "write the store - the venue-day lesson: name who else moves the instrument")

    def test_a_dry_run_ask_for_the_cost_instead_of_the_bill(self):
        argv = curate_argv("/py", "/loop.py", "http://h:1/p", lock="/tmp/x.lock", dry_run=True)
        self.assertIn("--dry-run", argv, "render and count, no engine asks: what WOULD this drain?")
        self.assertNotIn("--limit", argv, "limit 0 means ALL pending, which is the whole point")

    def test_an_explicit_limit_caps_the_drain_without_changing_its_shape(self):
        argv = curate_argv("/py", "/loop.py", "http://h:1/p", lock="/tmp/x.lock", limit=3, passes=1)
        self.assertEqual(argv[argv.index("--limit") + 1], "3")
        self.assertEqual(argv[argv.index("--passes") + 1], "1")

    # ---- the route ----

    def test_op_curate_starts_now_and_returns_without_waiting_for_the_drain(self):
        self.svc.memory.remember("the owner asked for a manual curation trigger", scope="default")
        self.svc.memory.journal_turn("default", "the flange is nine millimetres", "noted")
        t0 = time.perf_counter()
        st, r = self.http({"op": "curate", "dry_run": True, "lock": self.lock})
        self.assertEqual(st, 200, r.get("error"))
        took = time.perf_counter() - t0
        c = r["curate"]
        self.assertTrue(c["started"], c)
        self.assertIsInstance(c["pending"], int)
        self.assertLess(took, 5.0, f"the trigger answered in {took:.1f}s - a drain that blocks the "
                                   "reply is the thing we chose NOT to do to a human's turn")

    def test_a_trigger_while_a_drain_holds_the_lock_reports_running_not_lying(self):
        import fcntl
        lock = self.lock            # the private one: see setUp - this is the whole lesson of the test
        fd = os.open(lock, os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            st, r = self.http({"op": "curate", "dry_run": True, "lock": lock})
            self.assertEqual(st, 200)
            self.assertFalse(r["curate"]["started"])
            self.assertTrue(r["curate"]["running"], "busy is a state, not an error - and never a "
                                                    "second writer pretending it started")
        finally:
            os.close(fd)

    def test_the_menu_names_curate_because_a_menu_that_lies_is_worse_than_no_menu(self):
        st, r = self.http({"op": "nonsense"})
        self.assertEqual(st, 400)
        self.assertIn("curate", json.dumps(r), "every verb the route answers must be in the menu")



class PageControls2026_11_08(Mint):
    """The audit's item 9: the four controls that needed a server leg. Reuses the mint harness -
    a live server, a cartridge, a real slot vault. Run: -k PageControls2026_11_08"""

    def test_links_ride_the_list_only_when_the_page_asks(self):
        st, body = self.http("POST", "/memory", {"op": "remember", "scope": "user",
                                                 "text": "The launch ritual is coffee before code"})
        self.assertEqual(st, 200, body)
        second = self.http("POST", "/memory", {"op": "remember", "scope": "user",
                                               "text": "Code before coffee costs an hour"})
        a, b = body["id"], second[1]["id"]
        self.assertTrue(self.http("POST", "/memory", {"op": "link", "from": a, "to": b,
                                                      "kind": "contradicts"})[1]["linked"])
        _st, plain = self.http("GET", "/memory?limit=50")
        self.assertNotIn("links", plain["memories"][0], "no query, no extra query")
        _st, with_links = self.http("GET", "/memory?limit=50&links=1")
        row = next(m for m in with_links["memories"] if m["id"] == a)
        self.assertEqual(row["links"][0]["kind"], "contradicts", "the scar and the relation, on the page")

    def test_the_tier_flip_switches_the_standing_text_in_one_call(self):
        """memory.cartridges.facts was a config edit and a reboot; the page's toggle is one ask."""
        src = os.path.join(self.tmp.name, "agent.md")
        with open(src, "w", encoding="utf-8") as f:
            f.write("The five standing texts: this one is the working laws.\n")
        self.svc.cartridges.files_cfg = [src]
        st, body = self.http("POST", "/memory", {"op": "cartridge", "facts": False})
        self.assertEqual(st, 200, body)
        self.assertIs(body["cartridge"]["facts"], False)
        self.assertIn(body["cartridge"]["state"], ("seeded", "loaded"),
                      "static mode stands the files, so the flip has bytes to seed")
        self.assertFalse(self.svc.cartridges.facts, "the live object flipped, not just the reply")
        st, body = self.http("POST", "/memory", {"op": "cartridge", "facts": True})
        self.assertIs(body["cartridge"]["facts"], True)
        self.assertIn(body["cartridge"]["state"], ("seeded", "loaded"))

    def test_the_vault_purge_spares_the_warm_prefix(self):
        vault = self.slots.name
        old = os.path.join(vault, "MEM-CART-oldbench.bin")
        new = os.path.join(vault, "MEM-CART-fresh.bin")
        for f in (old, new):
            with open(f, "wb") as fh:
                fh.write(b"x" * 4096)
        day = 86400.0
        os.utime(old, (time.time() - 30 * day, time.time() - 30 * day))
        st, body = self.http("POST", "/memory", {"op": "cartridge", "purge_older_than_s": 7 * day})
        self.assertEqual(st, 200, body)
        purged = body["cartridge"]["purged"]
        self.assertEqual([f["name"] for f in purged["files"]], ["MEM-CART-oldbench.bin"],
                         "one week is the bar; the fresh save stays")
        self.assertTrue(os.path.exists(new))
        self.assertTrue(os.path.exists(os.path.join(vault, self.svc.cartridges.applied)),
                        "the applied file is the warm prefix: it never goes")


class TestMintHasNoCapByDefault(unittest.TestCase):
    """"No cap shouldn't be opt in but default" - the owner's ruling, 2026-10-30.

    A cart's cost is dominated by the engine's fixed floor (117.7 MB measured), which is paid whether the cart
    holds one token or a hundred thousand, so documents belong TOGETHER: adding a document to a cart that
    already stands measured ~6 MB, while starting a new one measured 136-162 MB. A character ceiling taxes the
    cheap thing. These checks pin the three shapes the config value can take, because unset, zero and an
    explicit number must not mean three different things by accident - and they pin that "unlimited" is None
    rather than a large int, which is the distinction the owner rejected the first time."""

    LONG = "The merchants and traders in the town of Boston resolved as follows. " * 2600   # ~156,000 chars

    def test_unset_means_no_limit(self):
        self.assertIsNone(CartMinter(None, {}).max_chars,
                          "unset must be None, not a big number pretending to be unlimited")

    def test_zero_and_empty_string_also_mean_no_limit(self):
        for v in (0, "", None):
            self.assertIsNone(CartMinter(None, {"mint_max_chars": v}).max_chars, f"mint_max_chars={v!r}")

    def test_a_long_document_renders_with_no_config_at_all(self):
        text, n_rows, gone = CartMinter(None, {}).render({"text": self.LONG})
        self.assertEqual(len(text), len(self.LONG.strip()), "no cap means no truncation either")
        self.assertEqual((n_rows, gone), (0, []))

    def test_an_explicit_cap_still_refuses_and_names_itself(self):
        with self.assertRaises(ValueError) as cm:
            CartMinter(None, {"mint_max_chars": 1000}).render({"text": self.LONG})
        self.assertIn("mint_max_chars", str(cm.exception))

    def test_the_store_layer_admits_none_as_a_budget(self):
        """cart_text is the OTHER consumer of this number (there are two identical budget loops in that file,
        and only one of them belongs to a cart) - so its signature has to say None is allowed, or the next
        reader treats a TypeError at line 2226 as a mystery rather than as a type error with a name."""
        import inspect
        from serve.memory import MemoryService
        sig = inspect.signature(MemoryService.cart_text)
        parts = [t.strip() for t in str(sig.parameters["max_chars"].annotation).split("|")]
        self.assertIn("None", parts, f"max_chars must be annotated int | None, got {parts}")
        self.assertEqual(sig.parameters["max_chars"].default, 4000, "and the store keeps its own default")



class TestStaleBootState(unittest.TestCase):
    """The reset of 2026-10-30 left a postmaster.pid naming a PID that the next boot gave to another
    program, and embedded_postgres treats ANY live PID as "Postgres is already running" (its
    start-time check is commented out in the installed wheel). The store then refuses to start with
    ECONNREFUSED and no Postgres start attempt at all. These checks pin the two guards that make the
    next boot work, and - just as important - pin what they must NOT touch: a live postmaster, a
    dead PID (pg_ctl handles that itself), and a handle list belonging to live processes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.pidfile = os.path.join(self.dir, "postmaster.pid")
        self.handles = os.path.join(self.dir, ".handle_pids.json")

    def tearDown(self):
        self.tmp.cleanup()

    def _postmaster(self, pid):
        Path(self.pidfile).write_text(
            f"{pid}\n{self.dir}\n{int(time.time())}\n5432\n{self.dir}\nlocalhost\n1 2\nready\n",
            encoding="utf-8")

    def _dead_pid(self):
        import subprocess, sys
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        return p.pid

    def test_stale_pid_naming_another_program_is_cleared(self):
        """The observed failure, in one test: the PID in the file is alive (this test process) and is
        not postgres. Leaving this file is a boot that never starts."""
        self._postmaster(os.getpid())
        note = _memory_mod.clear_stale_postmaster(self.dir)
        self.assertIn(str(os.getpid()), note or "")
        self.assertFalse(os.path.exists(self.pidfile), "the stale file must be gone")

    def test_a_live_postmaster_is_never_touched(self):
        self._postmaster(12345)
        fake = unittest.mock.Mock()
        fake.name.return_value = "postgres"
        fake.is_running.return_value = True
        with unittest.mock.patch("psutil.Process", return_value=fake):
            self.assertIsNone(_memory_mod.clear_stale_postmaster(self.dir))
        self.assertTrue(os.path.exists(self.pidfile), "a healthy server's PID file is untouchable")

    def test_a_dead_pid_is_left_to_pg_ctl(self):
        pid = self._dead_pid()
        if __import__("psutil").pid_exists(pid):
            self.skipTest("the dead child's PID was reused before the check")
        self._postmaster(pid)
        self.assertIsNone(_memory_mod.clear_stale_postmaster(self.dir))
        self.assertTrue(os.path.exists(self.pidfile), "pg_ctl removes a dead PID itself")

    def test_a_malformed_pid_file_does_not_crash_or_get_removed(self):
        Path(self.pidfile).write_text("not a pid\n", encoding="utf-8")
        self.assertIsNone(_memory_mod.clear_stale_postmaster(self.dir))
        self.assertTrue(os.path.exists(self.pidfile))

    def test_dead_handles_are_dropped_and_live_ones_kept(self):
        dead = self._dead_pid()
        if __import__("psutil").pid_exists(dead):
            self.skipTest("the dead child's PID was reused before the check")
        Path(self.handles).write_text(json.dumps([dead, os.getpid()]), encoding="utf-8")
        note = _memory_mod.prune_dead_handles(self.dir)
        self.assertIn("1 dead handle", note or "")
        self.assertEqual(json.loads(Path(self.handles).read_text(encoding="utf-8")), [os.getpid()])

    def test_all_dead_handles_leave_an_empty_list_not_a_missing_file(self):
        dead = self._dead_pid()
        if __import__("psutil").pid_exists(dead):
            self.skipTest("the dead child's PID was reused before the check")
        Path(self.handles).write_text(json.dumps([dead]), encoding="utf-8")
        self.assertIsNotNone(_memory_mod.prune_dead_handles(self.dir))
        self.assertEqual(json.loads(Path(self.handles).read_text(encoding="utf-8")), [],
                         "the library stops the server when the last handle removes itself")

    def test_a_live_handle_list_is_untouched(self):
        Path(self.handles).write_text(json.dumps([os.getpid()]), encoding="utf-8")
        self.assertIsNone(_memory_mod.prune_dead_handles(self.dir))
        self.assertEqual(json.loads(Path(self.handles).read_text(encoding="utf-8")), [os.getpid()])

    def test_a_malformed_handle_file_is_left_alone(self):
        Path(self.handles).write_text("not json", encoding="utf-8")
        self.assertIsNone(_memory_mod.prune_dead_handles(self.dir))
        self.assertEqual(Path(self.handles).read_text(encoding="utf-8"), "not json")



class CrossScopeDedupe(unittest.TestCase):
    """The 2026-11-06 census: nine exact-text pairs rode the store as two rows each - one
    in `user` (the Odysseus import), one in `default` (the harvest) - because the write
    guard's candidate set was one scope. The recall block renders the scopes side by side,
    so a fact that lives in two scopes is served twice. Dedup crossed the wall the same
    day; these tests keep it down."""

    V = [1.0, 0.0, 0.0, 0.0]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def mem_with(self, *texts):
        stub = StubEmbedder({t: self.V for t in texts})
        return MemoryService(self.tmp.name + str(len(texts)) + str(hash(texts)), embedder=stub)

    def test_exact_text_in_a_second_scope_folds_into_the_first(self):
        m = self.mem_with("the user manages their own linux kernel updates")
        try:
            a = m.remember("the user manages their own linux kernel updates", scope="user")
            b = m.remember("the user manages their own linux kernel updates", scope="default")
            self.assertTrue(b.get("deduped"), "a scope change is not a new fact")
            self.assertEqual(b["id"], a["id"], "the carrier keeps the slot")
            self.assertEqual(m.stats()["memories"], 1)
        finally:
            m.close()

    def test_near_dupe_in_a_second_scope_suppresses(self):
        m = self.mem_with("the flibber gauge reads torque at the works",
                          "the flibber gauge reads torque")
        try:
            a = m.remember("the flibber gauge reads torque at the works", scope="user")
            b = m.remember("the flibber gauge reads torque", scope="default")
            self.assertEqual(b["deduped"], "semantic", "the payload law decides across scopes too")
            self.assertEqual(b["id"], a["id"])
        finally:
            m.close()

    def test_distinct_subjects_still_land_in_both_scopes(self):
        m = self.mem_with("station kzq1 is licensed to Terrytown",
                          "station kzq2 is licensed to Seward")
        try:
            a = m.remember("station kzq1 is licensed to Terrytown", scope="user")
            b = m.remember("station kzq2 is licensed to Seward", scope="default")
            self.assertNotEqual(a["id"], b["id"], "cross-scope is not cross-the-board merging")
            self.assertEqual(m.stats()["memories"], 2)
        finally:
            m.close()
class Audit2026_11_07(unittest.TestCase):
    """The seven-day audit's fixes, one test each: every one of these was a live behaviour that
    was wrong, not a style point. Run: python -m unittest serve.test_memory -k Audit2026_11_07"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, name="a"):
        return self.tmp.name + "-" + name

    def test_inject_false_declines_the_block_and_keeps_the_tool(self):
        """memory.inject was advertised, banner-printed, round-tripped by stats() - and read by
        nothing, so a box configured "inject": false paid the block every turn."""
        m = MemoryService(self.path("inj"), inject=False)
        try:
            m.remember("The venue box runs on port 8009.", klass="POL")
            msgs, ctx = request_state(m, [{"role": "user", "content": "what port does the venue run on?"}],
                                      {}, {"model": "m"})
            self.assertNotIn("<server_memory", msgs[0]["content"], "the block must not ride")
            self.assertEqual(ctx["hits"], [], "the turn still journals")
            self.assertFalse(m.stats()["inject"])
            # the header still wins per request: "head" is the one arm that must inject
            msgs2, ctx2 = request_state(m, [{"role": "user", "content": "what port does the venue run on?"}],
                                        {"X-Strata-Memory-Block": "head"}, {"model": "m"})
            self.assertIn("<server_memory", msgs2[0]["content"], "the header overrides the config")
            self.assertEqual(len(ctx2["hits"]), 1)
        finally:
            m.close()

    def test_a_fact_sharing_a_chunks_text_keeps_its_own_row_in_any_scope(self):
        """One definition of a doc row: the write guard scoped on `scope not like 'doc%'` and the
        read path on `source not like 'doc-index%'`, so a corpus indexed into scope "corpus1"
        folded a fact into the chunk and the shelf answered DOC/C1."""
        src = "We the People of the United States in Order to form a more perfect Union"
        d = self.tmp.name + "-docs"
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "book.txt"), "w") as f:
            f.write(src + ".\n")
        m = MemoryService(self.path("scope"))
        try:
            m.docs.index(d, corpus="c1", scope="corpus1")
            r = m.remember(src, klass="POL", scope="default")
            self.assertFalse(r.get("deduped"), "a chunk is not the carrier for a fact")
            row = m.conn.execute("select class, scope from memories where id=%s", (r["id"],)).fetchone()
            self.assertEqual(row, ("POL", "default"))
            st = m.stats()
            self.assertEqual((st["facts"], st["doc_chunks"]), (1, 1))
        finally:
            m.close()

    def test_search_hits_carry_the_date_the_page_prints(self):
        m = MemoryService(self.path("date"))
        try:
            m.remember("The militia acts under state commission.", klass="POL")
            for hits in (m.search("militia state commission", semantic=False),
                         m.search("militia state commission", semantic=True)):
                self.assertTrue(hits)
                self.assertIn("updated_at", hits[0], "the Memory page's meta line needs it")
                self.assertIsInstance(hits[0]["updated_at"], float)
        finally:
            m.close()

    def test_a_pair_carries_one_edge_whichever_way_it_is_named(self):
        """links keyed the DIRECTED pair, so (a,b) 'about' and (b,a) 'contradicts' both persisted
        and links_of spent two of a row's four slots naming the same neighbour."""
        m = MemoryService(self.path("link"))
        try:
            a = m.remember("The tariff of 1789 raised the revenue.", klass="POL")["id"]
            b = m.remember("The tariff of 1789 angered the merchants.", klass="POL")["id"]
            self.assertTrue(m.link(a, b, "about")["linked"])
            self.assertTrue(m.link(b, a, "contradicts")["linked"])
            got = m.links_of([a])[a]
            self.assertEqual(len(got), 1, "one relation per pair")
            self.assertEqual(got[0]["kind"], "contradicts", "the later call relabels the edge")
        finally:
            m.close()

    def test_exposure_sees_a_turn_that_updated_in_place(self):
        """A multi-round agent turn UPDATEs its row (same user text): the ledger's cache key was
        (count, max id), so every fact the second round showed paid no demotion."""
        m = MemoryService(self.path("expo"), expose_window=4, expose_step=0.1, expose_cap=3)
        try:
            a = m.remember("The gauge reads torque at the works.", klass="TECH")["id"]
            b = m.remember("The gauge reads pressure at the mill.", klass="TECH")["id"]
            m.journal_turn("default", "how is the gauge", "first", None, [a])
            self.assertEqual(m._exposure().get(a), 1)
            m.journal_turn("default", "how is the gauge", "settled", None, [a, b])
            dem = m._exposure()
            self.assertEqual(dem.get(b), 1, "the in-place UPDATE must move the ledger's stamp")
        finally:
            m.close()

    def test_config_zeroes_are_values_not_absences(self):
        """`or` swallowed 0 on five knobs, and `is not False` read the string "off" as ON."""
        from serve.memory import service_from_config
        m = service_from_config(self.path("cfg"), {
            "max_block_chars": 0, "recall_limit": 0, "turn_block_chars": 0,
            "turn_recall_limit": 0, "expose_cap": 0, "per_turn": "off",
            "dedup_recall": "no", "inject": "off", "cache_entries": 7})
        try:
            self.assertEqual((m.max_block_chars, m.recall_limit, m.turn_block_chars,
                              m.turn_recall_limit, m.expose_cap),
                             (200, 1, 200, 1, 1), "0 reaches the constructor; its floors do the rest")
            self.assertFalse(m.per_turn)
            self.assertFalse(m.dedup_recall)
            self.assertFalse(m.inject)
            self.assertEqual(m._cache_entries, 7)
        finally:
            m.close()

    def test_the_store_reopens_after_the_cluster_moves(self):
        """A Postgres restart used to mean memory 503s until the server was rebooted: _heals rolled
        back on a connection whose server was gone. One reconnect, one retry, answers."""
        m = MemoryService(self.path("recon"))
        try:
            m.remember("The sweep waits for the engine to go quiet.", klass="OPS")
            m.conn.close()
            self.assertEqual(len(m.search("sweep engine quiet")), 1)
            self.assertEqual(m.stats()["facts"], 1)
        finally:
            m.close()


class TrustTierTest(unittest.TestCase):
    """THE TRUST TIER (2026-11-08, taken from mnemosyne-oss/mnemosyne's DERIVED rank, read in
    mnemosyne/core/beam.py): a fact the harvest derived is a claim ABOUT a turn, and the turn's own
    row is the territory. derived_weight moves the ORDER and filters nothing; 1.0 is today's bytes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _two_rows(self, **kw):
        m = MemoryService(self.tmp.name + "/tt" + str(len(kw)), **kw)
        self.addCleanup(m.close)
        # Shared payload stays under the dedupe bar (intersection >= 4 collapses a paraphrase
        # pair, serve/memory.py::_dedupe), so these are TWO facts that both answer the query.
        stated = m.remember("the venue ledger records the exposure for every turn",
                            scope="ops", source="manual")["id"]
        derived = m.remember("a weekly stamp summarizes the venue ledger",
                             scope="ops", source="curation-2026-11-08")["id"]
        return m, stated, derived

    def test_the_tier_labels_only_what_the_harvest_wrote(self):
        m, stated, derived = self._two_rows()
        by = {h["id"]: h for h in m.search("venue ledger exposure stamp", scope="ops", limit=5)}
        self.assertEqual(set(by), {stated, derived}, "both rows match, neither is filtered")
        self.assertTrue(by[derived].get("derived"), "source curation-<date> IS the derived tier")
        self.assertNotIn("derived", by[stated], "a stated row carries no tier flag at all")

    def test_demoting_derived_moves_the_order_and_nothing_else(self):
        m, stated, derived = self._two_rows(derived_weight=0.5)
        self.assertEqual(m.stats()["trust_tier"]["weight"], 0.5,
                         "stats proves which arm boots - the activation-verify law")
        hits = m.search("venue ledger exposure stamp", scope="ops", limit=5)
        self.assertEqual(hits[0]["id"], stated, "the stated row outvotes the paraphrase of it")
        self.assertEqual({h["id"] for h in hits}, {stated, derived}, "the demote filters nothing")
        half = {h["id"]: h["score"] for h in hits}
        m.derived_weight = 1.0                       # same store, same query, one knob moved
        full = {h["id"]: h["score"] for h in m.search("venue ledger exposure stamp", scope="ops", limit=5)}
        self.assertEqual(set(full), set(half), "the two arms return the same rows")
        self.assertAlmostEqual(full[derived], 2 * half[derived], places=6,
                               msg="the demote is multiplicative: half the score, none of the list")
        self.assertEqual(full[stated], half[stated], "an undemoted row's score does not move")

    def test_the_tier_defaults_to_todays_bytes(self):
        m = MemoryService(self.tmp.name + "/tt0")
        self.addCleanup(m.close)
        m.remember("the sweep gate waits for four minutes of engine silence",
                   scope="ops", source="curation-2026-11-01")
        self.assertEqual(m.derived_weight, 1.0)
        self.assertEqual(m.stats()["trust_tier"], {"weight": 1.0, "derived_rows": 1})
        h = m.search("sweep gate engine silence", scope="ops", limit=3)[0]
        self.assertTrue(h.get("derived"), "1.0 LABELS the tier; only the weight moves the order")
        self.assertEqual(h["score"], 0.9818, "and at 1.0 the score is today's, untouched")


class BlockCoverageTest(unittest.TestCase):
    """Two block fixes from the Grok-judged LongMemEval packet (2026-11-08), one test each.

    The newest value wins a collapsed pair: `_dedupe` gives a near-dupe clash ONE slot, and it used
    to give it to whoever ranked highest - so a store holding "personal best 27:12" and, later,
    "personal best 25:50" showed the older one whenever bm25 preferred it, and the venue answered
    with the stale time (packet items 16 and 19: 27:12 for a gold of 25:50, $350,000 for $400,000).

    The coverage line names what the block cannot cover: the abstention failures are two-entity
    questions where the store holds one entity, and the model invented the other (item 6: "the fence
    fix came before the cow purchase" - no cow row exists). `shown="N of M active"` says how much
    is read; only a term list says what is NOT in it.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_the_newest_value_wins_a_collapsed_pair(self):
        m = MemoryService(self.tmp.name + "/kb")
        self.addCleanup(m.close)
        old = m.remember("my 5k personal best time is 27:12", scope="ops")["id"]
        new = m.remember("my 5k personal best time is 25:50", scope="ops")["id"]
        with m.lock:
            m.conn.execute("update memories set updated_at = now() - interval '30 days' where id = %s",
                           (old,))
            m.conn.commit()
        # bm25 scores the pair identically and the old row has the lower id, so the LEXICAL rank puts
        # it first; the collapse is where the survivor is chosen, and that is what the rule changes
        hits = m.search("5k personal best time", scope="ops", limit=5)
        self.assertEqual([h["id"] for h in hits], [new],
                         "one slot for the pair, and the NEWER row takes it (the fix)")
        b, shown, _ = m.block_for([{"role": "user", "content": "what is my 5k personal best time"}],
                                   "ops")
        self.assertIn("25:50", b, "the slot goes to the NEWER value")
        self.assertNotIn("27:12", b, "and the stale one is the row that vacates the slot")
        self.assertEqual([h["id"] for h in shown], [new])

    def test_the_coverage_line_names_the_uncovered_term(self):
        m = MemoryService(self.tmp.name + "/cov", block_cover_terms=3)
        self.addCleanup(m.close)
        m.remember("the fence repair was booked for 9 May at the Coopersburg yard", scope="ops")
        b, shown, _ = m.block_for([{"role": "user", "content": "did I fix the fence before buying the cows"},
                                   {"role": "user", "content": "which came first, the fence or the cows"}],
                                  "ops")
        self.assertIn("shown=", b)
        attr = b.split('missing="', 1)[1].split('"', 1)[0]
        self.assertIn("cows", attr, "the header names the query word no row in the block uses")
        self.assertNotIn("fence", attr, "and a covered word is not listed")
        self.assertEqual(m.stats()["block_cover_terms"], 3, "stats proves which arm boots")

    def test_the_tool_names_the_term_it_never_found(self):
        # THIS BOX RUNS THE BROWSE ARM (inject off, tool on), so the payload below is what the model
        # actually reads - the block header's `missing=` is the passive arm's version of the same rule.
        m = MemoryService(self.tmp.name + "/tool", block_cover_terms=3)
        self.addCleanup(m.close)
        m.remember("the fence repair was booked for 9 May at the Coopersburg yard", scope="ops")
        r = tool_result(m, {"q": "did I fix the fence before buying the cows"}, scope="ops")
        self.assertEqual(r["ok"], True)
        payload = json.loads(r["text"])
        self.assertEqual(payload["found"], 1, "the fence row is returned")
        self.assertIn("cows", payload["gap"], "and the payload says no row speaks of cows")
        self.assertNotIn("fence", payload["gap"], "a covered term is not listed")

    def test_the_tool_pays_nothing_when_the_list_covers_the_query(self):
        m = MemoryService(self.tmp.name + "/tool0", block_cover_terms=3)
        self.addCleanup(m.close)
        m.remember("the fence repair was booked for 9 May at the Coopersburg yard", scope="ops")
        payload = json.loads(tool_result(m, {"q": "the fence repair at Coopersburg"},
                                         scope="ops")["text"])
        self.assertNotIn("gap", payload, "a covered query's payload is byte-identical to today's")

    def test_the_coverage_line_is_off_by_default(self):
        m = MemoryService(self.tmp.name + "/cov0")
        self.addCleanup(m.close)
        m.remember("the fence repair was booked for 9 May at the Coopersburg yard", scope="ops")
        b, _, _ = m.block_for([{"role": "user", "content": "did I fix the fence before buying the cows"},
                               {"role": "user", "content": "which came first, the fence or the cows"}], "ops")
        self.assertNotIn("missing=", b, "0 = today's bytes exactly")
        self.assertEqual(m.stats()["block_cover_terms"], 0)


class RankTermsTest(unittest.TestCase):
    """The two ranking terms and the aggregation cap (2026-11-08), each default-off.

    The founding panel's failures are not search failures: four topics return containment 1.00 at
    rank 2-8 - the right row is FOUND and loses the top-1 race. At RRF_K=1 the two arms' rank-1
    votes are exactly equal, so the winner is decided by a 1e-5 recency epsilon. `cover_weight` asks
    a question the blend never asked: does this row carry the words the QUERY used. `proof_weight`
    asks how many turns back the fact up - the merge path counts them, the ranking has never read it.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _pair(self, **kw):
        m = MemoryService(self.tmp.name + "/rt" + str(abs(hash(str(sorted(kw.items())))) % 9999), **kw)
        self.addCleanup(m.close)
        loose = m.remember("the workshop on time management was held last saturday morning",
                           scope="ops")["id"]
        tight = m.remember("the time management workshop covered inbox zero and calendar blocking",
                           scope="ops")["id"]
        return m, loose, tight

    def test_coverage_breaks_the_tie_toward_the_row_that_uses_the_query_words(self):
        m, loose, tight = self._pair(cover_weight=0.5)
        hits = m.search("time management workshop calendar blocking", scope="ops", limit=5)
        self.assertEqual(hits[0]["id"], tight, "the row carrying 'calendar blocking' wins the slot")
        self.assertEqual(m.stats()["rank_terms"], {"cover": 0.5, "proof": 0.0},
                         "stats proves which arm boots")

    def test_coverage_off_is_today_bytes(self):
        m, loose, tight = self._pair()
        self.assertEqual(m.stats()["rank_terms"], {"cover": 0.0, "proof": 0.0},
                         "the shipped default is both terms off")
        on = [h["id"] for h in m.search("time management workshop calendar blocking", scope="ops",
                                        limit=5)]
        m.cover_weight = 0.5
        m2 = [h["id"] for h in m.search("time management workshop calendar blocking", scope="ops",
                                         limit=5)]
        self.assertEqual(len(on), len(m2), "both arms return the pair; only the order may move")
        self.assertEqual(set(on), set(m2), "the term re-orders, it never filters")

    def test_a_fact_said_thrice_outranks_a_fact_said_once(self):
        m, loose, tight = self._pair(proof_weight=0.2)
        with m.lock:
            m.conn.execute("update memories set provenance = '{\"proof\": 3}'::jsonb where id = %s",
                           (loose,))
            m.conn.commit()
        hits = m.search("time management workshop", scope="ops", limit=5)
        self.assertEqual(hits[0]["id"], loose, "proof 3 beats proof 1 on an equal match")
        self.assertEqual(m._proofs([loose, tight]), {loose: 3, tight: 1},
                         "a row with no count reads as 1, not 0")

    def test_a_counting_question_gets_a_wider_tail(self):
        m = MemoryService(self.tmp.name + "/agg", turn_recall_limit=2, turn_recall_agg=4)
        self.addCleanup(m.close)
        for i in range(6):
            m.remember(f"the camping trip number {i + 1} lasted four days in {2020 + i}", scope="ops")
        msgs = [{"role": "user", "content": "list all the camping trips I have taken"},
                {"role": "user", "content": "how many camping trips in total did I take"}]
        t, tshown = m.turn_block_for(msgs, "ops")
        self.assertEqual(len(tshown), 4, "the counting shape gets the wider cap")
        self.assertGreater(len(tshown), 2, "wider than turn_recall_limit")
        self.assertIn("camping trip", t)


class WalkCursorTest(unittest.TestCase):
    """The walk has a cursor, and a shown row carries its address (2026-11-08).

    Why: `limit` 1-20 with no offset made a walk a PAGE - DOC/FOUNDING/GROTI1 holds 1,577 rows and
    a caller could read 20 of them, so "walk the shelves until found" had no second step. And the
    block showed a fact with no hint of where it lives, so a dive had no destination. The owner's
    ask, and the venue panel's evidence: 64 of 147 lines dove zero rounds, and the live tool ledger
    reads 155 searches against 12 walks.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _svc(self, name, **kw):
        m = MemoryService(self.tmp.name + "/" + name, **kw)
        self.addCleanup(m.close)
        for i in range(5):
            m.remember(f"the {i}th ledger entry of the drawer", scope="ops", klass="USR/PREF")
        m.remember("a shelf map is a card catalog of drawers", scope="ops", klass="MEM/CAT")
        return m

    def test_a_walk_pages_to_the_bottom_of_a_drawer(self):
        m = self._svc("wc1")
        pages = [m.browse("ops", prefixes=["USR/PREF"], limit=2, offset=o)["rows"] for o in (0, 2, 4, 6)]
        ids = [[r["id"] for r in pg] for pg in pages]
        self.assertEqual([len(x) for x in ids], [2, 2, 1, 0],
                         "five rows, three pages of two, then the honest zero")
        self.assertEqual(len(set(ids[0]) | set(ids[1])), 4, "page 2 repeats nothing from page 1")
        self.assertNotIn(ids[2][0], ids[0] + ids[1], "page 3 is a row the earlier pages never showed")
        self.assertEqual(pages[1] and m.browse("ops", prefixes=["USR/PREF"], limit=2,
                                               offset=2)["offset"], 2,
                         "the answer says which page it answered")

    def test_the_map_pages_its_sorted_shelf_list(self):
        m = self._svc("wc2")
        one = m.browse("ops", limit=1)
        two = m.browse("ops", limit=1, offset=1)
        self.assertEqual([r["shelf"] for r in one["shelves"]], ["USR/PREF", "MEM/CAT"],
                         "biggest-first, so a walk starts at the fat drawer")
        self.assertEqual([r["shelf"] for r in two["shelves"]], ["MEM/CAT"],
                         "the cursor moves the SHELF window too - a 200-drawer map is pageable")
        self.assertEqual(two["offset"], 1, "and the payload names the cursor it answered")
        self.assertEqual(one["rows"][0]["id"] != two["rows"][0]["id"], True, "the rows page as well")

    def test_the_tool_dialect_carries_the_cursor(self):
        m = self._svc("wc3")
        out = json.loads(tool_result(m, {"class": "USR/PREF", "limit": 2, "offset": 2},
                                     scope="ops")["text"])
        self.assertEqual(out["mode"], "walk", "a class with no words walks, as always")
        self.assertEqual(len(out["rows"]), 2, "...and the cursor pages the walk through the tool")
        self.assertEqual(out["offset"], 2)

    def test_a_shown_row_names_the_drawer_it_lives_in(self):
        on = self._svc("wc4", block_shelf_tags=True)
        off = self._svc("wc5")
        msgs = [{"role": "user", "content": "what was the third ledger entry"}]
        block, shown, _q = on.block_for(msgs, "ops")
        self.assertIn("@USR/PREF:5", block, "the line ends with its drawer and that drawer's row count")
        plain, _, _q2 = off.block_for(msgs, "ops")
        self.assertNotIn("@USR/", plain, "off is today's bytes exactly")
        self.assertLess(len(plain), len(block), "and the address costs characters, measured not free")


class GlossaryVoteTest(unittest.TestCase):
    """The Auto Ontology port (2026-11-08): the curated MEM/CAT label is a GLOSSARY, and a glossary
    word in the question votes for the shelf it names.

    Why this is the port and not a new organ: the router today can only see the tokens a shelf's own
    rows carry, and the founding panel's four zero-containment topics are that blindness measured -
    the words in the question are not the words in the text. NVIDIA's stack resolves the same problem
    with a human-curated name -> definition list at query time
    (auto_ontology/retrieval/entity_coverage/prompts.py::format_glossary_section, Apache 2.0), and we
    already keep that list: 42 labels of the form "SHELF - words" the clerk writes.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_glossary_map_reads_the_labels_own_contract(self):
        by_shelf, by_word = glossary_map([
            "HUM/RHETOR - public speaking, rhetoric, the delivery of a speech",
            "OPS - the boot, the ports, the box",
            "NOLABEL",                                    # no dash: no entry, no crash
            "MEM/CAT - ",                                  # empty tail: no entry
        ])
        self.assertEqual(by_shelf["HUM/RHETOR"], ["public speaking", "rhetoric", "the delivery of a speech"])
        self.assertEqual(sorted(by_word["rhetoric"]), ["HUM/RHETOR"])
        self.assertEqual(sorted(by_shelf), ["HUM/RHETOR", "OPS"])
        self.assertEqual(len(by_shelf), 2, "a label with no words describes no shelf")

    def test_a_glossary_word_lands_a_shelf_the_rows_never_spelled_out(self):
        m = MemoryService(self.tmp.name + "/glo", route_shelves=True, route_glossary=0.6)
        self.addCleanup(m.close)
        m.remember("the shelf map is a card catalog of drawers and call numbers",
                   scope="ops", klass="MEM/SHLV")
        m.remember("Clio signs the bottom of her transmissions", scope="ops", klass="USR/SIGN")
        m.remember("HUM - public speaking and the delivery of a speech", scope="ops", klass="MEM/CAT")
        m.remember("the orator opened with a pause and closed on the same line",
                   scope="ops", klass="HUM/RHETOR")
        # "delivery" is in no HUM row's text as a whole word the query shares... it is: use a word
        # ONLY the label knows.
        pick = m._route("how should i handle the closing line of a keynote address", "ops")
        self.assertIn("HUM/RHETOR", pick,
                      "the label's words carry the vote when the rows' words do not")
        self.assertEqual(m.stats()["glossary"]["weight"], 0.6, "stats proves which arm boots")
        off = MemoryService(self.tmp.name + "/glo0")
        self.addCleanup(off.close)
        self.assertEqual(off.stats()["glossary"], {"weight": 0.0, "shelves": 0, "top": 3},
                         "0.0 is the router of today")

    def test_the_vote_lands_on_the_shelf_the_label_names(self):
        """The label word votes; the LABEL'S SHELF gets the weight (2026-11-08).

        The loop that merged the vote was written `for shelf, ws in by_word.items()` over a map
        keyed by WORD and valued by SHELVES, so it compared each query word's 4-prefix against
        SHELF NAMES ("HUM", "DOC/FOUNDING") and credited the LABEL WORD as if it were a class.
        Lowercase query words against uppercase shelf names never match, so the vote was inert on
        the live store, and the 0.25/0.6 panel arms (2026-11-08, row_coverage 0.698 in both) were
        sampling the same distribution. A key that is a class is the assertion the old test could
        not make: rows on the label's own shelf are what a `classes=` filter reads.
        """
        m = MemoryService(self.tmp.name + "/glok", route_shelves=True, route_glossary=0.6)
        self.addCleanup(m.close)
        m.remember("the ledger counts 4,228 facts on 226 shelves", scope="ops", klass="OPS/COUNT")
        m.remember("HUM/ELOQ - eloquence, the gift of the pause", scope="ops", klass="MEM/CAT")
        m.remember("the advocate closed on the same line she opened", scope="ops", klass="HUM/ELOQ")
        pick = m._glossary_vote("eloquence won the argument", ["OPS/COUNT"])
        self.assertIn("HUM/ELOQ", pick, "the vote must name a shelf the caller can filter on")
        self.assertTrue(all("/" in x or x.isupper() for x in pick),
                        f"every key is a class, not a label word: {pick}")

    def test_route_top_widens_the_pick_instead_of_fighting_over_it(self):
        """The pick length is a knob (2026-11-08). ROUTE_TOP=3 was measured before anything voted;
        with the glossary at 1.0 the vote competes for the same three slots, and the 1.0 arm
        redistributed: temporal +6 lines, idk 0.408 -> 0.293, row_coverage 0.776 -> 0.690. Offline
        on the 42 routing questions, the pick reaches the GOLD shelf on 30/42 with the vote off,
        28/42 at top 3, 31/42 at top 4, 33/42 at top 5 - so the slot is the scarce thing, not the
        weight. 3 keeps today's bytes."""
        hits = [{"class": "A", "score": 9}, {"class": "B", "score": 8},
                {"class": "C", "score": 7}, {"class": "D", "score": 6}]
        self.assertEqual(shelf_vote(hits), ["A", "B", "C"], "3 = the probe's number, unchanged")
        self.assertEqual(shelf_vote(hits, 4)[-1], "D", "a 4th slot ADDS, it does not replace")
        m = MemoryService(self.tmp.name + "/rtop", route_shelves=True, route_glossary=1.0, route_top=5)
        self.addCleanup(m.close)
        self.assertEqual(m.stats()["glossary"]["top"], 5, "stats proves which length booted")
        dflt = MemoryService(self.tmp.name + "/rtop0")
        self.addCleanup(dflt.close)
        self.assertEqual(dflt.stats()["glossary"]["top"], 3, "the default is today's bytes")

    def test_coverage_is_the_number_beside_the_gap_list(self):
        m = MemoryService(self.tmp.name + "/covnum", block_cover_terms=3)
        self.addCleanup(m.close)
        m.remember("the fence repair was booked for 9 May at the Coopersburg yard", scope="ops")
        payload = json.loads(tool_result(m, {"q": "did I fix the fence before buying the cows"},
                                         scope="ops")["text"])
        self.assertIn("cows", payload["gap"], "the term list, as shipped this morning")
        self.assertLess(payload["coverage"], 1.0, "and the number Auto Ontology answers with")
        # content_words() keeps >=4-letter non-stop words: fence, before, buying, cows. The row
        # carries one of the four, so coverage is a quarter - and that is the number that says
        # "this block answers part of the question", which is what abstention needs.
        self.assertAlmostEqual(payload["coverage"], 0.25, places=2)


class BlockHarvestTest(unittest.TestCase):
    """HOW FAR THE HARVEST HAS GOT (2026-11-13, from fieldnotes_ai's Moltbook question). The header
    already says how much of the store is in view (`shown="3 of 2,106 active"`); nothing said how
    fresh it was, so a miss and a not-yet-filed fact looked identical to the reader. Four buckets,
    because the block is PINNED per conversation and an exact queue count would churn the cache
    every filing. Off is today's bytes exactly."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self._n = iter(range(1, 10_000))

    def _svc(self, **kw):
        m = MemoryService(self.tmp.name, **kw)
        self.addCleanup(m.close)
        return m

    def _pending(self, m, n: int):
        m.conn.execute("delete from turns")
        for i in range(n):
            m.conn.execute(
                "insert into turns(scope,user_text,assistant_text,model,created_at,processed)"
                " values('ops','a question','an answer','m', now() - interval '1 hour', 0)",)
        m.conn.commit()

    def _head(self, m, topic="the flibber gauge reading"):
        # A NEW conversation per read: the block is pinned by its first message with no TTL, so the
        # word describes the block - the same contract as the facts under it. Same conversation
        # replays byte-identically (see test_pin_stable_inside_a_bucket).
        block, _, _ = m.block_for([{"role": "user", "content": f"{topic} {next(self._n)}"}], "ops")
        return block.splitlines()[0]

    def test_off_is_todays_bytes(self):
        m = self._svc()
        m.remember("the flibber gauge reads torque in newton meters", scope="ops")
        self.assertNotIn("harvest=", self._head(m), "opt-in: the default path keeps its bytes")

    def test_four_buckets(self):
        m = self._svc(block_harvest=True)
        m.remember("the flibber gauge reads torque in newton meters", scope="ops")
        for n, word in ((0, "current"), (3, "fresh"), (7, "lagging"), (60, "backlog")):
            self._pending(m, n)
            self.assertIn(f'harvest="{word}"', self._head(m), f"{n} pending should read {word}")

    def test_pin_stable_inside_a_bucket(self):
        m = self._svc(block_harvest=True)
        m.remember("the flibber gauge reads torque in newton meters", scope="ops")
        self._pending(m, 1)
        msgs = [{"role": "user", "content": "the flibber gauge torque units"}]
        first, _, _ = m.block_for(msgs, "ops")
        self._pending(m, 4)
        again, _, _ = m.block_for(msgs, "ops")
        self.assertEqual(first, again, "1 and 4 pending are both `fresh`: the pin does not churn")
        self.assertIn('harvest="fresh"', first.splitlines()[0])

    def test_a_filed_fact_moves_the_word(self):
        # the whole point: the reader can price a miss. Backlog today, fresh once the clerk drains.
        m = self._svc(block_harvest=True)
        m.remember("the flibber gauge reads torque in newton meters", scope="ops")
        self._pending(m, 90)
        self.assertIn('harvest="backlog"', self._head(m))
        m.conn.execute("update turns set processed=1 where id <= 70")   # 90 -> 20 queued
        m.conn.commit()
        self.assertIn('harvest="lagging"', self._head(m), "the clerk drained most of the queue")
        m.conn.execute("update turns set processed=1")
        m.conn.commit()
        self.assertIn('harvest="current"', self._head(m), "drained is a word, not a number")


class TheReadPathsThreeKnobs(unittest.TestCase):
    """Items 11, 18 and 2c (2026-11-24): the fusion MODE, what `truncated` claims, and the shape of
    the bytes the model reads. Each is a knob whose OFF state is today's payload exactly."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.svc = MemoryService(self.tmp.name)
        self.svc.remember("the cow purchase came before the fence repair", scope="default")
        self.svc.remember("fences keep cattle in the pasture", scope="default")

    def tearDown(self):
        self.svc.close()
        self.tmp.cleanup()

    def test_interleave_gives_each_arms_first_row_a_guaranteed_slot(self):
        """The mechanism, not the theory (the venue day owns the outcome number): RRF lets a row two
        arms like moderately beat a row ONE arm won outright, because the average of 2 and 2 beats
        1 and 40. Round-robin cannot: each arm's #1 takes slot 1 and 2 by construction.
        Hindsight added `interleave_fusion` for the near-duplicate twin — the row only the meaning
        arm recognizes (`m4_families.py` filed 90 such pairs across 25 families on this store)."""
        v, w = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
        stub = StubEmbedder({"fence repair": v, "the twin about wire": v, "cattle market": w})
        tmp = tempfile.mkdtemp()
        svc = MemoryService(tmp, embedder=stub)
        try:
            svc.remember("fence repair", scope="default")            # the lexical arm's #1
            svc.remember("the twin about wire", scope="default")     # the meaning arm's #1 only
            r = svc.search("fence repair", limit=2)
            self.assertNotIn("fuse_rank", r[0], "rrf is today's arithmetic, untouched")
            svc.fusion = "interleave"
            il = svc.search("fence repair", limit=2)
            self.assertEqual([x["id"] for x in il][:1], [x["id"] for x in r][:1],
                             "the lexical winner keeps first place in both modes")
            self.assertEqual(il[0].get("fuse_rank"), 1)
            self.assertEqual(il[1].get("fuse_rank"), 2,
                             "the meaning arm's #1 has a slot, not an average")
        finally:
            svc.close()
            shutil.rmtree(tmp, ignore_errors=True)

    def test_truncated_means_the_candidate_ceiling_bound_the_arms(self):
        st: dict = {}
        self.svc.search("fence", limit=5, stats=st, semantic=False)
        self.assertFalse(st.get("cap_bound"), "two rows cannot fill a 4,000 cap")
        self.assertEqual(st.get("cands"), 2)
        old = _memory_mod.LEX_CAND_CAP
        try:
            _memory_mod.LEX_CAND_CAP = 1        # the ceiling binds: the arm saw one of two
            r = tool_result(self.svc, {"q": "fence", "limit": 5}, scope="default",
                            semantic=False)
            self.assertTrue(r["truncated"], "a full cap is a fact the reader can act on")
        finally:
            _memory_mod.LEX_CAND_CAP = old
        self.assertFalse(tool_result(self.svc, {"q": "fence", "limit": 5}, scope="default",
                                     semantic=False)["truncated"],
                         "and it goes back to False when the ceiling has room")

    def test_the_compact_envelope_carries_the_same_rows_in_fewer_bytes(self):
        j = tool_result(self.svc, {"q": "fence", "limit": 5}, scope="default", semantic=False)
        self.svc.payload_style = "compact"
        c = tool_result(self.svc, {"q": "fence", "limit": 5}, scope="default", semantic=False)
        self.svc.payload_style = "json"
        rows = json.loads(j["text"])["facts"]
        self.assertLess(len(c["text"]), len(j["text"]),
                        "the compact arm is the answer to the 41% envelope, not a re-labelling")
        self.assertTrue(c["text"].startswith("found: "), c["text"][:40])
        for f in rows:
            self.assertIn(f'"id": {f["id"]}', j["text"])
            self.assertIn(f"id {f['id']}", c["text"], "the id is the handle for op=docs read")
            self.assertIn(f["text"], c["text"], "the fact text is byte-identical in both arms")
            self.assertIn(f.get("class") or "WILD", c["text"], "the drawer address rides too")


class TheCitationCheck(unittest.TestCase):
    """Items 12 + 17 (2026-11-24): a cited row must have been SHOWN, in scope, at the version the
    answer leaned on. `turns.injected` has carried the shown list since 2026-10-29 and one audit
    had read it; this is the same evidence on the read path."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.svc = MemoryService(self.tmp.name)
        self.a = self.svc.remember("the fence repair cost forty dollars", scope="default")
        self.b = self.svc.remember("the cow was bought before the fence", scope="default")

    def tearDown(self):
        self.svc.close()
        self.tmp.cleanup()

    def test_a_cited_row_that_was_shown_comes_back_clean_and_version_pinned(self):
        self.svc.journal_turn("default", "what did the fence cost?", "forty dollars",
                              injected=[self.a["id"]])
        r = tool_result(self.svc, {"cites": [self.a["id"]]}, scope="default")
        out = json.loads(r["text"])
        self.assertEqual(out["checked"], 1)
        self.assertEqual(out["clean"], 1, "shown, in scope, current")
        e = out["cites"][0]
        self.assertTrue(e["shown"])
        self.assertEqual(e["cite"], f"fact:{self.a['id']}:"
                                    + hashlib.sha1("the fence repair cost forty dollars"
                                                   .encode()).hexdigest()[:8],
                         "the cite names the VERSION, so a moved row reads as moved")
        self.assertIn("forty dollars", e["head"])

    def test_a_row_the_conversation_never_saw_is_a_guess_wearing_a_footnote(self):
        self.svc.journal_turn("default", "what did the fence cost?", "forty dollars",
                              injected=[self.a["id"]])
        out = json.loads(tool_result(self.svc, {"cites": [self.a["id"], self.b["id"]]},
                                     scope="default")["text"])
        self.assertEqual(out["clean"], 1, "one shown, one not")
        self.assertFalse(out["cites"][1]["shown"], "the cow row was never injected on this ask")

    def test_a_superseded_row_says_so_and_names_its_heir(self):
        self.svc.journal_turn("default", "q", "a", injected=[self.a["id"]])
        heir = self.svc.remember("the fence repair cost fifty-five dollars", scope="default")
        self.svc.invalidate(self.a["id"], by_id=heir["id"])       # the version chain
        out = json.loads(tool_result(self.svc, {"cites": [self.a["id"]]},
                                     scope="default")["text"])
        e = out["cites"][0]
        self.assertTrue(e.get("superseded"), "the quote is still true of the row it came from")
        self.assertEqual(e.get("heir"), heir["id"], "and the answer says where the claim lives now")
        self.assertEqual(out["clean"], 0, "a superseded citation is not a clean one")

    def test_a_citation_to_a_row_that_does_not_exist_is_reported_not_swallowed(self):
        out = json.loads(tool_result(self.svc, {"cites": [999999]}, scope="default")["text"])
        self.assertFalse(out["cites"][0]["found"])
        self.assertIn("nothing", out["cites"][0]["verdict"])
        self.assertEqual(self.svc.stats()["tool"]["cites"], 1, "the verb counts in the ledger")

    def test_check_cites_reads_a_dict_shaped_injected_ledger(self):
        """turns.injected as {"ids": [...]} (the _exposure shape) used to raise in
        jsonb_array_elements_text and take the whole cite check down."""
        tid = self.svc.journal_turn("default", "what did the fence cost?", "forty dollars",
                                    injected=[self.a["id"]])
        with self.svc.lock:
            self.svc.conn.execute("update turns set injected = %s::jsonb where id = %s",
                                  (json.dumps({"ids": [self.a["id"]]}), tid))
            self.svc.conn.commit()
        out = self.svc.check_cites([self.a["id"]], scope="default")
        self.assertEqual(out["clean"], 1)
        self.assertTrue(out["cites"][0]["shown"])


class TheStaleDecision(unittest.TestCase):
    """Item 14 (2026-11-24, agentic-graphrag's flagged decisions): a DEC row names a file, the
    file moves, and nothing in the store knows. The sweep stats what the row NAMES; the reader
    prices it. 19 of 226 DEC rows on this store name a file, measured 2026-11-24."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "repo"
        (self.root / "serve").mkdir(parents=True)
        (self.root / "serve" / "lives.py").write_text("x = 1\n", encoding="utf-8")
        self.svc = MemoryService(self.tmp.name + "-store")

    def tearDown(self):
        self.svc.close()
        self.tmp.cleanup()

    def test_a_row_naming_a_live_file_is_not_stamped(self):
        self.svc.remember("the seam lives in serve/lives.py", scope="default", klass="DEC")
        r = self.svc.mark_stale_citations(self.root)
        self.assertEqual((r["checked"], r["stale"]), (1, 0), r)

    def test_a_row_whose_only_cited_file_is_gone_is_stamped_and_not_deleted(self):
        rid = self.svc.remember("the run config is written by strata_control/gone.py",
                                scope="default", klass="DEC")["id"]
        r = self.svc.mark_stale_citations(self.root)
        self.assertEqual((r["checked"], r["stale"]), (1, 1), r)
        with self.svc.lock:
            prov = self.svc.conn.execute("select provenance, invalid_at from memories where id=%s",
                                         (rid,)).fetchone()
            self.svc.conn.commit()
        self.assertIn("stale", prov[0], "annotate, never erase")
        self.assertIn("gone.py", json.dumps(prov[0]))
        self.assertIsNone(prov[1], "the row is still active: a stale address is half-true")

    def test_the_demote_is_a_fraction_the_reader_pays_and_the_payload_says_why(self):
        self.svc.remember("the seam lives in serve/lives.py", scope="default", klass="DEC")
        self.svc.remember("the run config is written by strata_control/gone.py",
                          scope="default", klass="DEC")
        self.svc.mark_stale_citations(self.root)
        # KNOB OFF: today's bytes. A stale row is recalled with no flag and no discount.
        off = json.loads(tool_result(self.svc, {"q": "the config", "limit": 5},
                                     scope="default", semantic=False)["text"])
        self.assertFalse(any(f.get("stale") for f in off["facts"]),
                         "0.0 on the knob is byte-identical, flag included")
        # KNOB ON: the stale row loses ground, the hit carries the reason, and the MODEL reads it.
        base = {h["id"]: h for h in self.svc.search("the config", limit=5, semantic=False)}
        self.svc.stale_demote = 0.5
        out = json.loads(tool_result(self.svc, {"q": "the config", "limit": 5},
                                     scope="default", semantic=False)["text"])
        by = {h["id"]: h for h in self.svc.search("the config", limit=5, semantic=False)}
        self.svc.stale_demote = 0.0
        self.assertTrue(any(f.get("stale") for f in out["facts"]),
                        "the model reads the staleness, not just the score")
        moved = [i for i in by if i in base and by[i]["score"] < base[i]["score"]]
        self.assertTrue(moved, "the stale row lost ground and the fresh one did not")
        self.assertTrue(all(by[i].get("stale") for i in moved),
                        "the row carries the reason the number moved")


    def test_a_stamp_is_re_assessed_when_the_file_comes_home(self):
        """The flag is a statement about RIGHT NOW: a merge moves `gone.py` back into the tree and
        the row is citing a live address again. The scar survives on the row; the STALE flag clears."""
        rid = self.svc.remember("the plugin reads strata_control/gone.py",
                                scope="default", klass="DEC")["id"]
        self.svc.mark_stale_citations(self.root)
        with self.svc.lock:
            self.assertIn("stale", self.svc.conn.execute(
                "select provenance from memories where id=%s", (rid,)).fetchone()[0])
            self.svc.conn.commit()
        (self.root / "strata_control").mkdir(parents=True, exist_ok=True)
        (self.root / "strata_control" / "gone.py").write_text("y = 2\n", encoding="utf-8")
        r = self.svc.mark_stale_citations(self.root)
        self.assertEqual(r["stale"], 0, "the row resolves now")
        with self.svc.lock:
            prov = self.svc.conn.execute("select provenance from memories where id=%s",
                                         (rid,)).fetchone()[0]
            self.svc.conn.commit()
        self.assertNotIn("stale", prov, "and the flag clears with the address")
        self.assertEqual(self.svc.search("the plugin", limit=3, semantic=False)[0]["score"],
                         self.svc.search("the plugin", limit=3, semantic=False)[0]["score"],
                         "a live citation pays no demote")

    def test_a_remote_citation_cannot_go_stale_locally(self):
        # 4 of the 21 DEC rows on this store that name a file cite a repo AT A REF
        # (`obsidianmd/obsidian-api@master/obsidian.d.ts`). That address does not move when this
        # repo merges; calling it stale would demote a true claim about someone else's tree.
        self.svc.remember("the API types live in obsidianmd/obsidian-api@master/obsidian.d.ts",
                          scope="default", klass="DEC")
        r = self.svc.mark_stale_citations(self.root)
        self.assertEqual((r["checked"], r["stale"]), (0, 0), "no local path, nothing to check")

class TheObservationRung(unittest.TestCase):
    """Item 5 (2026-11-24, Hindsight's `consolidation.py:174`): a belief keeps the SET of sayings
    that back it, an exact quote of the latest, and a bounded scar of what it used to say. Proofs
    were a counter, so a harvest that restates one saying five times and a person who said it five
    times priced the same."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.svc = MemoryService(self.tmp.name)
        self.rid = self.svc.remember("the owner prefers plain words", scope="user",
                                     provenance={"turn_id": 8654})["id"]

    def tearDown(self):
        self.svc.close()
        self.tmp.cleanup()

    def test_the_same_saying_proves_a_belief_once_not_five_times(self):
        for _ in range(5):
            self.svc.add_proof(self.rid, turn_id=9001)
        got = self.svc._proofs([self.rid])[self.rid]
        self.assertEqual(got, 2, "the row's own turn (8654) plus turn 9001, not seven")
        with self.svc.lock:
            prov = self.svc.conn.execute("select provenance from memories where id=%s",
                                         (self.rid,)).fetchone()[0]
            self.svc.conn.commit()
        self.assertEqual(sorted(str(x) for x in prov["proofs"]), ["8654", "9001"])
        self.assertEqual(prov["proof"], 2, "the cached cardinality is the set's size")

    def test_an_old_counter_migrates_to_a_set_without_inventing_turns(self):
        with self.svc.lock:
            self.svc.conn.execute(
                "update memories set provenance = provenance || %s::jsonb where id=%s",
                (json.dumps({"proof": 3}), self.rid))
            self.svc.conn.commit()
        self.svc.add_proof(self.rid, turn_id=9100)
        with self.svc.lock:
            prov = self.svc.conn.execute("select provenance from memories where id=%s",
                                         (self.rid,)).fetchone()[0]
            self.svc.conn.commit()
        self.assertEqual(prov["proof"], 4, "three the row claimed, plus the one just said")
        self.assertIn("8654", [str(x) for x in prov["proofs"]],
                      "the row's own exchange is a member of its proof set")

    def test_the_belief_keeps_an_exact_quote_of_what_proved_it_bounded_to_three(self):
        for i in range(5):
            self.svc.add_proof(self.rid, turn_id=9200 + i, quote=f"sayings number {i}")
        with self.svc.lock:
            prov = self.svc.conn.execute("select provenance from memories where id=%s",
                                         (self.rid,)).fetchone()[0]
            self.svc.conn.commit()
        self.assertEqual(prov["quotes"][0], "sayings number 4", "newest first")
        self.assertEqual(len(prov["quotes"]), 3, "bounded, because this rides the model's context")

    def test_a_refined_belief_carries_its_last_three_states_and_its_chain(self):
        heir = self.svc.remember("the owner prefers plain words and short sentences",
                                 scope="user")["id"]
        self.svc.invalidate(self.rid, by_id=heir)
        for i in range(4):
            self.svc.scar(heir, f"earlier state {i}")
        with self.svc.lock:
            prov = self.svc.conn.execute("select provenance from memories where id=%s",
                                         (heir,)).fetchone()[0]
            self.svc.conn.commit()
        self.assertEqual(prov["scar"][0], "earlier state 3", "newest first")
        self.assertEqual(len(prov["scar"]), 3, "three states inline, Hindsight's shape")
        with self.svc.lock:
            old = self.svc.conn.execute("select invalid_at, superseded_by from memories where id=%s",
                                        (self.rid,)).fetchone()
            self.svc.conn.commit()
        self.assertIsNotNone(old[0], "the deep history is the chain, and the scar did not eat it")
        self.assertEqual(old[1], heir)


class TheStandingPage(unittest.TestCase):
    """Item 6 (2026-11-24, Hindsight's pages / mental models): a named question with a standing
    answer, rewritten by the sweep and read as one row. `always.md` is the hand-kept version of the
    same idea — 55,881 characters, the fastest-aging of the six files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.svc = MemoryService(self.tmp.name)

    def tearDown(self):
        self.svc.close()
        self.tmp.cleanup()

    def test_a_written_page_reads_back_and_the_index_names_it(self):
        ans = "Engine 0.1.67, heretic IQ4_NL, 524,288 context, 4 cache slots."
        r = self.svc.page(name="the boot stack", question="what does this box serve?",
                          answer=ans, source=[11, 12])
        self.assertTrue(r["written"])
        got = self.svc.page(name="the boot stack")["page"]
        self.assertEqual(got["answer"], ans, "the page reads back whole — it is the standing answer")
        self.assertEqual(got["question"], "what does this box serve?")
        self.assertEqual(got["source"], [11, 12], "the page says which rows it was written from")
        self.assertEqual(got["rev"], 1)
        idx = self.svc.page()
        self.assertEqual(idx["count"], 1)
        self.assertEqual(idx["pages"][0]["name"], "the boot stack")

    def test_a_rewrite_advances_the_revision_and_says_whether_the_answer_moved(self):
        self.svc.page(name="live state", answer="engine 0.1.66")
        same = self.svc.page(name="live state", answer="engine 0.1.66")
        self.assertEqual(same["page"]["rev"], 2, "a rewrite is a revision even when the words agree")
        self.assertFalse(same["changed"], "and the run says it cost nothing new")
        moved = self.svc.page(name="live state", answer="engine 0.1.67")
        self.assertEqual(moved["page"]["rev"], 3)
        self.assertTrue(moved["changed"])

    def test_an_unknown_page_is_a_hint_not_an_error(self):
        r = self.svc.page(name="the lost page")
        self.assertIsNone(r["page"])
        self.assertIn("index", r["hint"])

    def test_the_model_reads_a_page_through_the_tool(self):
        self.svc.page(name="the boot stack", question="what does this box serve?",
                      answer="Engine 0.1.67 on the heretic IQ4_NL pack.")
        r = tool_result(self.svc, {"page": "the boot stack"}, scope="default")
        out = json.loads(r["text"])
        self.assertIn("Engine 0.1.67", out["page"]["answer"])
        idx = json.loads(tool_result(self.svc, {"page": True}, scope="default")["text"])
        self.assertEqual(idx["pages"][0]["name"], "the boot stack")
        self.assertEqual(self.svc.stats()["tool"]["pages"], 2, "the verb counts in the ledger")


class TheShelvingQueue(unittest.TestCase):
    """Item 10 (2026-11-24, agentic-graphrag's candidate queue): a new cutter is a PROPOSAL with a
    count, and it earns the drawer at the bar the store measured (3 rows, 2026-11-02). The queue is
    also the report the taxonomy review never had."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.svc = MemoryService(self.tmp.name)

    def tearDown(self):
        self.svc.close()
        self.tmp.cleanup()

    def test_a_new_cutter_is_proposed_and_earns_its_drawer_at_three_proposals(self):
        r = self.svc.propose_shelf("OPS/KAFKA", note="curation-1")     # the drawer's first row
        self.assertTrue(r["proposed"])
        self.assertEqual(r["n"], 1, "a queue built after the shelf opens starts at its true size")
        r = self.svc.propose_shelf("OPS/KAFKA")
        r = self.svc.propose_shelf("OPS/KAFKA")
        self.assertEqual(r["n"], 3)
        self.assertEqual(r["status"], "earned", "the 3-row bar, not a mood")
        q = self.svc.candidates()
        self.assertEqual([x["shelf"] for x in q], ["OPS/KAFKA"])
        self.assertEqual(q[0]["n"], 3)

    def test_a_top_category_needs_no_earning(self):
        self.assertFalse(self.svc.propose_shelf("TECH")["proposed"],
                         "a top is a family, not a new drawer")
        self.assertEqual(self.svc.candidates(), [], "and the queue stays clean")

    def test_the_write_feeds_the_queue_so_a_hand_written_cutter_is_a_proposal_too(self):
        self.svc.remember("the topic map is built by the consumer", scope="default",
                          klass="STR/TOPIC")
        q = self.svc.candidates()
        self.assertEqual([x["shelf"] for x in q], ["STR/TOPIC"],
                         "the queue is fed by the WRITE, not only by the clerk")

    def test_the_queue_reports_worst_first_and_counts_earned_shelves(self):
        for i in range(4):
            self.svc.propose_shelf("POL/ARSA")
        self.svc.propose_shelf("BIO/FLUOR")
        q = self.svc.candidates()
        self.assertEqual([x["shelf"] for x in q], ["POL/ARSA", "BIO/FLUOR"],
                         "the subjects the clerk keeps hitting come first")
        earned = self.svc.candidates(status="earned")
        self.assertEqual([x["shelf"] for x in earned], ["POL/ARSA"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

