"""The document index (RAG for the corpus, 2026-10-31): chunk rows in the store, the file on disk.

    python -m unittest serve.test_docs -v

One store, one shape: a folder of text files becomes chunk rows on a DOC/<CORPUS> shelf, in a
scope per corpus, with the spine provenance {file, offset, n, sha256, chunk_sha256} that expands
a hit back into the original passage. The index is INCREMENTAL - the morning pass costs one
stat() sweep, not the whole corpus - keyed by (size, mtime) with sha256 as the authority.
Mock engine, real Postgres (the shared test cluster), no GPU, no embedder: the lexical arm is
the P0 path; the semantic arm rides the same rows the embedder backfills later.
"""
import http.client
import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve import docs as D                      # the module, so the version test can bump it
from serve.docs import Docs, pack_chunks, chunker_fingerprint as _fp
from serve.memory import norm_text
from serve.server import MockEngine, Service, serve, ByteTokenizer
from serve.test_memory import MemoryService

try:                                # the suite's own driver (ADR-002): psycopg, same as serve/memory
    import psycopg as _psycopg
    _connect = _psycopg.connect
except ImportError:                 # pragma: no cover - the store needs it anyway
    import psycopg2 as _psycopg2    # type: ignore
    _connect = _psycopg2.connect

ROOT = Path(__file__).resolve().parents[1]


def _federalish(seed: str, paras: int) -> str:
    """Multi-paragraph document text, paragraph k carrying its own rare word."""
    return "\n\n".join(
        f"It is a truth of the {seed} that the {seed}lith {k} governs the extent of the sphere, "
        f"and faction {seed}-{k} arises from the love of gain among men."
        for k in range(paras))


class Chunker(unittest.TestCase):
    """The chunker's contract: bounded rows, no lost words, paragraph-aware boundaries."""

    def test_chunks_stay_within_the_row_ceiling(self):
        text = _federalish("hamil", 400)
        for cap in (200, 1200, 3900):
            for mode in ("paragraphs", "fixed"):
                chunks = pack_chunks(text, cap=cap, mode=mode)
                self.assertTrue(chunks, f"{mode} cap {cap} produced nothing")
                self.assertTrue(all(len(c) <= cap for c in chunks),
                                f"{mode} cap {cap} produced a row over the ceiling")

    def test_every_word_survives_the_split(self):
        text = _federalish("jay", 30)
        for mode in ("paragraphs", "fixed"):
            joined = norm_text(" ".join(pack_chunks(text, cap=1200, mode=mode)))
            self.assertEqual(joined, norm_text(text), f"{mode} lost or duplicated words")

    def test_paragraph_mode_packs_whole_paragraphs_when_they_fit(self):
        text = _federalish("madison", 6)
        chunks = pack_chunks(text, cap=3900, mode="paragraphs")
        self.assertEqual(len(chunks), 1, "six short paragraphs pack into one row")
        paras = text.split("\n\n")
        big = "\n\n".join([_federalish("large", 3)] * 40)      # way over one row
        chunks = pack_chunks(big, cap=3900, mode="paragraphs")
        self.assertTrue(len(chunks) > 1, "the packer must overflow into a second row")
        # the boundary law: a packed row ENDS at a paragraph break, never mid-sentence
        self.assertTrue(chunks[0].endswith("among men."), chunks[0][-40:])

    def test_a_single_huge_paragraph_is_hard_split(self):
        text = "word " * 3000
        chunks = pack_chunks(text, cap=1000, mode="paragraphs")
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 1000 for c in chunks))

    def test_a_word_longer_than_the_cap_is_cut_not_left_whole(self):
        """Audit 2026-10-31: a word over `cap` used to ride alone, so pack_chunks returned a row
        over the ceiling and remember() raised mid-pass (a base64 blob or a long URL is enough)."""
        blob = "x" * 4500
        for mode in ("paragraphs", "fixed"):
            chunks = pack_chunks(f"start {blob} end", cap=1000, mode=mode)
            self.assertTrue(all(len(c) <= 1000 for c in chunks), f"{mode}: row over the ceiling")
            self.assertEqual("".join(chunks).replace(" ", ""), "start" + blob + "end",
                             f"{mode}: the split lost or duplicated characters")


class DocIndexStore(unittest.TestCase):
    """The index over the store: ledger, rows, incremental rescan, removal - no HTTP."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)
        self.docs_dir = Path(self.tmp.name) / "corpus"
        self.docs_dir.mkdir()
        (self.docs_dir / "fed10.txt").write_text(_federalish("faction", 8), encoding="utf-16")
        (self.docs_dir / "fed51.txt").write_text(_federalish("sphere", 8), encoding="utf-8")
        (self.docs_dir / "notes.md").write_text("# A memo\n\nThe memo speaks of malconduct.",
                                                 encoding="utf-8")
        (self.docs_dir / "binary.bin").write_bytes(b"\x00\x01\x02\x03")

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def _rows(self, scope):
        return self.mem.conn.execute(
            "select id, text, source, class, provenance, scope from memories "
            "where scope=%s and invalid_at is null order by id", (scope,)).fetchall()

    def test_index_files_the_corpus_on_one_shelf_with_the_spine(self):
        r = self.mem.docs.index(self.docs_dir, corpus="founding")
        self.assertEqual(r["files"], 3, "txt and md index; the .bin does not")
        self.assertGreater(r["chunks"], 0)
        self.assertEqual(r["skipped"], 0)
        rows = self._rows("doc-founding")
        self.assertEqual(len(rows), r["chunks"], "one row per chunk, and no more")
        for row in rows:
            self.assertTrue(row[2].startswith("doc-index"), row[2])
            self.assertEqual(row[3], "DOC/FOUNDING")
            prov = row[4]
            for key in ("file", "offset", "n", "sha256", "chunk_sha256"):
                self.assertIn(key, prov, f"spine missing {key}")
        ledger = self.mem.docs.list(corpus="founding")
        self.assertEqual({d["path"] for d in ledger},
                         {"fed10.txt", "fed51.txt", "notes.md"})
        self.assertEqual({d["corpus"] for d in ledger}, {"founding"})

    def test_doc_budget_refuses_the_file_that_would_cross_it(self):
        # everos-port 5: the budget is replace-aware and refuses BEFORE deleting the
        # file's previous rows, so a refused re-index leaves the old index standing.
        self.mem.doc_budget = 2   # the fixture corpus packs to 3 chunks at the default cap
        with self.assertRaises(ValueError) as cm:
            self.mem.docs.index(self.docs_dir, corpus="founding")
        self.assertIn("doc budget 2", str(cm.exception))
        held = self._rows("doc-founding")
        self.assertLessEqual(len(held), 2, "the pass stopped at the wall, mid-corpus is fine")
        self.mem.doc_budget = 0                       # 0 = unlimited, the shipped default
        r = self.mem.docs.index(self.docs_dir, corpus="founding")
        self.assertGreater(r["chunks"], 0)
        total = len(self._rows("doc-founding"))
        self.mem.doc_budget = total                   # exactly at the wall: a rescan fits
        again = self.mem.docs.index(self.docs_dir, corpus="founding")
        self.assertEqual(again["files"], 0, "unchanged files never trip the wall")

    def test_rescan_of_an_unchanged_folder_is_a_stat_sweep(self):
        first = self.mem.docs.index(self.docs_dir, corpus="founding")
        ids_before = {r[0] for r in self._rows("doc-founding")}
        ledger_before = {d["path"]: d["mtime"] for d in self.mem.docs.list(corpus="founding")}
        second = self.mem.docs.index(self.docs_dir, corpus="founding")
        self.assertEqual(second["files"], 0, "nothing moved: the morning pass re-chunks nothing")
        self.assertEqual(second["unchanged"], 3, "the sweep saw all three files and worked on none")
        self.assertEqual({r[0] for r in self._rows("doc-founding")}, ids_before,
                         "an unchanged file keeps its exact rows")
        ledger_after = {d["path"]: d["mtime"] for d in self.mem.docs.list(corpus="founding")}
        self.assertEqual(ledger_after, ledger_before, "the ledger keeps its stamps: no writes")

    def test_one_changed_file_replaces_its_own_chunks_only(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        before = {r[4]["file"]: [x for x in self._rows("doc-founding") if x[4]["file"] == r[4]["file"]]
                  for r in self._rows("doc-founding")}
        time.sleep(0.02)                      # mtime resolution is not the detector; sha is
        (self.docs_dir / "fed51.txt").write_text(_federalish("sphere", 60), encoding="utf-8")
        r = self.mem.docs.index(self.docs_dir, corpus="founding")
        self.assertEqual(r["files"], 1, "exactly the touched file re-chunks")
        self.assertEqual(r["unchanged"], 2)
        rows = self._rows("doc-founding")
        fed51 = [x for x in rows if x[4]["file"] == "fed51.txt"]
        self.assertGreater(len(fed51), len(before["fed51.txt"]), "the longer text stored more")
        self.assertEqual(len([x for x in rows if x[4]["file"] == "fed10.txt"]),
                         len(before["fed10.txt"]), "the neighbours kept their rows")
        # the OLD chunk ids are gone (replace, not append): no row keeps a superseded id
        self.assertNotIn(before["fed51.txt"][0][0], {x[0] for x in fed51})

    def test_removal_leaves_the_ledger_empty_and_the_store_quiet(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        self.assertTrue(self.mem.docs.remove("founding"))
        self.assertEqual(self._rows("doc-founding"), [])
        self.assertEqual(self.mem.docs.list(corpus="founding"), [])
        self.assertFalse(self.mem.docs.remove("nosuch"), "removing what is not there says so")

    def test_nested_folders_keep_their_relative_path_on_the_spine(self):
        (self.docs_dir / "debates").mkdir()
        (self.docs_dir / "debates" / "conv.txt").write_text(_federalish("convention", 2),
                                                             encoding="utf-8")
        self.mem.docs.index(self.docs_dir, corpus="founding")
        files = {d["path"] for d in self.mem.docs.list(corpus="founding")}
        self.assertIn("debates/conv.txt", files)

    def test_indexed_chunks_are_recallable_by_shelf_and_by_scope(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        hits = self.mem.search("sphere lith 7 governs extent", scope="doc-founding", limit=5,
                               semantic=False)
        self.assertTrue(hits, "the lexical arm reaches a chunk of the corpus")
        self.assertIn("sphere", hits[0]["text"])
        shelf = self.mem.search("faction lith 2 arises gain", scope="doc-founding",
                                   classes=["DOC/FOUNDING"], limit=5, semantic=False)
        self.assertTrue(shelf, "the shelf filter reaches the same rows")
        hits = self.mem.search("memo speaks malconduct", scope="doc-founding", limit=3,
                               semantic=False)
        self.assertTrue(hits and "malconduct" in hits[0]["text"])

    def test_explicit_corpus_names_the_scope_and_the_shelf(self):
        self.mem.docs.index(self.docs_dir, corpus="debate", klass="DOC/CONV",
                            scope="convention")
        rows = self._rows("convention")
        self.assertTrue(rows)
        self.assertEqual({r[3] for r in rows}, {"DOC/CONV"})

    def test_stats_separates_facts_from_doc_chunks(self):
        """The Memory page's FACTS tile must not be inflated by the routing shelf: stats splits
        the active rows by family - facts (what the server remembers) vs doc chunks (the map)."""
        self.mem.remember("the owner ratified the boot etiquette on 2026-10-24")
        self.mem.docs.index(self.docs_dir, corpus="founding")
        s = self.mem.stats()
        self.assertEqual(s["memories"], s["facts"] + s["doc_chunks"],
                         "the total is the sum of the two families")
        self.assertEqual(s["facts"], 1, "one remembered fact, no matter how many chunks")
        self.assertGreaterEqual(s["doc_chunks"], 3, "the fixture's three files, one row each")

    def test_block_header_counts_facts_not_the_shelf(self):
        """"shown N of M active" is the model's sense of the store's size: M is the FACTS
        count, so a 30k-chunk routing shelf does not make the memory feel like 30k notes."""
        for i in range(3):
            self.mem.remember(f"standing fact {i} about the venue night")
        self.mem.docs.index(self.docs_dir, corpus="founding")
        block, shown, _ = self.mem.block_for(
            [{"role": "user", "content": "the venue night"}], scope="default")
        self.assertIn('of 3 active', block.splitlines()[0], block.splitlines()[0])

    def test_fixed_mode_is_the_control_chunker(self):
        r = self.mem.docs.index(self.docs_dir, corpus="founding", mode="fixed", cap=1500)
        self.assertGreater(r["chunks"], 0)
        rows = self._rows("doc-founding")
        self.assertTrue(all(len(x[1]) <= 1500 for x in rows))

    # THE CUTTER'S IDENTITY (2026-11-24, Phase 6). The stat key used to carry size, mtime and
    # sha256 only, so a paragraphs -> sections re-index of an untouched folder was a no-op sweep
    # and `--force` answered "did the cutters change?" by re-doing all 141 files. The ledger now
    # keeps mode, cap and the chunker version, so the rules are part of "unchanged".

    def test_a_mode_change_rechunks_without_force_and_a_same_mode_sweep_stays_quiet(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        ids_before = {r[0] for r in self._rows("doc-founding")}
        sweep = self.mem.docs.index(self.docs_dir, corpus="founding")
        self.assertEqual(sweep["files"], 0, "the same rules on the same files: nothing to do")
        moved = self.mem.docs.index(self.docs_dir, corpus="founding", mode="sections")
        self.assertEqual(moved["files"], 3, "the cutters changed, so every file is re-cut")
        self.assertNotEqual({r[0] for r in self._rows("doc-founding")}, ids_before,
                            "sections rows are not the paragraphs rows")
        again = self.mem.docs.index(self.docs_dir, corpus="founding", mode="sections")
        self.assertEqual(again["files"], 0, "and the next sweep knows it")

    def test_the_ledger_names_the_rules_that_made_the_rows(self):
        self.mem.docs.index(self.docs_dir, corpus="founding", mode="sections", cap=1200)
        with self.mem.lock:
            row = self.mem.conn.execute(
                "select mode, cap, chunker_hash from docs limit 1").fetchone()
            self.mem.conn.commit()
        self.assertEqual(row[0], "sections")
        self.assertEqual(int(row[1]), 1200)
        self.assertEqual(row[2], _fp("sections", 1200),
                         "the fingerprint is the one the code computes, not one typed by hand")

    def test_the_stamp_says_which_rules_made_the_rows_and_costs_no_rechunk(self):
        """Phase 6's repair for an existing corpus: the fingerprint columns arrived late, so an
        unstamped shelf re-chunks once on the next sweep — 229 s and a ~4.5 h re-embed of rows
        whose text does not change. One UPDATE buys that back, and the sweep must stay quiet."""
        first = self.mem.docs.index(self.docs_dir, corpus="founding", mode="sections", cap=400)
        self.assertGreater(first["chunks"], 0)
        ids = {r[0] for r in self._rows("doc-founding")}
        n = self.mem.docs.stamp_mode("founding", "sections", 400)
        self.assertEqual(n, 3, "one ledger row per book")
        sweep = self.mem.docs.index(self.docs_dir, corpus="founding", mode="sections", cap=400)
        self.assertEqual(sweep["files"], 0, "the stamp is what the sweep compares")
        self.assertEqual({r[0] for r in self._rows("doc-founding")}, ids, "the vectors ride on")
        self.assertEqual(self.mem.docs.corpora()[0]["corpus"], "founding")
        self.assertRaises(ValueError, self.mem.docs.stamp_mode, "founding", "stanza", 400)

    def test_a_chunker_version_bump_queues_the_corpus_once_then_goes_quiet(self):
        """The version is the half `mode` cannot carry: the packing rules change (the hyphen join,
        the heading that opens a row) with the mode fixed. Bumping it must cost exactly one pass."""
        self.mem.docs.index(self.docs_dir, corpus="founding")
        old = D.CHUNKER_VERSION
        try:
            D.CHUNKER_VERSION = old + "-test"
            r = self.mem.docs.index(self.docs_dir, corpus="founding")
            self.assertEqual(r["files"], 3, "new rules, so the rows are old")
            self.assertEqual(self.mem.docs.index(self.docs_dir, corpus="founding")["files"], 0,
                             "and the pass is paid once")
        finally:
            D.CHUNKER_VERSION = old

    def test_replace_folds_the_retired_rows_out_of_the_token_table(self):
        """Audit F1: the per-file replace must tell the store's cached token table WHICH rows
        died (retired=), not just that the stamp moved - else the server ranks against a
        phantom corpus of deleted chunks until its next rebuild."""
        self.mem.docs.index(self.docs_dir, corpus="founding")
        seen: list = []
        real = self.mem._dedupe_amend
        self.mem._dedupe_amend = lambda *a, **kw: (seen.append(kw.get("retired") or ()),
                                                   real(*a, **kw))[1]
        try:
            (self.docs_dir / "fed51.txt").write_text(_federalish("sphere", 40), encoding="utf-8")
            self.mem.docs.index(self.docs_dir, corpus="founding")
        finally:
            self.mem._dedupe_amend = real
        folded = [i for fold in seen for i in fold]
        self.assertTrue(folded, "the replace passed retired ids to the token-table fold")

    def test_a_tilde_folder_is_a_path_not_a_literal_directory_name(self):
        """Audit F2: an app sends "~/kb"; index() must expanduser it."""
        import os
        with tempfile.TemporaryDirectory() as home:
            (Path(home) / "kb").mkdir()
            (Path(home) / "kb" / "one.txt").write_text(_federalish("tilde", 2), encoding="utf-8")
            old = os.environ.get("HOME")
            os.environ["HOME"] = home
            try:
                r = self.mem.docs.index("~/kb", corpus="tilde")
            finally:
                if old is not None:
                    os.environ["HOME"] = old
            self.assertEqual(r["files"], 1)

    def test_exts_as_a_comma_string_is_not_iterated_as_characters(self):
        """Audit F4: ".txt,.md" arriving as a STRING used to split into letters, and
        endswith(('.', 't', ...)) matches half the folder."""
        (self.docs_dir / "extra.json").write_text('{"a": 1}', encoding="utf-8")
        r = self.mem.docs.index(self.docs_dir, corpus="founding", exts=".txt,.md")
        self.assertEqual(r["files"], 3)
        files = {d["path"] for d in self.mem.docs.list(corpus="founding")}
        self.assertNotIn("extra.json", files)

    def test_every_statement_the_index_runs_holds_the_store_lock(self):
        """Audit 2026-10-31: the class's own law is 'every statement runs under svc.lock', and
        the stat-gate SELECT read the ledger outside it. The doc tests are single-threaded, so
        this is the check that makes the law visible: v0.2.9 added parallel slots, and one
        connection shared by two writers is exactly where that reads wrong."""
        real, outside = self.mem.conn, []
        owned = self.mem.lock._is_owned        # RLock: does THIS thread hold it right now?

        class LockGuard:
            def __init__(self, conn):
                self._c = conn

            def execute(self, *a, **k):
                if not owned():
                    outside.append(str(a[0]).splitlines()[0][:48])
                return self._c.execute(*a, **k)

            def __getattr__(self, name):       # commit, cursor, rollback: the real connection's
                return getattr(self._c, name)

        self.mem.conn = LockGuard(real)
        try:
            self.mem.docs.index(self.docs_dir, corpus="founding")
        finally:
            self.mem.conn = real
        self.assertEqual(outside, [], "statements ran on the store connection outside svc.lock")

    def test_a_cap_above_the_row_ceiling_is_clamped_not_stored_over(self):
        """Audit 2026-10-31: --cap and the wire's "cap" reached remember() unclamped, and the
        store refuses any row over 4,000 characters - so a generous cap killed the pass."""
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "big.txt").write_text("faction " * 1500, encoding="utf-8")   # ~12,000 chars
            r = self.mem.docs.index(d, corpus="clamped", cap=9000)
            self.assertEqual(r["files"], 1)
            rows = self._rows("doc-clamped")
            self.assertGreater(len(rows), 1, "the clamp splits the paragraph")
            self.assertTrue(all(len(x[1]) <= 4000 for x in rows), max(len(x[1]) for x in rows))

    def test_a_human_corpus_name_gets_a_legal_shelf_and_a_legal_scope(self):
        """Audit 2026-10-31: the old weld produced DOC/THE-FEDERALIST-PAPERS-1788, which CLASS_RE
        refuses (no hyphen), and scope_name() answered the illegal name with 'default' - so a
        corpus with a space filed its chunks in the user's own project scope."""
        r = self.mem.docs.index(self.docs_dir, corpus="the federalist papers.1788")
        self.assertEqual(r["class"], "DOC/THE.FEDERALIST.PAPERS.1788")
        self.assertEqual(r["scope"], "doc-the-federalist-papers.1788")
        self.assertTrue(self._rows(r["scope"]))
        self.assertEqual(self._rows("default"), [], "nothing leaked into the user's default scope")

    def test_an_illegal_explicit_scope_is_refused_rather_than_silently_defaulted(self):
        with self.assertRaises(ValueError):
            self.mem.docs.index(self.docs_dir, corpus="founding", scope="not a scope")
        self.assertEqual(self._rows("default"), [])

    def test_a_corpus_keeps_its_ledger_scope_and_refuses_a_silent_move(self):
        """Audit F5, now guarded: the per-file replace only knows the CURRENT scope, so a changed
        scope used to leave the old scope's rows standing beside the new ones."""
        first = self.mem.docs.index(self.docs_dir, corpus="founding", scope="convention")
        self.assertEqual(first["scope"], "convention")
        again = self.mem.docs.index(self.docs_dir, corpus="founding")     # names no scope
        self.assertEqual(again["scope"], "convention", "a re-index adopts the ledger's home")
        before = len(self._rows("convention"))
        with self.assertRaises(ValueError) as cm:
            self.mem.docs.index(self.docs_dir, corpus="founding", scope="assembly")
        self.assertIn("convention", str(cm.exception))
        self.assertEqual(len(self._rows("convention")), before, "the refusal changed nothing")
        self.assertEqual(self._rows("assembly"), [])

    def test_identical_passages_in_two_files_keep_their_own_rows(self):
        """Audit 2026-10-31: remember()'s exact-text dedup ran over the whole scope, so the second
        file's chunk folded into the FIRST file's row and its provenance (file, offset) was lost."""
        with tempfile.TemporaryDirectory() as d:
            text = _federalish("twin", 3)
            (Path(d) / "a.txt").write_text(text, encoding="utf-8")
            (Path(d) / "b.txt").write_text(text, encoding="utf-8")
            r = self.mem.docs.index(d, corpus="twins")
            self.assertEqual(r["chunks"], 2, "one row per chunk per file")
            rows = self._rows("doc-twins")
            self.assertEqual(len(rows), 2, "no chunk folded into its twin in the other file")
            self.assertEqual({x[4]["file"] for x in rows}, {"a.txt", "b.txt"})

    def test_prune_folds_the_retired_rows_out_of_the_token_table(self):
        """Audit 2026-10-31: the prune deleted without RETURNING id and amended with nothing
        retired, so the cached df weights kept counting rows that were gone."""
        self.mem.docs.index(self.docs_dir, corpus="founding")
        (self.docs_dir / "notes.md").unlink()
        seen: list = []
        real = self.mem._dedupe_amend
        self.mem._dedupe_amend = lambda *a, **kw: (seen.append(kw.get("retired") or ()),
                                                   real(*a, **kw))[1]
        try:
            r = self.mem.docs.index(self.docs_dir, corpus="founding")
        finally:
            self.mem._dedupe_amend = real
        self.assertEqual(r["removed"], 1)
        self.assertTrue([i for fold in seen for i in fold],
                        "the prune passed the retired ids to the token-table fold")

    def test_prune_retires_rows_the_ledger_never_learned(self):
        """A pass killed between its chunk writes and its ledger upsert leaves rows no ledger-only
        prune can see: the live founding pass left 66 of them for one Hume volume."""
        self.mem.docs.index(self.docs_dir, corpus="founding")
        self.mem.remember("an orphan chunk of a file the ledger never heard of", scope="doc-founding",
                          provenance={"file": "influencers/ghost.txt", "corpus": "founding",
                                      "offset": 0, "n": 0})
        self.assertTrue(any(x[4]["file"] == "influencers/ghost.txt" for x in self._rows("doc-founding")))
        self.mem.docs.index(self.docs_dir, corpus="founding")
        self.assertFalse(any(x[4]["file"] == "influencers/ghost.txt" for x in self._rows("doc-founding")),
                         "the orphan row is retired with the corpus, not left standing")

    def test_empty_folder_walk_never_wipes_the_corpus(self):
        """Item 7: an empty walk (wrong/unmounted folder) used to prune EVERYTHING -
        `<> all(%s)` over an empty seen set is true for every row. The prune is
        skipped and flagged; remove() is the only way to empty a corpus."""
        self.mem.docs.index(self.docs_dir, corpus="founding")
        before = len(self._rows("doc-founding"))
        self.assertGreater(before, 0)
        with tempfile.TemporaryDirectory() as empty:
            r = self.mem.docs.index(empty, corpus="founding")
        self.assertEqual(r["removed"], 0)
        self.assertTrue(r["prune_skipped_empty"], r)
        self.assertEqual(len(self._rows("doc-founding")), before)

    def test_the_ledger_restamps_a_scope_left_empty_by_an_older_row(self):
        """A ledger row written before the scope column carried a value (every store that
        indexed with the first build) comes back into the one-scope law: a pass that knows the
        corpus's home fills the blanks in, so corpora() and list() never show a blank scope."""
        self.mem.docs.index(self.docs_dir, corpus="founding")
        with self.mem.lock:
            self.mem.conn.execute("update docs set scope='' where corpus='founding'")
            self.mem.conn.commit()
        time.sleep(0.02)
        (self.docs_dir / "fed51.txt").write_text(_federalish("sphere", 20), encoding="utf-8")
        r = self.mem.docs.index(self.docs_dir, corpus="founding")
        self.assertEqual(r["files"], 1)
        self.assertEqual({d["scope"] for d in self.mem.docs.list(corpus="founding")},
                         {"doc-founding"})

    def test_the_spine_offset_points_at_its_own_chunk_in_the_collapsed_file(self):
        """The offset is what expands a hit back into the passage - and what the routing eval
        scores against - so it has to be the chunk's real position in the whitespace-collapsed
        file. The old running sum of len(chunk)+1 drifted the moment a word was cut across two
        rows (the pieces join with no space) and at every packed paragraph boundary."""
        (self.docs_dir / "blob.txt").write_text("y" * 9000 + "\n\n" + _federalish("offset", 6),
                                                 encoding="utf-8")
        self.mem.docs.index(self.docs_dir, corpus="founding")
        rows = self._rows("doc-founding")
        self.assertGreater(len(rows), 4)
        by_file = {}
        for r in rows:
            by_file.setdefault(r[4]["file"], []).append(r)
        for name, group in by_file.items():
            body = " ".join(Docs._read(self.docs_dir / name).split())   # the reader the index uses
            for r in group:
                chunk, off = r[1], r[4]["offset"]
                self.assertEqual(body[off:off + len(chunk)], chunk,
                                 f"{name} chunk {r[4]['n']}: offset {off} misses its own text")

    def test_remove_retires_the_corpus_not_the_whole_scope(self):
        """Two corpora may share a scope (an explicit --scope); the old scope-wide delete would
        have taken the other corpus's rows with it."""
        self.mem.docs.index(self.docs_dir, corpus="founding", scope="shared")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "other.txt").write_text(_federalish("other", 2), encoding="utf-8")
            self.mem.docs.index(d, corpus="others", scope="shared")
            self.assertTrue(self.mem.docs.remove("founding"))
        left = self._rows("shared")
        self.assertTrue(left, "the neighbour corpus keeps its rows")
        self.assertEqual({x[4]["corpus"] for x in left}, {"others"})


class AttachingStore(unittest.TestCase):
    """The tools' lane (m8_docs against a RUNNING server): a minimal duck-type - attach()'d
    connection, no caches, the store's own _dt boundary - driving the same Docs pipeline.
    Reproduction of the 2026-10-31 first-run failure: the adapter returned epoch floats where
    the store converts to aware datetimes, and the row insert died on DatatypeMismatch."""

    def setUp(self):
        import sys
        sys.path.insert(0, str(ROOT / "tools"))
        import m8_docs
        self.tmp = tempfile.TemporaryDirectory()
        self.svc = MemoryService(self.tmp.name)          # creates the schema in the shared cluster
        self.conn = _connect(self.svc._pg_uri, dbname=self.svc._dbname)
        self.store = m8_docs._AttachingStore(self.conn, None)
        self.store.docs = Docs(self.store)

    def tearDown(self):
        self.conn.close()
        self.svc.close()
        self.tmp.cleanup()

    def test_the_attaching_lane_indexes_and_rereads(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "one.txt").write_text(_federalish("helvidius", 3), encoding="utf-8")
            r = self.store.docs.index(d, corpus="duck")
            self.assertEqual(r["files"], 1)
            self.assertGreater(r["chunks"], 0)
            rows = self.conn.execute(
                "select text, class, provenance from memories where scope=%s",
                ("doc-duck",)).fetchall()
            self.assertEqual(len(rows), r["chunks"])
            self.assertEqual(rows[0][1], "DOC/DUCK")
            self.assertIn("offset", rows[0][2])
            self.assertEqual([f["path"] for f in self.store.docs.list("duck")], ["one.txt"])


class DocsOverHttp(unittest.TestCase):
    """The op=docs wire: the server is the only place the folder is known, so every app
    inherits the index through it."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.docs_dir = Path(cls.tmp.name) / "kb"
        cls.docs_dir.mkdir()
        (cls.docs_dir / "a.txt").write_text(_federalish("helvidius", 4), encoding="utf-8")
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "the mock answer", max_context=131072), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.memory = MemoryService(cls.tmp.name)
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.svc.memory.close()
        cls.tmp.cleanup()

    def _post(self, req):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/memory", json.dumps(req), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode())

    def _get(self, qs):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("GET", "/memory?" + qs, headers={"Accept": "application/json"})
        return json.loads(conn.getresponse().read().decode())

    def test_get_docs_one_answers_the_corpora_tally(self):
        """Audit F3: the web page and every operator see WHAT the store can route over.
        stats.docs is a plain list of per-corpus tallies (own corpus: tests share the class)."""
        status, r = self._post({"op": "docs", "action": "index",
                                "folder": str(self.docs_dir), "corpus": "garrison"})
        self.assertEqual(status, 200)
        card = self._get("docs=1")
        self.assertEqual([c["corpus"] for c in card["stats"]["docs"]], ["garrison"])
        self.assertGreater(card["stats"]["docs"][0]["chunks"], 0)

    def test_index_then_list_round_trip(self):
        status, r = self._post({"op": "docs", "action": "index",
                                "folder": str(self.docs_dir), "corpus": "helvidius"})
        self.assertEqual(status, 200)
        self.assertTrue(r["ok"])
        self.assertEqual(r["docs"]["indexed"]["files"], 1)
        status, r = self._post({"op": "docs", "action": "list", "corpus": "helvidius"})
        self.assertEqual([d["path"] for d in r["docs"]["files"]], ["a.txt"])

    def test_a_missing_folder_is_a_400_that_says_what_to_do(self):
        status, r = self._post({"op": "docs", "action": "index", "corpus": "x"})
        self.assertEqual(status, 400)
        self.assertIn("folder", r["error"]["message"])

    def test_the_menu_names_docs(self):
        status, r = self._post({"op": "nonsense"})
        self.assertEqual(status, 400)
        self.assertIn("docs", r["error"]["message"])

    def test_the_wire_answers_under_result_as_well_as_its_own_key(self):
        """Audit 2026-11-07: op=docs replied {"ok":true,"docs":{...}} while tools/m4_reshelve.py
        reads out["result"]["docs"] - the clerk printed an empty ledger through the wire. Every op
        answers both ways now; the bare key stays for the callers written against it."""
        status, r = self._post({"op": "docs", "action": "list", "corpus": "resultshape"})
        self.assertEqual(status, 200)
        self.assertIn("docs", r, "the bare key the page reads")
        self.assertIn("result", r, "the wrapper the tools read")
        self.assertEqual(r["result"]["docs"], r["docs"], "one answer, two handles")

    def test_the_wire_can_force_a_re_chunk(self):
        """The wire reaches the same knob the CLI's --force does. Since Phase 6 the MODE is part of
        the stat key, so a mode sweep is no longer the silent no-op this test was written against —
        and --force is back to meaning "rebuild everything", which is the arm that stays."""
        self._post({"op": "docs", "action": "index", "folder": str(self.docs_dir),
                    "corpus": "forced", "mode": "paragraphs"})
        _st, quiet = self._post({"op": "docs", "action": "index", "folder": str(self.docs_dir),
                                 "corpus": "forced", "mode": "paragraphs"})
        self.assertEqual(quiet["docs"]["indexed"]["files"], 0, "the same rules: a stat sweep")
        _st, moved = self._post({"op": "docs", "action": "index", "folder": str(self.docs_dir),
                                 "corpus": "forced", "mode": "sections"})
        self.assertEqual(moved["docs"]["indexed"]["files"], 1,
                         "the rules changed on the wire, so the rows are old (Phase 6)")
        _st, forced = self._post({"op": "docs", "action": "index", "folder": str(self.docs_dir),
                                  "corpus": "forced", "mode": "sections", "force": True})
        self.assertEqual(forced["docs"]["indexed"]["files"], 1, "--force re-chunks on the wire")

    def test_wire_exts_as_a_string_is_not_split_into_characters(self):
        """Audit 2026-10-31: the handler wrapped exts in tuple(str(x) for x in ...), so a comma
        STRING became single characters and the store's own normalization never saw the value.
        (Named to sort last: the class shares one store, and the tally test above is exact.)"""
        (self.docs_dir / "sidecar.json").write_text('{"a": 1}', encoding="utf-8")
        status, r = self._post({"op": "docs", "action": "index", "folder": str(self.docs_dir),
                                "corpus": "wire", "exts": ".txt,.md", "cap": 9000})
        self.assertEqual(status, 200, r)
        self.assertEqual(r["docs"]["indexed"]["files"], 1, "the .json sidecar is not a text file")
        files = self._post({"op": "docs", "action": "list", "corpus": "wire"})[1]["docs"]["files"]
        self.assertEqual([d["path"] for d in files], ["a.txt"])


class SectionPaper(unittest.TestCase):
    """The section names a PAPER, in any book's typography (2026-11-03)."""

    def test_the_arabic_and_roman_forms_agree_on_the_number(self):
        from serve.docs import section_paper
        self.assertEqual(section_paper("FEDERALIST No. 10"), 10)
        self.assertEqual(section_paper("THE   FEDERALIST.    No.  X."), 10)
        self.assertEqual(section_paper("No. XIV."), 14)
        self.assertEqual(section_paper("No. 84"), 84)

    def test_the_print_line_with_trailing_spaces_still_counts(self):
        """The rule that cost a re-index: Hamilton's Works ends its heading lines with
        spaces, and `^...$` without trailing whitespace tagged 0 of 508 rows."""
        from serve.docs import pack_sections
        text = "THE   FEDERALIST.    No.  I. \n\nTo the people of the State of New York.\n"
        rows = pack_sections(text, cap=200)
        self.assertEqual([sec for _t, sec in rows], ["THE   FEDERALIST.    No.  I."], rows)

    def test_a_heading_that_names_no_number_is_still_a_section(self):
        from serve.docs import section_paper
        self.assertIsNone(section_paper("# The Federalist"))
        self.assertIsNone(section_paper("Book II"))
        self.assertIsNone(section_paper(""))

    def test_a_range_heading_names_its_first_paper(self):
        from serve.docs import section_paper
        self.assertEqual(section_paper("No. 22-23"), 22)

    def test_roman_numerals_past_the_basics_parse(self):
        from serve.docs import section_paper
        for txt, want in (("No. XLIV.", 44), ("No. LXXVIII.", 78), ("No. XC.", 90),
                          ("No. I.", 1)):
            with self.subTest(txt=txt):
                self.assertEqual(section_paper(txt), want)

    def test_a_junk_roman_string_is_no_paper(self):
        from serve.docs import section_paper
        self.assertIsNone(section_paper("No. ABCXYZ"))


class Sections(DocIndexStore):
    """The paper-aware chunker (2026-11-02): a row lives inside ONE section."""

    SECTIONS = ("FEDERALIST No. 10\n\nIt is a truth of faction that the sphere grows.\n\n"
                "More of the tenth paper, on the same subject continued.\n\n"
                "FEDERALIST No. 51\n\nConcentration in the department is the safeguard.\n\n"
                "Ambition must be made to counteract ambition, at length.\n")

    def test_a_row_is_tagged_with_the_section_it_sits_in(self):
        from serve.docs import pack_sections
        rows = pack_sections(self.SECTIONS, cap=200)
        self.assertTrue(rows)
        secs = [sec for _t, sec in rows]
        self.assertIn("FEDERALIST No. 10", secs)
        self.assertIn("FEDERALIST No. 51", secs)
        first10 = rows[secs.index("FEDERALIST No. 10")][0]
        self.assertTrue(first10.startswith("FEDERALIST No. 10"),
                        "the heading opens its section, so the row that finds a paper names it")

    def test_nothing_is_lost_between_the_heading_and_the_row(self):
        from serve.docs import pack_sections
        joined = norm_text(" ".join(t for t, _s in pack_sections(self.SECTIONS, cap=200)))
        self.assertEqual(joined, norm_text(self.SECTIONS))

    def test_a_file_with_no_headings_is_one_section_of_paragraphs(self):
        from serve.docs import pack_chunks, pack_sections
        rows = pack_sections("Alpha text.\n\nBeta text.\n\nGamma text.\n", cap=200)
        self.assertTrue(all(sec == "" for _t, sec in rows), rows)
        self.assertEqual([t for t, _s in rows], pack_chunks("Alpha text.\n\nBeta text.\n\n"
                                                            "Gamma text.\n", cap=200))

    def test_the_section_rides_in_the_provenance_of_every_row(self):
        (self.docs_dir / "papers.txt").write_text(self.SECTIONS, encoding="utf-8")
        r = self.mem.docs.index(self.docs_dir, corpus="founding", mode="sections", cap=200)
        self.assertGreater(r["chunks"], 0)
        rows = self._rows("doc-founding")
        got = {p[4].get("section") for p in rows if p[0] > 0}
        self.assertIn("FEDERALIST No. 10", got, got)
        self.assertTrue(all(p[4]["file"] for p in rows), "the spine stays whole")

    def test_the_mode_is_a_card_not_a_constant(self):
        """index(mode=...) is the knob the A/B sweeps, so the same folder must
        re-chunk under a different mode without losing the ledger."""
        r1 = self.mem.docs.index(self.docs_dir, corpus="founding", mode="paragraphs", cap=400)
        same = self.mem.docs.index(self.docs_dir, corpus="founding",
                                   mode="sections", cap=400)
        self.assertEqual((same["files"], same["unchanged"]), (3, 0),
                         "a mode change on an untouched folder re-cuts it: the rules are part of "
                         "the stat key since Phase 6, which is what the docstring always promised")
        r2 = self.mem.docs.index(self.docs_dir, corpus="founding", mode="sections", cap=400,
                                 force=True)
        self.assertEqual(r1["files"], r2["files"], "force re-chunks the same books")
        self.assertEqual(len(self._rows("doc-founding")), r2["chunks"], "replaced, not appended")
        self.assertTrue(any((p[4].get("section") or "") for p in self._rows("doc-founding")),
                        "the sections mode landed in the provenance")


class Cutters(DocIndexStore):
    """The doc shelf's cutters (2026-11-02): a drawer per book, one UPDATE."""

    def test_the_cutter_comes_from_the_stem_and_stays_unique(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        c = self.mem.docs.cutters("founding")
        # the fixture's stems are fed10 / fed51 / notes: the digits are stripped, so the
        # two fed files collide on FED and the second is filed under FED1
        self.assertEqual(c, {"fed10.txt": "FED", "fed51.txt": "FED1", "notes.md": "NOTES"}, c)

    def test_a_shared_stem_gets_a_number_and_never_a_duplicate(self):
        for n in range(4):
            (self.docs_dir / f"paper_{n}.txt").write_text(f"paper {n} text", encoding="utf-8")
        (self.docs_dir / "paperPAPER.txt").write_text("a stem that IS a collision code",
                                                      encoding="utf-8")
        self.mem.docs.index(self.docs_dir, corpus="founding")
        c = self.mem.docs.cutters("founding")
        self.assertEqual(len(set(c.values())), len(c), f"cutters collide: {c}")

    def test_set_class_files_one_book_without_touching_the_others(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        n = self.mem.docs.set_class("founding", "DOC/FOUNDING/HAMILT", path="fed51.txt")
        self.assertGreater(n, 0)
        shelves = {r[3] for r in self._rows("doc-founding")}
        self.assertIn("DOC/FOUNDING/HAMILT", shelves)
        self.assertIn("DOC/FOUNDING", shelves, "the other books stay put")

    def test_a_cuttered_corpus_still_answers_a_prefix_filter(self):
        from serve.memory import class_list
        self.mem.docs.index(self.docs_dir, corpus="founding")
        self.mem.docs.set_class("founding", "DOC/FOUNDING/MADISN", path="fed10.txt")
        hits = self.mem.search("faction sphere", scope="doc-founding", limit=5,
                               classes=class_list(["DOC/FOUNDING"]))
        self.assertTrue(hits, "DOC/FOUNDING must reach its cutters")
        deep = self.mem.search("faction sphere", scope="doc-founding", limit=5,
                               classes=class_list(["DOC/FOUNDING/MADISN"]))
        self.assertTrue(all(h["class"] == "DOC/FOUNDING/MADISN" for h in deep))

    def test_the_rows_survive_the_move_ids_offsets_and_vectors_and_all(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        before = {r[0]: (r[1], r[4]["offset"]) for r in self._rows("doc-founding")}
        self.mem.docs.set_class("founding", "DOC/FOUNDING/HAMILT", path="fed51.txt")
        after = {r[0]: (r[1], r[4]["offset"]) for r in self._rows("doc-founding")}
        self.assertEqual(set(before), set(after), "same ids, no re-chunk")
        self.assertEqual(before, after, "same text, same offsets")

    def test_an_empty_class_is_refused(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        with self.assertRaises(ValueError):
            self.mem.docs.set_class("founding", "")


class ReadingStage(DocIndexStore):
    """The reading stage (2026-11-02): a hit is a map entry; the file is the territory.

    Inherits the index suite's fixtures, so every read test runs over the same
    rows the index suite proves.
    """

    def _one_row(self, scope="doc-founding"):
        rows = self._rows(scope)
        self.mem.docs.index(self.docs_dir, corpus="founding")
        return self._rows(scope)[0]

    def test_index_records_the_root_it_walked(self):
        r = self.mem.docs.index(self.docs_dir, corpus="founding")
        self.assertEqual(r["root"], str(self.docs_dir))
        self.assertEqual(self.mem.docs.corpus_root("founding"), str(self.docs_dir))

    def test_an_unknown_corpus_records_no_root(self):
        self.assertEqual(self.mem.docs.corpus_root("nobody"), "")

    def test_a_row_read_out_of_the_file_is_the_row(self):
        """The spine law, run against the TERRITORY: the row's text is the file's
        text at the row's offset. 34,478 rows passed this in the store on
        2026-10-31; this is the same claim against the file, per row shape."""
        self.mem.docs.index(self.docs_dir, corpus="founding")
        for row in self._rows("doc-founding")[:6]:
            prov = row[4]
            out = self.mem.docs.read(prov["corpus"], prov["file"], prov["offset"],
                                     len(row[1]), expect=row[1])
            self.assertTrue(out["ok"], out)
            self.assertTrue(out["match"], f"{prov['file']}@{prov['offset']} drifted")
            self.assertEqual(out["text"][:len(row[1])], row[1])

    def test_a_window_widens_the_passage_beyond_the_row(self):
        self.mem.docs.index(self.docs_dir, corpus="founding", cap=200, mode="fixed")
        row = self._rows("doc-founding")[1]
        prov = row[4]
        tight = self.mem.docs.read(prov["corpus"], prov["file"], prov["offset"],
                                   len(row[1]))
        wide = self.mem.docs.read(prov["corpus"], prov["file"], prov["offset"],
                                  len(row[1]), before=80, after=80)
        self.assertGreater(wide["n"], tight["n"])
        self.assertTrue(tight["text"] in wide["text"], "the window moved, not widened")

    def test_the_cap_clips_at_a_word_and_says_so(self):
        self.mem.docs.index(self.docs_dir, corpus="founding", cap=200, mode="fixed")
        row = self._rows("doc-founding")[0]
        prov = row[4]
        out = self.mem.docs.read(prov["corpus"], prov["file"], prov["offset"],
                                 len(row[1]) * 4, cap=120)
        self.assertTrue(out["truncated"])
        self.assertLessEqual(out["chars"], 120)
        # a clip lands on a word boundary: the character the passage was cut BEFORE
        # is a space in the file, so no word is split in the reader's eye
        body, _ = self.mem.docs.reader("founding").body(prov["file"])
        self.assertEqual(body[out["offset"] + out["chars"]], " ")

    def test_expand_reads_a_search_hit_by_its_provenance(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        hits = self.mem.search("faction sphere", scope="doc-founding", limit=3)
        self.assertTrue(hits, "the lexical arm must answer for the reading stage")
        out = self.mem.docs.expand(hits[0])
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["file"], hits[0]["provenance"]["file"])

    def test_expand_accepts_a_hit_whose_provenance_is_json_text(self):
        out = self.mem.docs.expand({"provenance": json.dumps(
            {"corpus": "founding", "file": "fed10.txt", "offset": 0, "n_chars": 40}),
            "text": "It is a truth"})
        self.mem.docs.index(self.docs_dir, corpus="founding")
        out = self.mem.docs.expand({"provenance": json.dumps(
            {"corpus": "founding", "file": "fed10.txt", "offset": 0, "n_chars": 40}),
            "text": "It is a truth"})
        self.assertTrue(out["ok"], out)
        self.assertTrue(out["text"].startswith("It is a truth"))

    def test_a_fact_row_says_it_has_no_document(self):
        self.mem.remember("A fact with no provenance at all", scope="notes")
        hits = self.mem.search("provenance", scope="notes", limit=1)
        out = self.mem.docs.expand(hits[0])
        self.assertFalse(out["ok"])
        self.assertIn("no document provenance", out["error"])

    def test_a_missing_file_is_an_answer_not_an_exception(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        out = self.mem.docs.read("founding", "ghost.txt", 0, 10)
        self.assertFalse(out["ok"])
        self.assertIn("ghost.txt", out["error"])

    def test_a_store_indexed_before_the_root_column_can_be_stamped(self):
        """2026-11-02: the founding shelf's 34,478 good rows have no address.
        set_root is the one UPDATE that gives it back without re-chunking."""
        self.mem.docs.index(self.docs_dir, corpus="founding")
        with self.mem.conn.cursor() as cur:
            cur.execute("update docs set root='' where corpus='founding'")
            self.mem.conn.commit()
        self.assertEqual(self.mem.docs.corpus_root("founding"), "")
        self.mem.docs._readers.pop("founding", None)
        gone = self.mem.docs.expand({"provenance": {"corpus": "founding",
                                                     "file": "fed10.txt", "offset": 0},
                                      "text": "It is a truth"})
        self.assertFalse(gone["ok"])
        n = self.mem.docs.set_root("founding", self.docs_dir)
        self.assertEqual(n, 3, "the ledger's three files, and no re-chunking")
        self.mem.docs._readers.pop("founding", None)      # the reader caches the root
        back = self.mem.docs.expand({"provenance": {"corpus": "founding",
                                                     "file": "fed10.txt", "offset": 0,
                                                     "n_chars": 40},
                                      "text": "It is a truth"})
        self.assertTrue(back["ok"], back)

    def test_a_root_that_is_not_a_folder_is_refused(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        with self.assertRaises(ValueError):
            self.mem.docs.set_root("founding", Path(self.tmp.name) / "nowhere")

    def test_the_reader_caches_by_mtime_and_sees_a_new_version(self):
        self.mem.docs.index(self.docs_dir, corpus="founding")
        r = self.mem.docs.reader("founding")
        first, stamp = r.body("fed51.txt")
        again, _ = r.body("fed51.txt")
        self.assertIs(first, again, "an unchanged file should not be re-read")
        time.sleep(0.01)
        (self.docs_dir / "fed51.txt").write_text(_federalish("changed", 8),
                                                 encoding="utf-8")
        fresh, stamp2 = r.body("fed51.txt")
        self.assertNotEqual(stamp, stamp2)
        self.assertIn("changed", fresh)


class BlockCaps(unittest.TestCase):
    """The block shows a document row's HEAD; the tool arm shows the passage."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def _block(self, hits, cap):
        self.mem.block_doc_cap = cap
        text, shown = self.mem._render_block(hits, 40000, "doc-founding")
        return text, shown

    def _hits(self):
        return [{"scope": "doc-founding", "class": "DOC/FOUNDING", "score": 1.0,
                 "text": "word " * 600},
                {"scope": "default", "class": "TECH", "score": 0.9,
                 "text": "a fact row"}]

    def test_a_doc_row_is_head_truncated_and_marked(self):
        text, shown = self._block(self._hits(), 1200)
        line = next(l for l in text.splitlines() if "word word" in l)
        self.assertLess(len(line), 1300)
        self.assertTrue(line.endswith("…"), "a clipped passage should say so")
        self.assertEqual(len(shown), 2, "the cap shortens lines, it does not drop rows")

    def test_a_fact_row_is_shown_whole(self):
        text, _ = self._block(self._hits(), 1200)
        self.assertIn("a fact row", text)
        self.assertNotIn("a fact row …", text)

    def test_the_cap_can_be_turned_off(self):
        text, _ = self._block(self._hits(), 0)
        self.assertIn("word " * 600, text.replace("\n", " ").replace("word word", "word word"))

    def test_the_default_cap_is_the_reading_stages_budget(self):
        from serve.docs import EXPAND_CAP, PASSAGE_CAP
        self.assertEqual(self.mem.block_doc_cap, PASSAGE_CAP)
        self.assertGreater(EXPAND_CAP, PASSAGE_CAP)


class RerankArm(unittest.TestCase):
    """The LLM arm is a reordering, not a filter, and it is opt-in."""

    HITS = [{"text": "about factions in a sphere", "score": 0.30},
            {"text": "the confederacy under the articles", "score": 0.28},
            {"text": "the judiciary and the sword", "score": 0.27},
            {"text": "census and representation", "score": 0.20},
            {"text": "energy in the executive", "score": 0.10}]

    def test_the_stub_answer_reorders_the_head_and_keeps_the_tail(self):
        from serve.docs import rerank
        out = rerank("who holds the sword?", self.HITS, lambda _p: "3, 1, 2")
        self.assertEqual([h["text"] for h in out][:3],
                         [self.HITS[2]["text"], self.HITS[0]["text"],
                          self.HITS[1]["text"]])
        self.assertEqual([h["text"] for h in out][3:],
                         [h["text"] for h in self.HITS[3:]], "the tail keeps its order")
        self.assertEqual(out[0]["rerank"], 0)

    def test_prose_and_duplicates_parse(self):
        from serve.docs import _parse_order
        self.assertEqual(_parse_order("Best: 2, then 2 and 1.", 3), [1, 0, 2])
        self.assertEqual(_parse_order("no numbers here", 3), [0, 1, 2])
        self.assertEqual(_parse_order("3 1", 3), [2, 0, 1])

    def test_the_prompt_asks_for_numbers_only(self):
        from serve.docs import RERANK_PROMPT
        self.assertIn("Question: {q}", RERANK_PROMPT)
        self.assertIn("numbers only", RERANK_PROMPT)
        self.assertIn("1. about factions",
                      RERANK_PROMPT.format(q="x", body="1. about factions"))

    def test_no_ask_means_the_retrievals_order(self):
        tmp = tempfile.TemporaryDirectory()
        mem = MemoryService(tmp.name)
        try:
            self.assertEqual(mem.docs.rerank("q", self.HITS), self.HITS)
        finally:
            mem.close()
            tmp.cleanup()

    def test_one_candidate_cannot_be_reranked(self):
        from serve.docs import rerank
        out = rerank("q", self.HITS[:1], lambda _p: "1")
        self.assertEqual(out, self.HITS[:1])

    def test_the_arm_caps_what_the_model_reads(self):
        from serve.docs import rerank
        seen = {}

        def ask(prompt):
            seen["prompt"] = prompt
            return "1, 2"
        rerank("q", [{"text": "x " * 2000}, {"text": "y"}], ask, cap=100)
        self.assertLess(len(seen["prompt"]), 2000)



class AuditFixes(unittest.TestCase):
    """The 2026-11-03 RAG audit, docs side: each fix pinned by the failure it closes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)
        self.root = Path(self.tmp.name) / "kb"
        self.root.mkdir()
        (self.root / "book.txt").write_text(
            "First the title line.\n\nThe body paragraph with the sphere and faction words.\n",
            encoding="utf-8")

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_d2_a_path_cannot_walk_out_of_the_corpus_root(self):
        (self.root.parent / "outside.txt").write_text("THE OUTSIDE TEXT not in the corpus.",
                                                       encoding="utf-8")
        self.mem.docs.index(self.root, corpus="kb")
        r = self.mem.docs.read("kb", "../outside.txt", 0, 40)
        self.assertFalse(r["ok"], "a ../ path is contained, not opened")
        self.assertIn("outside.txt", r["error"])

    def test_d3_reconcile_fixes_the_ledger_after_a_fold(self):
        # a second file sharing the first's exact body: the shelf dedups to fewer rows than the
        # ledger's stamped per-file count; reconcile rewrites the count to the live truth.
        self.mem.docs.index(self.root, corpus="kb")
        (self.root / "twin.txt").write_text(
            "First the title line.\n\nThe body paragraph with the sphere and faction words.\n",
            encoding="utf-8")
        self.mem.docs.index(self.root, corpus="kb")
        led = sum(d["chunks"] for d in self.mem.docs.list("kb"))
        live = self.mem.conn.execute(
            "select count(*) from memories where invalid_at is null"
            " and provenance->>'corpus'='kb'").fetchone()[0]
        self.mem.conn.commit()
        self.mem.docs.reconcile("kb")
        led2 = sum(d["chunks"] for d in self.mem.docs.list("kb"))
        self.assertEqual(led2, live, "after reconcile the ledger count is the live shelf count")

    def test_d4_a_root_move_invalidates_the_cached_reader(self):
        self.mem.docs.index(self.root, corpus="kb")
        self.assertEqual(self.mem.docs.read("kb", "book.txt", 0, 5)["text"], "First")
        alt = Path(self.tmp.name) / "kb2"
        alt.mkdir()
        (alt / "book.txt").write_text("Second root, same name, different bytes.\n", encoding="utf-8")
        self.mem.docs.set_root("kb", alt)
        self.assertEqual(self.mem.docs.read("kb", "book.txt", 0, 6)["text"], "Second",
                         "the reader follows the moved root, not the cached one")

    def test_d5_a_long_prefix_stays_within_the_class_ceiling(self):
        from serve.memory import CLASS_MAX
        self.mem.docs.index(self.root, corpus="kb")
        pre = "DOC/" + "X" * (CLASS_MAX - 4)          # a prefix that fills the ceiling
        # the tool's --cut logic: reserve 1 slash + up to 6 code, trim the prefix to fit
        width = min(6, max(1, CLASS_MAX - 1 - len(pre)))
        pre = pre[:CLASS_MAX - 1 - width]
        code = next(iter(self.mem.docs.cutters("kb", width=width).values()))
        shelf = f"{pre}/{code}"
        self.assertLessEqual(len(shelf), CLASS_MAX, shelf)
        self.mem.docs.set_class("kb", shelf)          # must not raise
        self.assertEqual(self.mem.docs.list("kb")[0]["corpus"], "kb")


class AuditStore(unittest.TestCase):
    """The 2026-11-03 RAG audit, store side: F13 (tz offsets) and F15 (idle-in-transaction)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def test_f13_a_date_bound_honours_its_timezone(self):
        from serve.memory import time_bound
        utc = time_bound("2026-11-03T00:00:00")
        plus2 = time_bound("2026-11-03T00:00:00+02:00")
        self.assertEqual(utc - plus2, 7200, "the +02:00 bound is two hours earlier in UTC")
        self.assertEqual(time_bound("2026-11-03"), utc, "a bare date is still UTC midnight")

    def test_f15_stats_leaves_the_connection_idle_clean(self):
        self.mem.remember("a fact worth counting")
        self.mem.stats()
        # read the status IMMEDIATELY: stats() ends in version()/foreign_vectors()/meta reads
        # that open a transaction, and the fix commits it. Without the commit the status is intrans.
        self.assertIn(str(self.mem.conn.info.transaction_status),
                      ("TransactionStatus.idle", "0"),
                      "stats() must not leave a snapshot open on the shared connection")


    def test_f3_the_map_shows_fact_shelves_before_the_corpus(self):
        # 30k doc rows across book drawers must not bury the fact shelves in the top-24.
        for i in range(30):
            self.mem.remember(f"chunk {i} lorem ipsum dolor sit amet", scope="default",
                              klass=f"DOC/BOOK{i}", source="doc-index-2026-11-03")
        for shelf in ("POL", "TECH", "USR"):
            self.mem.remember(f"a {shelf} fact", scope="user", klass=shelf)
        m = self.mem.browse("default")
        names = [d["shelf"] for d in m["shelves"]][:24]
        self.assertTrue(names[:3] and all(not n.startswith("DOC/") for n in names[:3]),
                        f"fact shelves lead the map: {names[:4]}")
        self.assertIn("DOC/BOOK0", names, "the corpus still shows, after the facts")


class Audit2026_11_07(unittest.TestCase):
    """The 2026-11-07 audit's document-index fixes, one test each: each of these produced an
    ok:true answer that was the wrong bytes. Run: -k Audit2026_11_07"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryService(self.tmp.name)
        self.docs = self.mem.docs
        self.a = self.tmp.name + "-a"
        self.b = self.tmp.name + "-b"
        for d in (self.a, self.b):
            os.makedirs(d, exist_ok=True)

    def tearDown(self):
        self.mem.close()
        self.tmp.cleanup()

    def write(self, folder, name, text):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)

    def test_reindexing_from_a_moved_root_moves_the_reader(self):
        """index() wrote the new root into the ledger and left the cached DocReader on the old
        one: docs.read answered ok:true with the OLD folder's passage and match:false."""
        self.write(self.a, "book.txt", "AAAA the first folder's opening line about faction.\n")
        self.write(self.b, "book.txt", "BBBB the second folder's opening line about faction.\n")
        self.docs.index(self.a, corpus="kb", scope="doc-kb")
        self.assertEqual(self.docs.read("kb", "book.txt", 0, 4)["text"], "AAAA")
        self.docs.index(self.b, corpus="kb", scope="doc-kb")
        out = self.docs.read("kb", "book.txt", 0, 4)
        self.assertEqual(out["text"], "BBBB", "the reader follows the root index() just stamped")
        self.assertEqual(self.mem.conn.execute(
            "select root from docs where corpus='kb'").fetchone()[0], self.b)

    def test_an_even_length_latin1_file_stays_latin1(self):
        """utf-16 is not a fallback ladder slot: EVERY even-byte latin-1 file decodes as utf-16,
        so a whole book was indexed and embedded as CJK."""
        text = "Caf\u00e9 s\u00e9jour d\u00e9j\u00e0. The wine list opens at noon, said the waiter.\n"
        p = os.path.join(self.a, "cafe.txt")
        with open(p, "w", encoding="latin-1") as f:
            f.write(text)
        self.assertEqual(len(open(p, "rb").read()) % 2, 0, "the probe needs an even byte count")
        self.docs.index(self.a, corpus="kb2", scope="doc-kb2")
        rows = self.docs.list("kb2")
        got = self.docs.read("kb2", "cafe.txt", 0, 40)["text"]
        self.assertEqual(got, text[:40], f"latin-1 decoded as latin-1: {got!r}")

    def test_a_bom_does_not_swallow_the_first_heading(self):
        self.write(self.a, "fed.txt", "\ufeffFEDERALIST No. 10\n\nThe sphere of the republic extends.")
        self.docs.index(self.a, corpus="kb3", scope="doc-kb3", mode="sections")
        rows = self.docs.list("kb3")
        r0 = self.mem.conn.execute(
            "select text, provenance from memories order by id limit 1").fetchone()
        self.assertFalse(r0[0].startswith("\ufeff"), "the BOM is not part of row 0")
        self.assertEqual(r0[1]["section"], "FEDERALIST No. 10", "the first heading is a heading")

    def test_a_markdown_heading_is_one_line(self):
        """`#{1,6}\s+.*` let \s+ cross newlines: a bare `#` filed a section whose label was the
        next three body lines, and 5,661 rows of the sections index are markdown."""
        from serve.docs import pack_sections
        pairs = pack_sections("#\n\n\nBody text about faction and the sphere starts here.\n\nnext\n",
                              cap=4000)
        self.assertEqual([p[1] for p in pairs], [""], "a bare # opens no section")
        joined = norm_text(" ".join(p[0] for p in pairs))
        self.assertEqual(joined, norm_text("#\n\n\nBody text about faction and the sphere "
                                           "starts here.\n\nnext\n"), "every character survives")
        real = pack_sections("# The sphere\n\nA body about faction.\n", cap=4000)
        self.assertEqual(real[0][1], "# The sphere", "a real heading keeps its label, one line")

    def test_reconcile_zeroes_a_fully_folded_file(self):
        self.write(self.a, "one.txt", "One sentence about the extent of the sphere and faction.\n")
        self.write(self.b, "two.txt", "Two sentence about the extent of the sphere and faction.\n")
        os.makedirs(self.a, exist_ok=True)
        for f in os.listdir(self.b):
            shutil.copy(os.path.join(self.b, f), os.path.join(self.a, f))
        self.docs.index(self.a, corpus="kb4", scope="doc-kb4")
        self.assertEqual(len(self.docs.list("kb4")), 2)
        with self.mem.lock:
            self.mem.conn.execute(
                "update memories set invalid_at = now() where provenance->>'file' = 'two.txt'")
            self.mem.conn.commit()
        self.docs.reconcile("kb4")
        self.assertEqual([d["chunks"] for d in self.docs.list("kb4")].count(0), 1,
                         "a folded book's count follows the rows")

    def test_a_window_past_eof_is_clamped_both_ends(self):
        self.write(self.a, "tiny.txt", "Thirty characters, no more.\n")
        self.docs.index(self.a, corpus="kb5", scope="doc-kb5")
        out = self.docs.read("kb5", "tiny.txt", offset=10**9, n=100)
        self.assertGreaterEqual(out["n"], 0, "a negative window walks the reader backwards")
        self.assertLessEqual(out["offset"], out["total"])

    def test_a_row_knows_its_own_length_and_paper(self):
        """expand() derived the row's length from the hit's text, so a projected hit got a full
        EXPAND_CAP window; and the paper number was parsed AFTER the label was cut to 80 chars."""
        # A markdown heading long enough that its paper number sits PAST the 80-char label:
        # the label is cut, and section_paper must have been run on the whole heading.
        head = ("# A long title about the extent of the sphere and the multiplication of factions, "
                "written for the Federalist No. 90")
        body = head + "\n\n" + ("The sphere of the republic extends and faction multiplies. " * 30)
        self.write(self.a, "long.txt", body)
        self.docs.index(self.a, corpus="kb6", scope="doc-kb6", mode="sections")
        rows = self.mem.conn.execute(
            "select text, provenance from memories order by id").fetchall()
        self.assertTrue(all(r[1].get("n_chars") == len(r[0]) for r in rows),
                        "every row carries its own length")
        self.assertEqual(rows[0][1].get("paper"), 90,
                         f"the number past the label still routes: {rows[0][1].get('section')!r}")


if __name__ == "__main__":
    unittest.main()
