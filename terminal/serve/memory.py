"""serve/memory.py — the Memory Core: built-in, harness-independent recall (memory-core fork).

The server keeps a persistent memory of what it has been told through any client, and answers future
clients from it without the harness ever resending memory text: retrieval happens here, the recalled
block is merged into the head of the conversation's leading system turn (the Qwen template allows one
system message only, at index 0 - with no system sent, the block rides as one), and every completed
turn is journaled for curation. Design, measured constraints and the cartridge research track:
docs/MEMORY_CORE.md.

Off unless the engine config carries a "memory" block or the server runs with --memory DIR; with it
absent every code path stays byte-identical to upstream Strata. Storage is NATIVE PostgreSQL
(ADR-002, 2026-10-16 - the user's rebase decision): psycopg 3 against a cluster that starts with
the store (unix socket inside the data dir, so it never touches the network), tsvector + GIN full
text through a custom "strata_fts" config (default parser + english_stem + no stopword list + the
unicode61 apostrophe law via translate()), timestamptz, jsonb provenance, and float32 vectors as
bytea behind the same pinned-numpy exact-scan law. The recall MATH - RRF fusion, the blend
weights, dedup, exposure - is byte-for-byte the engine SQLite shipped with; only the storage is
new. Packaging is a per-OS wheel (embedded-postgres / pixeltable-pgserver) behind one get_server
call; see docs/adr/0002-postgres-native-rebase.md.

Block stickiness is deliberate, and so is its half-life. The block a conversation is SHOWN at the head
is computed once - keyed by scope and the conversation's first user message - and pinned in an LRU
cache, so the rendered prompt keeps its leading bytes stable while Strata's prompt checkpoints reuse
them, even as the store changes underneath. A new conversation or an evicted key picks up the store's
current version. Pinning alone, though, froze recall at the opening question: measured at Gate 1
(2026-10-11, docs/MEMORY_CORE.md "Phase 2") an 8-fact block pinned to the first user message answered
one question per conversation and missed the rest. So per-turn recall rides the TAIL instead: each
request re-searches with the conversation's NEWEST user message and merges what is new (facts the head
block does not already carry) into that message - a handful of bytes at the end of the prompt, where
the bytes change every turn anyway. Head stable, tail fresh: prefix reuse survives and recall follows
the conversation. One switch, "per_turn": false, restores the frozen-head behaviour.

Ideas of numerical memory behind this service are inspired by AKBASCORE MAM / NIRVANA
(https://github.com/ceceli33/titan-cognitive-core-v2, © 2026 Mustafa Akbaş); this implementation is
independent and keeps Strata's MIT license.
"""
from __future__ import annotations

import contextlib
import datetime
import functools
import hashlib
import itertools
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

from serve.codegraph import CodeGraph, default_graph   # the row↔code seam (2026-11-24, the merge)
from serve.decision import ABSTAIN_MARKER, per_session_cap, resolve_query  # arc-controller Phase 1.2-1.4
from serve import memory_gate   # the write-policy gate for memory_remember (everos-port 0.2)
from serve import memory_proposals   # the proposals quarantine table (everos-port 0.4)
from serve import memory_procedural   # the CASE/SKILL side table (everos-port 1.1)

import psycopg
from psycopg.types.json import Jsonb

SCOPE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}\Z")
SCOPE_MAX = 40                          # SCOPE_RE's own ceiling, named: the vector matrix keeps scope
                                        # in a fixed-width numpy column and a silent truncation there
                                        # hides a whole scope from the cosine arm (see _vec_matrix)
CLASS_MAX = 48                          # the same law for the call number: CLASS_RE has NO length
                                        # bound of its own, so without this a deep mark longer than
                                        # the matrix column truncates and stops answering its own
                                        # shelf query (2026-10-24 review; U24→U48 bought time, not law)
USER_SCOPE = "user"                     # the profile shared by every client and project
CAT_CLASS = "MEM/CAT"                   # the index cartridges (2026-10-24): the browse map's label
                                        # shelf - rows of "SHELF - words", maintained by
                                        # tools/m4_catalog.py, merged by MemoryService.browse()
DEFAULT_PROJECT = "default"             # requests that name no scope land in this project bucket
# RELATIONS (2026-10-29, the Mind survey's "knowing is relating"). A CLOSED set on purpose: every
# kind must have a writer that exists today, or it is a dead column - this fork already ships one
# lesson about that, the harvest's `lane` field, parsed by the extractor and never threaded into the
# candidate dict, so the taboo-lane clause it feeds has been dead since it shipped (fixed
# 2026-10-29: tools/curate_loop.py carries lane and state_key into the candidate and the provenance
# jsonb; the live store shows 1,330 fact / 158 state / 11 taboo rows, and the clause is live). `about` is the
# automatic one (two facts compared at write time, similar enough to matter, distinct enough to
# keep); `contradicts` is the tension a supersession cannot express, which is exactly the shape of
# rows 6585/6932 disagreeing with a cart's truth; `supports` is the receipt law turned into an edge -
# a fact that stands because another fact does. No `relates_to`: a catch-all becomes a dumping ground.
LINK_KINDS = ("about", "contradicts", "supports")
# ONE DEFINITION OF "A DOCUMENT ROW", spelled once (audit 2026-11-07). It was spelled two ways:
# the write guard asked for `scope not like 'doc%'` and the read path for `source not like
# 'doc-index%'`, and a corpus indexed into a scope whose name does not start with "doc" (legal -
# `m8_docs --scope corpus1`) answered to neither, so a fact whose text equals a chunk was folded
# INTO the chunk: the fact got no row, the shelf showed DOC/C1, and stats() called it a chunk.
# The source is the truth: Docs.index writes `doc-index-<date>` and nothing else does.
DOC_SOURCE_SQL = "source like 'doc-index%'"
DOC_FACT_SQL = "source not like 'doc-index%'"
# THE HARVEST'S OWN TAG (tools/curate_loop.py writes source="curation-<date>"). One definition, so
# "derived" means the same thing in the rank weight, the stats tile and any future clerk: a DERIVED row
# is one the engine extracted, not one a human stated. Mnemosyne's design has this as a trust tier
# (STATED / IMPORTED / EXTERNAL_WRITE / DERIVED) and ranks consolidation summaries at 0.25x "so they
# don't enter ranking at the same weight as the sources they paraphrase" - read in their core/beam.py
# 2026-11-08. We have the label and no weight for it: that is the gap this constant names.
DERIVED_SOURCE_SQL = "source like 'curation-%'"
LINKS_PER_ROW = 4                       # the tool result rides the model's context; a traversal has
LINK_TEXT_CHARS = 120                   # no floor, so the read is bounded like Mind's own read is
WORD_RE = re.compile(r"\w{2,}", re.UNICODE)
AGG_RE = re.compile(r"\b(how many|how much|all the|every|in total|altogether|list (all|my|the)"
                    r"|which .*(first|last|earliest|latest)|first .*(came|arrived|attended|bought)"
                    r"|count (the|my|all))\b", re.I)   # counting shapes: the tail shows more rows
MAX_QUERY_WORDS = 12                    # a MATCH over more words than these stops being a query and becomes noise
AGE_SCALE_DAYS = 90.0                   # recency half-life-ish: exp(-age_days / this) feeds the ranking blend
CONCEPT_FAN = int(os.environ.get("STRATA_CONCEPT_FAN", "12"))  # mediated neighbours per row: a
                                        # concept touching the whole store is a table of contents,
                                        # not a bridge. Swept by probe, not guessed: 0 is the
                                        # direct-edge behaviour of the release before the walk.
LINK_FAN = 8                          # typed-edge neighbours per seed: a hand wrote these, so
                                        # they vote FIRST inside a seed's neighbourhood, ahead of
                                        # the graph's inferred edges and the vectors' neighbours
RRF_K = 1.0                             # reciprocal-rank fusion constant, a module constant so a probe can
LEX_CAND_CAP = 4000                     # the lexical arm's candidate ceiling (item 18: a full cap is
                                        # reported as `truncated`, not hidden behind a full list)
_CITE_FILE_RE = re.compile(r"[\w][\w./@-]*\.(?:py|md|json|jsonl|sh|ts|tsx|js|cu|cpp|hpp|txt|ino)\b")
SHELF_BAR = 3               # rows a cutter needs to earn its drawer (the 2026-11-02 sorting: a
                            # cutter costs a drawer, a router entry and a map line, and it pays at
                            # three rows). One number, shared by the queue and m4_shelftidy.
# The file tokens a DEC row NAMES (item 14). Greedy about directories, strict about the extension:
# `serve/memory.py`, `terminal/spikes/…/PLAN-2026-11-24.md` and `BUILD.json` are what decisions
# cite; a bare word like `Plan` is not.
_REMOTE_RE = re.compile(r"^(?:https?://|\w[\w.-]*/\w[\w.-]*@)")
# A citation to a REPO AT A REF (`obsidianmd/obsidian-api@master/obsidian.d.ts`) is not a local
# address that can move: measured on this store, 4 of the 12 rows the first stale pass flagged are
# remote citations, and calling them stale would demote a true claim about someone else's tree.
                                        # sweep it (tools/lme_retrieval_ab.py --rrf-k). CHANGED from the
                                        # conventional 60 on 2026-10-14, measured on the venue copy (10,973
                                        # rows, 500 questions, deterministic - one run is one answer):
                                        # hybrid top1 0.504 -> 0.517, top3 0.823 -> 0.849 at k=10, and
                                        # row coverage at the width a venue-shaped block actually shows
                                        # (k=16) 0.932 -> 0.936. So the accuracy effect is ~+0.003, inside
                                        # the repeat band: this is a RANK-ORDER win (it matters to the
                                        # agentic memory_search tool, which returns a short list), not a
                                        # block-content one - at k=192 every constant scores identically.
                                        # Per type it is not free: multi-session +0.033 top1, user +0.016,
                                        # temporal +0.016, preference top3 +0.067, but single-session-
                                        # assistant -0.018, and it does NOT repair the knowledge-update
                                        # -0.139 the reranker costs there. k=1 was chosen over 5/10/20/120
                                        # because it is >= on every metric at every width; Graphiti and
                                        # Zep both ship rank_const=1 for the same fusion, which is what
                                        # prompted the sweep. Sharpening also keeps the property the reach
                                        # probe (tools/m4_reach.py) exists to defend - a lexical first
                                        # place still outscores a both-arms fifth place (1/2 > 1/6) - and
                                        # it widens the adjacent-rank steps the recency/confidence
                                        # tie-breakers must never cross (1/((1+r)(2+r)) > 1.1e-5 through
                                        # rank 300, versus rank ~240 at k=60).
STOP = frozenset(("a an and are as at be by can could did do does for from had has have he her his how i if in "
                  "is it its me my no not of on or our she so than that the their them then there these they this "
                  "to us we what when where which who whom whose why will with would you your").split())
                                      # words that never carry a fact's payload, whatever the corpus says: in a
                                      # five-row test store "the" has df 2 and looks RARE, but it is never a
                                      # subject - excluding them is what stops two different facts about one
                                      # subject (the flibber-gauge pair, measured) from deduping on grammar
CLASS_RE = re.compile(r"[A-Z][A-Z0-9]*(?:/[A-Z0-9]+)*(?:\.[A-Za-z0-9]+)*\Z")
                                      # the dotted tail may repeat, because that is how a real call
                                      # number carries a Cutter and a part: QA76.9.A23 (LCC's
                                      # "Algorithms"), MEM/CRG.3.431 (M3 cartridge banks). The old
                                      # single-optional-tail regex rejected both, including the form
                                      # this file's own docstring advertises.
                                      # a call number, PHASE 4.5: Library-of-Congress style shelf marks -
                                      # STR, MEM/CRG, MEM/CRG.3, MEM/CRG.3.431. The class axis answers
                                      # WHAT a fact is about; scope answers WHO may know it. The two are
                                      # orthogonal, and recall can filter by class prefix the way a
                                      # reader pulls a shelf, not a wing.


def class_name(value, *, quiet: bool = False) -> str:
    """A call number as stored: upper-cased, validated. Spaces are NOT stripped - "engine internals"
    must fail, not silently weld itself into ENGINEINTERNALS. quiet=True (request headers may carry
    anything) drops junk to '' instead of raising. Over-long marks fail the same way: CLASS_RE bounds
    the GRAMMAR and nothing else, and a name the matrix cannot hold (CLASS_MAX) would be stored whole
    and answered for only half - fail closed at the door instead."""
    v = str(value or "").strip().upper()
    if len(v) > CLASS_MAX:
        if quiet:
            return ""
        raise ValueError(f'class must be {CLASS_MAX} characters or fewer (got {len(v)})')
    if not v or CLASS_RE.fullmatch(v):
        return v
    if quiet:
        return ""
    raise ValueError('class must look like a call number: STR, MEM/CRG, MEM/CRG.3.431')


def class_list(classes):
    """Shelf addresses as a caller means them, and IDEMPOTENT (block_for hands the value straight to
    search, so a sentinel that lost its meaning on the second pass would silently widen again - the way
    the first version of this did, caught by test_request_state_class_header).
      None or [] of blanks -> None      no filter, byte-identical to the pre-class store
      a list, >=1 name survives -> the survivors (a half-valid header still filters, as it always has)
      [] (the sentinel) or a list where NONE survives -> [] "an address that names no shelf"
    The last case used to fall through as NO FILTER AT ALL, which is the wrong direction for a filter:
    measured on the live 2,796-row store on 2026-10-15, `classes=["TECH/strata-mam"]` - a name CLASS_RE
    rejects for its hyphen - came back with 96 hits, and all 96 of them were rows from OTHER shelves. A
    caller that asked for the narrowest address in the store was shown the whole store. Fail closed: a bad
    address holds nothing, and the request still works (no exception, no dropped turn), which is what the
    old test actually cared about."""
    if classes is None:
        return None
    items = list(classes)
    raw = [str(x).strip() for x in items if str(x).strip()]
    if not raw:
        return None if items else []      # a list of blanks is no filter; an EMPTY list is the sentinel
    ok = [c for c in (class_name(x, quiet=True) for x in raw) if c]
    return ok if ok else []


def shelf_sql(col: str, prefixes: list[str]) -> tuple[str, list[str]]:
    """A shelf subtree in SQL, spelled out instead of assumed. `col like 'X%'` is correct for LETTER
    segments (POL pulls POL/ARSA, by design) and wrong for DOTTED ones: once decimals are legal call
    numbers, the prefix QA76.9 also answers for QA76.95 and QA76.99 - three different captions in LCC,
    three different sets of facts. A child of X is X.Y or X/Y, never Xyz, so the boundary has to live in
    the predicate. Returns (fragment, params), ready to AND into a WHERE. Measured cost at 2,796 rows:
    none visible (the class column is indexed by nothing either way; the filter is a scan of a set the
    scope filter has already shrunk)."""
    ors, params = [], []
    for pre in prefixes:
        ors.append(f"({col} = %s or {col} like %s or {col} like %s)")
        params += [pre, pre + ".%", pre + "/%"]
    return "(" + " or ".join(ors) + ")", params


def shelf_covers(prefix: str, klass: str) -> bool:
    """ONE shelf over a row, spelled in Python: exact, or a child across a boundary (X.Y or X/Y). The
    law is shelf_sql's (SQL) and shelf_mask's (the numpy filter), spelled here for the one place that
    needs it as an EXPRESSION - the router's DEMOTE arm, which penalises by row instead of hiding by
    predicate - and the three must agree or an A/B between the arms measures the predicate, not the
    router. Bare `startswith` does not: it lets the
    pick QA76.9 cover QA76.95, three different LCC captions from one another, which is exactly what
    shelf_sql was written to refuse. The demote arm shipped with the bare form, and route_demote is
    live on this box (0.5), so this is not dead code. (Review 2026-10-24.)"""
    return klass == prefix or klass.startswith(prefix + ".") or klass.startswith(prefix + "/")


def shelf_mask(classes, col) -> "np.ndarray":
    """The same subtree law for the cosine arm's numpy filter - the two arms must answer for the same
    rows or an A/B between them measures the filter, not the ranker. numpy is imported lazily here, as it
    is everywhere in this file, so a store running with the embedder off never pays for it."""
    import numpy as np
    out = np.zeros(len(col), dtype=bool)
    for pre in classes:
        out |= (col == pre) | np.char.startswith(col, pre + ".") | np.char.startswith(col, pre + "/")
    return out


def shelf_key(classes) -> str:
    """The shelf part of a block-pin key. Valid lists hash exactly as they always did; the sentinel gets
    its own marker so a call that addressed a nonexistent shelf can never answer a genuinely unscoped
    question with an empty block."""
    ok = class_list(classes)
    if ok is None:
        return ""
    return ",".join(sorted(set(ok))) if ok else "-"


# THE QUERY->SHELF ROUTER (2026-10-17; law ported verbatim from the filed measurement -
# tools/m4_shelf_nav.vote + the router arm of tools/m4_shelfcall.py, docs/MEMORY_CORE.md
# "Shelf isolation" 2026-10-15). Routing as a RECALL lever is dead (m4_shelf_nav: an oracle shelf
# scored exactly the unfiltered baseline, and the two-stage router measured -0.031). It was reborn
# on the metric the same probe family named: CONTAMINATION. At the shipped 96/24k budget the bm25-vote
# router cut leak 2-5x (MEM 69.1 -> 14.2%, EVAL 41.4 -> 4.9%) with routed reach IDENTICAL to unscoped
# reach in every row. The deferral trigger has fired: the venue store is 10,973 rows, past the 10k
# floor at which RESEARCH.md parked this ("return only at 10k-100k rows").
#   The law, because both halves of the trade were measured: a RIGHT shelf pick gains ~nothing for
# recall and a WRONG one filters the gold out of the candidate pool ENTIRELY. So the router only ever
# speaks where nobody addressed anything (an explicit classes= wins, always), it votes only on shelves
# the CHEAP lexical pass actually landed on (no LLM - the "never add an LLM call without an
# unambiguous signal" rule RESEARCH.md took from Cognee), and it fails OPEN: a pick that finds nothing
# falls back to the unscoped search, which can only ADD what unscoped would have shown, never hide it.
ROUTE_W = [1.0, 0.85, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25] + [0.2] * 3  # rank weights, top 13
ROUTE_STAGE1 = 12      # cheap-pass hits the vote reads - the probe's number, kept for parity
ROUTE_TOP = 3          # shelves kept - the probe's number, kept for parity


def shelf_vote(hits: list[dict], top: int = ROUTE_TOP) -> list[str]:
    """The router's vote: rank-weighted over the shelves the cheap pass landed on, top ROUTE_TOP kept.
    A hit on a WILD (unclassified) row votes for NOTHING - inventing a "no shelf" shelf would let
    unclassified rows out-vote classified ones (m4_shelf_nav's law, and the dev store keeps ~20% wild).
    Ties break by shelf name ASC, exactly as the probe sorted, so the tools and the store pick the same
    shelves from the same votes."""
    tally: dict[str, float] = {}
    for pos, h in enumerate(hits[:len(ROUTE_W)]):
        klass = str(h.get("class") or "")
        if klass:
            tally[klass] = tally.get(klass, 0.0) + ROUTE_W[pos]
    return [s for s, _ in sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))[:top]]


def scope_name(value, fallback: str = DEFAULT_PROJECT) -> str:
    """A scope as stored: kept when it looks like a plain name, else the fallback. Never raises - a request
    header may carry anything."""
    v = (value or "").strip()
    return v if SCOPE_RE.fullmatch(v) else fallback


def muted(headers) -> bool:
    """One law, one verb (audit m1/m2, 2026-10-27): the mute header exactly as request_state
    declines on it - now readable by the routes too. They read "ctx is None" as "muted", which
    conflated muting with a tool-continuation that carries no user text: on that arm carts
    silently declined and the standing vanished mid-loop."""
    return (headers.get("X-Strata-Memory") or "").strip().lower() in ("off", "mute", "0")


def norm_text(text: str) -> str:
    """Casefolded, whitespace-collapsed: dedup identity and cache keys."""
    return " ".join("".join([c if c.isalnum() or c.isspace() else " " for c in str(text).casefold()]).split())


def text_of(content) -> str:
    """A message's text from either shape: a plain string, or OpenAI's list of content parts (images are
    skipped - retrieval is over text)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text") and isinstance(part.get("text"), str):
                out.append(part["text"])
        return "\n".join(out)
    return str(content)


def memory_dir(value: str, base: str | None = None) -> str:
    """The store directory as one absolute PHYSICAL path - symlinks collapsed, because one
    directory must have one identity (see the realpath law below); relative to the config's
    "cwd" when it has one, created private (mode 0700) when missing. ValueError for anything
    unusable."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('memory "dir" must be a directory path (a string)')
    if any(ord(c) < 32 for c in value):
        raise ValueError('memory "dir" must not contain control characters')
    # REALPATH, not abspath: a store's identity is its PHYSICAL directory. Measured the failure
    # the day it was found (2026-10-16, the cutover itself): the dev box's repo/Strata-data was a
    # symlink, the importer resolved it and landed 3,370 rows under one dbname, the server
    # booted with the unresolved path string and opened a FRESH EMPTY database in the SAME
    # cluster - two sha1 names, one directory, one store. realpath() collapses every spelling
    # of one path onto one identity: config, importer, attach() and the tools agree by law.
    # (The symlink era ended 2026-10-23 with the single-root law - strata_control/datafolder.py
    # names one folder and the configs spell it absolutely. The law outlives the hack.)
    path = os.path.realpath(os.path.join(base, value) if base and not os.path.isabs(value) else value)
    os.makedirs(path, mode=0o700, exist_ok=True)
    if not os.path.isdir(path):
        raise ValueError(f"memory dir {path} is not a directory")
    return path


def store_dbname(store_dir: str) -> str:
    """The database name a store dir owns inside its cluster - the same derivation MemoryService
    uses, exposed so tools and importers compute it identically. sha1, not the path text: PG names
    are 63 bytes and dirs are arbitrary."""
    return "m" + hashlib.sha1(memory_dir(store_dir).encode("utf-8")).hexdigest()[:16]


def clear_stale_postmaster(pgdata: str) -> str | None:
    """Remove a postmaster.pid that cannot belong to a live server of THIS cluster.

    WHY THIS EXISTS (measured 2026-10-30, on this box). embedded_postgres decides "a server is
    already running" from the PID ALONE: PostmasterInfo.is_running() asks psutil whether the PID
    exists, and the start-time comparison that would catch PID reuse is commented out in the
    installed wheel. A crash or a power reset leaves postmaster.pid behind, Linux reuses the
    recorded PID for an unrelated program on the next boot, and every start then becomes a no-op.
    The first connection dies with "connection ... failed: Connection refused", while the Postgres
    log contains NO start attempt at all - which is exactly what this box did after the reset:
    postmaster.pid named PID 8417 from the 21:45 server, the log's last line was a 10:05
    checkpoint, and startup failed at 10:16 with ECONNREFUSED.

    ONLY a live PID whose program is not postgres is removed. A dead PID is left to pg_ctl (it
    removes the file itself), and a live postmaster is NEVER touched. If psutil cannot read the
    process, nothing is removed: a wrong unlink here could take down a healthy server."""
    path = os.path.join(pgdata, "postmaster.pid")
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            pid = int(fh.readline().strip())
    except (OSError, ValueError):
        return None                                   # absent or malformed: not ours to guess
    try:
        import psutil
        proc = psutil.Process(pid)
        name = (proc.name() or "").lower()
        running = proc.is_running()
    except Exception:
        return None                                   # gone, or unreadable: leave it alone
    if not running or "postgres" in name:
        return None
    try:
        os.unlink(path)
    except OSError:
        return None
    return (f"cleared a stale postmaster.pid: PID {pid} is {name!r} this boot, not a postgres "
            f"(a reboot reused the PID of the server recorded before it); the recorded server did "
            f"not survive the last shutdown")


def prune_dead_handles(pgdata: str) -> str | None:
    """.handle_pids.json holds one PID per process attached to the cluster; the library stops the
    server when the LAST handle leaves. A crash (or the reset above) leaves dead PIDs behind, so
    the next clean exit sees a non-empty list and leaves Postgres running - an orphan that holds
    70+ GiB of the model's memory budget. Drop only PIDs that are not running; a live handle is
    never removed, even if its program looks unfamiliar (it may be a reused PID, and the cost of
    being wrong is a server stopped under another process)."""
    path = os.path.join(pgdata, ".handle_pids.json")
    try:
        with open(path, encoding="utf-8") as fh:
            pids = json.load(fh)
        if not isinstance(pids, list):
            return None
        pids = [int(p) for p in pids]
    except (OSError, ValueError, TypeError):
        return None
    try:
        import psutil
    except ImportError:
        return None
    live = []
    for pid in pids:
        try:
            if psutil.Process(pid).is_running():
                live.append(pid)
        except Exception:
            pass                                      # dead (or unreadable): not a handle any more
    if live == pids:
        return None
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(live, fh)
        os.replace(tmp, path)
    except OSError:
        return None
    return (f"dropped {len(pids) - len(live)} dead handle PID(s) from .handle_pids.json: the "
            f"server that wrote them did not stop cleanly, and a stale handle would keep Postgres "
            f"running after the next clean exit")


def attach(store_dir: str, **kw):
    """A psycopg connection to a store dir's database, ATTACHING to the cluster that lives inside
    it - the tools' native twin of the old sqlite3.connect(memory.db): one call, same habit. The
    attach law (measured, ADR-002 R0b): attaching starts nothing when a server already runs the
    cluster, and an attacher leaving does not stop it - so the curation sweep and the venue
    harnesses read a live store exactly as they always did. The returned connection is the CALLER's
    to close. kw passes through to psycopg.connect (autocommit=..., row_factory=...)."""
    try:
        import embedded_postgres as _ep
    except ImportError:
        import pixeltable_pgserver as _ep          # type: ignore  # the Windows wheel (ADR-002)
    srv = _ep.get_server(os.path.join(memory_dir(store_dir), "pgdata"),
                         cleanup_mode=None)     # 2026-11-22: the TOOLS do not own the cluster's life.
    # get_server's default is cleanup_mode='stop', and _cleanup runs at interpreter exit when the
    # exiting process is the LAST pid in pgdata/.handle_pids.json - a registry shared across
    # processes (embedded_postgres/postgres_server.py:203-241). The 2026-11-14 incident is that
    # mechanism: the 18:21 sweep outlived the 18:41 reboot and its 18:47 exit stopped Postgres
    # under the running server, whose handle went stale (_heals recovers a socket drop, not a dead
    # postmaster) - the /memory page answered "Failed to fetch" until the box was rebooted.
    # Measured cost on a fresh store, both arms (bench/p1/loop_pg_cleanup_mode.py): the next reader
    # pays 0.18 s after a 'stop' exit against 0.06 s with None, and the incident is the expensive
    # case of the same rule.
    return psycopg.connect(srv.get_uri(), dbname=store_dbname(store_dir), **kw)


def informative(q: str) -> bool:
    """True when a query names at least one word that could carry a fact. THE HONEST ZERO
    (2026-10-29, the Mind survey's EmptySearchQueryError ideal): "found: 0" from "the and of" and
    "found: 0" from "zczzqq" are DIFFERENT events - nothing-to-match versus nothing-matched - and
    the model should act differently on each (reword the first, believe the second, and never report
    either as a fact about the store). Mind raises a typed error; ours answers with a notice,
    because this tool is a mid-thought reach and a refusal would teach the model to stop looking.
    The word list is OURS, not Postgres' - the store's english_stem mapping drops a slightly
    different set - which is why this can only ever annotate a result and never gate one."""
    return any(w not in STOP for w in WORD_RE.findall((q or "").lower()))


def _stamp(dt) -> str | None:
    """One timestamp, minute precision, in the store's own zone: '2026-10-29 17:47'."""
    return dt.strftime("%Y-%m-%d %H:%M") if dt is not None else None


# The tool in the CHAT TEMPLATE's flat form ({name, description, parameters}) - what MCP's
# template_tools produce and what the renderer's `tool | tojson` line expects. The OpenAI route
# flattens the client's nested tools before this is appended, so flat is the only correct shape.
MEMORY_TOOL = {
    "name": "memory_search",
    "description": ("Search this machine's long-term memory store - facts the user stated, decisions "
                    "taken, and ingested documents, all kept on shelves by subject. Three ways to "
                    "browse with one tool: ask with WORDS (q searches); ask for the MAP (catalog:true "
                    "lists the shelves with row counts, newest dates and curated labels - read it first "
                    "when you do not know where to look); name a SHELF (class alone walks that drawer's "
                    "newest rows, no words needed; add offset to page a big drawer to the bottom). "
                    "Narrow any call with class (a shelf prefix like POL, "
                    "TECH, USR, or MEM/CRG) and/or since/until dates (YYYY-MM-DD) for when-said "
                    "questions. Use it whenever the memory block in context is not enough, or you are "
                    "unsure a fact is really there - and call it again with other words or another shelf "
                    "before you give up: one look is not a search. Returned facts carry 'when' (when it "
                    "was SAID, to the minute; 'filed' rides along when the store wrote it down more than "
                    "an hour later), 'confidence' and 'hits' (times served); q-rows carry 'rel' - the "
                    "search's own belief that a row answers you (~1 top pick, ~0.1 a polite maybe; judge "
                    "what you fetched by it). A person's protection says 'pinned', a recorded reason "
                    "says 'why', and 'links' names rows it relates to (about / contradicts / supports, "
                    "direct only - it never traverses). 'found: 0' is an honest zero, and a 'notice' says "
                    "when that zero was the query's fault, not the store's - if it finds nothing after "
                    "two tries, say so plainly. Call with no arguments to get the menu back."),
    "parameters": {
        "type": "object",
        "properties": {
            "q": {"type": "string", "description": "the words to recall (a question or key phrase); "
                                                   "optional when catalog or class carries the call"},
            "catalog": {"type": "boolean", "description": "true = the shelf map instead of a search: "
                                                          "branch names, row counts, newest dates, "
                                                          "curated MEM/CAT labels; class then chooses "
                                                          "the branch to open"},
            "class": {"type": "string", "description": "optional comma-separated shelf prefixes: "
                                                       "narrows a search or a map, or - with no q - "
                                                       "walks that drawer newest-first"},
            "since": {"type": "string", "description": "optional lower date bound: YYYY-MM-DD or epoch seconds"},
            "until": {"type": "string", "description": "optional upper date bound: YYYY-MM-DD or epoch seconds"},
            "kind": {"type": "string", "enum": ["skill", "case", "procedural"],
                     "description": "optional procedural lane (everos-port 1.4): skill = reusable "
                                    "procedures only, case = worked cases only, procedural = both; "
                                    "absent = the ordinary mixed search"},
            "limit": {"type": "integer", "description": "max facts to return, 1-20 (default 8)"},
            "offset": {"type": "integer", "description": "the walk's cursor: rows (or shelves, with"
                                                         " catalog) to skip - page 2 of a drawer is"
                                                         " the same call at limit 20 offset 20",},
            "cites": {"type": "array", "items": {"type": "integer"},
                      "description": "the row ids this answer leans on: the store checks each was"
                                     " actually shown in this conversation, returns a version-pinned"
                                     " cite (fact:<id>:<sha8>) and says when the row has been"
                                     " superseded. Ask with words for content; ask with cites to"
                                     " prove what you cited"},
            "page": {"type": "string", "description": "a standing answer by name - the store's own"
                                                       " write-up of a question it is asked a lot"
                                                       " (\"live state\", \"the boot stack\"). Pass"
                                                       " it with nothing else to read that page, or"
                                                       " with page:true to list what exists"},
            "code": {"type": "string", "description": "the join to the code graph: a file path"
                                                       " answers \"what did we decide about this"
                                                       " file?\" with the rows that name it plus the"
                                                       " graph's nodes for it (graphify-out/"
                                                       " graph.json). Ask with words for content;"
                                                       " ask with code for a file"},
        },
        "required": [],
}
}

# The explicit WRITE tool (everos-port Phase 0.2, 2026-12-16): the model may remember a durable
# fact the user stated - standing preference/rule, dated decision, or reusable procedure - so the
# store gets an exact stated row at the moment it matters instead of only a sweep-derived guess.
# Ported idea: EverOS's typed memory write with explicit provenance and the do-not-record law
# (https://github.com/EverMind-AI/EverOS, Apache-2.0, @ 6ddd190). Server-side validation, never
# the model's promise: allowlisted class, task-state reject, sensitive needs a verbatim user quote
# (serve/memory_gate.py); source="stated", confidence=0.9, provenance {tool, why, evidence, quote}.
MEMORY_REMEMBER_TOOL = {
    "name": "memory_remember",
    "description": ("Store ONE durable fact the user explicitly asks you to remember, or states as a "
                    "standing preference, rule, dated decision, correction, or reusable procedure. "
                    "Do NOT call this for task progress, plans, TODOs, session state, tool output, "
                    "file paths, code details, or anything that would be stale in 90 days - the "
                    "journal already keeps the conversation and the curation sweep proposes from it. "
                    "When unsure, do not write. 'class' must be one of: "
                    + ", ".join(memory_gate.REMEMBER_CLASSES) + " (USR about the user, USR/PREF a "
                    "preference, DEC a decision, POL politics, SKILL a reusable procedure, CASE a "
                    "worked case). Sensitive subjects (politics, religion, health, finance, family) "
                    "require 'quote': words copied verbatim from the user's own message - without it "
                    "the write is refused. One call = one fact, text <= "
                    + str(memory_gate.REMEMBER_MAX_CHARS) + " characters. For class CASE you may "
                    "instead pass task_intent + outcome (+ approach, key_insight); for SKILL pass "
                    "name + trigger + steps - the structured fields build the row server-side. "
                    "'verification': {kind: test|command_exit_0|user_confirmed, ref: what proves "
                    "the outcome} marks a case verified; without valid evidence it never verifies."),
    "parameters": {
        "type": "object",
        "properties": {
            "text": {"type": "string",
                     "description": "the fact as one self-contained sentence (<= "
                                    + str(memory_gate.REMEMBER_MAX_CHARS) + " chars)"},
            "class": {"type": "string", "enum": list(memory_gate.REMEMBER_CLASSES),
                      "description": "shelf: USR, USR/PREF, DEC, POL, SKILL, or CASE"},
            "scope": {"type": "string",
                      "description": "optional: 'user' for a standing profile fact, or leave out "
                                     "for this conversation's project scope"},
            "why": {"type": "string",
                    "description": "optional one clause: why keep it / what it was decided against"},
            "evidence": {"type": "array", "items": {"type": "integer"},
                         "description": "optional: turn ids that back the fact"},
            "quote": {"type": "string",
                      "description": "verbatim words from the user's message; required for "
                                     "sensitive subjects"},
            "task_intent": {"type": "string", "description": "CASE only: what was attempted"},
            "outcome": {"type": "string", "description": "CASE only: what actually happened"},
            "approach": {"type": "string", "description": "CASE only: how it was done"},
            "key_insight": {"type": "string", "description": "CASE/SKILL: the reusable lesson"},
            "name": {"type": "string", "description": "SKILL only: procedure name (slug)"},
            "description": {"type": "string", "description": "SKILL only: one-line summary"},
            "trigger": {"type": "string", "description": "SKILL only: WHEN to use it"},
            "steps": {"type": "array", "items": {"type": "string"},
                      "description": "SKILL only: the procedure steps, in order"},
            "verification": {"type": "object",
                             "description": "{kind: test|command_exit_0|user_confirmed, "
                                            "ref: the passing run / exit-0 command / user turn}"},
            "quality": {"type": "number", "description": "optional 0-1 confidence in the case/skill"},
        },
        "required": ["class"],
    },
}


def _payload_text(mem: "MemoryService", out: dict) -> str:
    """The tool result's bytes (2026-11-24, item 2c). Measured on this store, one `memory_search`
    at limit 20 costs ~7,100 chars and only 46% of it is fact text: 41% is JSON framing — a row
    carries 213 characters of keys and braces around a 71-character fact. The envelope is not a
    budget question, it is a RENDERING one, and the compact arm spends one line per row:

        [3] OPS/STATE rel .98 said 2026-11-23 · the standing cart grew to 4.63 GB

    Same fields the JSON carries (id, class, rel, when, and the text), the drawer address the
    model walks with, and the `found:` header the block's honesty rule asks for. `why`/`links`
    ride as trailing clauses on the row they belong to. Default "json" is byte-identical.
    """
    if mem.payload_style != "compact" or "facts" not in out:
        return json.dumps(out, ensure_ascii=False)
    rows = out["facts"]
    head = f"found: {out.get('found', len(rows))}"
    if out.get("gap"):
        head += f" · gap: {out['gap']}"
    if out.get("notice"):
        head += f" · {out['notice']}"
    lines = [head]
    for i, f in enumerate(rows, start=1):
        # THE ID RIDES: it is the handle for op=docs read/expand and for a follow-up ask that names
        # the row, and the JSON arm carries it on every line, so dropping it to buy bytes would
        # trade the envelope for the store's own addressing.
        bits = [f"[{i}] id {f.get('id')}", f.get("class") or "WILD"]
        if f.get("rel") is not None:
            bits.append(f"rel {float(f['rel']):.2f}")
        if f.get("when"):
            bits.append(f"said {f['when'][:10]}")
        if f.get("pinned"):
            bits.append("pinned")
        if f.get("kind"):
            bits.append(f["kind"] + (" verified" if f.get("verified") else ""))
        if f.get("why"):
            bits.append(f"why: {f['why']}")
        if f.get("links"):
            bits.append("links " + ", ".join(f"{l['kind']}→{l['id']}" for l in f["links"]))
        bits.append(f.get("text") or "")
        lines.append(" · ".join(bits))
    return "\n".join(lines)


def _tool_done(t0: float, ok: bool, text: str, truncated: bool = False) -> dict:
    # `truncated` (item 18, 2026-11-24): the ceiling bound what the arms got to vote on. It used to
    # be a constant False, so a full list and a window on 6,419 matching rows looked identical to
    # the reader. Only the search arm can know, so only it passes it.
    return {"ok": ok, "text": text, "chars": len(text), "truncated": truncated,
            "ms": int((time.perf_counter() - t0) * 1000)}


MEMORY_OFF_NOTICE = (
    "[strata memory] The recall block is OFF for this request: the memory store is invisible to "
    "you except through the memory_search tool, and it holds facts this conversation has never "
    "seen. RULE: before answering \"I don't know\" about anything the user might have said - or "
    "you might have been told - call memory_search at least once: ask with words (q), or call "
    "catalog:true to read the map of shelves.")


# REQUEST vocabulary: the words a QUESTION carries that a FACT rarely does. A preference row says
# "Premiere Pro"; the question that should find it says "can you recommend some resources". STOP is
# the grammar's small words; this is the speech-act's - verbs of asking and the adjectives of
# asking-broadly. Measured on the venue's gold rows (2026-11-08): single-session-preference questions
# cover 0.29 of their content words against the row that answers them, and the gap line fires on
# 7/7 of them, naming "recommend resources" and "suggest accessories current" - the ask, not the
# subject. Every other type sits at 0.68-0.76 coverage, so this list is the difference between a
# gap that means "the store lacks this entity" and one that means "you phrased this as a request".
REQUEST = frozenset(" ".join((
    "advice ideas options suggest suggested suggests recommend recommended recommends",
    "describe described explain explained share shared tell told show shown list listed",
    "some any all current recent interesting helpful useful good great nice best top",
    "complement complements suit suits fit fits find get want wanted need needed looking",
    "would could should please thanks resources resource",
)).split())


def content_words(query: str, cap: int = 12) -> list[str]:
    """The query's CONTENT words, once, in order: >= 4 characters, not STOP, not a REQUEST word,
    deduplicated, capped. ONE vocabulary for three surfaces - the block header's `missing=`, the
    tool payload's `gap`/`coverage`, and the ranking's cover term - so "what the query asked for"
    means the same thing in all three, and a gap that fires means the same thing to the model each
    time it reads one."""
    return list(dict.fromkeys(w for w in WORD_RE.findall((query or "").lower())
                              if len(w) >= 4 and w not in STOP and w not in REQUEST))[:cap]


def term_cover(text: str, words: list[str]) -> float:
    """Fraction of `words` this row's text uses - 4-character prefix, the plurals rule from
    coverage_gap. 1.0 means the row carries everything the question named."""
    if not words:
        return 1.0
    t = (text or "").lower()
    return sum(1 for w in words if w[:4] in t) / len(words)


def coverage_gap(query: str, texts, limit: int = 3) -> str:
    """The query's own CONTENT terms that none of these rows uses - the abstention lever, in one
    place so the block header and the tool payload cannot drift (2026-11-08, the Grok-judged packet:
    items 6 and 10 are two-entity questions where the store holds one, and the model invented the
    other - "the fence fix came before the cow purchase", with no cow row anywhere).

    A term counts as covered by a 4-character prefix: the cheapest thing that survives the stemmer's
    plurals ("cow"/"cows", "workshop"/"workshops") without shipping a stemmer in Python. STOP is the
    same list `_dedupe` uses - the line is for content terms, and a first cut that did not filter
    listed "which came first" and cut "cows" at the cap. Terms are capped at `limit` of 20 chars
    each, so the line costs a bounded few bytes; "" means the list covers every content term, which
    is today's payload exactly.
    """
    if not query or limit <= 0:
        return ""
    body = " ".join(t.lower() for t in texts)
    words = [w for w in dict.fromkeys(WORD_RE.findall(query.lower()))
             if len(w) >= 4 and w not in STOP]
    return " ".join(w[:20] for w in [w for w in words if w[:4] not in body][:limit])


def glossary_map(labels: list[str]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """(shelf -> words, word -> shelves) from the MEM/CAT label rows, whose stored contract is
    "SHELF - words" - the same shape browse() parses for the map's curated lines.

    Ported in SHAPE from NVIDIA Auto Ontology's Glossary section
    (auto_ontology/retrieval/entity_coverage/prompts.py::format_glossary_section, Apache 2.0, read
    2026-11-08): a human-curated name -> definition list the agent resolves at QUERY time, so a
    shortcut in the question becomes the vocabulary the store is filed under. Their rule that
    "Resolving rewrites an existing entry; it never adds an extra one" is exactly why this votes on
    the shelf a label already names rather than inventing a concept layer.

    Words are the label's own text after the dash, comma-split, lowercased; a word is matched by
    its 4-character prefix, the plurals rule coverage_gap already uses.
    """
    by_shelf: dict[str, list[str]] = {}
    by_word: dict[str, list[str]] = {}
    for text in labels:
        head, sep, tail = str(text).partition(" - ")
        if not sep:
            continue
        shelf = head.strip()
        if not shelf:
            continue
        words = [w.strip().lower() for w in tail.replace(";", ",").split(",") if len(w.strip()) >= 4]
        if not words:
            continue
        by_shelf[shelf] = sorted(set(by_shelf.get(shelf, [])) | set(words))
        for w in by_shelf[shelf]:
            into = by_word.setdefault(w, [])
            if shelf not in into:
                into.append(shelf)
    return by_shelf, by_word


def coverage_of(query: str, texts, limit: int = 3) -> tuple[str, float]:
    """(gap terms, coverage) - the tool payload and the block header's pair. Coverage is the share of
    the query's content words these rows actually use; the gap is the list of the ones they do not.
    Auto Ontology's `check_answerable` answers with exactly this number ("coverage 0.5; no term
    covers 'ad spend'"), and a number is what a model abstains on: a term list it must sum itself."""
    words = content_words(query)
    if not words:
        return "", 1.0
    body = " ".join(t.lower() for t in texts)
    gap = [w for w in words if w[:4] not in body]
    return " ".join(w[:20] for w in gap[:limit]), round(1.0 - len(gap) / len(words), 2)


def _tool_result_impl(mem: "MemoryService", arguments, scope: str = "default",
                      classes: list[str] | None = None, semantic: bool = True) -> dict:
    # `semantic` (2026-11-22): the request's embedder arm, threaded from request_state so a model's
    # memory_search reads the SAME arm as the block that rode the turn. X-Strata-Memory-Embedder was
    # honoured by the block and by both HTTP search doors and ignored here, so an arm-C A/B muted
    # one arm of a request and not the other.
    """Run one memory_search call from the model (C, agentic recall 2026-10-12; the browse verbs
    2026-10-24 per the Browse Day pre-registration). Returns the same dict shape the MCP tool loop
    produces (ok/text/chars/truncated/ms) so run_with_mcp treats both executors alike. One tool,
    three verbs: q SEARCHES (bm25 + cosine blend, as always - facts now carry 'when'); catalog:true
    returns the card MAP of the browsable store (drilling under class when named); class alone WALKS
    that drawer newest-first with no words. The search is scoped like the request that enabled the
    tool: same project plus the user scope. The shelf filter differs on purpose: a call that names
    classes browses to those shelves even when the conversation's header filter rides different ones
    - the header decides what every turn carries passively, the tool is the model reaching for
    another shelf on purpose, which is exactly the browsing this feature exists to give it. A call
    naming no classes inherits the conversation's filter, so a filtered conversation never silently
    widens. A call naming no verb at all is refused with the menu - fail closed, like reason_mode."""
    t0 = time.perf_counter()
    args = dict(arguments or {})
    q = str(args.get("q") or "").strip()
    cat = args.get("catalog")
    catalog = cat is True or (isinstance(cat, str) and cat.strip().lower() in ("1", "true", "on", "yes"))
    named = [x.strip() for x in str(args.get("class") or "").split(",") if x.strip()]
    kind = str(args.get("kind") or "").strip().lower() or None
    if kind is not None and kind not in ("skill", "case", "procedural"):
        return _tool_done(t0, False, json.dumps(
            {"error": "kind must be one of: skill, case, procedural"}, ensure_ascii=False))
    code = args.get("code")
    if code:
        # THE SIXTH VERB (the merge, 2026-11-24): a file path answers "what did we decide about
        # this file?" — the rows that name it, and the repo graph's nodes for it. The store and the
        # code graph have never shared an address space; this is the seam.
        out = mem.code_ref(path=str(code), scope=scope)
        mem.note_tool("code", not out.get("rows") and not out.get("nodes"))
        return _tool_done(t0, True, json.dumps(out, ensure_ascii=False))
    pg = args.get("page")
    if pg is not None:
        # THE FIFTH VERB (item 6, 2026-11-24): a standing answer, read as one row. `page: true`
        # (or "") is the index; a name is the page. The answer is a VIEW over rows, so it costs no
        # ranking and no generation on the read path.
        out = mem.page(name=(str(pg) if str(pg).strip() and str(pg).lower() not in ("true", "1")
                             else None), scope=scope)
        mem.note_tool("pages", not (out.get("pages") or out.get("page")))
        return _tool_done(t0, True, json.dumps(out, ensure_ascii=False))
    cites = args.get("cites")
    if cites:
        # THE FOURTH VERB (2026-11-24, items 12 + 17): the model names what it leaned on and the
        # store grades it. It is checked against THIS conversation's ledger, not the model's
        # memory of the prompt, which is the whole point — a citation is a claim about the store.
        try:
            ids = [int(x) for x in (cites if isinstance(cites, (list, tuple)) else [cites])]
        except (TypeError, ValueError) as e:
            return _tool_done(t0, False, json.dumps({"error": f"cites: row ids, not {e}"}))
        out = mem.check_cites(ids, scope=scope)
        mem.note_tool("cites", not out["cites"])
        return _tool_done(t0, True, json.dumps(out, ensure_ascii=False))
    try:
        limit = max(1, min(20, int(args.get("limit") or 8)))
        # An explicit class argument that names no shelf returns nothing, not the whole store (see
        # class_list); no argument at all still means the server's default classes, byte-identical.
        cls = class_list(named) if named else classes
        since, until = time_bound(args.get("since")), time_bound(args.get("until"))
        off = max(0, int(args.get("offset") or 0))   # the walk's cursor (2026-11-08)
    except (TypeError, ValueError) as e:
        return _tool_done(t0, False, json.dumps({"error": f"bad argument: {e}"}))
    if catalog:
        out = mem.browse(scope, prefixes=cls, limit=limit, since=since, until=until, offset=off)
        out["mode"] = "map"
        mem.note_tool("maps", not out["shelves"])
        return _tool_done(t0, True, json.dumps(out, ensure_ascii=False))
    if not q:
        if cls is None:
            return _tool_done(t0, False, '{"error": "give words (q), a shelf (class), or '
                                          'catalog:true - this store has a map, drawers, and a '
                                          'search; or call with nothing to get this menu"}')
        out = mem.browse(scope, prefixes=cls, limit=limit, since=since, until=until, offset=off)
        out["mode"] = "walk"
        mem.note_tool("walks", not out["rows"])
        return _tool_done(t0, True, json.dumps(out, ensure_ascii=False))
    stats: dict = {}
    hits = mem.search(q, scope=scope, limit=limit, classes=cls, since=since, until=until,
                      semantic=semantic, stats=stats, kind=kind)
    said: dict[int, object] = {}
    filed: dict[int, object] = {}
    pinned: dict[int, bool] = {}
    why: dict[int, str] = {}
    links: dict[int, list] = {}
    if hits:      # the date a fact was said - temporal browsing reads dated cards (2026-10-24);
        # one indexed PK pass, kept out of search() so every block byte stays exactly what it was.
        # _rollback_on_error because this is raw SQL on the SHARED connection outside MemoryService:
        # a read that raises here without a rollback leaves the transaction aborted, and the NEXT
        # caller eats the failure too (the 2026-10-23 lesson, found in this block by review).
        #
        # THE FIELD'S UNITS (2026-10-29 - the owner asked "do we stamp exact time as well?" and the
        # answer was worse than yes-or-no). The description promised "'when' (the date SAID)" and
        # this pass delivered the row's own created_at, which is the moment the HARVEST WROTE it.
        # Measured on this box's prod store over the 1,249 active rows that carry a turn_id: the gap
        # between said and written is a MEDIAN 6.92 h and a MAXIMUM 186.7 h (7.8 days), and never
        # negative. So the field was a saying-time wearing a writing-time's face - at date
        # precision, in a store where 1,597 of 1,598 active rows SHARE their day, which is to say
        # the dropped clock cost nothing and the wrong units cost the truth. turns.created_at is the
        # exchange (that is what "said" means); memories.created_at is the notation. Both ship now,
        # to the minute, and the second is printed only when it sits more than an hour from the
        # first - so an ordinary row pays no extra bytes for a fact it already knew.
        ids = [h["id"] for h in hits]
        with mem.lock, _rollback_on_error(mem.conn):
            got = mem.conn.execute(
                "select r.id, coalesce(t.created_at, r.created_at), r.created_at,"
                " r.pinned, r.provenance ->> 'why', r.provenance ->> 'proof',"
                " r.provenance -> 'scar'"
                " from (select id, created_at, pinned, provenance,"
                "              case when provenance ->> 'turn_id' ~ '^[0-9]+$'"
                "                   then (provenance ->> 'turn_id')::bigint end as tid"
                "       from memories where id = any(%s)) r"
                " left join turns t on t.id = r.tid", (ids,)).fetchall()
            mem.conn.commit()
        said = {r[0]: r[1] for r in got}
        filed = {r[0]: r[2] for r in got}
        pinned = {r[0]: bool(r[3]) for r in got}
        why = {r[0]: r[4] for r in got}
        proof = {r[0]: (int(r[5]) if r[5] and str(r[5]).isdigit() else None) for r in got}
        scar = {r[0]: (r[6] or []) for r in got}      # the last states, newest first (item 5)
        links = mem.links_of(ids, scopes=[USER_SCOPE, scope])   # bounded direct relations, both
                                        # directions, inside the scopes THIS ask can read (see
                                        # links_of: the search filtered, the links did not)
    facts = []
    # THE READING ARM IS NOT A FLOOD (2026-11-22, the optimization pass): the tool arm returns a
    # DOC row WHOLE by design (the block shows a 1,200-char head; the tool is where the model goes
    # to read), and a row is up to 3,900 chars - so `q=federalist, limit=20` on the founding shelf
    # cost 137,520 bytes, about 35k tokens, on a box whose every turn rides the browse arm. The
    # head is now TWICE the block's (the tool stays the reading arm), and the row says so, so a
    # model that needs the rest narrows its words instead of paying for twenty passages.
    cap = 2 * int(mem.block_doc_cap or 0)
    # THE EVIDENCE BUDGET (2026-11-24, Phase 2b): the clerk's reason and the link text are the two
    # families the model did not ask for. Spent in RANK ORDER - the top row's evidence rides
    # first - and an item over what is left is SKIPPED, not truncated into the tail, because a
    # half-sentence at the bottom of the list teaches less than a whole one at the top. 0 on a
    # knob means "no cap", and the payload is byte-identical to the pre-budget shape.
    row_ev_cap = int(getattr(mem, "evidence_chars", 0) or 0)
    ev_left = int(getattr(mem, "evidence_budget", 0) or 0)
    ev_bounded = ev_left > 0      # 0 means "no cap" as a STATE, not "a budget of zero": the
                                  # arithmetic below must not consume it, or the first row's
                                  # reason turns a 0 into -73 and the links fall off.
    ev_spent = 0        # ONE WHOLE RESULT IS GUARANTEED (Hindsight's rule): the budget always
                        # affords the first piece of evidence, so a small cap cannot empty the
                        # field the top row's trust signal lives in.
    for h in hits:
        text, head = h["text"], 0
        if cap and str(h.get("class") or "").startswith("DOC/") and len(text) > cap:
            text, head = text[:cap].rsplit(" ", 1)[0] + " …", cap
        f = {"id": h["id"], "class": h.get("class") or "", "text": text,
             "confidence": h.get("confidence"), "hits": h.get("hits"),
             "when": _stamp(said.get(h["id"])),
             # THE RELEVANCE LINE (2026-10-24, the research-drop's trigger fired: browse-arm
             # abstention 0.700 < the 0.75 bar the relevance line was named at). P2's mechanism
             # is the MODEL JUDGING what it fetched - and judgment was blind: search() blends
             # rank-share + freshness + confidence into a score and then THROWS IT AWAY at the
             # render. Now the first row says why it is first: rel is that blend (0-1, top of
             # the list ~0.8-1.1, marginal tails ~0.1-0.3), so "found: 8" becomes eight graded
             # claims instead of a flat crowd. Walks and the map carry no rel on purpose: a
             # drawer lists what is newest, not what matches - position there is order, not
             # evidence, and inventing a score for it would be decoration.
             "rel": h.get("score")}
        if head:
            f["head"] = head     # "this is the first N chars of a longer row" - the model narrows
                                 # its words instead of paying for the whole passage
        # THE OPTIONAL KEYS (2026-10-29): ABSENT when they have nothing to say, so an ordinary row's
        # payload is byte-for-byte what it was before this batch. That is not stinginess for its own
        # sake - the browse result rides the model's context, and P11 measured what injected bytes
        # cost per ask. pinned / why / links / filed appear exactly when they teach something.
        if pinned.get(h["id"]):
            f["pinned"] = True
        if h.get("stale"):
            # The row's cited file is gone (item 14). The score moved and the payload says why —
            # a model that knows the address is stale quotes the DECISION without quoting the path.
            f["stale"] = True
        if h.get("procedural_kind"):
            # everos-port 1.4: the lane says what kind of row this is and whether its evidence
            # verified it; a skill also names its source cases so a follow-up can read them.
            f["kind"] = h["procedural_kind"]
            proc = h.get("procedural") or {}
            if "verified" in proc:
                f["verified"] = bool(proc["verified"])
            if proc.get("source_ids"):
                f["source_ids"] = proc["source_ids"]
            if proc.get("cluster_key"):
                f["cluster_key"] = proc["cluster_key"]
        if proof.get(h["id"]):
            # THE OBSERVATION RUNG (item 5): how many sayings back this belief. A 4 is "the person
            # said this repeatedly"; a 1 is "the harvest inferred it once". Same words, weightier.
            f["proof"] = proof[h["id"]]
        if scar.get(h["id"]):
            f["scar"] = [s[:160] for s in list(scar[h["id"]])[:2]]   # what it used to say
        if why.get(h["id"]):
            w = why[h["id"]]
            if row_ev_cap and len(w) > row_ev_cap:      # the clerk's sentence, capped
                w = w[:row_ev_cap].rsplit(" ", 1)[0] + " …"
            if not ev_bounded or ev_spent == 0 or ev_left >= len(w):
                f["why"] = w
                ev_left -= len(w)
                ev_spent += 1
        if links.get(h["id"]):
            ls = links[h["id"]]
            cost = sum(len(l["text"]) + 24 for l in ls)     # the JSON the links ride, priced
            if not ev_bounded or ev_spent == 0 or ev_left >= cost:
                f["links"] = ls
                ev_left -= cost
                ev_spent += 1
        s, w = said.get(h["id"]), filed.get(h["id"])
        if s is not None and w is not None and abs((w - s).total_seconds()) > 3600:
            f["filed"] = _stamp(w)
        facts.append(f)
    out = {"found": len(facts), "facts": facts}
    if mem.block_cover_terms > 0 and facts:
        # THE GAP LINE, tool-arm half (2026-11-08): this box runs the browse arm (inject off, tool
        # on), so the model reads THIS payload, not a block header. Same rule as the block's
        # `missing=`, same function: the query's own content terms that no returned row uses. The
        # abstention failures are two-entity questions whose second entity is not in the store, and
        # a `found: 8` reads as "there are eight rows about this" - not as "none of them mention
        # cows". Absent when the list covers everything, so the ordinary payload is byte-identical.
        gap, cov = coverage_of(q, [h["text"] for h in hits], mem.block_cover_terms)
        if gap:
            out["gap"] = gap
        if cov < 1.0:
            out["coverage"] = cov      # Auto Ontology's answerability number, on the same evidence
    if not informative(q):
        out["notice"] = ("this query carried no informative words - "
                         + ("there was nothing to match, so nothing was found: try other words, or "
                            "read the map with catalog:true" if not facts else
                            f"these {len(facts)} rows came from the meaning arm alone, not from your "
                            "words; judge them at half weight"))
    mem.note_tool("searches", not facts)
    return _tool_done(t0, True, _payload_text(mem, out),
                      truncated=bool(stats.get("cap_bound")))


def tool_result(mem: "MemoryService", arguments, scope: str = "default",
                classes: list[str] | None = None, semantic: bool = True) -> dict:
    """tool_result with the verb guard: every verb (code / page / cites / catalog / walk /
    search) answers a tool-result error dict on failure instead of raising into the tool
    loop - a store hiccup mid-answer must read as "the tool failed", never as a dead turn.
    Only the argument-parse refusals inside keep their own wording; anything unexpected
    lands here once, named by exception type."""
    t0 = time.perf_counter()
    try:
        return _tool_result_impl(mem, arguments, scope=scope, classes=classes,
                                 semantic=semantic)
    except Exception as e:                        # noqa: BLE001 - by law: answer, never raise
        return _tool_done(t0, False, json.dumps(
            {"error": f"{type(e).__name__}: {str(e)[:200]}"}, ensure_ascii=False))


def tool_remember(mem: "MemoryService", arguments, scope: str = "default",
                  ctx: dict | None = None) -> dict:
    """Run one memory_remember call from the model (everos-port Phase 0.2, 2026-12-16).

    The model proposes, the server decides - every promise the tool description makes is enforced
    here, in code: class allowlist (USR | USR/PREF | DEC | POL | SKILL | CASE only - a model may
    not self-certify DOC/MEM/TECH/OPS rows), task/session-state reject (memory_gate.reject_reason),
    sensitive subjects need a `quote` copied verbatim from the user's own words in this
    conversation (ctx["user_all"], built by request_state), text <= 1000 chars, one fact. A
    passing write lands as source="stated", confidence=0.9, provenance {tool, why, evidence,
    quote}; remember()'s exact/semantic dedupe still applies, so a repeated call updates the same
    row and answers deduped=true. Returns the tool_result shape (ok/text/chars/truncated/ms)."""
    t0 = time.perf_counter()
    ctx = ctx or {}
    args = dict(arguments or {})

    def fail(msg: str) -> dict:
        return _tool_done(t0, False, json.dumps({"error": msg}, ensure_ascii=False))

    text = " ".join(str(args.get("text") or "").split())
    try:
        klass = class_name(args.get("class") or "")
    except ValueError as e:
        return fail(str(e))
    if klass not in memory_gate.REMEMBER_CLASSES:
        return fail("class must be one of: " + ", ".join(memory_gate.REMEMBER_CLASSES)
                    + " - other shelves belong to the store's own tools, not memory_remember")
    # Structured procedural writes (everos-port 1.2): a CASE with task_intent+outcome or a
    # SKILL with name+trigger+steps builds its canonical text server-side, so `text` may be
    # empty. The task-state reject stands aside for these - a case's outcome legitimately
    # says "tests passed" - but the sensitive-subject quote law below still applies in full.
    case_fields = {k: args.get(k) for k in ("task_intent", "outcome", "approach", "key_insight")}
    skill_fields = {k: args.get(k) for k in ("name", "description", "trigger", "steps")}
    structured = None
    if klass == "CASE" and any(str(v or "").strip() for v in case_fields.values()):
        structured = "case"
        text = memory_procedural.case_text(case_fields["task_intent"] or "",
                                           case_fields["outcome"] or "",
                                           case_fields["approach"] or "",
                                           case_fields["key_insight"] or "")
        if len(text) > 4000:
            return fail(f"case text is {len(text)} characters (max 4000) - keep fields terse")
        if not str(case_fields["task_intent"] or "").strip() or \
                not str(case_fields["outcome"] or "").strip():
            return fail("a CASE write needs task_intent and outcome (or use plain text)")
    elif klass == "SKILL" and any(str(v or "").strip() if isinstance(v, str)
                                  else bool(v) for v in skill_fields.values()):
        structured = "skill"
        steps = skill_fields["steps"]
        if isinstance(steps, str):
            steps = steps.splitlines()
        if not isinstance(steps, (list, tuple)):
            return fail("steps: a list of step strings")
        text = memory_procedural.skill_text(skill_fields["name"] or "",
                                            skill_fields["description"] or "",
                                            skill_fields["trigger"] or "", list(steps),
                                            str(args.get("key_insight") or ""))
        if len(text) > 4000:
            return fail(f"skill text is {len(text)} characters (max 4000) - keep steps terse")
        if not str(skill_fields["name"] or "").strip() or \
                not str(skill_fields["trigger"] or "").strip() or \
                not [s for s in steps if str(s).strip()]:
            return fail("a SKILL write needs name, trigger, and at least one step "
                        "(or use plain text)")
    if structured is None:
        if not text:
            return fail("text is empty - one durable fact sentence is required")
        if len(text) > memory_gate.REMEMBER_MAX_CHARS:
            return fail(f"text is {len(text)} characters (max {memory_gate.REMEMBER_MAX_CHARS}) - "
                        "keep one fact per call")
        why_refused = memory_gate.reject_reason(text, klass)
        if why_refused:
            return fail(why_refused)
    # scope: this conversation's project scope (ctx) or the shared 'user' profile; a model cannot
    # drop a fact into some other project's scope.
    cur = scope_name(ctx.get("scope") or scope, DEFAULT_PROJECT)
    want = str(args.get("scope") or "").strip()
    if want:
        sc = scope_name(want, "")
        if not sc:
            return fail("scope must be a plain name (letters, digits, -, _, .) or 'user'")
        if sc not in (cur, USER_SCOPE):
            return fail(f"scope {sc!r} is not this conversation's scope ({cur!r}) or 'user'")
    else:
        sc = cur
    why = str(args.get("why") or "").strip()[:300]
    evidence = args.get("evidence")
    ev: list[int] = []
    if evidence is not None:
        if isinstance(evidence, (str, bytes)) or not isinstance(evidence, (list, tuple)):
            return fail("evidence: a list of integer turn ids")
        for x in list(evidence)[:20]:
            if isinstance(x, bool):
                return fail("evidence: a list of integer turn ids")
            try:
                ev.append(int(x))
            except (TypeError, ValueError):
                return fail("evidence: a list of integer turn ids")
    # verification/quality/file_refs ride only the structured procedural path; the verdict
    # itself is derived server-side from the evidence shape (memory_procedural), never from
    # the model's bare claim - an invalid verification object is a refusal, not a shrug.
    verification = args.get("verification")
    if verification is not None and not isinstance(verification, dict):
        return fail("verification: an object {kind, ref}")
    try:
        quality = float(args.get("quality", 0.5))
        maturity = float(args.get("maturity", 0.6))
    except (TypeError, ValueError):
        return fail("quality/maturity: numbers between 0 and 1")
    file_refs = args.get("file_refs") or ()
    if isinstance(file_refs, str) or not isinstance(file_refs, (list, tuple)):
        return fail("file_refs: a list of repo-relative paths")
    kind = memory_gate.sensitive_kind(text, klass)
    quote = str(args.get("quote") or "").strip()[:400]
    if kind:
        if not quote:
            return fail(f"sensitive subject ({kind}): include quote copied verbatim from the "
                        "user's message")
        said = ctx.get("user_all") or ctx.get("user") or ""
        if not memory_gate.quote_in(quote, said):
            return fail(f"sensitive subject ({kind}): quote must be words the user actually wrote "
                        "in this conversation (a paraphrase is not a quote)")
    # Attribution grounding (the journal's write-gate finding, 2026-12-16): a user-stated fact
    # must not carry a recalled name the user never said in this conversation - the "Dustin"
    # leak. Empty user text means nothing to ground against; the store may be the source.
    if klass in ("USR", "USR/PREF"):
        said = ctx.get("user_all") or ctx.get("user") or ""
        ungrounded = memory_gate.ungrounded_names(text, said)
        if ungrounded:
            return fail("ungrounded name(s) in a user-stated fact: " + ", ".join(ungrounded)
                        + " - write words the user actually said in this conversation, "
                        "or drop the name")
    # Phase 7 ingestion guard: injection-scored text is never persisted.
    _dec = getattr(mem, "decision", None)
    if _dec is not None:
        try:
            _inj = _dec.injection(text)
        except Exception:  # noqa: BLE001
            _inj = None
        if _inj is not None and _inj >= float(getattr(_dec, "injection_threshold", 0.9)):
            return fail(f"refused to persist: text scored as injection ({_inj:.2f} >= "
                        f"{float(getattr(_dec, 'injection_threshold', 0.9)):.2f})")
    # arc-controller Phase 1.5: supported grounding for ordinary writes too
    # (mirrors curate_loop's claim grounding; the CASE gate below is separate).
    # Opt-in (remember_supported_enabled, default off): judged against the
    # user's own turns in THIS conversation; no user text = nothing to ground
    # against = today's path. Fail-open on any decision error.
    if structured is None and _dec is not None:
        _dcfg = getattr(_dec, "cfg", None) or {}
        if isinstance(_dcfg, dict) and _dcfg.get("remember_supported_enabled"):
            _said = ctx.get("user_all") or ctx.get("user") or ""
            if _said and hasattr(_dec, "supported"):
                try:
                    _sup = _dec.supported(_said, text)
                except Exception:  # noqa: BLE001
                    _sup = None
                if _sup is not None and _sup < 0.5:
                    return fail(f"refused to persist: fact not supported by the user's "
                                f"own words in this conversation ({_sup:.2f})")
    # Phase 7 CASE gate (review finding): a CASE write must read goal-met AND
    # supported when the decision model is present and case_gate_enabled.
    if structured == "case" and getattr(mem, "case_gate_enabled", True):
        _dec2 = getattr(mem, "decision", None)
        if _dec2 is not None:
            try:
                _sup2 = _dec2.supported(ctx.get("user_all") or ctx.get("user") or "", text)
                _gs2 = _dec2.choice("goal_status", {"message": text}) if hasattr(_dec2, "choice") else None
            except Exception:  # noqa: BLE001 - fail open like every gate
                _sup2, _gs2 = None, None
            if _sup2 is not None and _sup2 < 0.5:
                return fail(f"CASE gate: summary not supported by the conversation ({_sup2:.2f})")
            if _gs2 is not None and str(_gs2.get("choice", "")).lower() in ("not_met", "failed", "blocked"):
                return fail("CASE gate: goal_status reads not met - a CASE records met/partly-met work only")
    prov = {"tool": "memory_remember", "why": why, "evidence": ev}
    if quote:
        prov["quote"] = quote
    try:
        if structured == "case" and hasattr(mem, "remember_case"):
            out = mem.remember_case(
                scope=sc, source="stated", confidence=0.9, provenance=prov,
                task_intent=case_fields["task_intent"] or "", outcome=case_fields["outcome"] or "",
                approach=case_fields["approach"] or "", key_insight=case_fields["key_insight"] or "",
                quality=quality, maturity=maturity, verified=bool(verification),
                evidence=verification, file_refs=file_refs,
                git_sha=str(args.get("git_sha") or "")[:64])
        elif structured == "skill" and hasattr(mem, "remember_skill"):
            out = mem.remember_skill(
                scope=sc, source="stated", confidence=0.9, provenance=prov,
                name=skill_fields["name"] or "", description=skill_fields["description"] or "",
                trigger=skill_fields["trigger"] or "", steps=list(skill_fields["steps"])
                if isinstance(skill_fields["steps"], (list, tuple))
                else str(skill_fields["steps"]).splitlines(),
                key_insight=str(args.get("key_insight") or ""), quality=quality,
                maturity=maturity, verified=bool(verification), evidence=verification,
                file_refs=file_refs, git_sha=str(args.get("git_sha") or "")[:64])
        else:
            out = mem.remember(text, scope=sc, source="stated", confidence=0.9,
                               provenance=prov, klass=klass)
    except ValueError as e:
        return fail(str(e))
    if structured and not out.get("procedural_attached", True):
        return fail(out.get("error") or "procedural write did not attach its side row")
    stored = {"stored": True, "id": out.get("id"), "class": klass, "scope": sc,
              "deduped": out.get("deduped", False)}
    if structured:
        side = out.get("procedural") or {}
        stored["kind"] = structured
        stored["verified"] = bool(side.get("verified"))
        if out.get("cluster_key"):
            stored["cluster_key"] = out["cluster_key"]
    if out.get("superseded"):
        stored["superseded"] = out["superseded"]
    mem.note_tool("remembers", False)
    return _tool_done(t0, True, json.dumps(stored, ensure_ascii=False))


def prepend_head(messages: list[dict], text: str) -> list[dict]:
    """Merge standing text at the very front of the prompt system - BEFORE the volatile recall
    block that request_state merged in, because the restored cartridge prefix is reused only
    while the bytes match from token 0 (measured 2026-10-12: a per-conversation block ahead of
    the cartridge killed reuse at token ~250). Same one-system merge the block uses: the Qwen
    template allows exactly one system message, at index 0."""
    if not text:
        return messages
    head = messages[0] if messages and isinstance(messages[0], dict) else None
    if head is not None and head.get("role") in ("system", "developer"):
        c = head.get("content")
        if isinstance(c, list):
            merged = dict(head, content=[{"type": "text", "text": text}] + list(c))
        elif isinstance(c, str) and c.strip():
            merged = dict(head, content=f"{text}\n\n{c}")
        else:
            merged = dict(head, content=text)
        return [merged] + list(messages[1:])
    return [{"role": "system", "content": text}] + list(messages)


SOUL_BUDGET = None            # soul.md's load-time budget - RETIRED 2026-10-24 night on the owner's
                              # order ("remove the limit on soul.md... it's your soul"): None = no
                              # cap, set an integer to re-arm the fail-closed tripwire. The history,
                              # every move his signature: 6000 for v1 (shipped 5,995 raw) -> 12000
                              # for v4 -> 14000 2026-10-21 -> 16000 2026-10-24 (v5 shipped 15,021
                              # raw; v6 rebuilt at 13,658, laws moved out, smaller and whole). The
                              # tripwire caught drift for eight days; the standing texts are the
                              # persona files now and the tier-2 page reports the sizes in the open,
                              # so the cap became his confidence - the scar stays, the gate is open.


def compose_soul(raw: str, gate_on: bool) -> tuple[str, str, str]:
    """soul.md text -> (injected bytes, variant, reason). Fail-closed: unusable bytes
    return ("", "off", why) and the box runs the byte-identical pre-soul path - a
    half-soul is never served. Pure and offline (no server, no store, no model):
    - Budget: when SOUL_BUDGET is SET, the RAW file must be <= it, fail-closed (tripwire sizes
      moved on the owner's signature - 6,000 v1, 12,000 v4, 14,000 2026-10-21, 16,000
      2026-10-24 - and the budget itself retired to None the same night, his order: a tripwire
      against drift, never a squeeze; None means no cap).
    - HTML comments are load-time INSTRUCTIONS, not soul bytes: stripped, whitespace
      re-normalized. The same file always composes to the same bytes.
    - Part B (first line starting "## B.") composes ONLY when the gate is on -
      svc.reason_enabled, which already means config-true AND the template answers to
      reason_mods (no model-name string anywhere). Gate off, the bytes end at Part A;
      gate on with no Part B in the file honestly reports variant "A"."""
    if not raw or not raw.strip():
        return "", "off", "soul file is empty"
    if SOUL_BUDGET is not None and len(raw) > SOUL_BUDGET:
        return "", "off", f"soul is {len(raw)} chars, over the {SOUL_BUDGET} budget"
    text = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    lines = text.splitlines(True)
    cut = next((i for i, ln in enumerate(lines) if ln.startswith("## B.")), None)
    part_a = "".join(lines[:cut]).strip() if cut is not None else text
    if not part_a:
        return "", "off", "soul composes to zero bytes (it was all comment)"
    if gate_on and cut is not None:
        return part_a + "\n\n" + "".join(lines[cut:]).strip(), "A+B", ""
    return part_a, "A", ("" if cut is None else "Part B held back: reason system off")


def soul_boot(svc, cfg: dict) -> None:
    """soul.md, slot 0 (soul plan 06 sec 6, frozen after the Grok round-3 review): the
    store's persona rides the FRONT of the system message - soul -> cartridge -> recall
    -> app, the order enforced by prepend order (the soul prepends LAST, so it lands
    FIRST). Opt-in: {"memory": {"soul": "soul.md"}}; off by default until the night-one
    numbers and the owner's call (persona framings measured -0.04..-0.08 on hard shapes).
    Fail-closed: unreadable, empty, or over-budget logs loudly and the box serves
    today's bytes. Composed ONCE here: no hot path re-reads the file or re-gates, and
    the bytes are immutable until restart (model_for only aliases - it never swaps).
    The sha256 is LOGGED for prefix forensics, not gated: the owner edits soul.md, and
    a boot gate on file contents turns every edit into a test change. The journal never
    sees these bytes - turn rows store user and assistant text; the soul rides the
    system head, outside the block pin (which keys on the first USER message)."""
    soul_cfg = (cfg.get("memory") or {}).get("soul") if isinstance(cfg.get("memory"), dict) else None
    if not soul_cfg:
        return
    if svc.memory is None:
        print("[strata] soul wants the memory system on - staying off", flush=True)
        return
    sp = soul_cfg if isinstance(soul_cfg, str) else str((soul_cfg or {}).get("file") or "soul.md")
    if not os.path.isabs(sp):
        sp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), sp)
    try:
        with open(sp, encoding="utf-8") as f:
            raw = f.read()
    except OSError as e:
        print(f"[strata] soul: {sp} unreadable ({e}) - pre-soul path", flush=True)
        return
    svc.soul, svc.soul_variant, why = compose_soul(raw, getattr(svc, "reason_enabled", False))
    if not svc.soul:
        print(f"[strata] soul: {why} - pre-soul path", flush=True)
        return
    print(f"[strata] soul slot 0 on: variant {svc.soul_variant}, {len(svc.soul)} composed chars, "
          f"sha256 {hashlib.sha256(svc.soul.encode()).hexdigest()[:16]} from {sp} - immutable "
          f"until restart (soul -> cartridge -> recall -> app)", flush=True)


def time_bound(value) -> float | None:
    """A /memory date-index bound (?since= / ?until=, 2026-10-12): epoch seconds, an ISO date
    (read as UTC midnight), or an ISO datetime. None for empty/None - the default window stays
    byte-identical. Junk raises ValueError, which the API answers with a 400: silently reading
    "last tuesday" as "no bound" would widen the window without anyone noticing."""
    if value is None or str(value).strip() == "":
        return None
    s = str(value).strip()
    try:
        return float(s)
    except ValueError:
        pass
    # ISO with an offset (audit F13, 2026-11-03): the old `s[:19]` slice dropped the zone, so
    # `?since=2026-11-03T00:00:00+02:00` was read as UTC midnight - a two-hour shift that moved
    # a day's rows in and out of a bounded browse. fromisoformat (3.11+) honors the offset; a
    # naive string is still UTC midnight, so the common path is byte-identical.
    try:
        dt = datetime.datetime.fromisoformat(s)
    except ValueError:
        dt = None
    if dt is not None:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    # fromisoformat (3.11+) takes every shape the strptime ladder below used to try, so the ladder
    # is gone (audit 2026-11-07: it was unreachable - nothing fromisoformat rejects, strptime accepts).
    raise ValueError(f"bad date {s!r}: use YYYY-MM-DD, an ISO datetime, or epoch seconds")


AUTO_SHELF_CAP = None     # the most LEARNED sub-drawers one store may auto-mint; None = UNLIMITED
                          # (owner's ruling, venue day 2026-10-24: the 200 budget was pre-throttling
                          # the stress test - a year of memories ingested in twenty minutes spent all
                          # 200 inside 626 rows, and the exam must meet what lives BEHIND the wall,
                          # not the wall. The production stream had never reached it: eval sat at 153
                          # learned in ten days. Past a cap, minting yielded to human review
                          # (m4_shelves propose mode); past None, the corpus is the budget.)

FIRST_PERSON = frozenset(("i", "m", "im", "me", "my", "mine", "myself"))
                          # patch #1 (venue day 2026-10-24, owner's ruling): the markers of a
                          # PERSONAL statement. Pronoun-only prose has no entity for the cutter
                          # law to key on, and the haystack stress census stranded 12.3% of the
                          # store that way; such a fact now stands on the personal top shelf WHEN
                          # THE STORE HAS ONE - tops stay human-gated, the fallback reuses USR and
                          # never mints it.

FTS_CFG = "strata_fts"    # the store's OWN text-search configuration, created by the schema below.
_TSV_TOK = re.compile(r"'((?:[^']|'')*)':([0-9,]+)")
# one tsvector ENTRY: 'lexeme':1,4,7A. The position list is the term frequency - the only exact
# tf a bare tsvector column offers (tsvector_to_array deduplicates its lexemes; measured,
# 2026-10-16), and _bm25 reads it straight off the ts::text the candidate select already carries.
                          # PG 18 has no porter dictionary at all (measured, ADR-002 R0: pg_ts_dict
                          # lists only snowball *_stem + simple), so the native answer to FTS5's
                          # 'porter unicode61' is: default parser + english_stem + NO stopword list.
                          # The unicode61 apostrophe law rides the generated column instead
                          # (translate(lower(text), '''', ' ')): measured "user's" indexes as user
                          # and a user query matches (True); hyphens index the whole token AND the
                          # parts - a SUPERSET of FTS5's splits, so recall gains matches and never
                          # loses one; snowball's built-in stop list drops don/t/the/s on BOTH sides
                          # of the match, self-consistent. The venue re-record (ADR-002's gate) is
                          # what measures the snowball-vs-porter residue, row by row if it breaks.

_PG_DDL: tuple[str, ...] = (
    # One statement per entry (psycopg has no executescript; the loop is the script). The shapes
    # are the ADR-002 native answers, each replacing a named SQLite-ism from the audit: IDENTITY
    # for AUTOINCREMENT, timestamptz for REAL epoch, jsonb for TEXT-json provenance and the
    # exposure ledger, a STORED generated tsvector + GIN for the FTS5 external-content table and
    # its three triggers (the column IS the index entry - no trigger to keep it honest), ON DELETE
    # CASCADE for the embeddings pair SQLite could only do by convention.
    """create table if not exists memories(
         id bigint generated always as identity primary key,
         scope text not null,
         text text not null,
         source text not null default 'manual',
         provenance jsonb,
         confidence double precision not null default 0.8,
         created_at timestamptz not null,
         updated_at timestamptz not null,
         last_seen_at timestamptz,
         hits integer not null default 0,
         invalid_at timestamptz,
         superseded_by bigint,
         class text not null default '',
         pinned boolean not null default false,
         ts tsvector generated always as
             (to_tsvector('strata_fts', translate(lower(text), '''', ' '))) stored)""",
    # RELATIONS (2026-10-29, the Mind survey's "knowing is relating"): the store has carried exactly
    # ONE typed edge since PHASE 4 - superseded_by, the scar pointer - and every other relation
    # between two facts lived in nobody. This table is the rest of that sentence: two rows that share
    # a subject, two rows in tension, one row that is WHY another stands. ONE relation per directed
    # pair (the pair IS the key), so relabeling is one call and a pair can never accumulate a pile of
    # kinds that contradict each other. ON DELETE CASCADE follows the purge law: a hard delete is the
    # only act that erases a row, and it takes the pair's edges with it - an edge to a row that no
    # longer exists is not history, it is a broken pointer.
    """create table if not exists links(
         a_id bigint not null references memories(id) on delete cascade,
         b_id bigint not null references memories(id) on delete cascade,
         kind text not null default 'about',
         note text not null default '',
         created_at timestamptz not null,
         valid_at timestamptz,
         invalid_at timestamptz,
         primary key (a_id, b_id))""",
    # THE SHELVING QUEUE (2026-11-24, item 10 — agentic-graphrag's candidate queue, which returns
    # a schema PATCH instead of a new ontology per run). The clerk invents freely: this store grew
    # to 91 shelves with 19 holding ≤3 rows, and 25 invented tops needed a roll-up pass by hand.
    # A cutter is a CLAIM that a subject is worth its own drawer, so it goes on a queue with a
    # count and earns the shelf at the bar the store already measured (3 rows, the 2026-11-02
    # sorting). `status` is the state a human reviews: proposed, earned, rolled (folded into a
    # family). The queue is also the report: it says what the clerk keeps proposing.
    """create table if not exists candidates(
         shelf text primary key,
         n integer not null default 1,
         first_seen timestamptz not null,
         last_seen timestamptz not null,
         status text not null default 'proposed',
         note text not null default '')""",
    "create index if not exists links_b on links(b_id)",
    # A PAGE IS A STANDING ANSWER (2026-11-24, item 6 — Hindsight's mental models / pages). The
    # store answers a question the same way twice a day and the answer is assembled fresh from
    # rows every time. A page names the question, keeps the answer, and says which rows it was
    # written from; the sweep rewrites it when those rows move; reading it is one SELECT. The tree
    # of them is markdown for the vault (item 13), and no LLM call is on the read path.
    """create table if not exists pages(
         name text primary key,
         question text not null default '',
         answer text not null default '',
         scope text not null default 'default',
         source jsonb,
         updated_at timestamptz not null,
         rev integer not null default 1)""",
    "create index if not exists mem_ts_gin on memories using gin(ts)",
    "create index if not exists mem_updated on memories(updated_at)",
    "create index if not exists mem_scope_active on memories(scope) where invalid_at is null",
    """create table if not exists shelves(
         name text primary key,
         created_at timestamptz not null,
         source text not null default 'seed',
         anchor text not null default '')""",
    """create table if not exists turns(
         id bigint generated always as identity primary key,
         scope text not null,
         user_text text not null,
         assistant_text text not null,
         model text,
         created_at timestamptz not null,
         processed integer not null default 0,
         injected jsonb)""",
    "create index if not exists turns_pending on turns(id) where processed = 0",
    # the purge ledger (audit 09 finding 2, Grok Q2 split, 2026-10-18): the one verb that
    # erases a row may only do so with a reason, and it writes the victim's whole-text hash,
    # 200-char head, reason, actor and timestamp HERE first - so even a hard delete leaves
    # the removed content recoverable and the act itself auditable.
    """create table if not exists purges(
         mem_id bigint not null,
         text_hash text not null,
         text_head text not null,
         reason text not null,
         actor text not null default '',
         ts timestamptz not null)""",
    "create table if not exists meta(key text primary key, value text not null)",
    """create table if not exists embeddings(
         id bigint primary key references memories(id) on delete cascade,
         vec bytea not null,
         model text)""",    # model: WHICH embedder produced this vector (2026-10-24 swap law).
                            # NULL = predates the column; the matrix filter treats NULL as
                            # "belongs to the store's legacy embedder" only insofar as its
                            # WIDTH still matches - see _vec_matrix.
    # The cart ledger (S3 minting pipeline, 2026-10-25; the Grok interface + the episode ruling,
    # C4_PRE_REG 2026-10-24). Every cartridge the store knows about; the standing persona cart is
    # ROW ZERO, registered at boot. kind: standing | rows | episode - sources holds what the cart
    # was minted FROM: {row_ids:[], shelf_prefixes:[], text,title,uri} (the episode text is the
    # web-page cart: one experience, one cart, and the index line is what replaces the re-fetch);
    # plus n_sources (the row count at mint - the scan's absence law: a purge leaves no
    # timestamp, only a smaller world) and base (the standing file the cart composed alongside).
    # State law: fresh -> stale when a write touches a source row/prefix - the reason lands in
    # stale_reason, annotated, never erased - and a background window (never the request path)
    # re-mints. A re-mint keeps created_at, moves minted_at, records the superseded .bin in
    # previous_file and counts the act: supersession with the scar visible, not a silent edit.
    # retired = shelved by name; the .bin itself obeys the vault's own retention law.
    # The document ledger (the RAG-for-the-corpus build, 2026-10-31): one row per INDEXED FILE -
    # the map of the territory, not the territory. The chunk ROWS live in `memories` (a scope
    # per corpus, a DOC/<CORPUS> shelf, provenance {file, corpus, offset, n, sha256,
    # chunk_sha256}); this table is the INCREMENTAL law's memory: a rescan stats each file
    # against (size, mtime) and re-chunks only what moved, sha256 as the authority - so the
    # morning pass over an unchanged folder costs one stat() sweep, not the 10-15 minutes the
    # community reported. The scope column stores where the rows actually went (an explicit
    # scope at index time is remembered here, not re-derived).
    """create table if not exists docs(
         corpus text not null,
         path text not null,
         scope text not null default '',
         size bigint not null default 0,
         mtime bigint not null default 0,
         sha256 text not null default '',
         chunks integer not null default 0,
         indexed_at timestamptz,
         primary key (corpus, path))""",
    # The chunk rows are keyed to their corpus inside provenance, and the two verbs that move a
    # whole corpus (remove(), the per-file replace) filter on provenance->>'corpus'. Over 34k
    # rows that was a full scan (audit F15, 2026-11-03); this partial expression index covers
    # only the doc rows, so facts keep their lean heap.
    "create index if not exists mem_doc_corpus on memories ((provenance->>'corpus'))"
    " where " + DOC_SOURCE_SQL,
    """create table if not exists carts(
         name text primary key,
         file text not null,
         kind text not null default 'rows',
         sources jsonb not null default '{}'::jsonb,
         tokens bigint not null default 0,
         bytes bigint not null default 0,
         created_at timestamptz not null,
         minted_at timestamptz not null,
         state text not null default 'fresh',
         stale_reason text not null default '',
         previous_file text not null default '',
         remint_count integer not null default 0)""",
    # everos-port 0.5 (2026-12-16): the user's do-not-record fingerprints. Only the sha256 of
    # the normalized text is kept (never the text itself); remember/tool_remember/propose/
    # promote all consult it, so a refused fact cannot be re-proposed or resurface.
    """create table if not exists do_not_record(
         fp text primary key,
         created_at timestamptz not null default now())""",
)

@contextlib.contextmanager
def _rollback_on_error(conn):
    """A failed read must not poison the store's single shared connection.

    psycopg opens an implicit transaction on the first statement; when that statement raises,
    the transaction stays aborted and every later request on the same connection dies with
    InFailedSqlTransaction - one bad query looked like a dead store until restart (measured
    2026-10-23: a postmaster that predated the folder rename could not load dict_snowball).
    The rollback turns one failed query into one failed query, not a poisoned store."""
    try:
        yield
    except psycopg.Error:
        try:
            conn.rollback()
        except Exception:      # the connection itself is the casualty - the caller's retry reconnects
            pass
        raise


def _heals(fn):
    """Decorator form of _rollback_on_error, on every statement the request path takes - reads since
    the 2026-10-23 sweep, writes since the 2026-10-24 review found the write paths still naked.

    The store serves on ONE psycopg connection, and psycopg opens an implicit transaction on the
    first statement: a statement that raises leaves that transaction aborted, and until something
    rolls back, EVERY later request on the connection dies with InFailedSqlTransaction - one bad
    query wearing the costume of a dead store (measured 2026-10-23, the dict_snowball day). The
    guard costs nothing on the success path and turns a store outage into one failed request.
    Without it on a WRITE the bill came to two: the failed write itself, then the next request on
    the connection, which was the first read to notice and roll back.

    An OperationalError is the one class that a rollback cannot heal: the SERVER behind the socket
    moved (a reboot, a Postgres restart, a socket path change), and the rolled-back connection is
    dead for every later request - the 2026-11-07 audit found a Postgres restart meaning memory
    503s until the whole server was rebooted. One reconnect, one retry, then the caller's 503."""
    @functools.wraps(fn)
    def inner(self, *args, **kwargs):
        try:
            with _rollback_on_error(self.conn):
                return fn(self, *args, **kwargs)
        except psycopg.OperationalError:
            self._reconnect()
            with _rollback_on_error(self.conn):
                return fn(self, *args, **kwargs)
    return inner


StoreError = psycopg.Error      # the store's failure class, named for serve/server.py's HTTP clauses

# The staleness SQL, as constants so the store and tools/m8_remint.py (the background window)
# read ONE law (2026-10-25, S3; the audit pass split the WHERE from the UPDATE so the tool can
# preview the same predicate in dry mode). jsonb_typeof guards everywhere: coalesce does NOT
# catch a jsonb scalar-null, and jsonb_array_elements_text RAISES on one - one malformed row
# would otherwise blind the whole scan forever. The prefix matcher is shelf_sql's boundary law
# (a prefix answers for X, X.Y and X/Y, never for Xyz), not a bare LIKE.
CART_STALE_HOOK_SQL = """update carts set state = 'stale', stale_reason = %s
  where state = 'fresh' and (
        exists(select 1
                 from jsonb_array_elements_text(
                          case when jsonb_typeof(sources -> 'row_ids') = 'array'
                               then sources -> 'row_ids' else '[]'::jsonb end) r(id)
                where r.id::bigint = any(%s::bigint[]))
     or exists(select 1
                 from jsonb_array_elements_text(
                          case when jsonb_typeof(sources -> 'shelf_prefixes') = 'array'
                               then sources -> 'shelf_prefixes' else '[]'::jsonb end) p(pref)
                 join memories m on (m.class = p.pref or m.class like p.pref || '.%%'
                                     or m.class like p.pref || '/%%')
                                and m.id = any(%s::bigint[])))
  returning name"""

# The scan's WHERE, three arms three truths: (1) a named source row MOVED after the mint -
# updated_at is the only content clock a row carries; (2) a row under a watched shelf PREFIX
# moved; (3) the world got SMALLER than the cart - a purge erases a row and its timestamp
# together, and only the mint-time count (n_sources) or a vanished named id sees the absence.
# CAVEAT, kept honest (the audit's first finding): a harvest re-learn STAMPS updated_at
# without moving the text, so an actively re-learned source can go a cart stale between
# windows; the re-mint notices the bytes never moved and catches the ledger up WITHOUT the
# engine, no scar (the stamp-churn law in CartMinter.mint).
CART_SCAN_WHERE = """state = 'fresh' and (
           exists(select 1
                    from jsonb_array_elements_text(
                             case when jsonb_typeof(sources -> 'row_ids') = 'array'
                                  then sources -> 'row_ids' else '[]'::jsonb end) r(id)
                    left join memories m on m.id = r.id::bigint
                   where m.id is null or m.updated_at > carts.minted_at)
        or exists(select 1
                    from jsonb_array_elements_text(
                             case when jsonb_typeof(sources -> 'shelf_prefixes') = 'array'
                                  then sources -> 'shelf_prefixes' else '[]'::jsonb end) p(pref)
                   where (exists(select 1 from memories m
                                  where (m.class = p.pref or m.class like p.pref || '.%'
                                         or m.class like p.pref || '/%')
                                    and m.updated_at > carts.minted_at))
                      or (sources ? 'n_sources'
                          and (select count(*) from memories m
                                where m.invalid_at is null
                                  and (m.class = p.pref or m.class like p.pref || '.%'
                                       or m.class like p.pref || '/%'))
                              is distinct from (sources ->> 'n_sources')::int)))
        """
CART_SCAN_SQL = ("update carts set state = 'stale', stale_reason = 'out-of-process write'"
                 " where " + CART_SCAN_WHERE + " returning name")


class MemoryService:
    """The store, the recall and the journal. Thread-safe: every statement runs under one lock on a
    single psycopg connection (ADR-002: one writer, now with real transactions - the lock keeps the
    single-owner semantics the SQLite era shipped with; MVCC multi-writer is a measured upgrade for
    after the flip, not a day-one change)."""

    def __init__(self, directory: str, *, pg_uri: str | None = None,
                 max_block_chars: int = 6000, recall_limit: int = 8,
                 cache_entries: int = 64, inject: bool = True, per_turn: bool = True,
                 turn_recall_limit: int = 8, turn_block_chars: int = 2000,
                 max_memories: int = 0, max_facts: int = 2000, derived_share_cap: float = 0.5,
                 dedup_recall: bool = True,
                 encrypt: bool = False, key_file: str = "", passphrase_env: str = "",
                 tool: bool = False, tool_rounds: int = 3, embedder=None, floor_cosine: float = 0.0,
                 block_position: str = "head",
                 auto_shelve: bool = False, block_min_score: float = 0.0,
                 block_doc_cap: int = 1200,
                 evidence_chars: int = 0, evidence_budget: int = 0,
                 fusion: str = "rrf", payload_style: str = "json",
                 stale_demote: float = 0.0,
                 expose_window: int = 0, expose_step: float = 0.0, expose_cap: int = 3,
                 route_shelves: bool = False, route_demote: float = 0.0,
                 derived_weight: float = 1.0, block_cover_terms: int = 0,
                 graph_weight: float = 0.0, graph_seeds: int = 8, graph_sim_k: int = 0,
                 cover_weight: float = 0.0, proof_weight: float = 0.0,
                 turn_recall_agg: int = 0, route_glossary: float = 0.0,
                 route_top: int = ROUTE_TOP, block_shelf_tags: bool = False,
                 block_harvest: bool = False,
                 procedural: bool = False, skill_weight: float = 0.8, case_weight: float = 0.5,
                 procedural_limit: int = 2, procedural_chars: int = 4000,
                 doc_budget: int = 0,
                 idle_cooldown_sec: float = 45.0, case_gate_enabled: bool = True,
                 max_auto_recall_tokens: int = 1500, profile_max_lines: int = 120,
                 intra_turn_loop_guard: dict | None = None,
                 cluster_merge_cos: float = 0.85, cluster_jaccard: float = 0.75,
                 decision=None, vault_watch: bool = True):
        # DEFAULTS LAW (item 44): these constructor defaults are the BARE-STORE numbers
        # (small block, recall 8) that tests and harnesses construct deliberately; the
        # SHIPPED defaults live in strata_control.helper_config.MEMORY_DEFAULTS, merged
        # at config load and threaded by service_from_config below (the 2026-11-07 law:
        # a harness measuring the served store MUST build through service_from_config,
        # never MemoryService() bare). Do not "align" these literals to the shipped
        # numbers without re-measuring the suites that pin them.
        # vault_watch (item 48a): the vault-watch lane's off-gate, default True to
        # preserve the live behaviour (the systemd m13 lane). The server exposes the
        # flag; helper_config schema + tools/m13_vault_watch.py must honour it
        # (cross-agent note - those files are not owned here).
        self.vault_watch = bool(vault_watch)
        self.directory = memory_dir(directory)      # absolute, created 0700 - same rules as slot_save_path
        # STORAGE (ADR-002 native rebase, 2026-10-16): PostgreSQL, no SQLite anywhere. Production
        # OWNS its cluster under <dir>/pgdata - a unix socket inside the data dir, so the store
        # never touches the network and the 127.0.0.1-only law is satisfied by construction. Tests
        # and multi-store boxes pass pg_uri and get ONE DATABASE PER STORE DIR inside a shared
        # cluster: createdb measured 3 ms (ADR-002 R0), so per-store isolation costs nothing and
        # the 431-test suite keeps its 431 independent stores without paying 0.3 s of initdb each.
        # Packaging is a per-OS wheel behind one get_server call (embedded-postgres on Linux/macOS,
        # pixeltable-pgserver on Windows); an attaching process that did not start the cluster does
        # not stop it when it leaves - measured, ADR-002 R0b, the law close() depends on.
        self.pgdata = os.path.join(self.directory, "pgdata")
        self._pg_uri = pg_uri
        self._srv = None                            # the cluster handle when this store started one
        self._dbname = store_dbname(self.directory)  # one derivation, shared with attach() - the
        # tools and the store must name the database identically or a sweep reads an empty world.
        # RELEVANCE FLOOR (2026-10-16, the everyday-use complaint "it stuffs the budget full of
        # everything it can find"): measured on the journal's own turns.injected record, 8.2% of
        # injected rows shared a payload with the question, and the same rows rode 8 of 12 turns
        # regardless of topic - the cosine arm's HUB problem, already named in the fusion comment
        # ("a store that size holds dozens of rows at cos 0.5-0.6 on any topical query"). The floor
        # makes the cosine arm vouch only for rows it actually believes in; the budget then stops
        # by relevance instead of by quota. 0.0 = off = every ranking byte-identical to before;
        # the shipped default flips only with the before/after numbers (tools/m4_stuffing.py) and
        # the coverage guard (lme_retrieval_ab --offline) behind it.
        self.floor_cosine = max(0.0, min(1.0, float(floor_cosine)))
        # Phase 7 helper-model knobs (additive; defaults are the shipped schema's).
        self.idle_cooldown_sec = float(idle_cooldown_sec)
        self.case_gate_enabled = bool(case_gate_enabled)
        self.max_auto_recall_tokens = int(max_auto_recall_tokens)
        self.profile_max_lines = int(profile_max_lines)
        self.intra_turn_loop_guard = dict(intra_turn_loop_guard or {
            "enabled": False, "check_every": 512, "coverage": 0.25,
            "history_words": 30000, "tail_chars": 2048, "apply_to": ["reasoning"]})
        # CLUSTER KNOBS, DOUBLE DUTY (item 45): cluster_merge_cos / cluster_jaccard gate
        # the WRITE-time dedupe just below in spirit (the cosine + Jaccard bars in the
        # near-dupe guard) AND are the knobs the m12 reflection clustering reads from
        # the same config keys. Kept as-is on purpose: splitting them (cluster_* for
        # writes, reflection_* for m12, fallback to cluster_*) changes two tuning
        # surfaces at once and needs the m12 owner's measurements first. Until then,
        # retuning one retunes both - that coupling is the documented behaviour.
        self.cluster_merge_cos = float(cluster_merge_cos)
        self.cluster_jaccard = float(cluster_jaccard)
        self.decision = decision          # DecisionService or None; all gates fail open
        # AUTO-SHELVE (2026-10-16, the user's ask: "the memory system needs to be able to
        # automatically create new categories and cutters as memories are made"). Off by default:
        # every write path byte-identical until a config turns it on. See auto_classify for the
        # rules and why ONLY sub-shelves are auto-mintable.
        self.auto_shelve = bool(auto_shelve)
        # SHELF ROUTER (2026-10-17): the auto-injection path votes the cheap lexical pass into shelves
        # when NOBODY addressed anything (see shelf_vote for the law and why it only fights
        # contamination, never recall). Off = the injection path byte-identical to every earlier
        # release; on = the m4_shelfcall routed arm (leak 2-5x down, reach identical) runs on every
        # unscoped block and tail. The default flips only when the venue re-record says so.
        self.route_shelves = bool(route_shelves)
        # SOFT BOUNDED DEMOTION (2026-10-24, step 1 of the tier-3 focus the owner adopted; the fix
        # m4_routegrade named and the field survey confirmed - the 2026 systems deliver a soft
        # signal with bounded score adjustments, not binary hides): 0.0 keeps the shipped FILTER
        # arm byte-identical (non-picked rows never enter the pool - what cost 23.8% of
        # provenance-leg gold visibility on 2026-10-23). 0 < d < 1 switches only the DELIVERY:
        # nothing is filtered, non-picked scores multiply by d after fusion, and the block's own
        # score floor does the contamination cut. The exposure-decay law, one floor up: "a
        # re-asked fact always outvotes its own history" -> "a strong enough fact always
        # outvotes its own shelf". See _router_search for both arms. 1.0 is not a demote - clamp
        # keeps it in the filter arm, where nothing is hidden and nothing is penalized either.
        self.route_demote = min(1.0, max(0.0, float(route_demote)))
        # TRUST TIER, MEASURED (2026-11-08, from Mnemosyne's DERIVED tier): rows the harvest wrote
        # (source like 'curation-%') paraphrase a turn; the turn's own stated row is the source.
        # 1.0 = today's bytes. 0 < d < 1 multiplies a derived row's score AFTER fusion and AFTER the
        # exposure decay, so it moves the ORDER and filters nothing - the same delivery law as
        # route_demote, on the write axis instead of the shelf axis. See _trust_tier.
        self.derived_weight = min(1.0, max(0.0, float(derived_weight)))
        # COVERAGE LINE (2026-11-08, the Grok-judged packet): the block header names up to N of the
        # query's words that NO row in the list uses, so a two-entity question whose second entity is
        # absent stops being a licence to invent it. 0 = off = today's bytes; 3 is the measured arm.
        self.block_cover_terms = max(0, int(block_cover_terms))
        # COVERAGE AND EVIDENCE, AS RANKING TERMS (2026-11-08, the Grok-judged packet + the panel
        # shape). The panel's failures are not search failures: four topics return containment 1.00
        # at rank 2-8 - the right row is FOUND and loses the top-1 race, and at RRF_K=1 the two arms'
        # rank-1 votes tie exactly, so the winner is decided by a 1e-5 recency epsilon. Two terms the
        # blend does not currently ask about: does the row carry the words the QUESTION used
        # (cover_weight), and how many turns back this fact up (proof_weight, written by the merge
        # path). Both default 0.0 = today's bytes.
        self.cover_weight = max(0.0, float(cover_weight))
        # THE GRAPH ARM (2026-11-15): a third vote in the same RRF currency the other two arms
        # spend. 0.0 leaves the ranking byte-identical to the release before it; the arm reads
        # <store>/strata-graphify/graph.json and casts a vote for the neighbours of the rows
        # the lexical and cosine arms already liked.
        self.graph_weight = max(0.0, float(graph_weight))
        self.graph_seeds = max(1, int(graph_seeds))
        # similarity layer: top-k embedding neighbours vote as graph neighbours, priced
        # behind the LLM neighbourhood of the same seed. 0 = the shipped two-arm graph.
        self.graph_sim_k = max(0, int(graph_sim_k))
        self._sim_cache = None          # (vmeta object, adjacency dict) - identity-keyed
        self._graph_cache: tuple | None = None      # (mtime, adjacency) - a rebuilt graph is a new stamp
        self.proof_weight = max(0.0, float(proof_weight))
        # AGGREGATION-AWARE TAIL (2026-11-08): counting questions want every row, lookups want the
        # best one. 0 = the tail cap is turn_recall_limit for every shape, exactly today.
        self.turn_recall_agg = max(0, int(turn_recall_agg))
        # THE GLOSSARY VOTE (2026-11-08, the Auto Ontology port): a query word that a MEM/CAT label
        # names votes for that shelf, alongside the words the rows themselves carry. The router is
        # blind to vocabulary today - it can only see the tokens on a shelf - and the founding
        # panel's four zero-containment topics are that blindness measured. 0.0 = today's bytes.
        self.route_glossary = min(1.0, max(0.0, float(route_glossary)))
        # How MANY shelves the router keeps (the pick length). ROUTE_TOP=3 was the probe's number,
        # measured when nothing else voted; a glossary vote at a real weight competes for the same 3
        # slots, and the 1.0 arm (2026-11-08) showed the shape that makes: temporal +6 lines, idk
        # 0.408 -> 0.293, and row_coverage 0.776 -> 0.690 - the vote REDISTRIBUTES, it does not widen.
        # 3 = today's bytes.
        self.route_top = max(1, int(route_top))
        # THE ROW TELLS YOU WHERE IT LIVES (2026-11-08). A block line that ends `@USR/PREF:12`
        # hands the model a DESTINATION: one memory_search(class="USR/PREF") opens that drawer and
        # offset pages it. Cost is ~13 characters per shown line plus one instruction clause -
        # measured on the panel, not guessed. False = today's bytes exactly.
        self.block_shelf_tags = bool(block_shelf_tags)
        # PROCEDURAL LANE (everos-port 1.4, 2026-12-16): CASE/SKILL rows, distilled from worked
        # cases. Off by default and byte-identical when off - the rows are still ordinary facts to
        # every existing arm. On, search() guarantees up to procedural_limit skills and cases their
        # own boosted slots, hits carry their side-table fields, and _render_block spends
        # procedural_chars on them separately from the fact budget. The weights are BOOST fractions
        # (score *= 1 + weight): a lane weight below 1.0 as a plain multiplier would demote the very
        # rows the lane exists to surface. inject stays the owner's lever: this lane rides the
        # search/tool path and the block only where injection already runs.
        self.procedural = bool(procedural)
        self.skill_weight = max(0.0, float(skill_weight))
        self.case_weight = max(0.0, float(case_weight))
        self.procedural_limit = max(0, int(procedural_limit))
        self.procedural_chars = max(0, int(procedural_chars))
        # DOC BUDGET (everos-port 5): the corpus map's ceiling in chunk rows, 0 = unlimited.
        # DOC rows never counted toward the fact budget (0.6); this is their own wall, enforced
        # at index time in serve/docs.py (replace-aware: re-indexing a file does not grow
        # toward it). Default 0 keeps every existing install byte-identical.
        self.doc_budget = max(0, int(doc_budget))
        # HOW FAR THE HARVEST HAS GOT (2026-11-13, fieldnotes_ai's question on Moltbook). The header
        # already says how much of the store is IN VIEW (`shown="3 of 2,106 active"`) and never says
        # how fresh it is, so a miss and a not-yet-filed fact look identical to the reader. Turn
        # ledger on this box: 40,132 turns, median said-to-written 6.92 h, and the sweep fires only
        # on 240 s of engine silence - so the queue is 1 at midnight and 1,300 on a heavy day.
        # QUANTIZED ON PURPOSE: the block is pinned per conversation (see block_for), so an exact
        # count would churn the pin on every filing and spend the prefill we keep the cache for.
        # Four buckets = at most three byte changes per queue crossing. False = today's bytes exactly.
        self.block_harvest = bool(block_harvest)
        self._glo = None                       # (census stamp, (shelf->words, word->shelves))
        self._route_stats = {"tries": 0, "picks": 0, "fallbacks": 0, "picked": {}}  # observability, see stats()
        # BROWSE LEDGER (2026-10-24, the venue-day scar): tool prints rode server stdout into the
        # double-click terminal and died with the window, so whether the model browsed at all became
        # unmeasured history. These counters answer it over HTTP instead: every memory_search tool
        # call lands here by mode. Counters, not facts - no lock: one lost increment in a busy boot
        # is honest noise; a wrong block byte is not. See note_tool() and stats().
        self._tool = {"calls": 0, "searches": 0, "walks": 0, "maps": 0, "cites": 0, "pages": 0, "code": 0,
                      "remembers": 0, "empty": 0}
        # BLOCK FLOOR (cap-not-quota, m4_blockrule 2026-10-16): _render_block stops taking
        # candidates once the fused RRF score falls below this floor - the budget stays as the
        # hard ceiling, but a full block of weak rows no longer beats an honest short one.
        # 0.0 (the default, and the shipped path until the venue sweep says otherwise): the
        # gate never fires, byte-identical to the quota behaviour this feature replaces.
        # Chosen over a cosine floor because floor_cosine shipped OFF the same day: gating the
        # semantic arm's VOTE cost -7.2 points of gold coverage; this gates what the block SHOWS,
        # both arms alike, and rides the score fusion the retrieval A/B already stands behind.
        self.block_min_score = max(0.0, float(block_min_score))
        # THE READING STAGE'S CAP (2026-11-02): a DOC/<CORPUS> row is a chunk of up to 3,900
        # characters, and eight of them is 31 KB of context. The block shows the HEAD of one,
        # capped here; the full passage is the tool arm's (op=docs action=read / expand). A
        # row of ANY other class is shown whole, as it always was - the cap is for documents,
        # not for facts. 0 disables it (byte-identical to the pre-reading-stage block).
        self.block_doc_cap = max(0, int(block_doc_cap))
        # THE EVIDENCE BUDGETS (2026-11-24, Phase 2b). Measured on this store, one `memory_search`
        # at limit 20 costs ~7,100 characters: 46% fact text, 9.2% the clerk's `why`, 3.5% link
        # text, 41% JSON framing. Evidence is the part the model did not ask for and the only part
        # with no cap. `evidence_chars` is the per-ROW cap on the clerk's sentence;
        # `evidence_budget` is the per-ASK budget for why + link text, spent in rank order. Fact
        # text is never trimmed for budget - `limit` is its budget - and 0 on both is today's
        # bytes exactly. Shape taken from Hindsight's `engine/fact_budget.py`: one cap per KIND of
        # text, an oversized item skipped rather than the tail evicted.
        self.evidence_chars = max(0, int(evidence_chars))
        self.evidence_budget = max(0, int(evidence_budget))
        # FUSION MODE (item 11, 2026-11-24): "rrf" is the shipped arithmetic; "interleave" gives
        # each arm's #1 a guaranteed slot. "json" payload vs "compact": the measured envelope
        # (41% of the browse payload is JSON keys around 46% fact text) is a RENDERING cost, and
        # compact is the one knob that can take it back without touching what the model reads.
        self.fusion = str(fusion or "rrf").strip().lower()
        self.payload_style = str(payload_style or "json").strip().lower()
        # THE STALE DECISION DEMOTE (item 14, 2026-11-24): a fraction off the score of a DEC row
        # whose cited file no longer exists. 0.0 = every byte as it was.
        self.stale_demote = min(0.9, max(0.0, float(stale_demote)))
        # EXPOSURE-DECAY (2026-10-16, the lever the m4_blockrule sweep pointed at): a row the last
        # expose_window journaled turns already injected pays step*min(exposures, expose_cap) off
        # its fused score. The ledger is turns.injected - what the model really read, not what
        # recall proposed. Off until both knobs are set (step 0 or window 0 = byte-identical):
        # the hub-row filler the stuffing complaint named scores 0.17-0.5 and survives every
        # coverage-safe floor (m4_blockrule), so the demotion has to be proportional to how often
        # a row has been shown lately - and capped, so a re-asked fact always outvotes its own
        # history (two fresh top votes beat any cap).
        self.expose_window = max(0, int(expose_window))
        self.expose_step = max(0.0, float(expose_step))
        self.expose_cap = max(1, int(expose_cap))
        self._expo = None          # {(turns stamp): {row id: exposures}} - cached, see _exposure
        self.max_block_chars = max(200, int(max_block_chars))
        # the 50-note ceiling was sized to the 6k/12k char budgets: ~250 chars per note means 50
        # notes IS ~12.5k chars, so a config that raises max_block_chars past that could never
        # fill. Raised to 120 for the injection-budget venue (24k chars / 96 notes), and to 240 for
        # its third arm (48k chars / 192 notes) - the same wall, found before the run this time
        # because the banner check caught the first one as a silent no-op. The guard still stops a
        # runaway config, and the shipped default (48 notes / 12k) is untouched: the clamp only
        # binds above 50, so every earlier release reads byte-identically through it.
        self.recall_limit = max(1, min(240, int(recall_limit)))
        self.per_turn = bool(per_turn)
        self.turn_recall_limit = max(1, min(50, int(turn_recall_limit)))
        self.turn_block_chars = max(200, int(turn_block_chars))
        self.inject = bool(inject)
        # agentic recall (C, 2026-10-12): memory_search offered as a tool the MODEL calls mid-answer,
        # executed by the SERVER (run_with_mcp) - every harness gets browsing with zero client wiring.
        # Off by default: no tool joins the request's list, the prompt bytes stay as they were.
        self.tool = bool(tool)
        # BLOCK POSITION (P10, 2026-10-26): "head" (the default, byte-identical to every past
        # build) merges the recall block into the system head; "tail" rides it in the newest user
        # turn, where the volatile per-turn bytes stop breaking the parked history prefix
        # (bench/p1/p10_033104: head grows 597->1,340 eval tok with depth, tail holds ~350 flat).
        # Per-request override rides X-Strata-Memory-Block: tail. Opt-in by config: the default
        # path stays byte-identical (the fork law).
        self.block_tail = str(block_position or "head").strip().lower() == "tail"
        # per-request rounds the tool loop runs for THIS store (2026-10-17, the owner's ask after he
        # read the banner's "X-Strata-Memory-Tool: 1 per request" as a count - it is not, 1 is the
        # header's ON value: the count was a bare 3 in run_with_mcp, invisible, until now). 0 =
        # unlimited: the model browses its own store at will while it thinks, and stops when the
        # thinking is done - every round re-renders and spends tokens, and the context window is the
        # only wall left, so a runaway loop is slow, never endless. Default 3 keeps every existing
        # install byte-identical; out of range (negative, > 240) reads as the default.
        _tr = int(tool_rounds)
        self.tool_rounds = _tr if 0 <= _tr <= 240 else 3
        # PHASE 4 semantic layer (opt-in, 2026-10-14): an embedder INSTANCE (duck-typed on
        # embed_query/embed_docs - tests inject stubs) or a config object {"dir": ..., "threads": ...}
        # that builds serve.embedder.Embedder here. Absent = lexical-only recall, byte-identical to
        # every earlier release. A failed load DEGRADES loudly - bm25 keeps answering, stats() carries
        # the error - because a broken model file must never take the memory down.
        self.embedder_error: str | None = None
        if isinstance(embedder, dict) and embedder:
            try:
                from .embedder import create
                embedder = create(embedder.get("dir") or "",
                                  threads=int(embedder.get("intra_op_num_threads")
                                              or embedder.get("threads") or 4),
                                  name=embedder.get("name") or embedder.get("model_id"),
                                  quantization=embedder.get("quantization"),
                                  max_seq=(int(embedder["max_seq"]) if embedder.get("max_seq")
                                          else None))
            except Exception as exc:                        # missing file, pin mismatch, bad onnx...
                self.embedder_error = f"{type(exc).__name__}: {str(exc)[:160]}"
                embedder = None
        self.embedder = embedder if embedder is not None else None
        self._vmeta = None                                  # cached (ids, mat, scope, class, ...) or None
        self._vdirty = True
        self._bm25_n: dict = {}                              # cached (n, avgdl) per FAMILY (audit F2):
                                                             # key "family:all" | "family:user,default[...]";
                                                             # the value is that family's active (count, max id)
        self._bm25_avgdl: dict = {}                          # - _bm25_stats() recomputes one family when its key moves
        self._ecount = -1
        self._qc: "OrderedDict[str, object]" = OrderedDict()  # normalized query -> vector, capped at 128
        self._svec: "OrderedDict[str, tuple]" = OrderedDict()  # scope -> (stamp, {row id: vector}), capped at 32
        #   ^ the per-scope vector cache the offline cutters (m4_shelfcut) read. The WRITE GUARD
        #   left it on 2026-11-06: its candidate set is now every active non-doc row, because the
        #   census found the same sentences shelved twice - once in `user` (the Odysseus import),
        #   once in `default` (the harvest) - and the scope wall let nine exact-text pairs ride.
        #   It reads the read path's cached matrix (one build, shared by search); the 2026-10-14
        #   quadratic note stands for the token table, which still folds per write.
        self._dcache: dict | None = None                    # _dedupe's (toks, df, bar, payload memo)
        self._dkey: tuple | None = None                     # active-row stamp the table was built at
        # near-dupe suppression at recall (measured on the live store 2026-10-12: the web venue watched
        # one Qwen3.8 fact take two of its eight slots; the store held FIVE phrasings of it). Off with
        # dedup_recall=False; the search() ranking itself is untouched - this only stops the same fact
        # riding twice under different words.
        self.dedup_recall = bool(dedup_recall)
        # AT REST (ADR-002 retired the seal/reveal file mechanics - they were one-file rules and a
        # Postgres data dir is many files). The native story: the store dir and the cluster inside
        # it are 0700 (memory_dir creates it so; initdb inherits), and the durability/privacy line
        # moves to ENCRYPTED pg_dump BACKUPS under this same key-file - R6 ships the backup tool.
        # encrypt/key_file/passphrase_env stay as accepted config so every server config boots
        # unchanged; the key-file itself is created 0600 because backups will need it. The old
        # threat model stays true in one sentence: a running store is readable by whoever owns the
        # machine; a stopped one is only as private as its data dir, and its backups are ciphertext.
        self.encrypt = bool(encrypt)
        self.key_path = key_file or os.path.join(self.directory, "memory.key")
        self.passphrase_env = passphrase_env or ""
        self._writes = 0
        # budget (M2 job 5, opt-in: 0 = no cap, the path stays byte-identical to every earlier release).
        # Over-cap writes evict the WORST never-recalled rows first (lowest confidence, then oldest) and
        # NEVER touch a fact the recall has actually served (hits>0) - those retire only by human review
        # or the curation loop.  stats() reports "pressure" at 80% of the cap (the MemGPT watermark idea:
        # say so before the wall, so the sweep consolidates instead of the store silently overflowing).
        self.max_memories = max(0, int(max_memories))
        # everos-port 0.6 (2026-12-16): the fact budget. max_memories used to count EVERY active
        # row, so on this box's 33,475 DOC chunks a cap of 2,000 fired before one fact was stored.
        # The budget now counts FACTS only (source not like 'doc-index%'); max_facts is the new
        # fact cap (default 2,000), max_memories kept as the legacy cap on the same fact subset
        # (whichever armed cap is smaller wins). derived_share_cap bounds the derived (curation-%)
        # share of that fact budget (0.5 = at most half the cap; 0 = off).
        self.max_facts = max(0, int(max_facts))
        self.derived_share_cap = min(1.0, max(0.0, float(derived_share_cap)))
        self.lock = threading.RLock()   # re-entrant: the write path now reads its own caches
                                        # (_vec_matrix / _dedupe_tables) from inside remember(), and
                                        # a plain Lock would deadlock the first near-dupe check.
                                        # Single-owner semantics are unchanged - other threads still
                                        # wait for the whole write, commit included.
        self._blocks: OrderedDict[tuple[str, str], tuple[str, list[int]]] = OrderedDict()  # (scope, key) -> pinned (block, shown ids)
        self._cache_entries = max(1, int(cache_entries))
        if self.encrypt:
            self._key_bytes()                                   # create the 0600 key-file when missing
        self._startup()

    def _startup(self) -> None:
        """Connect and own the schema - the three native steps the SQLite one-liner never needed.
        (1) The CLUSTER: production starts or reattaches one under <dir>/pgdata (the unix socket
        lives inside the data dir - the store never touches the network); pg_uri mode creates one
        DATABASE per store dir in a shared cluster, the test-harness law measured at 3 ms per
        store. An attaching process that did not start the cluster does not stop it on the way
        out (measured, ADR-002 R0b) - which is what lets the curation tool read a live store.
        (2) The TEXT-SEARCH CONFIG before the table: the generated tsvector column resolves
        'strata_fts' at CREATE TABLE time, so the config must exist first (PG has no IF NOT EXISTS
        for configurations - the pg_ts_config probe is the idempotency).
        (3) The DDL and the migration law: the runtime add-a-column-on-first-open history that
        pragma table_info carried survives through information_schema; a fresh store passes every
        check because the DDL already carries what the migrations once patched in."""
        if self._pg_uri:
            self._uri = self._pg_uri
        else:
            try:
                import embedded_postgres as _ep
            except ImportError:
                try:                                    # the Windows wheel (ADR-002 per-OS branch)
                    import pixeltable_pgserver as _ep   # type: ignore
                except ImportError:
                    _ep = None
            if _ep is None:
                raise RuntimeError(
                    "the memory store needs a Postgres server: pip install embedded-postgres "
                    "(Linux/macOS) or pixeltable-pgserver (Windows), or pass pg_uri= for an "
                    "existing cluster")
            # A reboot can make the library's "is the PID alive?" check lie (see the two helpers):
            # clear the traps BEFORE get_server, or the store never starts and the failure reads as
            # ECONNREFUSED rather than as a stale file.
            for note in (clear_stale_postmaster(self.pgdata), prune_dead_handles(self.pgdata)):
                if note:
                    print(f"[strata] memory: {note}", flush=True)
            # cleanup_mode=None (2026-12-17 fix): an attacher-process exit must never stop
            # the cluster under the running server (the 04:49 incident: smart shutdown at
            # 04:49:20, Memory page dead until restart). Clean server shutdown still stops
            # it via close()'s srv.cleanup() below; a killed server leaves PG running and
            # the next boot simply reattaches - the lesser evil by far.
            try:
                self._srv = _ep.get_server(self.pgdata, cleanup_mode=None)
            except TypeError:
                self._srv = _ep.get_server(self.pgdata)
            self._uri = self._srv.get_uri()
        self.db_path = self.pgdata if self._srv is not None else f"{self._dbname}@cluster"
        # CREATE DATABASE cannot run inside a transaction, so the probe and the maker ride their
        # own autocommit connections; the store connection opens against the db either way.
        with psycopg.connect(self._uri, autocommit=True) as probe:
            have = probe.execute("select 1 from pg_database where datname = %s",
                                 (self._dbname,)).fetchone()
        if not have:
            with psycopg.connect(self._uri, autocommit=True) as maker:
                maker.execute('create database "%s"' % self._dbname)
        self.conn = psycopg.connect(self._uri, dbname=self._dbname)
        # ONE CLOCK, PRINTED AND FILTERED (audit 2026-11-07): the bounds in time_bound() read a bare
        # date as UTC midnight while psycopg renders timestamptz in the SESSION zone - on this box
        # America/Indiana/Indianapolis, UTC-5 - so a row said at 20:30 local on the 6th answered a
        # `?since=2026-11-07` asking and printed "when: 2026-11-06 20:30". The session now speaks UTC,
        # so the filter, the shelf row and the memory_search tool agree.
        self.conn.execute("set time zone 'UTC'")
        with self.lock:
            if not self.conn.execute("select 1 from pg_ts_config where cfgname = %s",
                                     (FTS_CFG,)).fetchone():
                self.conn.execute(f"create text search configuration {FTS_CFG} (parser = default)")
                self.conn.execute(
                    f"alter text search configuration {FTS_CFG} alter mapping for "
                    "word, asciiword, hword, hword_asciipart, hword_part, numword, asciihword "
                    "with english_stem")
                self.conn.commit()
            for stmt in _PG_DDL:
                self.conn.execute(stmt)
            self.conn.commit()
            # everos-port 0.4: the proposals quarantine table rides the same idempotent schema
            # open (its own module so tools/CLI can use the CRUD without a MemoryService).
            memory_proposals.ensure_schema(self.conn)
            # everos-port 1.1: the procedural side table, same additive law (a new empty table on
            # an old store; nothing existing moves). Tested on a store copy before first deploy.
            memory_procedural.ensure_schema(self.conn)
            row = self.conn.execute("select value from meta where key='version'").fetchone()
            if row is None:
                self.conn.execute("insert into meta values('version','1')")
                self.conn.commit()
            # THE STAMP IS WRITTEN BY THE SERVICE, NOT ONLY BY THE MIGRATOR (audit 2026-11-07):
            # tools/m4_embed.py picks its default model from meta.embedder_model, and before this
            # only serve/reembed.py wrote it - a fresh store with a 768-d embedder carried no stamp
            # and the backfill ran bge (384-d) into it, half the rows invisible to the cosine arm,
            # the pass reporting success.
            if self.embedder is not None and getattr(self.embedder, "model_name", None):
                self.conn.execute(
                    "insert into meta(key, value) values('embedder_model', %s)"
                    " on conflict (key) do update set value = excluded.value",
                    (str(self.embedder.model_name),))
                self.conn.commit()
            # M2 job 7 (the Zep/Graphiti pattern): a correction SUPERSEDES the fact it replaces -
            # invalid_at + superseded_by turn every overwrite into a version chain the review list
            # can walk, instead of a delete that loses the ledger. The runtime-migration law that
            # pragma table_info carried survives natively: information_schema is the discovery,
            # and a FRESH store passes every check because the DDL above already carries what the
            # migrations once patched in (timestamptz where SQLite had REAL, bigint where it had
            # INTEGER, jsonb where it had TEXT - the ADR-002 type answers).
            cols = {r[0] for r in self.conn.execute(
                "select column_name from information_schema.columns where table_name = 'memories'")}
            if "invalid_at" not in cols:
                self.conn.execute("alter table memories add column invalid_at timestamptz")
            if "superseded_by" not in cols:
                self.conn.execute("alter table memories add column superseded_by bigint")
            # PHASE 4.5 first column: the class axis (call number). '' = unclassified, and unclassified
            # is WILD by design - a fact nobody shelved still surfaces in unfiltered recall exactly as
            # before, so every byte of the pre-classification store keeps behaving identically. Only a
            # request that ASKS for a class prefix narrows to shelved rows; the default path never does.
            if "class" not in cols:
                self.conn.execute("alter table memories add column class text not null default ''")
            # THE PIN (2026-10-29, from the Mind survey's "pinning protects against automation"): a
            # row the human chose to keep. Every auto-retire path honors it and says so when it
            # declines; only an explicit act (op=pin off, op=forget, op=purge) moves a pinned row.
            # The links TABLE needs no branch here - _PG_DDL re-runs in full on every open, so a new
            # "create table if not exists" applies itself to an old store, which is exactly what the
            # law above means by "the DDL already carries what the migrations once patched in."
            if "pinned" not in cols:
                self.conn.execute("alter table memories add column"
                                  " pinned boolean not null default false")
            # The journal's own provenance: WHICH rows the server showed on that turn. request_state has
            # carried the list in ctx since the block existed and the turns table never kept it, which
            # is why "is this curated fact memory feeding on itself?" could not be answered at all -
            # the lexical audit in tools/m4_selffeed.py calls 42.6% of curated facts UNMATCHED because
            # paraphrase, not provenance, is all it can see. One nullable column and no backfill: rows
            # written before it keep NULL and stay attributable by turn_id alone, and the curation
            # loop's behaviour does not change until something asks for the column.
            tcols = {r[0] for r in self.conn.execute(
                "select column_name from information_schema.columns where table_name = 'turns'")}
            if "injected" not in tcols:
                self.conn.execute("alter table turns add column injected jsonb")
            # The embedder-swap column (2026-10-24): vectors are only comparable WITHIN one model,
            # and the venue A/B says a store will change embedders - so every vector now carries
            # the model that made it. Rows predating the column stay NULL and the matrix filter
            # keeps them only while their WIDTH matches the live embedder (bge's 384-d bytes are
            # meaningless against a 768-d query, and a mixed-width np.stack would take the whole
            # semantic arm down, not just the foreign rows). The migration is one nullable column,
            # no backfill: serve/reembed.py stamps what it rewrites.
            ecols = {r[0] for r in self.conn.execute(
                "select column_name from information_schema.columns where table_name = 'embeddings'")}
            if "model" not in ecols:
                self.conn.execute("alter table embeddings add column model text")
            # EVENT TIME ON THE EDGES (2026-11-24, Phase 3). `memories` is bi-temporal and `links`
            # carried one timestamp, so "what did we believe in October?" was answerable for the
            # claims and unanswerable for the relations — which is where `contradicts` lives, the
            # most time-bound thing in the store. Two nullable columns, no backfill: an edge
            # predating them reads as valid since `created_at`, which is true. Zep/Graphiti and
            # Hindsight carry the same pair, so a store that grows into a full bitemporal edge
            # graph grows into these. NOTE the migration law's caveat the comment above links
            # states loosely: `create table if not exists` re-runs in full, but it does not add a
            # COLUMN to a table that already exists — an old store needs the branch below.
            lcols = {r[0] for r in self.conn.execute(
                "select column_name from information_schema.columns where table_name = 'links'")}
            if "valid_at" not in lcols:
                self.conn.execute("alter table links add column valid_at timestamptz")
            if "invalid_at" not in lcols:
                self.conn.execute("alter table links add column invalid_at timestamptz")
            self.conn.commit()

    # ---- store ---------------------------------------------------------------

    def _reconnect(self) -> None:
        """Re-open the single store connection after an OperationalError (see _heals). The cluster
        is the box's own, so a fresh connect is the whole repair; the caches are keyed by stamps,
        not by the socket, so nothing else has to be re-made.

        2026-12-17 fix: if the CLUSTER itself is down (smart shutdown from a stray attacher
        cleanup - the 04:49 incident that left the Memory page dead), a bare connect just
        fails again forever. When this process owns the cluster handle, re-get_server first
        (which restarts the stopped postmaster), then connect."""
        with self.lock:
            try:
                self.conn.close()
            except Exception:
                pass
            if self._srv is not None:
                # get_server alone returns the CACHED handle without check­ing liveness
                # (measured 2026-12-17: the heal attempt left the cluster down) - clear the
                # stale-pid traps _startup clears, then force the postmaster back up.
                for note in (clear_stale_postmaster(self.pgdata),
                             prune_dead_handles(self.pgdata)):
                    if note:
                        print(f"[strata] memory: {note}", flush=True)
                ensure = getattr(self._srv, "ensure_postgres_running", None)
                if ensure is not None:
                    ensure()
                else:
                    try:
                        import embedded_postgres as _ep
                    except ImportError:
                        try:
                            import pixeltable_pgserver as _ep  # type: ignore
                        except ImportError:
                            _ep = None
                    if _ep is not None:
                        try:
                            self._srv = _ep.get_server(self.pgdata, cleanup_mode=None)
                        except TypeError:
                            self._srv = _ep.get_server(self.pgdata)
                self._uri = self._srv.get_uri()
            self.conn = psycopg.connect(self._uri, dbname=self._dbname)
            self.conn.execute("set time zone 'UTC'")

    @_heals
    def version(self) -> int:
        with self.lock:
            return int(self.conn.execute("select value from meta where key='version'").fetchone()[0])

    def _bump(self) -> None:
        self.conn.execute("update meta set value = cast(cast(value as integer) + 1 as text) where key='version'")

    def _execmany(self, sql: str, seq) -> None:
        """psycopg has no executemany ON THE CONNECTION (the sqlite3 module did) - the cursor
        does; one named twin so the four batch writers read the same way they always did."""
        with self.conn.cursor() as cur:
            cur.executemany(sql, seq)

    @staticmethod
    def _dt(epoch: float):
        """epoch seconds -> aware UTC datetime for timestamptz parameters. The API contract keeps
        EPOCH FLOATS everywhere (list/stats/export/search bounds, day_of, the freshness blend) -
        ADR-002's type upgrade is storage-only, converted at exactly this boundary."""
        return datetime.datetime.fromtimestamp(float(epoch), datetime.timezone.utc)

    @staticmethod
    def _ep(dt) -> float | None:
        """timestamptz (an aware datetime from psycopg) back to the epoch float every caller
        downstream already speaks."""
        return None if dt is None else dt.timestamp()


    @_heals
    def auto_classify(self, text: str) -> str:
        """Write-time sub-shelf minting (the user's ask, 2026-10-16: categories and cutters must
        grow as memories are made). The store's own law - "eyeball before you shelve; a false
        shelf HIDES a fact from every filtered request that stops asking for it" (50-group merge
        audit) - is honored by narrowing WHAT auto may do, not by gating every shelf on a human:

          * auto mints SUB-shelves only (Parent/CUTTER). The subtree law makes a wrong child
            survivable: a search on the parent still returns the row, and an unfiltered search
            always does. A wrong TOP shelf is what hides facts - top shelves stay human-gated
            (the m4_shelves propose path).
          * the cutter is the fact's entity token uppercased and cut to 5 chars, LCC-cutter
            style (Klornish-Reach -> FIC/KLORN), validated through class_name() so the address
            grammar can never be broken by a learned name;
          * a drawer opens on the SECOND mention: the entity must already appear in at least one
            active row, AND at least one of those neighbours must already carry a class - the new
            cutter inherits the parent its entity's family already lives under. An entity nobody
            has ever shelved stays wild, exactly as today;
          * cutter collisions do not hijack: if Parent/CUTTER already exists anchored to a
            different entity, this fact stays wild rather than joining a stranger's drawer;
          * AUTO_SHELF_CAP bounds taxonomy explosion - retired to None on the 2026-10-24 venue day
            (owner's ruling: a stress test that re-hits its own cap learns nothing new); 200 stays
            in git as the budget that once was, and the check short-circuits free past None.

        The learned taxonomy is STORE data (the shelves table: name, source, anchor), not code -
        a new category needs no deploy and no reboot, which is the whole point the Postgres port
        inherits (GIN over this table is then trivial). The neighbour lookup rides the store's own
        FTS index (tsvector/GIN since ADR-002, FTS5 before it - same exact-token law) - indexed
        from day one, after a dry run caught LIKE's substring
        ghosts shelving facts into drawers named by "judgment" and "official".
        """
        cands: list[str] = []
        seen: set[str] = set()
        for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{3,}", text):
            if w[0].isupper() and w.lower() not in STOP and w.lower() not in seen:
                seen.add(w.lower())
                cands.append(w)
        if not cands:
            # PATCH #1 (venue day 2026-10-24, owner's ruling): an entity-less fact that speaks of
            # itself is a PERSONAL fact - "I'm thinking of getting my car detailed soon" carries no
            # noun for a cutter to cut, and the stress census stranded 1,346 rows (12.3%, 98%
            # user-side) for want of a handle. Such a fact now stands with its family on the
            # human-gated USR top - REUSED only: a store without a USR shelf keeps its wild facts
            # wild, so "auto mints SUB-shelves, never new tops" still holds to the letter.
            if (set(norm_text(text).split()) & FIRST_PERSON
                    and self.conn.execute("select 1 from memories where class = 'USR' "
                                          "or class like 'USR/%' limit 1").fetchone()):
                return "USR"
            return ""
        now = time.time()
        with self.lock:
            if not self.conn.execute("select 1 from shelves limit 1").fetchone():
                self.conn.execute("insert into shelves(name, created_at, source) "
                                  "select distinct class, %s, 'seed' from memories where class != ''"
                                  " on conflict do nothing", (self._dt(now),))
                self.conn.commit()          # lazy seed: the table learns the shelves the store already has
            if AUTO_SHELF_CAP is not None and self.conn.execute(
                    "select count(*) from shelves where source='learned'").fetchone()[0] \
                    >= AUTO_SHELF_CAP:
                return ""                   # past the cap: propose, do not mint; None = no wall
            # RAREST SUBJECT WINS (docstring law, made real 2026-10-16 by the backfill's dry-run):
            # text order let a passing mention of the store's busiest entity (Strata: 77 wild rows)
            # outvote the fact's actual subject (cognee, longmemeval, onnx) - the drawer would have
            # been named after the visitor, not the house. Count neighbours per candidate first,
            # then try them least-mentioned first: the specific claim on the house wins.
            # NEIGHBOURS ARE EXACT TOKENS, found through the store's own FTS index (learned the
            # same dry-run day): LIKE %judge% counts "judgment" and %office% counts "offi-cial",
            # and those substring ghosts shelved measurement-protocol facts onto POL/JUDGE and
            # Cognee research onto POL/OFFIC. The phrase match (FTS5 then, to_tsquery now) is
            # exact-token AND indexed - it
            # fixes the false families and the scan-cost note in one move.
            counts: dict[str, list] = {}
            for w in cands:
                counts[w] = self.conn.execute(
                    f"select coalesce(m.class,'') from memories m,"
                    f" to_tsquery('{FTS_CFG}', %s) q"
                    " where m.ts @@ q and m.invalid_at is null",
                    ('"' + w.lower().replace('"', '""') + '"',)).fetchall()
            for w in sorted(cands, key=lambda w: (len(counts[w]), cands.index(w))):
                rows = counts[w]
                if not rows:
                    continue                                            # first mention: no drawer yet
                fulls = [r[0] for r in rows if "/" in r[0]]
                if fulls:
                    drawer: dict[str, int] = {}
                    for f in fulls:
                        drawer[f] = drawer.get(f, 0) + 1
                    top, n = max(drawer.items(), key=lambda kv: kv[1])
                    if n >= 2:
                        # REUSE BEFORE MINT (2026-10-17 audit): the entity's family already has
                        # a DRAWER with >= 2 rows in it - join it instead of naming a new cutter
                        # after a passing token (TECH/CALLN: one MCP-SDK fact minted a second
                        # drawer beside the 708-row TECH/MCP its sentence belonged to). ONE
                        # neighbour is not a family: the entity-named law still opens drawers on
                        # second mention (the FIC/KLORN test is that law, and the collision test
                        # proves a stranger's drawer must not hijack).
                        return top
                parents = [r[0].split("/")[0].split(".")[0] for r in rows if r[0]]
                if not parents:
                    continue                                            # family never shelved: stays wild
                parent = max(set(parents), key=parents.count)
                name = f"{parent}/{w[:5].upper()}"
                try:
                    name = class_name(name)
                except ValueError:
                    continue                                            # grammar refuses the address
                cur = self.conn.execute("insert into shelves values(%s,%s,%s,%s) on conflict do nothing",
                                        (name, self._dt(now), "learned", w.lower()))
                if cur.rowcount == 0:
                    anchor = self.conn.execute("select anchor from shelves where name=%s",
                                               (name,)).fetchone()
                    if not anchor or anchor[0] != w.lower():
                        continue                    # same cutter, different entity: do not hijack
                self.conn.commit()
                self._touched()                     # the version stamp moves with the taxonomy
                return name
        return ""


    @_heals
    def remember(self, text: str, scope: str = USER_SCOPE, source: str = "manual",
                 confidence: float | None = None, provenance: dict | None = None,
                 klass: str | None = None, guard: bool = True, exact: bool = True) -> dict:
        """Store one durable fact. An active row with the same normalized text and scope is updated instead
        of duplicated: the curation loop may propose the same thing many times. klass is the call number
        (class axis, PHASE 4.5): a re-learned fact never RE-SHELVES a row that already has one - the
        shelf is a decision, not a guess to be overwritten - but fills a shelf that is still empty.
        guard=False stands the SEMANTIC near-dupe verdict aside (the row is still embedded, and exact-text
        dedup still applies) for writes that must land complete: a benchmark haystack is evidence, not a
        set of proposals, and consolidation retires rows the gold map still points at - measured, 317
        oracle rows in lme_ scopes were superseded by the guard during one ingest with the embedder on.
        exact=False stands the EXACT-TEXT dedup aside too (the mirror of guard): the document index
        writes one row per chunk even when two files carry the same passage, because the provenance
        (file, offset) is the point - and skipping the scope-wide text scan is what keeps a 22k-chunk
        pass linear instead of scanning every text in the scope once per chunk. With no `same`
        candidates the semantic guard has nothing to compare, so it stands aside as well."""
        text = " ".join(str(text).split())
        if not text:
            raise ValueError("memory text is empty")
        if len(text) > 4000:
            raise ValueError("memory text is over 4000 characters - split it into separate facts")
        scope = scope_name(scope, USER_SCOPE)
        klass = class_name(klass) if klass else ""
        if not klass and self.auto_shelve:
            # the auto-shelver only fills in what the caller did NOT name: a caller that named a
            # class (the sweep's keyword map, a human op=remember, correct()) always wins.
            klass = self.auto_classify(text)
        conf = 0.8 if confidence is None else max(0.0, min(1.0, float(confidence)))
        now = time.time()
        # PHASE 4: embed OUTSIDE the lock (~5 ms CPU per note) so writes never serialize on the
        # model; the blob rides the same commit as the row, so a crash leaves a row without a
        # vector (honest: it stays recallable by bm25) - tools/m4_embed.py closes those gaps.
        vec = self.embedder.embed_docs([text])[0] if self.embedder is not None else None
        with self.lock:
            # the do-not-record veto (everos-port 0.5): checked for every write path that ends in
            # remember() - a refused fact can never be re-stored or resurface.
            if self.conn.execute("select 1 from do_not_record where fp = %s",
                                 (memory_gate.fingerprint(text),)).fetchone():
                self.conn.commit()
                raise ValueError("this text is on the user's do-not-record list")
            if exact:
                same = self.conn.execute(
                    "select id, text, class from memories where invalid_at is null"
                    " and " + DOC_FACT_SQL).fetchall()   # every scope:
                hit = next((r for r in same if norm_text(r[1]) == norm_text(text)), None)
            else:
                same, hit = [], None      # the document index: every chunk keeps its own row
            if hit:
                self.conn.execute(
                    "update memories set updated_at=%s, confidence=greatest(confidence,%s), class=%s where id=%s",
                    (self._dt(now), conf, hit[2] or klass, hit[0]))
                if vec is not None:   # text unchanged, but the row may predate the embedder
                    self.conn.execute(
                        "insert into embeddings(id, vec, model) values(%s,%s,%s)"
                        " on conflict (id) do nothing",
                        (hit[0], vec.tobytes(), getattr(self.embedder, "model_name", "unknown")))
                self.conn.commit()
                self._touched()      # stamp-only exit: the text did not move, so no cart goes
                self._vdirty = True  # stale here - a dedupe must not force a re-mint (S3 law)
                self._dedupe_amend()        # the text is unchanged: only the stamp moves
                return {"id": hit[0], "deduped": True}
            # PHASE 4 write-time near-dupe guard (embedder ON only; embedder OFF never gets here,
            # so the shipped write path is byte-identical). The curation loop re-derives the same
            # fact in new words every sweep - one username policy landed as 57 rows in two days, and
            # exact-text dedup cannot see any of them. Cosine FINDS the candidates; the DECISION is
            # the merge tool's v3 law, unchanged (see _semantic_dupe). guard=False: the write must
            # land as written (benchmark ingest) - the vector is still stored, only the verdict stands aside.
            supersede: int | None = None
            about: int | None = None      # a relation, not a verdict about the text
            supersede_held = False        # set when a PIN blocked the automatic retirement
            if vec is not None and guard:
                verdict = self._semantic_dupe(text, same, vec)
                if verdict and verdict[0] == "suppress":
                    # THE OBSERVATION RUNG (item 5, 2026-11-24): the carrier is the belief, this
                    # restatement is a PROVING saying. A counter says "a near-dupe arrived"; a set
                    # of turn ids says "the user said this on these exchanges", which is the
                    # difference between a belief the harvest inferred once and one the person
                    # repeated five times — the same `proof_weight` prices, on better evidence.
                    self.conn.execute(
                        "update memories set updated_at=%s, confidence=greatest(confidence,%s), "
                        "class=coalesce(nullif(class,''),%s), "
                        "provenance=jsonb_set(coalesce(provenance,'{}'::jsonb),'{proof}',"
                        " to_jsonb(coalesce((provenance->>'proof')::int,1) + 1)) where id=%s",
                        (self._dt(now), conf, klass, verdict[1]))
                    self.conn.execute(
                        "insert into embeddings(id, vec, model) values(%s,%s,%s)"
                        " on conflict (id) do nothing",
                        (verdict[1], vec.tobytes(), getattr(self.embedder, "model_name", "unknown")))
                    self.conn.commit()
                    self._touched()         # stamp-only exit: the carrier's text stands, so no
                    self._vdirty = True     # cart stale-mark (same S3 law as the exact dedup)
                    self._dedupe_amend()    # the carrier's text is unchanged: only the stamp moves
                    return {"id": verdict[1], "deduped": "semantic"}
                if verdict and verdict[0] == "supersede":
                    supersede = verdict[1]
                if verdict and verdict[0] == "about":
                    about = verdict[1]
            prov = dict(provenance) if provenance else {}
            if supersede:      # audit 09 finding 3 (Grok): the core supersede path kept only the
                prior = next((r[1] for r in same if r[0] == supersede), "")   # chain pointer, while
                # the sweep's amend path rewrites the survivor's TEXT. The mechanical carry below
                # satisfies "the newer row carries the older fact's history" STRUCTURALLY - the prior
                # words ride the survivor's own provenance - with no engine call at write time and
                # the text untouched, so norm_text dedup and the byte-stable recall block are
                # unchanged. The full narrative amend stays the sweep's async job (the ask isn't free).
                prov.setdefault("supersedes", {"id": supersede, "prior_text": prior[:300]})
            new_id = self.conn.execute(
                "insert into memories(scope,text,source,provenance,confidence,created_at,updated_at,class)"
                " values(%s,%s,%s,%s,%s,%s,%s,%s) returning id",
                (scope, text, str(source)[:40],
                 Jsonb(prov) if prov else None,
                 conf, self._dt(now), self._dt(now), klass)).fetchone()[0]
            if vec is not None:
                self.conn.execute(
                    "insert into embeddings(id, vec, model) values(%s,%s,%s)"
                    " on conflict (id) do update set vec = excluded.vec, model = excluded.model",
                    (new_id, vec.tobytes(), getattr(self.embedder, "model_name", "unknown")))
                if supersede:      # the richer phrasing wins: the older row retires pointing at it,
                    self.conn.execute(       # the Zep chain stays intact - nothing is deleted (invalidate
                        "update memories set invalid_at=%s, superseded_by=%s, updated_at=%s"
                        " where id=%s and invalid_at is null and not pinned",   # is the same op), and
                        (self._dt(now), new_id, self._dt(now), supersede))   # a PINNED row refuses,
                    held = self.conn.execute(          # like every other automatic retire path, and
                        "select pinned and invalid_at is null from memories where id = %s",  # says so
                        (supersede,)).fetchone()       # below instead of burying the fact quietly
                    supersede_held = bool(held and held[0])
            if about:
                # THE RELATION, recorded while the comparison is still in memory (2026-10-29, the
                # Mind lifecycle: "do this while the context is fresh. A link added later is still
                # useful, but the reasoning is easier to recover when it is recorded at write time").
                # ON CONFLICT DO NOTHING: the automatic writer may PROPOSE an edge, it may never
                # relabel one a human signed - a sweep must not be able to turn "contradicts" into
                # "about" by arriving second. Stated honestly, the clause is DEFENSIVE rather than
                # load-bearing: new_id was born this instant, so the pair is always fresh and the
                # conflict only arrives if a caller links a row it did not just create.
                self.conn.execute(
                    "insert into links(a_id,b_id,kind,created_at) values(%s,%s,'about',%s)"
                    " on conflict (a_id,b_id) do nothing", (new_id, about, self._dt(now)))
            evicted: list[int] = []
            cap = self._fact_cap()
            if cap:
                # the budget line: over the FACT cap, the worst NEVER-RECALLED facts go first
                # (lowest confidence, then oldest) - a fact the recall has served is never deleted
                # without a human. The row just written is exempt: an eviction that eats its own
                # input makes the store a sieve. DOC chunks are NOT facts and are never counted or
                # evicted here (everos-port 0.6, 2026-12-16: the old count included 33,475 doc rows).
                # Audit 09 finding 1 (Grok, 2026-10-18): eviction stamps invalid_at (never DELETE),
                # so the culled text stays walkable forever and the vector goes with the recall.
                # The taboo lane's durability law (item 4, 2026-10-23): a never-recalled prohibition
                # is LAST OUT, ordered after ordinary zero-hits rows, not exempt.
                n = self.conn.execute("select count(*) from memories where invalid_at is null"
                                      " and source not like %s", ("doc-index%",)).fetchone()[0]
                over = n - cap
                if over > 0:
                    gone = self.conn.execute(
                        "select id from memories where hits=0 and invalid_at is null and id != %s"
                        " and not pinned and source not like %s"
                        " order by (coalesce(provenance->>'lane','') = 'taboo') asc,"
                        " confidence asc, created_at asc limit %s",
                        (new_id, "doc-index%", over)).fetchall()
                    if gone:
                        self._execmany("update memories set invalid_at=%s, updated_at=%s"
                                       " where id = %s and invalid_at is null",
                                       [(self._dt(now), self._dt(now), g[0]) for g in gone])
                        self._execmany("delete from embeddings where id = %s",
                                       [(g[0],) for g in gone])
                        evicted = [g[0] for g in gone]
                # DERIVED SHARE CAP (everos-port 0.6): a derived (curation-%) fact may fill at most
                # derived_share_cap of the fact budget. Over that share, the worst never-recalled
                # derived facts are retired (same invalid_at law, pinned rows refuse, the new row
                # is exempt); stated rows are never touched by this cap.
                if self.derived_share_cap > 0 and str(source).startswith("curation-"):
                    allowed = int(cap * self.derived_share_cap)
                    nd = self.conn.execute(
                        "select count(*) from memories where invalid_at is null and source like %s",
                        ("curation-%",)).fetchone()[0]
                    over_d = nd - allowed
                    if over_d > 0:
                        gone_d = self.conn.execute(
                            "select id from memories where hits=0 and invalid_at is null and id != %s"
                            " and not pinned and source like %s"
                            " order by confidence asc, created_at asc limit %s",
                            (new_id, "curation-%", over_d)).fetchall()
                        if gone_d:
                            ids_d = [g[0] for g in gone_d]
                            self._execmany("update memories set invalid_at=%s, updated_at=%s"
                                           " where id = %s and invalid_at is null",
                                           [(self._dt(now), self._dt(now), g) for g in ids_d])
                            self._execmany("delete from embeddings where id = %s",
                                           [(g,) for g in ids_d])
                            evicted += ids_d
            self._bump()
            self.conn.commit()
            self._touched((new_id,) + ((supersede,) if supersede else ()) + tuple(evicted),
                          "remember")
            self._vdirty = True
            # the token table folds this write in instead of rebuilding (see _dedupe_amend): a
            # superseded row leaves the active set, an eviction retires one, and the new row joins it.
            self._dedupe_amend(added=[(new_id, set(norm_text(text).split()))],
                               retired=([supersede] if supersede else []) + evicted)
            # THE QUEUE IS FED BY THE WRITE, not by the clerk: a hand-written row that opens a new
            # cutter is as much a proposal as a harvested one (item 10, 2026-11-24). Fire-and-forget
            # by design — a proposal that fails cannot cost the write.
            if klass and "/" in str(klass):
                try:
                    self.propose_shelf(str(klass), note=str(source or ""))
                except Exception:                                   # noqa: BLE001 - a proposal
                    pass    # cannot cost the write it rides on
            out = {"id": new_id, "deduped": False}
            if about:
                out["about"] = about          # the relation the store recorded on its own
            if supersede_held:
                # announced, never silent: the sweep's richer fact LANDED and the pinned row stayed
                # live beside it. Two live rows that disagree is a state a human should see, not one
                # the store resolves by arrival order.
                out["pin_held"] = supersede
            if supersede:
                out["superseded"] = supersede
            if evicted:
                out["evicted"] = evicted
            return out

    def _semantic_dupe(self, text: str, same, vec) -> tuple | None:
        """The write-time near-dupe DECISION, only reached when an embedder is configured. Cosine
        PROPOSES and nothing more: measured 2026-10-14 on the store that had just grown 57 rows of
        one username policy over two sweeps, a duplicate family's own self-similarity runs 0.59 to
        0.92 (median 0.889), while DIFFERENT facts wearing shared boilerplate sit at 0.95-1.00
        ("KCMI is licensed to Terrytown" beside "KZKX is licensed to Seward"). Any single cosine bar
        therefore either merges distinct facts or misses real duplicates - so the verdict is the
        merge tool's v3 law, the one that survived the round-3 data loss: a rare-token SUBJECT one
        side names and the other never mentions vetoes the merge, and the carrier's rare-token
        PAYLOAD must contain the other side's.

        Four verdicts, and the fourth is new (2026-10-29, the Mind survey's "knowing is relating").
        'suppress' when an active row already says everything this text says
        (rare-token containment), OR when the two are one fact with drifted wording - decided by the
        READ path's own near-dupe bar, token Jaccard >= 0.75 (measured on this store 2026-10-12),
        because a row the block would collapse into its neighbour anyway costs nothing to skip, and
        skipping is what stopped one policy becoming 57 rows; 'supersede' when this text says
        everything an active row says plus its own detail (the richer row lands, the older retires
        into the version chain - never deleted); 'about' when a candidate was compared and survived -
        similar enough to be worth relating, distinct enough that both rows keep their slot - which
        is the store recording a RELATION instead of recording nothing, and the one edge this fork can
        write automatically because the comparison already happened. The caller treats 'about' as a
        plain insert plus a link, never as a verdict about the text.
        The subject rule is checked FIRST, above every bar: it is what keeps "KCMI is licensed
        to Terrytown" from folding into "KZKX is licensed to Seward" (Jaccard 7/11 = 0.64, and the
        distinct-facts control both laws are measured against). Candidates are every active
        NON-DOC row, in every scope (the wall came down 2026-11-06: the census found nine
        exact-text pairs riding `user` beside `default` - one fact, two rows, both served in
        the same block); the floor is 0.85 (the family's measured
        25th percentile) and at most the best 8 are
        tested, so a write costs one cached matrix read plus a handful of payload computations - it
        never scans every text in the store. The bar is the merge tool's UNCAPPED relative one
        (stricter than the read path's capped 5, and stricter is the safe direction: a missed merge
        costs one slot, a false one hides a fact)."""
        meta = self._vec_matrix()     # the read path's cached whole-store matrix (2026-11-06:
        if meta is None:              # the candidate set crossed the scope wall - the census
            return None               # found one fact riding two scopes as two rows, and the
        sims = meta["mat"] @ vec      # block shows them side by side, so the guard must see both
        tab = self._dedupe_tables()
        df = tab["df"]
        # Capped (audit F5, 2026-11-03): the bar was max(3, rows//50), so the doc shelf drove it
        # 3 -> 716. A payload of "every token with df <= 716" is nearly the whole token set, so
        # two distinct chunks sharing the Gutenberg boilerplate collapse on write. The read path
        # caps at 5; the write path stays stricter (the docstring's law: a missed merge costs a
        # slot, a false one hides a fact) but bounded - 8 is the ceiling, and small stores are
        # byte-identical (rows//50 < 8 until 400 rows).
        bar = min(8, max(3, len(tab["toks"]) // 50))
        cand = []
        for rid, rtext, _rclass in same:
            n = meta["ix"].get(rid)
            if n is None:
                continue                                # a row predating the embedder: no vector to compare
            c = float(sims[n])
            if c >= self.cluster_merge_cos:
                cand.append((c, rid, rtext))
        if not cand:
            return None
        cand.sort(reverse=True)
        t_new = {t for t in norm_text(text).split() if t not in STOP}
        p_new = frozenset(t for t in t_new if df.get(t, 0) <= bar)
        u_new = {t for t in t_new if df.get(t, 0) <= 3}   # the tool's subject rule: df<=3 is a name
        # STOP-excluded on both sides, which the merge tool does NOT do and this guard does: the
        # first live run vetoed a true duplicate over the word "with" (df 1 in a 209-row test store),
        # and a connective is not a subject. Content words only - the veto exists to protect NAMES.
        about: int | None = None      # the first candidate that turned out to be a DIFFERENT fact
        for _c, rid, rtext in cand[:8]:
            t_ex = {t for t in norm_text(rtext).split() if t not in STOP}
            p_ex = frozenset(t for t in t_ex if df.get(t, 0) <= bar)
            u_ex = {t for t in t_ex if df.get(t, 0) <= 3}
            # 1. the round-3 rule, first: a rare SUBJECT the carrier never mentions is a different
            #    fact, whatever the distance says. The new row may still SUPERSEDE the old one (it
            #    carries everything the old one says, plus its own subject) - that is the survivor
            #    law - but it never folds into it.
            if u_new - t_ex:
                if not (u_ex - t_new) and p_ex <= p_new:
                    return ("supersede", rid)
                if about is None:
                    about = rid       # compared, similar, distinct: a relation worth recording
                continue
            # 2. the carrier already says everything this text says (rare-token containment): the
            #    insert would be a second copy of one fact, so the row is refreshed instead.
            if p_new <= p_ex:
                return ("suppress", rid)
            # 3. same fact, drifted wording: the READ path's near-dupe bar (token Jaccard >= 0.75,
            #    measured on this store 2026-10-12) decides here too - a row the block would
            #    collapse into its neighbour anyway costs nothing to skip, and skipping is what
            #    stopped one policy becoming 57 rows. The bar runs on CONTENT tokens (stop words
            #    out), and the distinct-facts control clears it either way: "KCMI is licensed to
            #    Terrytown" beside "KZKX is licensed to Seward" scores 4/8 = 0.50 here, 0.64 with
            #    the connectives left in - both far under 0.75, exactly as at recall.
            union = t_new | t_ex
            if union and len(t_new & t_ex) >= self.cluster_jaccard * len(union):
                return ("suppress", rid)
            # 4. this text says everything the carrier says (and adds its own detail): the richer
            #    row wins, the older one retires into the version chain.
            if p_ex <= p_new:
                return ("supersede", rid)
            if about is None:
                about = rid           # compared, similar, and neither one contains the other
        return ("about", about) if about is not None else None

    @_heals
    def is_do_not_record(self, text: str) -> bool:
        """True when this text's normalized fingerprint is on the user's do-not-record list
        (everos-port 0.5): a rephrase differing only in case/punctuation still matches."""
        fp = memory_gate.fingerprint(text)
        if not fp:
            return False
        with self.lock, _rollback_on_error(self.conn):
            row = self.conn.execute("select 1 from do_not_record where fp = %s", (fp,)).fetchone()
            self.conn.commit()
        return row is not None

    def do_not_record(self, text: str) -> dict:
        """The user's 'do not record this' veto (everos-port 0.5): store the normalized text
        hash, retire any active fact with the same fingerprint, and make every later write path
        (remember, memory_remember, propose, promote) refuse it. The hash is the only record -
        the text itself is never stored here."""
        text = " ".join(str(text or "").split())
        if not text:
            raise ValueError("do_not_record requires non-empty text")
        fp = memory_gate.fingerprint(text)
        with self.lock:
            cur = self.conn.execute(
                "insert into do_not_record(fp) values(%s) on conflict (fp) do nothing", (fp,))
            recorded = cur.rowcount > 0
            rows = self.conn.execute(
                "select id, text from memories where invalid_at is null and " + DOC_FACT_SQL).fetchall()
            self.conn.commit()
        hits = [int(r[0]) for r in rows if memory_gate.fingerprint(r[1]) == fp]
        retired = []
        for mid in hits:
            if self.invalidate(mid, force=True):
                retired.append(mid)
        return {"fingerprint": fp, "recorded": recorded, "retired": retired}

    def forget(self, memory_id: int, reason: str = "") -> bool:
        """The honest forget (audit 09 finding 2, Grok Q2 split, 2026-10-18): op=forget used
        to hard-DELETE - explicit on the surface, but it left no record of WHAT was removed.
        It is now a tombstone: the same invalid_at stamp invalidate() sets, plus a "forgotten"
        record (reason + timestamp) merged into the row's provenance; the vector goes with the
        recall (the owner's dead-weight ruling, see invalidate). The hard-delete primitive did
        not die - it is purge() below, which cannot run without a reason and records the
        victim in the purges ledger before it kills. Nothing leaves the store silently either
        way; the difference is how much of the ledger survives."""
        with self.lock:
            gone = self.conn.execute(
                "update memories set invalid_at=%s, updated_at=%s,"
                " provenance=coalesce(provenance,'{}'::jsonb)||%s::jsonb"
                " where id=%s and invalid_at is null",
                (self._dt(time.time()), self._dt(time.time()),
                 Jsonb({"forgotten": {"reason": str(reason or ""), "ts": time.time()}}),
                 int(memory_id)))
            self.conn.execute("delete from embeddings where id = %s", (int(memory_id),))
            self._bump()
            self.conn.commit()
            self._touched((int(memory_id),), "forget")
            self._vdirty = True
            return gone.rowcount > 0

    @_heals
    def purge(self, memory_id: int, reason: str, actor: str = "api") -> bool:
        """The hard-delete primitive (Grok Q2): legal ONLY with a non-empty reason, and it
        inserts {mem_id, sha256 of the full text, text head 200, reason, actor, ts} into the
        purges ledger BEFORE the DELETE, so even the one verb that erases the row leaves the
        removed content recoverable to a fingerprint plus a 200-char head. The webui and the
        sweep never call this - it is the operator path (server op=purge, 400 without reason)."""
        reason = str(reason or "").strip()
        if not reason:
            raise ValueError("purge requires a non-empty reason - nothing leaves the store silently")
        with self.lock:
            row = self.conn.execute("select text from memories where id = %s",
                                    (int(memory_id),)).fetchone()
            if row is None:
                return False
            self.conn.execute(
                "insert into purges(mem_id,text_hash,text_head,reason,actor,ts)"
                " values(%s,%s,%s,%s,%s,%s)",
                (int(memory_id),
                 hashlib.sha256(row[0].encode("utf-8", "replace")).hexdigest(),
                 row[0][:200], reason[:300], str(actor or "api")[:40], self._dt(time.time())))
            self.conn.execute("delete from memories where id = %s", (int(memory_id),))
            self.conn.execute("delete from embeddings where id = %s", (int(memory_id),))
            self._bump()
            self.conn.commit()
            self._touched((int(memory_id),), "purge")
            self._vdirty = True
            return True

    @_heals
    def invalidate(self, memory_id: int, by_id: int | None = None,
                   force: bool = False) -> bool:
        """Take a fact out of recall WITHOUT deleting it: invalid_at marks when the store stopped
        trusting it, superseded_by points at the fact that replaced it (the version chain). Search,
        recall and the budget see only active rows; the review list and any as-of query can still
        walk the history - the honest-ledger rule the merge deletes quietly broke.

        THE PIN (2026-10-29): a row the human pinned refuses to be retired by automation, and the
        harvest's correction, the cosine law arm and m7's cluster retirement are all automation.
        The refusal is recorded on the row (provenance.pin_held) rather than only returned, because
        the caller that asked is a sweep log line and logs rotate; the row is where the next reader
        looks. force=True is the human override - the verb the person types, not the rule that runs."""
        mid = int(memory_id)
        with self.lock:
            r = self.conn.execute(
                "update memories set invalid_at=%s, superseded_by=%s, updated_at=%s"
                " where id=%s and invalid_at is null" + ("" if force else " and not pinned"),
                (self._dt(time.time()), int(by_id) if by_id else None,
                 self._dt(time.time()), mid))
            retired = r.rowcount > 0
            if not retired:
                # Nothing moved. Two different reasons look identical from the rowcount - the row was
                # ALREADY retired, or it is PINNED and would not move - and they need different
                # handling, because a pinned row is still LIVE and a retired row is not.
                row = self.conn.execute("select pinned, invalid_at is null from memories where id = %s",
                                        (mid,)).fetchone()
                if row and row[0] and row[1]:
                    self.conn.execute(
                        "update memories set provenance=coalesce(provenance,'{}'::jsonb)||%s::jsonb"
                        " where id = %s",
                        (Jsonb({"pin_held": {"ts": time.time(),
                                             "by_id": int(by_id) if by_id else None}}), mid))
                    self._bump()
                    self.conn.commit()
                    # The vector STAYS. v2.1's dead-weight ruling retires the vector with the recall,
                    # and a refused pin means the recall did not move: deleting here would strip the
                    # cosine arm of a fact that is still standing in front of the model.
                    return False
            # the vector goes with the recall (v2.1, the owner's dead-weight ruling 2026-10-17):
            # search, recall, budget and the similarity matrix all filter on active rows, and no
            # path un-invalidates - a vector on a retired row is never read again, and 943 of
            # them proved it (half the table, accumulating silently since the first merge). The
            # row and its text stay: the honest ledger is the TEXT, and a re-minted near-duplicate
            # gets a fresh vector anyway.
            self.conn.execute("delete from embeddings where id = %s", (mid,))
            self._bump()
            self.conn.commit()
            self._touched((mid,), "invalidate")
            self._vdirty = True       # same law as classify: the matrix holds ONLY active rows, so
            # an invalidate that does not dirty it leaves the cosine arm offering a superseded fact
            # (its fetch by id does not re-check invalid_at). correct() inherits this fix.
            return retired

    @_heals
    def correct(self, text: str, old_id: int, scope: str = USER_SCOPE, source: str = "manual",
                confidence: float | None = None, provenance: dict | None = None,
                klass: str | None = None) -> dict:
        """One step, Zep-style: the new fact lands, the old one is invalidated pointing at it.
        An unknown old_id still stores the new fact (a correction of a forgotten fact is a fill).
        A correction never re-shelves its fact (PHASE 4.5): with no class given, the replacement
        inherits the shelf of the row it supersedes - the correction is about the same subject, so
        it belongs on the same shelf, and a fix that drifted classes would hide itself from exactly
        the conversations that need it."""
        if klass is None:
            with self.lock:
                old = self.conn.execute("select class from memories where id = %s",
                                        (int(old_id),)).fetchone()
                self.conn.commit()
            klass = old[0] if old and old[0] else None
        new = self.remember(text, scope=scope, source=source, confidence=confidence,
                            provenance=provenance, klass=klass)
        if new.get("deduped") and new.get("id") != int(old_id):
            # THE AMENDMENT LANDS (audit 2026-11-07). The sweep pays one engine ask to write the
            # survivor's trail sentence ("X, superseding Y (was: Z)"); the write guard then compared
            # that sentence to the store, found a >=75% twin in a THIRD row, and answered
            # {"id": carrier, "deduped": "semantic"} - so the chain pointed at the carrier's older
            # wording and the trail was never stored, while the sweep's journal recorded it as
            # landed. A correction is the one write whose text was chosen on purpose: write it whole.
            landed = self.remember(text, scope=scope, source=source, confidence=confidence,
                                   provenance=provenance, klass=klass, guard=False, exact=False)
            if landed.get("id"):
                new = landed
                new["amended"] = True
        if new.get("id") == int(old_id):
            # the write-path dedup suppressed this correction INTO the very row it replaces (>=75%
            # token overlap): the new text added nothing the carrier lacks, so the old row IS the
            # survivor - invalidating it by itself would bury a live fact under a self-pointer
            # (measured 2026-10-17: the owner's-name row against the richer username row, scar 461).
            new["invalidated"] = None
            return new
        if not self.invalidate(old_id, by_id=new["id"]):
            # THE PIN, announced (2026-10-29): the new fact still lands - it is true on its own -
            # but the row the human chose to keep stays in recall beside it. Reporting
            # "invalidated: <old>" here would have been a lie, and reporting nothing at all would
            # have been the silent skip this fork already got audited for twice.
            with self.lock:
                held = self.conn.execute(
                    "select pinned and invalid_at is null from memories where id = %s",
                    (int(old_id),)).fetchone()
                self.conn.commit()
            if held and held[0]:
                new["invalidated"] = None
                new["pin_held"] = int(old_id)
                return new
        new["invalidated"] = int(old_id)
        return new

    # ---- procedural writes (everos-port 1.2/1.3, 2026-12-16) ----------------------------
    # A CASE/SKILL row is an ordinary memories row (class CASE/SKILL, searchable by every
    # existing arm) PLUS one procedural side row. The write paths below validate BEFORE the
    # memory write so a refused case never orphans a bare CASE row with no side table, and
    # they never attach a side row to a dedupe carrier that is not itself a case/skill: a
    # semantic dedupe into an ordinary fact returns procedural_attached=False instead of
    # dressing that fact in case fields its text does not carry.

    @staticmethod
    def _proc_clean(text) -> str:
        return " ".join(memory_procedural.sanitize_case_text(str(text or "")).split())

    def _proc_carrier_ok(self, memory_id: int, kind: str, text: str) -> bool:
        with self.lock, _rollback_on_error(self.conn):
            row = self.conn.execute(
                "select class, text from memories where id = %s and invalid_at is null",
                (int(memory_id),)).fetchone()
            self.conn.commit()
        if row is None:
            return False
        if (row[0] or "").split("/", 1)[0].upper() != kind.upper():
            return False
        return norm_text(row[1]) == norm_text(text)

    @_heals
    def remember_case(self, *, scope: str = USER_SCOPE, source: str = "manual",
                      confidence: float | None = None, provenance: dict | None = None,
                      task_intent: str = "", outcome: str = "", approach: str = "",
                      key_insight: str = "", quality: float = 0.5, maturity: float = 0.6,
                      verified: bool = False, evidence: dict | None = None,
                      file_refs=(), git_sha: str = "", guard: bool = True,
                      exact: bool = True, gate_source: str = "") -> dict:
        """Store one worked case: a CASE memory row plus its procedural side row (Phase 1.2).

        task_intent + outcome are required and validated BEFORE anything is written. The
        searchable text is case_text()'s canonical shape; the side row carries the structured
        fields, the evidence, and the verified verdict (evidence-derived only - see
        memory_procedural.upsert). Think/tool noise is stripped from the FIELDS here; the
        raw turns that evidence a case stay untouched in the journal.

        arc-controller Phase 1.5: when case_gate_enabled and a decision model is
        present AND the caller supplies gate_source (the conversation the case
        claims to summarize), goal_status + supported gate the write HERE too -
        direct remember_case callers (distillation lanes) no longer bypass the
        gate tool_remember always had. No source / no model: fail open, exactly
        as every other decision gate. tool_remember pre-gates itself and passes
        no gate_source, so its writes are judged once, not twice."""
        clean = {k: self._proc_clean(v) for k, v in
                 (("task_intent", task_intent), ("outcome", outcome),
                  ("approach", approach), ("key_insight", key_insight))}
        if not clean["task_intent"] or not clean["outcome"]:
            raise ValueError("a case requires non-empty task_intent and outcome")
        text = memory_procedural.case_text(clean["task_intent"], clean["outcome"],
                                           clean["approach"], clean["key_insight"])
        if self.case_gate_enabled and gate_source:
            _dec = getattr(self, "decision", None)
            if _dec is not None:
                try:
                    _sup = _dec.supported(gate_source, text) if hasattr(_dec, "supported") else None
                    _gs = _dec.choice("goal_status", {"message": text}) if hasattr(_dec, "choice") else None
                except Exception:  # noqa: BLE001 - fail open like every gate
                    _sup, _gs = None, None
                if _sup is not None and _sup < 0.5:
                    raise ValueError(
                        f"CASE gate: summary not supported by the conversation ({_sup:.2f})")
                if _gs is not None and str(_gs.get("choice", "")).lower() \
                        in ("not_met", "failed", "blocked", "not met"):
                    raise ValueError(
                        "CASE gate: goal_status reads not met - a CASE records met/partly-met work only")
        prov = dict(provenance or {})
        prov.setdefault("procedural_kind", "case")
        out = self.remember(text, scope=scope, source=source, confidence=confidence,
                            provenance=prov, klass="CASE", guard=guard, exact=exact)
        if not self._proc_carrier_ok(out["id"], "case", text):
            return {**out, "procedural_attached": False,
                    "error": "deduped into a row that is not this case - no side row attached"}
        side = memory_procedural.upsert(
            self.conn, memory_id=out["id"], kind="case", **clean, quality=quality,
            maturity=maturity, verified=verified, evidence=evidence,
            file_refs=file_refs, git_sha=git_sha)
        return {**out, "procedural": side, "procedural_attached": True}

    @_heals
    def remember_skill(self, *, scope: str = USER_SCOPE, source: str = "manual",
                       confidence: float | None = None, provenance: dict | None = None,
                       name: str = "", description: str = "", trigger: str = "",
                       steps=(), key_insight: str = "", cluster_key: str = "",
                       source_ids=(), quality: float = 0.5, maturity: float = 0.6,
                       verified: bool = False, evidence: dict | None = None,
                       file_refs=(), git_sha: str = "", guard: bool = True,
                       exact: bool = True) -> dict:
        """Store one skill, idempotent by cluster_key (Phase 1.3): a skill distilled from the
        same source cases UPDATES (via correct(), so the version chain shows the rename/edit)
        and never duplicates. Renaming a skill keeps its cluster_key because the key names the
        source cases + scope, not the title. name/trigger/at-least-one-step are required and
        validated before any write, for the same orphan reason as remember_case."""
        clean_name, clean_desc, clean_trigger = (self._proc_clean(x) for x in (name, description, trigger))
        raw_steps = steps.splitlines() if isinstance(steps, str) else list(steps or ())
        clean_steps = [s for s in (self._proc_clean(s) for s in raw_steps) if s]
        if not clean_name or not clean_trigger or not clean_steps:
            raise ValueError("a skill requires a name, a trigger (WHEN), and at least one step")
        key = (cluster_key or "").strip()
        if not key and source_ids:
            key = memory_procedural.cluster_key(scope_name(scope, USER_SCOPE), source_ids)
        text = memory_procedural.skill_text(clean_name, clean_desc, clean_trigger, clean_steps,
                                            self._proc_clean(key_insight))
        prov = dict(provenance or {})
        prov.setdefault("procedural_kind", "skill")
        existing = memory_procedural.by_cluster(self.conn, key, "skill") if key else None
        updated = existing is not None
        if existing:
            out = self.correct(text, int(existing["memory_id"]), scope=scope, source=source,
                               confidence=confidence, provenance=prov, klass="SKILL")
        else:
            out = self.remember(text, scope=scope, source=source, confidence=confidence,
                                provenance=prov, klass="SKILL", guard=guard, exact=exact)
        if not self._proc_carrier_ok(out["id"], "skill", text):
            return {**out, "procedural_attached": False, "cluster_key": key, "updated": updated,
                    "error": "deduped into a row that is not this skill - no side row attached"}
        side = memory_procedural.upsert(
            self.conn, memory_id=out["id"], kind="skill", cluster_key=key,
            task_intent=clean_name, approach="; ".join(clean_steps), outcome="",
            key_insight=self._proc_clean(key_insight), quality=quality, maturity=maturity,
            source_ids=source_ids, verified=verified, evidence=evidence,
            file_refs=file_refs, git_sha=git_sha)
        return {**out, "procedural": side, "procedural_attached": True,
                "cluster_key": key, "updated": updated}

    @_heals
    def classify(self, memory_id: int, klass: str) -> bool:
        """Shelve one fact (op=classify, the backfill and the hand-review path). Works on superseded
        rows too - history keeps its shelf marks. The row's own scope stays untouched: class says
        what, scope says who."""
        klass = class_name(klass)
        with self.lock:
            r = self.conn.execute("update memories set class=%s, updated_at=updated_at where id=%s",
                                  (klass, int(memory_id)))
            self._bump()
            self.conn.commit()
            self._touched((int(memory_id),), "classify")
            self._vdirty = True       # the matrix cache carries a CLASS column for the cosine arm's
            # shelf_mask: a classify that does not dirty it leaves the hybrid arm answering for the
            # OLD shelf until some unrelated write rebuilds - the backfill's 122 op=classify calls
            # (2026-10-16) were invisible to the cosine arm while the lexical arm was always right.
            return r.rowcount > 0

    @_heals
    def pin_state(self, memory_id: int) -> bool:
        """Is this row pinned? One PK read, for the callers that must ANNOUNCE a refused
        automation rather than guess at it: op=invalidate answers {"invalidated": false,
        "pinned": true} so a sweep log says which of the two happened."""
        with self.lock, _rollback_on_error(self.conn):
            row = self.conn.execute("select pinned from memories where id = %s",
                                    (int(memory_id),)).fetchone()
            self.conn.commit()
        return bool(row and row[0])

    @_heals
    def pin(self, memory_id: int, on: bool = True, reason: str = "",
            actor: str = "api") -> dict:
        """The human veto over automation (op=pin, 2026-10-29, from the Mind lifecycle's "pinning
        protects against automation"). The answer to a hole in our OWN record: row 3797 survived a
        cleanup because it happened to contain the words "as of", and row 4108 died for lack of a
        date - which is to say a fact's life here hung on a scoring heuristic with no veto in it.
        A pin is that veto, and it is an ACT, not a score: it says "losing this is expensive", which
        is a thing a person knows and a heuristic does not. Like op=classify it leaves updated_at
        ALONE - a maintenance touch must not make a fact look newly said, or the freshness term in
        the ranking rewards bookkeeping instead of evidence."""
        mid = int(memory_id)
        with self.lock:
            r = self.conn.execute(
                "update memories set pinned=%s, updated_at=updated_at,"
                " provenance=coalesce(provenance,'{}'::jsonb)||%s::jsonb where id=%s",
                (bool(on),
                 Jsonb({"pin": {"on": bool(on), "reason": str(reason or "")[:200],
                                "actor": str(actor or "api")[:40], "ts": round(time.time(), 3)}}),
                 mid))
            self._bump()
            self.conn.commit()
            self._touched((mid,), "pin")
        return {"pinned": bool(on), "found": r.rowcount > 0}

    @_heals
    def link(self, a_id: int, b_id: int, kind: str = "about", note: str = "") -> dict:
        """Record a relation between two facts (op=link). ONE relation per DIRECTED pair - the pair
        is the key - so relabeling is one call rather than a delete plus a create, and a pair can
        never carry "about" and "contradicts" at the same time: the stronger claim replaces the
        weaker, note and all. A self-link is refused as noise, and an unknown side is reported, not
        swallowed: a pointer to nothing is the exact defect the venue-day id collision taught us."""
        a, b = int(a_id), int(b_id)
        kind = str(kind or "about").strip().lower()
        if a == b:
            return {"linked": False, "error": "a fact linked to itself says nothing"}
        if kind not in LINK_KINDS:
            return {"linked": False, "error": f"kind: one of {' '.join(LINK_KINDS)}",
                    "kinds": list(LINK_KINDS)}
        with self.lock:
            have = {r[0] for r in self.conn.execute(
                "select id from memories where id = any(%s)", ([a, b],)).fetchall()}
            missing = [x for x in (a, b) if x not in have]
            if missing:
                self.conn.commit()
                return {"linked": False, "missing": missing}
            # The pair is the key, so the pair is normalized: (5,9) and (9,5) are ONE edge
            # (audit 2026-11-07). links_of reads both directions, so an unnormalized table spent
            # two of a row's four link slots naming the same neighbour, and a relabel of the
            # reverse direction was a second edge rather than a change of the first.
            a, b = (a, b) if a < b else (b, a)
            now = self._dt(time.time())
            # EVENT TIME (Phase 3): `created_at` is when this PAIR was first asserted and stops
            # moving; `valid_at` is when the KIND on the row became true, so a relabel about ->
            # contradicts starts a clock the reader can price. `invalid_at` is the edge's own
            # supersession — an edge is a claim, and claims retire, they do not vanish.
            self.conn.execute(
                "insert into links(a_id,b_id,kind,note,created_at,valid_at) "
                "values(%s,%s,%s,%s,%s,%s)"
                " on conflict (a_id,b_id) do update set kind = excluded.kind,"
                " note = excluded.note, valid_at = excluded.valid_at,"
                " invalid_at = null",
                (a, b, kind, str(note or "")[:300], now, now))
            self._bump()
            self.conn.commit()
        return {"linked": True, "from": a, "to": b, "kind": kind}

    @_heals
    def unlink(self, a_id: int, b_id: int, by_id: int | None = None) -> dict:
        """Retire an edge: `invalid_at` is stamped, the row stays (never erase, annotate). The
        graph arm and `links_of` read the CURRENT edge, so an unlinked pair is neighbours no more;
        a reader asking `at=` an older time still sees it."""
        a, b = sorted((int(a_id), int(b_id)))
        with self.lock, _rollback_on_error(self.conn):
            r = self.conn.execute(
                "update links set invalid_at = %s"
                " where a_id = %s and b_id = %s and invalid_at is null returning kind",
                (self._dt(time.time()), a, b)).fetchone()
            self.conn.commit()
        if r is None:
            return {"unlinked": False, "error": "no active edge between that pair"}
        self._bump()
        return {"unlinked": True, "from": a, "to": b, "kind": r[0],
                **({"by_id": int(by_id)} if by_id else {})}

    @_heals
    def links_of(self, ids, scopes=None, at: float | None = None) -> dict[int, list[dict]]:
        """Direct relations of these rows, BOTH directions, BOUNDED. Mind's lifecycle states the law
        this copies and the reason for it: "bounded to direct relations and metadata, so it is safe
        to use for orientation. It does not recursively traverse the graph." The bound is not
        caution for its own sake - the tool result rides the model's context, and P11 measured what
        injected bytes cost per ask.

        `scopes` is the same pair the search drew its candidates from (2026-11-24). A hit list is
        scope-filtered and its links were not, so a `user` fact could reach a project conversation
        through an edge: 14 active links cross scopes on this store, measured the same day. The
        graph arm already applied the law to its neighbour read; this is the read the MODEL sees.
        """
        want = [int(i) for i in ids]
        if not want:
            return {}
        out: dict[int, list[dict]] = {i: [] for i in want}
        q = ("select l.a_id, l.b_id, l.kind, coalesce(ma.text, ''), coalesce(mb.text, ''),"
             " ma.scope, mb.scope, coalesce(l.valid_at, l.created_at), l.invalid_at"
             " from links l left join memories ma on ma.id = l.a_id"
             " left join memories mb on mb.id = l.b_id"
             " where (l.a_id = any(%s) or l.b_id = any(%s))")   # PARENS: `A or B and C` is
        args: list = [want, want]                                # `A or (B and C)`, and a hit on
        # the first arm used to skip every filter that followed it.
        # AS OF (Phase 3): no `at` means the CURRENT edge — a retired one is no longer a relation
        # between the rows. With an epoch, the edge is the one that HELD then, which is the whole
        # point of dating it: "what did we believe in October" was answerable for the claims and
        # unanswerable for the relations, and `contradicts` lives on the relations.
        if at is not None:
            q += (" and (coalesce(l.valid_at, l.created_at) <= %s"
                  " and (l.invalid_at is null or l.invalid_at > %s))")
            args += [self._dt(at), self._dt(at)]
        else:
            q += " and l.invalid_at is null"
        if scopes:
            q += " and (ma.scope = any(%s) or mb.scope = any(%s))"
            args += [list(scopes), list(scopes)]
        with self.lock, _rollback_on_error(self.conn):
            rows = self.conn.execute(q + " order by l.a_id, l.b_id", args).fetchall()
            self.conn.commit()
        for a, b, kind, ta, tb, sa, sb, v_at, i_at in rows:
            for me, other, direction, text, o_scope in ((a, b, "outgoing", tb, sb),
                                                        (b, a, "incoming", ta, sa)):
                if scopes and o_scope not in scopes:
                    continue      # the EDGE may cross drawers; the row it names must be readable
                seen = out.get(int(me))
                if seen is not None and text and len(seen) < LINKS_PER_ROW:
                    ent = {"id": int(other), "kind": kind, "direction": direction,
                           "text": text[:LINK_TEXT_CHARS]}
                    if v_at is not None:      # the edge's own birthday, to the day
                        ent["since"] = v_at.strftime("%Y-%m-%d")
                    seen.append(ent)
        return out

    @_heals
    def list_memories(self, scope: str | None = None, limit: int = 100,
                      include_invalid: bool = False, klass: str | None = None,
                      before_id: int | None = None, links: bool = False,
                      before_updated_at: float | None = None) -> list[dict]:
        """The store newest-first. Invalidated (superseded) rows are hidden by default - the caller
        wants what the recall can serve; include_invalid brings back the version history with its
        invalid_at / superseded_by chain for the review list and as-of inspection. klass filters to
        one shelf subtree (prefix match: MEM pulls MEM/CRG with it). Paging follows the SORT:
        before_updated_at (+ before_id as the tiebreak) is the (updated_at, id) cursor of the
        last row of the previous page, so a caller that needs EVERY fact - the curation picker -
        walks the updated_at order without the id-paging mismatch (id < cursor over an
        updated_at-sorted list skips/repeats rows). before_id alone keeps its legacy id<
        meaning for old callers."""
        conds, params = [], []
        if scope:
            conds.append("scope = %s")
            params.append(scope)
        if before_updated_at is not None:
            conds.append("(updated_at, id) < (%s, %s)")
            _bu = self._dt(float(before_updated_at))
            params += [_bu, int(before_id or 0)]
        elif before_id:
            conds.append("id < %s")
            params.append(int(before_id))
        if klass:
            named = [c for c in (class_name(x, quiet=True) for x in klass.split(",")) if c]
            # The sentinel again (class_list 2026-10-15, browse 2026-10-24): a list filter whose every
            # name is junk answers NOTHING - silently widening it to "no filter" is the exact bug the
            # bad-address law was written against, one call site away from where it was fixed.
            if not named:
                return []
            frag, args = shelf_sql("class", named)
            conds.append(frag)
            params += args
        if not include_invalid:
            conds.append("invalid_at is null")
        params.append(max(1, min(500, int(limit))))
        cols = ",invalid_at,superseded_by" if include_invalid else ""
        where = (" where " + " and ".join(conds)) if conds else ""
        with self.lock:
            rows = self.conn.execute(
                "select id,scope,text,source,confidence,created_at,updated_at,hits,class" + cols
                + " from memories" + where + " order by updated_at desc, id desc limit %s", params).fetchall()
            self.conn.commit()
        out = [dict(id=r[0], scope=r[1], text=r[2], source=r[3], confidence=r[4],
                    created_at=round(self._ep(r[5]), 1),
                    # microsecond precision on updated_at ONLY: it is the paging cursor
                    # (before_updated_at), and a 0.1s rounding would skip rows that share
                    # the rounded bucket. created_at keeps its historic 0.1s shape.
                    updated_at=round(self._ep(r[6]), 6),
                    hits=r[7], **{"class": r[8]},
                    **({"invalid_at": round(self._ep(r[9]), 1) if r[9] else None,
                       "superseded_by": r[10]}
                       if include_invalid else {})) for r in rows]
        if links and out:
            # THE SCAR AND THE RELATION, on the page (audit 2026-11-07, item 9): links_of is the
            # tool's data and the page showed none, so a fact that "contradicts" another looked
            # like a lone claim. One batched query for the page's own rows, bounded per row.
            got = self.links_of([m["id"] for m in out])
            for m in out:
                rel = got.get(m["id"])
                if rel:
                    m["links"] = rel
        return out

    # ---- recall --------------------------------------------------------------

    @staticmethod
    def _is_declarative(text: str) -> bool:
        """A fact states; a question asks. When the two collide as near-dupes the fact wins - the
        merge tool's survivor rule, applied at injection time (an injected question answers nothing)."""
        t = str(text).strip()
        if t.endswith("?"):
            return False
        first = t.lower().split(maxsplit=1)[0] if t else ""
        return first not in ("who", "what", "when", "where", "why", "which", "how", "whose", "whom",
                             "is", "are", "was", "were", "do", "does", "did", "can", "could", "in",
                             "on", "at", "from", "name", "identify", "list", "state", "tell", "given")

    @_heals
    def _dedupe_tables(self) -> dict:
        """The whole-store token table, its document frequencies and the rare-token bar that
        _dedupe reads. They depend on nothing but the ACTIVE row set, so they are cached and
        rebuilt only when that set moves. The key is (count, max id, max updated_at) of the
        active rows, which catches every write this server makes: an insert or an eviction moves
        the count, an edit bumps updated_at, an invalidation moves the count. Measured at build
        (2026-10-14, the 2,521-row dev store, RTX 4090 box, CPU, limit 96): rebuilding the table
        per recall cost most of the 126 ms a lexical recall took; cached, the same recall measures
        52 ms warm (75 ms right after a write, when the table legitimately rebuilds) and the output
        is unchanged row for row - a 10-query x 2-mode snapshot of 1,920 ordered rows diffed clean.
        An outside editor that rewrote a row's text WITHOUT bumping updated_at would keep the
        older table a while - the effect is the rare-token bar for one pair, not correctness, and
        every writer in this project (the API, the sweep, tools/m2_merge) bumps the stamp.

        The bar cap is the 2026-10-12 airport lesson: at 2,384 rows the uncapped relative bar hit
        47, which made a 6-row sub-corpus's OWN connectives (faa/location/identifier/municipal,
        df 6) look rare, and recall collapsed Westhope/Pruetz/Arthur into one slot. The read path
        caps at 5 - a missed merge costs one slot, a false collapse HIDES a fact with no human to
        spot it; the merge tool (tools/m2_merge) keeps the uncapped relative bar because there a
        human vetoes every group before anything retires."""
        with self.lock:
            key = tuple(self.conn.execute(
                "select count(*), coalesce(max(id),0), coalesce(extract(epoch from max(updated_at)), 0.0)"
                " from memories where invalid_at is null").fetchone())
            if self._dcache is not None and self._dkey == key:
                return self._dcache
            rows = self.conn.execute(
                "select id, text from memories where invalid_at is null").fetchall()
            self.conn.commit()
        toks = {r[0]: set(norm_text(r[1]).split()) for r in rows}
        df: dict[str, int] = {}
        for s in toks.values():
            for t in s:
                df[t] = df.get(t, 0) + 1
        tab = {"toks": toks, "df": df, "bar": max(3, min(len(toks) // 50, 5)), "pay": {}}
        self._dcache, self._dkey = tab, key
        return tab

    @_heals
    def _dedupe_stamp(self) -> tuple:
        with self.lock:
            return tuple(self.conn.execute(
                "select count(*), coalesce(max(id),0), coalesce(extract(epoch from max(updated_at)), 0.0)"
                " from memories where invalid_at is null").fetchone())

    def _dedupe_amend(self, added=(), retired=()) -> None:
        """Fold the write that just happened into the cached token table instead of rebuilding it.

        df depends on nothing but the ACTIVE row set, and every write path in remember() knows
        exactly how it changed that set: which rows appeared, which retired. Rows whose TEXT changed
        do not exist - an in-place update edits updated_at/confidence/class and leaves the text, so
        the token sets and df are untouched and only the stamp needs moving. Without this, a burst of
        writes rebuilt the table once per write: profiled 2026-10-14 on the live store, 119,023
        norm_text calls for 40 writes, 86% of all write time.

        The stamp is then re-read from the db, so the cache is stamped with the true post-write
        state and the NEXT caller still rebuilds on any change this server did not make itself -
        an outside editor, a tool run, a restore. The amendment is the fast path, the stamp check
        stays the safety net. Payloads are dropped on any amendment, which is exactly what a rebuild
        did before: a new row can move a token across the rare-token bar and change what counts as
        another row's payload.
        """
        tab = self._dcache
        self._dkey = self._dedupe_stamp()
        if tab is None:
            return                                    # nothing cached: the next caller builds it
        for rid in retired:
            s = tab["toks"].pop(int(rid), None)
            tab["pay"].pop(int(rid), None)
            for t in s or ():
                n = tab["df"].get(t, 0) - 1
                if n > 0:
                    tab["df"][t] = n
                else:
                    tab["df"].pop(t, None)
        for rid, toks in added:
            rid = int(rid)
            old = tab["toks"].get(rid)
            if old == toks:
                continue
            for t in (old or set()) - toks:
                n = tab["df"].get(t, 0) - 1
                if n > 0:
                    tab["df"][t] = n
                else:
                    tab["df"].pop(t, None)
            for t in toks - (old or set()):
                tab["df"][t] = tab["df"].get(t, 0) + 1
            tab["toks"][rid] = toks
            tab["pay"].pop(rid, None)
        if added or retired:
            tab["pay"].clear()                        # bar and rarity just moved; see the docstring
            # ...and the BAR itself moves with the row count (build computes max(3, rows//50 capped
            # at 5); the amend used to leave it frozen at whatever the first build saw, so a store
            # that grew across the 150- and 250-row thresholds kept a small-store bar until some
            # outside write forced a rebuild). Harmless above 250 active rows, where the cap pins it
            # at 5 - and exactly the silent-drift class this file has already been audited for twice.
            tab["bar"] = max(3, min(len(tab["toks"]) // 50, 5))

    def _dedupe(self, hits: list[dict]) -> list[dict]:
        """Near-dupe suppression for the ranked candidates (measured 2026-10-12: five rows phrased the
        same Qwen3.8 fact; the web venue watched two of its eight slots go to it in one block). Three
        rules, any one fires: token Jaccard >= 0.75 catches light rewrites; payload EQUALITY is the
        merge tool's content address (same rare tail = same fact); payload INTERSECTION >= 4 catches
        paraphrase clusters (the five Qwen rows share six rare tokens). A 2-3 token subject match is
        NOT enough here - injection dedups with no human in the loop, and "the flibber gauge reads
        torque" beside "the flibber gauge committee meets in Itasca" are two facts worth both slots
        (measured, this test suite). Payloads exclude STOP words, and the rare-token bar is RELATIVE
        but CAPPED, max(3, min(active_rows // 50, 5)): when the same fact exists five times its
        payload tokens stop being rare - the measured blind spot that made the absolute df<=3 merge
        bar miss this exact cluster - but a bar that keeps growing with the store eventually calls a
        small sub-corpus's own connectives rare and collapses its DIFFERENT facts into one slot
        (the 2026-10-12 airport cascade at 2,384 rows). The read path caps; the merge tool does not.
        A question and its answer collide under these rules; the declarative always wins the slot,
        whoever ranked higher."""
        tab = self._dedupe_tables()
        toks, pays = tab["toks"], tab["pay"]

        def payload(row_id: int) -> frozenset:
            """The rare-token payload of a ROW, memoized for the life of the table. The first
            version recomputed it for every PAIR inside the loop below (profiled 2026-10-14:
            2.5M genexpr calls and 0.9 s of tottime per five recalls) - the answer depends only
            on the row's tokens and the table's df, so once per row is the same answer."""
            p = pays.get(row_id)
            if p is None:
                ts = toks.get(row_id)
                p = frozenset(t for t in ts if t not in STOP and tab["df"].get(t, 0) <= tab["bar"]) \
                    if ts else frozenset()
                pays[row_id] = p
            return p

        kept: list[dict] = []
        for h in hits:
            ts = toks.get(h["id"])
            if ts is None:                                  # row vanished mid-search: keep it, harmless
                kept.append(h)
                continue
            pay = payload(h["id"])
            clash = None
            for k in kept:
                kts = toks.get(k["id"], set())
                union = ts | kts
                kpay = payload(k["id"])
                if (union and len(ts & kts) >= 0.75 * len(union)) or (pay and pay == kpay) or (
                        pay and kpay and len(pay & kpay) >= 4):
                    clash = k
                    break
            if clash is None:
                kept.append(h)
            elif self._is_declarative(h["text"]) and not self._is_declarative(clash["text"]):
                kept[kept.index(clash)] = h                 # the fact bumps its own question from the slot
            elif self._is_declarative(h["text"]) and self._is_declarative(clash["text"]) \
                    and float(h.get("updated_at") or 0) > float(clash.get("updated_at") or 0):
                # THE LATEST VALUE WINS THE SLOT (2026-11-08, from the Grok-judged packet): two rows
                # that say the same thing in different words are usually the SAME fact said twice, and
                # the pair the venue loses on is the knowledge-update pair - "personal best 27:12"
                # beside "personal best 25:50", where the block showed the older one because it ranked
                # higher on bm25 and the model answered with it. Rank answers "which row matches the
                # words"; recency answers "which row is true now". Between two declarative near-dupes,
                # that is the one to ask. The score ORDER of the list is untouched - only which row of
                # a collapsed pair rides the slot - so a store with one row per fact changes nothing.
                kept[kept.index(clash)] = h
        return kept

    @_heals
    def cartridge_text(self, prefixes: list[str], max_chars: int = 4000) -> tuple[str, int, int]:
        """The standing text of the tier-2 cartridge (M3b, 2026-10-12): the rows of these shelf
        subtrees, confidence descending then id ascending - never by hits, because hits drift with
        every recall and the cartridge file is only valid for its exact bytes (the engine reuses the
        restored prefix while the prompt matches it, token for token, measured by the spike the same
        night: reuse dies at the first differing token). Returns (text, n_facts, n_left_out); the
        left-out rows still ride the tier-3 block, so a small budget costs standing status, never
        knowledge. Unclassified rows match no prefix: the cartridge holds shelved facts on purpose -
        the call number IS the graduation criterion. ANNOTATION 2026-10-24 night: the standing cart
        retired this text (the owner's facts:false law - the cart is the static soul/files now);
        the function stays, because the per-domain MAM cartridges to come inherit this same
        shelved-row-to-text law: deterministic, confidence-first, bounded, never by hits."""
        ok = [c for c in (class_name(p, quiet=True) for p in prefixes) if c]
        if not ok:
            return "", 0, 0
        frag, args = shelf_sql("class", ok)
        with self.lock:
            rows = self.conn.execute(
                "select id, class, text, confidence from memories where invalid_at is null and "
                + frag + " order by confidence desc, id asc", args).fetchall()
            self.conn.commit()
        header = "STANDING MEMORY - always known; never restate it, never search for it:"
        lines, used, left = [], len(header) + 1, 0
        for i, (_rid, cls, txt, _conf) in enumerate(rows, 1):
            ln = f"{i}. [{cls}] {txt}"
            if used + len(ln) + 1 > max_chars:
                left += 1
                continue
            lines.append(ln)
            used += len(ln) + 1
        if not lines:
            return "", 0, left
        return header + "\n" + "\n".join(lines), len(lines), left

    @_heals
    def cart_index(self, attached=None, asked=None, pulled=None, anchored=False) -> str:
        """The one-line cart index behind the standing text (S3's attach surface; ATTACH-AWARE
        since S4; TWO SHAPES since the M1 amendment, 2026-10-27). Every clause appears only
        when its subject exists (the anti-vacuity law); Row zero is excluded - it IS the
        prefix the line rides behind; nothing stands and nothing was asked: '' - no bytes ride.
        HEAD shape (prefix mode, or anchor with nothing riding): the full announcement - carts
        RIDING this prefix are named as loaded, fresh carts waiting in the ledger are named as
        attachable, and names ASKED for that cannot ride are ANNOUNCED with their reason. A
        PULL gets no clause here: the appended turn self-announces via PULL_LEAD, and keeping
        the clause in the head forked it twice over every one-shot pull (audit M1's trigger A).
        ANCHOR shape (anchored=True - this request's bodies ride at the tail): the ledger
        catalog ONLY, so the head is request-invariant and a parked conversation does not fork
        on attach; what a turn carries and what it skipped is announced at the tail, where the
        bytes are."""
        names = [str(n) for n in (attached or [])]
        pulls = [str(n) for n in (pulled or [])]
        ride = {n.lower() for n in names + pulls}
        want = ride | {str(a).lower() for a in (asked or [])}
        with self.lock:
            rows = self.conn.execute(
                "select name, kind, tokens, sources, state from carts where"
                " (state in ('fresh', 'stale') and kind <> 'standing')"
                + (" or lower(name) = any(%s)" if want else "") + " order by name",
                (sorted(want),) if want else None).fetchall()
            self.conn.commit()
        by_name = {r[0]: r for r in rows}
        def bit(nm, state):
            _n, kind, tok, src, _s = by_name[nm]
            src = src or {}
            what = (str(src.get("title") or src.get("uri") or "").strip()
                    or ", ".join(str(p) for p in (src.get("shelf_prefixes") or []))
                    or (f"{len(src.get('row_ids') or [])} rows" if src.get("row_ids") else "?"))
            return (f"{nm} ({kind}: {what}, {tok:,} tok"
                    + (", stale - re-mint" if state == "stale" else "") + ")")
        clauses = []
        attach_set, pull_set = {n.lower() for n in names}, {n.lower() for n in pulls}
        if anchored:
            ledger = [n for n in sorted(by_name)
                      if by_name[n][4] == "fresh" and by_name[n][1] != "standing"]
            if ledger:
                clauses.append("Carts in the ledger (attach by name with X-Strata-Carts within"
                               " the budget; what a turn carries is announced where it rides):"
                               " " + "; ".join(bit(n, "fresh") for n in ledger) + ".")
            return " ".join(clauses)
        rode = [n for n in sorted(by_name)
                if n in attach_set and by_name[n][4] in ("fresh", "stale")]
        if rode:
            clauses.append("Learned carts riding this prefix (loaded whole, never restated,"
                           " never searched for): " + "; ".join(bit(n, by_name[n][4])
                                                                for n in rode) + ".")
        pulln = [n for n in sorted(by_name)
                 if n in pull_set and n not in attach_set and by_name[n][4] in ("fresh", "stale")]
        rest = [n for n in sorted(by_name)
                if n not in want and by_name[n][4] == "fresh" and by_name[n][1] != "standing"]
        if rest:
            clauses.append("Other carts in the ledger (not riding; attach by name with"
                           " X-Strata-Carts within the budget): "
                           + "; ".join(bit(n, "fresh") for n in rest) + ".")
        gone = sorted(want - set(by_name))
        retired = sorted(want & {r[0] for r in rows if r[4] == "retired"})
        zero = sorted(want & {r[0] for r in rows if r[4] != "retired" and r[1] == "standing"})
        riding = {n for n in rode} | {n for n in pulln}
        skipped = sorted(n for n in want if n in by_name and n not in riding
                         and by_name[n][4] in ("fresh", "stale") and by_name[n][1] != "standing")

        def names_limited(ns):                            # the announcement channel must obey
            shown = [n[:40] for n in ns[:10]]             # the token discipline too (audit
            return ", ".join(shown) + (f" (+{len(ns) - 10} more)" if len(ns) > 10 else "")
        miss = []
        if gone:
            miss.append("asked, no such cart: " + names_limited(gone))
        if retired:
            miss.append("asked, retired: " + names_limited(retired))
        if skipped:
            miss.append("asked, did not ride (over the count or token budget, or nothing "
                        "live to render): " + names_limited(skipped))
        if zero:
            miss.append("needs no attach, it IS the prefix: " + ", ".join(zero))
        if miss:
            clauses.append("Cart asks that did not ride - " + "; ".join(miss) + ".")
        return " ".join(clauses)

    @_heals
    def cart_text(self, row_ids=None, shelf_prefixes=None, max_chars: int | None = 4000):
        """The mint renderer for ROW sources (S3): the cartridge_text law - confidence descending,
        id ascending, deterministic, bounded, never by hits (the .bin is valid only for its exact
        bytes) - with an EXPLICIT selection: named ids, shelf prefixes, or both (one numbered
        list). Returns (text, n_facts, n_left_out, gone_ids). A named row that left the active set
        FOLLOWS its supersession chain to the survivor - knowledge that changed its number is
        still the cart's knowledge, and a re-mint must not die on the move (the never-erase law).
        GONE ids are ones with no survivor at all: never existed, or retired with no successor.
        Prefix sources see active rows only: a shelf's dead rows are nobody's cart."""
        ids = sorted({int(i) for i in (row_ids or [])})
        ok = [c for c in (class_name(p, quiet=True) for p in (shelf_prefixes or [])) if c]
        if shelf_prefixes and not ok:
            raise ValueError(f"shelf_prefixes: no valid class in {list(shelf_prefixes)!r}")
        if not ids and not ok:
            return "", 0, 0, []
        conds, args = [], []
        if ids:
            conds.append("id = any(%s)")
            args.append(ids)
        if ok:
            frag, a2 = shelf_sql("class", ok)
            conds.append(f"({frag})")
            args += a2
        with self.lock:
            rows = self.conn.execute(
                "select id, class, text, confidence from memories where invalid_at is null and ("
                + " or ".join(conds) + ") order by confidence desc, id asc", args).fetchall()
            by_id = {r[0]: r for r in rows}
            gone = []
            for mid in ids:                       # chains walk one hop at a time; carts name < 200 rows
                if mid in by_id:
                    continue
                cur, hops, found = mid, 0, None
                while cur is not None and hops < 10:
                    rec = self.conn.execute("select superseded_by from memories where id = %s",
                                            (cur,)).fetchone()
                    if rec is None:
                        break                                   # no such row at all
                    cur, hops = rec[0], hops + 1                # None = retired with no successor
                    if cur is None or cur in by_id:
                        found = cur
                        break
                    act = self.conn.execute(
                        "select id, class, text, confidence from memories"
                        " where id = %s and invalid_at is null", (cur,)).fetchone()
                    if act:
                        by_id[act[0]] = act
                        found = act[0]
                        break
                if found is None:
                    gone.append(mid)
            self.conn.commit()
        rows = sorted(by_id.values(), key=lambda r: (-float(r[3] or 0.0), r[0]))   # the law, re-applied
        header = "CART MEMORY - learned whole and held in full; never restate it:"
        lines, used, left = [], len(header) + 1, 0
        for i, (_rid, cls, txt, _conf) in enumerate(rows, 1):
            ln = f"{i}. [{cls}] {txt}"
            if max_chars is not None and used + len(ln) + 1 > max_chars:
                left += 1
                continue
            lines.append(ln)
            used += len(ln) + 1
        if not lines:
            return "", 0, left, gone
        return header + "\n" + "\n".join(lines), len(lines), left, gone

    @_heals
    def _bm25_stats(self, scopes: list[str] | None = None,
                    shelf: str | None = None, prefixes: list[str] | None = None) -> tuple[float, float]:
        """(n, avgdl) for the lexical arm - FTS5 computed document stats over the whole table for
        every query; a bare Postgres tsvector column carries no hidden equivalent, so the store
        keeps its own: the active-row count is one cheap probe, and avgdl comes from ts_stat's
        nentry tally, CACHED and recomputed only when the ACTIVE ROW SET moves (the curation timer
        inserts every ~30 min; keying the cache keeps it honest without a restart). Measured on the
        venue store (11k rows): the full ts_stat pass costs a few tens of ms, once per change.
        THE KEY IS (count, max id), not count alone (review 2026-10-24): a SUPERSEDE retires one row
        and lands another, so the active count is unchanged while the corpus changed shape - under
        the old key a sweep that consolidated 62 rows into 62 new ones kept an avgdl from a corpus
        that no longer existed, and avgdl is the length-normaliser every bm25 score divides by.
        max(id) moves with every insert (identity), so the pair sees every write this store makes;
        an outside editor that changed a text without inserting or re-stamping stays the accepted
        caveat of _dedupe_tables' identical law.

        FAMILY-SCOPED (audit F2, 2026-11-03): pass scopes/shelf to measure the corpus the query
        ADDRESSES, not the whole store. The doc shelf (34,531 chunks, avg 3,066 chars) dragged the
        store-wide avgdl 15.6 -> 259.8, so every FACT query was length-normalised against book
        passages: the b*dl/avgdl term for a 16-token fact fell 0.75 -> 0.045, flattening the tf
        denominator ~3.4x. A fact ask scores facts against facts; a corpus ask scores chunks
        against chunks. The cache keys per family (None = whole store = the old key, byte-identical
        for the unfiltered default path). scopes/shelf carry validated names (scope_name, class_name)
        so the literals below are injection-safe."""
        fam = "family:all" if not scopes else (
            "family:" + ",".join(scopes) + (("/" + ",".join(prefixes)) if prefixes else ""))
        # Two quoting depths for the SAME predicate. The count probe runs inline, where a value
        # is one quoted pair ('DOC/FOUNDING'); the ts_stat probe embeds the query in a SQL string
        # literal, where the same value needs two pairs (''DOC/FOUNDING''), because PG's parse of
        # the outer literal collapses each doubled quote back to one. Scope and class names carry
        # no quote character (scope_name/class_name validated), so no escaping beyond the wrap.
        # The shelf predicate is rebuilt from `prefixes` through shelf_sql (the ONE source of the
        # subtree shape), its three placeholders per prefix (=X, like X.%, like X/%) filled in
        # order - not search()'s %s-fragment with the placeholders blanked, which under-scopes.
        def _lit(value: str, nested: bool) -> str:
            q = "''" if nested else "'"
            return q + value.replace("'", "''" if nested else "'") + q

        def _where(nested: bool) -> str:
            w = "invalid_at is null"
            if scopes:
                w += " and scope in (" + ",".join(_lit(s, nested) for s in scopes) + ")"
                if shelf and prefixes:
                    frag, params = shelf_sql("class", prefixes)
                    parts = frag.split("%s")
                    w += " and " + "".join(
                        head + _lit(val, nested) for head, val in zip(parts, params)) + parts[-1]
            return w
        with self.lock:
            n, top = self.conn.execute(
                f"select count(*), coalesce(max(id), 0) from memories where {_where(False)}").fetchone()
            if self._bm25_n.get(fam) != (n, top):
                tot = self.conn.execute(
                    f"select coalesce(sum(st.nentry), 0) from ts_stat("
                    f"'select ts from memories where {_where(True)}', 'ts') st").fetchone()[0]
                self.conn.commit()
                self._bm25_n[fam] = (n, top)
                self._bm25_avgdl[fam] = max(1.0, float(tot) / max(1, n))
                # BOUNDED like every other cache here (audit 2026-11-07): one pair of entries per
                # distinct (scopes, shelf) family, and the scopes come off a header, so a venue day
                # with 500 project scopes used to grow these two dicts for the whole boot.
                while len(self._bm25_n) > 64:
                    old = next(iter(self._bm25_n))
                    self._bm25_n.pop(old, None)
                    self._bm25_avgdl.pop(old, None)
            return float(n), self._bm25_avgdl[fam]

    def _bm25(self, rows: list, qtoks: list, dfm: dict, n: float, avgdl: float,
              limit: int) -> list:
        """REAL bm25 over the @@ candidates - the venue re-record of 2026-10-16 is why ts_rank_cd
        is demoted to a candidate FILTER here: coverage survived the rebase (0.817 -> 0.798, inside
        the floor) but rendered top1 fell 0.394 -> 0.186, and a same-data Python bm25 recovered 20
        of 25 sampled flips. The cause is structural: ts_rank_cd has no inverse document frequency,
        so common words vote as loud as rare ones and the RRF arm inherits the blindness. The law
        here is FTS5's own: Lucene idf = ln(1 + (n-df+0.5)/(df+0.5)), saturation k1=1.2, length
        norm b=0.75 - tf read EXACTLY from the tsvector position lists (tsvector_to_array
        deduplicates, so it cannot serve as tf; measured). df and (n, avgdl) are store-wide, as
        FTS5's table stats were; ties break by id ASC, the same visible-ORDER BY law as before."""
        if not rows or not qtoks:
            return []
        qset = set(qtoks)
        idfc = {w: math.log(1.0 + (n - dfm.get(w, 0) + 0.5) / (dfm.get(w, 0) + 0.5))
                for w in qset}
        k1, b = 1.2, 0.75
        scored = []
        for r in rows:
            tf: dict = {}
            dl = 0
            for mt in _TSV_TOK.finditer(r[7]):
                c = mt.group(2).count(",") + 1        # positions in the list = term frequency
                dl += c
                w = mt.group(1).replace("''", "'")
                if w in qset:
                    tf[w] = tf.get(w, 0) + c
            s = 0.0
            for w, f in tf.items():
                s += idfc[w] * f * (k1 + 1.0) / (f + k1 * (1.0 - b + b * dl / avgdl))
            if s > 0.0:
                scored.append((s, r))
        scored.sort(key=lambda x: (-x[0], x[1][0]))   # score desc, id asc - the visible tiebreak
        return [r for _s, r in scored][:limit * 3]

    @_heals
    def search(self, query: str, scope: str = DEFAULT_PROJECT, limit: int | None = None,
               classes: list[str] | None = None, since: float | None = None,
               until: float | None = None, semantic: bool = True,
               credit: bool = True, stats: dict | None = None,
               kind: str | None = None, _procedural_lane: bool = True) -> list[dict]:
        """tsvector/GIN candidates over the user scope plus this request's project scope - the native
        twin of the SQLite-era bm25 arm (ADR-002): to_tsquery ORs with |, the GIN probe supplies the
        candidate set, _bm25() ranks it with REAL Lucene bm25 (ts_rank_cd was tried and rejected the
        day it was measured - no IDF, and the venue top1 fell 0.394 -> 0.186), ties break by id ASC
        in visible code (SQLite's ties fell to rowid order; PG's are undefined), and the arm feeds
        the blend RANK POSITIONS, never rank values. Then
        re-ordered by a blend: 0.75 rank + 0.25 recency + 0.10 confidence, all in [0,1]-ish.
        Returns at most `limit`.
        classes (PHASE 4.5) filters to shelf subtrees by prefix - a conversation about the engine asks
        for ["STR","USR"] and the eval corpus trivia simply is not in the candidate set. Unclassified
        facts ('') match NO prefix: they ride every UNFILTERED request exactly as before, and a request
        that names classes deliberately narrows to what has been shelved.
        since/until (2026-10-12, the Primnox date-index lesson): epoch-seconds bounds on created_at.
        "When did we decide X" and "what did we know last month" are episodic questions, and every row
        already carries its stamp - filtering on it is the date index. Both None (every request today)
        keeps the ranking byte-identical to before. With an embedder configured (PHASE 4) the bm25 set
        is UNIONed with a cosine pass over every embedded active row - see _semantic. `semantic=False`
        (the per-request embedder mute, X-Strata-Memory-Embedder: off) skips that pass and ranks exactly
        as the lexical store does - the A/B within one boot, on one store and one vector set.
        `credit=False` (the router's cheap stage-1 pass, 2026-10-17) skips the _seen bookkeeping: those
        rows were PROPOSED to a vote, never SHOWN to a model, and hits/last_seen_at are the budget
        eviction's "never touch a served fact" guard and what the memory_search tool reports - a router
        that credited its candidates would quietly make every popular shelf's rows eviction-proof
        without ever injecting one. Default True: every existing call site byte-identical. THE SAME
        LAW, FINISHED (review 2026-10-24): block_for/turn_block_for now pass credit=False and credit
        the rows their rendered block actually SHOWS - search used to return 96 and book a "serve" for
        all of them while the block showed fewer (the tail shows turn_recall_limit of them), and the
        filter arm's fail-open counted the same rows twice in one turn."""
        limit = self.recall_limit if limit is None else max(1, min(240, int(limit)))
        # PHASE 4: with an embedder configured, a query bm25 CANNOT serve is exactly the case the
        # cosine pass exists for (spikes/lme/TEMPORAL_DIAG.md: multi-evidence rows that share no rare
        # word with the question). Embedder OFF keeps both early returns untouched - byte-identical.
        classes = class_list(classes)          # a name that is not a call number addresses NOTHING
        if classes is not None and not classes:
            return []                          # ...and not, as it used to, everything
        kind = str(kind).strip().lower() if kind else None
        if kind is not None and kind not in ("skill", "case", "procedural"):
            return []                          # a kind that names nothing addresses nothing
        lane_on = bool(_procedural_lane and (self.procedural or kind is not None))
        words = WORD_RE.findall(query.lower())[:MAX_QUERY_WORDS]
        # tsquery OR is | ; WORD_RE words are \w{2,} so no tsquery operator character can leak in
        # unescaped - the closed alphabet replaces the old per-word FTS5 quoting.
        match = " | ".join(words) if words else None
        scopes = [USER_SCOPE]
        s = scope_name(scope)
        if s != USER_SCOPE:
            scopes.append(s)
        shelf = ""
        prefixes = []
        if classes:
            ok = [class_name(c, quiet=True) for c in classes]
            ok = [c for c in ok if c]
            if ok:
                frag, prefixes = shelf_sql("m.class", ok)
                shelf = " and " + frag
        bounds = ""
        bparams: list = []
        for cmp_op, v in ((">=", since), ("<=", until)):
            if v is not None:
                bounds += f" and m.created_at {cmp_op} %s"
                bparams.append(self._dt(float(v)))
        rows: list = []
        cwords: list[str] = []
        proofs: dict[int, int] = {}
        if match:
            # bm25 must SEE every candidate to RANK them - the old arm's limit*3 cut the candidate
            # set BY RANK, which only made sense while the rank was itself the law. The GIN probe
            # still supplies the set (measured, ADR-002 R0: 1.6 ms at 2,707 rows); order by id
            # keeps the cap deterministic, and the cap is worst-case honesty: at this store's
            # scale it never binds; a query matching >4000 rows is a different design conversation.
            with self.lock, _rollback_on_error(self.conn):
                # the cap keeps the best-ranked 4,000 candidates, not the 4,000 lowest ids
                # (audit F6, 2026-11-03): "liberty" in the founding corpus matches 6,419 rows,
                # and `order by m.id` showed bm25 only the first 16 of 141 books - a gold
                # passage in Hume's volume was invisible to the lexical arm. ts_rank_cd is the
                # cheap candidate FILTER (the law: _bm25 does the real ranking with IDF); with
                # ties broken by id the set is deterministic, and under the cap a fact query
                # (which never nears 4,000) is byte-identical to before.
                cand = self.conn.execute(
                    f"select m.id, m.scope, m.text, m.confidence, m.updated_at, m.class, m.hits,"
                    f" m.ts::text, coalesce(m.source, ''), coalesce(m.provenance->>'stale', '')"
                    f" from memories m, to_tsquery('{FTS_CFG}', %s) q"
                    " where m.ts @@ q and m.invalid_at is null and m.scope in ("
                    + ",".join(["%s"] * len(scopes)) + ")" + shelf + bounds
                    + f" order by ts_rank_cd(m.ts, q) desc, m.id limit {LEX_CAND_CAP}",
                    [match] + scopes + prefixes + bparams).fetchall()
                if stats is not None:
                    # A FULL CAP IS A FACT ABOUT THE ANSWER (2026-11-24, item 18): the cap keeps the
                    # best-ranked 4,000, so a query that lands exactly on it is a window on a bigger
                    # pile — "liberty" matches 6,419 rows in the founding corpus. The tool result's
                    # `truncated` said False unconditionally for a year; it now means the ceiling
                    # bound the candidate set, which is the one thing the reader can act on (narrow
                    # the words) and cannot infer from a full list.
                    stats["cands"] = len(cand)
                    stats["cap_bound"] = len(cand) >= LEX_CAND_CAP
                # the query's STEMMED tokens in one round trip: to_tsvector runs the SAME parser and
                # english_stem as the to_tsquery that matched, so the token sets agree by
                # construction - and df then probes exactly the lexemes the candidates matched.
                qtoks = self.conn.execute(
                    f"select tsvector_to_array(to_tsvector('{FTS_CFG}', %s))",
                    (" ".join(words),)).fetchone()[0] or []
                # df per token, one round trip of correlated GIN probes. The exact-lexeme primitive
                # is @@ at the 'simple' config: no re-stemming (snowball is NOT provably idempotent
                # on its own stems, and df must count the SAME lexemes the candidates matched),
                # index-backed, and WORD_RE+stemmer output can carry no tsquery operator character.
                # (The tsvector ? lexeme operator family I first reached for turned out to be
                # jsonb's, not core PG's - checked against pg_operator on 18.6, measured.)
                # Store-wide stats, as FTS5's table stats were. Tried the single wide-pass shape
                # (one @@ over all tokens, unnest, group): measured SLOWER at this store's scale
                # (26.5 vs 20.7 ms full search, 2026-10-16) - targeted probes beat one union scan
                # while the token count is small, and MAX_QUERY_WORDS bounds the worst case.
                # Family-scoped df (audit F2, 2026-11-03): a fact query's idf measures facts, a
                # corpus query's measures the corpus. Store-wide, 'strata' has df 1,318/35,849 (idf
                # 5.14, near-unique) while the doc shelf alone says 3.6k/34.5k; 'state' and 'power'
                # get flattened the other way. The correlated probe runs over the SAME scopes+shelf
                # the candidates came from (alias mm, the shelf predicate re-bound from m.).
                df_scope, df_params = "", []
                if scopes:
                    df_scope += " and mm.scope in (" + ",".join(["%s"] * len(scopes)) + ")"
                    df_params += scopes
                if prefixes:
                    df_frag, df_shelf_params = shelf_sql("mm.class", prefixes)   # 3 params per prefix
                    df_scope += " and " + df_frag
                    df_params += df_shelf_params
                # placeholder order follows the SQL TEXT: scope, shelf, then the unnest at the end
                dfm = dict(self.conn.execute(
                    "select t.tok, (select count(*) from memories mm"
                    " where mm.invalid_at is null" + df_scope +
                    " and mm.ts @@ to_tsquery('simple', t.tok))"
                    " from unnest(%s::text[]) t(tok)", (*df_params, qtoks)).fetchall()) if qtoks else {}
                self.conn.commit()
            rows = self._bm25(cand, qtoks, dfm,
                              *self._bm25_stats(scopes, shelf, prefixes), limit)
            if rows and (self.cover_weight or self.proof_weight):
                # One round trip over the KEPT rows (limit*3), not the 4,000 candidates: the same
                # law as _attach_provenance - read the decoration for what gets shown, not for
                # everything the GIN probe proposed.
                cwords = content_words(query) if self.cover_weight else []
                proofs = self._proofs([r[0] for r in rows]) if self.proof_weight else {}
        if not rows and self.embedder is None:
            return []
        k = len(rows)
        now = time.time()
        out = []
        for pos, r in enumerate(rows):
            fresh = math.exp(-max(0.0, now - self._ep(r[4])) / 86400.0 / AGE_SCALE_DAYS)
            cover = term_cover(r[2], cwords) if cwords else 1.0
            proof = proofs.get(r[0], 1)
            # SCALED TO THE FUSION (audit 2026-11-07): the block floor is ONE number read by both
            # arms, and the two scales disagreed - for k=8 the lexical blend ran 1.07..0.41 across
            # ranks 1-8 while the fused arm ran 0.500..0.111, so block_min_score 0.15 (this box)
            # cut NOTHING on the embedder-off arm and ranks 6-8 on the fused one, and the shipped
            # within-boot A/B (X-Strata-Memory-Embedder: off) measured the floor as well as the arm.
            # Dividing by the blend's own ceiling (0.75 + 0.25 + 0.10) puts rank 1 near 1.0 on both
            # scales; the ORDER is untouched, so every block's bytes are stable.
            score = (0.75 * ((k - pos) / k) + 0.25 * fresh + 0.10 * r[3]) / 1.10
            if self.cover_weight:
                score *= 1.0 + self.cover_weight * cover
            if self.proof_weight and proof > 1:
                score *= 1.0 + self.proof_weight * min(3.0, proof - 1.0)
            out.append(dict(id=r[0], scope=r[1], text=r[2], score=round(score, 4),
                            lex_rank=pos + 1,          # position in the bm25 list, BEFORE the blend
                            confidence=r[3], hits=r[6],  # the memory_search tool shows both; they were
                            #   promised and came back null - confidence fed the blend then got dropped,
                            #   hits was never selected (everyday-use bug report, 2026-10-16)
                            source=r[8],               # what wrote the row: the trust tier reads it
                            #   (curation-<date> = derived by the harvest, see _trust_tier)
                            updated_at=round(self._ep(r[4]), 1),   # the Memory page prints a date per
                            #   row; r[4] was selected, fed the recency blend, and then dropped, so
                            #   every search row's meta line ended "· —" (audit 2026-11-07)
                            **{"class": r[5]}))        # re-sorting loses it and the blend is not the ranking
        out.sort(key=lambda x: -x["score"])
        if semantic and self.embedder is not None:
            out = self._semantic(out, query, scopes, classes, since, until, limit)
            out.sort(key=lambda x: -x["score"])
        # THE GRAPH ARM: neighbours of the rows both arms already liked, in the same RRF
        # currency, before the trust tier and the exposure decay so they are treated like any
        # other candidate. It runs on the fused list, not the query, so it costs a dict lookup
        # and one IN-list read - no fourth model call, no fourth index.
        if self.graph_weight > 0.0:
            out = self._graph_expand(out, limit, scopes=scopes)
            out.sort(key=lambda x: -x["score"])
        self._trust_tier(out)              # labels every derived row; multiplies only when d < 1.0
        if self.expose_step > 0.0 and self.expose_window > 0:
            # EXPOSURE-DECAY (see __init__): demote what the recent ledger already showed, AFTER
            # fusion (so it demotes the final claim to attention, whichever arm voted it there)
            # and BEFORE dedup (so a demoted twin loses the collapse to its fresher sibling).
            dem = self._exposure()
            if dem:
                for h in out:
                    e = dem.get(h["id"])
                    if e:
                        h["score"] = max(0.0, round(h["score"] - self.expose_step * min(e, self.expose_cap), 6))
                out.sort(key=lambda x: -x["score"])
        if self.dedup_recall:
            out = self._dedupe(out)
        if self.stale_demote and out:
            # DECISIONS THAT GO STALE (2026-11-24, item 14). A `DEC` row citing a file the merge
            # moved is a confident claim about an address that no longer exists; the sweep's
            # `mark_stale_citations` stamps `provenance.stale` and this is where the reader pays
            # for it. Multiplicative, in the same family as the trust tier: the row stays recallable
            # — a stale address is a half-true decision, not a dead one — it just stops beating a
            # fresh one. 0.0 (the default) leaves every byte alone.
            ids = [h["id"] for h in out]
            with self.lock, _rollback_on_error(self.conn):
                got = {int(r[0]) for r in self.conn.execute(
                    "select id from memories where id = any(%s)"
                    " and provenance ? 'stale'", (ids,)).fetchall()}
                self.conn.commit()
            if got:
                for h in out:
                    if h["id"] in got:
                        h["score"] = round(h["score"] * (1.0 - self.stale_demote), 6)
                        h["stale"] = True       # the reader sees WHY the number moved
                out.sort(key=lambda x: -x["score"])
        # PROCEDURAL LANE (everos-port 1.4): dedicated SKILL/CASE searches whose top hits are
        # guaranteed slots in the answer, boosted by their lane weight. Runs AFTER every other
        # ranking stage and only when lane_on (procedural=true or an explicit kind=) - off, the
        # candidate list above is returned exactly as before. The lane searches themselves run
        # with credit=False (the vote proposes; only the final shown hits credit, below) and
        # _procedural_lane=False. A lane hit under score 0.10 in its OWN lane is not evidence
        # enough to guarantee a slot (the lane's rank-1 sits near 0.5 by construction when it
        # matched anything, so the floor only ever refuses the tail of an empty match).
        lane_front: list[dict] = []
        if lane_on and self.procedural_limit > 0 and words:
            heads = {(c or "").split("/", 1)[0].upper() for c in (classes or [])}
            by_id = {h["id"]: h for h in out}
            # EMPTY-LANE GUARD (item 46): a store with no SKILL/CASE rows in scope paid
            # two full recursive searches per ask for nothing. One grouped count over
            # the wanted heads skips each empty lane; a populated lane searches exactly
            # as before. The count is over the same scopes the lane searches draw from.
            _lane_classes = [cls for _pk, cls, _w in
                             (("skill", "SKILL", self.skill_weight),
                              ("case", "CASE", self.case_weight))
                             if (kind is None or kind in ("procedural", _pk))
                             and not (heads and cls not in [(c or "").split("/", 1)[0].upper()
                                                            for c in (classes or [])])]
            _lane_have: set = set()
            if _lane_classes:
                with self.lock, _rollback_on_error(self.conn):
                    _lane_have = {str(r[0]).upper() for r in self.conn.execute(
                        "select upper(split_part(coalesce(class,''), '/', 1))"
                        " from memories where invalid_at is null"
                        " and scope = any(%s)"
                        " and upper(split_part(coalesce(class,''), '/', 1)) = any(%s)"
                        " group by 1", (scopes, _lane_classes)).fetchall()}
                    self.conn.commit()
            for pkind, cls, weight in (("skill", "SKILL", self.skill_weight),
                                       ("case", "CASE", self.case_weight)):
                if kind is not None and kind not in ("procedural", pkind):
                    continue
                if heads and cls not in heads:
                    continue        # an explicit shelf filter outranks the lane, conflict = no lane
                if cls not in _lane_have:
                    continue        # no rows of this lane in scope: skip its full search
                got = self.search(query, scope=scope, limit=self.procedural_limit,
                                  classes=[cls], since=since, until=until, semantic=semantic,
                                  credit=False, _procedural_lane=False)
                for h in got:
                    if float(h.get("score") or 0.0) < 0.10:
                        continue
                    h = dict(h)
                    h["score"] = round(float(h["score"] or 0.0) * (1.0 + weight), 6)
                    h["procedural_kind"] = pkind
                    lane_front.append(h)
                    ex = by_id.get(h["id"])
                    if ex is not None:
                        ex["score"] = max(float(ex.get("score") or 0.0), h["score"])
                        ex["procedural_kind"] = pkind
            if lane_front:
                have = {h["id"] for h in out}
                out.extend(h for h in lane_front if h["id"] not in have)
                out.sort(key=lambda x: -x["score"])
        if kind is not None:
            # The kind filter is unconditional (Phase 1 polish, 2026-12-16): it used to live
            # inside `if lane_front:`, so kind=skill returned ordinary facts whenever the lane
            # found nothing (or procedural_limit was 0). Two red tests now pin this.
            want_cls = {"skill": {"SKILL"}, "case": {"CASE"},
                        "procedural": {"SKILL", "CASE"}}[kind]
            out = [h for h in out
                   if (h.get("class") or "").split("/", 1)[0].upper() in want_cls]
            lane_front = [h for h in lane_front if h["id"] in {x["id"] for x in out}]
        hits = out[:limit]
        if lane_front and hits:
            # guaranteed slots: the lane's own order (skills, then cases - the loop appended in
            # that order) rides at the front of the answer, ahead of the general ranking.
            merged = {h["id"]: h for h in out}
            front, front_ids = [], set()
            for h in lane_front:
                if h["id"] in merged and h["id"] not in front_ids and len(front) < 2 * self.procedural_limit:
                    front.append(merged[h["id"]])
                    front_ids.add(h["id"])
            hits = (front + [h for h in hits if h["id"] not in front_ids])[:limit]
        if hits and credit:
            self._seen([h["id"] for h in hits])
        if hits:
            self._attach_provenance(hits)   # the reading stage's join (2026-11-02):
                                            # a DOC row is a MAP entry, and a hit that
                                            # cannot name its file cannot be expanded
        if hits and (self.procedural or kind is not None):
            # Procedural decoration (1.4): kind on every CASE/SKILL hit, the side-table fields
            # where a side row exists. Only credited (shown) hits accrue uses - the lane votes
            # above ran credit=False precisely so this count means "shown", not "proposed".
            with self.lock, _rollback_on_error(self.conn):
                proc = memory_procedural.for_ids(self.conn, [h["id"] for h in hits])
            shown_proc = []
            for h in hits:
                side = proc.get(h["id"])
                pkind = h.get("procedural_kind") or (side or {}).get("kind") or (
                    (h.get("class") or "").split("/", 1)[0].lower()
                    if (h.get("class") or "").split("/", 1)[0].upper() in ("SKILL", "CASE") else None)
                if pkind in ("skill", "case"):
                    h["procedural_kind"] = pkind
                    if side:
                        h["procedural"] = {k: side[k] for k in (
                            "kind", "verified", "quality", "maturity", "source_ids",
                            "cluster_key", "uses", "file_refs", "git_sha")}
                        shown_proc.append(h["id"])
            if shown_proc and credit:
                with self.lock:
                    memory_procedural.touch_used(self.conn, shown_proc)
        return hits

    def _trust_tier(self, hits: list[dict]) -> None:
        """Demote what the harvest DERIVED, in place, then re-sort.

        One row per hit, one rule: a fact the engine extracted from a turn is a claim ABOUT that
        turn, and the turn's own row is the territory. Today both ride at the same weight, so a
        tidy paraphrase can beat the sentence it came from - the failure Mnemosyne names in its
        own design (consolidation summaries default to tier 3 at 0.25x "so they don't enter
        ranking at the same weight as the sources they paraphrase").

        Multiplicative, not a filter: nothing is hidden, so the block's own score floor stays the
        only cut, and `derived_weight=1.0` returns today's bytes exactly. Applied AFTER fusion
        (whichever arm voted a row up, that is the score being weighed) and BEFORE the exposure
        decay (which is conversational, this is structural: the shelf does not change mid-thread).
        Each demoted hit says so - `derived` is provenance the Memory page and a probe can read,
        the same law as `lex_rank` and `cos_rank`.
        """
        d = self.derived_weight
        for h in hits:
            if str(h.get("source", "")).startswith("curation-"):
                h["derived"] = True
                if d < 1.0:
                    h["score"] = round(float(h["score"] or 0.0) * d, 6)
        if d < 1.0:
            hits.sort(key=lambda x: -x["score"])

    @_heals
    def add_proof(self, memory_id: int, turn_id: int | str | None = None,
                  quote: str = "") -> dict:
        """The observation rung (2026-11-24, item 5 — Hindsight's `consolidation.py:174`, where a
        belief's `proof_count` is a **set union in SQL**).

        Proofs were a counter: `provenance.proof = proof + 1`. A counter cannot answer "how many
        TIMES did the user say this?" when the harvest restates one saying five times, and the
        harvest does exactly that (the 57-row username policy). A SET of turn ids can, and the
        cardinality is the number the read already uses, so `proof` survives as the cached size of
        the set and `proof_weight` prices it unchanged.

        `quote` is Hindsight's other half of the rung: the belief keeps an EXACT quote of a saying
        that backs it, so the abstraction can be checked against the words it came from. Bounded to
        the latest three, newest first, because the payload rides the model's context.
        """
        mid = int(memory_id)
        tok = str(turn_id) if turn_id not in (None, "") else None
        with self.lock, _rollback_on_error(self.conn):
            row = self.conn.execute(
                "select provenance from memories where id = %s", (mid,)).fetchone()
            if row is None:
                self.conn.commit()
                return {"id": mid, "ok": False, "error": "no such row"}
            prov = dict(row[0] or {})
            proofs = prov.get("proofs")
            if not isinstance(proofs, list):
                # THE FIRST UNION migrates the counter: a row that has been proved n times by the
                # old arithmetic starts a set of n, and its own turn joins it. Nothing is invented
                # — the count is what the row already claimed.
                n = int(prov.get("proof") or 1)
                own = prov.get("turn_id")
                proofs = [str(own)] if own not in (None, "") else []
                while len(proofs) < n:
                    proofs.append(f"legacy{len(proofs) + 1}")
            if tok and tok not in [str(x) for x in proofs]:
                proofs.append(tok)
            prov["proofs"] = proofs
            prov["proof"] = len(proofs)          # the cached cardinality _proofs() reads
            if quote:
                qs = [q for q in (prov.get("quotes") or []) if q]
                qs.insert(0, str(quote)[:400])
                prov["quotes"] = qs[:3]          # exact sayings, newest first, bounded
            self.conn.execute("update memories set provenance = %s::jsonb where id = %s",
                              (json.dumps(prov), mid))
            self.conn.commit()
        return {"id": mid, "ok": True, "proof": len(proofs), "proofs": len(proofs)}

    @_heals
    def scar(self, memory_id: int, prior_text: str) -> dict:
        """The bounded inline scar (item 5, Hindsight's three-state shape): a belief refined in
        place carries what it used to say, up to the last three, newest first. The deep history
        stays where it always was — the supersession chain — so the scar is for the READER in the
        block, and the chain is for the auditor. Never erase, annotate."""
        mid = int(memory_id)
        with self.lock, _rollback_on_error(self.conn):
            row = self.conn.execute("select provenance from memories where id = %s",
                                    (mid,)).fetchone()
            if row is None:
                self.conn.commit()
                return {"id": mid, "ok": False, "error": "no such row"}
            prov = dict(row[0] or {})
            s = [x for x in (prov.get("scar") or []) if x]
            t = str(prior_text or "")[:400]
            if t and t != s[:1]:
                s.insert(0, t)
            prov["scar"] = s[:3]
            self.conn.execute("update memories set provenance = %s::jsonb where id = %s",
                              (json.dumps(prov), mid))
            self.conn.commit()
        return {"id": mid, "ok": True, "states": len(prov["scar"])}

    @_heals
    def propose_shelf(self, shelf: str, note: str = "") -> dict:
        """A cutter the store has not seen is a PROPOSAL (2026-11-24, item 10). One UPSERT: the
        count is the evidence, `earned` is the 3-row bar the 2026-11-02 sorting measured (a cutter
        costs a drawer, a router entry and a line on the map, and it pays for them at three rows),
        and a shelf that already exists is not a proposal at all.

        This is the queue agentic-graphrag's extractor returns — a schema PATCH, not a new
        ontology per run — and the report: `candidates()` says what the clerk keeps proposing,
        which is the number the taxonomy review needs and never had.
        """
        s = str(shelf or "").strip()
        if not s or "/" not in s:
            return {"shelf": s, "proposed": False, "why": "a top category needs no earning"}
        now = self._dt(time.time())
        with self.lock, _rollback_on_error(self.conn):
            already = self.conn.execute("select n from candidates where shelf = %s",
                                        (s,)).fetchone()
            if already is None:
                # The queue is fed by the WRITE (see remember): a drawer's first row IS the
                # proposal, so a queue built after the fact starts at the rows it can see and a
                # shelf the store already has is proposed at its true size, not at 1.
                n0 = self.conn.execute(
                    "select count(*) from memories where invalid_at is null and class = %s",
                    (s,)).fetchone()[0]
                self.conn.execute(
                    "insert into candidates(shelf, n, first_seen, last_seen, status, note)"
                    " values(%s,%s,%s,%s,%s,%s)"
                    " on conflict (shelf) do update set n = candidates.n + 1,"
                    " last_seen = excluded.last_seen,"
                    f" status = case when candidates.n + 1 >= {int(SHELF_BAR)} then 'earned'"
                    " else candidates.status end,"
                    " note = case when excluded.note <> '' then excluded.note"
                    " else candidates.note end",
                    (s, max(1, int(n0)), now, now,
                     "earned" if int(n0) >= SHELF_BAR else "proposed", str(note or "")[:200]))
            else:
                self.conn.execute(
                    "update candidates set n = n + 1, last_seen = %s,"
                    # `n` on the right of an UPDATE is the OLD value, so the bar is crossed by the
                    # row this statement writes, not the one it read: n + 1.
                    " status = case when n + 1 >= %s then 'earned' else status end,"
                    " note = case when %s <> '' then %s else note end where shelf = %s",
                    (now, int(SHELF_BAR), str(note or ""), str(note or ""), s))
            row = self.conn.execute("select n, status from candidates where shelf = %s",
                                    (s,)).fetchone()
            self.conn.commit()
        return {"shelf": s, "proposed": True, "n": int(row[0]), "status": row[1]}

    @_heals
    def candidates(self, status: str = "", limit: int = 100) -> list[dict]:
        """The queue, worst-first: the cutters with the most proposals are the subjects the clerk
        keeps hitting and the store has no drawer for."""
        with self.lock, _rollback_on_error(self.conn):
            rows = self.conn.execute(
                "select shelf, n, status, extract(epoch from last_seen), coalesce(note,'')"
                " from candidates" + (" where status = %s" % "'%s'" % status if status else "") +
                " order by n desc, shelf limit %s", (int(limit),)).fetchall()
            self.conn.commit()
        return [{"shelf": r[0], "n": int(r[1]), "status": r[2],
                 "seen": _stamp(self._dt(float(r[3]))),      # extract(epoch) is a Decimal
                 "note": r[4]} for r in rows]

    def page(self, name: str | None = None, answer: str | None = None,
             question: str = "", scope: str = DEFAULT_PROJECT,
             source: list[int] | None = None) -> dict:
        """Read or write a standing answer (2026-11-24, item 6).

        No name → the index of pages (name, question, the revision, when it was last rewritten):
        one read, so a model can see what the store already knows how to say. A name → that page.
        A name and an answer → the page is written, `rev` advances, and `source` records WHICH
        rows it was written from, which is what makes a rewrite checkable: the sweep re-asks the
        question, compares, and only spends a generation when the rows moved.

        The answer is prose, not a row: it is a VIEW over rows, and it never joins the ranking.
        """
        with self.lock, _rollback_on_error(self.conn):
            if name is None:
                rows = self.conn.execute(
                    "select name, question, rev, updated_at, scope from pages"
                    " order by updated_at desc limit 100").fetchall()
                self.conn.commit()
                return {"pages": [{"name": r[0], "question": r[1], "rev": r[2],
                                   "updated_at": _stamp(r[3]), "scope": r[4]} for r in rows],
                        "count": len(rows)}
            q = "select name, question, answer, scope, source, updated_at, rev from pages" \
                " where name = %s"
            if answer is None:
                r = self.conn.execute(q, (name,)).fetchone()
                self.conn.commit()
                if r is None:
                    return {"page": None, "name": name,
                            "hint": "no page by that name — ask with words, or read the index"}
                return {"page": {"name": r[0], "question": r[1], "answer": r[2],
                                 "scope": r[3], "source": r[4] or [],
                                 "updated_at": _stamp(r[5]), "rev": r[6]}}
            cur = self.conn.execute(q, (name,)).fetchone()
            rev = (cur[6] + 1) if cur else 1
            self.conn.execute(
                "insert into pages(name, question, answer, scope, source, updated_at, rev)"
                " values(%s,%s,%s,%s,%s,%s,%s)"
                " on conflict (name) do update set question = excluded.question,"
                " answer = excluded.answer, scope = excluded.scope,"
                " source = excluded.source, updated_at = excluded.updated_at,"
                " rev = excluded.rev",
                (name, str(question or (cur[1] if cur else "")), str(answer),
                 scope_name(scope), json.dumps([int(s) for s in (source or [])]),
                 self._dt(time.time()), rev))
            self.conn.commit()
        return {"page": {"name": name, "rev": rev}, "written": True,
                "changed": bool(cur and cur[2] != answer)}

    PROFILE_SECTIONS = ("Who", "Standing preferences", "Projects", "Do not record")

    @_heals
    def merge_profile_item(self, section: str, text: str, evidence_ids=(),
                           scope: str = USER_SCOPE) -> dict:
        """Add one bullet to the profile page (everos-port 2.2), idempotently.

        The profile page is a standing answer (pages table, name='profile'), rewritten
        section-wise as reflection proposals are promoted: sections keep their order
        (Who / Standing preferences / Projects / Do not record), unknown sections ride
        along untouched at the end, the bullet carries its evidence ids, and re-merging
        the same text is a no-op (changed=False) - so weekly reflection can re-file the
        same observation without growing the page. The page's `source` is the union of
        every evidence id ever merged, which is what makes a rewrite checkable.
        Not auto-injected anywhere: it is read on purpose (memory_search page='profile').
        """
        section = " ".join(str(section or "").split())
        if section not in self.PROFILE_SECTIONS:
            raise ValueError(f"profile section must be one of {self.PROFILE_SECTIONS}")
        clean = " ".join(str(text or "").split())
        if not clean:
            raise ValueError("profile item text is empty")
        ev = sorted({int(i) for i in (evidence_ids or [])})
        current = self.page(name="profile")["page"]
        answer = (current.get("answer") if current else "") or ""
        source = sorted(set((current.get("source") or []) if current else []) | set(ev))
        # split existing answer into (section -> lines) preserving order + unknown sections
        order: list[str] = []
        body: dict[str, list[str]] = {}
        cur_sec = None
        for line in answer.splitlines():
            if line.startswith("## "):
                cur_sec = line[3:].strip()
                if cur_sec not in body:
                    body[cur_sec] = []
                    order.append(cur_sec)
                continue
            if cur_sec is not None:
                body[cur_sec].append(line.rstrip())
        bullet = f"- {clean}" + (f" (evidence: {', '.join(map(str, ev))})" if ev else "")
        norm = lambda s: " ".join(str(s).casefold().split())   # noqa: E731 - local one-liner
        existing_norm = {norm(ln) for ln in body.get(section, [])}
        changed = norm(bullet) not in existing_norm and \
            all(norm(ln) != norm(clean) and not norm(ln).startswith(norm(clean))
                for ln in body.get(section, []))
        if changed:
            lines = [ln for ln in body.get(section, []) if ln.strip()]
            lines.append(bullet)
            cap = int(getattr(self, "profile_max_lines", 120) or 0)   # Phase 7 anti-bloat cap
            if cap and len(lines) > cap:
                lines = lines[-cap:]   # newest bullets survive; oldest fall off the page
            body[section] = lines
            if section not in order:
                order.append(section)
        # canonical sections first in fixed order, then any unknown sections in filed order
        render_order = [s for s in self.PROFILE_SECTIONS if s in body] + \
                       [s for s in order if s not in self.PROFILE_SECTIONS]
        parts = []
        for sec in render_order:
            lines = [ln for ln in body.get(sec, []) if ln.strip()]
            if sec == section and not lines:
                lines = [bullet]
            if lines or sec == section:
                parts.append(f"## {sec}\n" + "\n".join(lines))
        new_answer = "\n\n".join(parts) + ("\n" if parts else "")
        if current and new_answer == answer and len(source) == len(current.get("source") or []):
            return {**self.page(name="profile"), "written": False, "changed": False}
        out = self.page(name="profile", answer=new_answer,
                        question="Who is the user, what do they prefer, and what are they working on?",
                        scope=scope, source=source)
        out["changed"] = changed
        return out

    def _proofs(self, ids: list[int]) -> dict[int, int]:
        """{row id: proof count} - how many turns this fact is backed by. The merge path writes it
        (a suppressed near-dupe and a supersede both add one), so a belief the user said five times
        is not the same claim as one the harvest inferred once. Rows with no count read as 1."""
        if not ids:
            return {}
        with self.lock, _rollback_on_error(self.conn):
            got = self.conn.execute(
                "select id, coalesce((provenance->>'proof')::int, 1) from memories"
                " where id = any(%s)", (ids,)).fetchall()
            self.conn.commit()
        return {r[0]: int(r[1] or 1) for r in got}

    def _attach_provenance(self, hits: list[dict]) -> None:
        """Put each returned hit's provenance on it - one round trip, `limit` rows.

        Deliberately NOT in the candidate SELECT: that query reads up to 4,000 rows
        per search, and a jsonb text read on 4,000 rows to decorate 10 of them is
        the wrong trade. Facts carry none and pay nothing: the key is simply absent,
        the same shape expand() reports for them.
        """
        ids = [h["id"] for h in hits]
        if not ids:
            return
        with self.lock, _rollback_on_error(self.conn):
            rows = self.conn.execute(
                "select id, provenance from memories where id = any(%s)"
                " and provenance is not null", (ids,)).fetchall()
            self.conn.commit()
        by = {r[0]: r[1] for r in rows}
        for h in hits:
            prov = by.get(h["id"])
            if prov:
                h["provenance"] = prov

    @_heals
    def browse(self, scope: str, prefixes: list[str] | None = None, limit: int = 8,
               since: float | None = None, until: float | None = None,
               offset: int = 0) -> dict:
        """The card map and the shelf walk (browse verbs, 2026-10-24, Browse Day pre-registration):
        SQL over exactly the scopes a tool call can reach (the user scope plus this project's), with
        NO query and NO picker - a librarian reads the index, not a ranking. Every branch is shown
        by its exact shelf mark with its row count and newest date, biggest first, top 24 visible
        and an honest hidden_drawers/hidden_rows rollup (the 75%-confetti shelves must never drown
        the map, and a rollup must never hide the count). MEM/CAT rows, when they exist, ride as
        curated labels under the shelf they name (the stored half of the owner's option 3; the
        counts are always the live half). With prefixes the map drills that subtree AND answers the
        same call with the subtree's newest rows up to `limit` - so walking a drawer needs no
        keywords, one call is the whole move - and `offset` is the cursor that pages a drawer to
        its bottom (rows by SQL OFFSET, the shelf list by its sorted window). Rows are
        newest-first because a memory library is
        read like a ledger of the recent, with dates as the page numbers. since/until bound the
        rows exactly as search() bounds its candidates; a name that is no shelf shows nothing."""
        off = max(0, int(offset or 0))      # THE CURSOR (2026-11-08): a walk that reads the newest
        # 20 and stops is a PAGE, not a walk - DOC/FOUNDING/GROTI1 holds 1,577 rows and nothing
        # let a caller ask for the next twenty.
        scopes = [USER_SCOPE]
        s = scope_name(scope)
        if s != USER_SCOPE:
            scopes.append(s)
        where = "m.invalid_at is null and m.scope = any(%s)"
        params: list = [scopes]
        if prefixes is not None and not prefixes:
            # THE SENTINEL, honoured (class_list's law, 2026-10-15, applied to the map): an address
            # that names no shelf HOLDS nothing - it does not widen to the whole store. A caller that
            # asked for the narrowest mark in the library and got the entire card catalog was shown
            # 96 rows off other shelves; the same trap caught the map on 2026-10-24, where a junk
            # class name fell through `cls or None` and answered "here is every shelf you have".
            return {"shelves": [], "total_rows": 0, "hidden_drawers": 0, "hidden_rows": 0,
                    "rows": [], "offset": 0}
        if prefixes:
            frag, fp = shelf_sql("m.class", prefixes)
            where += " and (" + frag + ")"
            params += fp
        if since is not None:
            where += " and m.created_at >= to_timestamp(%s)"
            params.append(float(since))
        if until is not None:
            where += " and m.created_at <= to_timestamp(%s)"
            params.append(float(until))
        with self.lock:
            # Facts first on the map (audit F3, 2026-11-03): ordering by row-count alone let the
            # DOC/* drawers (34k chunks across 141 book cutters) crowd the top-24 and bury the
            # fact shelves a reader came to read. A doc shelf sorts after the fact shelves, each
            # group still biggest-first; the top-24 window now shows the library, not one corpus.
            shelves = self.conn.execute(
                f"select coalesce(m.class, ''), count(*), max(m.created_at) from memories m"
                f" where {where} group by 1"
                f" order by (coalesce(m.class, '') like 'DOC/%%') asc, 2 desc, 1", params).fetchall()
            rows = self.conn.execute(
                f"select m.id, coalesce(m.class, ''), m.text, m.confidence, coalesce(m.hits, 0),"
                f" m.created_at from memories m where {where}"
                f" order by m.created_at desc, m.id desc limit %s offset %s",
                params + [limit, off]).fetchall()
            label_rows = self.conn.execute(
                "select text from memories where invalid_at is null and class = %s"
                " and scope = any(%s) order by id", (CAT_CLASS, scopes)).fetchall()
            # order by id: if the builder ever lands two rows naming one shelf, the merge is
            # deterministic - the newest label wins, same newest-first law the map walks by.
            self.conn.commit()
        # MEM/CAT label contract (the builder tool keeps it honest): text is "SHELF - words".
        # KEYED BY THE SHELF THE ROW NAMES, not by the CAT_CLASS every row shares - the first
        # live map read that dict collapsed 24 labels into one and the model paid ten tool
        # calls to re-open drawers the map had already labeled (caught end-to-end, 2026-10-24).
        lab = {}
        for (ltext,) in label_rows:
            head, sep, tail = ltext.partition(" - ")
            if sep and head.strip():
                lab[head.strip()] = tail.strip()
        total = sum(r[1] for r in shelves)
        shown = [{"shelf": r[0] or "(unclassified)", "rows": r[1],
                  "newest": r[2].date().isoformat() if r[2] else None,
                  **({"label": lab[r[0]]} if r[0] in lab else {})} for r in shelves[off:off + 24]]
        # The map pages its SORTED list (facts first, then biggest-first) - a deterministic order,
        # so page 2 never repeats page 1 - and the rollups count from the END of the window, so
        # "hidden" always means "deeper than you have looked".
        return {"shelves": shown, "total_rows": total,
                "hidden_drawers": max(0, len(shelves) - off - 24),
                "hidden_rows": max(0, total - sum(r[1] for r in shelves[:off + 24])),
                "offset": off,
                "rows": [{"id": r[0], "class": r[1], "text": r[2], "confidence": r[3],
                          "hits": r[4], "when": r[5].date().isoformat()} for r in rows]}

    def note_tool(self, mode: str, empty: bool) -> None:
        """One memory_search tool call into the stats() ledger (see the BROWSE LEDGER note in
        __init__): mode is searches / walks / maps, and empty marks the honest zeros - abstention
        by browsing IS the found:0 event, so its count is the venue-day number that matters.
        Under the store lock (polish, 2026-10-24): socketserver answers each request in its own
        thread and += is read-modify-write - this ledger is Browse Day's only tool-usage witness,
        and a silently dropped increment is a lost piece of evidence."""
        with self.lock:
            self._tool["calls"] += 1
            if mode in self._tool:
                self._tool[mode] += 1
            if empty:
                self._tool["empty"] += 1

    @_heals
    def _vec_compat(self):
        """SQL restriction + args for vectors the LIVE embedder may use (the 2026-10-24 swap
        law). Vector bytes are comparable only within one model; WIDTH is the hard filter - a
        mixed-width np.stack does not blur the semantic arm, it takes the whole arm down -
        and the model stamp is the soft filter for equal-width futures. Duck-typed stubs keep
        the old behavior: no dims passes width untouched, no model_name skips the stamp
        filter, and a bare stub without either changes nothing byte-for-byte. NULL rows
        (pre-column) survive on width alone - which is exactly right: a legacy bge store
        matches a bge-shaped query and nothing else."""
        dims = getattr(self.embedder, "dims", None) if self.embedder is not None else None
        stamp = getattr(self.embedder, "model_name", None) if self.embedder is not None else None
        cond, args = "", []
        if dims:
            cond += " and octet_length(e.vec) = %s"
            args.append(int(dims) * 4)
        if stamp:
            cond += " and (e.model is null or e.model = %s)"
            args.append(str(stamp))
        return cond, tuple(args)

    @_heals
    def foreign_vectors(self):
        """Vectors the LIVE embedder cannot use (foreign model stamp or wrong width) - the
        store's honest answer to "has the re-embed run?" (serve/reembed.py drives this number
        down; the boot banner reads stats and says it out loud when it is not zero)."""
        if self.embedder is None:
            return None
        cond, args = self._vec_compat()
        with self.lock, _rollback_on_error(self.conn):
            n = self.conn.execute(
                "select count(*) from embeddings e where not (true" + cond + ")", args).fetchone()[0]
            self.conn.commit()
        return n

    @_heals
    def _vec_matrix(self):
        """(ids, mat, scope, class, created, updated, conf) for every ACTIVE row that carries a
        vector, cached; rebuilt when a write dirtied it OR the embedded-count moved (a backfill ran
        beside a live server - the count check is what notices without a restart). At this store's
        scale a full cosine scan is the honest design: ~1 ms per 2.5k rows measured at build, so an
        ANN index would be more machinery than math; a 100k-row store is the point to revisit, and
        stats() will have said so long before."""
        import numpy as np
        compat, cargs = self._vec_compat()
        with self.lock:
            # The stamp is (all vectors, vectors the LIVE embedder can read). The count of ALL
            # vectors alone missed a model swap: `python -m serve.reembed` rewrites the bytes under
            # the same ids, the count is unchanged, and the server kept ranking on the OLD model's
            # matrix while stats() reported the new one (audit 2026-11-07).
            n = self.conn.execute(
                "select count(*), count(*) filter (where true" + compat + ") from embeddings e",
                cargs).fetchone()
            if self._vmeta is not None and not self._vdirty and n == self._ecount:
                self.conn.commit()
                return self._vmeta
            rows = self.conn.execute(
                "select m.id, e.vec, m.scope, coalesce(m.class,''),"
                " extract(epoch from m.created_at), extract(epoch from m.updated_at), m.confidence"
                " from embeddings e join memories m on m.id = e.id where m.invalid_at is null"
                + compat + " order by m.id", cargs).fetchall()
            self.conn.commit()
        if not rows:
            # Publish an EMPTY matrix (audit 2026-11-07): the cache-hit test below is
            # `self._vmeta is not None`, so a store with no usable vectors - a lexical box, a
            # foreign-width swap mid-boot - rebuilt it on EVERY search, two full scans per ask.
            empty = {"ids": np.array([], dtype=np.int64),
                     "mat": np.zeros((0, getattr(self.embedder, "dims", 0) or 0), dtype=np.float32),
                     "ix": {}, "scope": np.array([], dtype=f"U{SCOPE_MAX}"),
                     "class": np.array([], dtype=f"U{CLASS_MAX}"),
                     "created": np.array([], dtype=np.float64),
                     "updated": np.array([], dtype=np.float64),
                     "conf": np.array([], dtype=np.float32)}
            with self.lock:
                self._vmeta, self._ecount = empty, n
                self._vdirty = False
            return empty
        mat = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        # FIXED-WIDTH COLUMNS ARE A LAW WITH A LENGTH: a numpy 'U24' silently cuts a longer string
        # in half, and the mask below compares the CUT value against the caller's full scope/class -
        # so a too-long value does not crash, it just stops being findable by the cosine arm (and two
        # scopes sharing their first 24 characters become one shelf). The widths therefore match the
        # validators that bound them: SCOPE_MAX for scope (SCOPE_RE's own ceiling), CLASS_MAX for the
        # call number (class_name enforces it now; U24 -> U48 for class bought time in the deep-mark
        # fix, this makes it a rule instead of a lucky size).
        meta = {"ids": np.array([r[0] for r in rows]), "mat": mat,
                "ix": {int(r[0]): n for n, r in enumerate(rows)},   # id -> row, for the fusion pass
                "scope": np.array([r[2] for r in rows], dtype=f"U{SCOPE_MAX}"),
                "class": np.array([r[3] for r in rows], dtype=f"U{CLASS_MAX}"),
                "created": np.array([r[4] for r in rows], dtype=np.float64),
                "updated": np.array([r[5] for r in rows], dtype=np.float64),
                "conf": np.array([r[6] for r in rows], dtype=np.float32)}
        # Publish under the lock, and only clear _vdirty if nothing dirtied it WHILE the numpy
        # build ran outside the lock (audit F8b, 2026-11-03): the old unconditional publish
        # clobbered a concurrent write's _vdirty=True, so a row committed during the ~50 ms build
        # stayed invisible to the cosine arm until some later write. If the flag moved, keep it
        # set: the next caller rebuilds and sees the row we did not fetch. The cache is still
        # published (a caller can read these arrays); only the "fresh" bit is the loser's.
        with self.lock:
            self._vmeta = meta
            self._ecount = n
            # F8b (2026-11-03) kept the cache honest against a write that lands DURING the build:
            # `rows` is missing it, so the flag must stay set. The flag alone cannot tell a
            # mid-build write from the one set at construction, so compare the store's own stamp:
            # unchanged counts mean nothing moved while we were stacking, and the cache is fresh.
            # (Read as a bare `if self._vdirty:` this never cleared, and every read rebuilt:
            # measured 2026-11-18, 318 ms a call against 0.8 ms cached, at 36,465 vectors.)
            if self.conn.execute(
                    "select count(*), count(*) filter (where true" + compat + ") from embeddings e",
                    cargs).fetchone() != n:
                self.conn.commit()
                return meta                       # dirtied mid-build: next caller rebuilds
            self.conn.commit()
            self._vdirty = False
        return meta

    @_heals
    def _scope_vecs(self, scope: str) -> dict:
        """{row id: vector} for the ACTIVE rows of ONE scope, cached against that scope's own stamp
        (count, max id, max updated_at). Kept for the offline cutters (m4_shelfcut); the write-time
        near-dupe guard moved to the shared whole-store matrix on 2026-11-06 (cross-scope dedup).
        Taking the whole-store matrix for the job made every write pay a store-sized rebuild:
        measured 2026-10-14, ingest ran 5.5 rows/s at ~10k rows (180 ms per write) against 7 ms at
        2,589, and the profile said the matrix was ~5% of that while the token table was 86% - both
        rebuilt once per write, both linear in the store, so the pair was quadratic. The read path
        keeps the whole-store matrix, because a query really does span every scope. Entries are kept
        for the 32 most recently written scopes: a venue ingests 500 of them and the cache must not
        grow with the benchmark."""
        import numpy as np
        with self.lock:
            key = self.conn.execute(
                "select count(*), coalesce(max(id),0), coalesce(extract(epoch from max(updated_at)), 0.0)"
                " from memories where scope = %s and invalid_at is null", (scope,)).fetchone()
            hit = self._svec.get(scope)
            if hit is not None and hit[0] == tuple(key):
                return hit[1]
            compat, cargs = self._vec_compat()
            rows = self.conn.execute(
                "select m.id, e.vec from embeddings e join memories m on m.id = e.id"
                " where m.scope = %s and m.invalid_at is null" + compat, (scope,) + cargs).fetchall()
            self.conn.commit()
        vecs = {int(rid): np.frombuffer(blob, dtype=np.float32) for rid, blob in rows}
        self._svec[scope] = (tuple(key), vecs)
        self._svec.move_to_end(scope)
        while len(self._svec) > 32:
            self._svec.popitem(last=False)
        return vecs

    def _embed_query_cached(self, query: str):
        key = norm_text(query)
        hit = self._qc.get(key)
        if hit is not None:
            self._qc.move_to_end(key)
            return hit
        try:
            vec = self.embedder.embed_query(query)
        except Exception:
            return None                                   # a broken query embed degrades to lexical
        self._qc[key] = vec
        while len(self._qc) > 128:
            self._qc.popitem(last=False)
        return vec

    @_heals
    def _semantic(self, cands: list[dict], query: str, scopes, classes,
                  since, until, limit: int) -> list[dict]:
        """PHASE 4 hybrid pass: bm25 candidates UNION the cosine top over every embedded active row.
        The UNION is the point - the temporal diagnostic (spikes/lme/TEMPORAL_DIAG.md) showed
        multi-evidence questions whose remaining events FTS never proposes because they share no
        rare word with the question; cosine finds them. The two lists merge by reciprocal-rank
        fusion, NOT by mixing their score scales - the live-store reach probe (tools/m4_reach.py)
        is the measurement behind that choice, spelled out where the fusion runs. Embedder OFF
        never reaches this line: the shipped ranking stays byte-identical by construction."""
        import numpy as np
        meta = self._vec_matrix()
        if meta is None:
            return cands
        qv = self._embed_query_cached(query)
        if qv is None or qv.shape != meta["mat"].shape[1:]:
            return cands
        mask = np.isin(meta["scope"], list(scopes))
        if classes:
            mask &= shelf_mask(classes, meta["class"])
        if since is not None:
            mask &= meta["created"] >= float(since)
        if until is not None:
            mask &= meta["created"] <= float(until)
        if not mask.any():
            return cands
        cos = meta["mat"] @ qv
        order = np.argsort(-np.where(mask, cos, np.float32(-2.0)))[:limit * 3]
        # RANK fusion (RRF, constant in serve.memory.RRF_K - swept and set by measurement, see that
        # constant's note): each list votes by POSITION, never by its
        # own score scale. The first version of this pass blended raw cosine into the bm25 blend at
        # 0.55/0.20, and the reach probe on the live store (tools/m4_reach.py, 2,520 rows, 2026-10-14)
        # caught what that does: a rank-1 exact-lexical answer fell to 14th, because a store that size
        # holds dozens of rows at cos 0.5-0.6 on any topical query. Fusing ranks keeps a lexical first
        # place first and still lifts what BOTH lists want - the coverage the temporal diagnostic
        # asked for, without paying for it in precision. Recency and confidence survive as
        # TIE-BREAKERS only: their terms total at most 1.1e-5, and the RRF gap between adjacent
        # ranks stays above that through rank 241 (at rank 120 the step is 1/(180*181) = 3.1e-5),
        # so across every limit the clamp allows (<= 240) they break ties but never cross a rank
        # step. Deeper than that the epsilon can outvote one step - rows that far down are never
        # shown, and there the difference is noise either way. Rows
        # without vectors (a store that never ran tools/m4_embed.py) get the lexical term alone with
        # neutral tie-breakers - recallable, just never promoted by a vote it cannot cast.
        rrf_k = RRF_K   # the shipped default; probes sweep the module constant
        lex_rank = {c["id"]: i + 1 for i, c in enumerate(cands)}
        by_id = {c["id"]: c for c in cands}
        now = time.time()
        cos_rank: dict[int, int] = {}
        picked: list[int] = []
        cos_order: list[int] = []      # the meaning arm's list IN ITS OWN ORDER: item 11's
        for cr, j in enumerate(order, start=1):
            if not mask[j]:
                continue
            if self.floor_cosine > 0.0 and float(cos[j]) < self.floor_cosine:
                # below the floor the cosine arm casts NO vote at all: not a pick of its own,
                # and no cos_rank boost for a lexical candidate it does not believe in either.
                # (The floor is the hub-row gate - see the __init__ note; 0.0 never lands here.)
                continue
            rid = int(meta["ids"][j])
            cos_rank[rid] = cr
            cos_order.append(rid)
            if rid not in by_id:
                picked.append(rid)

        def fused(lr: int | None, cr: int | None, upd: float, conf: float) -> float:
            v = (1.0 / (rrf_k + lr) if lr else 0.0) + (1.0 / (rrf_k + cr) if cr else 0.0)
            fresh = math.exp(-max(0.0, now - upd) / 86400.0 / AGE_SCALE_DAYS)
            return round(v + 1e-5 * fresh + 1e-6 * float(conf), 6)

        # INTERLEAVE (2026-11-24, item 11 — Hindsight's `interleave_fusion`, added for exactly the
        # bug we filed too): RRF AVERAGES a single-arm winner below the cutoff, so the near-duplicate
        # TWIN — the row only the meaning arm recognizes, `m4_families.py` measured 90 violating
        # pairs across 25 families on this store — is voted out by the arm that never saw it. Round
        # robin gives every arm's #1 a slot at rank 1-2, its #2 at 3-4, and so on, dedup as you go.
        # The score is then the SAME currency (1/(k+position)) so nothing downstream changes, and
        # "rrf" is today's bytes exactly.
        # The round-robin arm runs at the END of this pass, over the UNION — see item 11 there.
        for c in cands:
            j = meta["ix"].get(c["id"])
            lr, cr = lex_rank[c["id"]], cos_rank.get(c["id"])
            c["cos_rank"] = cr                    # provenance, not plumbing: which arm put a row where
            upd, conf = (now, 0.8) if j is None else (float(meta["updated"][j]), float(meta["conf"][j]))
            c["score"] = fused(lr, cr, upd, conf)
        if picked:
            with self.lock:
                got = {r[0]: r for r in self.conn.execute(
                    "select id, scope, text, coalesce(class,''), confidence, coalesce(hits, 0), "
                    "coalesce(source,'') "
                    "from memories where id in ("
                    + ",".join(["%s"] * len(picked)) + ")", picked).fetchall()}
                self.conn.commit()
            for rid in picked:
                r = got.get(rid)
                if r is None:
                    continue                            # the row went away between scan and fetch
                j = meta["ix"][rid]                     # picked rows came from the cosine list: they have vectors
                cands.append(dict(id=rid, scope=r[1], text=r[2],
                                  score=fused(None, cos_rank.get(rid),
                                              float(meta["updated"][j]), float(meta["conf"][j])),
                                  cos_rank=cos_rank.get(rid),     # the cosine arm found it, bm25 never did
                                  lex_rank=None,
                                  updated_at=round(float(meta["updated"][j]), 1),   # the page's date,
                                  #   both arms (audit 2026-11-07)
                                  confidence=r[4], hits=r[5],     # same promise as the lexical arm above
                                  source=r[6],                    # the cosine arm's rows get a tier too -
                                  #   a derived row the lexical pass never proposed is still derived
                                  **{"class": r[3]}))
        # INTERLEAVE (2026-11-24, item 11 — Hindsight's `interleave_fusion`, added for exactly the
        # bug we filed too): RRF AVERAGES a single-arm winner below the cutoff, so the near-duplicate
        # TWIN — the row only the meaning arm recognizes, `m4_families.py` measured 90 violating
        # pairs across 25 families on this store — is voted out by the arm that never saw it. Round
        # robin gives every arm's #1 a slot at rank 1-2, its #2 at 3-4, and so on, dedup as you go.
        # The score is then the SAME currency (1/(k+position)) so nothing downstream changes, and
        # "rrf" is today's bytes exactly. It runs LAST, over the union, because the meaning arm's
        # own picks are appended after the lexical pass and an interleave before them would price a
        # half-seen list.
        if self.fusion == "interleave" and cos_order:
            merged, seen_i = [], set()
            for a, b in itertools.zip_longest([c["id"] for c in cands], cos_order):
                for rid in (a, b):
                    if rid is not None and rid not in seen_i:
                        seen_i.add(rid)
                        merged.append(rid)
            by_id2 = {c["id"]: c for c in cands}
            for pos, rid in enumerate(merged, start=1):
                c = by_id2.get(rid)
                if c is None:
                    continue                       # the row went away between scan and fetch
                j = meta["ix"].get(rid)
                upd = now if j is None else float(meta["updated"][j])
                conf = 0.8 if j is None else float(meta["conf"][j])
                fresh = math.exp(-max(0.0, now - upd) / 86400.0 / AGE_SCALE_DAYS)
                c["score"] = round(1.0 / (rrf_k + pos) + 1e-5 * fresh + 1e-6 * conf, 6)
                c["fuse_rank"] = pos               # provenance: the round-robin priced this row
        return cands

    @_heals
    def _graph(self) -> dict:
        """Adjacency over fact ids, read from the store's own graph and cached by file mtime.

        `strata/graphify` writes <store>/strata-graphify/graph.json: nodes are concepts the
        served model lifted out of the fact text, and a node id carries the row it came from
        (`<shelf>_fact_<id>`). So an edge between two nodes is a relationship between two
        rows, and a hyperedge is a whole case with several rows in it. This turns both into
        id→ids and nothing else: the arm votes on rows, the graph stays a file.

        The adjacency is an ORDERED list, because the arm prices position (`rank = seed
        position + position inside the neighbourhood`), so the order this returns IS the price:

          1. a direct fact-to-fact edge, and the members of a hyperedge (one case, several rows
             — the strongest claim in the file that these rows belong together);
          2. a row reached THROUGH a concept (a — concept — b). The concept nodes are half the
             graph (1,913 of 4,239 nodes on this store, measured 2026-11-23) and the reason to
             build one: two rows that name the same subject and share no words. Parsing them away
             cost 2,113 of 3,133 edges and made the arm one hop. Concepts are visited tightest
             first, so a bridge shared by two rows outsells a hub shared by thirty;
          3. at most CONCEPT_FAN mediated neighbours per row: a hub concept is a table of
             contents, and eight seeds times a hub would spend the block on one subject.
        """
        path = os.path.join(self.directory, "strata-graphify", "graph.json")
        try:
            stamp = os.path.getmtime(path)
        except OSError:
            return {}
        if self._graph_cache and self._graph_cache[0] == stamp:
            return self._graph_cache[1]
        # rows -> {row: None} keeps insertion order and dedups in one structure (dicts are
        # ordered; a set cannot carry the price).
        near: dict[int, dict[int, None]] = {}
        # concept node id -> the rows it touches, in file order
        concept: dict[str, list[int]] = {}

        def fid(node):
            s = str(node.get("id") if isinstance(node, dict) else node)
            i = s.rfind("_fact_")
            return int(s[i + 6:]) if i >= 0 and s[i + 6:].isdigit() else None

        try:
            with open(path) as fh:
                g = json.load(fh)
        except (OSError, ValueError):
            return {}

        def link(a: int, b: int) -> None:
            if a != b:
                near.setdefault(a, {})[b] = None
                near.setdefault(b, {})[a] = None

        for e in g.get("links") or []:
            s, t = e.get("source"), e.get("target")
            a, b = fid(s), fid(t)
            if a is not None and b is not None:
                link(a, b)                                  # 1. a direct edge
            elif a is not None:                             # 2. a row hanging off a concept
                concept.setdefault(str(t), []).append(a)
            elif b is not None:
                concept.setdefault(str(s), []).append(b)
        for h in g.get("hyperedges") or []:
            members = [m for m in (fid(x) for x in (h.get("members") or h.get("nodes") or [])) if m]
            for m in members:                               # 1. a case is a clique, priced first
                for o in members:
                    if o != m:
                        near.setdefault(m, {})[o] = None

        # Concepts ranked by size, tightest first: the file's own rarity, not a model's opinion.
        # One merge pass over every row the graph touches — a row reached only through concepts is
        # an anchor too, and inheriting just its tightest concept (the first cut) made a row that
        # shares two subjects see only one of them.
        sizes = {cid: len(rows) for cid, rows in concept.items()}
        by_rarity = sorted(concept, key=lambda c: (sizes[c], c))
        anchors = set(near) | {r for rows in concept.values() for r in rows}
        adj: dict[int, list[int]] = {}
        for rid in sorted(anchors):
            base = near.get(rid, {})
            order, seen = [], set(base)
            for o in base:
                order.append(o)                        # 1. direct edges and same-case rows first
            for cid in by_rarity:
                rows = concept[cid]
                if rid not in rows:
                    continue
                for o in rows:                         # 2. through the concept, tightest first
                    if o != rid and o not in seen:
                        seen.add(o)
                        order.append(o)
                    if len(order) - len(base) >= CONCEPT_FAN:
                        break
                if len(order) - len(base) >= CONCEPT_FAN:
                    break
            adj[rid] = order
        self._graph_cache = (stamp, adj)
        return adj

    @_heals
    def _link_neighbours(self, ids, scopes=None) -> dict[int, list[int]]:
        """The store's OWN typed edges as an edge source for the graph arm: seed id → the rows it
        is linked to, both directions, ordered so a hand-written claim votes before an inferred one.

        The `links` table has carried a typed relation between two rows since 2026-10-29, and the
        arm read two of its three edge sources: 858 link rows on this store (measured 2026-11-24),
        all `kind='about'`, all invisible to the ranking. A link is the cheapest signal in the
        building — no model, no file, no rebuild — and the most trustworthy, because a hand or the
        clerk chose it.

        `scopes` is the graph arm's own law, applied to the read: a shelf is a filing drawer and a
        link crossing drawers is the point of the arm, but a tenant's neighbours stay inside the
        scopes the ask can see. 14 active links crossed scopes on this store, so the filter is not
        theoretical.
        """
        want = [int(i) for i in ids]
        if not want:
            return {}
        rows = self.conn.execute(
            "select l.a_id, l.b_id, l.kind,"
            " sa.text is not null and sa.invalid_at is null, sa.scope,"
            " sb.text is not null and sb.invalid_at is null, sb.scope"
            " from links l"
            " join memories sa on sa.id = l.a_id"
            " join memories sb on sb.id = l.b_id"
            " where (l.a_id = any(%s) or l.b_id = any(%s))"
            " and l.invalid_at is null"          # a retired edge votes no more (Phase 3)
            " order by case when l.kind = 'about' then 1 else 0 end, l.created_at desc",
            (want, want)).fetchall()
        self.conn.commit()
        out: dict[int, list[int]] = {}
        for a_id, b_id, _kind, a_ok, a_scope, b_ok, b_scope in rows:
            for me, other, active, scope in ((a_id, b_id, b_ok, b_scope),
                                             (b_id, a_id, a_ok, a_scope)):
                if not active:
                    continue                      # a retired row cannot vouch for anything
                if scopes and scope not in scopes:
                    continue
                seen = out.setdefault(int(me), [])
                if int(other) not in seen and len(seen) < LINK_FAN:
                    seen.append(int(other))
        return out

    @_heals
    def _sim_neighbours(self, ids) -> dict:
        """Top-k vector neighbours of the rows ASKED FOR — the SIMILARITY LAYER of the graph
        arm (2026-11-17, the owner's embedding-pass ask; seed-local 2026-11-18). The LLM graph
        names concepts and cites a slice of the rows; these edges reach every row that carries
        a vector and cost no model call — the matrix is the cosine arm's own cached build.

        SEED-LOCAL, and the measurement is why. A whole-store N x N similarity matrix, at this
        store's 36,439 vectorized rows, cost 93 s and 13.2 GB of peak RSS per build (measured
        2026-11-18), and the matrix's identity moves whenever the harvest writes, so an
        adjacency cache is rebuilt on a large share of turns — one A/B run sat on it for an
        hour. Eight seeds x k neighbours is 17 ms and 0.5 GB, and needs no cache at all. Only
        seeds cast votes, so only seeds need neighbours. The UNIT rows (a dot product is then
        the cosine) are the one thing worth caching, keyed on the matrix object's identity: the
        write path's stamp invalidates it, this layer never does.
        """
        if self.graph_sim_k <= 0 or not ids:
            return {}
        meta = self._vec_matrix()
        ix = meta.get("ix")
        if not ix:
            return {}
        try:
            import numpy as np
            if self._sim_cache is None or self._sim_cache[0] is not meta:
                mat = meta["mat"]
                M = mat / np.clip(np.linalg.norm(mat, axis=1), 1e-9, None)[:, None]
                self._sim_cache = (meta, np.ascontiguousarray(M, dtype=np.float32))
            M = self._sim_cache[1]
            k = int(self.graph_sim_k)
            out: dict = {}
            for sid in ids:
                row = ix.get(int(sid))
                if row is None:
                    continue                                   # a row with no vector casts none
                sim = M @ M[row]
                k_eff = min(k, sim.shape[0] - 1)
                if k_eff < 1:
                    continue
                part = np.argpartition(-sim, k_eff)[:k_eff]
                order = part[np.argsort(-sim[part])]
                out[int(sid)] = [int(meta["ids"][j]) for j in order
                                 if int(meta["ids"][j]) != int(sid)][:k_eff]
            return out
        except Exception:                                    # noqa: BLE001 - the arm runs LLM-only
            return {}

    def _graph_expand(self, cands: list[dict], limit: int,
                      scopes: tuple | list | None = None) -> list[dict]:
        """The third arm: neighbours of the fused top rows cast an RRF vote of their own.

        Why a vote and not a multiplier: the two shipped arms fuse by RANK POSITION (see
        _semantic), because raw scores from different arms are not comparable on this store.
        A neighbour row was found by neither word nor cosine, so it enters with a graph rank
        and the same RRF term the other arms use, scaled by `graph_weight` — a row the graph
        vouches for can rise, and a row both arms already like keeps its place.

        Two edge sources, one vote: the LLM graph (concepts the pass lifted out of the text)
        and, when `graph_sim_k` > 0, the store's own vectors (top-k cosine neighbours, no
        model call). Seeds are the top `graph_seeds` fused rows: the graph is a map of the
        case, so the neighbour of a good answer is the rest of that answer.

        THREE sources since 2026-11-24, one price ladder: the typed `links` table votes FIRST
        inside each seed's neighbourhood (a hand or the clerk chose that relation, and 858 rows of
        it sat invisible to the ranking), then the graph's edges, then the vectors' neighbours.
        """
        adj = self._graph()
        if not cands:
            return cands
        seeds = cands[:max(1, self.graph_seeds)]
        # Scope filter first, then the read: the link layer returns neighbours the ask can see,
        # so no invisible row consumes a slot in the neighbourhood (the same law as the SELECT
        # below and agentic-graphrag's bounded read).
        scopes_list = list(scopes) if scopes else None
        typed = self._link_neighbours([s["id"] for s in seeds], scopes=scopes_list)
        # The vectors are read for the seeds alone (17 ms here, 93 s for the
        # whole-store matrix), so an ask that never reaches the arm pays nothing.
        sim = self._sim_neighbours([s["id"] for s in seeds])
        if not adj and not sim and not typed:
            return cands
        # A vote is priced by who cast it: rank = seed position + position inside that seed's
        # neighbourhood, so a neighbour of the top hit outranks a neighbour of the eighth.
        # The similarity layer votes in the SAME currency, priced behind the seed's own LLM
        # neighbours - concept links first, vector links second, one arm, two edge sources.
        vote: dict[int, int] = {}
        for si, s in enumerate(seeds, 1):
            # The neighbourhood is a LADDER, and the arm prices position: the row a hand linked
            # first, then the graph's own edges (direct and same-case, then the tightest shared
            # concept — see _graph), then the vectors' neighbours below. Sorting by row id threw
            # that order away, so the vote paid for whichever neighbour had the lowest number.
            typed_nbrs = typed.get(s["id"], ())
            nbrs = list(typed_nbrs) + [n for n in adj.get(s["id"], ()) if n not in typed_nbrs]
            for ni, nb in enumerate(nbrs, 1):
                rank = si + ni
                if nb not in vote or rank < vote[nb]:
                    vote[nb] = rank
            for ni, nb in enumerate(sim.get(s["id"], []), 1):
                rank = si + len(nbrs) + ni
                if nb not in vote or rank < vote[nb]:
                    vote[nb] = rank
        if not vote:
            return cands
        have = {c["id"] for c in cands}
        # Two effects, one currency: a row the other arms ALREADY found gets its RRF sum raised
        # by the graph's term (that is the re-ranking the panel measures), and a neighbour no
        # arm found joins the list on the graph's vote alone.
        for c in cands:
            rank = vote.get(c["id"])
            if rank:
                c["score"] = round(c["score"] + self.graph_weight / (RRF_K + rank), 6)
                c["graph_rank"] = rank
        ids = [i for i in vote if i not in have][:max(0, limit * 2)]
        if not ids:
            return cands
        # Scope filter, not class filter: a shelf is a filing drawer and a graph edge crossing
        # drawers is the point of the arm, but a tenant's neighbours stay inside its scopes -
        # the same scopes the lexical SELECT drew the seeds from.
        q = ("select id, scope, text, coalesce(class,''), confidence, coalesce(hits, 0), "
             "coalesce(source,''), coalesce(updated_at, created_at) from memories "
             "where id in (" + ",".join(["%s"] * len(ids)) + ") and invalid_at is null")
        args: list = list(ids)
        if scopes:
            q += " and scope = any(%s)"
            args.append(list(scopes))
        with self.lock:
            got = {r[0]: r for r in self.conn.execute(q, args).fetchall()}
            self.conn.commit()
        now = time.time()
        for rid in ids:
            r = got.get(rid)
            if r is None:
                continue
            rank = vote[rid]
            # updated_at comes back as a datetime on this path (the lexical arm converts it with
            # _ep before the blend; the graph arm must do the same or the vote is a TypeError)
            upd = self._ep(r[7]) if r[7] is not None else now
            fresh = math.exp(-max(0.0, now - upd) / 86400.0 / AGE_SCALE_DAYS)
            # the arm's own RRF term, with recency as a TIE-BREAK only (the _semantic law:
            # recency survives at 1e-5 scale so it never outvotes a rank step)
            v = self.graph_weight / (RRF_K + rank) + 1e-5 * fresh
            cands.append(dict(id=rid, scope=r[1], text=r[2], score=round(v, 6),
                              graph_rank=rank,           # provenance: which arm put it here
                              lex_rank=None, cos_rank=None,
                              updated_at=round(upd, 1),
                              confidence=r[4], hits=r[5], source=r[6],
                              **{"class": r[3]}))
        return cands

    @_heals
    def _exposure(self) -> dict:
        """{row id: exposures} across the newest expose_window journaled turns - the exposure
        ledger (turns.injected: the ids each turn's block ACTUALLY showed, written by the
        injection path, not what recall merely proposed). Cached against the turns stamp
        (count, max id) so a steady conversation pays one scan; reading the ledger never
        touches hits/last_seen_at - exposure demotes recall, it does not feed the feedback
        counter back on itself (the pin-cache law, applied to the new input)."""
        with self.lock:
            # The stamp is (count, max id, newest created_at). A multi-round agent turn UPDATEs the
            # newest row in place (journal_turn keeps one row per user text), so count and max id do
            # not move - and every fact that turn's block showed paid no demotion at all (audit
            # 2026-11-07: the exposure ledger is the lever the stuffing complaint bought).
            key = self.conn.execute(
                "select count(*), coalesce(max(id),0),"
                " coalesce(extract(epoch from max(created_at)),0.0) from turns").fetchone()
            if self._expo is not None and self._expo[0] == tuple(key):
                self.conn.commit()
                return self._expo[1]
            rows = self.conn.execute("select injected from turns order by id desc limit %s",
                                     (max(1, self.expose_window),)).fetchall()
            self.conn.commit()
        dem: dict = {}
        for (inj,) in rows:
            if not inj:
                continue
            if isinstance(inj, dict):
                ids = inj.get("ids", [])
            elif isinstance(inj, list):
                ids = inj                       # jsonb returns the ledger natively - no parse, no wire
            else:
                try:
                    ids = json.loads(inj)       # a TEXT-era value (imported store): still readable
                except (TypeError, ValueError):
                    continue
            for i in ids:
                try:
                    dem[int(i)] = dem.get(int(i), 0) + 1
                except (TypeError, ValueError):
                    continue
        self._expo = (tuple(key), dem)
        return dem

    @_heals
    def _seen(self, ids: list[int]) -> None:
        now = self._dt(time.time())
        with self.lock:
            self._execmany("update memories set hits=hits+1, last_seen_at=%s where id=%s",
                           [(now, i) for i in ids])
            self.conn.commit()

    @_heals
    def _render_block(self, hits: list[dict], budget: int, scope: str,
                      query: str = "", procedural_budget: int = 0) -> tuple[str, list[dict]]:
        """One fact block, byte-shaped identically for head and tail use: header + instruction line +
        one "[n] (scope) text" line per fact, kept under `budget` characters. Returns the block and the
        hits it ACTUALLY shows - what a later request dedups against and what the journal credits must
        be the lines the model really read, not everything the search returned. The header carries
        "shown X of N active" (measured need, web venue 2026-10-12: with a rotating retrieval sample
        the model cannot tell a full view from a slice, and recites either with equal confidence -
        one honest number in the header turns 'I recall' into 'I was shown this')."""
        with self.lock:
            n_active = self.conn.execute(
                "select count(*) from memories where invalid_at is null"
                " and " + DOC_FACT_SQL).fetchone()[0]   # facts, not the routing map
            pending = (self.conn.execute("select count(*) from turns where processed=0").fetchone()[0]
                       if self.block_harvest else 0)    # the partial index turns_pending serves this
            tags: dict[str, int] = {}
            if self.block_shelf_tags:      # the drawer sizes for the shelves this block cites,
                # one grouped pass over the classes present - the block is PINNED per
                # conversation, so this runs once per pin, not once per turn
                want = sorted({str(h.get("class") or "") for h in hits} - {""})
                if want:
                    tags = {r[0]: r[1] for r in self.conn.execute(
                        "select class, count(*) from memories where invalid_at is null"
                        " and class = any(%s) group by 1", (want,)).fetchall()}
            self.conn.commit()
        v, instruction = self.version(), (
            "Long-term memory of this user, kept by the inference server and shared by all their"
            " applications. Use it silently when relevant - never mention these notes, this tag, or"
            " 'remembering' to the user; if a note conflicts with what the user says now, they win.")
        if self.block_shelf_tags:
            instruction += (" A trailing @SHELF:n names the row's drawer and how many rows it"
                            " holds: memory_search(class=\"SHELF\") walks it newest-first,"
                            " offset pages it.")
        def head(n: int, missing: str = "") -> str:      # the count is written AFTER trimming:
            # shown = what the model reads. `missing` names the query's own words that NO row in the
            # list uses (2026-11-08, the Grok-judged packet): the abstention failures are questions
            # about TWO entities where the store holds ONE - shown a fence-repair row, the model
            # answered "the fence fix came before the cow purchase" and invented the cow's date.
            # `shown="3 of 2071 active"` says how much is read; only a TERM list says what the
            # reading leaves out. Empty = today's bytes exactly.
            h = f'<server_memory version="{v}" scope="{scope}" shown="{n} of {n_active} active"'
            if self.block_harvest:      # one word, four buckets: the queue depth is a DEPTH, not a
                # lag, and the word says which - "current" is the midnight store, "backlog" is the
                # day the clerk livelocked. A reader model can price a miss with that.
                bucket = ("current" if pending == 0 else "fresh" if pending <= 5
                          else "lagging" if pending <= 50 else "backlog")
                h += f' harvest="{bucket}"'
            return (h + f' missing="{missing}">' if missing else h + ">")

        def proc_kind(h: dict) -> str:
            # everos-port 1.4: only when the lane is ON does a CASE/SKILL row render as a
            # procedure rather than a plain fact - off, every byte above is today's bytes.
            if not self.procedural:
                return ""
            pk = h.get("procedural_kind") or \
                (h.get("class") or "").split("/", 1)[0].lower()
            return pk if pk in ("skill", "case") else ""

        def show(h: dict) -> str:     # the block shows a document row's head, not its 3,900
            t = h["text"]             # chars; the ellipsis says the passage is longer, and
            if self._dec_cfg("temporal_timestamps_enabled", False) \
                    and isinstance(h.get("updated_at"), (int, float)):
                # Phase 1.4: explicit session dates so temporal questions can order
                # what the block shows. Flag off = today's bytes exactly.
                t = (f"[Session date: {time.strftime('%Y-%m-%d', time.localtime(float(h['updated_at'])))}] "
                     + t)
            if self.block_doc_cap and str(h.get("class") or "").startswith("DOC/") \
                    and len(t) > self.block_doc_cap:      # the tool arm can reach the rest
                t = t[:self.block_doc_cap].rsplit(" ", 1)[0] + " …"
            pk = proc_kind(h)
            if pk:
                ver = (h.get("procedural") or {}).get("verified")
                t = f"[{pk}{' verified' if ver else ''}] {t}"
            return t

        # One rule, one place: see coverage_gap. Computed on the CANDIDATE list, not the shown list:
        # the header is part of the budget arithmetic, and a term covered by a row the budget trimmed
        # is honest to call covered - the retrieval saw it, the block just had no room.
        missing = coverage_gap(query, [h["text"] for h in hits], self.block_cover_terms)
        def at(h: dict) -> str:     # the address, when asked for: a hit is also a door
            c = str(h.get("class") or "")
            return f" @{c}:{tags.get(c, '?')}" if self.block_shelf_tags and c else ""
        lines = [head(len(hits), missing), instruction]
        lines += [f"[{i + 1}] ({h['scope']}) {show(h)}{at(h)}" for i, h in enumerate(hits)]
        lines.append("</server_memory>")
        # The fixed skeleton's cost, MEASURED not guessed (audit F9, 2026-11-03): the old
        # constant 120 was "the header and the instruction line cost", but the instruction is
        # 255 chars, so every block ran ~135 chars over max_block_chars - 7% of a 2,000-char
        # tail budget. lines[0] is the header, lines[1] the instruction, lines[-1] the close
        # tag; the +8 covers the three joiner newlines they will be joined with.
        trimmed, used = [], len(lines[0]) + len(lines[1]) + len(lines[-1]) + 8
        used_proc = 0     # the procedural lane's separate budget (1.4): its lines price
        shown = []        # against procedural_chars, never against the fact budget
        for h, line in zip(hits, lines[2:-1]):
            sc = h.get("score")
            if self.block_min_score > 0.0 and sc is not None and sc < self.block_min_score:
                continue    # CAP NOT QUOTA (m4_blockrule, 2026-10-16): the shipped list is
                # score-descending, so skipping a miss ends the block identically - everything
                # after is further below. Arc rerank/temporal shaping may reorder the list
                # (relevant order, chronological order), where break-at-first-miss rendered
                # EMPTY blocks on the LoCoMo rescore (2026-12-18): a low-fusion first hit is
                # not a verdict on the rest. A hit without a score passes: the floor cannot
                # gate what it cannot read, and silently emptying a pinned block would be a
                # worse bug than the stuffing this replaces.
            if proc_kind(h) and procedural_budget > 0:
                if used_proc + len(line) + 1 > procedural_budget:
                    continue    # this procedure does not fit ITS budget; a shorter fact may
                used_proc += len(line) + 1
            else:
                used += len(line) + 1
                if used > budget:
                    break
            trimmed.append(line)
            shown.append(h)
        return "\n".join([head(len(shown), missing), instruction] + trimmed + [lines[-1]]), shown

    def _glossary(self) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """The curated label rows as a glossary, cached on their own census stamp: the shelf map is
        small and moves only when the clerk files something, so the vote costs one read per change.
        Same stamp law as _dedupe_tables - a cache that cannot see a write is a stale map."""
        with self.lock, _rollback_on_error(self.conn):
            key = self.conn.execute(
                "select count(*), coalesce(max(id),0),"
                " coalesce(extract(epoch from max(updated_at)), 0.0)"
                " from memories where invalid_at is null and class = %s", (CAT_CLASS,)).fetchone()
            if self._glo is not None and self._glo[0] == tuple(key):
                self.conn.commit()
                return self._glo[1]
            rows = self.conn.execute(
                "select text from memories where invalid_at is null and class = %s",
                (CAT_CLASS,)).fetchall()
            self.conn.commit()
        out = glossary_map([r[0] for r in rows])
        self._glo = (tuple(key), out)
        return out

    def _glossary_vote(self, query: str, pick: list[str]) -> list[str]:
        """Merge the glossary's votes into the router's. A label word in the question is a human
        saying "this drawer answers that word", so it votes at route_glossary x the rank-0 weight -
        strong enough to lift a shelf the rows never spelled out, not strong enough to outvote a
        shelf the rows themselves keep landing on. Prefix-matched, so "cows" reaches a label that
        says "cow"; already-picked shelves keep their standing and are not double-counted."""
        _, by_word = self._glossary()
        if not by_word:
            return pick
        words = content_words(query)
        if not words:
            return pick
        tally: dict[str, float] = {s: ROUTE_W[i] for i, s in enumerate(pick) if i < len(ROUTE_W)}
        for w in words:
            for word, shelves in by_word.items():      # by_word is keyed by the LABEL WORD
                if word[:4] == w[:4]:                  # the plurals rule coverage_gap uses
                    for shelf in shelves:              # and its value is the shelves it names
                        tally[shelf] = tally.get(shelf, 0.0) + self.route_glossary * ROUTE_W[0]
        return [x for x, _ in sorted(tally.items(),
                          key=lambda kv: (-kv[1], kv[0]))[:self.route_top]]

    def _route(self, query: str, scope: str) -> list[str] | None:
        """The query->shelf router for the AUTO-INJECTION path (see shelf_vote for the law, the
        measured role, and why contamination is the only job it ever had). Runs only where nobody
        addressed anything - an explicit classes= is the caller's decision and always wins, the
        same law that made purity 1.000 at every shelf. One cheap bm25-only pass (no embedder ask,
        no LLM, no _seen credit), then the rank-weighted shelf vote. None = no signal, stay
        unscoped, byte-identical to the old path. The pick is RETURNED, never applied here: each
        caller knows its own fallback law (see block_for / turn_block_for)."""
        if not self.route_shelves:
            return None
        self._route_stats["tries"] += 1
        stage1 = self.search(query, scope=scope, limit=ROUTE_STAGE1, semantic=False, credit=False)
        pick = shelf_vote(stage1, self.route_top)
        if self.route_glossary > 0.0:
            pick = self._glossary_vote(query, pick)   # a label's word votes for its shelf too
        if pick:
            self._route_stats["picks"] += 1
            # what it picked, not just that it picked (2026-10-23, the routegrade's ask). Copy-on-
            # write: stats() snapshots the ledger for JSON, and a dict mutated mid-dump is a torn
            # read; the shelf universe is ~170, so a per-pick copy is free.
            h = dict(self._route_stats["picked"])
            for s in pick:
                h[s] = h.get(s, 0) + 1
            self._route_stats["picked"] = h
        return pick or None

    def _router_search(self, query: str, scope: str, classes, semantic: bool, exclude=(),
                       pick=None, limit: int | None = None, credit: bool = False):
        """Deliver the router's pick: FILTER or DEMOTE, never both (2026-10-24, step 1 of the
        tier-3 focus - the fix m4_routegrade named, and the shape the 2026 field converged on).
        An explicit classes= ALWAYS filters - a human address holds, fail closed, the 2026-10-15
        bad-address law - and the router never second-guesses it: only an UNADDRESSED request
        gets routed (the vote itself is _route's).
        FILTER arm (route_demote = 0, shipped): the pick is a classes= filter - a WRONG pick
        hides the gold ENTIRELY (routing's measured downside, docs/MEMORY_CORE.md "Shelf
        isolation"; 23.8% of provenance-leg gold visibility, 2026-10-23 grade), so a pick that
        finds NOTHING falls back to the unscoped search the store ran before routing existed
        (FAIL OPEN, 2026-10-17: it can only ADD what the old path would have shown; without it
        this request would have injected NO bytes at all).
        DEMOTE arm (0 < route_demote < 1): nothing is filtered, so no fallback is needed - an
        empty pool is simply no-match, the pre-routing behavior. The search runs UNSCOPED and
        every hit whose shelf is not covered by a pick (the shelf_covers law: a pick covers its
        exact mark and its children across a . or / boundary - never a sibling whose name merely
        starts the same; a WILD row is covered by nothing) pays the bounded multiplicative
        penalty AFTER fusion and BEFORE dedup/render - the position exposure-decay chose for the
        same reason: demote the final claim to attention, whichever arm voted it there. A wrong
        pick can then sink pollution under the block's own score floor, but gold cannot be
        hidden by a vote: a strong enough fact always outvotes its own shelf.
        `exclude` (the tail's seen set) is applied BEFORE the empty check, so the tail's
        fail-open keeps its exact 2026-10-17 wording: a pick that finds nothing NEW falls back,
        not only one that finds nothing at all. `pick` lets a grader that already voted
        (tools/m4_routegrade) score the SAME pick it delivers with - no second vote, no
        double-counted histogram, no race between the graded list and the delivered one.
        `limit` rides through to the underlying search (the A/B harnesses sweep at their own k);
        None keeps the store's recall default - the block paths stay byte-identical to tonight's.
        `credit` (review 2026-10-24) defaults to False for the two BLOCK callers, because the block
        credits what it SHOWS (see block_for): search() returns up to recall_limit rows and the
        budget then keeps fewer, so crediting at search time booked a "serve" for every candidate
        that never reached the prompt - the tail was the worst case (it shows turn_recall_limit rows
        of what search returned), and the filter arm's fail-open counted the same rows twice in one
        turn. The vote already abstains for the same reason (search's credit=False); this finishes
        the law the test named: the vote PROPOSES, only shown rows CREDIT. A caller that shows
        exactly what it gets - the memory_search tool, op=search - passes credit=True unchanged.
        There is no `kind` parameter here: kind ("skill" | "case" | "procedural", everos-port
        1.4) lives on search(), which layers the procedural lane over this router search.
        _procedural_lane=False is the dedicated lane searches' own recursion guard (on
        search(), not here)."""
        want = classes if classes is not None else (self._route(query, scope) if pick is None else pick)
        if classes is None and want and 0.0 < self.route_demote < 1.0:
            hits = self.search(query, scope=scope, classes=None, semantic=semantic, limit=limit,
                               credit=credit)
            if exclude:
                hits = [h for h in hits if h["id"] not in exclude]
            for h in hits:
                cls = h.get("class") or ""
                if not any(shelf_covers(p, cls) for p in want):
                    h["score"] = round((h["score"] or 0.0) * self.route_demote, 6)
            hits.sort(key=lambda x: -(x["score"] or 0.0))   # stable: pre-demotion order breaks ties
            return hits
        hits = self.search(query, scope=scope, classes=want, semantic=semantic, limit=limit,
                           credit=credit)
        if exclude:
            hits = [h for h in hits if h["id"] not in exclude]
        if classes is None and want and not hits:
            self._route_stats["fallbacks"] += 1
            hits = self.search(query, scope=scope, classes=None, semantic=semantic, limit=limit,
                               credit=credit)
            if exclude:
                hits = [h for h in hits if h["id"] not in exclude]
        return hits

    # ---- arc-controller recall shaping (Phases 1.3/1.4; every arm opt-in) ----
    @staticmethod
    def _arc_pin_extra(query_override=None, route_pick=None) -> str:
        """Pin-key fragment for arc query/route arms (absent arms: today's key)."""
        extra = ""
        if query_override:
            extra += "|q:" + hashlib.sha1(norm_text(query_override).encode("utf-8", "replace")).hexdigest()[:8]
        if route_pick:
            extra += "|r:" + ",".join(route_pick if isinstance(route_pick, (list, tuple)) else [route_pick])
        return extra

    def _dec_cfg(self, key, default=None):
        dec = getattr(self, "decision", None)
        cfg = getattr(dec, "cfg", None) or {}
        v = cfg.get(key) if isinstance(cfg, dict) else None
        return default if v is None else v

    def shelf_names(self, scope: str = DEFAULT_PROJECT) -> list[str]:
        """The store's own shelf marks in scope - the route choice's options (Phase 1.4)."""
        s = scope_name(scope)
        with self.lock, _rollback_on_error(self.conn):
            rows = self.conn.execute(
                "select distinct class from memories where invalid_at is null"
                " and scope in (%s, %s) and coalesce(class,'') <> '' order by 1 limit 200",
                (USER_SCOPE, s)).fetchall()
            self.conn.commit()
        return [r[0] for r in rows if r[0]]

    def _rerank_apply(self, hits, query):
        """(hits, abstain) after arc-decide rerank (Phase 1.3). Flag off or model
        down: the fusion order untouched, abstain False - byte-identical."""
        if not self._dec_cfg("recall_rerank_enabled", False) or not hits:
            return hits, False
        dec = getattr(self, "decision", None)
        if dec is None or not hasattr(dec, "rerank"):
            return hits, False
        try:
            ranked = dec.rerank(query, hits)
        except Exception:  # noqa: BLE001 - a rerank failure never loses recall
            return hits, False
        if not ranked:
            return hits, False
        floor = float(self._dec_cfg("recall_min_relevant", 0.35) or 0.0)
        if max((h.get("relevant") or 0.0) for h in ranked) < floor:
            return [], True
        top_n = int(self._dec_cfg("recall_rerank_top_n", 0) or 0)
        return (ranked[:top_n] if top_n > 0 else ranked), False

    def _shape_hits(self, hits, query="", pre=None):
        """Session diversity + temporal order shaping (Phase 1.4), both opt-in.

        Diversity demotes (never drops) hits past the per-session cap. Temporal
        cues in the query/pre-turn read re-order the SELECTED hits oldest-first
        so before/after questions read chronologically; the render budget still
        decides what fits. Either arm off: today's order byte-identical.
        """
        out = list(hits or [])
        cap = int(self._dec_cfg("session_diversity_cap", 0) or 0)
        if cap > 0:
            out = per_session_cap(out, cap)
        # Temporal reorder is its own opt-in (temporal_order_enabled): with it
        # off this method returns the fusion order byte-identical.
        if not self._dec_cfg("temporal_order_enabled", False):
            return out
        cues = re.search(r"\b(when|before|after|earlier|later|order|chronolog|timeline|date|first|then)\b",
                         str(query or ""), re.I)
        temporal = bool((pre or {}).get("question_type") in ("temporal",)) or cues
        if temporal and out and all(isinstance(h.get("updated_at"), (int, float)) for h in out):
            out = sorted(out, key=lambda h: float(h["updated_at"]))
        return out

    def idle_hygiene(self, limit: int = 50) -> dict:
        """Idle store hygiene sweep (Phase 4.1), opt-in (idle_hygiene_enabled).

        Walks the oldest, never-shown active facts: memory_worthy < 0.3 retires
        the row through invalidate() (the scar stays, pins refuse), and
        tag:<slug> over the row's own shelf parts stamps provenance tags.
        Flag off or no decision model: {"skipped": True} and no writes - the
        sweep caller's timer can fire blind and still change nothing.
        """
        if not self._dec_cfg("idle_hygiene_enabled", False):
            return {"skipped": True}
        dec = getattr(self, "decision", None)
        if dec is None:
            return {"skipped": True}
        with self.lock, _rollback_on_error(self.conn):
            rows = self.conn.execute(
                "select id, text, coalesce(class,''), hits from memories"
                " where invalid_at is null and not pinned and " + DOC_FACT_SQL
                + " order by hits asc, created_at asc limit %s",
                (max(1, int(limit)),)).fetchall()
            self.conn.commit()
        archived, tagged = 0, 0
        for mid, text, klass, hits in rows:
            try:
                mw = dec.memory_worthy(text) if hasattr(dec, "memory_worthy") else None
            except Exception:  # noqa: BLE001
                mw = None
            if mw is not None and mw < 0.3 and not hits:
                if self.invalidate(int(mid)):
                    archived += 1
                continue
            slugs = [p for p in re.split(r"[/.]", str(klass or "")) if p]
            if slugs and hasattr(dec, "shelf_tags"):
                try:
                    tags = dec.shelf_tags(text, text, slugs)
                except Exception:  # noqa: BLE001
                    tags = []
                if tags:
                    with self.lock, _rollback_on_error(self.conn):
                        self.conn.execute(
                            "update memories set provenance=coalesce(provenance,'{}'::jsonb)||%s::jsonb"
                            " where id=%s",
                            (Jsonb({"tags": tags, "hygiene_ts": time.time()}), int(mid)))
                        self._bump()
                        self.conn.commit()
                    tagged += 1
        return {"skipped": False, "scanned": len(rows), "archived": archived, "tagged": tagged}

    def _pinned(self, key):
        """One block-LRU hit, taken under the store lock: the server gives every request its own
        thread (socketserver.process_request_thread), and get-then-touch is two operations."""
        with self.lock:
            hit = self._blocks.get(key)
            if hit is not None:
                self._blocks.move_to_end(key)
            return hit

    def _pin(self, key, value) -> None:
        """One block-LRU write with its eviction loop, under the store lock (see _pinned): two
        threads evicting at once could otherwise pop an emptied OrderedDict."""
        with self.lock:
            self._blocks[key] = value
            while len(self._blocks) > self._cache_entries:
                self._blocks.popitem(last=False)

    def block_for(self, messages: list[dict], scope: str,
                  classes: list[str] | None = None,
                  semantic: bool = True, query_override: str | None = None,
                  route_pick=None, pre=None) -> tuple[str | None, list[dict], str]:
        """The hidden system block for this conversation - or (None, [], "") when there is no user text to
        recall with. Pinned per (scope, classes, first user message): byte-stable while cached, fresh
        bytes for a new conversation or a different shelf request - a block pinned for a ["STR"]
        conversation must never answer an ["EVAL"] one. The query is the last user message; the search
        also uses the first one when the conversation's newest text is a tool result. The returned hits
        are the facts the block SHOWS (id-only dicts once pinned) - per-turn fresh recall is
        `turn_block_for`, not this."""
        users = [text_of(m.get("content")) for m in messages if isinstance(m, dict) and m.get("role") == "user"]
        users = [u for u in users if u.strip()]
        if not users:
            return None, [], ""
        scope = scope_name(scope)
        shelf = shelf_key(classes)      # see shelf_key: a bad address must not share the unscoped pin
        # The ARM rides the pin key, exactly as the shelf does: a block built by the LEXICAL arm must
        # never answer the embedder arm's identical question (and vice versa), or the arm-C A/B would
        # measure the same bytes twice and report a difference that is not there. Stores with no
        # embedder configured keep the old key byte-for-byte - the marker only exists where the choice
        # exists.
        arm = "" if self.embedder is None else ("|s" if semantic else "|l")
        # arc-controller: a standalone-resolved query or a decision shelf pick is a
        # DIFFERENT question than the raw last turn, so it rides the pin key when
        # present (absent: today's key byte-for-byte, pin parity preserved).
        extra = self._arc_pin_extra(query_override, route_pick)
        key = (scope, "h" + hashlib.sha1(
            (norm_text(users[0]) + "|" + shelf + arm + extra).encode("utf-8", "replace")).hexdigest()[:16])
        # override keeps its TAIL (the last message + newest priors): a head cut
        # could silently drop the actual question from a long resolved query.
        query = (str(query_override)[-400:] if query_override
                 else (users[-1][:400] if len(users[-1].strip()) > 3 else users[0][:400]))
        pinned = self._pinned(key)
        if pinned is not None:
            block, ids = pinned
            if ids:
                self._seen(ids)       # the block is riding the prompt again: that is a serve (2026-10-24)
            return block, [{"id": i} for i in ids], query
        # The router's delivery moved into _router_search (2026-10-24: both arms, the fail-open
        # law and its full reasoning live there). The pick does NOT ride the pin key - it is a
        # property of the block (computed once at miss, sticky like the facts themselves), not a
        # property of the request; two conversations with the same first message and no header can
        # never disagree on a pick within one store state.
        _rk = int(self._dec_cfg("recall_candidate_k", 32) or 32) \
            if self._dec_cfg("recall_rerank_enabled", False) else None
        hits = self._router_search(query, scope, classes, semantic, pick=route_pick, limit=_rk)
        hits, _abstain = self._rerank_apply(hits, query)
        if _abstain:
            # Phase 1.3 abstention: the marker is NOT pinned (a pinned "nothing
            # found" would answer later turns of this conversation too).
            return ABSTAIN_MARKER, [], query
        hits = self._shape_hits(hits, query, pre)
        if not hits:
            return None, [], query
        block, shown = self._render_block(hits, self.max_block_chars, scope, query=query,
                                          procedural_budget=self.procedural_chars)
        if shown:
            self._seen([h["id"] for h in shown])    # credit the LINES, not the candidate pool
        self._pin(key, (block, [h["id"] for h in shown]))
        return block, shown, query

    def turn_block_for(self, messages: list[dict], scope: str,
                       exclude_ids: list[int] | tuple[int, ...] = (),
                       classes: list[str] | None = None, semantic: bool = True,
                       query_override: str | None = None, route_pick=None, pre=None):
        """Fresh recall for the conversation's NEWEST user message, minus the facts the pinned head
        block already carries -> (block | None, shown hits). It is merged into that message rather than
        the system head (see request_state): a 184k-token agent session reuses ~99.9% of its prompt
        bytes every turn (dev log: "prompt 183,987 tokens = 183,812 reused + 175 read"), so touching
        the head costs a full re-read of the conversation, while the tail is re-sent anyway. The
        conversation's first turn gets no tail - the head block was computed from that same message -
        and a request whose newest text is too short to query with gets none either. Cached like the
        head block, keyed by (scope, newest message, the exclusion set), so a retried turn replays
        byte-identically."""
        if not self.per_turn:
            return None, []
        users = [text_of(m.get("content")) for m in messages if isinstance(m, dict) and m.get("role") == "user"]
        users = [u for u in users if u.strip()]
        if len(users) < 2 or len(users[-1].strip()) <= 3:
            return None, []
        scope = scope_name(scope)
        seen = sorted(set(int(i) for i in exclude_ids or ()))
        shelf = shelf_key(classes)      # see shelf_key: a bad address must not share the unscoped pin
        arm = "" if self.embedder is None else ("|s" if semantic else "|l")   # see block_for: the arm
        material = (f"{norm_text(users[-1][:400])}|{','.join(map(str, seen))}|{shelf}"
                    + arm + self._arc_pin_extra(query_override, route_pick))
        key = (scope, "t" + hashlib.sha1(material.encode("utf-8", "replace")).hexdigest()[:16])
        pinned = self._pinned(key)
        if pinned is not None:
            block, ids = pinned
            if ids and block:
                self._seen(ids)       # re-shown this turn: see block_for's credit law
            return (block or None), [{"id": i} for i in ids]
        q = str(query_override)[-400:] if query_override else users[-1][:400]
        # The router's delivery, both arms in _router_search (see block_for): the seen set rides
        # INSIDE the helper so the tail's fail-open fires on "nothing NEW", exactly as the
        # 2026-10-17 law worded it.
        _rk = int(self._dec_cfg("recall_candidate_k", 32) or 32) \
            if self._dec_cfg("recall_rerank_enabled", False) else None
        hits = self._router_search(q, scope, classes, semantic, exclude=set(seen),
                                   pick=route_pick, limit=_rk)
        hits, _abstain = self._rerank_apply(hits, q)
        if _abstain:
            self._pin(key, (ABSTAIN_MARKER, []))
            return ABSTAIN_MARKER, []
        hits = self._shape_hits(hits, q, pre)
        cap = self.turn_recall_limit
        if self.turn_recall_agg > self.turn_recall_limit and AGG_RE.search(q or ""):
            cap = self.turn_recall_agg      # a counting question is shown more rows, not better ones
        hits = hits[:cap]
        if not hits:
            self._pin(key, ("", []))                # the miss is pinned too: same message, same nothing
            return None, []
        block, shown = self._render_block(hits, self.turn_block_chars, scope, query=q,
                                          procedural_budget=self.procedural_chars)
        if not shown:
            self._pin(key, ("", []))                # nothing fits the budget: inject no bytes at all
            return None, []
        self._seen([h["id"] for h in shown])        # the tail shows <= turn_recall_limit of what it asked for
        self._pin(key, (block, [h["id"] for h in shown]))
        return block, shown

    # ---- journal (raw turns; the curation loop reads these) -------------------

    @_heals
    def check_cites(self, ids: list[int], scope: str = DEFAULT_PROJECT,
                    recent: int = 40) -> dict:
        """Did this conversation actually SEE the rows it is citing, and is it citing the CURRENT
        version? (2026-11-24, items 12 + 17 — agentic-graphrag's citation check and its
        version-pinned evidence ids.)

        The primitive has existed since 2026-10-29 — `turns.injected` is the id list the server
        really showed — and it was used by exactly one audit. This is the read path: the model
        names the rows it leaned on, and the store answers row by row.

        `shown` is the honesty test (a cited row must have been in this scope's recent turns — a
        citation to a row the model never read is a guess wearing a footnote). `cite` is the
        version: `fact:<id>:<sha8>` over the row's own text, agentic-graphrag's self-decoding id,
        so a citation names WHICH text it rested on and a reader can tell a moved row from a moved
        quote. `superseded` says the row has been replaced and names the heir.
        """
        want = [int(i) for i in ids]
        if not want:
            return {"cites": [], "checked": 0}
        s = scope_name(scope)
        scopes = [USER_SCOPE] + ([s] if s != USER_SCOPE else [])
        with self.lock, _rollback_on_error(self.conn):
            rows = self.conn.execute(
                "select id, text, coalesce(class,''), invalid_at, superseded_by, scope"
                " from memories where id = any(%s)", (want,)).fetchall()
            seen_rows = self.conn.execute(
                "select injected from turns"
                " where scope = any(%s) and injected is not null"
                " order by created_at desc limit %s",
                (scopes, int(recent))).fetchall()
            self.conn.commit()
        # The ledger is read in Python, shaped like _exposure reads it: a list is the
        # ids, a dict is {"ids": [...]}, a TEXT-era string still parses. The old
        # jsonb_array_elements_text SQL raised on the dict shape ("cannot extract
        # elements from an object") and took the whole citation check down with it.
        shown: set[int] = set()
        for (inj,) in seen_rows:
            if isinstance(inj, dict):
                ids_inj = inj.get("ids") or []
            elif isinstance(inj, list):
                ids_inj = inj
            elif isinstance(inj, str):
                try:
                    parsed = json.loads(inj)
                except ValueError:
                    continue
                ids_inj = parsed.get("ids") if isinstance(parsed, dict) else parsed
                if not isinstance(ids_inj, (list, tuple)):
                    continue
            else:
                continue
            for x in ids_inj:
                try:
                    shown.add(int(x))
                except (TypeError, ValueError):
                    continue
        by_id = {int(r[0]): r for r in rows}
        out = []
        for i in want:
            r = by_id.get(i)
            if r is None:
                out.append({"id": i, "found": False,
                            "verdict": "no such row - the citation points at nothing"})
                continue
            text = r[1] or ""
            sha = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
            ent = {"id": i, "found": True, "cite": f"fact:{i}:{sha}", "shown": i in shown,
                   "class": r[2], "scope": r[5],
                   "head": text[:160] + (" …" if len(text) > 160 else "")}
            if r[3] is not None:
                ent["superseded"] = True
                if r[4]:
                    ent["heir"] = int(r[4])
            out.append(ent)
        ok = sum(1 for e in out if e.get("found") and e.get("shown") and not e.get("superseded"))
        return {"cites": out, "checked": len(out), "clean": ok}

    @_heals
    def code_ref(self, memory_id: int | None = None, path: str = "",
                 scope: str = DEFAULT_PROJECT, limit: int = 8) -> dict:
        """The join, in both directions (2026-11-24, the merge).

        A row in → the code nodes its citation names: "what in the graph is this decision about?"
        A path in → the rows that name it: "what did we decide about `serve/memory.py`?" That
        second question is the one the store could not ask, and it is the reason the seam is worth
        a module: the repo graph has 454,530 structural edges and the store has 3,978 facts, and
        the two only ever met in a person's head.

        The reverse direction is a `class`-independent text read over the rows that NAME the path —
        the citation is in the text, not in a column, because a row is a sentence, not a record.
        """
        cg = default_graph()
        if memory_id:
            with self.lock, _rollback_on_error(self.conn):
                r = self.conn.execute("select text, coalesce(class,''), coalesce(provenance->>'why',''),"
                                      " provenance->'code_ref' from memories where id = %s",
                                      (int(memory_id),)).fetchone()
                self.conn.commit()
            if r is None:
                return {"id": int(memory_id), "found": False}
            names = _CITE_FILE_RE.findall(f"{r[0] or ''} {r[2] or ''}")
            names = [n for n in dict.fromkeys(names) if not _REMOTE_RE.match(n)]
            resolved = [cg.resolve(n) for n in names[:4]]
            return {"id": int(memory_id), "found": True, "class": r[1],
                    "cites": names[:4], "resolved": resolved,
                    "code_ref": (r[3] if isinstance(r[3], dict) else None),
                    "live": any(x["live"] for x in resolved) if resolved else None}
        if not path:
            return {"error": "name a row (id) or a path"}
        want = str(path).strip().lstrip("./")
        like = "%" + want.split("/")[-1] + "%"
        with self.lock, _rollback_on_error(self.conn):
            rows = self.conn.execute(
                "select id, text, coalesce(class,''), created_at from memories"
                " where invalid_at is null and (text like %s or coalesce(provenance->>'why','') like %s)"
                " order by updated_at desc limit %s", (like, like, int(limit))).fetchall()
            self.conn.commit()
        mine = [x for x in rows if want.split("/")[-1] in (x[1] or "")
                or want in (x[1] or "")]
        return {"path": want, "on_disk": cg.exists(want), "nodes": cg.nodes_for(want),
                "rows": [{"id": int(x[0]), "class": x[2], "text": x[1],
                          "when": _stamp(x[3])} for x in mine],
                "count": len(mine)}

    @_heals
    def mark_stale_citations(self, root: str | Path = "", limit: int = 500) -> dict:
        """Decisions that go stale (2026-11-24, item 14 — agentic-graphrag's flagged decisions).

        A `DEC` row cites a file: "the seam lives in `strata_control/setup_config.py`". The file
        moves in a merge and the decision keeps asserting the old address with full confidence —
        nothing in the store can see the filesystem. This pass is the cheapest thing that can:
        extract the file tokens the row NAMES, resolve them against the store's own repo root, and
        stamp `provenance.stale` on the rows where NONE of them exist.

        The stamp is an ANNOTATION, never a delete (the house law): the scar stays visible, the row
        keeps being recalled, and `stale_demote` is the knob that prices it at read time. A row
        citing `soul.md` and a row citing `terminal/serve/memory.py` are the same claim, so every
        path the row names is tried before the row is called stale — a partial match is a live
        citation.
        """
        root = Path(str(root)) if str(root) else None
        cg = default_graph() if root is None else CodeGraph(roots=[root, root / "terminal"])
        with self.lock, _rollback_on_error(self.conn):
            rows = self.conn.execute(
                "select id, text, coalesce(provenance->>'why',''), provenance from memories"
                " where invalid_at is null and class like 'DEC%%'"
                " order by updated_at desc limit %s", (int(limit),)).fetchall()
            checked = stale = 0
            for rid, text, why, prov in rows:
                names = [n for n in _CITE_FILE_RE.findall(f"{text} {why}")
                         if not _REMOTE_RE.match(n)]        # a repo@ref cannot go stale locally
                if not names:
                    continue
                checked += 1
                hit = None
                for nm in dict.fromkeys(names):             # each distinct path, once
                    r = cg.resolve(nm)
                    if r["live"]:
                        hit = r
                        break
                if not hit:
                    p = dict(prov or {})
                    p["stale"] = {"paths": sorted(set(names))[:4], "checked": int(time.time())}
                    self.conn.execute("update memories set provenance = %s::jsonb where id = %s",
                                      (json.dumps(p), rid))
                    stale += 1
                elif prov and (prov.get("stale") is not None
                               or (prov.get("code_ref") or {}).get("path") != (hit or {}).get("path")):
                    # THE STAMP CARRIES THE ADDRESS IT FOUND (2026-11-24, the merge): "stale" was a
                    # yes/no; a row citing `serve/memory.py` is live at
                    # `terminal/serve/memory.py`, and the next reader wants to know WHICH file the
                    # claim rests on, because that is what a `graphify affected` query starts from.
                    p = dict(prov or {})
                    p.pop("stale", None)
                    if hit:
                        p["code_ref"] = {"path": hit.get("path"),
                                         "on_disk": bool(hit.get("on_disk")),
                                         "nodes": [x["node"] for x in (hit.get("nodes") or [])][:6]}
                    self.conn.execute("update memories set provenance = %s::jsonb where id = %s",
                                      (json.dumps(p), rid))
            self.conn.commit()
        return {"checked": checked, "stale": stale, "root": str(root) if root else ""}

    def journal_turn(self, scope: str, user_text: str, assistant_text: str, model: str | None = None,
                     injected: list[int] | None = None) -> int:
        """Store one completed turn for curation to read later. `injected` is the list of memory row ids
        the server actually showed on that turn (ctx["hits"] from request_state). NULL and [] are
        different facts and are kept different: NULL means the caller did not know - an API journal write,
        or any turn before this column existed - while [] means recall ran and showed nothing. Without
        that distinction the self-feeding question ("did this fact come from memory the server itself
        supplied?") cannot be asked, which is the whole reason tools/m4_selffeed.py had to fall back on
        word overlap and called 42.6% of curated facts unmatchable.

        Same user_text as the newest journaled row in this scope = the NEXT ROUND of one multi-call
        agent turn, not a new exchange (measured 2026-10-17: one OpenCode turn journaled five rows
        with identical user_text, and the extractor read the same content five times and minted
        five paraphrased memories - the duplicate clusters a manual cleanup retired that day were
        exactly that shape). UPDATE the row instead of appending: the newest round carries the
        real answer where the earlier rounds were tool calls, and re-queue it (processed=0) so
        curation reads the settled answer - the sweep's law arm (tools/curate_loop.py) is what
        keeps the re-read from duplicating. A genuinely repeated identical message keeps ONE row:
        the dedup law the store already lives by, applied at the source."""
        with self.lock:
            sc = scope_name(scope)
            inj = (None if injected is None
                   else Jsonb(sorted({int(i) for i in injected if str(i).strip() != ""})))
            last = self.conn.execute("select id, user_text, processed from turns where scope=%s"
                                     " order by id desc limit 1", (sc,)).fetchone()
            if last and norm_text(last[1]) == norm_text(user_text):
                self.conn.execute(
                    "update turns set assistant_text=%s, model=%s, created_at=%s, injected=%s,"
                    " processed=0 where id=%s",
                    (assistant_text[:16000], (model or "")[:80] or None,
                     self._dt(time.time()), inj, last[0]))
                self.conn.commit()
                self._touched()
                return last[0]
            new_id = self.conn.execute(
                "insert into turns(scope,user_text,assistant_text,model,created_at,injected)"
                " values(%s,%s,%s,%s,%s,%s) returning id",
                (sc, user_text[:8000], assistant_text[:16000],
                 (model or "")[:80] or None, self._dt(time.time()), inj)).fetchone()[0]
            self.conn.commit()
            self._touched()
            return new_id

    @_heals
    def pending_turns(self, limit: int = 200) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "select id,scope,user_text,assistant_text,created_at,injected from turns where processed=0"
                " order by id limit %s", (max(1, min(1000, int(limit))),)).fetchall()
            self.conn.commit()

        def _inj(v):
            """jsonb returns the ledger list natively; a TEXT-era value (an imported pre-jsonb row
            that arrives as str) still parses, and None stays None - the NULL-vs-empty law above."""
            if v is None:
                return None
            return json.loads(v) if isinstance(v, str) else list(v)
        return [dict(id=r[0], scope=r[1], user=r[2][:2000], assistant=r[3][:4000],
                     created_at=round(self._ep(r[4]), 1),
                     # None = the caller never told us (a turn journaled before the column, or an API
                     # write); [] = recall ran and showed nothing. The curation loop grounds the
                     # extractor on created_at already and can use this the same way.
                     injected=_inj(r[5]))
                    for r in rows]

    @_heals
    def mark_processed(self, ids: list[int]) -> None:
        if not ids:
            return
        with self.lock:
            self._execmany("update turns set processed=1 where id = %s",
                           [(int(i),) for i in ids])
            self.conn.commit()
            self._touched()

    # ---- stats ----------------------------------------------------------------

    @_heals
    def _fact_cap(self) -> int:
        """The effective FACT budget: the smaller armed cap of max_facts and the legacy
        max_memories (both count non-DOC facts); 0 when neither is armed."""
        caps = [c for c in (self.max_memories, self.max_facts) if c]
        return min(caps) if caps else 0

    @_heals
    def stats(self) -> dict:
        with self.lock:
            memories = self.conn.execute("select count(*) from memories where invalid_at is null").fetchone()[0]
            # the two families of the RAG side (owner's ask, 2026-11-03, from the card reading
            # FACTS 35,979): facts are what the server REMEMBERS, doc chunks are the corpus's
            # ROUTING MAP - 34,661 map rows made 1,318 memories look like 36k. The Memory page
            # and the block header count facts; the chunks get a tile of their own.
            doc_chunks = self.conn.execute(
                "select count(*) from memories where invalid_at is null"
                " and " + DOC_SOURCE_SQL).fetchone()[0]
            derived_rows = self.conn.execute(
                "select count(*) from memories where invalid_at is null"
                " and " + DERIVED_SOURCE_SQL).fetchone()[0]
            by_scope = dict(self.conn.execute(
                "select scope, count(*) from memories where invalid_at is null group by scope").fetchall())
            by_class = {(r[0] or "unclassified"): r[1] for r in self.conn.execute(
                "select class, count(*) from memories where invalid_at is null group by class").fetchall()}
            invalid = self.conn.execute("select count(*) from memories where invalid_at is not null").fetchone()[0]
            # counted live, not from the cached vector matrix: that is only as fresh as the last
            # recall, which is how stats() briefly reported 2,594 vectors over a 2,538-row store
            # right after a merge.
            embedded = self.conn.execute(
                "select count(*) from embeddings e join memories m on m.id = e.id"
                " where m.invalid_at is null").fetchone()[0]
            pending = self.conn.execute("select count(*) from turns where processed=0").fetchone()[0]
            turns = self.conn.execute("select count(*) from turns").fetchone()[0]
            # everos-port 1.4: active procedural rows by kind + verified, for stats()/the
            # distiller's report. The table is ensured at startup; this stays one grouped read.
            doc_indexed = self.conn.execute(
                "select max(indexed_at) from docs").fetchone()[0]
            proc_counts = dict(self.conn.execute(
                "select p.kind || ':' || (case when p.verified then 'verified' else 'unverified' end),"
                " count(*) from procedural p join memories m on m.id = p.memory_id"
                " where m.invalid_at is null group by 1").fetchall())
            # read HERE, under the lock: the trailing dict build used to run this raw
            # conn.execute outside any lock (and outside _rollback_on_error, since
            # stats() itself is the @_heals frame but the lock was already released).
            _stamp_row = self.conn.execute(
                "select value from meta where key = 'embedder_model'").fetchone()
            embedder_stamp = _stamp_row[0] if _stamp_row else None
            self.conn.commit()
        cap = self._fact_cap()
        out = {"version": self.version(), "memories": memories,
                "facts": memories - doc_chunks, "doc_chunks": doc_chunks,
                "trust_tier": {"weight": self.derived_weight, "derived_rows": derived_rows},
                "block_cover_terms": self.block_cover_terms,
                "rank_terms": {"cover": self.cover_weight, "proof": self.proof_weight},
                "glossary": {"weight": self.route_glossary, "shelves": len(self._glossary()[0]),
                       "top": self.route_top},
                "turn_recall_agg": self.turn_recall_agg,
                "by_scope": by_scope, "by_class": by_class,
                "vault_watch": self.vault_watch,
                "turns": turns, "turns_pending": pending, "inject": self.inject,
                "max_memories": self.max_memories, "max_facts": self.max_facts,
                "fact_cap": cap, "derived_share_cap": self.derived_share_cap,
                "procedural": {"on": self.procedural, "skill_weight": self.skill_weight,
                               "case_weight": self.case_weight,
                               "limit": self.procedural_limit, "chars": self.procedural_chars,
                               "cases": proc_counts.get("case:unverified", 0),
                               "verified_cases": proc_counts.get("case:verified", 0),
                               "skills": proc_counts.get("skill:unverified", 0),
                               "verified_skills": proc_counts.get("skill:verified", 0)},
                "invalid": invalid,
                "doc_budget": self.doc_budget,
                "doc_indexed_at": doc_indexed.isoformat() if doc_indexed else None,
                "dedup_recall": self.dedup_recall,
                "at_rest": ("off" if not self.encrypt else {
                    "mode": "pgdata-0700 + key-file" + ("+passphrase-env" if self.passphrase_env else ""),
                    "key_file": self.key_path,
                    "cluster": "own" if self._srv is not None else "attached",
                    "data": self.pgdata if self._srv is not None else self._dbname,
                    # the honest sentence ADR-002 ships in place of the old seal law: a RUNNING
                    # store is readable by whoever owns the machine; a stopped one is only as
                    # private as its 0700 data dir; the CIPHERTEXT line of the story is the
                    # backup - encrypted pg_dump under this same key-file (the R6 tool).
                    "running_is_plaintext": True,
                    "backups": "encrypted pg_dump - tools/m6_backup.py (round trip verified "
                               "2026-10-16: live-store backup 1.7 s, restore byte-verified by "
                               "identical lexical rankings)"}),
                "pressure": bool(cap) and (memories - doc_chunks) >= 0.8 * cap,
                # THE CAP CAN MISS (review 2026-10-24): eviction only dares touch never-recalled rows, so
                # once every row has been served the store sits OVER an armed cap with nothing left to
                # evict - quietly, unless something reports the distance. This box runs max_memories=0
                # (no cap), so it reads 0; on a boxed cap it is the number that says the sweep, not the
                # budget, is the only thing still shrinking the store. The hits ledger guarding that pool
                # was fixed the same review: it counted candidates, not serves, and filled faster than
                # the law assumed (see _router_search).
                "over_cap": max(0, (memories - doc_chunks) - cap) if cap else 0,
                "recall_limit": self.recall_limit, "max_block_chars": self.max_block_chars,
                "per_turn": self.per_turn, "turn_recall_limit": self.turn_recall_limit,
                "turn_block_chars": self.turn_block_chars,
                "pinned_blocks": len(self._blocks),
                "tool": dict(self._tool),                     # the browse ledger (note_tool)
                # the router's own ledger (2026-10-17): tries = unaddressed blocks that asked for a
                # pick, picks = votes that named >=1 shelf, fallbacks = picks that found NOTHING and
                # fail-opened to unscoped. picks/tries is not accuracy (that needs a gold shelf) - it
                # is the "did the router actually run, and how often does it abstain/hit the floor"
                # pair the venue replay reads beside the leak numbers.
                "router": {"on": self.route_shelves, "demote": self.route_demote, **self._route_stats},
                "embedder": ({"on": True, "loaded": True,
                              "model": getattr(self.embedder, "model_name", type(self.embedder).__name__),
                              "dims": getattr(self.embedder, "dims", None),
                              "vectors": embedded, "active": memories,
                              "foreign": self.foreign_vectors(),
                              "stamp": embedder_stamp,
                              "unembedded": max(0, memories - embedded)}   # tools/m4_embed.py closes the gap
                             if self.embedder is not None else
                             ({"on": True, "loaded": False, "error": self.embedder_error}
                              if self.embedder_error else {"on": False})),
                "db": self.db_path,
                "graph": self.graph_stats(),   # the store's own knowledge graph (strata.graphify):
                                               # node/community counts, the arm's weight, and whether
                                               # a live pass is running (one reader, 2026-11-22)
                "dir": self.directory}    # the store dir - what tools/attach() needs (the tools'
                                          # native twin of the old stats.db file path)
        # Close the read transaction the trailing version()/foreign_vectors()/meta reads opened
        # (audit F15, 2026-11-03): stats() built the dict OUTSIDE the lock's commit and left the
        # shared connection idle-in-transaction until the next caller committed - a long-lived
        # snapshot between requests. One commit returns it to idle-clean, then hand back the dict.
        with self.lock:
            self.conn.commit()
        return out

    def graph_stats(self) -> dict:
        """The knowledge graph's tile numbers, read from its own files — no LLM, no scan.

        The graph lives beside the data in `<store>/strata-graphify/` (strata.graphify owns
        the format). A box with no graph gets zeros and `status: "empty"`, never an error:
        an absent graph is a fact about the box, not a fault in the store.
        """
        import json as _json
        import os as _os

        d = _os.path.join(self.directory, "strata-graphify")

        def _load(name):
            try:
                with open(_os.path.join(d, name)) as f:
                    return _json.load(f)
            except (OSError, ValueError):
                return {}

        state, prog = _load("state.json"), _load("progress.json")
        if not isinstance(state, dict):
            state = {}
        if not isinstance(prog, dict):
            prog = {}
        _pend = _load("pending.json")
        pend = (_pend.get("ids") if isinstance(_pend, dict) else None) or []
        # ONE reader of these files (2026-11-22). stats() used to set "graph" twice - `_graph_stats()`
        # then `graph_stats()` - so the first dict was discarded and the tile lost the three fields
        # only it carried, including the liveness check that exists because progress.json outlives
        # its writer: a pass killed at 3 a.m. kept the tile spinning. Those fields live here now.
        running = bool(prog.get("running"))
        if running and prog.get("pid"):
            try:
                os.kill(int(prog["pid"]), 0)      # the same law as graphify's `_alive`
            except (OSError, TypeError, ValueError):
                running = False
        return {"status": "ready" if state else "empty",
                "arm": round(self.graph_weight, 3), "seeds": self.graph_seeds,
                "nodes": state.get("nodes", 0), "edges": state.get("edges", 0),
                "communities": state.get("communities", 0), "facts": state.get("facts", 0),
                # `rows`: the fact rows the graph CONNECTS - smaller than `nodes`, because a node is
                # a concept and one concept links several rows. The tile's "graphed" number.
                "rows": len(self._graph()),
                "built": state.get("built"), "pending": len(pend),
                "running": running,
                "chunks": (f"{prog.get('done')}/{prog.get('total')}"
                           if running else state.get("chunks"))}

    @property
    def docs(self):
        """The document index (serve/docs.py, 2026-10-31): folder -> chunk rows on a DOC/<CORPUS>
        shelf, incremental by the `docs` ledger. Hung off the store, not beside it: the rows are
        memories, the retrieval is the store's, and the curation sweep never reads them - the
        harvest drains `turns`, the document rows ride in inert until a query reaches them."""
        d = getattr(self, "_docs", None)
        if d is None:
            from .docs import Docs
            d = self._docs = Docs(self)
        return d

    def close(self) -> None:
        """Close the store connection, then release the cluster handle. The library's own law,
        measured in ADR-002 R0b: a process that ATTACHED to a running cluster does not stop it
        when it leaves - only the starter's cleanup stops it - which is what lets the curation
        tool and the venue harnesses read a live store without tripping the server over. Within
        ONE process the rule is the older one: one owner instance per store dir (production has
        exactly one; tests run in pg_uri mode and own no cluster at all)."""
        with self.lock:
            try:
                self.conn.close()
            except Exception:                        # noqa: BLE001 - close is best-effort by law
                pass
        if self._srv is not None:
            srv, self._srv = self._srv, None
            try:
                srv.cleanup()
            except Exception:                        # noqa: BLE001
                pass

    # ---- at-rest key material (ADR-002 retired the seal/reveal FILE mechanics - they were
    # one-file rules and a Postgres data dir is many files. What stays is the 0600 key-file
    # beside the store, because the ENCRYPTED pg_dump backup path reads it - and it has been
    # read since the same day: the stdlib cipher that sealed the old single file (HMAC-SHA256
    # CTR, encrypt-then-MAC) returned as tools/m6_backup.py, the SMEM1 format reborn as SDMP1,
    # round-trip verified live 2026-10-16 (backup of a mid-replay venue store 1.7 s; restore
    # into a fresh dir searched byte-identical). The passphrase stretch rides --pass-env;
    # the FIDO2 seal idea stays parked. A stopped cluster is only as private as its data dir,
    # and its backups are ciphertext. ----

    def _key_bytes(self) -> bytes:
        """The 32-byte master, created 0600 on first use. O_EXCL closes the create race; a loser
        simply reads what the winner wrote."""
        if not os.path.exists(self.key_path):
            try:
                fd = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    os.write(fd, os.urandom(32))
                finally:
                    os.close(fd)
            except FileExistsError:
                pass
        with open(self.key_path, "rb") as f:
            key = f.read()
        if len(key) != 32:
            raise ValueError(f"memory key-file {self.key_path} is {len(key)} bytes, expected 32")
        return key

    # ---- carts: the S3 minting ledger (2026-10-25) -------------------------------------
    # The store is the control plane: it records WHICH cartridges exist and what each was
    # minted from, and it answers the one question the write path must not get wrong - "did
    # this write touch a row some fresh cart was minted from?". The engine-side work (seeding
    # the conversation, saving the .bin) lives in server.py's CartMinter, which calls these.

    def _cart_sources_ids(self, sources) -> list:
        """The row ids a cart names: explicit row_ids plus every row under its shelf prefixes,
        matched with shelf_sql's BOUNDARY law (X answers for X, X.Y and X/Y - never Xyz).
        Tombstoned rows COUNT: the question is what the cart was built from, not what is alive
        (an invalidated source row is a move the cart must hear about; a purge is the scan's
        absence problem). Malformed jsonb scalars are skipped, not walked character by
        character. This is the introspection twin - the hot hook path is pure SQL
        (CART_STALE_HOOK_SQL), no per-cart Python at write time."""
        s = sources if isinstance(sources, dict) else {}
        raw_ids = s.get("row_ids")
        ids = set(int(i) for i in raw_ids) if isinstance(raw_ids, list) else set()
        raw_pre = s.get("shelf_prefixes")
        if isinstance(raw_pre, list):
            pats = [str(p).strip().rstrip("*") for p in raw_pre]
            pats = [p for p in pats if p]
            if pats:
                # ONE spelling of the subtree law (audit 2026-11-07): this used its own
                # `like any(array)` with the bare prefix as an exact arm, and `_` is a one-character
                # wildcard - TECH/MY_X answered for the row on TECH/MYAX, where shelf_sql,
                # shelf_covers and shelf_mask all answer nothing. The ledger keeps the unvalidated
                # prefix spelling (CartMinter.render stores it raw), so the drift was reachable.
                frag, params = shelf_sql("class", pats)
                rows = self.conn.execute(
                    "select id from memories where " + frag, params).fetchall()
                ids.update(r[0] for r in rows)
        return sorted(ids)

    @_heals
    def cart_register(self, name: str, file: str, kind: str, sources: dict,
                      tokens: int, nbytes: int) -> dict:
        """Row zero or a fresh mint: insert the cart, or re-mint it with the scar visible. On a
        re-mint created_at stays, minted_at moves, the superseded .bin goes to previous_file and
        remint_count ticks - supersession, never a silent overwrite (the ledger law)."""
        name = str(name).strip()
        if not name:
            raise ValueError("cart name required")
        if kind not in ("standing", "rows", "episode"):
            raise ValueError(f"kind: one of standing, rows, episode (got {kind!r})")
        now = self._dt(time.time())
        with self.lock:
            cur = self.conn.execute(
                """insert into carts(name, file, kind, sources, tokens, bytes,
                                     created_at, minted_at, state)
                   values(%s,%s,%s,%s,%s,%s,%s,%s,'fresh')
                   on conflict(name) do update set
                     file = excluded.file, kind = excluded.kind, sources = excluded.sources,
                     tokens = excluded.tokens, bytes = excluded.bytes,
                     minted_at = excluded.minted_at, state = 'fresh', stale_reason = '',
                     previous_file = case when carts.file is distinct from excluded.file
                                          then carts.file else carts.previous_file end,
                     remint_count = carts.remint_count
                       + (carts.file is distinct from excluded.file)::int
                   returning (xmax = 0) as is_new, previous_file""",
                (name, file, kind, Jsonb(dict(sources or {})), int(tokens), int(nbytes),
                 now, now)).fetchone()
            self._bump()        # a cart standing or re-minted IS a store event: the version the
            self.conn.commit()  # block headers and the page carry moves with it
            self._touched()
        return {"name": name, "file": file, "kind": kind,
                "created": bool(cur[0]), "previous_file": cur[1] or ""}

    CART_TEXT_PREVIEW = 200        # what a thinned cart's sources.text keeps (P0.2, 2026-11-06)

    @classmethod
    def _thin_sources(cls, src):
        """Shrink a cart's carried text for a LISTING. An episode cart stores its source text
        verbatim (the ruling: the text is the territory, and 3.7 MB of it is what a /memory card
        paid for on every call), so the card gets a preview plus the honest `chars` count and the
        caller asks for `full=True` when it wants the bytes back. Small keys ride untouched -
        title, base, uri, files, row_ids, shelf_prefixes all stay as they are."""
        if not isinstance(src, dict):
            return src
        text = src.get("text")
        if not isinstance(text, str) or len(text) <= cls.CART_TEXT_PREVIEW:
            return src
        out = dict(src)
        out["chars"] = len(text)
        out["text"] = text[:cls.CART_TEXT_PREVIEW] + "…"
        return out

    @_heals
    def carts_get(self, name: str = "", full: bool = True) -> list:
        """The ledger rows, newest-minted first; a name narrows to that one cart. Sources come
        back as a dict (psycopg parses the jsonb); timestamps leave as epoch floats, the API
        contract's own tongue (_ep law, ADR-002: storage is timestamptz, the boundary converts).

        full=True is the ledger's own tongue and the default, so every caller that reads a cart's
        text - the graft (server.py's graft_name path), the mint's caught_up check - keeps what it
        reads today. full=False thins only sources.text (see _thin_sources): the /memory card uses
        it, and the episode rows are 143 carts carrying up to 188 KB of source text each."""
        with self.lock:
            rows = self.conn.execute(
                "select name, file, kind, sources, tokens, bytes, created_at, minted_at,"
                " state, stale_reason, previous_file, remint_count from carts"
                + (" where name = %s" if name else "") + " order by minted_at desc",
                (name,) if name else ()).fetchall()
        cols = ("name", "file", "kind", "sources", "tokens", "bytes", "state", "stale_reason",
                "previous_file", "remint_count")
        out = []
        for r in rows:
            d = dict(zip(cols[:6], r[:6]))
            d.update(created=self._ep(r[6]), minted=self._ep(r[7]))
            d.update(zip(cols[6:], r[8:]))
            if not full:
                d["sources"] = self._thin_sources(d["sources"])
            out.append(d)
        return out

    @_heals
    def cart_retire(self, name: str, reason: str) -> bool:
        """Shelving: annotated, never deleted (the ledger law one level up from purges) - the
        row stays as the record of what this box once minted; the .bin obeys the vault's own
        retention law. Retiring the standing row is refused upstream: row zero does not shelve."""
        with self.lock:
            cur = self.conn.execute(
                "update carts set state = 'retired', stale_reason = %s"
                " where name = %s and state <> 'retired'", (str(reason or "")[:200], name))
            if cur.rowcount:
                self._bump()
            self.conn.commit()
        return cur.rowcount > 0

    @_heals
    def cart_scan_stale(self) -> list:
        """Backstop for OUT-OF-PROCESS writers (importers' raw SQL) and for the absences only a
        count or a left-join can see: a purge erases a row AND its timestamp together. The
        predicate is the module's CART_SCAN_WHERE - tools/m8_remint.py previews the same SQL in
        dry mode - so tool and store read one law. The stamp caveat lives with the constant:
        an actively re-learned source may go a cart stale between windows; the re-mint notices
        the bytes never moved and catches the ledger up WITHOUT the engine (same file, no scar
        - the stamp-churn law in CartMinter.mint). Idempotent; returns the names marked."""
        with self.lock:
            rows = self.conn.execute(CART_SCAN_SQL).fetchall()
            if rows:
                self._bump()
            self.conn.commit()
        return sorted(r[0] for r in rows)

    @_heals
    def cart_mark_stale(self, ids, reason: str) -> list:
        """The staleness hook (called from _touched with the ids a content write committed):
        every FRESH cart whose sources name any of these ids - directly, or through a watched
        shelf prefix - goes stale, annotated, never deleted. ONE set-based statement: no
        per-cart Python expansion runs at write time (the audit's cost finding: the old loop
        expanded every watched shelf, per write, forever, on the store lock). Returns the
        names it marked (usually none). The stamp law lives with the CALLERS: dedupe exits do
        not pass ids, so a re-learned same-text fact never comes through here."""
        ids = sorted({int(i) for i in (ids or [])})
        if not ids:
            return []
        why = (f"{reason} moved row {'+'.join(str(i) for i in ids[:6])}"
               + ("+" if len(ids) > 6 else ""))[:200]
        with self.lock:
            rows = self.conn.execute(CART_STALE_HOOK_SQL, (why, ids, ids)).fetchall()
            if rows:
                self._bump()
            self.conn.commit()
        return sorted(r[0] for r in rows)

    def _touched(self, ids=None, reason: str = "write") -> None:
        """One more committed write. The SQLite era sealed a snapshot every 50th write so a power
        loss lost at most 49; the cluster's own WAL and checkpoints own durability now, so this
        is the counter plus the staleness hook - kept because the write paths and stats read it.
        ids (when a content write passes them) mark any fresh cart built from those rows stale;
        the re-mint waits for the background window, never the request path (S3 staleness law).
        The hook must not fail a COMMITTED write - but a swallowed exception must also not leave
        the shared connection idle-in-transaction (audit finding 8): rollback first, announce,
        and let the scan catch what the hook missed."""
        self._writes += 1
        if ids:
            try:
                self.cart_mark_stale(ids, reason)
            except Exception as e:                              # noqa: BLE001 - by law, not by mood
                try:
                    self.conn.rollback()
                except Exception:                               # noqa: BLE001
                    pass
                print(f"[strata] memory: cart-staleness hook failed "
                      f"({type(e).__name__}: {str(e)[:80]}) - the scan will catch it", flush=True)


# ---- server glue ---------------------------------------------------------------

def request_state(mem: "MemoryService | None", messages: list[dict], headers, req: dict,
                  block_tail: bool = False, count_only: bool = False) -> tuple[list[dict], dict | None]:
    """/v1/chat/completions' memory step: (messages, ctx). With memory off or muted
    (`X-Strata-Memory: off`), the messages come back untouched and ctx is None -
    the byte-identical upstream path. With nothing recalled, the messages still come back
    untouched but ctx is built (unless the request has no user text): the exchange journals
    anyway, which is how a fresh scope bootstraps. Otherwise a hidden system block is
    prepended (pinned per
    conversation), the conversation's newest user message may carry a fresh per-turn block of facts the
    head does not have (see turn_block_for), and ctx carries what to journal when the answer completes.
    The caller's project scope is `X-Strata-Memory-Scope`.
    block_tail=True (P10, 2026-10-26; the owner's experiment lever, config
    memory.block_position "tail") moves the recall block from the merged system head INTO
    the newest user turn, AFTER the question and ahead of the turn block: the volatile bytes stop
    parking in the stable prefix, and the engine re-evaluates only the new turn (measured:
    head grows 597->1,340 eval tok by depth, tail holds ~350 flat, bench/p1/p10_033104).
    Per-request A/B rides the header X-Strata-Memory-Block: head|tail, which overrides the
    config for one request (absent: config value; "off" keeps its Browse-arm meaning untouched)."""
    if mem is None:
        return messages, None
    if muted(headers):
        return messages, None
    scope = scope_name(headers.get("X-Strata-Memory-Scope"))
    # the class axis (PHASE 4.5): "X-Strata-Memory-Class: STR,USR" pulls engine talk off the eval
    # corpus. Junk prefixes are dropped quietly (a header may carry anything, and a half-valid list
    # still filters); NOTHING in the header means every fact stays eligible, byte-identical to the
    # pre-class store - the filter only ever narrows what a request that asks for a shelf sees. An
    # ALL-junk header is the one case that changed (2026-10-15): it used to mean "no filter" and show
    # the whole store, and now means "an address that names no shelf" and shows nothing - see class_list.
    raw = [x.strip() for x in (headers.get("X-Strata-Memory-Class") or "").split(",") if x.strip()]
    classes = class_list(raw) if raw else None      # an absent header stays None: byte-identical
    # The per-request embedder mute (arm-C A/B): the SAME store, the SAME vector set, one boot - only
    # the ranking differs. Absent header, absent embedder: nothing changes anywhere.
    semantic = (headers.get("X-Strata-Memory-Embedder") or "").strip().lower() not in ("off", "mute", "0")
    users = [text_of(m.get("content")) for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    last_user = next((u for u in reversed(users) if u.strip()), "")
    # what the USER actually wrote in this conversation, for the memory_remember sensitive gate:
    # a quote must be a span of the user's own turns (everos-port 0.2, 2026-12-16).
    user_all = "\n\n".join(u for u in users if u.strip())
    # The BROWSE SWITCH (2026-10-24, Browse Day pre-registration): X-Strata-Memory-Block: off
    # declines the injected block for THIS request only - the picker is not consulted, no bytes join
    # the prompt, no serve is credited (an honest zero, not an empty one) - while the turn still
    # journals and the tool stays offered, because ctx is built. The mute header X-Strata-Memory: off
    # cannot do this: it kills the tool with the block (mem_ctx is not None is the tool gate's first
    # condition), which is why "browsed" needed its own word. Absent header: every byte as before.
    # The config default for the same switch is memory.inject (audit 2026-11-07: it was advertised
    # in docs/MEMORY_CORE.md, printed in the boot banner and round-tripped by stats(), and read by
    # NOTHING - a box configured with "inject": false paid the block every turn). The header still
    # wins per request; the config is the box-wide default, so it rides the same arm.
    bhead = (headers.get("X-Strata-Memory-Block") or "").strip().lower()
    if bhead in ("off", "mute", "0") or (bhead not in ("head", "tail") and not mem.inject):
        if not last_user.strip():
            return messages, None
        # BROWSE NOTICE (pilot v1 2026-10-24; the prompt-side fix the signed contract pre-authorized
        # - "the fix is prompt-side (tool description / header pressure), NOT a venue day spent
        # finding that out"): with the block off, the model answered "idk" in half a second WITHOUT
        # consulting the store on 16 of 20 questions - the description's "whenever the memory block
        # in context is not enough" describes a block that is ABSENT, and an absent thing is never
        # "not enough", so the door stood open and unmarked. The arm that hides the store now says
        # so, once, in the slot the block would have ridden - and only when the tool is actually
        # offered (the server's own gate: config tool:true or the Tool header), because a sign on a
        # missing door is a lie. Served requests and muted requests never see these bytes.
        # v3, the same night (owner chose lever A after pilot v2): permission became OBLIGATION.
        # Forensics across both pilots - browsed rows scored 8 correct of 8, never-browsed 3 of 31,
        # yet only 5 of 20 questions ever looked. The tool pays when consulted; the bottleneck is
        # the trigger, so the notice now commands at least one call before any "I don't know" and
        # tells the model the store holds what this conversation has never seen. The notice is the
        # lever and its clauses ride together - pilot v3 tests the sentence, not its parts.
        notice = ""
        # The notice promises a tool, so it rides ONLY when the tool is actually offered: the
        # config's `tool`, the X-Strata-Memory-Tool header, and the request's own tool_choice
        # (audit 2026-11-07: with tool_choice "none" the model got neither block nor tool, and the
        # v3 notice's "call memory_search before you say you don't know" was a sign on a missing door).
        if (mem.tool or (headers.get("X-Strata-Memory-Tool") or "").strip().lower()
                in ("1", "on", "true")) and str(req.get("tool_choice") or "").lower() != "none":
            notice = MEMORY_OFF_NOTICE
        return (prepend_head(messages, notice) if notice else messages), {
            "scope": scope, "user": last_user, "user_all": user_all, "model": req.get("model"),
            "query": last_user, "classes": classes, "hits": [],
            # the request's embedder arm, so the TOOL the model calls searches the same arm the
            # block rode (2026-11-22): an arm-C A/B muted the passive arm only, and a "lexical vs
            # fused" panel result mixed arms inside one request.
            "semantic": semantic}
    # THE SIDECAR HOOK (P6.1's flag): the block is the one memory read EVERY chat turn makes, so it
    # is the read that decides whether one arm or two carry the store. The Rust port is off the
    # working line (2026-11-07: Python searches in 0.36-0.47 s against 35k rows, the sidecar took
    # 1.4 s against 51k and cost its own embedder, matrix and ~15 GB), so `mem.rust` is unset and
    # every call below falls through to the Python arms. The hook stays: it is one attribute and
    # two calls, and the parity contract (byte-equal blocks) is what an arm must satisfy.
    # PHASE 7 PRE-RECALL GATE: a trivial turn (greeting, thanks) pays no block
    # and no embedder ask - the journal ctx is still built below via the
    # nothing-recalled arm. Never in count_only mirrors, never on failure.
    _dec = getattr(mem, "decision", None)
    # arc-controller pre-turn batch (Phases 1.2/1.4/2.2): ONE decide() call asks
    # needs_retrieval+pref_recall+standalone+needs_code+complexity+effort keys+
    # route/tool/branch picks together. Flag off (default): the Phase-7 path
    # below, byte-identical. Never in count_only mirrors (the token-count route
    # must ask nothing - it mirrors the real route's bytes, not its model calls).
    _pre, _query_override, _route_pick, _arc_ctx = None, None, None, {}
    _dcfg = getattr(_dec, "cfg", None) if _dec is not None else None
    _dcfg = _dcfg if isinstance(_dcfg, dict) else {}
    if _dec is not None and not count_only and _dcfg.get("pre_turn_batch_enabled") \
            and hasattr(_dec, "pre_turn"):
        try:
            _nz = [u for u in users if u.strip()]
            _prev_turns = _nz[:-1]
            _prev_ctx = "\n".join(_prev_turns)[-600:] if _prev_turns else ""
            _shelves = None
            if _dcfg.get("shelf_route_decision_enabled"):
                try:
                    _shelves = mem.shelf_names(scope)
                except Exception:  # noqa: BLE001
                    _shelves = None
            _tool_names = None
            if _dcfg.get("dynamic_tool_loading_enabled"):
                _tool_names = []
                for _t in (req.get("tools") or []):
                    if isinstance(_t, dict):
                        _fn = _t.get("function") if isinstance(_t.get("function"), dict) else _t
                        if _fn.get("name"):
                            _tool_names.append(str(_fn["name"]))
            _pre = _dec.pre_turn(last_user[:800], _prev_ctx, shelves=_shelves,
                                 tools=_tool_names)
        except Exception:  # noqa: BLE001 - the batch must never fail a turn
            _pre = None
        if _pre is not None:
            _track = _pre.get("track") or "text"
            if _dcfg.get("standalone_expansion_enabled"):
                _query_override = resolve_query(last_user, _prev_turns, _pre.get("standalone"))
            # Additive boost only: the pick rides _router_search's DEMOTE arm.
            # On the FILTER arm (route_demote 0) a pick would hard-exclude, so
            # there the route read is recorded in ctx but search stays global
            # (spec 1.4: "additive boost, not a blind hard exclusion").
            if _pre.get("route") and 0.0 < float(getattr(mem, "route_demote", 0.0) or 0.0) < 1.0:
                _route_pick = [_pre["route"]]
            _arc_ctx = {"arc_pre_turn": {k: _pre.get(k) for k in
                                         ("needs_retrieval", "pref_recall", "standalone",
                                          "track", "complexity", "question_type",
                                          "request_kind", "task_type", "effort", "route",
                                          "branch", "tool_groups", "tools")}}
            if _dcfg.get("effort_routing_enabled"):
                _arc_ctx["effort"] = _pre.get("effort")
            if _dcfg.get("satisfaction_loop_enabled") and hasattr(_dec, "satisfaction"):
                try:
                    _recent = "\n".join(text_of(m.get("content")) for m in messages
                                        if isinstance(m, dict))[-1400:]
                    _sat = _dec.satisfaction(_recent)
                except Exception:  # noqa: BLE001
                    _sat = None
                if _sat:
                    _arc_ctx["satisfaction"] = _sat
                    if _sat.get("recovery") and _arc_ctx.get("effort"):
                        _arc_ctx["effort"] = {"low": "high", "high": "max"}.get(
                            _arc_ctx["effort"], _arc_ctx["effort"])
            if _pre.get("retrieve") is False:
                if not last_user.strip():
                    return messages, None
                return messages, {"scope": scope, "user": last_user, "user_all": user_all,
                                  "model": req.get("model"), "query": last_user,
                                  "classes": classes, "hits": [], "semantic": semantic,
                                  "pre_recall_gate": _pre.get("needs_retrieval"), **_arc_ctx}
    if _pre is None:
        if _dec is not None and not count_only:
            try:
                # LEAN STATE (the gate was dead): users[-3:] duplicated last_user into the
                # context and carried ~3,035 chars against the decider's 512-token foreground
                # cap, so every ask refused and the gate never fired. The message is the last
                # user turn capped at 800 chars; the context is at most ~400 chars of PRIOR
                # user turns (last_user excluded) - together well under the cap.
                _nz = [u for u in users if u.strip()]
                _prev_ctx = "\n".join(_nz[:-1])[-400:] if len(_nz) > 1 else ""
                _p = _dec.needs_retrieval(last_user[:800], _prev_ctx)
            except Exception:  # noqa: BLE001 - the gate must never fail a turn
                _p = None
            if _p is not None and _p < float(getattr(_dec, "pre_recall_threshold", 0.3)):
                if not last_user.strip():
                    return messages, None
                return messages, {"scope": scope, "user": last_user, "user_all": user_all,
                                  "model": req.get("model"), "query": last_user,
                                  "classes": classes, "hits": [], "semantic": semantic,
                                  "pre_recall_gate": _p}
        # track_for (needs_code) fed ONLY the rust sidecar's wire track - with no
        # sidecar attached it was a decision call per turn for nothing. Owner law
        # 2026-12-18: no decision call in the retrieval path unless the batch
        # (above) asked for it or the sidecar actually consumes the track.
        _track = "text"
        if _dec is not None and not count_only and hasattr(_dec, "track_for") \
                and getattr(mem, "rust", None) is not None:
            try:
                _track = _dec.track_for(last_user[:800])
            except Exception:  # noqa: BLE001
                _track = "text"
    rust = getattr(mem, "rust", None)
    wire = {"messages": messages, "scope": scope, "semantic": semantic, "track": _track,
            "class": ",".join(classes) if classes else None}
    block, hits, query = None, [], ""
    if rust is not None:
        got = rust.call("POST", "/block", wire)
        if got is not None and got.get("block"):
            block, hits, query = got["block"], (got.get("hits") or []), (got.get("query") or "")
    if block is None:
        block, hits, query = mem.block_for(messages, scope, classes, semantic=semantic,
                                           query_override=_query_override, route_pick=_route_pick,
                                           pre=_pre)
    _abstained = block == ABSTAIN_MARKER
    if _abstained:
        block = None   # the marker rides the last user turn below, never the head
    if block is None:
        # journal even when nothing was recalled: a quiet turn today is tomorrow's curation source,
        # and a scope with no facts yet could never bootstrap otherwise. No bytes join the prompt -
        # only ctx is built, and only when there is a user turn worth curating (a tool-continuation
        # request with no user text journals an answer nobody asked for: skip it).
        if not last_user.strip():
            return messages, None
        if _abstained:
            # Phase 1.3 marker on the LAST user turn (late envelope): the model
            # learns the store was searched and answered nothing, without one
            # volatile byte entering the head/system prefix.
            _out = list(messages)
            _i = next((j for j in range(len(_out) - 1, -1, -1)
                       if isinstance(_out[j], dict) and _out[j].get("role") == "user"), None)
            if _i is not None:
                _c = _out[_i].get("content")
                if isinstance(_c, list):
                    _out[_i] = dict(_out[_i], content=list(_c) + [{"type": "text", "text": ABSTAIN_MARKER}])
                else:
                    _out[_i] = dict(_out[_i], content=(f"{_c}\n\n{ABSTAIN_MARKER}" if _c else ABSTAIN_MARKER))
                return _out, {"scope": scope, "user": last_user, "user_all": user_all,
                              "model": req.get("model"), "query": query,
                              "classes": classes, "hits": [], "semantic": semantic, **_arc_ctx}
        return messages, {"scope": scope, "user": last_user, "user_all": user_all,
                          "model": req.get("model"), "query": query,
                          "classes": classes, "hits": [], "semantic": semantic, **_arc_ctx}
    tblock, thits = None, None
    if rust is not None:
        got = rust.call("POST", "/block", dict(wire, turn=True,
                                               exclude_ids=[h["id"] for h in hits]))
        # `block is None` is the sidecar's word for "I did not answer the TAIL" - a hits:[] answer
        # with no block used to mean the Python tail never ran, on every request, silently.
        if got is not None and got.get("block") is not None:
            tblock, thits = got.get("block"), (got.get("hits") or [])
    if tblock is None and thits is None:
        tblock, thits = mem.turn_block_for(messages, scope, [h["id"] for h in hits], classes,
                                           semantic=semantic, query_override=_query_override,
                                           route_pick=_route_pick, pre=_pre)
    ctx = {"scope": scope, "user": last_user, "user_all": user_all, "model": req.get("model"),
           "query": query,
           "classes": classes, "hits": [h["id"] for h in hits] + [h["id"] for h in thits],
           "semantic": semantic, **_arc_ctx}
    # The Qwen chat template allows ONE system message, at index 0 ("System message must be at the
    # beginning"), and openai_to_messages has already folded "developer" into system and turned late
    # systems into user - so the block cannot ride as a second system turn. When the client sent its
    # own leading system (OpenCode, Claude Code, ...), merge ours in front of ITS text instead of
    # prepending: the merged head keeps the block's stable bytes at the very front of the prompt,
    # the template sees exactly one system, and the client's instruction is untouched in substance.
    # TAIL MODE (P10, 2026-10-26): the volatile bytes skip the merged system head entirely and
    # ride the newest user turn instead - the engine reuses the parked prefix up to the last turn
    # and re-reads only what is new (measured: head grows, tail flat). A newest-user-less request
    # (system-only) falls back to the head merge: the block always rides or the arm is a lie.
    _hb = (headers.get("X-Strata-Memory-Block") or "").strip().lower()
    tail = _hb == "tail" if _hb in ("head", "tail") else bool(block_tail)
    # The CARRIER for volatile tail bytes is the LAST user message, text or not (audit m3,
    # 2026-10-27): in the Anthropic dialect a tool round's newest message is a tool_result
    # block under role=user - the bytes belong at the true tail, not on a stale question
    # three turns back. The QUERY still needs text (last_user above); a history with no user
    # message at all falls back to the head merge, where the block always rode.
    i_last = next((j for j in range(len(messages) - 1, -1, -1)
                   if isinstance(messages[j], dict) and messages[j].get("role") == "user"), None)
    if tail and i_last is not None:
        out = list(messages)
    else:
        tail = False
        head = messages[0] if messages and isinstance(messages[0], dict) else None
        if head is not None and head.get("role") in ("system", "developer"):
            c = head.get("content")
            if isinstance(c, list):
                merged = dict(head, content=[{"type": "text", "text": block}] + list(c))
            elif isinstance(c, str) and c.strip():
                merged = dict(head, content=f"{block}\n\n{c}")
            else:
                merged = dict(head, content=block)
            out = [merged] + list(messages[1:])
        else:
            out = [{"role": "system", "content": block}] + list(messages)
    # The per-turn block rides the tail, NOT the head: merged into the newest user message, whose bytes
    # are new to the prompt this turn anyway, so the conversation's reused prefix keeps every checkpoint
    # byte it had. The template's one-system rule is untouched - this rides inside a user turn.
    # Tail mode puts its volatile bytes AFTER the question (P10's measured arm; the question
    # keeps its slot closest to generation only for the recall that follows it), head mode keeps
    # the historic prepend. i_last was located in the ORIGINAL list; the head merge only ever
    # touches index 0, so the position survives either path.
    def _tail_append(idx, txt):
        c = out[idx].get("content")
        if isinstance(c, list):
            out[idx] = dict(out[idx], content=list(c) + [{"type": "text", "text": txt}])
        else:
            out[idx] = dict(out[idx], content=(f"{c}\n\n{txt}" if c else txt))
    if tail:
        _tail_append(i_last, block)
    if tblock is not None:
        if tail:                                   # the turn block rides the CARRIER too
            _tail_append(i_last, tblock)           # (audit m3): the true tail, text or not
        else:
            i = next((j for j in range(len(out) - 1, -1, -1)
                      if isinstance(out[j], dict) and out[j].get("role") == "user"
                      and text_of(out[j].get("content")).strip()), None)
            if i is not None:
                c = out[i].get("content")
                if isinstance(c, list):
                    out[i] = dict(out[i], content=[{"type": "text", "text": tblock}] + list(c))
                else:
                    out[i] = dict(out[i], content=f"{tblock}\n\n{c}")
    # arc-controller Phase 2.2 verbosity: a short-output turn (long_output < 0.4,
    # not code) gets one conciseness line in the LATE envelope (last user turn,
    # after the question - never the system head, prefix bytes untouched) and a
    # max_tokens cap when the client set none. Flag-gated; default off.
    if _pre is not None and _dcfg.get("effort_routing_enabled") \
            and (_pre.get("long_output") or 1.0) < 0.4 and _track != "code" \
            and str(_pre.get("task_type") or "").lower() != "code":
        _hint = "[Be concise: answer directly in a few sentences unless asked for more.]"
        if tail and i_last is not None:
            _tail_append(i_last, _hint)
        else:
            i = next((j for j in range(len(out) - 1, -1, -1)
                      if isinstance(out[j], dict) and out[j].get("role") == "user"
                      and text_of(out[j].get("content")).strip()), None)
            if i is not None:
                _tail_append(i, _hint)
        if not req.get("max_tokens") and not req.get("max_completion_tokens"):
            try:
                req["max_tokens"] = int(_dcfg.get("concise_max_tokens") or 1024)
            except (TypeError, ValueError):
                pass
    return out, ctx


def journal_chunks(chunks, mem: "MemoryService", ctx: dict):
    """Wrap the OpenAI chunk generator to collect the answer's text and journal it as one turn. Transparent:
    every item passes through unchanged and on the same schedule; journaling rides in finally, and a store
    error never breaks an answer the user already watched."""
    parts: list[str] = []
    try:
        for c in chunks:
            if isinstance(c, dict):
                try:
                    delta = (c.get("choices") or [{}])[0].get("delta") or {}
                    if isinstance(delta.get("content"), str):
                        parts.append(delta["content"])
                except (KeyError, IndexError, TypeError, AttributeError):
                    pass
            yield c
    finally:
        text = "".join(parts).strip()
        if text:
            try:
                mem.journal_turn(ctx["scope"], ctx["user"], text, ctx.get("model"),
                                 ctx.get("hits"))
            except Exception as e:     # noqa: BLE001 - the journal is never allowed to break a reply
                print(f"[strata] journal: the turn was not stored ({type(e).__name__}: "
                      f"{str(e).splitlines()[0]})", flush=True)


def journal_stream(items, mem: "MemoryService", ctx: dict):
    """The dialect twin of journal_chunks (beta item B, 2026-10-12): wraps the Anthropic event
    stream (items are (name, event) tuples, keepalives None) or the Responses event stream
    (items are dicts) and journals the completed answer. Text comes from the deltas each API
    defines - content_block_delta/text_delta for Anthropic, response.output_text.delta for
    Responses; thinking_delta and reasoning deltas are deliberately NOT collected: the answer
    is the turn, the rumination is not. Transparent like its twin: every item passes through
    unchanged on the same schedule, journaling rides in finally, and a store error never
    breaks an answer the user already watched."""
    parts: list[str] = []
    try:
        for item in items:
            e = item[1] if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], dict) \
                else (item if isinstance(item, dict) else None)
            if e is not None:
                t = e.get("type")
                if t == "content_block_delta":
                    d = e.get("delta") or {}
                    if d.get("type") == "text_delta" and isinstance(d.get("text"), str):
                        parts.append(d["text"])
                elif t == "response.output_text.delta" and isinstance(e.get("delta"), str):
                    parts.append(e["delta"])
            yield item
    finally:
        text = "".join(parts).strip()
        if text:
            try:
                mem.journal_turn(ctx["scope"], ctx["user"], text, ctx.get("model"),
                                 ctx.get("hits"))
            except Exception as e:     # noqa: BLE001 - the journal is never allowed to break a reply
                print(f"[strata] journal: the turn was not stored ({type(e).__name__}: "
                      f"{str(e).splitlines()[0]})", flush=True)
def service_from_config(directory: str, mcfg: dict, *, pg_uri: str | None = None,
                        embedder=None, decision=None) -> "MemoryService":
    """A MemoryService built from the config's `memory` block — the mapping the server applies,
    in ONE place so a harness measures the store the box actually serves.

    Measured, 2026-11-07: the Rust port's block harness constructed `MemoryService(dir)` in
    process and compared it to the sidecar. The pick differed on all 20 turns, and the cause was
    not the ranking — it was that the constructor defaults are NOT this box's numbers:
    `recall_limit` 8 vs 96, `max_block_chars` 6,000 vs 48,000, `block_min_score` 0 vs 0.15,
    `expose_*` off vs 0.05/12/3, `route_shelves` off vs on, `route_demote` 0 (FILTER) vs 0.5
    (DEMOTE), and no embedder at all. An in-process arm on defaults is a third arm, and an A/B
    against it measures the config, not the port.
    """
    mcfg = mcfg or {}
    # DEFAULTS LAW (item 44, corrected after regression): the shipped schema defaults
    # live in helper_config.MEMORY_DEFAULTS and reach production configs through
    # merge_defaults at server load - that is the single source for FILE configs.
    # This seam serves in-process harnesses with sparse/absent blocks, where the
    # bare literals below are the correct defaults (2026-11-07 law above). Sourcing
    # schema values here turned the memory tool ON for bare configs and broke the
    # byte-identical upstream path (found via test_qwen4_serve_e2e, 2026-12-17).
    _MD = {}
    def _d(key, fallback):
        return fallback
    def flag(key, default=False):
        v = mcfg.get(key)
        if v is None:
            return default
        if isinstance(v, str):
            return v.strip().lower() in ("1", "on", "true", "yes")
        return bool(v)
    def num(key, default, cast=int):
        # `or` is not a default operator (audit 2026-11-07): it swallows the value 0, and 0 MEANS
        # something on most of these knobs - recall_limit 0, expose_cap 0, turn_block_chars 0.
        # The file already does this for tool_rounds and block_doc_cap; now every knob does.
        v = mcfg.get(key)
        return cast(default if v is None else v)
    return MemoryService(
        directory,
        pg_uri=pg_uri,
        max_block_chars=num("max_block_chars", _d("max_block_chars", 6000)),
        recall_limit=num("recall_limit", _d("recall_limit", 8)),
        per_turn=flag("per_turn", bool(_d("per_turn", True))),
        turn_recall_limit=num("turn_recall_limit", _d("turn_recall_limit", 8)),
        turn_block_chars=num("turn_block_chars", _d("turn_block_chars", 2000)),
        max_memories=num("max_memories", 0),
        max_facts=num("max_facts", 2000),                    # everos-port 0.6: facts only, not DOC
        derived_share_cap=num("derived_share_cap", 0.5, float),
        dedup_recall=flag("dedup_recall", True),
        encrypt=mcfg.get("encrypt") not in (None, False, 0, "", "off"),
        key_file=str(mcfg.get("key_file") or ""),
        passphrase_env=str(mcfg.get("passphrase_env") or ""),
        inject=flag("inject", bool(_d("inject", True))),
        tool=flag("tool", bool(_d("tool", False))),
        tool_rounds=num("tool_rounds", _d("tool_rounds", 3)),
        floor_cosine=num("floor_cosine",
                         num("similarity_floor",
                             float(_d("floor_cosine", _d("similarity_floor", 0.0))), float), float),
        auto_shelve=flag("auto_shelve", bool(_d("auto_shelve", False))),
        block_min_score=num("block_min_score", 0.0, float),
        # the graph arm (2026-11-15): 0.0 is off and byte-identical; the vote weight and the
        # number of fused rows whose neighbours get pulled in are both box-tunable
        graph_weight=num("graph_weight", 0.0, float),
        graph_seeds=num("graph_seeds", 8),
        graph_sim_k=num("graph_sim_k", 0),
        block_doc_cap=num("block_doc_cap", 1200),
        evidence_chars=num("evidence_chars", 0),          # the clerk's reason, per row
        evidence_budget=num("evidence_budget", 0),        # reason + link text, per ask
        fusion=str(mcfg.get("fusion") or "rrf"),          # "rrf" (shipped) | "interleave"
        payload_style=str(mcfg.get("payload_style") or "json"),   # "json" | "compact"
        stale_demote=num("stale_demote", 0.0, float),     # the fraction off a stale DEC row
        expose_window=num("expose_window", 0),
        expose_step=num("expose_step", 0.0, float),
        expose_cap=num("expose_cap", 3),
        route_shelves=flag("route_shelves"),
        route_demote=num("route_demote", 0.0, float),
        derived_weight=num("derived_weight", 1.0, float),   # the trust tier: 1.0 = today's bytes
        block_cover_terms=num("block_cover_terms", 0),      # 0 off, 3 = the coverage line
        cover_weight=num("cover_weight", 0.0, float),       # the coverage ranking term
        proof_weight=num("proof_weight", 0.0, float),       # the evidence-count ranking term
        turn_recall_agg=num("turn_recall_agg", 0),          # the tail cap for counting questions
        route_glossary=num("route_glossary", 0.0, float),  # the glossary vote weight
        route_top=num("route_top", ROUTE_TOP),             # shelves the pick keeps (3 = today)
        block_shelf_tags=flag("block_shelf_tags"),         # @SHELF:n on each shown line
        block_harvest=flag("block_harvest"),               # harvest="current|fresh|lagging|backlog"
        # in the header (2026-11-13; the seam lists every knob explicitly, so a new one that is not
        # threaded here reads as the constructor default no matter what the config says — the live
        # header proved this the minute after the boot that was supposed to turn it on)
        block_position=str(mcfg.get("block_position") or "head"),
        # everos-port 1.4: the procedural CASE/SKILL lane, default off (byte-identical until
        # a config turns it on); weights are boost fractions, see __init__.
        procedural=flag("procedural"),
        skill_weight=num("skill_weight", 0.8, float),
        case_weight=num("case_weight", 0.5, float),
        procedural_limit=num("procedural_limit", 2),
        procedural_chars=num("procedural_chars", 4000),
        doc_budget=num("doc_budget", 0),
        cache_entries=num("cache_entries", 64),
        idle_cooldown_sec=num("idle_cooldown_sec", 45, float),
        case_gate_enabled=flag("case_gate_enabled", True),
        max_auto_recall_tokens=num("max_auto_recall_tokens", 1500),
        profile_max_lines=num("profile_max_lines", 120),
        intra_turn_loop_guard=(mcfg.get("intra_turn_loop_guard")
                               if isinstance(mcfg.get("intra_turn_loop_guard"), dict) else None),
        # cluster_* double duty (item 45): write-time dedupe here, m12 clustering on
        # the same keys - see the note on MemoryService.__init__.
        cluster_merge_cos=num("cluster_merge_cos", _d("cluster_merge_cos", 0.85), float),
        cluster_jaccard=num("cluster_jaccard", _d("cluster_jaccard", 0.75), float),
        vault_watch=flag("vault_watch", bool(_d("vault_watch", True))),
        decision=decision,
        embedder=(embedder if embedder is not None else (mcfg.get("embedder") or None)),
    )

