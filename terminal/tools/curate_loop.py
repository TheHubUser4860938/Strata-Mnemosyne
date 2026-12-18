#!/usr/bin/env python3
"""tools/curate_loop.py - T5-M1 spike: the curation loop over the journal backlog (plan §11).

What is missing today, measured 2026-10-11: the store journals every conversation turn but
nothing processes them - 429 of 429 journaled turns PENDING (GET /memory stats). This spike IS
the missing loop, end to end:

  drain turns_pending (POST /memory {"op":"turns"})
  -> EXTRACT question-shaped candidates (one muted generation per turn: FACT || PROBE || GOLD
     || SCOPE lines; the self-probe step the scorer forces - a free-text fact is only
     scoreable once the model can state a question only that fact answers)
  -> COLD-SCORE every candidate: 3 passes, probe asked muted on the same channel discipline
     the C-series banked (reasoning off, temperature 0.8, X-Strata-Memory: off, geometry
     usage.prompt_tokens == local render else that ask is VOID for that candidate)
  -> FOUR-WAY novelty sort (plan §11):
       FILL        0/3 gold, answers idk           -> weights cannot reach it: STORE
       STABILIZE   1-2/3 gold                      -> weak/unstable prior: STORE
       CORRECT     0/3 gold, all 3 CONFABULATE     -> memory must OVERRIDE a wrong prior:
                                                     STORE flagged (priority injection later)
       DONT-STORE  3/3 gold                        -> weights already own it: log only
     (0/3 with a MIX of idk and confabulation stays FILL with a mixed flag - the confab-vs-idk
     line is the claim, a half-shimmer answer does not support it)
  -> remember(source="curation-<date>", provenance={turn_id, probe, gold, cold answers, cls})
     via POST /memory - the review list is then just "list by source tag"
  -> mark turns processed (direct SQLite: WAL + busy_timeout 5000 per serve/memory.py:114-118,
     cross-process writes are safe; the product form moves this to a server-side job with a
     "mark" op)
  -> print the review list grouped by class.

Modes: default = one-shot drain of everything pending (--limit caps turns this run).
--sweep = the hot-loop shape: batches gated on SUSTAINED engine quiet (activity.last_request_at
aged --idle-window seconds, default 240) so a human working the port never loses a checkpoint
to a curation ask; --interval seconds between checks. --extract-only stops after
extraction (smoke the extractor before burning cold-score asks). --dry-run renders and counts
asks, touches no engine.

Honest-cost note: the backlog drain is ~1 extraction ask per turn + 3 cold asks per candidate;
429 turns at ~2 candidates/turn is on the order of 3,000 asks ~ 45-70 min of idle engine time,
run once. The daily steady state is ~30-50 turns ~ 2-4 min spread over idle gaps.

State: tools/state/curate_<tag>.jsonl + review_<tag>.txt carry USER-DERIVED TEXT (facts, probes,
answers) - deliberately UNTRACKED by git (personal-hygiene policy); the evidence that lands in
git is the aggregate counts + the verdict block, never raw personal text.
"""
from __future__ import annotations
import argparse, collections, datetime, json, os, re, sys, time
import urllib.error, urllib.parse, urllib.request as U
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from strata_control.datafolder import data_dir                    # noqa: E402  the one data folder (2026-10-23)
sys.path.insert(0, str(ROOT / "spikes" / "window"))
sys.path.insert(0, str(ROOT / "spikes" / "d2_dissect"))
from venue_render import load_tokenizer, load_template, live_render   # server-exact render
from gate1_driver import hit, norm                                    # the strict scorer
from idle_queue import IdleQueue, POLL_S                               # coalescing idle-queue (--queue)

COLD_PREAMBLE = ("Answer the question with the shortest exact answer - a name, number, date, "
                 "or short phrase. If you do not know, answer exactly: idk. No guessing, no "
                 "sentences, no explanation.\n\nQuestion:")
COLD_PROBE = f"{COLD_PREAMBLE}\nWhat is the capital of France?"   # the geometry probe's shape:
# exactly what score_batch renders for a cold ask, so the measured delta is the delta it spends
_EXTRACT_HEAD = (
    "You are scanning one work conversation for durable facts worth remembering. List up to "
    "{k} facts that a fresh assistant session could NOT already know: personal details about "
    "the user, or project-specific findings and decisions. Skip generic chatter, small talk, "
    "tool noise, and anything answerable from general knowledge. For each fact output ONE "
    "line exactly in this format:\n"
    "FACT: <one sentence> || PROBE: <a question only this fact answers> || GOLD: <the "
    "shortest exact answer to PROBE> || SCOPE: user|project\n"
    "No other lines, no numbering, no commentary.\n")
_DATES_RULE = (
    "DATES: this conversation happened on {observed}. Resolve every relative date against that "
    "day and write the ABSOLUTE date (YYYY-MM-DD) into the FACT. 'yesterday', 'last week' and "
    "'on Friday' are unreadable to a session that arrives months later, and the memory block "
    "cannot order them for the reader either: a rendered note line is `[n] (scope) text` with no "
    "date in it at all, so a fact that does not name its own day is unorderable even when it is "
    "present. Never invent a date: if the day is unknown, leave it out.\n")
_EXTRACT_TAIL = "\nCONVERSATION:\nuser: {user}\nassistant: {assistant}"
# ANCHOR (2026-11-16, the owner's standing complaint: "a lot of memories are vague one-liners
# tied to nothing"). The named subject is the field every later reader routes by - the graph
# links it, the shelf files it, a fresh session answers to it. Joins the SHIPPED arm only;
# the control (UNDATED) stays byte-identical, so the A/B history keeps its single-variable leg.
_ANCHOR_RULE = (
    "NAME THE SUBJECT: start every FACT with the thing it is about - the project, test, tool, "
    "file, person, or decision (\"the browse-lever pilot measured...\", not \"it measured...\"). "
    "A fact whose subject needs the conversation to be understood is a fact a fresh session "
    "cannot route: it floats. One fact = one subject.\n")
_ATTR_RULE = (
    "APPEND TWO FIELDS TO EVERY LINE: ATTR: user|attributed|observed || QUOTE: <contiguous "
    "words copied verbatim from the conversation>\n"
    "ATTR = WHOSE words ground the fact - user: stated by the user about themselves or "
    "their project; attributed: a position or quote BY someone else (a discussed position "
    "is not a held belief - calling that one user is the laundering this catches); "
    "observed: behavior the conversation shows, not stated. QUOTE = copied words, never a "
    "paraphrase; a fact whose quote is not found verbatim is trusted less, not more.\n")
_LANE_RULE = (
    "APPEND ONE MORE FIELD, BETWEEN ATTR AND QUOTE: LANE: fact|taboo|state:<key>|session\n"
    "taboo = a NEGATIVE CONSTRAINT stated by the user - what must not happen, what must always "
    "hold. Keep the binding word (never, don't, no, not, must, only, avoid) INSIDE the FACT: a "
    "fact that drops the negation silently flips a rule into a permission, and no later reader "
    "can tell. state:<key> = machine or environment state the conversation SHOWS - versions, "
    "ports, paths, RAM, boot counts - where <key> is the ONE word naming what was measured "
    "(state:engine, state:port, state:ram); write the FACT as 'key = value (YYYY-MM-DD)'. "
    "State is true only until the next look, so an undated state fact is a stale claim waiting "
    "to happen. session = a request, plan, or order of work that is only true for THIS working "
    "session - 'do task 2 before task 1', 'run the suite before the demo' - a fact about the "
    "afternoon, not about the person; it retires on a clock (30 days) while a fact keeps its "
    "shelf. Everything else is fact.\n")
# WHY (2026-10-29, the Mind survey's Name/What/Why/Where template). The ideal worth taking is not
# the template, it is the STANDARD: our own agent.md says a law without a receipt is a vibe, and
# until now the harvest wrote rows that were exactly that - one prose sentence, no stated cause. The
# receipts for the field live HERE rather than in the prompt, because extract-prompt bytes are paid
# as prefill on every harvest ask (the tripwire in tools/test_curate_grounding.py exists for that
# reason): a row that can say WHAT but not WHY is the one the harvest re-shelves the moment the topic
# surfaces again - measured, 42 re-harvests in one cleanup pass.
_WHY_RULE = (
    "APPEND AFTER QUOTE: WHY: <what it was decided against, or why keep it>\n"
    "One clause: the cause, the measurement, or the refused alternative. Never invent one.\n")
# DURABILITY (everos-port 0.5, 2026-12-16): the 2026-12-16 purge removed 5,040 task-progress /
# session-state rows because the harvest stored what was true for the afternoon. The gate
# asks the one question that separates a fact from a journal line: would a fresh session in
# 90 days still need it? Added to the SHIPPED arm only; the control arm stays byte-identical.
_DURABILITY_RULE = (
    "DURABILITY: store only what a fresh session 90 days from now would still need - a preference, "
    "rule, dated decision, durable project finding, or reusable procedure. Skip anything true only "
    "for THIS task, session, or plan (progress, TODOs, next steps, test counts, 'now'/'currently', "
    "'the user requested' task asks): use LANE: session if it must be kept, else omit it. Never "
    "store what is only being discussed.\n")
# audit 09 finding 4 (Grok Q3, 2026-10-18): ATTR/QUOTE join the SHIPPED prompt only.
# EXTRACT_PROMPT_UNDATED stays byte-identical to the prompt every stored fact was written
# with (sha256 pinned by tools/test_curate_grounding.py) - the control arm must not move.
# WHY (2026-10-29) joins the same way, as its OWN constant ahead of _DATES_RULE: the control
# arm is HEAD + TAIL, so adding a rule between the others cannot move its hash by one byte.
EXTRACT_PROMPT = (_EXTRACT_HEAD + _ANCHOR_RULE + _ATTR_RULE + _LANE_RULE + _WHY_RULE
                  + _DURABILITY_RULE + _DATES_RULE
                  + _EXTRACT_TAIL)                    # the shipped shape
# ANCHOR WAS DEAD (2026-11-22, found on the optimization pass): the constant existed since
# 2026-11-16 and joined nothing - measured, the shipped prompt was 2,824 chars and carried no
# "NAME THE SUBJECT". Every harvest ask in that window ran without the owner's "vague one-liners
# tied to nothing" fix, and the rows it produced are the ones the graph and the shelf route by an
# unnamed subject. It joins after HEAD, so the control arm (HEAD + TAIL) keeps its pinned bytes.
EXTRACT_PROMPT_UNDATED = _EXTRACT_HEAD + _EXTRACT_TAIL             # control arm: byte-identical to
# the prompt every fact now in the store was written with (sha256 e7c8fa6b64114ee0, pinned by
# tools/test_curate_grounding.py so the control cannot drift into a second variable)
#
# Why the date is in the prompt at all: the venue record's worst question type is temporal
# reasoning at 0.465, and the diagnostic (spikes/lme/TEMPORAL_DIAG.md) names the mechanism as
# multi-event ORDERING - "an ordering question needs three dated events and lexical recall proposes
# the one that shares the question's rare words". The journal has stored created_at for every turn
# and pending_turns() has always returned it (serve/memory.py:1243); the extract prompt was the one
# place it went missing, so a turn saying "last week we decided" got written down dateless by
# design. This costs no extra ask and no retrieval compute - it lengthens one prompt.


def observed_on(ts) -> str:
    """A turn's timestamp in the form a reader can reason with: date plus weekday, local time (the
    weekday is what makes "Friday" resolvable). A missing stamp says so rather than guessing."""
    try:
        if not ts:
            raise ValueError("no stamp")
        return time.strftime("%Y-%m-%d %A", time.localtime(float(ts)))
    except (TypeError, ValueError, OSError):
        return "an unknown date (write no date rather than a guessed one)"


def extract_prompt(t: dict, k: int, dated: bool = True) -> str:
    """The extract ask for ONE journaled turn. `dated=False` reproduces the pre-grounding prompt
    byte-for-byte, which is what makes the A/B a single-variable test instead of a rewrite plus a
    hope."""
    tpl = EXTRACT_PROMPT if dated else EXTRACT_PROMPT_UNDATED
    return tpl.format(k=k, user=scrub(t["user"])[:1200], assistant=scrub(t["assistant"])[:1600],
                      observed=observed_on(t.get("created_at")))
# the idk set mirrors gate1_driver.hit()'s idk guard (spikes/window/gate1_driver.py) - the
# SAME predicate that zeroes a cold answer must decide confab-vs-idk, or the two disagree.
IDK = ("idk", "i don't know", "i do not know", "unknown", "don't know", "no answer", "")


def http(url, payload=None, headers=None, timeout=960):
    data = json.dumps(payload).encode() if payload is not None else None
    req = U.Request(url, data=data, method="POST" if data else "GET")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with U.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except Exception:
            return e.code, {"raw": "<unreadable error body>"}
    except Exception as e:                                  # transport: recorded, not crashed
        return 0, {"error": {"message": f"transport: {type(e).__name__}: {e}"[:160]}}


_INJ_TH_CACHE: dict = {}


def injection_threshold(url) -> float:
    """The server's enforced injection threshold (item 16): read once per sweep from
    /v1/status decision_model (the server enriches it from the live DecisionService;
    DecisionService.status() carrying it directly is the decision-owner's half), cached
    per url. STRATA_INJECTION_THRESHOLD overrides for harnesses; 0.9 is only the
    no-server fallback, never a hardcoded second truth."""
    if url in _INJ_TH_CACHE:
        return _INJ_TH_CACHE[url]
    th = None
    env = os.environ.get("STRATA_INJECTION_THRESHOLD")
    if env:
        try:
            th = float(env)
        except ValueError:
            th = None
    if th is None:
        try:
            st, r = http(url + "/v1/status", timeout=15)
            dm = (r or {}).get("decision_model") if st == 200 and isinstance(r, dict) else None
            if isinstance(dm, dict):
                for cand in (dm.get("injection_threshold"),
                             (dm.get("config") or {}).get("injection_threshold")
                             if isinstance(dm.get("config"), dict) else None):
                    if cand is not None:
                        th = float(cand)
                        break
        except Exception:  # noqa: BLE001 - the fallback below stands
            th = None
    if th is None:
        th = 0.9
    _INJ_TH_CACHE[url] = th
    return th


def idk_p(answer: str) -> bool:
    return norm(answer) in IDK


# Chat-template control tokens inside JOURNALED text (2026-10-11 drain, turn 27: the user
# intentionally typed template fragments into the webapp, and the turn was journaled verbatim)
# break live_render's measurement assert - venue_render.py:47 - and would poison any re-render
# of this very log. The assert checks the GROUND TRUTH set (serve/frontend.py:250-257: every
# tokenizer control-token literal + LITERAL_TAGS, longest-first like the tokenizer matches), so
# scrub() replaces exactly that set - filled from the LIVE tokenizer in main(), no guessed
# spellings - plus a regex for partial fragments. Placeholders keep the words around them.
CTRL = re.compile(r"<\|[^|>\n]{1,40}\|?>?")
CTRL_LITERALS: list[str] = []


def scrub(s: str) -> str:
    for lit in CTRL_LITERALS:
        s = s.replace(lit, "<ctrl>")
    s = CTRL.sub("<ctrl>", s or "")
    # Final belt for EVERY downstream stream (2026-10-11, the user's rule): space-break the
    # bare pipe combos so the delimiter can never be reassembled intact by anything that
    # reads this text - the serving template treats the sequence as end-of-turn, and any
    # stream that reproduces it (assistant included, several times tonight) dies mid-sentence.
    return s.replace("<|", "< |").replace("|>", "| >")


def classify(cold: list[dict]) -> tuple[str, bool]:
    """cold = surviving (geometry-OK) scored passes [{"gold_hit":b,"idk":b},...].
    Returns (class, mixed_flag). CORRECT requires ALL passes confidently wrong - the claim is
    'the model asserts a wrong answer', a half-shimmer run does not support it (plan §11)."""
    hits = sum(1 for c in cold if c["gold_hit"])
    if hits == len(cold):
        return "DONT-STORE", False
    if hits >= 1:
        return "STABILIZE", False
    confab = [c for c in cold if not c["idk"]]
    if len(confab) == len(cold):
        return "CORRECT", False
    return "FILL", bool(confab)                             # 0/3 with any confab = mixed


def _norm(text):
    """Same identity the store dedups on (serve.memory.norm_text), copied so the loop stays a
    standalone script: casefolded, punctuation to spaces, whitespace collapsed."""
    return " ".join("".join(c if c.isalnum() or c.isspace() else " " for c in str(text).casefold()).split())


# WORK-STATE FILTER (2026-10-17 shelving audit, the owner's "that belongs in the journal, not
# the store"): the regexes and the law moved to serve/memory_gate.py on 2026-12-16 so the
# model's memory_remember tool and this sweep share ONE truth; imported under the same names
# the tests and the sweep already use (tools/test_curate_workstate.py pins both sides).
from serve.memory_gate import WORK_STATE, is_work_state, ungrounded_names            # noqa: E402


# words that never carry a fact's payload, whatever the corpus says - copied from serve/memory.py
# (same standalone-script reason as _norm above): without this, a small fetched store makes "the"
# look rare (df 1) and two unrelated sentences "share" it; the live store hides the bug only
# because df(the) is always huge. memory.py's _dedupe and tools/m2_merge both exclude STOP; now
# all three content addresses agree.
STOP = frozenset(("a an and are as at be by can could did do does for from had has have he her his how i if in "
                  "is it its me my no not of on or our she so than that the their them then there these they this "
                  "to us we what when where which who whom whose why will with would you your").split())


def _payload(text, df):
    """A fact's content address: only its rare tokens (STOP words out, document frequency <= 3).
    The boilerplate of a template-shaped corpus carries no information; the payload is what makes
    the fact itself."""
    return frozenset(t for t in set(_norm(text).split()) if t not in STOP and df.get(t, 0) <= 3)


def _probe_shape(user, assistant):
    """True when a turn looks like the venue's own quiz traffic: a question in, an answer of <= 12
    words out (the user's quiz format: entity name or idk). Probe answers are the model hearing the
    gold sheet - they must not mint corrections or personal state-claims (measured 2026-10-12: the
    sweep digested think-token experiment turns and let one quiz answer SUPERSEDE another airport's
    fact). Cheap text shape, deliberately: it gates only the CORRECT route, nothing else."""
    u = str(user or "").strip()
    a = str(assistant or "").strip()
    return u.endswith("?") and 0 < len(a.split()) <= 12


def _pick_target(fact, rows, min_created=0.0):
    """Pure matching (unit-tested offline in tools/test_curate_supersede.py): rows are
    (id, text, hits, created_at) tuples of active facts; returns (id, shared, ambiguous_ids or
    None). Beyond the payload-intersection rule, two guards added after the measured 2026-10-12
    Westhope->Pruetz->Arthur cascade:
    SUBJECT: the shared tokens must include one with df <= 1 in the fetched store - the target's
    own unique subject. Corpus connectives lie about rarity in small sub-corpora: faa/location/
    identifier/municipal sat at df 3-6 in the airport rows and made every airport row "match"
    every other, so a Pruetz correction ate a Westhope row 40 seconds old.
    SIBLINGS: rows created at or after min_created belong to THIS batch, not to the prior truth -
    candidates from one sweep must not supersede each other's fresh rows."""
    rows = [r for r in rows if not min_created or float(r[3] or 0) < min_created]
    df = collections.Counter(t for _, txt, _, _ in rows for t in set(_norm(txt).split()))
    pay = _payload(fact, df)
    if not pay:                                               # all-boilerplate: too weak to target anything
        return None, 0, None
    want = _norm(fact)
    # shared rare tokens, not whole-payload equality: a rephrase shares the FULL payload, a true
    # contradiction ("KCVN is licensed to Frisco" vs the Cozad row) shares the SUBJECT tokens -
    # both are the fact this one replaces; identical text is dedup's job, not supersede's. A lone
    # shared token only targets when it dominates the smaller payload (>=0.5): one incidental
    # rare-word coincidence ("broadcasts") must not retire an unrelated fact - and the whole
    # match must be anchored by a token unique to the target (the SUBJECT rule above).
    def ok(pay2):
        inter = pay & pay2
        return ((len(inter) >= 2 or (len(inter) >= 1 and len(inter) >= 0.5 * min(len(pay), len(pay2))))
                and any(df.get(t, 0) <= 1 for t in inter))
    scored = sorted(((len(pay & _payload(txt, df)), h, i) for i, txt, h, _ca in rows
                     if _norm(txt) != want and ok(_payload(txt, df))), reverse=True)
    if not scored:
        return None, 0, None
    if len(scored) > 1 and scored[0][:2] == scored[1][:2]:    # two rows share the subject equally:
        return None, scored[0][0], [s[2] for s in scored[:4]]  # ambiguous: store as a new fact
    return scored[0][2], scored[0][0], None


_SCOPE_CACHE: dict = {}


def _scope_rows(url, scope, log, pages=200, page=500, refresh=False):
    """Every active row of one scope, in pages. The picker used to read `limit=500` and stop,
    which on this store is 500 of 1,664 facts (30%): a correction whose target was touched three
    weeks ago found no target, stored as a plain new fact, and the stale value kept living beside
    it. Ordered newest-first, so a page break costs the OLDEST misses, not an arbitrary sample.

    Paging follows the SORT (item 31): the list is ordered by updated_at, so the cursor is
    (updated_at, id) of the last row seen - paging by id< over an updated_at order skipped
    and repeated rows wherever the two orders disagree. `pages` is now only a safety cap
    (200 pages = 100k rows); hitting it logs picker_truncated instead of silently returning
    a partial picker, and rows are deduped by id so a mid-walk touch cannot double-count.

    Cached for the life of the process (one sweep), because a window asks once per CORRECT
    candidate and the answer moves only under the sweep itself - and the batch guard
    (min_created) already ignores the rows this run wrote."""
    key = (url, scope)
    if not refresh and key in _SCOPE_CACHE:
        return _SCOPE_CACHE[key]
    out, seen_ids = [], set()
    after_ts, after_id = None, None
    truncated = False
    for _pi in range(max(1, pages)):
        u = f"{url}/memory?scope={urllib.parse.quote(scope)}&limit={page}"
        if after_ts is not None:
            u += f"&before_updated_at={after_ts}&before_id={after_id}"
        elif after_id:
            u += f"&before_id={after_id}"
        st, r = http(u)
        rows = (r or {}).get("memories") if st == 200 else None
        if not rows:
            break
        for m in rows:
            if m.get("id") not in seen_ids:
                seen_ids.add(m.get("id"))
                out.append(m)
        if len(rows) < page:
            break
        last = rows[-1]
        after_ts, after_id = last.get("updated_at"), last.get("id")
        if _pi == max(1, pages) - 1:
            truncated = True        # cap hit with a full last page: there may be more
    if truncated:
        log({"kind": "picker_truncated", "scope": scope, "rows": len(out),
             "cap_pages": pages, "page": page})
    _SCOPE_CACHE[key] = out
    return out


def supersede_id(url, fact, scope, log, min_created=0.0):
    """The (id, text) of the active fact this CORRECT-class candidate replaces, or (None, None)
    (see _pick_target for the matching rules). Prefers the row with the most hits - the one
    recall actually serves, so the fix lands where the wrong fact was winning. The TEXT comes
    along for the supersession law (fact 3820): a landing correction amends the survivor to
    carry the trail, and the amend prompt needs the old words. None on any lookup trouble: a
    correction that cannot find its target still stores as a plain new fact (op=remember),
    never fails."""
    try:
        rows = [(m["id"], m["text"], m.get("hits", 0), m.get("created_at", 0))
                for m in _scope_rows(url, scope, log)]
    except Exception as e:                                    # noqa: BLE001 - a lookup is never worth losing a fact
        log({"kind": "supersede_lookup", "err": str(e)[:100]})
        return None, None
    if not rows:
        return None, None
    old, shared, amb = _pick_target(fact, rows, min_created)
    if old is None and shared:
        log({"kind": "supersede_ambiguous", "shared": shared, "ids": amb})
    elif old is not None:
        log({"kind": "supersede", "old_id": old, "shared": shared})
        return old, next((t for i, t, _, _ in rows if i == old), None)
    return None, None


def state_text(key: str, text: str) -> str:
    """The canonical shape the state lane is MATCHED by, written at store time.
    `_state_pick` retires the row whose text starts with 'key =' / 'key:', and the model names the
    key in LANE, not in the FACT (measured 2026-11-22: 0 of 366 active lane=state rows carried the
    canonical form), so the row wears the key here. Idempotent, and it never touches a row that
    already leads with its key."""
    t = (text or "").strip()
    k = (key or "").strip()
    if not k or t.lower().startswith((k.lower() + " =", k.lower() + ":")):
        return t
    return f"{k} = {t}"


def _state_pick(key, rows, min_created=0.0):
    """Pure matching for the machine-state lane (unit-tested offline): rows are
    (id, text, created_at); the target is the OLDEST active row whose text starts with the
    canonical state shape - 'key =' or 'key:' case-insensitively. Oldest: the chain says the
    newest claim wins, so each new observation supersedes the value before it, never a fresher
    one out of order. The batch guard (min_created) keeps one sweep from superseding its own
    fresh rows, exactly as the CORRECT path's does. Only a STORED state fact may be superseded
    by a state fact: a prose mention ("the engine, 0.1.43, ...") is not a claim with a key."""
    hits = [(i, float(cr or 0)) for i, t, cr in rows
            if t.lower().startswith((key.lower() + " =", key.lower() + ":"))
            and (not min_created or float(cr or 0) < min_created)]
    return min(hits, key=lambda h: h[1])[0] if hits else None


def state_supersede_id(url, key, scope, log, min_created=0.0):
    """The id of the active same-scope state row this observation replaces ("engine = 0.1.43"
    for key='engine'), or None. None on any lookup trouble - the law never loses a fact (the
    supersede_id rule, inherited). State supersedes BY KEY, not cosine: "engine = 0.1.48" and
    "engine = 0.1.43" share almost no scoreable words, and the stale value must not live beside
    the fresh one waiting for the model to pick - the journal's line 103 ("engine 0.1.43
    running") is the fossil this lane exists to bury."""
    try:
        rows = [(m["id"], m.get("text", ""), m.get("created_at", 0))
                for m in _scope_rows(url, scope, log)]
    except Exception as e:                                    # noqa: BLE001 - a lookup is never worth losing a fact
        log({"kind": "state_lookup_err", "err": str(e)[:100]})
        return None
    old = _state_pick(key, [(i, t, c) for i, t, c in rows], min_created)
    if old is not None:
        log({"kind": "state_supersede", "key": key, "old_id": old})
    return old


# ---- the supersession law (fact 3820, the user's decision 2026-10-16) -------------------------
# "when a memory that is newer says something very similar to an older one, the NEWER gets more
#  careful scrutiny: does it supersede/correct the older? pure restatement -> newer stands, older
#  retires; correction -> older retires AND the survivor is amended to carry the trail ('user had
#  an RTX 4090, sold it for X')." Tonight's m7_consolidate proved the mechanics retroactively
# (210 clusters, 421 retired at cos>=0.85, every sampled cluster a true paraphrase); this is the
# law written forward, into the sweep that mints facts. The vector arm runs LOCALLY against the
# store's own embeddings (the sweep already attaches; the attach law keeps it safe beside a live
# server), because the search API answers in fused ranks, not raw cosine, and the law is a
# cosine law. The verdict model call fires only on a flagged pair - ordinary traffic rarely pays it.

LAW_TH = 0.78   # the FLAG line for the judged arm, measured 2026-10-17 (doc-vs-doc, the
                # store's own model): a human-obvious restatement pair sits at 0.910, the user's
                # own correction example ("owns an RTX 4090" vs "sold it for a 5090") at 0.800,
                # and unrelated/control pairs at 0.379-0.581 - 0.78 sits above the whole unrelated
                # band and below corrections. Unlike m7_consolidate's BLIND collapse (0.85, no
                # judge, paraphrases only), every flag here costs one 12-token judgment with a
                # safe DIFFERENT default, so the arm flags wide and the judge decides.
# EMBED-SPACE LAW (measured the same night): the store's vectors are embed_DOCS space; bge
# encodes queries with a different prompt prefix, so embed_QUERY vs stored-doc cosines run
# ~0.04 low (the RTX pair: 0.871 query-vs-query, 0.910 doc-vs-doc, and a sub-0.85
# query-vs-doc false negative that minted a live dupe). Fact-vs-fact is passage-vs-passage:
# the law arm embeds docs. The search arm keeps embed_query - queries ARE queries there.


def law_prompt(new_fact: str, new_when, old_text: str, old_when) -> str:
    """The supersession law's vector-arm judge, as a pure function (2026-11-24).

    The judge was shown two facts and no dates, and asked which updates which. That asks the model
    to invent a comparison the store already knows: every row carries `when` to the minute, and the
    harvest writes facts whose order of ARRIVAL is not their order of SAYING (a backfill, a manual
    drain, a 6.92-hour median between said and written). Hindsight's consolidation prompt settled
    this by computing the comparison in code and handing the model a mark — its ablation is 29/40
    to 36-38/40 on the consolidation evals, with no extra call and no code checks
    (`consolidation/prompts.py:156-162`). Same shape here: the dates are rendered, and the law
    sentence tells the judge what to do with them.

    `when` arrives as an epoch float, an ISO string, or None (a row predating the column, or a
    fact minted mid-run whose date is now). None renders as "date unknown", which is the honest
    answer and the one that stops the judge inventing one.
    """
    def stamp(v):
        if v in (None, "", 0, 0.0):
            return "date unknown"
        if isinstance(v, (int, float)):
            return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(v)))
        return str(v)[:16]

    return (
        "Two memory facts about the same subject. Decide how the NEW relates to the OLD: "
        "RESTATED if they say the same thing in different words; CORRECTS if the NEW "
        "contradicts or updates the OLD (a change of state, place, decision or fact); DIFFERENT "
        "if they are separate facts that merely share words. The dates are stated for you and "
        "the ORDER is yours to use: the fact said LATER is the current value, so CORRECTS points "
        "from the earlier statement to the later one; a fact said EARLIER than the row on screen "
        "is a restatement of history, not a correction. Answer with one word.\n"
        f"OLD (said {stamp(old_when)}): {(old_text or '')[:500]}\n"
        f"NEW (said {stamp(new_when)}): {(new_fact or '')[:500]}")


def near_dupe_cos(vec, rows):
    """(best_cos, row) of rows = (id, text, scope, L2-normalized float32 vec) against a query
    vec. Pure numpy, no I/O - the caller embeds and attaches. Empty rows -> (0.0, None)."""
    if not rows:
        return 0.0, None
    import numpy as np
    M = np.stack([r[3] for r in rows])
    v = np.asarray(vec, dtype=np.float32)
    v = v / (np.linalg.norm(v) + 1e-9)
    s = M @ v
    i = int(np.argmax(s))
    return float(s[i]), rows[i]


def law_verdict(answer):
    """One word in, one of RESTATED / CORRECTS / DIFFERENT out. Unparseable -> DIFFERENT: the
    safe reading, both facts survive, nothing is retired on a misread."""
    a = (answer or "").strip().upper()
    for w in ("RESTATED", "CORRECTS", "DIFFERENT"):
        if w in a[:40]:
            return w
    return "DIFFERENT"


def dedup_decision(fwd, rev, cos, contradiction=None, sim_th=0.70):
    """The Phase-7 dedup prefilter's verdict for one near pair (pure; arc-controller Phase 1.1).

    `supported` has no contradiction class, so a direct update ("5K PR is 27:12" -> "25:50")
    scores LOW both ways - the old law read that as "different facts" and skipped the judge,
    leaving the stale row active. The fix: both-low only means unrelated when the pair is also
    far apart in cosine space AND a dedicated contradiction check (or its absence at low
    cosine) says no conflict. Returns one of:
      "duplicate"  - both high: same fact, skip the judge (RESTATED without a model call)
      "judge"      - mixed, or both-low at high cosine that the contradiction check confirms
                     (or cannot rule out): the LLM supersede judge decides
      "different"  - both low and (low cosine, or contradiction < 0.5): truly unrelated
    A missing supported score (model off) is "judge": never let an absent instrument retire
    or keep a fact - the judge call below it still defaults DIFFERENT on any trouble.
    """
    if fwd is None or rev is None:
        return "judge"
    if fwd >= 0.5 and rev >= 0.5:
        return "duplicate"
    if fwd < 0.5 and rev < 0.5:
        if cos is None or float(cos) < float(sim_th):
            return "different"
        if contradiction is not None and float(contradiction) < 0.5:
            return "different"
        return "judge"
    return "judge"


CONTRADICTION_QUESTION = {
    "type": "noul",
    "instructions": ("Based on the passage, answer this yes/no question:\n"
                     "Do these two statements express conflicting, updated, or mutually "
                     "exclusive values for the same fact or preference?"),
    "criteria": {"true": "Yes", "false": "No"},
}


_EXTRACT_RE = re.compile(
    # A list marker is TOLERATED (audit 2026-11-07): the prompt says "no numbering", and a small
    # model that numbers its list anyway used to lose every fact on the numbered lines - and the
    # turn was then marked processed, so the loss was permanent. 8,364 of 17,870 cron extracts
    # recorded cands=0; this is the parse side of that number.
    r"\s*(?:[-*+]\s+|\d+[.)]\s+)?FACT:\s*(.+?)\s*\|\|\s*PROBE:\s*(.+?)\s*\|\|\s*GOLD:\s*(.+?)\s*\|\|\s*SCOPE:\s*(user|project)"
    # ATTR captures ANY text ([^|]*), not just the three tokens: a garbled ATTR must DEMOTE
    # the candidate to unverified (parse_extract_line validates), never kill the whole line -
    # a field that silently deletes facts from the queue is its own new bug (measured by
    # tools/test_curate_extract.py test_garbled_attr on the first token-strict regex).
    # LANE (the 2026-10-23 item-4 lanes) follows the same law: OPTIONAL in the regex, so every
    # pre-LANE line still parses as fact, and a garbled lane demotes to fact, never drops.
    # WHY (2026-10-29, the Mind survey's What/Why/Where template) joins as a THIRD optional tail
    # field for the same reason: a line written before the field existed must still parse, and a
    # model that forgets it loses the reason, not the fact.
    # THE TAIL IS NOT POSITIONAL (2026-11-22). The four optional fields used to be four ordered
    # groups, which made the field ORDER a contract the model had to honour: measured on the live
    # store, turn 42991 wrote `LANE:` before `ATTR:` on both of its lines, and a positional regex
    # cannot consume that - both lines parsed to nothing, the facts were lost, and the turn was
    # marked processed, so the loss was permanent. 84 of 618 extracts (13.6%) stored nothing.
    # SCOPE now captures the REST of the line (group 6) and _split_tail reads the fields by NAME,
    # in any order, ignoring keys it does not know: the same demote-never-drop law the fields
    # already follow, applied to the grammar itself.
    r"(.*)$", re.I)
ATTRS = ("user", "attributed", "observed")
TAIL_KEYS = ("ATTR", "LANE", "QUOTE", "WHY")
_TAIL_SPLIT = re.compile(r"\s*\|\|\s*")
_TAIL_KV = re.compile(r"^\s*([A-Za-z_]+)\s*:\s*(.*)$", re.S)


def _split_tail(rest: str) -> tuple[str, str, str, str]:
    """The tail of an extract line -> (ATTR, LANE, QUOTE, WHY), read BY NAME. Any order parses;
    a key that is repeated keeps its FIRST value; a chunk with no colon is ignored (the fact
    survives, the field does not). QUOTE is the only field whose text may itself contain '||',
    so it re-joins what its own split cut, up to the next recognised key."""
    out = {k: "" for k in TAIL_KEYS}
    parts = _TAIL_SPLIT.split(rest or "")
    i = 0
    while i < len(parts):
        m = _TAIL_KV.match(parts[i])
        if not m:
            i += 1
            continue
        key, val = m.group(1).upper(), m.group(2).strip()
        if key == "QUOTE":
            # a quote that carries the separator: keep swallowing chunks until the next known key
            j = i + 1
            while j < len(parts) and not _TAIL_KV.match(parts[j]) \
                    and not parts[j].strip().upper().split(":", 1)[0].strip() in TAIL_KEYS:
                val += " || " + parts[j].strip()
                j += 1
            i = j
        else:
            i += 1
        if key in out and not out[key]:
            out[key] = val
    return out["ATTR"], out["LANE"], out["QUOTE"], out["WHY"]


def _norm_ws(s: str) -> str:
    return " ".join((s or "").lower().split())


_FIELD_START = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)?(FACT|PROBE|GOLD|SCOPE|ATTR|LANE|QUOTE|WHY)\s*:", re.I)


def extract_lines(text: str) -> list[str]:
    """One extract reply -> candidate LINES, with WRAPPED candidates joined.

    A small model breaks a long candidate across lines: measured 2026-11-22 on live turn 42993,
    which emitted `FACT: … || SCOPE: project` then `ATTR: attributed` then `LANE: fact` as three
    lines, and on 42992 whose second line was a bare `ATTR: observed || LANE: fact || QUOTE: …`
    tail. The parse is per line, so the FACT survived and its grounding fields went - the richest
    lines were the ones lost, and the store's 771 `unverified` rows are part that artifact rather
    than the model's judgment. A line that opens with a field name and is not a new FACT is a
    CONTINUATION of the candidate above it, so it is joined with the separator the fields already
    speak. Costs no engine time: same asks, same tokens, more of them read."""
    out: list[str] = []
    for raw in (text or "").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        m = _FIELD_START.match(ln)
        if out and m and m.group(1).upper() != "FACT":
            out[-1] += " || " + ln
            continue
        out.append(ln)
    return out


def parse_extract_line(ln: str, turn_user: str = "", turn_assistant: str = "") -> dict | None:
    """One EXTRACT_PROMPT line -> candidate fields, or None. The empty-field law and the
    idk-gold law live here so the parse is testable standalone (tools/test_curate_extract.py).

    audit 09 finding 4 (Grok Q3, 2026-10-18): lines now carry ATTR (WHOSE words ground the
    fact) and QUOTE (a verbatim span). Both are OPTIONAL in the regex so every pre-ATTR line
    still parses - an old-format fact lands as attribution=unverified, quote_ok=False, which
    is the honest description of a fact whose grounding was never checked, and no candidate
    silently vanishes from the queue because the model has not learned new fields yet. A
    QUOTE counts ONLY as a contiguous whitespace-normalized span of the turn: the model's
    own paraphrase cannot certify itself. ATTR=user without a matching quote is DEMOTED to
    unverified - the live exhibit is a debate-transcript position stored as "the user
    believes X", and a discussed position is not a held belief."""
    m = _EXTRACT_RE.match(ln)
    if not m:
        return None
    fact, probe, gold, scope, rest = ((scrub(g).strip() if g else "") for g in m.groups())
    attr, lane_raw, quote, why = _split_tail(rest)      # by NAME, any order (see _EXTRACT_RE)
    if not fact or not probe or not gold:
        return None
    if norm(gold) in IDK:            # the idk-gold law (was inline): a candidate whose GOLD
        return None                  # admits it cannot answer is not a fact, and gate1.hit()'s
        # idk guard (spikes/window/gate1_driver.py) returns False BEFORE gold matching, so an
        # idk-gold could never score a hit - it would silently misclassify.
    attr = attr.lower()
    qn = _norm_ws(quote)
    # SIDE matters, not just presence (Grok round-3 Q1a, 2026-10-18): the soul-flavored
    # assistant prose of tomorrow is the journaled turn text of the day after, and a quote
    # that sits on the ASSISTANT side is not the user's words - the voting-rights disease
    # in a new dress (an assistant POSITION re-minted as a user BELIEF would pass a
    # presence-only check, because the assistant said it IN the turn). ATTR=user therefore
    # requires the span on the USER side; assistant-side quotes stay valid for attributed/
    # observed, and the side rides the provenance for the review queue.
    side_user = bool(qn) and qn in _norm_ws(turn_user)
    side_asst = bool(qn) and qn in _norm_ws(turn_assistant)
    quote_ok = side_user or side_asst
    quote_side = "user" if side_user else ("assistant" if side_asst else "none")
    if attr not in ATTRS or (attr == "user" and not side_user):
        attr = "unverified"          # demote, never drop: the review queue decides, not a regex
    # ATTRIBUTION GROUNDING (item 2a): a user-stated fact may carry a name only when the
    # user said it in this turn - the "Dustin" leak memory_gate.ungrounded_names exists
    # for. Deterministic and local (no server, no model): computed for every candidate
    # and carried into it; the sweep SKIPS a user-stated (attr=user) candidate whose
    # names are ungrounded and records the reason (see the extraction loop), matching
    # the tool_remember law. Observed/attributed facts keep the verdict in provenance
    # for the review queue - a project name the ASSISTANT said is not the user's claim.
    ungrounded = ungrounded_names(fact, turn_user or "")
    # the lane field (2026-10-23, item 4): demote, never drop - the same law ATTR follows.
    # taboo = the user's negative constraint; state:<key> = machine state with a nameable key.
    # A state claim whose key is missing, multi-word, or absurd earns nothing special: a key
    # that cannot match a future key cannot supersede anything, so it is an ordinary fact.
    lane_raw = lane_raw.lower().strip()
    lane, state_key = "fact", ""
    if lane_raw.startswith("taboo"):
        lane = "taboo"
    elif lane_raw.startswith("state"):
        key = lane_raw.split(":", 1)[1].strip() if ":" in lane_raw else ""
        if key and " " not in key and len(key) <= 24:
            lane, state_key = "state", key
    elif lane_raw.startswith("session"):
        # 2026-11-15: the fourth lane is the one the store was missing - a fact about THIS
        # afternoon ("task 2 before task 1") that reads as a preference forever. The lane is
        # the clock's handle: tools/m4_fold.py --session-days retires it, the shelf stays.
        lane = "session"
    return {"fact": fact, "probe": probe, "gold": gold,
            "scope": "user" if scope.lower() == "user" else "project",
            "attr": attr, "quote": quote[:300], "quote_ok": quote_ok,
            # THE REASON (2026-10-29): Mind's template is Name/What/Why/Where, and the ideal worth
            # taking is not the template, it is the STANDARD - our own agent.md says "a law without
            # a receipt is a vibe", and until now the harvest wrote rows that were exactly that:
            # one prose sentence with no stated cause. Absent WHY is legal (the field is optional
            # in the regex), so no candidate is lost to a model that did not learn it yet.
            "quote_side": quote_side, "lane": lane, "state_key": state_key, "why": why[:200],
            "ungrounded_names": ungrounded}


def amend_with_history(ask, new_fact, old_text):
    """The survivor's rewrite: state the current truth AND keep what the old row recorded. One
    muted generation; None on any failure (empty, absurd length) and the raw new text stores -
    the never-fails law the lexical supersede route already lives by."""
    if not old_text:
        return None
    ans, _, _ = ask(
        "The NEW fact replaces the OLD fact about the same subject. Rewrite NEW so it states "
        "the current truth AND keeps what OLD recorded, as one plain fact of at most 45 words "
        "(shape: 'user had X, now Y' or 'X was replaced by Z because W'). If OLD adds nothing "
        "worth keeping, copy NEW exactly. No preamble, no quotes.\n"
        f"OLD: {old_text[:500]}\nNEW: {new_fact[:500]}", 160, kind="law_amend")
    ans = (ans or "").strip()
    if not ans or len(ans) > 900:
        return None
    return ans if ans != new_fact.strip() else None


# Top-class keyword map for the v1 shelf mark (PHASE 4.5). Deliberately small and distinctive:
# these are the tokens that DECIDE a shelf, not the ones that decorate a sentence. "token" and
# "model" appear everywhere; "generate.cpp" and "vram" do not.
CLASS_MAP = {
    "STR": {"engine", "generate.cpp", "prefill", "decode", "cuda", "hip", "sycl", "nvcc", "mtp",
            "drafter", "drafts", "draft", "speculative", "quantized", "quant", "gguf", "ggml",
            "yarn", "rope", "k8v4", "pcie", "overlap", "checkpoints", "checkpoint", "llama.cpp",
            "flash-next", "qwen3.8", "iq3_s", "unloaded", "unload", "slot", "slots", "context"},
    "MEM": {"memory", "memories", "recall", "injection", "injected", "journal", "journaled",
            "journaling", "curation", "curation's", "curated", "curate", "sweep", "swept",
            "cartridge", "cartridges", "mam", "fts", "invalidate", "invalidation", "supersede",
            "supersede_id", "supersedes", "superseded", "budget", "store", "facts", "fact",
            "dedup", "dedups", "deduplicated", "merge", "m2_merge", "provenance", "scopes", "scope"},
    "HW": {"gpu", "vram", "rtx", "4090", "5070", "nvidia", "amd", "radeon", "epyc", "ryzen",
           "x3d", "ddr", "ddr5", "ram", "cpu", "ssd", "nvme", "motherboard", "cooler", "psu",
           "passkey", "yubikey", "desktop", "plugged"},   # the user's own security hardware (scan 2026-10-12)
    "EVAL": {"township", "townships", "county", "counties", "licensed", "broadcast", "station",
             "stations", "minnesota", "nebraska", "quiz", "gold", "probe", "probes", "canary",
             "canaries", "zylophwick", "greemak", "corpus", "bench", "benchmark", "venue",
             "venues", "gate", "f1", "recall_limit",
             # 2026-10-12 wild-scan: the FAA-airport arm of the same quiz corpus sat homeless
             # (105+ rows) because the map knew stations and townships but not airports -
             # class=EVAL was silently MISSING a third of the corpus it claimed to filter.
             "airport", "airports", "faa", "municipal", "identifier", "field", "assigned",
             "aviation", "trivia"},
    # 2026-10-12 taxonomy v1.1 - grown from the store, not invented: a content scan found 12
    # fiction-canon rows wild, ~30 industry rows homeless and 7 decision records with no shelf.
    # An empty shelf is a promise retrieval cannot keep; a shelf the store already fills is one.
    "FIC": {"krevven", "krevvens", "wendfallen", "voldranium", "opuvvi", "opuvvian", "vasketh",
            "thule", "thyravelle", "gerudo", "zephyrine", "quorindine", "aurelith", "dusthenom",
            "conjurin", "conjurins", "cuisine", "dish", "dishes", "canon", "fictional", "archive",
            "custodian", "keeper", "bell", "tide", "expanse"},
    # NB nvidia/amd/gpu stay OUT of TECH: they are the tokens of MY machine's requirements (HW);
    # industry facts arrive with their own names (intel, dlss, epyc, arc) - sharing the generic
    # words would tie every requirement row against every news row and the margin would go wild.
    "TECH": {"intel", "arc", "b390", "panther", "wildcat", "dlss", "epyc", "9006", "geforce",
             "blackwell", "rdna", "gddr", "2k27", "wembanyama", "caitlin", "nba", "laptop",
             "laptops", "introduces", "announced"},
    "DEC": {"decided", "decision", "decisions", "approved", "greenlit", "chose", "opted",
            "vetoed", "rejected", "overruled"},
    # 2026-10-12 evening: the first user knowledge packs arrived (POL/ARSA 601 facts, POL 347,
    # AI 139) - the map learns the vocabulary of a shelf only AFTER the shelf exists.
    "POL": {"congress", "senate", "bill", "amendment", "amendments", "constitution",
            "constitutional", "legislation", "legislative", "tariff", "tariffs", "immigration",
            "immigrant", "citizenship", "sovereignty", "sovereign", "republic", "founding",
            "federal", "repeal", "repatriation", "deportation", "birthright", "emergency",
            "statute", "ratify", "ratification", "arsa", "manifest"},
    "AI": {"agent", "agents", "autonomous", "evolution", "odysseus", "mcp", "embedding",
           "embeddings", "rag", "orchestration", "orchestrator", "multimodal"},
    "OPS": {"setup", "install", "installation", "dev-up", "dev-up.sh", "dev-down", "dev-down.sh",
            "config", "venv", "cron", "crontab", "systemd", "timer", "git", "commit", "commits",
            "push", "branch", "rebase", "release", "build", "compiled", "compiler", "snapper",
            "reboot", "rebooted", "restart", "restarted"},  # server lifecycle (scan 2026-10-12)
    # NB "user" is deliberately NOT a USR keyword: every journaled fact reads "The user ..." -
    # it would score 1 everywhere, quietly stealing the margin from real shelves. Scope already
    # says a fact is the user's; the USR SHELF is for facts that are personal by content. Same
    # reason "name" stays out: "the name of the township" is a quiz question, not a name fact.
    "USR": {"prefers", "preference", "preferences", "personal", "privately", "adult",
            "family", "middle", "username", "daily", "likes", "loves", "hates",
            "wants", "hobbies", "birthday", "daughter", "son", "wife", "husband", "learning",
            "language", "lives", "friend", "kids", "email", "personalization", "goal"},
            # "home" stays out too: /home/<name>/ appears in every project path - paths are not
            # the personal lane
}

# A person's own name is the strongest USR signal there is ("<name> prefers X" is personal whatever
# the words), but a real name does not belong in git - the store holds it, the repo must not print
# it.  So the machine supplies it: STRATA_USER_NAME (the systemd sweep unit sets it; a manual run
# without it degrades gracefully, the other hints still classify).  Names split on spaces and commas.
USR_NAMES = {w for w in re.split(r"[,\s]+", os.environ.get("STRATA_USER_NAME", "").lower()) if w}
if USR_NAMES:
    CLASS_MAP["USR"] = CLASS_MAP["USR"] | USR_NAMES


# The first real SUBCLASSES and CUTTERS, and what proved them: preferences are personal taste
# whatever their scope (USR/PREF), decision records are a genre one verb decides (DEC), and the
# fiction canon carries per-setting cutters exactly like LCC's instance tier - FIC/KREVV is the
# Krevven shelf, FIC/VOLDR the Voldranium shelf, and M3's cartridge banks (MEM/CRG.3.431) will
# use the same mechanism, one shelf per session bank.
FIC_CUTTERS = {"krevven": "KREVV", "krevvens": "KREVV", "voldranium": "VOLDR", "thule": "VOLDR",
               "custodian": "VOLDR", "archive": "VOLDR", "opuvvi": "OPUVV", "opuvvian": "OPUVV",
               "gerudo": "OPUVV", "expanse": "OPUVV", "wendfallen": "WENDF",
               "thyravelle": "THYRA", "codex": "THYRA"}
PREF_V = ("prefers", "preference", "preferences", "wants", "likes", "loves", "hates")


# THE CLERK AT HARVEST (2026-11-02). fact_class is a keyword argmax: it files what it
# can name and leaves the rest WILD, and 583 of 2,226 fact rows (26%) were riding on
# that. The offline clerk (tools/m4_reshelve.py) sorts the pile against the store's own
# shelf list; this is the same job at the moment of writing, so the pile stops growing.
# The menu is the TOPS (the harvest runs over HTTP and has no shelf census to read); a
# fact that wants a cutter gets one from the offline pass, which sees the live list.
SHELF_MENU = """MEM - the memory system: recall, curation, the sweep, cartridges, shelves, provenance
OPS - operations: machine state, boots, restarts, github, ghidra, the venue's running order
HW - hardware: gpu, vram, cpu pinning, ram, nvme, the desktop, keys
AI - agents and model design: reasoning modes, harnesses, frameworks
TECH - code and tooling: python, playwright, the responses api, libraries
DEC - a decision that was TAKEN, with the reason behind it
USR - the person: preferences, personal details, family
POL - politics and opinion
EVAL - benchmarks and bench runs: gpqa, lme, the venue pool, probes
STR - the engine's internals: prefill, decode, quant, gguf, rope, slots, context
DOC - a document that is indexed: the founding corpus, a firmware datasheet
FIC - fiction"""
SHELF_TOPS = set(CLASS_MAP) | {"DOC", "FIC", "USR", "POL", "EVAL", "STR", "HW", "AI", "TECH",
                               "MEM", "OPS", "DEC", "FILL"}
SHELF_ONE = """File this ONE fact on a shelf. A shelf code is `TOP` or `TOP/CUTTER`.

Shelves:
{menu}

Prefer an existing top. Reply with ONE line and nothing else: the shelf code, or WILD \
if the fact is miscellaneous.

Fact: {fact}
"""
SHELF_ANSWER = re.compile(r"\b([A-Z][A-Z0-9]{1,7}(?:/[A-Z0-9]{2,8})?(?:\.[A-Za-z0-9]+)*)\b")
# The dotted tail is a legal half of a call number (CLASS_RE advertises MEM/CRG.3.431) and the
# pattern used to stop before it, so the clerk's best answer came back truncated (audit 2026-11-07).
VERB_TEMP = {"shelf": 0.2}     # per-verb sampling, measured on the label panel (see ask's docstring)


def clerk_class(fact: str, ask, budget: int = 64) -> str:
    """One fact, one shelf, from the served model. Empty string = leave it wild, which
    stays the safe home: a wrong shelf HIDES a fact from every filtered request that
    stops asking for it, a wild shelf only waits. So an answer whose top is not on the
    menu does not move the row.

    `budget` (2026-11-24) is the decode cap, and it is the clerk's whole answer: measured on
    the label panel, 12 of 40 facts came back blank at 64 tokens, and 13 of the 16
    disagreements were "named a shelf on one call, blank on the next" - a reply that never
    reached the code, not a model that changed its mind. The harvest keeps 64.
    """
    if ask is None:
        return ""
    try:
        # [0]: `ask` answers the 3-tuple (answer, ptok, geom_ok) - see its docstring at the
        # top of main(). Wired into the store path on 2026-11-02 (698ba298) as a bare call,
        # so the tuple went to the regex and raised on the FIRST fact the keywords left WILD.
        # The window law marks after scoring, so an unmarked window is re-drained next tick
        # and dies on the same fact: 13 ticks, turns 8654..8713, zero marks, queue 505 -> 1,303
        # (tools/test_curate_clerk.py is the receipt; the ticks from 13:12 to 18:05 that day
        # looked clean because the clerk runs only on the `or` branch of the class expression).
        ans = ask(SHELF_ONE.format(menu=SHELF_MENU, fact=fact[:400]), budget, kind="shelf")[0]
    except Exception:                                   # a sweep must not stall on a label
        return ""
    codes = [c for c in SHELF_ANSWER.findall(ans or "") if c.split("/")[0] in SHELF_TOPS]
    if not codes:
        return ""
    code = codes[-1]
    # TECH/TECH is one drawer wearing two name tags (census 2026-11-06): a cutter that
    # repeats its own family collapses to the family.
    if "/" in code and code.split("/", 1)[0] == code.split("/", 1)[1]:
        return code.split("/")[0]
    return code


SHELF_MANY = """File each of these facts on a shelf. A shelf code is `TOP` or `TOP/CUTTER`.

Shelves:
{menu}

Prefer an existing top. Reply with ONE line per fact and nothing else: the fact's number, a
colon, the shelf code, or WILD if the fact is miscellaneous.

{facts}
"""
SHELF_LINE = re.compile(r"^\s*(\d+)\s*[:.)]\s*([A-Z][A-Z0-9]{1,7}(?:/[A-Z0-9]{2,8})?"
                        r"(?:\.[A-Za-z0-9]+)*)\s*$", re.M)


def clerk_class_batch(facts: list[str], ask, budget_per: int = 16, floor: int = 48) -> list[str]:
    """N facts, ONE served-model call (2026-11-24, Phase 4's queue).

    The harvest files every fact the keyword map cannot name with its own decode: at the measured
    273 output tokens per fact on the graph pass, and ~10 on this one, a 60-fact window is 60
    round trips. The batch is one call for the whole window, which is how agentic-graphrag's
    extractor works (a queue in, a schema-shaped list out) and how our own shelftidy TOPS call
    already works.

    The parse is strict by design: a line must be `number: CODE` and nothing else, and an index
    the reply does not name comes back '' (wild). A half-parsed batch is a legal answer —
    a wrong shelf HIDES a fact from every filtered request, a wild shelf only waits — so the
    arm never invents a drawer for a line it could not read.
    """
    if ask is None or not facts:
        return [""] * len(facts)
    body = SHELF_MANY.format(menu=SHELF_MENU, facts="\n".join(
        f"{i + 1}. {(f or '')[:300]}" for i, f in enumerate(facts)))
    budget = max(floor, budget_per * len(facts))
    try:
        ans = ask(body, budget, kind="shelf")[0]
    except Exception:                                   # a sweep must not stall on a label
        return [""] * len(facts)
    out: list[str] = []
    got = {}
    for num, code in SHELF_LINE.findall(ans or ""):
        base = code.split("/")[0]
        if base in SHELF_TOPS:
            i = int(num) - 1
            if 0 <= i < len(facts) and i not in got:    # the first answer for a row wins
                got[i] = code
    for i in range(len(facts)):
        code = got.get(i, "")
        if "/" in code and code.split("/", 1)[0] == code.split("/", 1)[1]:
            code = code.split("/")[0]
        out.append(code)
    return out


def fact_class(fact: str, scope: str, lane: str = "fact", attr: str = "") -> str:
    """The shelf mark for a stored fact (PHASE 4.5). Order is deliberate:
    0. the LANES (2026-10-23, item 4) shelf first when they fire: a taboo is a RULE, so it
       shelves as one (USR/TABOO personal, OPS/TABOO when the constraint governs operations);
       machine state shelves OPS/STATE, where the same-key supersede retires the stale value.
       Both are decimal SUBCLASSES of existing tops: the subtree law keeps them visible to a
       plain USR or OPS call, and the router may still vote them by name - no new axis.
    1. USR/PREF - "user" plus a preference verb: taste is personal by nature, first subclass.
    2. DEC      - one decision verb decides the GENRE (unlike USR, where a stray word is noise,
                  "decided" IS the record) - but only when nothing else outscores it.
    3. argmax with a 2-token margin over the runner-up, or the fact stays WILD: it rides every
       unfiltered request exactly as before, and joins no filtered one. Wrong shelves hide
       facts; wild shelves only wait.
    4. A confident USR score still shelves personal; everything else stays wild.
    Subclasses beyond these (MEM/CRG, STR/VER) arrive with the embedder's centroids (Phase 4)
    or a human hand - not with more keywords."""
    if lane == "taboo":
        return "USR/TABOO" if scope == "user" else "OPS/TABOO"
    if lane == "state":
        return "OPS/STATE"
    toks = set(_norm(fact).split())
    scores = {cls: len(toks & set(words)) for cls, words in CLASS_MAP.items()}
    # THE ATTR SUBCLASS (everos-port 0.5, 2026-12-16): a personal claim is shelved by WHOSE
    # words ground it. ATTR: attributed never lands on plain USR (the third-party family/religion
    # row that was laundered into USR), and observed carries USR/OBS; a user-stated fact keeps
    # its USR/PREF / USR subclasses. Non-USR shelves (DEC, TECH, ...) are not touched.
    a = str(attr or "").strip().lower()
    base = ""
    if "user" in toks and any(v in toks for v in PREF_V):
        base = "USR/PREF"
    elif scores["DEC"] >= 1 and scores["DEC"] >= max(scores.values()):
        base = "DEC"
    else:
        ranked = sorted(scores.values(), reverse=True)
        if ranked[0] >= 2 and ranked[0] - ranked[1] >= 2:
            top = max(scores, key=scores.get)
            if top == "FIC":
                cut = next((FIC_CUTTERS[t] for t in toks if t in FIC_CUTTERS), None)
                base = f"FIC/{cut}" if cut else "FIC"
            else:
                base = top
        # NO keywords, no shelf - even for user scope. "The user's dev server was rebooted" is
        # about infrastructure, not the person; wild (unclassified) rides every UNFILTERED request,
        # which is the safe home for an uncertain fact. The USR lane fills on personal SIGNAL
        # (>= 2 tokens), not on scope and not on one stray word like "language" in a technical
        # sentence.
        elif scores["USR"] >= 2:
            base = "USR"
    if a == "attributed" and (base.startswith("USR") or (base == "" and scope == "user")):
        return "USR/ATTRIB"
    if a == "observed" and (base.startswith("USR") or (base == "" and scope == "user")):
        return "USR/OBS"
    return base


# ---- the geometry bank (instrument fix 2026-11-04) -------------------------------------------
# The cold scorer asks with `want = local render + delta` and VOIDs any ask whose prompt_tokens
# is not exactly that. The delta is what THIS boot charges on top of a template render, and it
# moves between boots: +7 for the reason-modes directive (2026-10-17), +42 for the boot's own
# head (the 2026-10-30 scar), +49 on the heretic boot (2026-11-01, measured per tick all week).
# The probe was ONE 1-token completion with a 30 s timeout, and its failure path returned 0 -
# the comment said "want stays banked" and there was no bank. Measured: every void of the
# 2026-11-03 18:46 tick was `ptok - expect == 49` (234 of 234), so 78 candidates came back
# UNSCORED, the blind-gate law left the window unmarked, and the tick spent 60 extracts and
# 234 cold asks to mark nothing. On 2026-10-31, 15 of 19 runs lost the probe and the day
# drained 59 turns. A transport hiccup should cost a probe, not a window.
def geom_bank_path(state_dir, model: str) -> Path:
    """The bank for ONE model id's prompt overhead: the number belongs to the boot that
    measured it, so a foreign boot's constant is not spent here (the instrument-freeze law)."""
    return Path(state_dir) / f"geom_{re.sub(r'[^A-Za-z0-9_.-]', '_', model)}.json"


def probe_delta(ptok_of, render_of, probe, state_dir, model: str, *, retries: int = 2,
                pause: float = 2.0, log=None) -> tuple[int, str]:
    """(delta, source): what the boot charges over a local render, on the cold shape the gate
    scores. `ptok_of(content)` is one 1-token completion (None = transport failure);
    `render_of(probe)` is the local chat-template render (token ids). source is
    "measured" (and banked for the next blind tick), "banked" (the probe could not reach the
    engine, so the last honest constant for THIS model id carries the window), or "none"
    (nothing measured and nothing banked - the old 0). Never raises: a sweep must not stall on
    its own instrument, and a blind window is recoverable, a dead tick is not."""
    def note(msg):
        if log:
            log(msg, flush=True)

    ids: list = []
    try:
        ids = list(render_of(probe) or [])
    except Exception as e:                                  # a missing tokenizer is a blind probe
        note(f"[geom] local render failed ({e!r}) - no delta to subtract")
    for attempt in range(1, max(1, retries) + 1):
        try:
            boot = ptok_of("{REASON:off}\n\n" + probe)      # the channel ask() uses
        except Exception as e:
            boot = None
            note(f"[geom] probe attempt {attempt} raised {e!r}")
        if boot is not None and ids:
            delta = int(boot) - len(ids)
            try:                                            # bank it: this is the whole point
                p = geom_bank_path(state_dir, model)
                tmp = p.with_name(p.name + ".tmp")          # NOT with_suffix: model ids carry dots
                tmp.write_text(json.dumps({"model": model, "delta": delta, "at": time.strftime("%F %T"),
                                           "probe_tokens": len(ids)}), encoding="utf-8")
                os.replace(tmp, p)
            except OSError as e:                            # an unwritten bank loses a retry, not a window
                note(f"[geom] bank unwritten ({e!r}) - measurement still spent this tick")
            return delta, "measured"
        if attempt < max(1, retries) and pause:
            time.sleep(pause)                               # the engine is busy; give it a moment
    try:
        bank = json.loads(geom_bank_path(state_dir, model).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0, "none"
    if bank.get("model") == model and isinstance(bank.get("delta"), int):
        return int(bank["delta"]), "banked"
    return 0, "none"


PAGE_PROMPT = """Rewrite this standing answer using ONLY the rows below. Plain words, short sentences, under 900 characters. If the rows do not cover part of the question, say so in one clause at the end — a page that invents is worse than a page that is thin.

Question: {question}

Rows (what the store holds right now):
{rows}

The current answer, kept for continuity of voice:
{current}

Answer:
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8006")
    ap.add_argument("--limit", type=int, default=0, help="max turns this run (0 = all pending)")
    ap.add_argument("--window", type=int, default=150,
                    help="turns per extract-score-mark window (card and crash radius advance one window at a time). "
                         "60 was the 2026-10-24 unit of work; a 1,200-turn day outruns 2 windows x 60 at one tick "
                         "per 30 min (the median said->written is 6.92 h), and the window's own cost is one extract "
                         "ask per turn plus 3 cold passes per candidate, so the ceiling is the engine's quiet, not the loop")
    ap.add_argument("--passes", type=int, default=3, help="cold passes per candidate (>= 3 protocol)")
    ap.add_argument("--max-facts", type=int, default=2, help="candidate facts extracted per turn")
    ap.add_argument("--sweep", action="store_true", help="idle-gated batches (hot-loop shape)")
    ap.add_argument("--interval", type=int, default=60, help="--sweep: seconds between idle checks")
    ap.add_argument("--max-wait", type=int, default=1800,
                    help="--sweep: seconds to wait for the engine to go quiet before this tick "
                         "gives up and exits 0 (audit 2026-11-07: the wait was unbounded - one tick "
                         "held the 30-min timer for ~14 h on 2026-11-04, and flock -n skipped every "
                         "tick behind it while the queue grew)")
    ap.add_argument("--idle-window", type=int, default=240,
                    help="--sweep: seconds the engine must go with NO request at all (server's "
                         "activity.last_request_at) before a batch may start - sustained quiet, "
                         "not quiet-at-the-instant (2026-10-16: the instant version fired into "
                         "every conversational gap and cost the real turns their KV reuse)")
    ap.add_argument("--batches", type=int, default=0, help="--sweep: stop after N batches (0 = forever)")
    ap.add_argument("--clerk-batch", type=int, default=1,
                    help="--sweep: file N wild facts per clerk call (1 = one call per fact, "
                         "the historic shape; 8 measured 10 calls for 40 facts against 80)")
    ap.add_argument("--queue", action="store_true",
                    help="--sweep: coalesce drain requests into ONE slot per key (newest snapshot "
                         "wins) and gate on a settle window instead of the full --idle-window, with "
                         "an age ceiling that dispatches anyway. Off = today's behaviour exactly.")
    ap.add_argument("--settle", type=float, default=15.0,
                    help="--queue: seconds of engine quiet that counts as settled "
                         "(two back-to-back prompts must not look idle; a coffee break must)")
    ap.add_argument("--queue-max-age", type=float, default=1800.0,
                    help="--queue: dispatch a held request past this age even while the engine is busy")
    ap.add_argument("--extract-only", action="store_true", help="smoke the extractor, skip cold-score")
    ap.add_argument("--no-date", action="store_true",
                    help="the CONTROL arm: extract with the pre-grounding prompt, byte-identical to the "
                         "one every fact now in the store was written with. Dated is the default; this "
                         "flag is what keeps the comparison a single-variable test. Why the date "
                         "matters: temporal reasoning is 0.465, the worst type on the board, and the "
                         "diagnostic names multi-event ORDERING as the mechanism - while a rendered "
                         "memory line carries no date at all, so the fact has to name its own day.")
    ap.add_argument("--apply", action="store_true",
                    help="write scored facts straight to memories (the pre-0.4 path). Default: "
                         "op=propose into the proposals quarantine until reviewed or auto-promoted")
    ap.add_argument("--no-store", action="store_true", help="score but do not remember/mark")
    ap.add_argument("--no-graph", action="store_true",
                    help="do not note the window's new fact ids for the graph pass "
                         "(strata.graphify reads <store>/strata-graphify/pending.json)")
    ap.add_argument("--graphify", action="store_true",
                    help="after the drain, run one graph pass over the facts this run noted "
                         "(LLM work on the served model, one chunk at a time, ~1 min per 8 files)")
    ap.add_argument("--graphify-threshold", type=int, default=24, metavar="N",
                    help="with --graphify: only pass when at least N facts are pending (default 24)")
    ap.add_argument("--pages", type=int, default=0, metavar="N",
                    help="after the drain, rewrite up to N standing PAGES (item 6): each page "
                         "carries its question and the rows it was written from, so a generation "
                         "is spent only on the pages whose rows moved (0 = off)")
    ap.add_argument("--no-law", action="store_true",
                    help="skip the supersession law's vector scrutiny (fact 3820): a new fact "
                         "cos>=0.85 from an active same-scope row normally gets a RESTATED/"
                         "CORRECTS/DIFFERENT judgment before storing; the lexical CORRECT route "
                         "and its amend step are unaffected")
    ap.add_argument("--dry-run", action="store_true", help="render + count, no engine asks")
    ap.add_argument("--tag", default=datetime.date.today().isoformat())
    a = ap.parse_args()
    a.tag = re.sub(r"[^A-Za-z0-9_-]", "_", a.tag)           # tag lands in filenames (c2 rule)
    if a.passes < 3:
        raise SystemExit("--passes >= 3 is mandatory protocol (V3/C-series: >= 3 passes)")
    url = a.url.rstrip("/")
    state = HERE / "state"
    state.mkdir(exist_ok=True)
    js = (state / f"curate_{a.tag}.jsonl").open("a")

    def rec(obj):
        obj = {"ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "tag": a.tag, **obj}
        js.write(scrub(json.dumps(obj, ensure_ascii=False)) + "\n")   # scrub at the choke
        js.flush()
        print(scrub(json.dumps({k: v for k, v in obj.items() if k not in ("ts", "tag")},
                               ensure_ascii=False))[:220], flush=True)  # point: no field

    st, health = http(url + "/health", timeout=15)
    if st != 200:
        raise SystemExit(f"/health -> {st}: no run")
    model = health.get("model") or "strata"
    st, resp = http(url + "/memory")
    if st != 200:
        raise SystemExit("GET /memory failed - is memory on?")
    stats = resp.get("stats") or {}                        # GET /memory = {"stats": {...}, "memories": [...]}
    db_path = stats.get("db")
    if not db_path:
        raise SystemExit("stats.db missing - cannot mark turns processed")
    print(f"health ok model={model} tag={a.tag} turns_pending={stats.get('turns_pending')} "
          f"memories={stats.get('memories')} channel=off/temp0.8 muted passes={a.passes}")

    tok, tpl = load_tokenizer(), load_template()
    from serve import frontend as F                    # the assert's GROUND TRUTH literal set
    CTRL_LITERALS.extend(sorted({*F.LITERAL_TAGS, *tok.control_tokens}, key=lambda x: -len(x)))

    def ask(text, maxtok, want_geom=None, kind=""):
        """one muted generation; returns (answer, ptok, geom_ok) - transport failure -> (None,..).

        `VERB_TEMP` (2026-11-24): the harvest ran EVERY verb at 0.8, a number chosen for the
        extraction passes where variety helps. The shelf clerk is a different shape of question -
        one fact, a fixed menu, one code - and at 0.8 it did not agree with itself: the label
        panel measured AGREEMENT 0.42-0.60 (two identical asks, same fact, same menu) against
        0.88 at 0.2 and 0.96 at temp 0. The answer RATE moved too (0.67 at 0.8 → 0.92 at 0), so
        the blanks were never a token budget: they were sampling. 0.2 keeps a little room for a
        fact that genuinely fits two drawers, and gives up a third of the coin-flips.
        """
        # Mistral 5 Nano (arc-controller Phase 2.1/2.2): its route takes explicit
        # reasoning_effort low/high/max (omitted defaults high) and its own sampling
        # (temperature 1.0 / top_p 1.0 / min_p 0.005); curation always runs at low.
        # The {REASON:off} directive is this repo's Qwen-template word - on a Mistral
        # template it would be literal prompt text, so that route drops it.
        if "mistral" in str(model).lower() or "nano" in str(model).lower():
            from serve.decision import mistral_sampling
            body = {"model": model, "messages": [{"role": "user", "content": text}],
                    **mistral_sampling("low"),
                    "max_tokens": maxtok, "stream": False}
        else:
            body = {"model": model, "messages": [{"role": "user", "content": "{REASON:off}\n\n" + text}],
                    "temperature": VERB_TEMP.get(kind, 0.8), "reasoning_effort": "off",
                    "max_tokens": maxtok, "stream": False}
        st, r = http(url + "/v1/chat/completions", body, headers={"X-Strata-Memory": "off"})
        if st != 200:
            return None, None, False
        ans = (((r.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        ptok = (r.get("usage") or {}).get("prompt_tokens")
        geom = None if want_geom is None else (ptok == want_geom)
        return ans, ptok, geom

    # ---- Phase 7: the decision model over /v1/systemone (503 = today's behaviour) ----------
    _QUESTIONS = {}
    try:
        _QUESTIONS = json.loads((ROOT / "serve" / "questions.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        _QUESTIONS = {}

    _TOGGLES = {"memory_worthy": "ome_noise_filter", "supported": "claim_grounding"}
    _dm_cfg_cache: dict = {}

    def _dm_cfg():
        if "cfg" not in _dm_cfg_cache:
            cfg = {}
            try:
                st, r = http(url + "/v1/status", timeout=15)
                dm = (r or {}).get("decision_model") if st == 200 and isinstance(r, dict) else None
                if isinstance(dm, dict) and isinstance(dm.get("config"), dict):
                    cfg = dm["config"]
                _dm_cfg_cache["cfg"] = cfg
            except Exception:  # noqa: BLE001 - unknown cfg: ask anyway, server decides
                _dm_cfg_cache["cfg"] = {}
        return _dm_cfg_cache["cfg"]

    def systemone_q(name, q, state):
        """One noul question (canonical or custom) via /v1/systemone; None = off/failed."""
        toggle = _TOGGLES.get(name)          # plan toggles honoured here, not bypassed
        if toggle and _dm_cfg().get(toggle) is False:
            return None
        if q is None:
            return None
        try:
            st, r = http(url + "/v1/systemone",
                         {"state": state, "questions": {name: q}},
                         headers={"X-Strata-Background": "1"}, timeout=120)
            if st != 200:
                return None
            a = (r.get("answers") or {}).get(name) or {}
            return float(a["noul"]) if "noul" in a else None
        except Exception:  # noqa: BLE001
            return None

    def systemone(name, state):
        """One canonical noul question via the server's decision model; None = off/failed."""
        return systemone_q(name, _QUESTIONS.get(name), state)

    # ---- the supersession law's vector arm (see LAW_TH above) ------------------------------
    law_emb = None
    law_rows = None       # (id, text, scope, L2-normalized vec), fetched once per sweep run

    def law_check(fact, scope, when=None):
        """(verdict, old_id, old_text, cos) when a fact-to-store sits LAW_TH+ cosine from an
        active SAME-SCOPE row (corrections live where the old claim lives), else None. Any
        trouble -> None: the law never loses a fact and never stops a sweep.

        `when` is when the fact was SAID (the turn's date, not the tick's clock), and it rides
        into the judge prompt as a mark — see `law_prompt`. A row's own date comes from the
        matrix, so the two sides are comparable without the model guessing."""
        nonlocal law_emb, law_rows
        try:
            if law_rows is None:
                import numpy as np
                from serve import memory as _M
                from serve.embedder import create
                # the swap law (2026-10-24): the sweep's law-check must embed with the SAME
                # model the server ranks with, or the cosine compares apples to oranges -
                # measured danger: a 384-d query against a 768-d matrix raised and the
                # except-clause swallowed it, silently disarming the law mid-swap. The live
                # stats name the model; the one-data-folder layout resolves it to a dir.
                model = ((stats.get("embedder") or {}).get("model"))
                if not model:
                    rec({"kind": "law_skip", "reason": "store names no embedder; vector arm skipped"})
                    return None
                law_emb = create(str(data_dir(ROOT) / "embeddings" / model), name=model, threads=4)
                sdir = stats.get("dir") or (os.path.dirname(db_path) if db_path else "")
                with _M.attach(sdir) as con:
                    # FACTS ONLY (audit 2026-11-07): the law compares a fact to the facts the box
                    # believes, and the candidate filter below is by SCOPE - so loading 33,382
                    # corpus chunks every tick moved 109 MB of vectors to drop 20 runs later.
                    raw = con.execute("select m.id, m.text, m.scope, e.vec, m.created_at "
                                      "from memories m "
                                      "join embeddings e on e.id = m.id"
                                      " where m.invalid_at is null and " + _M.DOC_FACT_SQL).fetchall()
                V = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in raw]) if raw \
                    else np.zeros((0, law_emb.dims), dtype=np.float32)
                V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
                law_rows = [(r[0], r[1], r[2], V[i], r[4]) for i, r in enumerate(raw)]
                rec({"kind": "law_matrix", "rows": len(law_rows)})
            cand = [r for r in law_rows if r[2] == scope]
            if not cand:
                return None
            cos, row = near_dupe_cos(law_emb.embed_docs([fact])[0], cand)   # docs, not query:
            if cos < LAW_TH:                                                # see EMBED-SPACE LAW
                return None
            # Phase 7 dedup prefilter: supported both ways decides without the judge.
            # Phase 1.1 (arc-controller): both-low is NOT "different" by itself - an update
            # scores low both ways because supported has no contradiction class. At high
            # cosine a both-low pair goes to the contradiction check, and only an explicit
            # no-conflict (or low cosine) skips the judge. LAW_TH (0.78) already sits above
            # the default 0.70 gate, so in this arm the cosine half of the gate is the
            # config's line for boxes that lower LAW_TH; the check still decides.
            _fwd = systemone("supported", {"source": row[1], "claim": fact})
            _rev = systemone("supported", {"source": fact, "claim": row[1]})
            try:
                _sim_th = float(_dm_cfg().get("dedup_contradiction_sim") or 0.70)
            except (TypeError, ValueError):
                _sim_th = 0.70
            _contra = None
            _prefilter_on = _dm_cfg().get("dedup_prefilter", True) is not False
            if _prefilter_on and _fwd is not None and _rev is not None and _fwd < 0.5 and _rev < 0.5 \
                    and cos >= _sim_th:
                _contra = systemone_q("contradiction", CONTRADICTION_QUESTION,
                                      {"passage": fact, "source": row[1],
                                       "claim": row[1]})
            if not _prefilter_on and _fwd is not None and _rev is not None:
                # toggle off: the pre-Phase-1.1 law exactly (both-low = different)
                _verdict = "duplicate" if (_fwd >= 0.5 and _rev >= 0.5) else \
                    ("different" if (_fwd < 0.5 and _rev < 0.5) else "judge")
            else:
                _verdict = dedup_decision(_fwd, _rev, cos, _contra, _sim_th) \
                    if (_fwd is not None and _rev is not None) else "judge"
            if _verdict == "duplicate":
                rec({"kind": "law_flag", "cos": round(cos, 3), "old_id": row[0],
                     "verdict": "RESTATED", "via": "systemone-prefilter"})
                return "RESTATED", row[0], row[1], cos
            if _verdict == "different":
                rec({"kind": "law_prefilter_diff", "old_id": row[0],
                     "cos": round(cos, 3), "contradiction": None if _contra is None
                     else round(_contra, 3)})
                return None
            ans, _, _ = ask(law_prompt(fact, when, row[1], row[4] if len(row) > 4 else None), 12,
                            kind="law_judge")
            verdict = law_verdict(ans)
            rec({"kind": "law_flag", "cos": round(cos, 3), "old_id": row[0], "verdict": verdict})
            return verdict, row[0], row[1], cos
        except Exception as e:                        # noqa: BLE001 - the law never loses a fact
            rec({"kind": "law_err", "err": str(e)[:120]})
            return None

    # ---- the window law (2026-10-24 night) -------------------------------------------------
    # Turns are marked processed per WINDOW (extract -> cold-score -> store -> mark), not at
    # run end. The old tail-mark made the Curation card a cliff: a 1,000-turn drain showed no
    # movement until it showed everything (owner's screenshot, twice tonight). Per-window marks
    # make the card honest AND shrink the crash radius from the whole backlog to one window -
    # the exact hole the 12:47 restart ate 93 turns through: extraction succeeded, the mark
    # waited for the run, scoring died on the restart, the turns were eaten blind. The blind-
    # gate law rides along: a window whose candidates ALL come back UNSCORED is not marked -
    # an instrument that cannot see does not eat the week's turns twice.
    # SELF-MEASURED GEOMETRY (instrument fix 2026-10-24, found by the venue drain): ask() sends
    # "{REASON:off}\n\n" as a text prefix, but want below is rendered WITHOUT it - so the exact-
    # equality geometry gate passes only while the boot consumes the directive template-side at
    # zero tokens, which is what the banked C-series channel measured. The fork's reason-modes
    # update (2026-10-17) moved to boots that COUNT the directive literally (+7 measured, prod
    # and venue alike) - every cold pass since has voided: 484 candidates UNSCORED, 987 void
    # passes, zero scored classes from 2026-10-17 08:10 to tonight, turns marked processed the
    # whole time while the harvest was discarded. The channel bytes stay banked; want now grows
    # by whatever THIS boot charges, probed twice per run. A consuming boot measures 0 and prod
    # geometry law survives byte-identical; a counting boot gets honest geometry back.
    #
    # THE SCAR, 2026-10-30: a difference of two BOOT-side renders cannot see a constant the boot
    # adds to EVERY prompt - it cancels.  That is the hole the "+7" fell into: honest about the
    # directive, blind to everything else, while the boot had grown a head of its own (one message,
    # two counts: this tool's local render 19 tok, the boot's prompt_tokens 61 - a constant +42).
    # So all 27 cold passes of every tick voided by exactly 42, every candidate came back UNSCORED,
    # no window was marked, and the queue sat at 298 turns overnight.  The probe now measures the
    # WHOLE gap - boot count minus local render, on the cold shape the gate actually scores - which
    # is the quantity `want` needs, not merely the directive's share of it.
    def boot_delta():
        """The live adapter: the two instruments the probe needs are main()'s, the policy -
        retry, bank, spend the bank - is probe_delta's, where the tests can reach it."""
        def ptok_of(content):
            body = {"model": model, "messages": [{"role": "user", "content": content}],
                    "temperature": 0.8, "reasoning_effort": "off", "max_tokens": 1, "stream": False}
            st, r = http(url + "/v1/chat/completions", body,
                         headers={"X-Strata-Memory": "off"}, timeout=30)
            return (r.get("usage") or {}).get("prompt_tokens") if st == 200 else None

        def render_of(p):
            ids, _ = live_render(tok, tpl, [{"role": "user", "content": p}], "off")
            return ids

        return probe_delta(ptok_of, render_of, COLD_PROBE, state, model, log=print)

    stored = {"FILL": 0, "STABILIZE": 0, "CORRECT": 0, "DONT-STORE": 0}
    unscored = 0
    ddelta, dsrc = (0, "none") if (a.dry_run or a.extract_only) else boot_delta()
    print(f"[geom] prompt overhead {dsrc} this boot (boot count - local render): {ddelta:+d} tok",
          flush=True)
    review: list[str] = []
    store_dir = stats.get("dir") or (os.path.dirname(db_path) if db_path else "")

    def mark_ids(ids):
        if a.no_store or not ids:
            return
        if not store_dir:
            raise SystemExit("stats.dir missing - cannot mark turns processed")
        from serve.memory import attach                        # the ATTACH law (measured, R0b):
        with attach(store_dir, autocommit=True) as con:        # safe mid-server-run, never a stop
            with con.cursor() as cur:
                cur.executemany("update turns set processed=1 where id = %s",
                                [(int(i),) for i in ids])

    def score_batch(cands):
        # THE SHELVING QUEUE (2026-11-24, Phase 4). The keyword map is free; the clerk is a decode,
        # and the old shape spent ONE call per fact the map could not name. `fact_class` is a pure
        # keyword argmax, so the pre-pass costs nothing and the window's wild facts go out in
        # groups of `--clerk-batch` in one call each. Measured on the label panel over 40
        # harvest-written facts: the single arm agrees with itself 0.88 of the time in 80 calls,
        # the batch-of-8 arm 0.68 in 10 calls, and the batch FILES more (WILD 0.07 against 0.20) —
        # a model handed a list commits where a model handed one fact shrugs. Batch 1 is today's
        # shape exactly, and a fact the batch leaves wild is not re-asked: wild rides every ask.
        plan: dict = {}
        if a.clerk_batch > 1 and ask is not None:
            need = [c for c in cands
                    if not fact_class(c["fact"], c["scope"], c.get("lane", "fact"), c.get("attr", ""))]
            for i in range(0, len(need), a.clerk_batch):
                grp = need[i:i + a.clerk_batch]
                got = clerk_class_batch([c["fact"] for c in grp], ask)
                for c, code in zip(grp, got):
                    if code:
                        plan[c["turn_id"]] = code
        scored_here = unscored_here = 0
        for c in cands:
            text = f"{COLD_PREAMBLE}\n{c['probe']}"
            ids, _ = live_render(tok, tpl, [{"role": "user", "content": text}], "off")
            want = len(ids) + ddelta
            cold = []
            for p in range(a.passes):
                ans, ptok, geom = ask(text, 24, want_geom=want, kind="cold")
                if ans is None:
                    rec({"kind": "cold", "turn_id": c["turn_id"], "pass": p + 1, "transport": "fail"})
                    continue
                if not geom:                                   # per-ask VOID (V3 precedent): the
                    rec({"kind": "cold", "turn_id": c["turn_id"], "pass": p + 1, "void": True,
                         "ptok": ptok, "expect": want})        # candidate's band needs >= 3 alive
                    continue
                g = bool(hit(ans, c["gold"]))
                cold.append({"gold_hit": g, "idk": idk_p(ans), "answer": scrub(ans)[:90],
                             "ptok": ptok})
            if len(cold) < a.passes:
                # No `unscored += 1` here: the name belongs to the enclosing scope, and a bare
                # binding in THIS function makes it local (UnboundLocalError, the only thing this
                # branch ever did).  The tally is `unscored_here` below, returned at the window's
                # end and added to the run total by the caller.  Cost of the mistake: every tick
                # from 2026-10-30 00:33 died here before the store and the per-window mark.
                cls, mixed, full = "UNSCORED", False, None
            else:
                cls, mixed = classify(cold)
                full = cold
            c["cls"], c["mixed"], c["cold"] = cls, mixed, full
            scored_here += cls != "UNSCORED"
            unscored_here += cls == "UNSCORED"
            if cls == "CORRECT" and c.get("turn_probe"):
                # trust-axis policy (measured 2026-10-12): probe-shaped traffic - quiz question in,
                # <=12-word answer out - RESTATES the gold sheet, it does not correct the world. Its
                # CORRECT verdict demotes to FILL: stored, shelved, journaled, but it never gets a
                # supersede target - that is how turn 565 retired turn 564's 40-second-old row. The
                # venue's original call survives in the review line and the probe_demote record.
                rec({"kind": "probe_demote", "turn_id": c["turn_id"], "fact": c["fact"][:80]})
                cls = "FILL"
                c["demoted"] = "probe"
            # JOURNAL, NOT STORE (2026-10-17 shelving audit): counters, commit snapshots and
            # in-progress analysis are work-state - the journal already carries them, and stored
            # they become tomorrow's stale "facts": the store-381 fossil, the 2,655-row counter,
            # the "95% too coarse" claim extracted from this audit's own mid-flight words, all
            # retired by hand the day they were filed. The turn still counts as curated and the
            # review line still shows the candidate - it just does not become durable memory.
            work_state = cls not in ("UNSCORED", "DONT-STORE") and is_work_state(c["fact"])
            if work_state:
                rec({"kind": "work_state_skip", "turn_id": c["turn_id"], "fact": c["fact"][:90]})
            if cls not in ("UNSCORED", "DONT-STORE") and not a.no_store and not work_state:
                # §11: DONT-STORE is "log noise, not memory" - the review list carries it, the
                # store does not. (drain409e audit found 5 DONT-STOREs stored by the pre-fix
                # code; they were forgotten by hand the same night, source-tag verified.)
                fields = {"text": c["fact"], "scope": c["scope"],
                          "source": f"curation-{datetime.date.today().isoformat()}",
                          "class": fact_class(c["fact"], c["scope"], c.get("lane", "fact"),
                                              c.get("attr", ""))
                                   # 2026-11-02: keywords first (free), then the clerk for
                                   # what they cannot name - one model call per wild fact.
                                   # 2026-11-24 (Phase 4): with --clerk-batch the queue has
                                   # already answered for this window, so the plan is read
                                   # first and the solo call is the fallback.
                                   or plan.get(c["turn_id"])
                                   or clerk_class(c["fact"], ask),
                          # PHASE 4.5: shelf at store time; the lanes (item 4, 2026-10-23) shelve first
                          "provenance": {"turn_id": c["turn_id"], "probe": c["probe"], "gold": c["gold"],
                                         "cls": cls, "mixed": mixed, "passes": cold, "model": model,
                                         # audit 09 finding 4 (Grok Q3): whose words + the verbatim span
                                         # the fact came from - a row without these is unverified by
                                         # construction, and tools/retro_audit.py measures the older ones
                                         "attribution": c.get("attr", "unverified"),
                                         "source_quote": c.get("quote", ""),
                                         "quote_ok": c.get("quote_ok", False),
                                         "quote_side": c.get("quote_side", "none"),
                                         "ungrounded_names": c.get("ungrounded_names", []),
                                         # the lane rides the provenance jsonb: no schema change, and
                                         # the state_key is what the same-key supersede matches on later
                                         "lane": c.get("lane", "fact"),
                                         # THE REASON rides here (2026-10-29): jsonb again, no schema change, and the tool prints
                                          # it only when it is non-empty - the row that can say WHY it
                                          # stands is the row a later reader can weigh against a changed
                                          # world instead of re-deriving from scratch.
                                          "why": c.get("why", ""),
                                          "state_key": c.get("state_key", "")}}
                if c.get("lane") == "state" and c.get("state_key"):
                    # THE ROW MUST WEAR THE KEY IT IS MATCHED BY (2026-11-22, the optimization pass).
                    # The state lane supersedes BY KEY, and _state_pick reads the canonical shape out of
                    # the TEXT ('key =' / 'key:'); measured on the live store, 0 of 366 active
                    # lane=state rows carried it - the model writes "The Vulkan renderer's CPU hot path
                    # measured 31-36 ms" and names the key only in LANE - so the durability law retired
                    # nothing and every fresh observation added a row (key `engine`: 18 active, `path`
                    # 14, `suite` 7). Prefix the key at store time: the row stays readable, the next
                    # look retires it, and the lane's promise becomes true of the store.
                    fields = {**fields, "text": state_text(c["state_key"], fields["text"])}
                    c["fact"] = fields["text"]
                if not a.apply:
                    # everos-port 0.4 (2026-12-16): the DEFAULT sweep QUARANTINES instead of
                    # writing memories. The scored candidate lands as a `proposals` row (kind=fact)
                    # whose payload still carries the full field set (text, scope, source, class,
                    # provenance with attr/quote/why/lane) and whose evidence carries the turn and
                    # cold-score record; nothing enters memories/search until reviewed or
                    # auto-promoted (op=promote, tools/m14_proposals.py). --apply is the pre-0.4
                    # direct-write path, kept for the control arm and the old tooling.
                    _inj = systemone("injection", {"text": c.get("fact") or ""})
                    if _inj is not None and _inj >= injection_threshold(url):   # Phase 7 ingestion guard, server threshold
                        rec({"kind": "inject_skip", "turn_id": c["turn_id"], "injection": round(_inj, 3)})
                        continue
                    conf = 0.5 + (0.2 if c.get("attr") == "user" and c.get("quote_ok") else 0.0)
                    pbody = {"op": "propose", "kind": "fact", "scope": c["scope"],
                             "payload": fields, "confidence": conf,
                             "evidence": {"turn_id": c["turn_id"], "probe": c.get("probe", ""),
                                          "gold": c.get("gold", ""), "cls": cls, "mixed": mixed,
                                          "passes": [{"gold_hit": x.get("gold_hit"), "idk": x.get("idk")}
                                                     for x in cold]}}
                    st, r = http(url + "/memory", pbody, timeout=60)
                    pr = (r or {}).get("proposal") if isinstance(r, dict) else None
                    c["proposal_id"] = pr.get("id") if isinstance(pr, dict) else None
                    c["proposal_deduped"] = pr.get("deduped") if isinstance(pr, dict) else None
                    if st != 200:
                        rec({"kind": "propose", "turn_id": c["turn_id"], "http": st,
                             "err": str(r)[:120]})
                    else:
                        rec({"kind": "propose", "turn_id": c["turn_id"],
                             "proposal_id": c["proposal_id"],
                             "deduped": c.get("proposal_deduped"), "cls": cls})
                else:
                    body = {"op": "remember", **fields}
                    stored_now = False
                    if cls == "CORRECT":
                        # job 7 routing: a correction SUPERSEDES the fact it contradicts (found by content
                        # address) instead of parking a 121st near-dupe beside it in recall. The supersession
                        # law's second half (fact 3820): the survivor is AMENDED to carry the trail.
                        old, old_text = supersede_id(url, c["fact"], c["scope"], rec, min_created=batch_start)
                        if old:
                            amended = amend_with_history(ask, c["fact"], old_text)
                            if amended:
                                fields = {**fields, "text": amended}
                                c["amended"] = True
                            body = {"op": "correct", "id": old, **fields}
                            c["supersedes"] = old
                    elif c.get("lane") == "state" and c.get("state_key"):
                        # the machine-state lane's durability law (item 4, 2026-10-23): state supersedes
                        # BY KEY before any cosine law runs - the stale value retires the moment the fresh
                        # observation stores, and the two never coexist for recall to confuse.
                        old = state_supersede_id(url, c["state_key"], c["scope"], rec, min_created=batch_start)
                        if old:
                            body = {"op": "correct", "id": old, **fields}
                            c["supersedes"] = old
                    elif not a.no_law and not c.get("turn_probe"):
                        # the law's first half: a NEW fact near-identical (cos >= LAW_TH) to an active row
                        # gets a judgment BEFORE it stores - restatements retire the older, corrections
                        # land amended, DIFFERENT verdicts store both. Probe-shaped traffic is exempt (the
                        # 2026-10-12 cascade law: quiz echoes do not correct the world).
                        law = law_check(c["fact"], c["scope"], when=c.get("turn_when"))
                        if law and law[0] == "CORRECTS":
                            amended = amend_with_history(ask, c["fact"], law[2])
                            if amended:
                                fields = {**fields, "text": amended}
                                c["amended"] = True
                            body = {"op": "correct", "id": law[1], **fields}
                            c["supersedes"] = law[1]
                        elif law and law[0] == "RESTATED":
                            st, r = http(url + "/memory", body, timeout=60)
                            # item 6: stored_now only on a 200. Setting it before the
                            # HTTP check made a FAILED restatement store skip the
                            # fallback path entirely - the fact vanished and the turn
                            # still counted as stored. On failure we fall through to
                            # the plain store below (and the error is recorded there).
                            stored_now = (st == 200)
                            c["mem_id"] = (r or {}).get("id") if stored_now else None
                            if c["mem_id"] and c["mem_id"] != law[1] and not (r or {}).get("deduped"):
                                http(url + "/memory", {"op": "invalidate", "id": law[1], "by": c["mem_id"]},
                                     timeout=60)
                                c["supersedes"] = law[1]      # newer stands; older retires into the chain
                    if not stored_now:
                        st, r = http(url + "/memory", body, timeout=60)
                        if st == 400 and body["op"] == "correct":     # server predates op=correct: plain store
                            st, r = http(url + "/memory", {"op": "remember", **fields}, timeout=60)
                            c["supersedes"] = "deferred:server-predates-correct"
                        c["mem_id"] = (r or {}).get("id")
                    if st != 200:
                        rec({"kind": "remember", "turn_id": c["turn_id"], "http": st,
                             "err": str(r)[:120]})
                    if not a.no_law and law_rows is not None and c.get("mem_id") \
                            and st == 200 and not (r or {}).get("deduped"):
                        try:                                            # keep the matrix current WITHIN
                            import numpy as _np                         # the run: the manual drain of
                            sv = law_emb.embed_docs([fields["text"]])[0]  # 2026-10-17 minted two RTX-4090
                            sv = sv / (_np.linalg.norm(sv) + 1e-9)      # twins 19 s apart that could not
                            law_rows.append((c["mem_id"], fields["text"], c["scope"], sv,
                                             time.time()))              # see each other. The 5th slot is
                                                                        # the date the judge reads.
                        except Exception:                               # noqa: BLE001 - freshness is a
                            pass                                        # bonus, never a risk to the store
            stored[cls] = stored.get(cls, 0) + 1
            rec({"kind": "score", "turn_id": c["turn_id"], "cls": cls, "mixed": mixed,
                 "fact": c["fact"][:90], "gold": c["gold"][:40], "supersedes": c.get("supersedes"),
                 "hits": [x["gold_hit"] for x in cold]})
            review.append(f"[{cls}{'/mixed' if mixed else ''}] (turn {c['turn_id']}) {c['fact']}\n"
                          f"    probe: {c['probe']}  gold: {c['gold']}  "
                          f"attr: {c.get('attr', 'unverified')}  quote_ok: {c.get('quote_ok', False)}  "
                          f"cold: {' | '.join(x['answer'][:40] for x in cold)}")
        return scored_here, unscored_here

    # ---- extraction windows ----------------------------------------------------------------
    processed_ids: list[int] = []
    handled: set[int] = set()      # ids skipped ONCE this run (transport/render deaths): the
    candidates: list[dict] = []    # op=turns keeps returning unmarked turns, and the fetch
    seen: set[str] = set()         # loop must not re-extract the same window forever
    drained = fails = 0
    turn_fetch_failed = False      # see the op=turns clause: a failed fetch is an unknown queue
    batch = 0
    marked_total = 0
    iqueue = IdleQueue(state / "idle_queue.json", settle=a.settle, max_age=a.queue_max_age) if a.queue else None
    if iqueue is not None:
        print(f"idle-queue on: settle {a.settle:.0f}s, max age {a.queue_max_age:.0f}s, "
              f"{iqueue.pending()} slot(s) restored", flush=True)
    wmark_c = wmark_t = 0          # window watermarks into candidates / processed_ids
    gate_t0 = time.time()          # the silence gate's own deadline (see --max-wait)
    batch_start = time.time()     # sibling protection for supersede: a correction's target must
    while True:                   # predate this batch - candidates from one sweep must not eat
                                  # each other's fresh rows (the 2026-10-12 turn-565-ate-564 bug)
        # idle gate (hot-loop shape): never extract into the middle of someone's request - and
        # "idle" means SUSTAINED quiet, not quiet-at-the-instant. Measured the failure of the
        # instant check the day it shipped its successor (2026-10-16): between interactive turns
        # the engine reads idle for 10-60 s at a time, the sweep fired into every gap, and each
        # small ask shredded the conversation checkpoint - the real turns came back REUSED 0
        # and re-read 246k tokens every time. activity.last_request_at is the server's own
        # record of the last byte it served; requiring it to age --idle-window seconds lets a
        # human work uninterrupted and drains the journal when the machine is truly left.
        # (And the keys this gate first read - top-level "busy"/"queued" - do not exist in
        # /v1/status at all, so the gate never actually blocked: activity.in_flight does.)
        if a.sweep:
            st, svc = http(url + "/v1/status", timeout=15)
            # FAIL CLOSED (audit 2026-11-07): the gate read `svc.get("activity")` on a reply that
            # never arrived - http() answers (0, {"error": ...}) on a timeout - so a status probe
            # that timed out mid-prefill opened the window and spent 60 extract asks straight into
            # a busy box, the exact cost the 240 s gate was bought for on 2026-10-16.
            if st != 200 or "activity" not in svc:
                print(f"status probe failed (HTTP {st}) - sweep waits", flush=True)
                time.sleep(min(a.interval, POLL_S))
                continue
            act = svc.get("activity") or {}
            busy = ((act.get("in_flight") or 0) > 0 or bool(svc.get("busy"))
                    or (svc.get("queued") or 0) > 0)
            quiet = time.time() - (act.get("last_request_at") or 0)
            if iqueue is not None:
                # One slot per key, newest snapshot wins (the shape is Hermes'
                # agent/review_idle_queue.py:1-13): ten timer ticks that all want
                # a drain cost ONE drain, and a slot aged past --queue-max-age
                # dispatches through a busy spell so a working day cannot starve
                # the shelf. The 240 s gate stays the law when the flag is off.
                iqueue.submit("drain", {"requested_at": time.time(), "quiet": round(quiet, 1)})
                if not iqueue.due(quiet_for=None if not busy else quiet):
                    print(f"idle-queue holding: {quiet:.0f}s quiet (wants settle {a.settle:.0f}) "
                          f"- sweep waits", flush=True)
                    time.sleep(min(a.interval, POLL_S))
                    continue
                iqueue.take("drain")
            elif busy or quiet < a.idle_window:
                print(f"engine busy or only {quiet:.0f}s quiet (wants {a.idle_window}) "
                      f"- sweep waits", flush=True)
                if time.time() - gate_t0 > a.max_wait:
                    print(f"sweep gives up after {(time.time() - gate_t0) / 60:.0f} min of waiting; "
                          f"the queue keeps its turns for the next tick", flush=True)
                    break
                time.sleep(a.interval)
                continue
        st, r = http(url + "/memory", {"op": "turns", "limit": min(1000, a.window)}, timeout=60)
        # the window (2026-10-24 night): the old law was FETCH-1000-BECAUSE-MARKS-COME-
        # AT-THE-END (a 50-fetch made batch 2 re-see batch 1's still-unmarked turns and
        # the handled-filter ended the run at the first window - drain409d stopped at
        # exactly 50 that way). Marks now land per window, so the fetch shrinks to the
        # unit of work: the card falls in view and a dead run re-extracts at most one
        # window. The endpoint's own cap (memory.py:368) stays the hard ceiling.
        # A FAILED FETCH IS NOT AN EMPTY QUEUE (audit 2026-11-07): the old code answered
        # `(r.get("turns") or []) if st == 200 else []`, broke the loop, and printed a clean
        # 0-turn drain. 33 ticks of cron.log carry `db_pending_after=None` - the same GET
        # failing a second time, its (0, {...}) answer having no `stats` key.
        if st != 200:
            print(f"op=turns failed (HTTP {st}) - the queue is unknown, not empty", flush=True)
            turn_fetch_failed = True
        turns = (r.get("turns") or []) if st == 200 else []
        if a.limit:
            turns = turns[:max(0, a.limit - drained)]
        turns = [t for t in turns if t["id"] not in handled]   # the termination fix
        if not turns:
            break
        for t in turns:
            try:                                    # a poison turn must not kill the whole drain
                prompt = extract_prompt(t, a.max_facts, dated=not a.no_date)
                ids, _ = live_render(tok, tpl, [{"role": "user", "content": prompt}], "off")
            except Exception as e:                  # render assert on unexpected content: record,
                rec({"kind": "extract", "turn_id": t["id"], "render_error":              # noqa: BLE001
                     f"{type(e).__name__}: {e}"[:120]})
                handled.add(t["id"])                # skip ONCE this run (the drain409c lesson:
                print(f"turn {t['id']}: RENDER SKIP (left pending)", flush=True)
                continue                            # never-marked + never-handled = 306K spin
            if a.dry_run:
                print(f"turn {t['id']}: extract ask renders to {len(ids)} tok")
                drained += 1
                continue
            _mw = systemone("memory_worthy", {"text": ((t.get("user") or "") + "\n" + (t.get("assistant") or ""))[:4000]})
            if _mw is not None and _mw < 0.5:      # Phase 7 noise filter: skip Stage 1 for noise
                rec({"kind": "extract_skip", "turn_id": t["id"], "memory_worthy": round(_mw, 3)})
                processed_ids.append(t["id"]); handled.add(t["id"]); drained += 1
                continue
            ans, ptok, _ = ask(prompt, 256, kind="extract")
            if ans is None:
                fails += 1
                handled.add(t["id"])                # skip once, same spin lesson
                print(f"turn {t['id']}: extract TRANSPORT FAIL (left pending)", flush=True)
                continue
            n = 0
            new_facts: list[str] = []
            for ln in extract_lines(ans):
                if n >= a.max_facts:
                    # --max-facts was ADVISORY (audit 2026-11-07): the prompt says "up to k" and the
                    # loop capped nothing, so the live histogram ran 0..4 against a default of 2 and
                    # the sweep's cost per turn was the model's mood, not the setting.
                    break
                c = parse_extract_line(ln, t["user"], t["assistant"])
                if c is None:
                    continue
                _sup = systemone("supported", {"source": (t.get("user") or "") + "\n" + (t.get("assistant") or ""),
                                               "claim": c["fact"]})
                if _sup is not None and _sup < 0.5:   # Phase 7 grounding: never write a hallucinated fact
                    rec({"kind": "ground_skip", "turn_id": t["id"], "supported": round(_sup, 3),
                         "fact": c["fact"][:90]})
                    continue
                # ATTRIBUTION (item 2a): deterministic, unlike the supported fail-open
                # above (503 = today's behaviour by design). A user-stated candidate
                # carrying a name the user never wrote in this turn is skipped here,
                # with the reason recorded - never stored, never left to a reviewer
                # to catch a name the turn itself refutes.
                if c.get("attr") == "user" and c.get("ungrounded_names"):
                    rec({"kind": "ungrounded_skip", "turn_id": t["id"],
                         "ungrounded_names": c["ungrounded_names"],
                         "fact": c["fact"][:90]})
                    continue
                key = norm(c["fact"])
                if key in seen:
                    continue
                seen.add(key)
                n += 1
                new_facts.append(c["fact"][:90])           # NOT candidates[-n:]: with n=0 that
                candidates.append({"turn_id": t["id"], "turn_scope": t["scope"],
                                   "fact": c["fact"], "probe": c["probe"], "gold": c["gold"],
                                   "turn_probe": _probe_shape(t["user"], t["assistant"]),
                                   "scope": "user" if c["scope"] == "user" else t["scope"],
                                   "attr": c["attr"], "quote": c["quote"],
                                   "quote_ok": c["quote_ok"],
                                   "quote_side": c["quote_side"],  # slice returns the WHOLE list (-0 == 0)
                                   # THE LANES WERE PARSED AND THEN DROPPED (found 2026-10-29 while adding WHY beside them):
                                    # parse_extract_line returns lane and state_key, this dict never
                                    # carried them, so every c.get("lane", "fact") downstream read the
                                    # DEFAULT - and the taboo-lane durability law ("a rule you have not
                                    # needed yet is a rule you have not outgrown") has been dead since
                                    # it shipped. The prod store shows the corpse: provenance->>'lane'
                                    # is fact|890 and <none>|708, with ZERO taboo and ZERO state rows.
                                    "lane": c["lane"], "state_key": c["state_key"],
                                    "why": c.get("why", ""),
                                    "ungrounded_names": c.get("ungrounded_names", []),
                                     "extract_ptok": ptok})
            processed_ids.append(t["id"])
            handled.add(t["id"])
            drained += 1
            rec({"kind": "extract", "turn_id": t["id"], "cands": n, "ptok": ptok,
                 "facts": new_facts})
        win_c, win_t = candidates[wmark_c:], processed_ids[wmark_t:]
        wmark_c, wmark_t = len(candidates), len(processed_ids)
        if not (a.dry_run or a.extract_only):
            s_ok, s_void = score_batch(win_c)
            unscored += s_void
            # MARK PER TURN, NOT PER WINDOW (audit 2026-11-07): s_ok is a COUNT, so one scored
            # candidate in a 32-candidate window retired all 26 turns - the 31 facts whose cold
            # arm never saw the light of day were gone from op=turns for good. A turn stays pending
            # when ANY of its candidates came back UNSCORED: the blind arm gets a second chance,
            # the seen ones do not pay twice (the store's dedup makes a re-read free).
            blind = {c["turn_id"] for c in win_c if c.get("cls") == "UNSCORED"}
            markable = [t for t in win_t if t not in blind]
            if markable:
                mark_ids(markable)
                marked_total += len(markable)
                note_mark = f"marked {len(markable)}"
            elif win_t:
                note_mark = ('LEFT PENDING - all ' + str(len(win_c)) + ' candidates '
                             'UNSCORED (blind-gate law: an unscored window eats no turns)')
            else:
                note_mark = ""
            # The graph pass is NOTED per window (2026-11-15, strata.graphify): op=graph/action=note
            # appends the window's new row ids to <store>/strata-graphify/pending.json, which is a
            # JSON write, not an LLM call, so a drain never waits on the graph. The pass itself runs
            # on the page's Build button, on the CLI, or on --graphify below.
            if not a.no_graph:
                new_ids = [c["mem_id"] for c in win_c if c.get("mem_id")]
                if new_ids:
                    st, r = http(url + "/memory", {"op": "graph", "action": "note",
                                                   "ids": new_ids}, timeout=30)
                    if st != 200:
                        rec({"kind": "graph_note", "http": st, "err": str(r)[:120]})
                # PROPOSE MODE (item 30): a proposal has no memory id until promotion,
                # and proposal ids are a DIFFERENT id space - noting them as graph
                # pending ids would graph whichever memory rows share those numbers.
                # The note is keyed on the proposal in the sweep log instead, and the
                # graph pass below counts only real memory ids (and says so).
                prop_ids = [c["proposal_id"] for c in win_c if c.get("proposal_id")]
                if prop_ids and not new_ids:
                    rec({"kind": "graph_note_deferred", "proposal_ids": prop_ids,
                         "reason": "propose mode: no memory row until promotion; "
                                   "graph note keyed on proposal, pass deferred"})
            print(f"window {batch + 1}: +{len(win_t)} turns, {len(win_c)} candidates, "
                  f"{s_ok} scored, {s_void} unscored; {note_mark}"
                  + (f"; {len(win_t) - len(markable)} left blind" if markable and win_t else ""),
                  flush=True)
        batch += 1
        if a.dry_run or (a.batches and batch >= a.batches) or (a.limit and drained >= a.limit):
            break
    if a.dry_run:
        print(f"dry run: {drained} extract asks queued ({len(candidates)} candidates shown "
              f"are placeholders - no engine touched)")
        return 0
    print(f"extracted: {drained} turns drained, {len(candidates)} unique candidates, "
          f"{fails} transport fails", flush=True)
    if a.extract_only:
        for c in candidates:
            print(f"  [{c['turn_id']}] {c['fact'][:100]}")
        return 0

    stats_after = http(url + "/memory", timeout=15)[1].get("stats") or {}
    pend_after = stats_after.get("turns_pending")
    # THE GRAPH PASS (2026-11-15, strata.graphify): the harvest notes fact ids per window
    # (op=graph/action=note, a JSON write); this is where the LLM work happens, once per drain,
    # over the ids noted since the last pass. Threshold-gated so a 60-candidate drain costs a
    # handful of passes, not one per fact. The store dir comes from the server's own stats
    # (`dir`), never from a flag, so a venue box graphs its own store and prod graphs prod.
    if a.graphify:
        store_dir = stats_after.get("dir")
        # proposals from this run, for an honest report (item 30): they are keyed in
        # the proposals table, not memories, so they cannot be graphed until promoted.
        _prop_ids = [c["proposal_id"] for c in candidates if c.get("proposal_id")]
        _prop_note = (f" ({len(_prop_ids)} proposal(s) this run are not memory rows yet - "
                      f"graph note keyed on proposal, graphed after promotion)" if _prop_ids else "")
        if not store_dir:
            print(f"graph: stats carried no store dir - no pass{_prop_note}", flush=True)
        else:
            from strata.graphify import StrataGraphify
            g = StrataGraphify(store_dir)
            ids = g.pending_ids()
            if len(ids) < max(1, a.graphify_threshold):
                print(f"graph: {len(ids)} pending memory id(s), under the {a.graphify_threshold}-fact "
                      f"threshold - no pass{_prop_note}", flush=True)
            else:
                res = g.build(ids=ids, full=False, on_progress=lambda d, t, n: print(
                    f"  graph chunk {d}/{t} ({n} files extracted)", flush=True))
                print(f"graph pass: {res.get('nodes')} nodes, {res.get('edges')} edges, "
                      f"{res.get('communities')} communities over {res.get('facts')} facts "
                      f"in {res.get('seconds')}s ({res.get('mode')}, "
                      f"{res.get('tokens_out')} tok out){_prop_note}", flush=True)
                g.clear_pending(ids)     # retire what this pass read; mid-drain notes survive
    # THE PAGE PASS (2026-11-24, item 6): a standing answer is only standing if something rewrites
    # it. Each page carries the QUESTION and the SOURCE ROWS it was written from, so the pass
    # re-asks the question against the store and spends a generation ONLY on the pages whose rows
    # moved — the check is a list compare, not a model call. Pages are the sweep's cheapest rung:
    # one ask per page that changed, and a page that did not change costs a search.
    if a.pages:
        import os as _os
        from serve.memory import MemoryService as _MS, store_dbname as _sdb
        # THE STORE'S OWN SOCKET (the law this box taught on 2026-11-24): every embedded cluster
        # listens on 5432, so an in-process service names its store by (socket, database).
        _uri = (f"postgresql://postgres@/{_sdb(store_dir)}?host="
                f"{_os.path.join(store_dir, 'pgdata')}&port=5432")
        psvc = _MS(store_dir, pg_uri=_uri)
        idx = psvc.page()
        rewrote = skipped = 0
        for p in idx["pages"][:int(a.pages)]:
            one = psvc.page(name=p["name"])["page"]
            if not one:
                continue
            hits = psvc.search(one["question"] or p["name"], limit=8)
            ids = [int(h["id"]) for h in hits]
            if not ids:
                skipped += 1
                continue
            if ids == [int(s) for s in (one.get("source") or [])]:
                skipped += 1                       # the rows did not move: the answer is standing
                continue
            body = PAGE_PROMPT.format(question=one["question"] or p["name"],
                                      current=(one.get("answer") or "")[:1500],
                                      rows="\n".join(f"- {(h.get('text') or '')[:300]}"
                                                     for h in hits[:8]))
            ans, _pt, ok = ask(body, 900, kind="page")
            if not ok or not (ans or "").strip():
                skipped += 1
                continue
            r = psvc.page(name=p["name"], answer=scrub(ans.strip()),
                          question=one.get("question") or "", scope=one.get("scope") or "default",
                          source=ids)
            rewrote += 1
            print(f"page {p['name']}: rev {r['page']['rev']} "
                  f"{'rewritten' if r.get('changed') else 'same words, new rev'}", flush=True)
        psvc.close()
        print(f"pages: {idx['count']} named, {rewrote} rewritten, {skipped} standing", flush=True)
    lines = [f"curate verdict tag={a.tag} channel=off/temp0.8 muted passes={a.passes} "
             f"stored={'off' if a.no_store else 'on'}",
             f"  drained={drained} extract_fails={fails} candidates={len(candidates)} "
             + " ".join(f"{k}={v}" for k, v in stored.items()) + f" UNSCORED={unscored}",
             f"  marked_processed={marked_total} "
             f"db_pending_after={pend_after}"]
    txt = "\n".join(lines)
    print("\n" + scrub(txt))
    (state / f"curate_{a.tag}.review.txt").write_text(scrub("\n".join(review) + "\n\n" + txt + "\n"),
                                                      encoding="utf-8")
    js.close()
    # a tick that could not read the queue says so with its exit code (systemd marks the unit
    # failed; the timer still fires on the next half hour)
    return 1 if (turn_fetch_failed and not drained) else 0


if __name__ == "__main__":
    sys.exit(main())
