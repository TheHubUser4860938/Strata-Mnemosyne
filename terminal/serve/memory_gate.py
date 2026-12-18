"""memory_gate - the write-policy gate for facts the MODEL proposes (memory_remember).

Pure functions only: no store, no engine, no I/O. The same law serves the model's explicit
write tool (serve.memory.tool_remember) and the curation sweep (tools/curate_loop.py imports
is_work_state from here, so the two cannot drift).

Ported idea provenance: EverOS's durable-fact / do-not-record / evidence-backed write
policy, https://github.com/EverMind-AI/EverOS (Apache-2.0; local reference @ 6ddd190,
v1.8.0). This file is a Strata-native reimplementation of the policy, not a code copy.
"""
from __future__ import annotations

import hashlib
import re

# The only shelves the model's memory_remember tool may write. Everything else (DOC, MEM,
# TECH, OPS, ...) is written by the store's own tools (curation sweep, document index, human
# op=remember) - a model cannot self-certify a technical or document row through this door.
REMEMBER_CLASSES = ("USR", "USR/PREF", "DEC", "POL", "SKILL", "CASE")
REMEMBER_MAX_CHARS = 1000

# WORK-STATE FILTER (moved from tools/curate_loop.py 2026-12-16, one truth): row counters,
# commit snapshots, session-local narration and in-progress plans are true when journaled and
# lies within the hour. Mechanical, no engine, deliberately narrow: DECISIONS ("decided", "the
# user instructed") and dated past events stay facts; only present-continuous state and
# self-referential bookkeeping are refused. Every string in tools/test_curate_workstate.py is
# a real shape from the census and must keep passing.
# THE TWO ARMS ARE NOT ONE LAW: the counter arm reports a TALLY ("the store currently contains
# 2,655 active rows" - true when journaled, a lie by the evening); the narration arm reports a
# PRESENT-CONTINUOUS state. A tally that names the CONSTANT it bounds is a rule, not a tally:
# "the store's row ceiling is 4,000 characters" outlives the day. So the counter arm yields to
# a date (a dated census is a fact) or to a constant word; the narration arm stands.
_WS_CONST = re.compile(r"\b(ceiling|limit|cap\b|caps\b|budget|per tick|per pass|per boot|threshold|default)\b", re.I)
_WS_DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b")
# decision-2 tuning (2026-12-16, clean labeled subset /tank/Memory-Tests/gate-labels):
# the bare "store <n>" counter arm matched branch names ("memory-core on 2026-10-31") and
# dated decisions, so it is gone - the tally arm is digits+tally-noun only, still yielding
# to a constant word or a date. Measured on the subset: FP 3.9% -> 2.2% from these arms alone.
_WS_COUNTER = re.compile(
    r"\b\d{2,4}\b[^.]{0,25}\b(rows|active|vectors|pending|turns)\b", re.I)
# Narration core (2026-12-16 tuning): a bare "commit <hash>" citation in a dated decision
# ("DEC 2026-12-10: ... (commit 84b80597) compiles") is a durable record, not narration -
# only a push/merge verb near the hash counts. "going to" needs a task verb after it (the
# idiomatic "going to be X" in durable prose matched freely). The bare "re-record" arm is
# gone: "the venue re-record" is a standing gate name in durable decisions.
_TASK_VERB = r"(?:implement|build|fix|add|write|refactor|test|ship|migrate|change|run|check|verify)"
_WS_NARRATE = re.compile(
    r"(?:pushed|push|merging|merged|landing)\b[^.]{0,30}\bcommit [0-9a-f]{7,8}\b"
    r"|remote head|pushed as commit|head at commit"
    r"|during this session|current conversation|at the moment|right now"
    r"|\b(plans|planning|going)\s+to\s+" + _TASK_VERB + r"\b"
    r"|\bwill\s+(be\s+)?(build|implement|ship)\w*\b"
    r"|\barm\s+[abc]\s+(test|run|result|configuration)\b|\bqueued behind\b", re.I)
# PRESENT-CONTINUOUS, split out (2026-12-16 tuning): "the user is developing <project>" is
# durable project knowledge, while "the assistant is building <session work>" is narration.
# is_work_state applies the user-subject exemption below; WORK_STATE keeps the union view.
_WS_CONTINUOUS = re.compile(
    r"\b(is|are|was|were)\s+(building|coding|developing|working on|planning|scheduled|preparing)\b", re.I)
_USER_SUBJECT = re.compile(r"\b(user|eugene|owner|dustin)\b[^.]{0,24}$", re.I)
WORK_STATE = re.compile(_WS_COUNTER.pattern + "|" + _WS_NARRATE.pattern + "|"
                        + _WS_CONTINUOUS.pattern, re.I)   # the one-name view

# The tool-side task/session list (memory_remember only; the existing curate_loop is_work_state
# callers keep the exact older behaviour). Mirrors the shapes the owner named when the 2026-12-16
# purge removed 5,040 task-progress rows: session-state, plan/TODO/progress, "the user requested
# X" task asks, and today/this-run narration. Conservative on purpose - a standing rule
# ("the user requires...", "prefers...", a dated decision) must pass.
_TASK_ONLY = re.compile(
    r"\b(this|the current|current|our)\s+(session|task|ticket|batch|sweep)\b"
    r"|\b(session state|task[- ]progress|task[- ]state|work in progress|wip|in progress|todo|to-do|to do list)\b"
    r"|\bnext steps?\b|\bremaining (work|items|tasks)\b|\bleft to do\b"
    r"|\bthe user (asked|requested) (me|us|the assistant) to\b|\bthe user requested to\b"
    r"|\btoday (we|i|the assistant)\b"
    r"|\b(we|i)\s+(just\s+)?(ran|tested|fixed|patched|shipped|verified|checked|rebuilt|restarted)\b"
    r"|\b(just|currently|now)\s+(running|testing|building|working on|debugging|fixing|checking)\b"
    r"|\b(plan|plans|planning)\s+to\s+(implement|build|fix|add|write|refactor|test|ship|migrate|change)\b"
    r"|\b(about to|going to|will)\s+(implement|build|fix|add|write|refactor|test|ship|migrate)\b"
    # sentence-initial only (2026-12-16 tuning): a test-result clause inside a durable
    # sentence ("...drifts every release; tests green, red across the matrix") is not
    # narration - "The tests pass on the new branch" still flags.
    r"|(?:^|[.!?]\s+)(?:the\s+)?(tests?|suite)\b[^.]{0,30}\b(pass(?:es|ed)?|fail(?:s|ed)?|green|red|ran|running|complete)\b"
    r"|\b\d+\s*(?:/|of)\s*\d+\b[^.]{0,20}\b(pass|passed|complete|done)\b"
    # adjacency-tightened (2026-12-16 tuning): the old 20-char gap matched stack
    # terminology ("push/peek/pop/branch") in durable technical prose.
    r"|\b(push(?:ed)?|commit(?:ted)?|merged?)\s+(?:to\s+)?(main|master|branch|origin)\b",
    re.I)

# Broad user-request verbs (2026-12-16 tuning, decision 2C): "the user requested/tasked/
# instructed/ordered X" is usually a one-off task ask - the clean subset showed 9 such
# misses against 4 durable hits, and the durable ones carry standing markers ("for all
# future runs", "format for...", "specification for..."), which exempt below.
_BROAD_USER_REQUEST = re.compile(
    r"\bthe user (requested|tasked|instructed|ordered|asked)\b[^.]{0,90}", re.I)
_STANDING_MARKERS = re.compile(
    r"\b(for all future|standing|always|permanent|format for|specification for|in future)\b", re.I)


def is_work_state(fact: str) -> bool:
    """The filter as the sweep applies it: a narration is always work-state; a tally is, UNLESS the
    sentence names the constant it bounds ('row ceiling is 4,000 characters', '2 windows of 60
    turns per tick') or carries a date - a dated census is a fact by the store's own doctrine.
    Present-continuous narration carries the user-subject exemption (2026-12-16 tuning):
    "the user is developing <project>" is durable project knowledge; the assistant/session
    subjects it names are the narration cases the arm exists for."""
    f = fact or ""
    if _WS_NARRATE.search(f):
        return True
    m = _WS_CONTINUOUS.search(f)
    if m and not _USER_SUBJECT.search(f[:m.start()]):
        return True
    return bool(_WS_COUNTER.search(f)) and not (_WS_CONST.search(f) or _WS_DATE.search(f))


def is_task_state(fact: str) -> bool:
    """True when a sentence is task/session state - the wider tool-side reject list around the
    sweep's work-state filter. The journal keeps the conversation; this is not a durable fact."""
    f = fact or ""
    if is_work_state(f) or _TASK_ONLY.search(f):
        return True
    m = _BROAD_USER_REQUEST.search(f)
    return bool(m and not _STANDING_MARKERS.search(m.group(0)))


# SENSITIVE SUBJECTS (the owner's list, 2026-12-16): family, religion, politics, health,
# finance. A derived/attributed claim about any of these must never become a stated fact, and
# even the model's explicit write needs `quote` copied verbatim from the user's own message.
_SENSITIVE_KINDS = (
    ("politics", re.compile(
        r"\b(politic\w*|election\w*|electoral|vote[sd]?|voting|ballot|democrat\w*|republican\w*"
        r"|liberal\w*|conservative\w*|leftist|right[- ]wing|immigration|abortion|gun control"
        r"|partisan|ideolog\w*)\b", re.I)),
    ("religion", re.compile(
        r"\b(religio\w*|faith|church|mosque|synagogue|temple|catholic\w*|christian\w*|jewish"
        r"|judaism|muslim|islam\w*|hindu\w*|buddhis\w*|atheis\w*|agnostic|bible|quran|torah"
        r"|gospel|diocese|parish)\b", re.I)),
    ("health", re.compile(
        r"\b(health\w*|medical|diagnos\w*|medication\w*|prescription\w*|therapy|therapist"
        r"|symptom\w*|illness\w*|disease\w*|cancer|depression|anxiety|disorder|surgery"
        r"|hospitali[sz]\w*|doctor\w*|meds)\b", re.I)),
    ("finance", re.compile(
        r"\b(salary|income|net worth|bank account|credit card|debt\w*|loan\w*|mortgage\w*"
        r"|invest\w*|retirement|401k|ira|tax return|taxes|brokerage|savings|paycheck|payslip"
        r"|financ\w*)\b", re.I)),
    ("family", re.compile(
        r"\b(family|wife|husband|spouse|partner|son|daughter|mother|father|mom|dad|brother"
        r"|sister|sibling\w*|child|children|married|divorce\w*|parent\w*|in[- ]laws?"
        r"|aunt|uncle|cousin|niece|nephew)\b", re.I)),
)


def sensitive_kind(text: str, klass: str = "") -> str:
    """The sensitive family this write belongs to ('politics', 'religion', 'health', 'finance',
    'family'), or '' when it is outside the list. Class shelf first, then text keywords."""
    k = str(klass or "").strip().upper()
    head = k.split("/", 1)[0]
    if head == "POL":
        return "politics"
    if head == "REL":
        return "religion"
    t = text or ""
    for kind, pat in _SENSITIVE_KINDS:
        if pat.search(t):
            return kind
    return ""


def reject_reason(text: str, klass: str = "") -> str:
    """Why a model-proposed write is refused before the store call; '' means it passes.
    Task/session state is the only mechanical refusal here - sensitive material is not refused,
    it is held to the user-stated + verbatim-quote standard in tool_remember."""
    if is_task_state(text):
        return ("task/session state is not a durable fact - the journal keeps the conversation "
                "and the sweep proposes from it; store only standing preferences, rules, dated "
                "decisions, or reusable procedures")
    return ""


def _norm_span(s: str) -> str:
    """Same identity norm_text uses (casefold, punctuation to spaces, collapse whitespace),
    copied so this module stays free of serve.memory (which imports this one)."""
    return " ".join("".join(c if c.isalnum() or c.isspace() else " " for c in str(s).casefold()).split())


def quote_in(quote: str, user_text: str) -> bool:
    """True when `quote` is a contiguous span of what the user wrote (after case/punctuation
    normalization). A paraphrase is not a quote; a short stub ("yes") is not grounding."""
    q = _norm_span(quote)
    return len(q) >= 8 and q in _norm_span(user_text)


# ATTRIBUTION GROUNDING (the journal's write-gate finding, 2026-12-16: the model invented the
# user name "Dustin" in a stated write recalled from the store). A user-stated fact may carry a
# name only when the user actually said it in this conversation. Capitalised tokens are name
# candidates; sentence-initial common words, template verbs and role nouns are not. Grounding is
# a casefolded substring check - "Dustin" grounds when the user wrote "dustin" in any turn - and
# a possessive/hyphenated token grounds on its base word. An empty user_text means there is
# nothing to ground against (the store itself may be the source) and yields nothing.
_NAME_STOP = frozenset("""
a an and are as at be because before being between but by can cannot could did do does
done during either for from had has have having her here him his how however if in into is
it its might may more most must neither no nor not of on only or our ours out over perhaps
probably she should since so some still such than that the their them then there therefore
these they this those thus to until up us use used using very was we were what when where
whether which while who whom why will with would yet your yours
decided noted stated confirmed reported mentioned described prefers prefer likes want wants
needs need works work lives live uses named called known born
today yesterday tomorrow
user users assistant agent model store system server conversation session fact
rule law preference decision project file repo branch commit test tests suite code
""".split())


def ungrounded_names(text: str, user_text: str) -> list:
    """Capitalised tokens in a user-stated fact the user never wrote in this conversation
    (casefolded substring, possessive/hyphenated tokens checked on their base word)."""
    said = str(user_text or "")
    if not said.strip():
        return []
    said_fold = said.casefold()
    out, seen = [], set()
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9'’-]*", text or ""):
        if len(tok) < 3 or tok.casefold() in _NAME_STOP or not tok[0].isupper():
            continue
        base = re.split(r"['’-]", tok)[0]
        if tok.casefold() in said_fold or (len(base) >= 3 and base.casefold() in said_fold):
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def fingerprint(text: str) -> str:
    """The do-not-record identity of a fact: sha256 of the normalized text (same identity
    norm_text uses), so a rephrase differing only in case/punctuation hits the same veto."""
    return hashlib.sha256(_norm_span(text).encode("utf-8")).hexdigest()
