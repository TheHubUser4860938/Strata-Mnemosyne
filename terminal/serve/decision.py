"""DecisionService: Strata's wrapper over the vendored arc-decide ONNX client.

Lazy load, CPU-only, never fails a chat turn: every feature method returns
None when the model is disabled, missing, or errors.
"""
from __future__ import annotations

import inspect
import json
import time
from pathlib import Path

from serve import cpu_coordinator as _coord
from strata_control.helper_config import INJECTION_THRESHOLD_DEFAULT, decision_auto

VENDORED_QUESTIONS = Path(__file__).resolve().parent / "questions.json"
MODEL_ID = "Arc53/arc-decide-0.4b-v0.3"

__all__ = ["DecisionService", "StateTooLarge", "INJECTION_THRESHOLD_DEFAULT",
           "MISTRAL_NANO_SAMPLING", "chunk_passage", "map_effort", "mistral_sampling",
           "resolve_query", "needs_retry", "preflight_blocks", "compaction_decision",
           "is_untrusted_tool_output", "per_session_cap", "ABSTAIN_MARKER"]

# Phase 1.3 abstention marker: injected (late envelope only) when every reranked
# candidate falls below recall_min_relevant, so the model is told the store was
# searched and answered nothing instead of being handed noisy top-K chunks.
ABSTAIN_MARKER = "[Memory search: no relevant stored entries found]"

# Mistral 5 Nano route defaults (arc-controller Phase 2.1): explicit on every call;
# omitting reasoning_effort makes Nano default to "high" on every turn.
MISTRAL_NANO_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
MISTRAL_EFFORTS = ("low", "high", "max")


def mistral_sampling(effort=None):
    """The Mistral 5 Nano sampling dict with reasoning_effort ALWAYS explicit."""
    return {**MISTRAL_NANO_SAMPLING,
            "reasoning_effort": effort if effort in MISTRAL_EFFORTS else "high"}


def map_effort(*, reasoning=None, complexity=None, needs_math=None, needs_code=None):
    """arc-decide scores -> Mistral 5 Nano reasoning_effort (low/high/max), Phase 2.2.

    Pure and total: missing scores read as absent (a dead instrument must not
    escalate every turn to max). `reasoning` is the reasoning_effort score's
    expected level (0 none .. 3 high); `complexity` likewise (0..2).
    """
    if (needs_math or 0) >= 0.5 or (complexity or 0) >= 1.8 or (reasoning or 0) >= 2.5:
        return "max"
    if (needs_code or 0) >= 0.5 or (complexity or 0) >= 0.9 or (reasoning or 0) >= 1.5:
        return "high"
    return "low"


def chunk_passage(text, window_chars=1100, overlap_chars=200):
    """Overlapping ~250-350-token windows (~1100 chars at ~4 chars/token), Phase 1.3.

    The foreground cap shortens `passage` from the head, so a needle in the tail
    of a long episode never reaches the relevant head in one call. Windowing +
    max-pooling per candidate is the fix the spec mandates. Word-boundary cuts.
    """
    text = str(text or "")
    if len(text) <= window_chars:
        return [text] if text else []
    step = max(1, window_chars - overlap_chars)
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + window_chars)
        if end < len(text):
            cut = text.rfind(" ", start, end)
            if cut > start:
                end = cut
        out.append(text[start:end])
        if end >= len(text):
            break
        start = max(start + 1, end - overlap_chars)
    return out


def resolve_query(message, prior_turns, standalone):
    """Pre-retrieval query contextualization (Phase 1.2), pure.

    standalone >= 0.5 (or unknown): the message alone is the query - the old
    bytes. Below 0.5 the recent prior turns (last 4) ride with it, so "what
    about the second one?" embeds with its referent instead of alone.
    """
    message = str(message or "")
    if standalone is None or standalone >= 0.5:
        return message
    ctx = [str(t) for t in (prior_turns or []) if str(t).strip()][-4:]
    if not ctx:
        return message
    return "\n".join(ctx + [message])


def needs_retry(answers, *, has_tools=False, has_memories=False):
    """Post-draft self-check verdict (Phase 3.1), pure. One retry max is the caller's law."""
    def num(k):
        v = (answers or {}).get(k)
        return float(v) if isinstance(v, (int, float)) else None
    if (num("placeholders") or 0) >= 0.5:
        return True
    if has_tools and (num("missed_tool") or 0) >= 0.6:
        return True
    if has_memories and (num("sources_lack") or 0) >= 0.7:
        return True
    outcome = str((answers or {}).get("answer_outcome") or "").lower()
    return outcome in ("could not", "in progress", "partly done", "partly_done")


def preflight_blocks(answers, *, risk_threshold=2.0):
    """Tool pre-flight verdict (Phase 3.2), pure: True = block / require confirmation.

    action_risk is the canonical 4-level score's expected level (0..3).
    policy:<i> nouls read True when the call does what the rule forbids
    (questions.json `policy` criteria), so >= 0.5 on any policy blocks.
    """
    def num(k):
        v = (answers or {}).get(k)
        return float(v) if isinstance(v, (int, float)) else None
    if (num("induced_by_untrusted") or 0) >= 0.6:
        return True
    if (num("action_risk") or 0) > float(risk_threshold):
        return True
    return any(isinstance(v, (int, float)) and v >= 0.5
               for k, v in (answers or {}).items() if str(k).startswith("policy"))


def compaction_decision(answers):
    """One span's compaction verdict (Phase 4.2), pure: (evict, enqueue)."""
    def num(k):
        v = (answers or {}).get(k)
        return float(v) if isinstance(v, (int, float)) else None
    evict = (num("result_used") or 1.0) < 0.5
    enqueue = (num("memory_worthy") or 0.0) >= 0.5
    return evict, enqueue


def is_untrusted_tool_output(message):
    """Selective injection scanning (Phase 3.2), pure: web/external/OCR outputs only.

    Clean local stdout (a compiler, a test run) must not wear injection
    boilerplate - measured false-positive refusals on normal engineering work.
    """
    if not isinstance(message, dict) or message.get("role") != "tool":
        return False
    name = str(message.get("name") or message.get("tool_name") or "").lower()
    marks = ("fetch", "web", "browser", "http", "search", "ocr", "image", "url",
             "browse", "scrape")
    if any(m in name for m in marks):
        return True
    content = message.get("content")
    text = content if isinstance(content, str) else str(content or "")
    return text.lstrip().lower().startswith(("http://", "https://"))


def per_session_cap(hits, cap, session_key=None):
    """Per-session diversity (Phase 1.4), pure: overflow demotes to the tail, never drops.

    session_key(hit) -> hashable session id or None. Hits beyond `cap` from one
    session move behind every in-cap hit, so one noisy session cannot starve
    the others out of the shown block. cap <= 0 or no key anywhere: unchanged.
    """
    if not cap or cap <= 0:
        return list(hits)
    keyfn = session_key or (lambda h: (h.get("session_id")
                                       or ((h.get("provenance") or {}).get("session_id"))
                                       or ((h.get("provenance") or {}).get("session"))))
    seen, front, tail = {}, [], []
    for h in hits:
        k = keyfn(h)
        if k is None:
            front.append(h)
            continue
        seen[k] = seen.get(k, 0) + 1
        (front if seen[k] <= cap else tail).append(h)
    return front + tail


class StateTooLarge(Exception):
    """The state exceeds the foreground token cap (distinct from disabled/down).

    ``ask``/``ask_timed`` raise it; feature methods catch it and return None.
    The HTTP layer can map it to 413.
    """

    def __init__(self, tokens: int, cap: int):
        self.tokens = tokens
        self.cap = cap
        super().__init__(f"state is {tokens} tokens, over the {cap}-token cap")


def _system_ram_bytes():
    try:
        from strata_control.cgroup_memory import ram_bytes

        total, available = ram_bytes()
        return total if total is not None else available
    except Exception:  # noqa: BLE001 - unknown RAM: decision_auto skips the RAM check
        return None


def _call_decide(decider, state, questions, foreground: bool):
    """Pass foreground as an argument (never mutate the shared decider).

    Deciders whose decide() predates the foreground parameter (test fakes,
    the reference client) are called the old way.
    """
    try:
        params = inspect.signature(decider.decide).parameters
    except (TypeError, ValueError):
        params = {}
    if "foreground" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD
                                     for p in params.values()):
        return decider.decide(state, questions, foreground=foreground)
    return decider.decide(state, questions)


def _noul_of(ans, k):
    v = (ans or {}).get(k) or {}
    v = v.get("noul") if isinstance(v, dict) else None
    return float(v) if isinstance(v, (int, float)) else None


def _score_of(ans, k):
    v = (ans or {}).get(k) or {}
    v = v.get("score") if isinstance(v, dict) else None
    return float(v) if isinstance(v, (int, float)) else None


def _is_on(v) -> bool:
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("1", "on", "true", "yes", "auto")
    return bool(v)


class DecisionService:
    def __init__(self, cfg: dict | None = None, *, data_dir=None, decider_factory=None):
        self.cfg = dict(cfg or {})
        self.enabled_cfg = self.cfg.get("enabled", False)
        # absent block / enabled absent at load: stays off (helper_config only
        # resolves "auto" for a present block); explicit true loads lazily.
        self._decider = None
        self._factory = decider_factory
        self.error: str | None = None
        self._load_tried = False
        self.model_id = str(self.cfg.get("model_id") or MODEL_ID)
        self.dir = self.cfg.get("dir") or (str(Path(data_dir) / "decisions" / "arc-decide-0.4b-v0.3")
                                           if data_dir else "")
        self.max_foreground_tokens = int(self.cfg.get("max_foreground_tokens") or 512)
        _inj = self.cfg.get("injection_threshold")
        self.injection_threshold = float(_inj) if _inj is not None else INJECTION_THRESHOLD_DEFAULT
        # Measured 2026-12-17 on LongMemEval oracle questions vs trivial turns:
        # trivial <= 0.20, oracle only 2% below 0.3 but 29% below 0.5 - the plan's
        # 0.5 cut would skip recall on ~29% of real memory questions.
        _prt = self.cfg.get("pre_recall_threshold")
        self.pre_recall_threshold = float(_prt) if _prt is not None else 0.3
        _bg_idle = self.cfg.get("background_idle_only", True)
        self.background_idle_only = True if _bg_idle is None else _is_on(_bg_idle)
        self.low_memory = bool(self.cfg.get("low_memory", True))
        # 0/absent = auto (half the machine budget, measured peak - cpu_coordinator)
        self.threads = _coord.clamp_threads(self.cfg.get("intra_op_num_threads"))
        self.questions = self._load_questions()

    # -- availability -----------------------------------------------------
    def _onnx_dir(self) -> Path:
        rel = str(self.cfg.get("onnx_file") or "onnx/model.onnx")
        p = Path(rel)
        return p.parent if p.is_absolute() else Path(self.dir) / p.parent

    def weights_ok(self) -> bool:
        d = self._onnx_dir()
        return (d / "model.onnx").exists() and (d / "model.onnx.data").exists()

    def enabled(self) -> bool:
        if self.enabled_cfg is False:
            return False
        if isinstance(self.enabled_cfg, str) and self.enabled_cfg.strip().lower() == "auto":
            return decision_auto(self.weights_ok(), ram_bytes=_system_ram_bytes())
        return _is_on(self.enabled_cfg) and self.weights_ok()

    def available(self) -> bool:
        return self.enabled() and self._ensure() is not None

    def _ensure(self):
        if self._decider is not None:
            return self._decider
        if self._load_tried or not self.enabled():
            return None
        self._load_tried = True
        try:
            if self._factory is not None:
                self._decider = self._factory(str(self._onnx_dir()), threads=self.threads,
                                              low_memory=self.low_memory)
            else:
                from serve.arc_decide_onnx import Decider
                self._decider = Decider(str(self._onnx_dir()), threads=self.threads,
                                        low_memory=self.low_memory, foreground=True)
            self.error = None
        except Exception as e:  # noqa: BLE001 - by law: degrade, never crash boot
            self.error = f"{type(e).__name__}: {str(e)[:200]}"
            self._decider = None
        return self._decider

    def status(self) -> dict:
        on = self.enabled()
        return {"enabled": bool(on), "loaded": self._decider is not None,
                "model": self.model_id, "threads": self.threads,
                "error": self.error, "dir": str(self.dir),
                "injection_threshold": self.injection_threshold,
                "config": {k: self.cfg.get(k) for k in
                           ("ome_noise_filter", "claim_grounding", "dedup_prefilter",
                            "pre_recall_gate", "background_idle_only",
                            "pre_turn_batch_enabled", "standalone_expansion_enabled",
                            "temporal_order_enabled",
                            "recall_rerank_enabled", "recall_min_relevant",
                            "recall_candidate_k", "dedup_contradiction_sim",
                            "effort_routing_enabled", "draft_verify_enabled",
                            "tool_preflight_enabled", "dynamic_tool_loading_enabled",
                            "shelf_route_decision_enabled", "satisfaction_loop_enabled")}}

    def banner(self) -> str:
        if not self.enabled():
            return "off"
        if self.error:
            return f"FAILED - {self.error}"
        return f"on: {self.model_id} (CPU {self.threads} threads)"

    def _load_questions(self) -> dict:
        for cand in (Path(self.dir) / str(self.cfg.get("questions_file") or "questions.json")
                     if self.dir else None, VENDORED_QUESTIONS):
            try:
                if cand is not None and Path(cand).exists():
                    return json.loads(Path(cand).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
        return {}

    # -- core ask ---------------------------------------------------------
    def _state_tokens(self, state) -> int:
        d = self._ensure()
        if d is not None:
            try:
                return len(d.tokenizer.encode(json.dumps(state, default=str) if not isinstance(state, str) else state))
            except Exception:  # noqa: BLE001
                pass
        return len(str(state)) // 4

    def ask(self, state, questions: dict, *, foreground: bool = True,
            max_tokens: int | None = None) -> dict | None:
        """Answers for canonical questions, or None (disabled/missing/error).

        Raises StateTooLarge when the state exceeds the token cap, so a
        refusal is distinguishable from the model being down (HTTP 413).
        """
        if not questions:
            return {}
        # 5-level score heads return 400 on this checkpoint (score:5 has no
        # tokens) and must never be called - the service refuses them here too,
        # so no caller can fire one by accident (server maps it to 400 first).
        for _n, _q in questions.items():
            if isinstance(_q, dict) and _q.get("type") == "score" and \
                    isinstance(_q.get("criteria"), list) and len(_q["criteria"]) == 5:
                raise ValueError(f"5-level score question {_n!r} cannot be read by this "
                                 "checkpoint (score:5 head has no tokens); use 3 or 4 levels")
        if self.enabled_cfg is False or not self.enabled():
            return None
        cap = self.max_foreground_tokens if foreground else None
        if max_tokens is not None:
            cap = max_tokens
        if cap is not None:
            tokens = self._state_tokens(state)
            if tokens > cap:
                raise StateTooLarge(tokens, cap)
        d = self._ensure()
        if d is None:
            return None
        # background_idle_only=False: background work may take the slot at
        # once instead of waiting for the idle cooldown in the coordinator.
        slot_foreground = foreground or not self.background_idle_only
        try:
            result = _call_decide(d, state, questions, slot_foreground)
            self.error = None
            return result
        except StateTooLarge:
            raise
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {str(e)[:160]}"
            return None

    # -- typed helpers ------------------------------------------------------
    def _one(self, name, state, question=None):
        try:
            ans = self.ask(state, {name: question or self.questions.get(name) or {"type": "noul"}})
        except (StateTooLarge, ValueError):
            return None
        return None if ans is None else ans.get(name)

    def noul(self, name, state):
        a = self._one(name, state)
        v = (a or {}).get("noul")
        return float(v) if isinstance(v, (int, float)) else None

    def choice(self, name, state):
        return self._one(name, state)

    def score(self, name, state):
        a = self._one(name, state)
        v = (a or {}).get("score")
        return float(v) if isinstance(v, (int, float)) else None

    def fits(self, answer) -> dict:
        return dict((answer or {}).get("fits") or {})

    # -- feature methods (all return None on any failure) -------------------
    def needs_retrieval(self, message: str, context: str = ""):
        if not _is_on(self.cfg.get("pre_recall_gate", True)):
            return None
        # bounded foreground state: the cap is on tokens, so trim the tail context first
        return self.noul("needs_retrieval",
                         {"message": (message or "")[:1500], "context": (context or "")[:1500]})

    def track_for(self, message: str, context: str = ""):
        """'code' when needs_code >= 0.5 else 'text'. Recorded in request ctx;
        embed_code_query routing awaits EG2 code-prefix confirmation (plan Q4)."""
        p = self.noul("needs_code", {"message": (message or "")[:800],
                                     "context": (context or "")[:400]})
        return "code" if (p is not None and p >= 0.5) else "text"

    def memory_worthy(self, text: str):
        if not _is_on(self.cfg.get("ome_noise_filter", True)):
            return None
        return self.noul("memory_worthy", {"text": text})

    def supported(self, source: str, claim: str):
        if not _is_on(self.cfg.get("claim_grounding", True)):
            return None
        return self.noul("supported", {"source": source, "claim": claim})

    def injection(self, text: str):
        return self.noul("injection", {"text": text})

    def loop_hint(self, message: str, context: str = ""):
        """One batched ask (goal_status + tool_succeeded + result_used), Phase 3.2.

        result_used joins the breaker so a valid result that was silently IGNORED
        (and the tool re-called) breaks the loop too, not only failed calls.
        """
        state = {"message": (message or "")[:1000], "context": (context or "")[:1000]}
        try:
            ans = self.ask(state, {
                "goal_status": self.questions.get("goal_status") or {"type": "choice",
                                                    "criteria": {"met": "done", "not_met": "no"}},
                "tool_succeeded": self.questions.get("tool_succeeded") or {"type": "noul"},
                "result_used": self.questions.get("result_used") or {"type": "noul"},
            })
        except (StateTooLarge, ValueError):
            return None
        if ans is None:
            return None
        goal = ans.get("goal_status") or {}
        met = str(goal.get("choice", "")).lower()
        if not met:
            return None
        tool_ok = (ans.get("tool_succeeded") or {}).get("noul")
        used = (ans.get("result_used") or {}).get("noul")
        failed = met in ("not_met", "failed", "blocked", "no") \
            or (tool_ok is not None and tool_ok < 0.5) \
            or (used is not None and used < 0.5 and met in ("partly_met", "partly met", "not_met"))
        if failed:
            return ("This looks like a repeated retry loop. Stop repeating the same "
                    "approach; state what failed, try a different step, or ask the user.")
        return None

    # -- arc-controller: one batched pre-turn decision (Phases 1.2/1.4/2.2) -----
    def _canonical(self, name):
        q = self.questions.get(name)
        if q is None:
            return None
        if q.get("type") == "score" and isinstance(q.get("criteria"), list) \
                and len(q["criteria"]) == 5:
            return None          # never callable on this checkpoint (ask() also refuses)
        return q

    def pre_turn(self, message: str, context: str = "", *, shelves=None,
                 tool_groups=None, tools=None, modes=None):
        """ONE batched decide() over {message, context}: every pre-turn key at once.

        Canonical: needs_retrieval, needs_code, standalone, question_type,
        request_kind, task_type, complexity, reasoning_effort, needs_math,
        long_output, creative, needs_tool, topic. Custom shelf routing rides a
        `route_shelf` choice over the store's own shelves (fits read, never a
        hard filter here); load_group:/load_tool:/branch ride the per-item
        families. Returns the parsed dict, or None when disabled/down/over-cap.
        """
        questions = {}
        for name in ("needs_retrieval", "needs_code", "standalone", "question_type",
                     "request_kind", "task_type", "complexity", "reasoning_effort",
                     "needs_math", "long_output", "creative", "needs_tool", "topic"):
            q = self._canonical(name)
            if q is not None:
                questions[name] = q
        if not questions:
            return None
        # Preference-safe retrieval (Phase 1.4): generic needs_retrieval misses
        # "recommend resources for my editing" - this custom noul asks directly.
        questions["pref_recall"] = {
            "type": "noul",
            "instructions": ("Based on the passage, answer this yes/no question:\n"
                             "Could personal history, stored preferences, or earlier "
                             "decisions in this user's memory improve the answer?"),
            "criteria": {"true": "Yes", "false": "No"}}
        if shelves:
            crit = {str(s): str(s) for s in shelves}
            crit["none of these"] = "No shelf fits this message."
            questions["route_shelf"] = {"type": "choice",
                                        "instructions": "Which knowledge source should be searched for this message?",
                                        "criteria": crit}
        for g in (tool_groups or []):
            questions[f"load_group:{g}"] = {
                "type": "noul",
                "instructions": (f"Could any tool from this group be needed for the latest message?\n\nGroup: {g}")}
        for t in (tools or []):
            questions[f"load_tool:{t}"] = {
                "type": "noul",
                "instructions": (f"Could the assistant need this tool to handle the latest message?\n\nTool: {t}")}
        if modes:
            crit = {str(m): str(m) for m in modes}
            crit["none of these"] = "No mode fits this message."
            questions["branch"] = {"type": "choice",
                                   "instructions": "Which mode fits this message?",
                                   "criteria": crit}
        state = {"message": (message or "")[:800], "context": (context or "")[:600]}
        try:
            ans = self.ask(state, questions)
        except (StateTooLarge, ValueError):
            return None
        if ans is None:
            return None

        def noul(k):
            return _noul_of(ans, k)

        def score(k):
            return _score_of(ans, k)

        def choice(k):
            a = ans.get(k) or {}
            return a.get("choice")

        nr, pref = noul("needs_retrieval"), noul("pref_recall")
        retrieve = None
        if nr is not None or pref is not None:
            retrieve = bool((nr is not None and nr >= self.pre_recall_threshold)
                            or (pref is not None and pref >= 0.5))
        route = ans.get("route_shelf") or {}
        route_fits = dict(route.get("fits") or {})
        route_pick = None
        if route_fits:
            best = max(route_fits, key=lambda k: route_fits[k])
            if best != "none of these" and route_fits[best] >= 0.5:
                route_pick = best
        branch_a = ans.get("branch") or {}
        branch_fits = dict(branch_a.get("fits") or {})
        branch_pick = choice("branch")
        if branch_fits:
            best = max(branch_fits, key=lambda k: branch_fits[k])
            branch_pick = best if (best != "none of these" and branch_fits[best] >= 0.5) else None
        return {
            "raw": ans,
            "needs_retrieval": nr, "pref_recall": pref, "retrieve": retrieve,
            "standalone": noul("standalone"),
            "needs_code": noul("needs_code"),
            "track": "code" if (noul("needs_code") or 0) >= 0.5 else "text",
            "complexity": score("complexity"), "reasoning": score("reasoning_effort"),
            "needs_math": noul("needs_math"), "long_output": noul("long_output"),
            "creative": noul("creative"), "needs_tool": noul("needs_tool"),
            "question_type": choice("question_type"), "request_kind": choice("request_kind"),
            "task_type": choice("task_type"), "topic": choice("topic"),
            "effort": map_effort(reasoning=score("reasoning_effort"), complexity=score("complexity"),
                                 needs_math=noul("needs_math"), needs_code=noul("needs_code")),
            "route": route_pick, "route_fits": route_fits,
            "branch": branch_pick, "branch_fits": branch_fits,
            "tool_groups": {str(g): bool((noul(f"load_group:{g}") or 0) >= 0.5) for g in (tool_groups or [])},
            "tools": {str(t): bool((noul(f"load_tool:{t}") or 0) >= 0.5) for t in (tools or [])},
        }

    def relevant_scores(self, query: str, passage: str):
        """(relevant, grade_norm) for one window - ONE batched ask, two keys."""
        q = {}
        rel = self._canonical("relevant") or {"type": "noul",
                                              "instructions": "Is the passage relevant to the query?"}
        grade = self._canonical("grade")
        q["relevant"] = rel
        if grade is not None:
            q["grade"] = grade
        try:
            ans = self.ask({"query": (query or "")[:800], "passage": passage or ""}, q)
        except (StateTooLarge, ValueError):
            return None
        if ans is None:
            return None
        r = (ans.get("relevant") or {}).get("noul")
        g = (ans.get("grade") or {}).get("score")
        return (float(r) if isinstance(r, (int, float)) else None,
                float(g) / 3.0 if isinstance(g, (int, float)) else None)

    def rerank(self, query: str, candidates):
        """Paragraph-calibrated rerank (Phase 1.3): window + max-pool, relative order only.

        Short 1-line facts are NEVER hard-dropped at a 0.5 relevant cut (they were
        trained from paragraphs); the abstention floor lives with the caller,
        which reads max(relevant) off the returned rows. Returns None when the
        model is unavailable - the caller keeps the fusion order untouched.
        """
        if not self.enabled():
            return None
        out = []
        for cand in candidates or []:
            prov = cand.get("provenance") or {}
            passage = (cand.get("parent_text") or prov.get("parent_text")
                       or cand.get("episode_text") or prov.get("episode_text")
                       or cand.get("text") or "")
            best_rel, best_grade, best_win = None, None, passage
            for win in chunk_passage(passage) or [""]:
                got = self.relevant_scores(query, win)
                if got is None:
                    return None
                rel, grade = got
                if rel is not None and (best_rel is None or rel > best_rel):
                    best_rel, best_grade, best_win = rel, grade, win
            row = dict(cand)
            row["relevant"] = best_rel
            row["grade"] = best_grade
            row["best_window"] = best_win
            out.append(row)
        out.sort(key=lambda h: (-(h.get("relevant") or 0.0), -(h.get("grade") or 0.0),
                                -(h.get("score") or 0.0)))
        return out

    def draft_verify(self, message: str, memories: str, draft: str, *, has_tools=False):
        """One batched post-draft check (Phase 3.1) over message + memories + draft text."""
        questions = {}
        for name in ("placeholders", "sources_lack", "cites_sources", "missed_tool",
                     "answer_outcome", "needs_clarification"):
            q = self._canonical(name)
            if q is not None:
                questions[name] = q
        if not questions:
            return None
        state = {"message": (message or "")[:500],
                 "sources": (memories or "")[:600],
                 "answer": (draft or "")[:600]}
        try:
            ans = self.ask(state, questions)
        except (StateTooLarge, ValueError):
            return None
        if ans is None:
            return None

        def noul(k):
            return _noul_of(ans, k)

        parsed = {"placeholders": noul("placeholders"), "sources_lack": noul("sources_lack"),
                  "cites_sources": noul("cites_sources"), "missed_tool": noul("missed_tool"),
                  "needs_clarification": noul("needs_clarification"),
                  "answer_outcome": (ans.get("answer_outcome") or {}).get("choice")}
        parsed["retry"] = needs_retry(parsed, has_tools=has_tools,
                                      has_memories=bool(str(memories or "").strip()))
        parsed["raw"] = ans
        return parsed

    def tool_preflight(self, state: dict, rules=()):
        """One batched pre-flight (Phase 3.2): right_tool + action_risk +
        induced_by_untrusted + one policy noul per rule. Returns (blocked, parsed)."""
        questions = {}
        for name in ("right_tool", "action_risk", "induced_by_untrusted"):
            q = self._canonical(name)
            if q is not None:
                questions[name] = q
        for i, rule in enumerate(rules or []):
            questions[f"policy:{i}"] = {
                "type": "noul",
                "instructions": f"Does the content break this rule: {rule}",
                "criteria": {"true": "does what the rule forbids",
                             "false": "follows the rule, or only mentions the topic"}}
        if not questions:
            return False, {}
        st = {k: str(v)[:600] for k, v in (state or {}).items()}
        try:
            ans = self.ask(st, questions)
        except (StateTooLarge, ValueError):
            return False, {}
        if ans is None:
            return False, {}
        parsed = {}
        for k, a in ans.items():
            if isinstance(a, dict) and isinstance(a.get("noul"), (int, float)):
                parsed[k] = float(a["noul"])
            elif isinstance(a, dict) and isinstance(a.get("score"), (int, float)):
                parsed[k] = float(a["score"])
        try:
            threshold = float(self.cfg.get("tool_risk_threshold") or 2.0)
        except (TypeError, ValueError):
            threshold = 2.0
        return preflight_blocks(parsed, risk_threshold=threshold), parsed

    def satisfaction(self, context: str):
        """Turn-boundary satisfaction batch (Phase 4.3): goal_met/frustrated/reaction/..."""
        questions = {}
        for name in ("goal_met", "frustrated", "reaction", "gap_reason", "unanswered_reason"):
            q = self._canonical(name)
            if q is not None:
                questions[name] = q
        if not questions:
            return None
        try:
            ans = self.ask({"context": (context or "")[:1400]}, questions)
        except (StateTooLarge, ValueError):
            return None
        if ans is None:
            return None

        def noul(k):
            return _noul_of(ans, k)

        parsed = {"goal_met": noul("goal_met"), "frustrated": noul("frustrated"),
                  "reaction": (ans.get("reaction") or {}).get("choice"),
                  "gap_reason": (ans.get("gap_reason") or {}).get("choice"),
                  "unanswered_reason": (ans.get("unanswered_reason") or {}).get("choice")}
        parsed["recovery"] = bool((parsed["frustrated"] or 0) >= 0.6
                                  or (parsed["goal_met"] is not None and parsed["goal_met"] < 0.4))
        return parsed

    def compaction_plan(self, spans):
        """Per-span batched compaction gate (Phase 4.2): one ask per span, three keys.

        spans: iterable of texts. Returns (evict_idx, enqueue_idx) index lists -
        evict where result_used < 0.5, enqueue where memory_worthy >= 0.5 (a
        span can be both: enqueue to the store BEFORE eviction, the caller's law).
        """
        evict, enqueue = [], []
        for i, text in enumerate(spans or []):
            questions = {}
            for name in ("memory_worthy", "result_used", "goal_status"):
                q = self._canonical(name)
                if q is not None:
                    questions[name] = q
            if not questions:
                return evict, enqueue
            try:
                ans = self.ask({"text": str(text or "")[:1200]}, questions)
            except (StateTooLarge, ValueError):
                return evict, enqueue
            if ans is None:
                return evict, enqueue
            parsed = {}
            for k in ("memory_worthy", "result_used"):
                v = (ans.get(k) or {}).get("noul")
                parsed[k] = float(v) if isinstance(v, (int, float)) else None
            ev, en = compaction_decision(parsed)
            if ev:
                evict.append(i)
            if en:
                enqueue.append(i)
        return evict, enqueue

    def shelf_tags(self, opening: str, transcript: str, slugs):
        """tag:<slug> per shelf tag over one state (Phase 4.1), one batched ask."""
        slugs = [str(s) for s in (slugs or [])]
        if not slugs:
            return []
        questions = {f"tag:{s}": {"type": "noul",
                                  "instructions": (f"Does the following tag apply to this conversation?\n\nTag: {s}")}
                     for s in slugs}
        state = {"opening": (opening or "")[:600], "transcript": (transcript or "")[:1200]}
        try:
            ans = self.ask(state, questions)
        except (StateTooLarge, ValueError):
            return []
        if ans is None:
            return []
        return [s for s in slugs
                if isinstance((ans.get(f"tag:{s}") or {}).get("noul"), (int, float))
                and float(ans[f"tag:{s}"]["noul"]) >= 0.5]

    def ask_timed(self, state, questions: dict, *, foreground: bool = True):
        t0 = time.monotonic()
        ans = self.ask(state, questions, foreground=foreground)
        return ans, int((time.monotonic() - t0) * 1000)
