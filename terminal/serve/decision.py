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

__all__ = ["DecisionService", "StateTooLarge", "INJECTION_THRESHOLD_DEFAULT"]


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
        self.threads = _coord.clamp_threads(self.cfg.get("intra_op_num_threads") or 4)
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
                            "pre_recall_gate", "background_idle_only")}}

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
        except StateTooLarge:
            return None
        return None if ans is None else ans.get(name)

    def noul(self, name, state):
        a = self._one(name, state)
        return None if a is None else float(a["noul"])

    def choice(self, name, state):
        return self._one(name, state)

    def score(self, name, state):
        a = self._one(name, state)
        return None if a is None else float(a["score"])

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
        """Compose canonical keys (no stuck_in_loop upstream): goal_status + tool_succeeded."""
        goal = self.choice("goal_status", {"message": message, "context": context})
        tool_ok = self.noul("tool_succeeded", {"message": message, "context": context})
        if goal is None:
            return None
        met = str(goal.get("choice", "")).lower()
        failed = (tool_ok is not None and tool_ok < 0.5) or met in ("not_met", "failed", "blocked", "no")
        if failed:
            return ("This looks like a repeated retry loop. Stop repeating the same "
                    "approach; state what failed, try a different step, or ask the user.")
        return None

    def ask_timed(self, state, questions: dict, *, foreground: bool = True):
        t0 = time.monotonic()
        ans = self.ask(state, questions, foreground=foreground)
        return ans, int((time.monotonic() - t0) * 1000)
