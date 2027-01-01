"""serve/runconfig.py - #564: the web page's Settings view of the run config (strata-<model>.json).

A short list of documented keys can be read and changed from Strata's own page (GET / POST /config).  Everything
else in the file - the keys setup writes, the network and security keys (host, api_key, cors_origins,
trusted_origins, allowed_hosts), the MCP servers and before_load (which run programs), sampling keys not listed
here - is kept as it is: a change touches only the keys it names (as setup run again keeps the user's keys, #629).
The earlier file is kept as strata-<model>.json.bak.  The server reads the config when it starts, so a change is
used from the next start on.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from strata_control import user_args
from strata_control import atomic as _atomic_mod

# The hybrid-mode menu data (2026-10-17, the owner's ask: DavidAU's Turbo-Brilliance system as a
# Settings switch): the mode list and the recommended pairs live HERE because the Settings view is
# their other owner, and serve/server.py imports them back - ONE source, the drift lock in
# serve/test_reason.py still guards the list against DavidAU's template file. The pairs are the
# fork's grammar (reason+answer, both halves real modes): the author's pairing guide recommends
# them and the server makes them mechanical, since his shipped template parses only one tag per
# message (measured on the GGUF-embedded template). "auto" is the autonomous mode (v1.8): the
# server picks the construct per request from the author's use-case map (serve/server.py
# REASON_AUTO) - no confident pick, no change. HELP TEXTS: the Settings grid sizes its label
# column to the longest help (max-content), so a paragraph-length help collapses every control on
# the page into a circle (measured the same day it shipped) - keep them short, test_runconfig
# caps the length now.
REASON_MODES = ("xomni", "xdeeptree", "xhyper", "xsocrates", "xlogic", "xhelp", "xeinstein",
                "xspoon", "omni", "deeptree", "hyper", "socrates", "logic", "off", "help",
                "einstein", "spoon", "ultra", "xhigh", "medium", "low", "holodeck", "prompt",
                "pkd", "musk", "joker", "vader", "quinn", "joe", "neo", "curie", "brainstorm",
                "comedy", "business", "story", "teacher", "007", "coder", "stark", "matlock",
                "house")
REASON_PAIRS = ("007+coder agentic builds", "stark+coder architecture", "ultra+coder code review",
                "house+logic debugging", "house+teacher medical-explain", "deeptree+spoon research",
                "hyper+socrates thesis work", "logic+spoon fact-checking", "omni+omni synthesis",
                "musk+business go-to-market", "curie+teacher explanations", "matlock+logic legal analysis",
                "joe+comedy humor", "einstein+pkd speculative fiction", "prompt+prompt prompt optimization",
                # added 2026-10-19 from the author's Mode Pairing Guide (the owner's "add some more
                # good matches and possible combos"): each is a guide use-case the map did not yet
                # reach; the picker fires on them only via combo-distinctive words its own halves do
                # not claim (the 007+coder law), so a plain single-mode task never ties to no-pick.
                "socrates+teacher exam-prep", "matlock+hyper contract-analysis",
                "socrates+matlock policy-critique", "joker+comedy stand-up", "pkd+comedy satire",
                "stark+prompt system-prompt-design", "joker+socrates devils-advocate",
                "business+hyper market-entry", "musk+logic moat-analysis", "neo+story plot-twists")
REASON_MODE_CHOICES = ["auto"] + list(REASON_MODES) + [p.split()[0] for p in REASON_PAIRS]

# (key, kind, help).  kind: "bool", "int>=0", "num>=0", ("enum", values), "names", or ("sampling", check) for a key
# of the "sampling" block, ("arg", flag) for an engine option kept in "args".
EDITABLE = [
    ("sampling.temperature", ("sampling", "num>=0"),
     "Default temperature for requests that send none (0 = greedy; without it the model card's: 1.0 thinking, 0.7 not)"),
    ("sampling.top_p", ("sampling", "0<x<=1"), "Default top_p for requests that send none"),
    ("sampling.top_k", ("sampling", "1..64"), "Default top_k for requests that send none (1-64)"),
    ("sampling.min_p", ("sampling", "0<=x<=1"), "Default min_p for requests that send none"),
    ("reasoning_budget_tokens", "int>=0", "Cap the thinking of every request at this many tokens (0 or empty: no cap)"),
    ("fit_max_tokens", "bool", "Shorten a max_tokens that does not fit the context (on by default); off: answer 400 like llama.cpp"),
    ("anthropic_thinking", ("enum", ["model", "on_request"]),
     "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)"),
    ("effort_position", ("enum", ["start", "end"]),
     "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)"),
    ("reason_modes", "bool",
     "Turbo-Brilliance models only: the agent switches his thinking constructs itself. "
     "Applies at once"),
    ("reason_mode", ("enum", REASON_MODE_CHOICES),
     "Starting construct in hybrid mode: a name (coder, house...), a reason+answer pair "
     "(007+coder), auto (the server picks), or empty for none"),
    ("slot_cache_mib", "int>=0", "Inkling-2-Mini: MiB of RAM that keep a conversation the engine would overwrite (a title, a summary) and put it back; 0 or empty: off"),
    ("conversation_cache_gb", "num>=0", "Inkling-2-Mini (CUDA): GB of disk that keep conversations across a slot overwrite or an engine restart (default 8; 0: off)"),
    ("aliases", "names", "Other model names the server lists and answers to (comma-separated)"),
    ("idle_unload_s", "num>=0", "Unload the model after this many seconds without requests (0 or empty: never)"),
    ("mtp", "bool", "Draft layer (MTP): off starts the engine without it (about 1 GB less graphics memory, slower words per second); "
                    "empty or on: as installed"),
    ("lazy_load", "bool", "Start without loading the model; the first request loads it"),
    ("engine_silence_s", "num>=0", "End a request when the engine says nothing for this long (default 300 s, 0 = wait)"),
    ("pp_floor_tok_s", "num>=0", "Minimum prompt-read speed (tok/s) for the silence watchdog (default 50, 0 = default)"),
    ("api_monitor", "bool", "Keep the last 100 requests' prompts and answers in memory for /api-monitor"),
    ("caller_detail", "bool",
     "Include workspace directory and a short in-memory topic hint in /metrics caller entries"),
    ("caller_proc", "bool",
     "Look up local client processes by loopback port for /metrics caller entries (opt-in; off by default)"),
    ("open_browser", "bool", "Open the chat page in the browser when the model is ready"),
    ("vram_reserve_mib", ("arg", "--vram-reserve-mib"),
     "VRAM in MiB the engine leaves free for other programs (engine default 700)"),
    ("memory.block_doc_cap", ("section", "memory", "int>=0"),
     "How much of a corpus chunk rides in the recall block before the ellipsis (0: whole "
     "rows). Restarts with the model"),
    ("memory.recall_limit", ("section", "memory", "int>=1"),
     "Facts the recall block shows at most per conversation (the head block; the tail has its own). "
     "Takes effect at the next restart"),
    ("memory.graph_weight", ("section", "memory", "num>=0"),
     "The graph arm's vote in search: the store's graph lifts its neighbours by this "
     "weight. 0 turns the arm off. Restarts with the model"),
    ("memory.graph_seeds", ("section", "memory", "int>=1"),
     "How many of the top hits seed the graph arm's neighbourhood walk (default 8). "
     "Takes effect at the next restart"),
    ("memory.graph_sim_k", ("section", "memory", "int>=0"),
     "The graph arm's similarity layer: each seed also votes for its k nearest rows by embedding, "
     "no LLM. 0 turns it off. Restarts with the model"),
    ("decision_model.enabled", ("section", "decision_model", ("enum", ["auto", "on", "off"])),
     "Phase 7 decision model (arc-decide, CPU): auto (on where weights/platform/RAM allow), on or off. "
     "Restarts with the model"),
    ("decision_model.injection_threshold", ("section", "decision_model", "num>=0"),
     "Injection score at/above which text is refused (default 0.9)"),
    ("decision_model.pre_recall_gate", ("section", "decision_model", "bool"),
     "Skip the recall block when the turn needs no retrieval"),
    ("decision_model.claim_grounding", ("section", "decision_model", "bool"),
     "Drop swept facts the decision model says are unsupported"),
    ("decision_model.scan_tool_outputs", ("section", "decision_model", "bool"),
     "Warn on tool output that scores as injection (off by default)"),
]
SPEC = {k: kind for k, kind, _ in EDITABLE}


def _arg(cfg: dict, flag: str):
    a = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    if flag in a[:-1]:
        v = str(a[a.index(flag) + 1])
        return int(v) if v.isdigit() else v
    return None


def value_of(cfg: dict, key: str):
    kind = SPEC[key]
    if isinstance(kind, tuple) and kind[0] in ("sampling", "section"):
        s = cfg.get(kind[1] if kind[0] == "section" else "sampling")
        return s.get(key.split(".", 1)[1]) if isinstance(s, dict) else None
    if isinstance(kind, tuple) and kind[0] == "arg":
        return _arg(cfg, kind[1])
    return cfg.get(key)


def view(cfg: dict, path: str | Path) -> dict:
    """GET /config: the editable keys with their values (None: not set, the default applies)."""
    out = []
    for key, kind, help_ in EDITABLE:
        k = kind[0] if isinstance(kind, tuple) else kind
        value = value_of(cfg, key)
        fk = "number" if k in ("sampling", "arg", "int>=0", "num>=0") else k
        extra = {"choices": kind[1]} if k == "enum" else {}
        if k == "section" and isinstance(kind[2], tuple) and kind[2][0] == "enum":
            # e.g. decision_model.enabled: the Settings select is an enum
            # (auto/on/off) while the file keeps explicit true/false verbatim;
            # only the displayed value maps onto the choices.
            fk = "enum"
            extra = {"choices": list(kind[2][1])}
            if value is True:
                value = "on"
            elif value is False:
                value = "off"
            elif isinstance(value, str) and value.strip().lower() in ("true", "on"):
                value = "on"
            elif isinstance(value, str) and value.strip().lower() in ("false", "off"):
                value = "off"
        elif k == "section" and kind[2] == "bool":
            fk = "bool"
        elif k == "section" and kind[2] in ("int>=0", "int>=1", "num>=0"):
            fk = "number"
        out.append({"key": key, "value": value, "help": help_, "kind": fk, **extra})
    return {"file": Path(path).name, "keys": out,
            "note": "Saved to the run config; used from the next start of the model."}


def _number(key, v, whole=False, lo=0.0, hi=None, lo_open=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (whole and v != int(v)) or \
            (v <= lo if lo_open else v < lo) or (hi is not None and v > hi):
        rng = f"{'more than' if lo_open else 'at least'} {lo:g}" + (f" and at most {hi:g}" if hi is not None else "")
        raise ValueError(f"{key}: expected a {'whole ' if whole else ''}number, {rng}, not {v!r}")
    return int(v) if whole else v


def check(key: str, v, cfg: dict):
    """The value to store for `key`, or a ValueError naming what is expected.  None removes the key (its default)."""
    if key not in SPEC:
        raise ValueError(f"{key!r} cannot be changed here (only the keys the Settings view lists)")
    if v is None:
        return None
    kind = SPEC[key]
    k = kind[0] if isinstance(kind, tuple) else kind
    if k == "bool":
        if not isinstance(v, bool):
            raise ValueError(f"{key}: expected true or false, not {v!r}")
        return v
    if k == "enum":
        if v not in kind[1]:
            raise ValueError(f"{key}: expected one of {', '.join(kind[1])}, not {v!r}")
        return v
    if k == "names":
        if isinstance(v, str):
            v = [x.strip() for x in v.split(",") if x.strip()]
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() and len(x) <= 128 for x in v):
            raise ValueError(f"{key}: expected a list of model names, not {v!r}")
        return v or None
    if k == "int>=0":
        return _number(key, v, whole=True)
    if k == "num>=0":
        return _number(key, v)
    if k == "arg":
        return _number(key, v, whole=True)
    if k == "section":
        # ("section", "memory", "int>=0"): a key that lives INSIDE a config block (the memory
        # system's knobs) checked by the same rules the flat keys use (added 2026-11-07 so
        # /settings can offer block_doc_cap and recall_limit without a bespoke validator).
        inner = kind[2]
        if isinstance(inner, tuple) and inner[0] == "enum":
            # decision_model.enabled (auto/on/off): the Settings select sends
            # strings, the file keeps explicit true/false verbatim, and
            # "auto" is stored as the string "auto".
            if isinstance(v, bool):
                return v
            if isinstance(v, str):
                s = v.strip().lower()
                if s == "auto" and "auto" in inner[1]:
                    return "auto"
                if s in ("on", "true", "1", "yes"):
                    return True
                if s in ("off", "false", "0", "no"):
                    return False
            raise ValueError(f"{key}: expected one of auto, on, off, not {v!r}")
        if inner == "bool":
            if not isinstance(v, bool):
                raise ValueError(f"{key}: expected true or false, not {v!r}")
            return v
        return {
            "int>=0": lambda: _number(key, v, whole=True),
            "int>=1": lambda: _number(key, v, whole=True, lo=1),
            "num>=0": lambda: _number(key, v),
        }[inner]()
    rule = kind[1]                                     # a sampling key: the server's own rules
    if rule == "num>=0":
        return float(_number(key, v))
    if rule == "0<x<=1":
        return float(_number(key, v, hi=1, lo_open=True))
    if rule == "0<=x<=1":
        return float(_number(key, v, hi=1))
    return _number(key, v, whole=True, lo=1, hi=64)


def apply(cfg: dict, changes: dict) -> tuple[dict, list[str]]:
    """The config with `changes` ({key: value or None}) made, and the keys that changed.  Every value is checked
    first, so a request with one bad value changes nothing (ValueError)."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError('send {"set": {"<key>": <value or null>, ...}}')
    checked = {k: check(k, v, cfg) for k, v in changes.items()}
    new = json.loads(json.dumps(cfg))                  # a deep copy: the caller's dict is left alone
    changed = []
    for key, v in checked.items():
        if value_of(new, key) == v:
            continue
        kind = SPEC[key]
        if isinstance(kind, tuple) and kind[0] in ("sampling", "section"):
            box = kind[1] if kind[0] == "section" else "sampling"
            s = dict(new.get(box) or {}) if isinstance(new.get(box), dict) else {}
            sub = key.split(".", 1)[1]
            if v is None:
                s.pop(sub, None)
            else:
                s[sub] = v
            if s:
                new[box] = s
            else:
                new.pop(box, None)
        elif isinstance(kind, tuple) and kind[0] == "arg":
            a = list(new.get("args") or [])
            flag = kind[1]
            if flag in a[:-1]:
                i = a.index(flag)
                if v is None:
                    del a[i:i + 2]
                else:
                    a[i + 1] = str(v)
            elif v is not None:
                a += [flag, str(v)]
            new["args"] = a
            mine = user_args.set_flag(user_args.capture(new), flag, v)   # a value set here is the person's: it survives setup and the app
            if mine:
                new[user_args.USER_KEY] = mine
            else:
                new.pop(user_args.USER_KEY, None)
            if user_args.WRITTEN_KEY in new:
                new[user_args.WRITTEN_KEY] = list(a)
        elif v is None:
            new.pop(key, None)
        else:
            new[key] = v
        changed.append(key)
    return new, changed


def save(path: str | Path, cfg: dict) -> Path:
    """The config written whole (a temporary file moved over the old one), the earlier one kept as <name>.bak."""
    path = Path(path)
    bak = path.with_name(path.name + ".bak")
    shutil.copyfile(path, bak)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    _atomic_mod.replace(tmp, path)
    return bak


def load(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{Path(path).name} is not a JSON object")
    return cfg
