"""One shared default schema for the memory / embedder / decision blocks.

Setup writes these blocks; the server merges the same defaults at load, so an
old config and a fresh setup config stop disagreeing. No heavy imports here.
"""
from __future__ import annotations

import copy
from strata_control import sysinfo

DECISION_MODEL_ID = "Arc53/arc-decide-0.4b-v0.3"
DECISION_REVISION = "c804955b550f67aee3384da243342ec2f9972683"
EMBEDDER_MODEL_ID = "embeddinggemma-2"

MEMORY_DEFAULTS = {
    "enabled": True, "scope_default": "default", "idle_cooldown_sec": 45,
    "case_gate_enabled": True, "similarity_floor": 0.57, "floor_cosine": 0.57,
    "cluster_merge_cos": 0.85, "cluster_jaccard": 0.75,
    "max_auto_recall_tokens": 1500, "profile_max_lines": 120,
    "intra_turn_loop_guard": {"enabled": False, "check_every": 512, "coverage": 0.25,
                              "history_words": 30000, "tail_chars": 2048,
                              "apply_to": ["reasoning"]},
    "max_block_chars": 48000, "recall_limit": 96, "per_turn": False,
    "turn_recall_limit": 12, "turn_block_chars": 24000, "tool_rounds": 0,
    "encrypt": 1, "tool": True, "auto_shelve": True, "soul": "persona/soul.md",
    "inject": False, "block_position": "head", "block_doc_cap": 1200,
    "max_facts": 2000, "derived_share_cap": 0.5, "dedup_recall": True, "vault_watch": True,
    "procedural": False, "skill_weight": 0.8, "case_weight": 0.5,
    "procedural_limit": 2, "procedural_chars": 4000, "doc_budget": 0,
    "cache_entries": 64,
    "cartridges": {"enabled": True, "class_prefixes": ["USR", "DEC"], "max_chars": 12000},
}

EMBEDDER_DEFAULTS = {
    "model_id": EMBEDDER_MODEL_ID, "name": EMBEDDER_MODEL_ID,
    "quantization": "int8", "mrl_dim": 768, "max_seq": 8192,
    "intra_op_num_threads": 4, "inter_op_num_threads": 1,
}

DECISION_DEFAULTS = {
    "enabled": "auto", "model_id": DECISION_MODEL_ID,
    "onnx_file": "onnx/model.onnx", "questions_file": "questions.json",
    "low_memory": True, "intra_op_num_threads": 0, "inter_op_num_threads": 1,   # 0 = auto (half the cores, cpu_coordinator measured peak)
    "max_foreground_tokens": 512, "injection_threshold": 0.9, "pre_recall_threshold": 0.3,
    "pre_recall_gate": True, "ome_noise_filter": True, "claim_grounding": True,
    "dedup_prefilter": True, "inter_turn_loop_detector": True,
    "systemone_endpoint": True, "scan_tool_outputs": False,
    "background_idle_only": True,
    # arc-controller (arc-decide executive around the primary LLM). The owner's
    # law (2026-12-18): the decision model runs at IDLE/WRITE time like the
    # embedder - curation dedup/grounding (background), memory_remember guards
    # (on demand, when the LLM writes a memory), idle hygiene - NOT in the
    # per-turn retrieval path. Retrieval is the LLM's own memory_search tool
    # over the hybrid store; the pre-turn batch and rerank ship OFF (each is
    # one-more-decision-call per turn/candidate - measured seconds per turn at
    # 32 candidates) and flip on with one bool for A/B testing. Cheap shaping
    # that costs no model call (temporal order/timestamps, session diversity)
    # stays on. Every key is a plain bool/number in the config block
    # (docs/MEMORY_ARC_CONTROLLER.md).
    "pre_turn_batch_enabled": False, "standalone_expansion_enabled": False,
    "temporal_order_enabled": True, "shelf_route_decision_enabled": False,
    "recall_rerank_enabled": False, "recall_min_relevant": 0.35,
    "recall_candidate_k": 32, "recall_rerank_top_n": 0,
    "dedup_contradiction_sim": 0.70, "temporal_timestamps_enabled": True,
    "session_diversity_cap": 4, "effort_routing_enabled": False,
    "concise_max_tokens": 1024, "draft_verify_enabled": False,
    "tool_preflight_enabled": False, "tool_risk_threshold": 2.0,
    "dynamic_tool_loading_enabled": False, "satisfaction_loop_enabled": False,
    "remember_supported_enabled": True, "idle_hygiene_enabled": True,
    "selective_tool_scan_enabled": False,
}

INJECTION_THRESHOLD_DEFAULT = DECISION_DEFAULTS["injection_threshold"]

def _clamp4(v) -> int:
    try:
        return max(1, min(int(v or 4), 4))
    except (TypeError, ValueError):
        return 4


def _dm_threads(v) -> int:
    """Decision intra-op threads: 0/auto survives the merge (the server resolves
    it to auto_threads() at runtime - machine-dependent, so the config stays
    symbolic); an explicit count is honored up to a generous ceiling."""
    if v is None or v == 0 or v == "auto":
        return 0
    try:
        return max(1, min(int(v), 256))
    except (TypeError, ValueError):
        return 0


def _deep_merge(defaults: dict, over: dict) -> dict:
    out = copy.deepcopy(defaults)
    for k, v in (over or {}).items():
        if v is None:
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def merge_blocks(old: dict | None, new: dict | None) -> dict:
    """The `prev` merge: user values in `old` win per key over a fresh block."""
    return _deep_merge(new or {}, old or {})


def decision_auto(weights_ok: bool, ram_bytes: int | None = None,
                  machine: str | None = None, system: str | None = None) -> bool:
    """`enabled: "auto"` resolution: on for x86_64 Linux/Windows with weights
    and enough RAM; off on Apple Silicon CPU or low RAM."""
    if not weights_ok:
        return False
    mach = (machine or sysinfo.machine()).lower()
    syst = (system or sysinfo.system()).lower()
    if syst == "darwin" and mach in ("arm64", "aarch64"):
        return False
    if ram_bytes is not None and ram_bytes < 2 * 1024 ** 3:
        return False
    if mach and mach not in ("x86_64", "amd64", "x64"):
        return False   # ARM Linux/Windows: no (plan: x86_64 only)
    return syst in ("linux", "windows", "")


def merge_defaults(cfg: dict) -> dict:
    """Fill the three helper blocks from the schema. A config with no
    decision_model block stays without one (never auto-enabled at load);
    a present block resolves "auto" against weights on disk + platform."""
    out = dict(cfg or {})
    mem = out.get("memory")
    if isinstance(mem, dict):
        merged = _deep_merge(MEMORY_DEFAULTS, mem)
        if merged.get("floor_cosine") == MEMORY_DEFAULTS["floor_cosine"] and \
                mem.get("similarity_floor") is not None:
            merged["floor_cosine"] = mem["similarity_floor"]
        out["memory"] = merged
    # legacy nested embedder merges under the top-level block
    nested = {}
    if isinstance(mem, dict) and isinstance(mem.get("embedder"), dict):
        nested = mem["embedder"]
    top = out.get("embedder") if isinstance(out.get("embedder"), dict) else {}
    emb = _deep_merge(EMBEDDER_DEFAULTS, nested)
    emb = _deep_merge(emb, top)
    if "threads" in emb and "intra_op_num_threads" not in top:
        emb["intra_op_num_threads"] = emb.pop("threads")
    else:
        emb.pop("threads", None)
    if str(emb.get("quantization", "")).lower() == "fp16":
        raise ValueError("embedder quantization 'fp16' is not supported: use 'int8' or 'fp32' "
                         "(the shipped embeddinggemma-2 ONNX export is int8)")
    emb["inter_op_num_threads"] = 1
    emb["intra_op_num_threads"] = _clamp4(emb.get("intra_op_num_threads"))
    out["embedder"] = emb
    dm = out.get("decision_model")
    if isinstance(dm, dict):
        merged_dm = _deep_merge(DECISION_DEFAULTS, dm)
        merged_dm["inter_op_num_threads"] = 1
        merged_dm["intra_op_num_threads"] = _dm_threads(merged_dm.get("intra_op_num_threads"))
        out["decision_model"] = merged_dm
    return out


def helper_blocks(data_dir, *, weights_ok: bool = False, ram_bytes=None, prev=None) -> dict:
    """The three blocks setup writes, honouring a previous config's edits."""
    from pathlib import Path as _P
    data = _P(str(data_dir))
    mem = _deep_merge(MEMORY_DEFAULTS, {})
    mem["dir"] = str(data / "memory")
    mem["memory_root"] = str(data / "memory")
    emb = dict(EMBEDDER_DEFAULTS)
    emb["dir"] = str(data / "embeddings" / EMBEDDER_MODEL_ID)
    dm = dict(DECISION_DEFAULTS)
    dm["dir"] = str(data / "decisions" / "arc-decide-0.4b-v0.3")
    if dm.get("enabled") == "auto":
        dm["enabled"] = decision_auto(weights_ok, ram_bytes=ram_bytes)
    blocks = {"memory": mem, "embedder": emb, "decision_model": dm}
    if prev:
        for k in blocks:
            if isinstance(prev.get(k), dict):
                blocks[k] = merge_blocks(prev[k], blocks[k])
        # an explicit false is never overridden by setup
        pdm = prev.get("decision_model") or {}
        if pdm.get("enabled") is False:
            blocks["decision_model"]["enabled"] = False
    return blocks
