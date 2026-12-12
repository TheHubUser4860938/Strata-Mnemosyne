"""The memory rule for the Swift-Qwen4-35B-A3B GGUF builds: the same shapes as qwen4_fit's GGUF half (one trunk table, one ple table, the K/V step-down), over swift_qwen4_family's
rows.  The engine is the same q4_lite shape, so the K/V bytes, the step-down order and the working-memory figures are qwen4_fit's; only the per-build bytes come from here.

Nothing here changes a start: the result is an estimate for the menus and the install's disk check (no Swift file has been measured on this repo's builds yet — the row numbers in
swift_qwen4_family.GGUF_QUANTS are mirrored estimates, documented there).
"""

from __future__ import annotations

from strata_control import qwen4_fit
from strata_control.swift_qwen4_family import GGUF_BUILDS, GGUF_DEFAULT, GGUF_QUANTS

FAMILY = "swift-qwen4-35b-a3b"
GGUF_QUANT_NAMES = GGUF_BUILDS                      # the same as swift_qwen4_family.GGUF_BUILDS (a test pins it)

#: contexts: the GGUF builds go 8K to 1M like the qwen4 family's (qwen4_fit.CONTEXTS; the engine is the same)
CONTEXTS = qwen4_fit.CONTEXTS
MAX_CONTEXT = qwen4_fit.MAX_CONTEXT
MODE_WORDS = qwen4_fit.MODE_WORDS
GGUF_RAM_NEED_GIB = qwen4_fit.GGUF_RAM_NEED_GIB
GGUF_EXPERT_SLOTS_TOTAL = qwen4_fit.GGUF_EXPERT_SLOTS_TOTAL
DISK_MARGIN_GB = qwen4_fit.DISK_MARGIN_GB


def contexts_for(build: str | None) -> list:
    return list(CONTEXTS)


def max_context_for(build: str | None) -> int:
    return MAX_CONTEXT


def clamp_context(build: str | None, ctx: int | None) -> int | None:
    return qwen4_fit.clamp_context(GGUF_DEFAULT, ctx)


def gguf_trunk_bytes(build: str | None = None) -> int:
    """Shard 1 of the build (the row's pinned size; an unknown build is the default's)."""
    return int(GGUF_QUANTS[build if build in GGUF_QUANTS else GGUF_DEFAULT]["shard1"][1])


def gguf_ple_bytes(build: str | None = None, ple: str | None = None) -> int:
    """The bytes of the chosen PLE table (the tables are byte-identical across the repos: swift_qwen4_family's pins, which are qwen4_family's)."""
    from strata_control.swift_qwen4_family import gguf_ple_bytes as family_ple_bytes
    return int(family_ple_bytes(build, ple))


def gguf_mtp_bytes(build: str | None = None) -> int:
    """The draft layer's runtime on the card: 576 MiB for a GSQ-RCO build (blk.40 of shard 1); 0 for the standard builds (no drafter)."""
    row = GGUF_QUANTS[build if build in GGUF_QUANTS else GGUF_DEFAULT]
    return int(row.get("mtp_bytes") or 0)


def gguf_mtp_fetch_bytes(build: str | None = None) -> int:
    """What the install fetches for the draft layer: nothing (a GSQ build's is in its file; the standard builds have none)."""
    return 0


def gguf_vram_min_gib(build: str | None = None) -> float:
    return float(GGUF_QUANTS[build if build in GGUF_QUANTS else GGUF_DEFAULT]["vram_min_gib"])


def gguf_expert_slots(vram_gib: float | None) -> int | None:
    """Informational expert-slot count by card size (the same table as the qwen4 family's: the same engine and expert count)."""
    return qwen4_fit.gguf_expert_slots(vram_gib)


def ple_for(vram_gib: float | None, ram_gib: float | None, *, unified: bool = False, ctx: int | None = None, mtp: bool = True, kv: str | None = None, build: str | None = None) -> str:
    """The PLE table this PC can keep in RAM: the most precise rung (qwen4_family.GGUF_PLE_KINDS, BF16 down to IQ4_NL) whose bytes fit beside the trunk and what spills, the smallest
    when none does — the same rule as qwen4_fit.gguf_ple_for over this family's bytes."""
    from strata_control.swift_qwen4_family import GGUF_PLE_KINDS, GGUF_PLE_DEFAULT
    trunk = (gguf_trunk_bytes(build) + (gguf_mtp_bytes(build) if mtp else 0)) / qwen4_fit.GIB + qwen4_fit.kv_gib(ctx, kv=kv) + qwen4_fit.WORK_GIB
    if unified:
        free = float(vram_gib or ram_gib or 0.0) - qwen4_fit.UMA_RESERVE_GIB - max(0.0, trunk - float(vram_gib or ram_gib or 0.0))
    else:
        spill = max(0.0, trunk - float(vram_gib or 0.0)) if vram_gib else trunk
        free = float(ram_gib or 0.0) - qwen4_fit.OS_RESERVE_GIB - spill - qwen4_fit.PLE_Q8_RAM_EXTRA_GIB
    for kind in reversed(GGUF_PLE_KINDS):
        if gguf_ple_bytes(build, kind) / qwen4_fit.GIB <= free:
            return kind
    return GGUF_PLE_DEFAULT


def gguf_plan(vram_gib: float | None, ram_gib: float | None, *, unified: bool = False, ctx: int | None = None, mtp: bool = True, loop: bool = False, kv: str | None = None,
              build: str | None = None, ple: str | None = None) -> tuple:
    """(video memory need GiB, RAM need GiB, mode): the same rule as qwen4_fit.gguf_plan over this family's bytes."""
    need = (gguf_trunk_bytes(build) + (gguf_mtp_bytes(build) if mtp else 0)) / qwen4_fit.GIB + qwen4_fit.kv_gib(ctx, kv=kv) + qwen4_fit.WORK_GIB
    ple_bytes = gguf_ple_bytes(build, ple) / qwen4_fit.GIB
    if unified:
        pool = float(vram_gib or ram_gib or 0.0)
        return need, need + ple_bytes + qwen4_fit.UMA_RESERVE_GIB, "unified" if need + ple_bytes <= pool - qwen4_fit.UMA_RESERVE_GIB else "drive"
    spill = max(0.0, need - float(vram_gib or 0.0))
    mode = "drive" if float(ram_gib or 0.0) - qwen4_fit.OS_RESERVE_GIB < ple_bytes + spill else ("resident" if spill <= 0.0 else "hybrid")
    return need, ple_bytes + spill + qwen4_fit.OS_RESERVE_GIB, mode


def kv_fits(build: str, ctx: int | None, vram_gib: float | None, ram_gib: float | None, kv: str | None, *, unified: bool = False, ple: str = "IQ4_NL", mtp: bool = False) -> bool:
    return gguf_plan(vram_gib, ram_gib, unified=unified, ctx=ctx, mtp=mtp, kv=kv, build=build, ple=ple)[2] != "drive"


def kv_step_down(build: str, ctx: int | None, vram_gib: float | None, ram_gib: float | None, *, kv: str | None = None, chosen: bool = False, ready=None, unified: bool = False,
                 ple: str = "IQ4_NL", mtp: bool = False) -> tuple:
    """(format, stepped): the same step-down as qwen4_fit.kv_step_down (int8 -> q4_0 on GGUF builds; the person's word wins), over this family's bytes."""
    wanted = str(kv or "").strip().lower() or "int8"
    order = qwen4_fit.KV_STEP_ORDER_GGUF
    if chosen or wanted not in order:
        return wanted, False
    allowed = set(ready) if ready is not None else {"int8", "fp16", "k8v4", "fp8", "q4_0"}
    for word in order[order.index(wanted):]:
        if word in allowed and kv_fits(build, ctx, vram_gib, ram_gib, word, unified=unified, ple=ple, mtp=mtp):
            return word, word != wanted
    return wanted, False


def kv_step_note(build: str, wanted: str, used: str, ctx: int | None) -> str:
    return qwen4_fit.kv_step_note(build, wanted, used, ctx)


def download_gb(build: str | None = None, ple: str | None = None, vision: bool = True, mtp: bool = True) -> float:
    """What the install fetches for one build (GB): shard 1, the chosen table, the picture reader (the draft layer is never fetched: gguf_mtp_fetch_bytes is 0)."""
    from strata_control.swift_qwen4_family import gguf_files
    files = gguf_files(build, ple)
    n = files["shard1"][1] + files["shard2"][1] + (files["mmproj"][1] if vision else 0) + gguf_mtp_fetch_bytes(build)
    return n / 1e9
