"""The one home for memory-test data and generated artifacts (owner, 2026-12-16).

Everything a memory benchmark reads or writes lives on the HDD array under
/tank/Memory-Tests, not in /tmp (which dies at reboot) and not on the NVMe system
drive. Override the root with STRATA_MEMORY_TESTS for an isolated run; the directory
layout below that root stays the same so a command in a journal entry still reads.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("STRATA_MEMORY_TESTS", "/tank/Memory-Tests")).expanduser()
LME = ROOT / "lme"
LME_DATA = LME / "data" / "longmemeval_oracle.json"
EVEROS = ROOT / "everos-port"


def path(*parts: str) -> str:
    """A generated-artifact path under the memory-test root, as an argparse-ready string."""
    return str(ROOT.joinpath(*parts))


def lme_path(*parts: str) -> str:
    """A LongMemEval artifact path (venue stores, maps, probe outputs)."""
    return str(LME.joinpath(*parts))
