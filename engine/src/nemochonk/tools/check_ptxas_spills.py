#!/usr/bin/env python3
"""PTXAS zero-spill gate for NemoChonk sm_89 kernels.

Parses `ptxas info` lines from a `--ptxas-options=-v` build log
(NEMOCHONK_PTXAS_VERBOSE=ON) of the form:

    ptxas info    : Compiling entry function '<name>' for 'sm_89'
    ptxas info    : Function properties for <name>
        0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads

Gate (never weaken): every sm_89 kernel must have 0 stack-frame bytes,
0 spill stores, and 0 spill loads. Exit 0 = pass, 1 = spills found,
2 = no usable ptxas data (an empty/unparsed log is never a pass).

Usage:
    python3 check_ptxas_spills.py LOG [LOG...] [--arch 89] [--all-archs]
"""

import argparse
import re
import sys

ENTRY_RE = re.compile(r"Compiling entry function '([^']+)' for 'sm_(\d+)'")
PROPS_RE = re.compile(
    r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads"
)


def parse_log(path):
    """Yield (kernel, arch, stack, spill_stores, spill_loads) rows."""
    rows = []
    current = None  # (name, arch) awaiting its Function-properties line
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = ENTRY_RE.search(line)
            if m:
                current = (m.group(1), int(m.group(2)))
                continue
            m = PROPS_RE.search(line)
            if m and current is not None:
                rows.append((current[0], current[1],
                             int(m.group(1)), int(m.group(2)), int(m.group(3))))
                current = None
    return rows


def demangle_hint(name):
    return name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+", help="ptxas -v build log(s)")
    ap.add_argument("--arch", type=int, default=89,
                    help="only gate this SM arch (default: 89)")
    ap.add_argument("--all-archs", action="store_true",
                    help="gate every arch present in the logs")
    args = ap.parse_args(argv)

    rows = []
    for path in args.logs:
        try:
            got = parse_log(path)
        except OSError as exc:
            print(f"ERROR: cannot read {path}: {exc}", file=sys.stderr)
            return 2
        print(f"{path}: {len(got)} kernel property lines")
        rows.extend(got)

    if args.all_archs:
        gated = rows
    else:
        gated = [r for r in rows if r[1] == args.arch]
        ignored = len(rows) - len(gated)
        if ignored:
            print(f"ignoring {ignored} non-sm_{args.arch} kernel entr"
                  f"{'y' if ignored == 1 else 'ies'} (--all-archs to gate them)")

    if not gated:
        print("ERROR: no kernel property lines found for the gated arch; "
              "refusing to pass an unparsed log", file=sys.stderr)
        return 2

    violations = [(n, a, s, ss, sl) for (n, a, s, ss, sl) in gated
                  if s != 0 or ss != 0 or sl != 0]
    print(f"gated kernels: {len(gated)} (total stack bytes "
          f"{sum(r[2] for r in gated)}, spill stores "
          f"{sum(r[3] for r in gated)}, spill loads "
          f"{sum(r[4] for r in gated)})")
    if violations:
        print(f"FAIL: {len(violations)} kernel(s) with nonzero stack/spills:")
        for name, arch, stack, ss, sl in violations:
            print(f"  sm_{arch} {demangle_hint(name)}: stack={stack}B "
                  f"spill_stores={ss}B spill_loads={sl}B")
        return 1
    print("PASS: 0 stack bytes, 0 spill stores, 0 spill loads on every gated kernel")
    return 0


if __name__ == "__main__":
    sys.exit(main())
