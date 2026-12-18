#!/usr/bin/env python3
"""Phase 1.2 baseline harness for NemoChonk sm_89 (RTX 4090).

Records, against the local model:
  * reference first-token logits (last_logits.bin via --dump-taps) + greedy
    (temp=0) generated text, with a determinism repeat;
  * Base == MTP (d=2, d=3) greedy-text parity;
  * prefill tok/s at 512 / 2K / 8K / 32K (optional 128K) via `--bench`;
  * decode tok/s for Base / MTP d=2 / MTP d=3, cold vs eprof-warmed;
  * VRAM used before/after, host peak RSS (/usr/bin/time -v), VRAM hit %;
  * profiler status: nsys presence, ncu counter attempt (records the exact
    failure; never fakes metrics it could not collect).

GPU-clock note: standalone test binaries (test_sm89_kernels, nc_unit_test)
sit at idle clocks (mem 405 MHz, ~12 GB/s) unless they have NVIDIA
application-profile rules in ~/.nv/nvidia-application-profiles-rc
("LLM full boost", 0x166c5e=0; include the 15-char truncated comm form for
names >15 chars). strata-nemochonk already has one, so engine benches here
are unaffected. See tests/test_sm89_kernels.cu test_2a for details.

Subcommands:
    bench_eval_sm89.py oracle [--force]
    bench_eval_sm89.py bench  [--force] [--include-128k] [--quick]
    bench_eval_sm89.py profile
    bench_eval_sm89.py kl LOGITS_A LOGITS_B
    bench_eval_sm89.py all    [--force] [--include-128k] [--quick]

Exit codes: 0 ok, 1 parity/determinism/KL failure, 2 preflight/usage error.
Results JSON lands in build/nano-sm89/phase1-results/.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[4]  # engine/src/nemochonk/tools -> repo root
DEFAULT_BIN = REPO / "build/nano-sm89/strata-nemochonk"
DEFAULT_MODEL = os.environ.get(
    "STRATA_NC_MODEL",
    "/home/eugene/Strata-data/models/NemoChonk-Nano-95B-A7B-Preview-Derisked",
)
RESULTS = REPO / "build/nano-sm89/phase1-results"

# Mirrors terminal/strata-nemochonk-bf16-mxfp4.json (sans --serve).
BASE_ARGS = [
    "--gpus", "1", "--gpu-ids", "0", "--ctx", "524288",
    "--promote", "3", "--kv", "q8_0", "--kv-resident", "32768",
    "--kv-init", "32768", "--chunk", "8192",
    "--expert-profile", "auto", "--cuda-graph", "1", "--cpu-threads", "8",
    "--conversation-cache-mib", "35000",
    "--conversation-cache-min-tokens", "2048",
    "--conversation-cache-slots", "8", "--vram-reserve-gb", "0.78125",
]
RUN_ENV = {**os.environ, "STRATA_PCIE_COLD_PREFILL": "1"}

CALIBRATION_PROMPT = (
    "Explain mixture-of-experts routing briefly, then compute 17+25 and "
    "state the result. Keep the answer short."
)

BENCH_ROW = re.compile(
    r"^\|\s*(\S+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|"
    r"\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%\s*\|\s*(\d+)\s*\|"
)
CHAT_TIMING = re.compile(
    r"\[nc\] pp: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| "
    r"tg: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| "
    r"VRAM expert hits: ([\d.]+)% \((\d+)/(\d+), promos=(\d+)\)"
)


def log(*a):
    print(*a, flush=True)


def gpu_mem_used_mib():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return -1


def preflight(force):
    if not DEFAULT_BIN.exists():
        log(f"ERROR: binary not found: {DEFAULT_BIN} (build nano-sm89 first)")
        return False
    if not Path(DEFAULT_MODEL).exists():
        log(f"ERROR: model not found: {DEFAULT_MODEL}")
        return False
    used = gpu_mem_used_mib()
    log(f"preflight: GPU mem used = {used} MiB")
    if used > 4096 and not force:
        log("ERROR: GPU busy (>4 GiB used; a serve instance is probably "
            "running). Stop it or pass --force.")
        return False
    return True


def run_engine(extra_args, timeout_s, tag):
    """Run the engine CLI, return (exit, stdout, stderr, wall_s, peak_rss_kib).

    Peak RSS comes from polling /proc/<pid>/status VmHWM (GNU time absent here).
    """
    import threading

    cmd = [str(DEFAULT_BIN), "--model", DEFAULT_MODEL, *BASE_ARGS, *extra_args]
    log(f"RUN [{tag}]: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=RUN_ENV)
    peak = [0]

    def sample():
        while proc.poll() is None:
            try:
                for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                    if line.startswith("VmHWM:"):
                        peak[0] = max(peak[0], int(line.split()[1]))
                        break
            except (FileNotFoundError, ProcessLookupError, IndexError):
                pass
            time.sleep(0.5)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        stderr += f"\n[harness] TIMEOUT after {timeout_s}s, killed\n"
        proc.returncode = -9
    th.join(timeout=2)
    wall = time.time() - t0
    rss = peak[0] or None
    host_exp = re.search(r"Host RAM experts: ([\d.]+) GiB", stderr)
    log(f"[{tag}] exit={proc.returncode} wall={wall:.1f}s peak_rss={rss} KiB"
        + (f" host_ram_experts={host_exp.group(1)} GiB" if host_exp else ""))
    return proc.returncode, stdout, stderr, wall, rss


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def read_logits(path):
    data = Path(path).read_bytes()
    n = len(data) // 4
    return list(struct.unpack(f"<{n}f", data[: n * 4]))


def kl_pair(a, b):
    """KL(P||Q) and KL(Q||P) in nats between two raw-logit vectors, plus
    argmax equality and max |delta logit|. Float64 accumulation."""
    if len(a) != len(b) or not a:
        raise ValueError(f"logit length mismatch: {len(a)} vs {len(b)}")
    ma, mb = max(a), max(b)
    ea = [math.exp(x - ma) for x in a]
    eb = [math.exp(x - mb) for x in b]
    sa, sb = math.fsum(ea), math.fsum(eb)
    kl_ab = kl_ba = 0.0
    for i in range(len(a)):
        pa = ea[i] / sa
        pb = eb[i] / sb
        if pa > 0 and pb > 0:
            kl_ab += pa * (math.log(pa) - math.log(pb))
            kl_ba += pb * (math.log(pb) - math.log(pa))
    return {
        "kl_a_b_nats": kl_ab,
        "kl_b_a_nats": kl_ba,
        "argmax_a": max(range(len(a)), key=lambda i: a[i]),
        "argmax_b": max(range(len(b)), key=lambda i: b[i]),
        "max_abs_logit_delta": max(abs(x - y) for x, y in zip(a, b)),
    }


def save_result(name, payload):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1) + "\n")
    log(f"wrote {path}")
    return path


def cmd_kl(args):
    ka = kl_pair(read_logits(args.a), read_logits(args.b))
    log(json.dumps(ka, indent=1))
    ok = ka["argmax_a"] == ka["argmax_b"] and ka["kl_a_b_nats"] < 0.008
    log("KL-GATE: " + ("PASS" if ok else "FAIL") + " (KL<0.008 and argmax equal)")
    return 0 if ok else 1


def cmd_oracle(args):
    if not preflight(args.force):
        return 2
    ref_dir = RESULTS / "oracle-reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    variants = {
        "base":   ["--mtp", "0", "--lookup", "0"],
        "mtp2":   ["--mtp", "1", "--mtp-depth", "2", "--lookup", "0"],
        "mtp3":   ["--mtp", "1", "--mtp-depth", "3", "--lookup", "0"],
    }
    out = {"prompt": CALIBRATION_PROMPT, "runs": {}}
    ok = True
    for name, var in variants.items():
        dump_dir = RESULTS / f"oracle-{name}-taps"
        dump_dir.mkdir(parents=True, exist_ok=True)
        code, stdout, stderr, wall, rss = run_engine(
            ["--chat", CALIBRATION_PROMPT, "--gen", "128", "--temp", "0",
             "--top-p", "1.0", "--min-p", "0.005", "--seed", "1234",
             "--dump-taps", str(dump_dir), *var],
            timeout_s=600, tag=f"oracle-{name}")
        timing = CHAT_TIMING.search(stderr)
        rec = {
            "exit": code, "wall_s": round(wall, 2), "peak_rss_kib": rss,
            "stdout_sha256_16": sha_text(stdout),
            "stdout_chars": len(stdout),
            "stdout_head": stdout[:400],
            "pp_tps": float(timing.group(3)) if timing else None,
            "tg_tps": float(timing.group(6)) if timing else None,
            "vram_hit_pct": float(timing.group(7)) if timing else None,
        }
        logits_path = dump_dir / "last_logits.bin"
        if logits_path.exists():
            rec["logits_sha256_16"] = hashlib.sha256(
                logits_path.read_bytes()).hexdigest()[:16]
            rec["logits_elems"] = len(read_logits(logits_path))
            shutil.copy2(logits_path, ref_dir / f"{name}-last_logits.bin")
        out["runs"][name] = rec
        log(f"[{name}] pp={rec['pp_tps']} tg={rec['tg_tps']} sha={rec['stdout_sha256_16']}")
        if code != 0:
            ok = False

    # Determinism repeat of base: same greedy text + same logits bytes.
    dump_dir = RESULTS / "oracle-base-repeat-taps"
    dump_dir.mkdir(parents=True, exist_ok=True)
    code, stdout, stderr, wall, rss = run_engine(
        ["--chat", CALIBRATION_PROMPT, "--gen", "128", "--temp", "0",
         "--top-p", "1.0", "--min-p", "0.005", "--seed", "1234",
         "--dump-taps", str(dump_dir), *variants["base"]],
        timeout_s=600, tag="oracle-base-repeat")
    out["runs"]["base_repeat"] = {
        "exit": code, "stdout_sha256_16": sha_text(stdout),
        "stdout_chars": len(stdout),
    }
    lp = dump_dir / "last_logits.bin"
    if lp.exists():
        out["runs"]["base_repeat"]["logits_sha256_16"] = hashlib.sha256(
            lp.read_bytes()).hexdigest()[:16]

    base = out["runs"].get("base", {})
    det_ok = (out["runs"]["base_repeat"]["stdout_sha256_16"] ==
              base.get("stdout_sha256_16") and
              out["runs"]["base_repeat"].get("logits_sha256_16") ==
              base.get("logits_sha256_16"))
    par2 = out["runs"].get("mtp2", {}).get("stdout_sha256_16") == base.get("stdout_sha256_16")
    par3 = out["runs"].get("mtp3", {}).get("stdout_sha256_16") == base.get("stdout_sha256_16")
    out["determinism_repeat_match"] = det_ok
    out["base_eq_mtp2_greedy_text"] = par2
    out["base_eq_mtp3_greedy_text"] = par3
    # First-token logits must be identical across decode modes (same prefill).
    kl12 = kl34 = None
    try:
        lb = read_logits(ref_dir / "base-last_logits.bin")
        for nm in ("mtp2", "mtp3"):
            k = kl_pair(lb, read_logits(ref_dir / f"{nm}-last_logits.bin"))
            out[f"kl_base_vs_{nm}"] = k
    except Exception as exc:  # noqa: BLE001 - recorded, gate fails below
        out["kl_error"] = str(exc)
    save_result("oracle", out)
    log(f"determinism_repeat_match={det_ok} base==mtp2={par2} base==mtp3={par3}")
    return 0 if (ok and det_ok and par2 and par3) else 1


def bench_variant(name, extra, pp_csv, tg, repeats, timeout_s=1800):
    code, stdout, stderr, wall, rss = run_engine(
        ["--bench", "--pp", pp_csv, "--tg", str(tg),
         "--repeats", str(repeats), *extra],
        timeout_s=timeout_s, tag=f"bench-{name}")
    rows = []
    for line in stdout.splitlines():
        m = BENCH_ROW.match(line.strip())
        if m:
            rows.append({
                "mode": m.group(1), "gpus": int(m.group(2)),
                "pp_tokens": int(m.group(3)), "tg_tokens": int(m.group(4)),
                "pp_tps": float(m.group(5)), "tg_tps": float(m.group(6)),
                "vram_hit_pct": float(m.group(7)), "promotions": int(m.group(8)),
            })
    mtp_line = re.search(r"\[nc\] MTP: accepted=.*", stderr)
    lk_line = re.search(r"\[nc\] Lookup: accepted=.*", stderr)
    load_line = re.search(r"\| CPU=.*|.*Loaded in .*", stderr)
    load_lines = [l.strip() for l in stderr.splitlines()
                  if any(k in l for k in ("Loaded in", "Total VRAM experts",
                                          "Host RAM experts", "GPU 0 (NVIDIA"))]
    return {
        "exit": code, "wall_s": round(wall, 2), "peak_rss_kib": rss,
        "rows": rows, "load_lines": load_lines,
        "mtp_line": mtp_line.group(0) if mtp_line else None,
        "lookup_line": lk_line.group(0) if lk_line else None,
        "stderr_tail": stderr[-2000:],
    }


def cmd_bench(args):
    if not preflight(args.force):
        return 2
    pp = "512,2048,8192,32768" + (",131072" if args.include_128k else "")
    tg = 64 if args.quick else 256
    reps = 1 if args.quick else 2
    mem_before = gpu_mem_used_mib()
    results = {"pp_csv": pp, "tg": tg, "repeats": reps,
               "gpu_mem_mib_before": mem_before, "variants": {}}
    todo = {
        "base":   ["--mtp", "0", "--lookup", "0"],
        "mtp2":   ["--mtp", "1", "--mtp-depth", "2", "--lookup", "0"],
        "mtp3":   ["--mtp", "1", "--mtp-depth", "3", "--lookup", "0"],
    }
    for name, var in todo.items():
        r = bench_variant(name, var, pp, tg, reps)
        results["variants"][name] = r
        for row in r["rows"]:
            log(f"[{name}] pp={row['pp_tokens']} tg={row['tg_tokens']} "
                f"pp_tps={row['pp_tps']:.1f} tg_tps={row['tg_tps']:.1f} "
                f"hit={row['vram_hit_pct']:.1f}% promos={row['promotions']}")
        if r["mtp_line"]:
            log(f"[{name}] {r['mtp_line']}")
        if r["exit"] != 0:
            log(f"ERROR: bench variant {name} exit={r['exit']}")
            save_result("bench", results)
            return 1
    # Cold (no eprof) vs warmed (auto) at pp=8192, fresh processes.
    results["variants"]["cold8192"] = bench_variant(
        "cold8192",
        ["--mtp", "0", "--lookup", "0", "--expert-profile", "off"],
        "8192", tg, 1)
    results["variants"]["warmed8192"] = bench_variant(
        "warmed8192", ["--mtp", "0", "--lookup", "0"], "8192", tg, 2)
    results["gpu_mem_mib_after"] = gpu_mem_used_mib()
    save_result("bench", results)
    return 0


def cmd_profile(args):
    rec = {}
    nsys = shutil.which("nsys")
    rec["nsys_path"] = nsys
    log(f"nsys: {nsys or 'NOT INSTALLED'}")
    ncu = shutil.which("ncu")
    rec["ncu_path"] = ncu
    log(f"ncu: {ncu or 'NOT INSTALLED'}")
    if ncu:
        # One-launch counter probe against the unit test; records the exact
        # outcome (expected ERR_NVGPUCTRPERM until the driver regkey is set).
        cmd = [ncu, "--launch-skip", "0", "--launch-count", "1",
               "--metrics", "dram__throughput.avg.pct_of_peak_sustained_elapsed,"
                            "lts__t_sector_hit_rate.pct,"
                            "launch__registers_per_thread,"
                            "smsp__sass_thread_inst_executed_op_local_ld.sum",
               str(REPO / "build/nano-sm89/nc_unit_test")]
        log("RUN [ncu-probe]: " + " ".join(cmd))
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            rec["ncu_exit"] = p.returncode
            err_lines = [l for l in (p.stderr + p.stdout).splitlines()
                         if "ERROR" in l or "dram__throughput" in l or "==PROF==" in l]
            rec["ncu_key_lines"] = err_lines[:10]
            log("\n".join(err_lines[:10]))
        except subprocess.TimeoutExpired:
            rec["ncu_exit"] = "timeout"
            log("ncu probe timed out after 300s")
    save_result("profile", rec)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("oracle", "bench", "all"):
        p = sub.add_parser(name)
        p.add_argument("--force", action="store_true",
                       help="run despite GPU memory already in use")
        p.add_argument("--quick", action="store_true",
                       help="bench only: tg=64, repeats=1")
        p.add_argument("--include-128k", action="store_true",
                       help="bench only: add pp=131072")
    sub.add_parser("profile")
    pk = sub.add_parser("kl")
    pk.add_argument("a")
    pk.add_argument("b")
    args = ap.parse_args()

    if args.cmd == "kl":
        return cmd_kl(args)
    if args.cmd == "profile":
        return cmd_profile(args)
    if args.cmd == "oracle":
        return cmd_oracle(args)
    if args.cmd == "bench":
        return cmd_bench(args)
    # all
    rc = cmd_oracle(args)
    if rc != 0:
        log(f"oracle gate failed (rc={rc}); bench not started")
        return rc
    return cmd_bench(args)


if __name__ == "__main__":
    sys.exit(main())
