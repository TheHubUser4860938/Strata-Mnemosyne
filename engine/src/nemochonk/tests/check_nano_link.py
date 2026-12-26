#!/usr/bin/env python3
"""Check exact Nano link symbols with nm -C only; inputs are never executed.
Usage: python3 -B check_nano_link.py NM CLIENT_OBJECT PROBE_BINARY (all absolute).
Client must demand each function once as U and each global once as U; probe must
define each function once as T with the identical signature and each global as B.
Exact means qualified(balanced-args) ending at the final character: bare, wrong
namespace, prefixed, renamed, overloaded or clone forms never count (local t
clones are not global demands/definitions). Legacy whole-engine names fail.
Requires unstripped, non-LTO Linux ELF and GNU nm -C; stripped/LTO fails closed.
"""
import re
import subprocess
import sys
from pathlib import Path

# The diagnostic client must use both numerical contracts. These
# declarations have unique non-inline providers in an unstripped build.
_LEAVES = """nc_embed_to_wide_streams nc_wide_read_rmsnorm nc_wide_write
nc_bf16_linear nc_split_6_bf16 nc_gdp_conv1d_silu_qkv nc_gdp_recurrence
nc_gdp_o_norm_gated nc_clamped_relu2_inplace launch_decode_bf16 launch_relayout_s8
pp_trunk_init pp_trunk_ready launch_pp_gemm_bf16 reserve_gdp_halo launch_gdp_prefill_fused
nc_mqa_prefill_whole_row nc_layernorm_bf16 nc_idx_k_cache_append nc_kv_cache_append
nc_split_5_bf16 nc_moe_router_topk nc_bf16_linear_f32
nc_mxfp4_experts_gpu_grouped nc_add_f32 nc_rmsnorm_bf16 nc_rmsnorm_f32_to_bf16
launch_expert_prep launch_expert_pairs launch_expert_combine set_expert_rows
set_gguf_iq_experts dm_init_slots dm_set_global gemv_dm_supported launch_gemv_dm_f32
launch_wide_step launch_mqa_prefill_whole_row launch_gemv_dm_bf16
nc_gdp_t1_fused nc_mqa_attention nc_mxfp4_experts_gpu_batched
CpuMxfp4Pool::run_groups load_model_plan""".split()
_FUNCTIONS = tuple(("strata::nemochonk::" if n.startswith(("nc_", "Cpu", "load_")) else "ncx::") + n for n in _LEAVES)
_GLOBALS = ("ncx::g_probe", "ncx::g_expert_i8", "ncx::g_expert_mode", "ncx::g_trunk_dp")
_LEGACY = ("NcEngine::", "(anonymous namespace)::Engine::", "ncx::Engine::")
_NM_RE = re.compile(r"^\s*(?:[0-9a-fA-F]+\s+)?([A-Za-z])\s+(\S.*)$")


def parse_nm(text):
    out = []
    for line in text.splitlines():
        match = _NM_RE.match(line) if line.strip() and not line.rstrip().endswith(":") else None
        if match:
            out.append((match.group(1), match.group(2).strip()))
    return out


def is_exact(name, qualified):
    if "[clone" in name or not name.startswith(qualified + "("):
        return False
    depth = 0
    for i in range(len(qualified), len(name)):
        if name[i] == "(":
            depth += 1
        elif name[i] == ")":
            depth -= 1
            if depth == 0:
                return i == len(name) - 1
            if depth < 0:
                return False
    return False


def has_clone(symbols, typ, qualified):
    return any(t == typ and "[clone" in n and n.startswith(qualified + "(") for t, n in symbols)


def check(client, probe):
    failures = []
    for role, symbols in (("client object", client), ("probe binary", probe)):
        for bad in _LEGACY:
            if any(bad in name for _typ, name in symbols):
                failures.append(f"legacy symbol in {role}: {bad}")
    for qualified in _FUNCTIONS:
        if has_clone(client, "U", qualified) or has_clone(probe, "T", qualified):
            failures.append(f"clone form is not an exact signature: {qualified}")
            continue
        demanded = [n for t, n in client if t == "U" and is_exact(n, qualified)]
        defined = [n for t, n in probe if t == "T" and is_exact(n, qualified)]
        if len(demanded) != 1:
            failures.append(f"expected exactly one U demand in client object: {qualified} (found {len(demanded)})")
        elif len(defined) != 1:
            failures.append(f"expected exactly one T definition in probe binary: {qualified} (found {len(defined)})")
        elif demanded != defined:
            failures.append(f"signature mismatch (client U != probe T): {qualified}")
    for qualified in _GLOBALS:
        demands = sum(1 for t, n in client if t == "U" and n == qualified)
        defined = sum(1 for t, n in probe if t == "B" and n == qualified)
        if demands != 1 or defined != 1:
            failures.append(f"expected one U demand and one B definition for global {qualified} (U={demands}, B={defined})")
    return failures


def run_nm(nm, path, role):
    try:
        result = subprocess.run([str(nm), "-C", str(path)], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return None, f"nm -C timed out for {role}: {path}"
    except OSError as exc:
        return None, f"cannot run nm for {role}: {exc.strerror or exc}"
    if result.returncode:
        lines = (result.stderr or result.stdout).strip().splitlines()
        detail = lines[0][:200] if lines else "no output"
        return None, f"nm -C failed for {role} (exit {result.returncode}): {detail}"
    return parse_nm(result.stdout), None


def main(argv):
    if len(argv) != 4 or not all(Path(arg).is_absolute() for arg in argv[1:]):
        print("usage: check_nano_link.py NM CLIENT_OBJECT PROBE_BINARY (absolute paths)", file=sys.stderr)
        return 2
    nm, client_path, probe_path = (Path(arg) for arg in argv[1:])
    failures = [f"missing {role}: {path}" for role, path in
                (("nm", nm), ("client object", client_path), ("probe binary", probe_path)) if not path.is_file()]
    client = probe = None
    if not failures:
        client, error = run_nm(nm, client_path, "client object")
        if error:
            failures.append(error)
        probe, error = run_nm(nm, probe_path, "probe binary")
        if error:
            failures.append(error)
    if not failures:
        failures = check(client, probe)
    if failures:
        print("\n".join(f"FAIL {failure}" for failure in failures), file=sys.stderr)
        return 1
    print(f"PASS {len(_FUNCTIONS)} functions + {len(_GLOBALS)} globals; no legacy engine symbols")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
