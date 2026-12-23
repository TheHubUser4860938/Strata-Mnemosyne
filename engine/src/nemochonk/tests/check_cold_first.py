"""GPU integration check: prefetching a single cold batch must not skip its compute.

Run with a local Nano safetensors model on a 24 GiB RTX 4090:
    python check_cold_first.py /path/to/strata-nemochonk /path/to/model
"""
import argparse
import os
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model")
    args = parser.parse_args()
    env = dict(os.environ, STRATA_PCIE_COLD_PREFILL="1", STRATA_NC_PROFILE="1",
               STRATA_NC_SM89_DENSE_Q8="0", STRATA_NC_SM89_DENSE_Q8_HEAD="0",
               STRATA_NC_SM89_GDP_Q8="0", STRATA_NC_SM89_IDX_FP8="0",
               STRATA_NC_SM89_COLD_FIRST="1", STRATA_NC_SM89_PCIE_MIN_EXP_TOKS="8")
    cmd = [args.engine, "--model", args.model, "--ctx", "1048576", "--chunk", "32768",
           "--kv", "q8_0", "--kv-resident", "32768", "--kv-init", "32768",
           "--mtp", "0", "--lookup", "0", "--cpu-threads", "7", "--cuda-graph", "0",
           "--vram-reserve-gb", "1.9", "--expert-profile", "off", "--promote", "3",
           "--bench", "--pp", "64,128,1024", "--tg", "1", "--repeats", "1"]
    result = subprocess.run(cmd, env=env, text=True, stderr=subprocess.PIPE, timeout=180)
    print(result.stderr)
    result.check_returncode()
    if "dense_q8=0 head=0 idx_fp8=0" not in result.stderr or "gdpq8=off" not in result.stderr:
        raise SystemExit("Expected native weights, not optional Q8 conversion")
    if "coldfirst=1 " not in result.stderr:
        raise SystemExit("Cold-first path not enabled")
    active = re.findall(r"dispatch phase=pp .*?cold_first=(\d+)", result.stderr)
    if len(active) != 3 or any(int(n) == 0 for n in active):
        raise SystemExit("Missing cold-first dispatch; a startup switch is not proof of use")
    rows = re.findall(r"pp-dispatch: .*?PCIe cold (\d+) experts .*?coldH2D(\d+) coldK(\d+)\]", result.stderr)
    if len(rows) != 3 or "PROFILE WARNING" in result.stderr:
        raise SystemExit("Incomplete stage counters")
    for length, (experts, copies, kernels) in zip((64, 128, 1024), rows):
        if not int(experts) or not int(copies):
            raise SystemExit(f"pp={length}: no measured cold transfers; test inconclusive")
        if not int(kernels):
            raise SystemExit(f"pp={length}: staged {experts} experts but recorded no cold compute")


if __name__ == "__main__":
    main()
