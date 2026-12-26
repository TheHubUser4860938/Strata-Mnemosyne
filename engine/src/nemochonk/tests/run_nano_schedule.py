#!/usr/bin/env python3
"""Metadata-only sparse fixtures for Nano prefill schedule tests.
Usage: python3 -B run_nano_schedule.py /absolute/path/to/test_exe
Payloads are sparse zero holes. The temporary directory is always removed.
"""
import ctypes
import itertools
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
HIDDEN, VOCAB, DENSE, HEADS, DG = 3072, 262144, 12288, 24, 1536
PROJ_KEYS = ["wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"]
LANES = [3072, 9216, 4608, 1536, 24, 72]
CONV_KEYS = ["q_conv1d", "k_conv1d", "v_conv1d"]
EXPERT_H, EXPERT_L, VBYTES, SBYTES = 4096, 768, 4096 * 768 // 2, 4096 * 768 // 32
SLAB, N_EXPERTS = 2 * (VBYTES + SBYTES), 28 * 512
MAX_ALLOCATED, MAX_FILE_SIZE = 32 << 20, 60 << 30
PROBE_SIZE, PROBE_MAX_ALLOCATED = 8 << 20, 1 << 20
MIXERS = [i for i, c in enumerate(PATTERN) if c in "M*"]
SLOTS = [i for i, c in enumerate(PATTERN) if i + 1 < len(PATTERN) and PATTERN[i + 1] == "E"]
LAYER_IDS = [i for i, c in enumerate(PATTERN) if c != "E"]
if (len(PATTERN), len(LAYER_IDS), len(SLOTS), PATTERN.count("*"), PATTERN.count("-")) != (72, 44, 28, 8, 4):
    raise ValueError("synthetic pattern shape counts changed")


def tbytes(dtype, shape):
    return math.prod(shape) * (4 if dtype == "F32" else 2 if dtype == "BF16" else 1)


def logical_slots():
    slots = []

    def add(name, shape, dtype="BF16"):
        slots.append((name, dtype, shape))

    def conn(base):
        add(base + "_norm.weight", [HIDDEN])
        add(base + "_connection.reader.read_logit", [3])
        add(base + "_connection.writer.write_logit", [3])
        add(base + "_connection.writer.discount.retention_logit", [3])

    add("tok_embeddings.weight", [VOCAB, HIDDEN])
    for lid in LAYER_IDS:
        base = f"layers.{lid}."
        if PATTERN[lid] == "-":
            conn(base + "ffn")
            add(base + "ffn.ffn.w1.weight", [DENSE, HIDDEN])
            add(base + "ffn.ffn.w2.weight", [HIDDEN, DENSE])
            continue
        conn(base + "attention")
        attention = base + "attention."
        if PATTERN[lid] == "M":
            for index, key in enumerate(PROJ_KEYS):
                add(attention + f"{key}.weight", [LANES[index], HIDDEN])
            for index, key in enumerate(CONV_KEYS):
                add(attention + f"{key}.weight", [LANES[index], 4])
            add(attention + "decay.A_log", [HEADS])
            add(attention + "decay.dt_bias", [HEADS])
            add(attention + "o_norm.weight", [DG])
            add(attention + "wo.weight", [HIDDEN, DG])
        else:
            add(attention + "wq.weight", [4096, HIDDEN])
            add(attention + "wk.weight", [256, HIDDEN])
            add(attention + "wv.weight", [256, HIDDEN])
            add(attention + "wo.weight", [HIDDEN, 4096])
            indexer = attention + "indexer."
            for tail, shape in (
                ("wq_b.weight", [512, HIDDEN]), ("wk.weight", [128, HIDDEN]),
                ("weights_proj.weight", [4, HIDDEN]), ("q_input_norm.weight", [HIDDEN]),
                ("q_input_norm.bias", [HIDDEN]), ("k_norm.weight", [128]), ("k_norm.bias", [128]),
            ):
                add(indexer + tail, shape)
        if lid in SLOTS:
            conn(base + "ffn")
            for tail, shape, dtype in (
                ("shortcut_moe_reader.read_logit", [3], "BF16"), ("shortcut_moe_pre_norm.weight", [HIDDEN], "BF16"),
                ("gate.weight", [512, HIDDEN], "BF16"), ("router_biases", [512], "F32"),
                ("routed_expert_down_proj.weight", [768, HIDDEN], "BF16"), ("routed_expert_up_proj.weight", [HIDDEN, 768], "BF16"),
                ("routed_expert_norm.weight", [768], "BF16"), ("shared_experts.w1.weight", [4096, HIDDEN], "BF16"),
                ("shared_experts.w2.weight", [HIDDEN, 4096], "BF16"),
            ):
                add(base + tail, shape, dtype)
    add("norm.weight", [HIDDEN])
    add("wide_residual_readout.read_logit", [3])
    add("output.weight", [VOCAB, HIDDEN])
    return slots


def physical_lists(slots):
    proj_by_layer = {lid: [f"layers.{lid}.attention.{k}.weight" for k in PROJ_KEYS] for lid in MIXERS if PATTERN[lid] == "M"}
    conv_by_layer = {lid: [f"layers.{lid}.attention.{k}.weight" for k in CONV_KEYS] for lid in MIXERS if PATTERN[lid] == "M"}
    first_proj = {keys[0]: lid for lid, keys in proj_by_layer.items()}
    first_conv = {keys[0]: lid for lid, keys in conv_by_layer.items()}
    skip = {name for keys in proj_by_layer.values() for name in keys[1:]}
    skip.update(name for keys in conv_by_layer.values() for name in keys[1:])
    pk = []
    for name, dtype, shape in slots:
        if name in first_proj:
            pk.append((f"layers.{first_proj[name]}.attention.w_gdp_in.weight", "BF16", [sum(LANES), HIDDEN]))
        elif name in first_conv:
            pk.append((f"layers.{first_conv[name]}.attention.w_conv1d.weight", "BF16", [sum(LANES[:3]), 4]))
        elif name not in skip:
            pk.append((name, dtype, shape))
    return slots, pk


def zstd_compress(data):
    lib = ctypes.CDLL("libzstd.so.1")
    lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.ZSTD_compress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_int
    lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
    lib.ZSTD_getErrorName.restype = ctypes.c_char_p
    cap = lib.ZSTD_compressBound(len(data))
    if cap == 0 or lib.ZSTD_isError(cap):
        raise OSError(lib.ZSTD_getErrorName(cap).decode() if cap and lib.ZSTD_isError(cap) else "ZSTD_compressBound returned 0")
    dst = ctypes.create_string_buffer(cap)
    src = ctypes.create_string_buffer(data, len(data))
    n = lib.ZSTD_compress(dst, cap, src, len(data), 1)
    if lib.ZSTD_isError(n):
        raise OSError(lib.ZSTD_getErrorName(n).decode())
    return dst.raw[:n]


def pwrite_checked(fd, data, off, label):
    if os.pwrite(fd, data, off) != len(data):
        raise OSError(f"short pwrite {label} off={off} want={len(data)}")


def sparse_probe(root):
    fd = os.open(root / ".sparse-probe", os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.ftruncate(fd, PROBE_SIZE)
        allocated = os.fstat(fd).st_blocks * 512
        if allocated > PROBE_MAX_ALLOCATED:
            raise OSError(f"sparse probe allocated {allocated} bytes")
        if os.pread(fd, 8, PROBE_SIZE - 8) != b"\x00" * 8:
            raise OSError("sparse probe hole does not read as zero")
    finally:
        os.close(fd)
        (root / ".sparse-probe").unlink(missing_ok=True)


def build(root):
    slots = logical_slots()
    st_phys, pk_phys = physical_lists(slots)
    pk_rel = {}
    pk_cur = 0
    for name, dtype, shape in pk_phys:
        pk_rel[name] = pk_cur
        pk_cur += tbytes(dtype, shape)
    pk_trunk = pk_cur
    exp_specs = []
    for slot in SLOTS:
        for expert in range(512):
            prefix = f"layers.{slot}.experts.{expert}."
            exp_specs.append((prefix + "w1.weight", "U8", [EXPERT_H, EXPERT_L // 2]))
            exp_specs.append((prefix + "w1.weight_scale", "U8", [EXPERT_H, EXPERT_L // 32]))
            exp_specs.append((prefix + "w2.weight", "U8", [EXPERT_L, EXPERT_H // 2]))
            exp_specs.append((prefix + "w2.weight_scale", "U8", [EXPERT_L, EXPERT_H // 32]))
    entries = {}
    rel = 0
    for name, dtype, shape in itertools.chain(st_phys, exp_specs):
        entries[name] = {"dtype": dtype, "shape": shape, "data_offsets": [rel, rel + tbytes(dtype, shape)]}
        rel += tbytes(dtype, shape)
    header_json = json.dumps(entries, separators=(",", ":")).encode()
    st_size = 8 + len(header_json) + rel
    trunk_entries = [
        {"name": name, "format": dtype, "shape": shape, "offset": pk_rel[name], "bytes": tbytes(dtype, shape)}
        for name, dtype, shape in pk_phys
    ]
    manifest = {
        "architecture": "nemochonk_mistral5_nano_95b_a7b", "all_megatron_layer_ids": LAYER_IDS,
        "moe_layer_ids": SLOTS, "num_experts_per_layer": 512, "trunk_tensors": trunk_entries,
    }
    frame = zstd_compress(json.dumps(manifest, separators=(",", ":")).encode())
    sec0_off, sec0_len = 4096, len(frame)
    sec1_off = (sec0_off + sec0_len + 7) & ~7
    sec2_off, sec2_len = sec1_off + pk_trunk, 0
    sec3_off, sec3_len = sec2_off, N_EXPERTS * 32
    sec4_off, sec4_len = sec3_off + sec3_len, N_EXPERTS * SLAB
    sec5_off, sec5_len = sec4_off + sec4_len, 0
    pk_size = sec5_off
    if st_size >= MAX_FILE_SIZE or pk_size >= MAX_FILE_SIZE:
        raise OSError(f"logical file size ST={st_size} PK={pk_size} limit={MAX_FILE_SIZE}")
    st_dir = root / "st"
    pk_dir = root / "pk"
    st_dir.mkdir()
    pk_dir.mkdir()
    st_path = st_dir / "model-00001-of-00001.safetensors"
    pk_path = pk_dir / "model.strata"
    params_path = st_dir / "params.json"
    params = {
        "n_layers": 72, "hybrid_layer_pattern": PATTERN, "dim": HIDDEN, "vocab_size": VOCAB,
        "moe": {"num_experts": 512, "num_experts_per_tok": 10,
                "expert_hidden_dim": EXPERT_H, "expert_latent_dim": EXPERT_L},
    }
    with open(params_path, "xb") as f:
        f.write((json.dumps(params, indent=2) + "\n").encode())
    head = bytearray(0x20 + 64 * 6)
    head[0:8] = b"STRATA\x00\x01"
    struct.pack_into("<H", head, 12, 1)
    struct.pack_into("<H", head, 14, 6)
    struct.pack_into("<Q", head, 16, 32)
    sections = [
        (sec0_off, sec0_len), (sec1_off, pk_trunk), (sec2_off, sec2_len),
        (sec3_off, sec3_len), (sec4_off, sec4_len), (sec5_off, sec5_len),
    ]
    for i, (off, ln) in enumerate(sections):
        struct.pack_into("<Q", head, 0x20 + 64 * i, off)
        struct.pack_into("<Q", head, 0x20 + 64 * i + 8, ln)
    directory = bytearray(sec3_len)
    for i in range(N_EXPERTS):
        struct.pack_into("<HBBHHQIIII", directory, i * 32, 0, 9, 9, 0, 3, i * SLAB, SLAB, SLAB // 2, SLAB // 2, SLAB // 2)
    st_fd = pk_fd = None
    try:
        st_fd = os.open(st_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        pk_fd = os.open(pk_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.ftruncate(st_fd, st_size)
        os.ftruncate(pk_fd, pk_size)
        pwrite_checked(st_fd, struct.pack("<Q", len(header_json)) + header_json, 0, "st")
        pwrite_checked(pk_fd, bytes(head), 0, "pk")
        pwrite_checked(pk_fd, frame, sec0_off, "pk")
        pwrite_checked(pk_fd, bytes(directory), sec3_off, "pk")
    finally:
        if st_fd is not None:
            os.close(st_fd)
        if pk_fd is not None:
            os.close(pk_fd)
    allocated = sum(path.stat().st_blocks * 512 for path in (st_path, pk_path, params_path))
    if allocated >= MAX_ALLOCATED:
        raise OSError(f"allocated {allocated} bytes >= {MAX_ALLOCATED}")
    return st_dir, pk_path


def main(argv):
    if len(argv) != 2:
        print("usage: python3 -B run_nano_schedule.py /absolute/path/to/test_exe", file=sys.stderr)
        return 2
    exe = Path(argv[1])
    exe_ok = exe.is_absolute() and exe.is_file() and os.access(exe, os.X_OK)
    linux64_ok = sys.platform == "linux" and struct.calcsize("P") == 8
    if not exe_ok or not linux64_ok:
        print(f"requires an absolute executable file on Linux 64-bit: {exe}", file=sys.stderr)
        return 2
    try:
        with tempfile.TemporaryDirectory(prefix="nano-schedule-") as td:
            root = Path(td)
            if any(root.iterdir()):
                raise OSError("temporary directory is not fresh")
            sparse_probe(root)
            st_dir, pk_path = build(root)
            rc = subprocess.run([str(exe), str(st_dir), str(pk_path)]).returncode
            if rc < 0:
                return 128 - rc
            return rc
    except (OSError, RuntimeError, struct.error, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
