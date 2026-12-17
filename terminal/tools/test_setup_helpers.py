import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_control import helper_config as hc


def test_merge_defaults_fills_blocks():
    out = hc.merge_defaults({"memory": {"dir": "/tmp/m"}})
    assert out["memory"]["recall_limit"] == 96
    assert out["embedder"]["name"] == "embeddinggemma-2"
    assert out["embedder"]["inter_op_num_threads"] == 1
    assert "decision_model" not in out          # absent stays absent at load


def test_fp16_refused_by_name():
    try:
        hc.merge_defaults({"embedder": {"quantization": "fp16"}})
        assert False, "fp16 must raise"
    except ValueError as e:
        assert "fp16" in str(e)


def test_legacy_nested_embedder_and_threads_alias():
    out = hc.merge_defaults({"memory": {"embedder": {"dir": "/x/embeddinggemma-2", "threads": 7}}})
    assert out["embedder"]["dir"] == "/x/embeddinggemma-2"
    assert out["embedder"]["intra_op_num_threads"] <= 4


def test_enabled_false_never_overridden():
    b = hc.helper_blocks("/data", weights_ok=True, prev={"decision_model": {"enabled": False}})
    assert b["decision_model"]["enabled"] is False


def test_decision_auto_platforms():
    assert hc.decision_auto(True, machine="x86_64", system="Linux") is True
    assert hc.decision_auto(True, machine="arm64", system="Darwin") is False
    assert hc.decision_auto(False, machine="x86_64", system="Linux") is False
    assert hc.decision_auto(True, ram_bytes=1 << 30, machine="x86_64", system="Linux") is False


def test_helper_blocks_complete(tmp_path):
    b = hc.helper_blocks(tmp_path, weights_ok=False)
    for k in ("memory", "embedder", "decision_model"):
        assert isinstance(b[k], dict) and b[k]
    assert b["decision_model"]["enabled"] is False   # no weights -> off, setup still succeeds
