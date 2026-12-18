"""arc-controller tests (arc-decide executive around the primary LLM, Phases 1-4).

Spec section A: one batched call per decision point, 5-level scores never
called, dedup contradiction cases, standalone expansion, short-fact rerank +
abstention, effort mapping, prefix-cache invariance. No ONNX in the pool:
counting fakes stand in for the decider.
"""
import pathlib
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from serve import decision as D
from serve import memory as M


class CountingDecider:
    """State-aware fake: records every decide() call, answers from dictionaries."""

    def __init__(self, nouls=None, scores=None, choices=None, fits=None, relevant_fn=None):
        self.nouls = nouls or {}
        self.scores = scores or {}
        self.choices = choices or {}
        self.fits = fits or {}
        self.relevant_fn = relevant_fn
        self.calls = []

    def decide(self, state, questions, foreground=True):
        self.calls.append((state, dict(questions)))
        out = {}
        for name, q in questions.items():
            t = q.get("type", "noul")
            if t == "noul":
                if name == "relevant" and self.relevant_fn is not None:
                    out[name] = {"type": "noul", "noul": float(self.relevant_fn(state))}
                else:
                    out[name] = {"type": "noul", "noul": float(self.nouls.get(name, 0.1))}
            elif t == "score":
                out[name] = {"type": "score", "score": float(self.scores.get(name, 1.0)),
                             "confidence": 0.8, "legend": {}, "probabilities": {}}
            else:
                crit = list((q.get("criteria") or {"x": "1"}).keys())
                choice = self.choices.get(name, crit[0])
                out[name] = {"type": "choice", "choice": choice, "confidence": 0.8,
                             "probabilities": {choice: 0.8},
                             "fits": dict(self.fits.get(name, {}))}
        return out


def svc(decider, **cfg_over):
    cfg = {"enabled": True, "dir": "/nonexistent-decisions", "pre_turn_batch_enabled": True}
    cfg.update(cfg_over)
    s = D.DecisionService(cfg, decider_factory=lambda p, threads, low_memory: decider)
    s.weights_ok = lambda: True
    return s


class TestBatchAndGuards(unittest.TestCase):
    def test_pre_turn_is_one_batched_call_with_all_keys(self):
        dec = CountingDecider(nouls={"needs_retrieval": 0.9, "standalone": 0.9,
                                     "needs_code": 0.1, "needs_math": 0.1},
                              scores={"complexity": 0.2, "reasoning_effort": 0.4})
        s = svc(dec)
        pre = s.pre_turn("recommend editing resources?", "ctx", shelves=["USR", "TECH"],
                         tools=["memory_search"], tool_groups=["memory"], modes=["dev"])
        self.assertEqual(len(dec.calls), 1)   # one encoded state, one call
        _, questions = dec.calls[0]
        for k in ("needs_retrieval", "needs_code", "standalone", "question_type",
                  "request_kind", "task_type", "complexity", "reasoning_effort",
                  "needs_math", "long_output", "creative", "needs_tool",
                  "pref_recall", "route_shelf", "load_tool:memory_search",
                  "load_group:memory", "branch"):
            self.assertIn(k, questions, k)
        self.assertTrue(pre["retrieve"])
        self.assertEqual(pre["track"], "text")
        self.assertIn(pre["effort"], ("low", "high", "max"))

    def test_five_level_score_never_reaches_decider(self):
        dec = CountingDecider()
        s = svc(dec)
        with self.assertRaises(ValueError):
            s.ask({"m": "hi"}, {"bad": {"type": "score", "criteria": ["a", "b", "c", "d", "e"]}})
        self.assertEqual(dec.calls, [])
        self.assertIsNone(s.score("bad", {"m": "hi"}))  # canonical missing -> tools fail open

    def test_preference_recall_triggers_below_needs_retrieval_cut(self):
        dec = CountingDecider(nouls={"needs_retrieval": 0.1, "pref_recall": 0.9})
        pre = svc(dec).pre_turn("recommend resources for video editing", "")
        self.assertTrue(pre["retrieve"])   # 0.1 < 0.3 cut, pref check carries it


class TestEffortAndQuery(unittest.TestCase):
    def test_map_effort_levels(self):
        self.assertEqual(D.map_effort(reasoning=0.2, complexity=0.1, needs_code=0.1), "low")
        self.assertEqual(D.map_effort(reasoning=1.8, complexity=1.0), "high")
        self.assertEqual(D.map_effort(needs_code=0.9), "high")
        self.assertEqual(D.map_effort(needs_math=0.9), "max")
        self.assertEqual(D.map_effort(complexity=1.9), "max")
        self.assertEqual(D.map_effort(), "low")   # dead instrument never escalates

    def test_mistral_sampling_always_explicit(self):
        got = D.mistral_sampling("low")
        self.assertEqual(got, {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005,
                               "reasoning_effort": "low"})
        self.assertEqual(D.mistral_sampling()["reasoning_effort"], "high")
        self.assertEqual(D.mistral_sampling("bogus")["reasoning_effort"], "high")

    def test_resolve_query_standalone_rules(self):
        self.assertEqual(D.resolve_query("what about the second one?", ["kestrels named Pillow"], 0.9),
                         "what about the second one?")
        got = D.resolve_query("what about the second one?", ["kestrels named Pillow", "about kestrels"], 0.1)
        self.assertIn("Pillow", got)
        self.assertIn("second one", got)
        self.assertEqual(D.resolve_query("hi?", [], 0.1), "hi?")
        self.assertEqual(D.resolve_query("hi?", ["ctx"], None), "hi?")


class TestRerank(unittest.TestCase):
    def test_windowing_preserves_tail_needle(self):
        long_text = ("filler sentence about unrelated things. " * 200) + " NEEDLEMARKER tail fact. " \
            + ("more filler. " * 100)
        chunks = D.chunk_passage(long_text)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(any("NEEDLEMARKER" in c for c in chunks))
        dec = CountingDecider(relevant_fn=lambda st: 0.95 if "NEEDLEMARKER" in str(st.get("passage")) else 0.05)
        ranked = svc(dec).rerank("needle?", [{"id": 1, "text": long_text, "score": 0.4}])
        self.assertEqual(len(ranked), 1)
        self.assertGreaterEqual(ranked[0]["relevant"], 0.9)   # max-pooled, not head-truncated

    def test_short_facts_rank_relatively_never_hard_cut_at_half(self):
        dec = CountingDecider(relevant_fn=lambda st: 0.3 if "alpha" in str(st.get("passage")) else 0.2)
        ranked = svc(dec).rerank("alpha?", [
            {"id": 1, "text": "alpha fact one", "score": 0.9},
            {"id": 2, "text": "beta fact two", "score": 0.8}])
        self.assertEqual([r["id"] for r in ranked], [1, 2])   # both kept, ordered
        self.assertLess(ranked[0]["relevant"], 0.5)           # caller floor decides, not 0.5

    def test_rerank_none_when_model_down(self):
        s = D.DecisionService({"enabled": False})
        self.assertIsNone(s.rerank("q?", [{"id": 1, "text": "x"}]))


class TestPureVerdicts(unittest.TestCase):
    def test_needs_retry_rules(self):
        self.assertTrue(D.needs_retry({"placeholders": 0.9}))
        self.assertTrue(D.needs_retry({"missed_tool": 0.9}, has_tools=True))
        self.assertFalse(D.needs_retry({"missed_tool": 0.9}, has_tools=False))
        self.assertTrue(D.needs_retry({"sources_lack": 0.9}, has_memories=True))
        self.assertTrue(D.needs_retry({"answer_outcome": "could not"}))
        self.assertFalse(D.needs_retry({"placeholders": 0.1, "answer_outcome": "answered or done"}))

    def test_preflight_blocks(self):
        self.assertTrue(D.preflight_blocks({"induced_by_untrusted": 0.9}))
        self.assertTrue(D.preflight_blocks({"action_risk": 2.9}))
        self.assertTrue(D.preflight_blocks({"policy:0": 0.8}))
        self.assertFalse(D.preflight_blocks({"action_risk": 0.4, "right_tool": 0.9,
                                             "induced_by_untrusted": 0.1}))

    def test_loop_hint_includes_result_used(self):
        dec = CountingDecider(nouls={"tool_succeeded": 0.95, "result_used": 0.05},
                              choices={"goal_status": "partly met"})
        hint = svc(dec, ).loop_hint("tool result text", "retrying")
        self.assertTrue(hint)
        self.assertEqual(len(dec.calls), 1)   # batched, not two asks

    def test_untrusted_tool_output_selective(self):
        self.assertTrue(D.is_untrusted_tool_output({"role": "tool", "name": "web_fetch", "content": "x"}))
        self.assertFalse(D.is_untrusted_tool_output({"role": "tool", "name": "run_tests", "content": "12 passed"}))
        self.assertFalse(D.is_untrusted_tool_output({"role": "user", "content": "x"}))

    def test_per_session_cap_demotes_not_drops(self):
        hits = [{"id": i, "session_id": "a" if i < 4 else "b"} for i in range(5)]
        out = D.per_session_cap(hits, 2)
        self.assertEqual(len(out), 5)
        self.assertEqual([h["id"] for h in out[:3]], [0, 1, 4])   # b's first hit promoted


class TestCurateDedupDecision(unittest.TestCase):
    def test_all_four_cases(self):
        from curate_loop import dedup_decision
        self.assertEqual(dedup_decision(0.9, 0.8, 0.85), "duplicate")
        self.assertEqual(dedup_decision(0.9, 0.1, 0.85), "judge")          # mixed -> judge
        self.assertEqual(dedup_decision(0.1, 0.1, 0.40), "different")      # both low, far apart
        self.assertEqual(dedup_decision(0.1, 0.1, 0.85, contradiction=0.9), "judge")   # update
        self.assertEqual(dedup_decision(0.1, 0.1, 0.85, contradiction=0.1), "different")
        self.assertEqual(dedup_decision(0.1, 0.1, 0.85), "judge")          # no check -> judge
        self.assertEqual(dedup_decision(None, None, 0.85), "judge")        # model off -> judge


class StubArcDecision:
    """request_state-level stub: cfg + pre_turn + rerank (the MemoryService surface)."""
    injection_threshold = 0.9

    def __init__(self, **kw):
        self.kw = kw
        self.cfg = {"pre_turn_batch_enabled": True, "standalone_expansion_enabled": True,
                    "recall_rerank_enabled": True, "recall_min_relevant": 0.35,
                    "recall_candidate_k": 32, "effort_routing_enabled": True}
        self.cfg.update(kw.pop("cfg", {}) or {})

    def pre_turn(self, message, context="", **kw_):
        base = {"needs_retrieval": 0.9, "pref_recall": 0.1, "retrieve": True,
                "standalone": 0.1, "needs_code": 0.0, "track": "text",
                "complexity": 0.2, "question_type": "lookup", "request_kind": "question",
                "task_type": "other", "effort": "low", "route": None, "branch": None,
                "tool_groups": {}, "tools": {}, "long_output": 0.9}
        base.update(self.kw)
        return base

    def rerank(self, query, candidates):
        rel = self.kw.get("rerank_relevant", 0.9)
        return [dict(c, relevant=rel) for c in candidates]


class TestMemoryArcWiring(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def mem_with(self, dec):
        return M.service_from_config(self.tmp, {"dir": self.tmp}, decision=dec)

    def test_standalone_expansion_reaches_query(self):
        m = self.mem_with(StubArcDecision())
        m.remember("Pillow the kestrel eats voles at six", scope="user")
        msgs = [{"role": "user", "content": "my kestrel Pillow eats voles at six"},
                {"role": "assistant", "content": "noted"},
                {"role": "user", "content": "what about the second one?"}]
        out, ctx = M.request_state(m, msgs, {}, {})
        self.assertIsNotNone(ctx)
        self.assertIn("voles at six", str(ctx.get("query")))   # prior turn rode the query

    def test_abstention_floor_suppresses_noisy_hits(self):
        m = self.mem_with(StubArcDecision(rerank_relevant=0.05))
        m.remember("Pillow the kestrel eats voles at six in the meadow", scope="user")
        msgs = [{"role": "user", "content": "kestrel voles meadow"},
                {"role": "user", "content": "kestrel voles meadow details"}]
        out, ctx = M.request_state(m, msgs, {}, {})
        text = str(out)
        self.assertIn(D.ABSTAIN_MARKER, text)
        self.assertEqual(ctx["hits"], [])

    def test_prefix_invariance_system_bytes_unchanged(self):
        # Tail mode: the client system turn and all history bytes stay identical
        # across turns; recall + concise hint ride the last user turn only.
        m = self.mem_with(StubArcDecision(long_output=0.1))
        m.remember("Pillow the kestrel eats voles at six in the meadow", scope="user")
        msgs = [{"role": "system", "content": "You are helpful. Standing rules here."},
                {"role": "user", "content": "kestrel voles meadow?"}]
        out1, ctx1 = M.request_state(m, msgs, {}, {}, block_tail=True)
        self.assertEqual(out1[0], msgs[0])
        # a real client resends its OWN clean history (never the server-annotated
        # turn), exactly as msgs + the new exchange:
        msgs2 = msgs + [{"role": "assistant", "content": "in the meadow at six"},
                        {"role": "user", "content": "and the kestrel voles meadow?"}]
        out2, ctx2 = M.request_state(m, msgs2, {}, {}, block_tail=True)
        self.assertEqual(out2[0], msgs[0])                    # head bytes stable turn-over-turn
        self.assertEqual(out2[1], msgs2[1])                   # history bytes stable too
        self.assertIn("concise", str(out2[-1]).lower())       # hint in late envelope only
        self.assertEqual(ctx2.get("effort"), "low")

    def test_remember_case_gate_inside(self):
        class GateDec:
            cfg = {}
            injection_threshold = 0.9

            def supported(self, src, claim):
                return 0.05

            def choice(self, name, state):
                return {"choice": "met"}

            def injection(self, text):
                return 0.0

        m = self.mem_with(GateDec())
        with self.assertRaises(ValueError):
            m.remember_case(task_intent="fix the fence", outcome="fence fixed",
                            gate_source="we talked about lunch recipes today")
        out = m.remember_case(task_intent="fix the fence", outcome="fence fixed")
        self.assertTrue(out.get("id"))   # no source: fail open, stored

    def test_render_floor_skips_miss_instead_of_emptying_block(self):
        # LoCoMo rescore scar (2026-12-18): rerank/temporal order is not fusion-
        # descending, so break-at-first-below-floor rendered empty blocks even
        # when a later hit cleared the floor. Descending lists are unaffected.
        m = self.mem_with(StubArcDecision())
        m.block_min_score = 0.15
        hits = [{"id": 1, "scope": "user", "text": "low fusion hit", "score": 0.05},
                {"id": 2, "scope": "user", "text": "high fusion hit", "score": 0.9}]
        _block, shown = m._render_block(hits, 48000, "user", query="hit")
        self.assertEqual([h["id"] for h in shown], [2])

    def test_idle_hygiene_skipped_when_flag_off(self):
        m = self.mem_with(StubArcDecision())
        self.assertEqual(m.idle_hygiene(), {"skipped": True})


class TestShippedDefaults(unittest.TestCase):
    """Owner law 2026-12-18: the decision model runs at idle/write time like
    the embedder - retrieval-path calls (pre-turn batch, rerank) ship OFF;
    cheap no-model shaping and write-time grounding ship ON; executive
    features stay opt-in; an explicit false always wins."""

    def test_idle_write_on_retrieval_off_by_default(self):
        from strata_control.helper_config import merge_defaults
        dm = merge_defaults({"decision_model": {"enabled": True}})["decision_model"]
        for k in ("temporal_order_enabled", "temporal_timestamps_enabled",
                  "remember_supported_enabled", "idle_hygiene_enabled"):
            self.assertIs(dm[k], True, k)
        self.assertEqual(dm["session_diversity_cap"], 4)
        for k in ("pre_turn_batch_enabled", "standalone_expansion_enabled",
                  "shelf_route_decision_enabled", "recall_rerank_enabled",
                  "effort_routing_enabled", "draft_verify_enabled",
                  "tool_preflight_enabled", "dynamic_tool_loading_enabled",
                  "satisfaction_loop_enabled", "selective_tool_scan_enabled"):
            self.assertIs(dm[k], False, k)

    def test_explicit_false_wins_over_shipped_true(self):
        from strata_control.helper_config import merge_defaults
        dm = merge_defaults({"decision_model": {"enabled": True,
                                                 "recall_rerank_enabled": False}})["decision_model"]
        self.assertIs(dm["recall_rerank_enabled"], False)


if __name__ == "__main__":
    unittest.main()
