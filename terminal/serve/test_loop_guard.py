import unittest

from serve import decision as D
from serve.server_parts.base import ngram_repeat_coverage, reasoning_repeat_coverage


class StubDecider:
    _foreground = True

    def decide(self, state, questions):
        out = {}
        for name in questions:
            if name == "goal_status":
                out[name] = {"type": "choice", "choice": "not_met", "confidence": 0.9,
                             "probabilities": {"not_met": 0.9, "met": 0.1}, "fits": {}}
            else:
                out[name] = {"type": "noul", "noul": 0.05}
        return out


class TestLoopGuard(unittest.TestCase):
    def test_ngram_alias_matches_reasoning_math(self):
        text = " ".join(["alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"] * 300)
        self.assertGreater(ngram_repeat_coverage(text), 0.5)
        self.assertEqual(ngram_repeat_coverage(text), reasoning_repeat_coverage(text))

    def test_loop_hint_composes_canonical_keys(self):
        s = D.DecisionService({"enabled": True, "dir": "/x"},
                              decider_factory=lambda p, threads, low_memory: StubDecider())
        s.weights_ok = lambda: True
        hint = s.loop_hint("Error: file not found", "retrying the same command")
        self.assertTrue(hint and "retry" in hint.lower())

    def test_systemone_shapes_via_service(self):
        s = D.DecisionService({"enabled": True, "dir": "/x"},
                              decider_factory=lambda p, threads, low_memory: StubDecider())
        s.weights_ok = lambda: True
        ans, ms = s.ask_timed({"message": "hi"}, {"goal_status": {"type": "choice",
                                                                  "criteria": {"met": "done", "not_met": "no"}}})
        self.assertEqual(ans["goal_status"]["type"], "choice")
        self.assertGreaterEqual(ms, 0)


if __name__ == "__main__":
    unittest.main()
