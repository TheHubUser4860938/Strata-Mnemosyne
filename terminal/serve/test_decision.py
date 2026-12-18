import unittest

from serve import decision as D


class FakeDecider:
    def __init__(self, *a, **kw):
        self.kw = kw
        self._foreground = True

    def decide(self, state, questions):
        out = {}
        for name, q in questions.items():
            t = q.get("type", "noul")
            if t == "noul":
                out[name] = {"type": "noul", "noul": 0.9}
            elif t == "choice":
                crit = list(q["criteria"])
                out[name] = {"type": "choice", "choice": crit[0], "confidence": 0.8,
                             "probabilities": {crit[0]: 0.8, crit[1]: 0.2},
                             "fits": {crit[0]: 0.9, crit[1]: 0.1}}
            else:
                out[name] = {"type": "score", "score": 1.0, "confidence": 0.7,
                             "legend": {}, "probabilities": {"0": 0.1, "1": 0.8, "2": 0.1}}
        return out


def svc(**over):
    cfg = {"enabled": True, "dir": "/nonexistent-decisions", "intra_op_num_threads": 7}
    cfg.update(over)
    s = D.DecisionService(cfg, decider_factory=lambda p, threads, low_memory: FakeDecider(threads=threads))
    s._load_tried = False
    s.weights_ok = lambda: True
    return s


class TestDecisionService(unittest.TestCase):
    def test_disabled_returns_none_never_crashes(self):
        s = D.DecisionService({"enabled": False, "dir": "/nope"})
        self.assertIsNone(s.ask({"x": 1}, {"needs_retrieval": {"type": "noul"}}))
        self.assertIsNone(s.needs_retrieval("hi"))

    def test_missing_weights_returns_none(self):
        s = D.DecisionService({"enabled": True, "dir": "/nonexistent-decisions-xyz"})
        self.assertIsNone(s.ask({"x": 1}, {"n": {"type": "noul"}}))

    def test_shapes_and_fits(self):
        s = svc()
        ans = s.ask({"message": "hi"}, {
            "a": {"type": "noul"},
            "b": {"type": "choice", "criteria": {"x": "1", "y": "2"}},
            "c": {"type": "score", "criteria": ["l", "m", "h"]},
        })
        self.assertEqual(ans["a"]["noul"], 0.9)
        self.assertEqual(ans["b"]["choice"], "x")
        self.assertEqual(ans["b"]["fits"]["x"], 0.9)
        self.assertEqual(ans["c"]["type"], "score")
        from serve import cpu_coordinator as _cc
        self.assertEqual(s.threads, min(7, _cc.cpu_budget()))  # explicit 7 honored up to budget

    def test_foreground_token_cap_refuses(self):
        s = svc(max_foreground_tokens=4)
        with self.assertRaises(D.StateTooLarge):   # item 14: cap is distinct from model-down
            s.ask({"message": "a very long message " * 50}, {"a": {"type": "noul"}})
        self.assertIsNone(s.needs_retrieval("a very long message " * 50))  # features fail open

    def test_low_memory_default(self):
        seen = {}

        def fac(p, threads, low_memory):
            seen["low_memory"] = low_memory
            return FakeDecider()

        s = D.DecisionService({"enabled": True, "dir": "/x"}, decider_factory=fac)
        s.weights_ok = lambda: True
        s.ask({"m": "hi"}, {"a": {"type": "noul"}})
        self.assertIs(seen["low_memory"], True)


if __name__ == "__main__":
    unittest.main()
