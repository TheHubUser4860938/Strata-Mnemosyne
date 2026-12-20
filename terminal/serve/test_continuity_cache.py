"""serve/test_continuity_cache.py - token-id continuity for chat prompts: when the client resends its
history, the ids sent to the engine reuse the prompt ids AND the generated ids of the previous turn
verbatim (the engine's prefix reuse keys on token ids, and re-tokenizing the generated text does not
reproduce them), tokenizing only what is genuinely new.

    python -m unittest serve.test_continuity_cache -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from serve.server import ByteTokenizer  # noqa: E402
from strata_tokenizer import ContinuityCache  # noqa: E402


class Continuity(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.cache = ContinuityCache(self.tok)

    def canonical(self, text):
        return self.tok.encode(text, True)

    def test_miss_then_register_then_hit_with_generated(self):
        t1 = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
        ids1 = self.canonical(t1)
        self.assertIsNone(self.cache.encode(t1))          # nothing kept yet
        self.cache.register(t1, ids1)
        gen_text = "Hi there<|im_end|>\n"
        gen_ids = self.canonical(gen_text)
        entry = self.cache.entry_for(ids1)
        self.assertIsNotNone(entry)
        self.cache.record_generated(entry, gen_ids)
        # next turn: history rendered again (prompt + generated as text) + a new user turn
        t2 = t1 + gen_text + "<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n"
        ids2 = self.cache.encode(t2)
        self.assertIsNotNone(ids2)
        self.assertEqual(ids2[:len(ids1) + len(gen_ids)], ids1 + gen_ids)   # engine-state ids verbatim
        self.assertEqual(ids2[len(ids1) + len(gen_ids):],
                         self.canonical("<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n"))

    def test_edited_history_misses(self):
        t1 = "prefix user text assistant ans"
        self.cache.register(t1, self.canonical(t1))
        self.assertIsNone(self.cache.encode("prefix user EDITED assistant ans more"))

    def test_interleaved_conversations(self):
        a_text, b_text = "AAA user one", "BBB user two"
        a_ids, b_ids = self.canonical(a_text), self.canonical(b_text)
        self.cache.register(a_text, a_ids)
        self.cache.register(b_text, b_ids)
        ga, gb = self.canonical(" reply A"), self.canonical(" reply B")
        self.cache.record_generated(self.cache.entry_for(a_ids), ga)
        self.cache.record_generated(self.cache.entry_for(b_ids), gb)
        got_a = self.cache.encode(a_text + " reply A" + " next A")
        got_b = self.cache.encode(b_text + " reply B" + " next B")
        self.assertEqual(got_a[:len(a_ids) + len(ga)], a_ids + ga)
        self.assertEqual(got_b[:len(b_ids) + len(gb)], b_ids + gb)

    def test_record_generated_guards_interleaving(self):
        t1 = "some prompt"
        ids1 = self.canonical(t1)
        self.cache.register(t1, ids1)
        entry = self.cache.entry_for(ids1)
        # the entry was replaced by a newer turn before the old generation finished: appending must not corrupt
        self.cache.encode(t1 + " continued")
        self.cache.record_generated(entry, self.canonical(" late"), base_ids=ids1)
        got = self.cache.encode(t1 + " continued more")
        self.assertIsNotNone(got)
        self.assertEqual(got[:len(ids1)], ids1)

    def test_store_false_does_not_mutate(self):
        t1 = "count me please"
        self.cache.register(t1, self.canonical(t1))
        before = self.cache.encode(t1 + " plus", store=False)
        self.assertIsNotNone(before)
        # entry still ends at the registered prompt: a storing encode of the same text hits the same ids
        self.assertEqual(self.cache.encode(t1 + " plus"), before)

    def test_plain_spans_crossing_cut(self):
        t1 = "aa <think> bb"
        ids1 = self.canonical(t1)
        self.cache.register(t1, ids1)
        text2 = t1 + " cc <think> dd"
        plain = ((3, 10), (14, 21))
        got = self.cache.encode(text2, plain)
        self.assertIsNotNone(got)
        self.assertEqual(got[:len(ids1)], ids1)


if __name__ == "__main__":
    unittest.main()
