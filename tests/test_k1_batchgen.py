# -*- coding: utf-8 -*-
"""k1probe/batchgen.py：成批贪心生成与 steprag.stepread.generate_plain 逐行完全相同（停止串、EOS、长度上限、
收尾与收尾时的截断），与分块大小无关；温度采样按行的种子确定，与同批的其他行无关。"""
import math
import unittest

from fakes import _WORD_RE, ContextLM, WordTok
from k1probe.batchgen import SamplingReferenceSession, batch_generate
from steprag.lm import ReferenceSession
from steprag.prompts import context_pieces
from steprag.stepread import generate_plain


class ScriptedLM:
    """按“提示之后的位置”给出确定的下一个 token：每条提示一段脚本（词列表），写完后 EOS。"""

    def __init__(self, tok, scripts):
        self.tok = tok
        self.scripts = [(tuple(p), [tok._id(w) for w in words]) for p, words in scripts]

    def __call__(self, ctx):
        ctx = tuple(ctx)
        best = None
        for p, toks in self.scripts:
            if ctx[:len(p)] == p and (best is None or len(p) > len(best[0])):
                best = (p, toks)
        pos = len(ctx) - len(best[0])
        target = best[1][pos] if pos < len(best[1]) else 0
        lp = [-30.0] * len(self.tok.vocab)
        lp[target] = 0.0
        return lp


class FlatLM:
    """均匀分布在几个词上（采样用）；第 8 个位置之后 EOS。"""

    def __init__(self, tok, words, n=8):
        self.tok, self.ids, self.n = tok, [tok._id(w) for w in words], n
        self.ans = tok._id("Answer:")

    def __call__(self, ctx):
        ctx = list(ctx)
        last = len(ctx) - 1 - ctx[::-1].index(self.ans)
        lp = [-1e9] * len(self.tok.vocab)
        if len(ctx) - last - 1 >= self.n:
            lp[0] = 0.0
            return lp
        for i in self.ids:
            lp[i] = -math.log(len(self.ids))
        return lp


def words(s):
    return _WORD_RE.findall(s)


class TestGreedyMatchesGeneratePlain(unittest.TestCase):
    def setUp(self):
        self.tok = WordTok()
        enc = self.tok.encode
        self.prompts = [enc(f"Demo.\nQuestion: q{i}?\nAnswer:") for i in range(6)]
        scripts = [
            words(" Ann is born in Paris. So the answer is Paris.\nQuestion: more"),   # 有标记、遇停止串
            words(" Ann is here.\nQuestion: next one"),                               # 无标记、遇停止串 → 收尾
            words(" Bob Bob Bob Bob Bob Bob Bob Bob Bob Bob"),                        # 长度上限 → 收尾
            words(" Cat is born."),                                                   # EOS、无标记 → 收尾
            words(" So the answer is Rome.\nmore text"),                              # 有标记，不收尾
            [],                                                                       # 立即 EOS → 收尾
        ]
        self.lm = ScriptedLM(self.tok, list(zip(self.prompts, scripts)))

    def plain(self, prompt, **kw):
        return generate_plain(ReferenceSession(self.lm), self.tok, prompt, **kw)

    def check(self, row_chunk, **kw):
        outs = batch_generate(ReferenceSession(self.lm), self.tok, self.prompts, row_chunk=row_chunk, **kw)
        for p, o in zip(self.prompts, outs):
            ref = self.plain(p, **kw)
            self.assertEqual(o.text, ref.prediction)
            self.assertEqual(o.ids, ref.answer_ids)
            self.assertEqual(o.stop_reason, ref.stop_reason)
            self.assertEqual(o.finalized, ref.finalized)

    def test_all_chunk_sizes(self):
        for rc in (1, 2, 3, 6, 50):
            self.check(rc)

    def test_short_budget(self):
        for rc in (1, 4):
            self.check(rc, max_tokens=3, final_tokens=5)
            self.check(rc, max_tokens=5, final_tokens=0)

    def test_final_tail_cut_at_newline(self):
        tok = self.tok
        p = tok.encode("Demo.\nQuestion: tail?\nAnswer:")
        script = words(" Ann") + words(" So the answer is") + words(" Paris\nmore")
        lm = ScriptedLM(tok, [(p, script)])
        o = batch_generate(ReferenceSession(lm), tok, [p], max_tokens=1)[0]
        ref = generate_plain(ReferenceSession(lm), tok, p, max_tokens=1)
        self.assertEqual(o.text, ref.prediction)
        self.assertTrue(o.text.endswith("So the answer is Paris"))

    def test_context_lm_rows(self):
        tok = WordTok()
        demo = "Question: What is it?\nAnswer: It is it. So the answer is it."
        ctxs = [['"Ann"\nAnn was born in Paris.'], ['"Bob"\nBob was born in Rome.', '"Ann"\nAnn met Bob.'], []]
        prompts = [tok.encode_pieces(context_pieces(demo, c, "Where was Ann born?")) for c in ctxs]
        lm = ContextLM(tok)
        outs = batch_generate(ReferenceSession(lm), tok, prompts, row_chunk=2)
        for p, o in zip(prompts, outs):
            self.assertEqual(o.text, generate_plain(ReferenceSession(lm), tok, p).prediction)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            batch_generate(ReferenceSession(self.lm), self.tok, self.prompts, temperatures=[0.0])


class TestSampling(unittest.TestCase):
    def setUp(self):
        self.tok = WordTok()
        self.lm = FlatLM(self.tok, [" Ann", " Bob", " Cat", " Dee", " Zed"])
        self.p = [self.tok.encode(f"Demo.\nQuestion: s{i}?\nAnswer:") for i in range(4)]

    def run_(self, prompts, temps, seeds, rc):
        return [o.text for o in batch_generate(SamplingReferenceSession(self.lm), self.tok, prompts,
                                               temperatures=temps, seeds=seeds, row_chunk=rc)]

    def test_seeded_rows_independent_of_batch(self):
        a = self.run_(self.p, [0.7] * 4, [11, 12, 13, 14], 4)
        b = self.run_(self.p, [0.7] * 4, [11, 12, 13, 14], 1)
        self.assertEqual(a, b)
        c = self.run_(self.p[2:3], [0.7], [13], 1)
        self.assertEqual(c[0], a[2])
        d = self.run_(self.p, [0.7] * 4, [21, 22, 23, 24], 4)
        self.assertNotEqual(a, d)

    def test_zero_temperature_rows_are_greedy(self):
        mixed = self.run_(self.p, [0.0, 0.7, 0.0, 0.7], [0, 5, 0, 6], 4)
        greedy = [o.prediction for o in (generate_plain(ReferenceSession(self.lm), self.tok, q) for q in self.p)]
        self.assertEqual(mixed[0], greedy[0])
        self.assertEqual(mixed[2], greedy[2])

    def test_plain_session_refuses_sampling(self):
        with self.assertRaises(ValueError):
            batch_generate(ReferenceSession(self.lm), self.tok, self.p[:1], temperatures=[0.7], seeds=[1])


if __name__ == "__main__":
    unittest.main()
