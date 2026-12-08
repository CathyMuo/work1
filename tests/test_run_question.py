# -*- coding: utf-8 -*-
"""S1–S7 串起来的一道题：路由、P0、草稿、草稿查询、池子、逐句择证、出处（假检索、假分词器、假模型）。"""
import re
import unittest

from fakes import TOK, FakeTok, ScriptLM, ids, seq_script
from steprag.lm import ReferenceSession
from steprag.retrieval import Passage, Retriever
from steprag.stepread import run_question

ANS = ids(" So", " the", " answer", " is")
P0 = [Passage("p1", "text one"), Passage("p2", "text two"), Passage("p3", "text three")]
DRAFT_HITS = [Passage("p2", "text two"), Passage("d1", "draft hit one"), Passage("d2", "text one"),
              Passage("d3", "draft hit three")]
ROW_OF_TEXT = {"text one": 1, "text two": 2, "text three": 3, "draft hit one": 4, "draft hit three": 5}


class FakeRetriever(Retriever):
    def __init__(self):
        self.queries = []

    def search(self, query, k):
        self.queries.append((query, k))
        if query.startswith("Where"):
            return P0[:k]
        return DRAFT_HITS[:k]


class PieceTok(FakeTok):
    """闭卷提示编码成 [1000]；只带一段证据的提示编码成 [1000 + 该段在池中的行号]；带多段的（Single）编码成 [3000]。"""

    def encode_pieces(self, pieces):
        if len(pieces) == 4:
            return [1000]
        texts = re.findall(r"\[\d+\] (.*)\n", pieces[2])
        if len(texts) == 1:
            return [1000 + ROW_OF_TEXT[texts[0]]]
        return [3000]


def make_lm():
    body = seq_script(ids(" Bob", " Bob", ".") + ANS + ids(" Xen", ".", " Quo"))
    scripts = {r: body for r in range(1, 6)}
    scripts[0] = seq_script(ids(" Cat", " Cat", ".") + ANS + ids(" Yan", ".", " Quo"))
    scripts[2000] = seq_script(ids(" Ann", " Bob", " Cat", " Ann", ".") + ANS + ids(" Xen", ".", " Quo"))
    conf = {0: 0.5, 1: 0.6, 2: 0.6, 3: 0.6, 4: 0.95, 5: 0.7, 2000: 0.9}
    return ScriptLM(scripts, conf)


class TestRunQuestion(unittest.TestCase):
    def test_full_question(self):
        ret = FakeRetriever()
        res = run_question("q1", "Where was Ann born?", demo="DEMO", retriever=ret, sess=ReferenceSession(make_lm()),
                           tok=PieceTok(), K=10)
        self.assertFalse(res.routed)
        self.assertEqual(res.p0_ids, ["p1", "p2", "p3"])
        # 草稿（Single）与对照臂一样，答案行之后继续写到 EOS 或停止串为止
        self.assertEqual(res.draft, "Ann Bob Cat Ann. So the answer is Xen. Quo")
        self.assertEqual(res.draft_query, "Ann Bob Cat Ann.")
        self.assertEqual(ret.queries, [("Where was Ann born?", 3), ("Ann Bob Cat Ann.", 10)])
        self.assertEqual(res.pool_ids, ["p1", "p2", "p3", "d1", "d3"])      # p2 同 id、d2 同正文被去掉
        self.assertEqual(res.sentences[0]["branch"], 4)
        self.assertEqual(res.sentences[0]["passage_id"], "d1")
        self.assertEqual(res.prediction, "Bob Bob. So the answer is Xen.")
        self.assertEqual(res.stop_reason, "answer")
        self.assertTrue(res.sync_ok)
        self.assertIn("stepread", res.seconds)
        self.assertGreater(res.stats["forward_tokens"], 0)
        js = res.to_json()
        self.assertNotIn("debug", js)

    def test_reuse_draft_and_p0(self):
        ret = FakeRetriever()
        res = run_question("q1", "Where was Ann born?", demo="DEMO", retriever=ret, sess=ReferenceSession(make_lm()),
                           tok=PieceTok(), K=10, draft="So the answer is Xen.", p0=P0, record=True)
        self.assertEqual(ret.queries, [])                                  # 草稿查询为空：不检索
        self.assertEqual(res.pool_ids, ["p1", "p2", "p3"])
        self.assertEqual(len(res.debug["prompts"]), 4)

    def test_routed_question_goes_closed_book(self):
        ret = FakeRetriever()
        res = run_question("q2", "Is Ann older than Bob?", demo="DEMO", retriever=ret,
                           sess=ReferenceSession(make_lm()), tok=PieceTok(), K=10)
        self.assertTrue(res.routed)
        self.assertEqual(ret.queries, [])
        self.assertEqual(res.prediction, "Cat Cat. So the answer is Yan. Quo")
        self.assertEqual(res.pool_ids, [])


if __name__ == "__main__":
    unittest.main()
