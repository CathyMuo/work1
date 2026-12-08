# -*- coding: utf-8 -*-
"""S2 池子构造、S3 分支提示与逐段编码。"""
import json
import os
import tempfile
import unittest

from steprag.config import P0_TOP_K
from steprag.prompts import (branch_pieces, closed_book_pieces, common_prefix_len, context_pieces,
                             demo_from_cases, encode_pieces, load_demo, plain_pieces_roundtrip, suffix_ids)
from steprag.retrieval import Passage, baseline_context, build_pool, dedup_by_text


def P(pid, text=None):
    return Passage(pid=pid, text=text if text is not None else f"text of {pid}")


class TestPool(unittest.TestCase):
    def test_p0_first_dedup_by_id_then_text_keep_rank(self):
        p0 = [P("a"), P("b"), P("c")]
        hits = [P("b"), P("f", "text of a"), P("d"), P("e")]
        pool = build_pool(p0, hits, 3)
        self.assertEqual([p.pid for p in pool], ["a", "b", "c", "d"])
        pool = build_pool(p0, hits, 4)
        self.assertEqual([p.pid for p in pool], ["a", "b", "c", "d", "e"])
        self.assertLessEqual(len(pool), 4 + P0_TOP_K)

    def test_empty_draft_query_gives_p0(self):
        p0 = [P("a"), P("b"), P("c")]
        self.assertEqual(build_pool(p0, [], 30), p0)

    def test_baseline_context_cap(self):
        p0 = [P("a"), P("b"), P("c")]
        hits = [P(f"h{i}") for i in range(30)]
        self.assertEqual(len(baseline_context(p0, hits)), 8)
        self.assertEqual([p.pid for p in baseline_context(p0, hits)][:4], ["a", "b", "c", "h0"])

    def test_empty_text_dropped(self):
        self.assertEqual([p.pid for p in dedup_by_text([P("a", ""), P("b"), P("c", "text of b")])], ["b"])


class TestPrompts(unittest.TestCase):
    def test_pieces(self):
        self.assertEqual("".join(closed_book_pieces("DEMO", "Who?")), "DEMO\nQuestion:Who?\nAnswer:")
        self.assertEqual("".join(context_pieces("DEMO", ["p1", "p2"], "Who?")),
                         "DEMO\nContext:\n[1] p1\n[2] p2\nAnswer in the same format as before.\n\nQuestion:Who?"
                         "\nAnswer:")
        br = branch_pieces("DEMO", "Who?", ["p1", "p2"])
        self.assertEqual(len(br), 3)
        self.assertEqual(br[0], closed_book_pieces("DEMO", "Who?"))
        self.assertEqual(br[2], context_pieces("DEMO", ["p2"], "Who?"))

    def test_demo_from_cases_and_file(self):
        cases = [{"question": "Q1?", "cot": "Fact one.", "answer": "A1"},
                 {"question": "Q2?", "cot": ["Fact ", "two."], "answer": "A2"}]
        demo = demo_from_cases(cases)
        self.assertEqual(demo, "Question: Q1?\nAnswer: Fact one. So the answer is A1.\n"
                               "Question: Q2?\nAnswer: Fact two. So the answer is A2.")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "demo.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"cases": cases}, f)
            self.assertEqual(load_demo(p), demo)
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"demo": "RAW"}, f)
            self.assertEqual(load_demo(p), "RAW")

    def test_load_questions_jsonl_and_array(self):
        from steprag.io_utils import load_questions
        rows = [{"_id": "a", "question": "Who?", "answer": "Ann"}, {"_id": "b", "question": "Where?", "answer": "Rome"}]
        with tempfile.TemporaryDirectory() as d:
            p1, p2 = os.path.join(d, "q.jsonl"), os.path.join(d, "q.json")
            with open(p1, "w", encoding="utf-8") as f:
                f.write("\n".join(json.dumps(r) for r in rows) + "\n")
            with open(p2, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=2)
            for p in (p1, p2):
                qs = load_questions(p, "_id", "question", "answer", limit=1)
                self.assertEqual(qs, [{"qid": "a", "question": "Who?", "answers": ["Ann"], "draft": None,
                                       "closed_book": None}])

    def test_common_prefix(self):
        self.assertEqual(common_prefix_len([[1, 2, 3], [1, 2, 4], [1, 2]]), 2)
        self.assertEqual(common_prefix_len([[5], [6]]), 0)


class CharTok:
    """字符级假分词器；``sp=True`` 时模仿每次编码都在开头加空格、解码时去掉开头空格的 SentencePiece。"""

    def __init__(self, sp):
        self.sp = sp
        self.bos_token_id = 1

    def encode(self, text, add_special_tokens=True):
        if self.sp:
            text = " " + text
        ids = [ord(c) + 10 for c in text]
        return ([1] if add_special_tokens else []) + ids

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        s = "".join(chr(i - 10) for i in ids if i != 1)
        return s[1:] if (self.sp and s.startswith(" ")) else s


class TestEncodePieces(unittest.TestCase):
    pieces = ["DEMO", "\nQuestion:", "Who?", "\nAnswer:"]

    def test_plain(self):
        tok = CharTok(sp=False)
        self.assertTrue(plain_pieces_roundtrip(tok))
        ids = encode_pieces(tok, self.pieces)
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids.count(1), 1)                        # BOS 只在第一段
        self.assertEqual(tok.decode(ids), "".join(self.pieces))

    def test_sentencepiece_sentinel(self):
        tok = CharTok(sp=True)
        self.assertFalse(plain_pieces_roundtrip(tok))
        ids = encode_pieces(tok, self.pieces)
        self.assertEqual(tok.decode(ids), "".join(self.pieces))
        # 示例段的 token 在不同提示之间相同（可共用前缀）
        other = encode_pieces(tok, ["DEMO", "\nContext:\n", "[1] p\n"])
        self.assertGreaterEqual(common_prefix_len([ids, other]), len(tok.encode("DEMO")))

    def test_suffix_ids(self):
        tok = CharTok(sp=False)
        self.assertEqual(tok.decode(suffix_ids(tok, " So the answer is")), " So the answer is")


if __name__ == "__main__":
    unittest.main()
