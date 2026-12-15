# -*- coding: utf-8 -*-
"""n2probe/cover.py 与 n2probe/corpus.py（指南第 12.2 节，D0）：金标页判定、覆盖、有钥、失分分类与门槛；
与 T0（scripts/k1_t0.py）的金标页计数逐题一致；语料的逐行读取、位置与标题扫描。"""
import importlib.util
import json
import os
import random
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))

from n2probe import corpus as cp, cover as cv  # noqa: E402

_spec = importlib.util.spec_from_file_location("k1_t0_for_n2", os.path.join(_HERE, "..", "scripts", "k1_t0.py"))
t0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t0)
_spec = importlib.util.spec_from_file_location("tax_for_n2", os.path.join(_HERE, "..", "scripts", "tax_probe.py"))
tax = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tax)

DS = "2wikimultihopqa"
MOON = '"Moon Song"\nMoon Song is a 1949 film directed by Dee Wu.'
DEE = '"Dee Wu"\nDee Wu was a director born in Rome.'
SUN = '"Sun Song"\nSun Song is a 1950 film.'
ROME = '"Rome"\nRome is a city.'
NOTITLE = '\nNo title line here.'
CORPUS = {"moon song", "dee wu", "sun song", "rome", "zed lane"}


def rec(pool, p0n=2, draft="So the answer is Bob.", dq="", routed=False, secs=1.5):
    return {"qid": "q", "routed": routed, "draft": draft, "draft_query": dq, "p0_ids": [f"p{i}" for i in range(p0n)],
            "pool_ids": [f"p{i}" for i in range(len(pool))], "pool_texts": list(pool), "seconds": {"draft": secs}}


class TestGoldPages(unittest.TestCase):
    def test_gold_keys_dedup_and_entity(self):
        gk = cv.gold_keys(["Mercury (planet)", "mercury planet", "The Dee Wu", "!!!", "A", "X"])
        self.assertEqual(gk[0], ("mercury planet", "mercury"))
        self.assertEqual(len(gk), 3)                                  # 规范化后重复的只留一个，规范化后为空的丢掉
        self.assertEqual(gk[1], ("dee wu", "dee wu"))                 # 冠词去掉
        self.assertEqual(gk[2], ("x", ""))                            # 实体不足 2 个字符：不可能有钥

    def test_coverage_and_indices(self):
        gn = cv.gold_norms(["Moon Song", "Dee Wu"])
        self.assertEqual(cv.coverage(gn, [MOON, SUN]), (1, False, True))
        self.assertEqual(cv.coverage(gn, [SUN, MOON, NOTITLE, DEE, MOON]), (2, True, True))
        self.assertEqual(cv.gold_indices(gn, [SUN, MOON, NOTITLE, DEE, MOON]), [1, 3, 4])
        self.assertEqual(cv.coverage([], [MOON]), (0, False, False))
        self.assertIsNone(cv.title_norm(NOTITLE))
        self.assertEqual(cv.title_norm('Rome (city)\nbody'), "rome city")   # 不带引号时取整行

    def test_key_of(self):
        self.assertEqual(cv.key_of("dee wu", "who is dee wu", "dee wu directed it"), cv.KEY_QUESTION)
        self.assertEqual(cv.key_of("dee wu", "who directed it", "it was dee wu"), cv.KEY_DRAFT)
        self.assertIsNone(cv.key_of("dee wu", "who directed it", "dee wux did"))          # 整词
        self.assertIsNone(cv.key_of("", "anything", "anything"))

    def test_answer_kind_same_as_t0(self):
        for golds, q in ((["yes"], "Is it?"), ([""], "Who?"), (["Paris", "Ann"], "Did Ann go?"),
                         (["Ann"], "Did Ann go?"), (["The Rome"], "Where?"), ([], "Who?")):
            self.assertEqual(cv.answer_kind(golds, q), t0.answer_kind(golds, q))


class TestClassify(unittest.TestCase):
    def test_order(self):
        T, F = True, False
        self.assertEqual(cv.classify(T, 1, 2, [F], [F], [F], [None]), cv.CAT_ROUTED)
        self.assertEqual(cv.classify(F, 1, 0, [], [], [], []), cv.CAT_CORRECT)
        self.assertEqual(cv.classify(F, 0, 0, [], [], [], []), cv.CAT_NO_GOLD)
        self.assertEqual(cv.classify(F, 0, 2, [T, F], [T, F], [T, F], [None, None]), cv.CAT_L0)
        self.assertEqual(cv.classify(F, 0, 2, [T, T], [T, T], [T, T], [None, None]), cv.CAT_L2)
        self.assertEqual(cv.classify(F, 0, 2, [T, T], [T, F], [T, T], [None, None]), cv.CAT_L1_POOL)
        self.assertEqual(cv.classify(F, 0, 2, [T, T], [F, F], [T, F], [None, "draft"]), cv.CAT_L1_KEY)
        self.assertEqual(cv.classify(F, 0, 2, [T, T], [F, F], [F, F], ["question", None]), cv.CAT_L1_NOKEY)

    def test_analyze_categories(self):
        golds, titles = ["Dee Wu"], ["Moon Song", "Dee Wu"]
        q = "Who directed the film Moon Song?"
        r = cv.analyze_d0(rec([MOON, DEE, SUN]), q, golds, titles, DS, CORPUS)
        self.assertEqual((r["category"], r["n_gold_in_p0"], r["n_gold_in_pool"]), (cv.CAT_L2, 2, 2))
        r = cv.analyze_d0(rec([MOON, SUN, DEE], p0n=2), q, golds, titles, DS, CORPUS)
        self.assertEqual(r["category"], cv.CAT_L1_POOL)
        r = cv.analyze_d0(rec([MOON, SUN, ROME], dq="It was directed by Dee Wu."), q, golds, titles, DS, CORPUS)
        self.assertEqual((r["category"], r["n_key_draft"], r["n_key_question"]), (cv.CAT_L1_KEY, 1, 0))
        r = cv.analyze_d0(rec([SUN, ROME]), q, golds, titles, DS, CORPUS)
        self.assertEqual((r["category"], r["n_key_question"], r["n_key_none"]), (cv.CAT_L1_NOKEY, 1, 1))
        r = cv.analyze_d0(rec([SUN, ROME]), q, golds, ["Moon Song", "Lost Page"], DS, CORPUS)
        self.assertEqual(r["category"], cv.CAT_L0)
        r = cv.analyze_d0(rec([SUN], draft="So the answer is Dee Wu."), q, golds, titles, DS, CORPUS)
        self.assertEqual(r["category"], cv.CAT_CORRECT)
        r = cv.analyze_d0(rec([], routed=True, draft=None), "Is it?", ["yes"], titles, DS, CORPUS)
        self.assertEqual((r["category"], r["n_gold"]), (cv.CAT_ROUTED, 2))
        r = cv.analyze_d0(rec([SUN]), q, golds, [], DS, CORPUS)
        self.assertEqual(r["category"], cv.CAT_NO_GOLD)

    def test_answer_flags_seconds_and_no_text(self):
        r = cv.analyze_d0(rec([SUN, DEE, MOON], p0n=1), "Where was Dee Wu born?", ["Rome"], ["Dee Wu"], DS, CORPUS)
        self.assertEqual(r["answer_kind"], "entity")
        self.assertFalse(r["answer_in_p0"])
        self.assertTrue(r["answer_in_pool"])
        self.assertEqual(r["draft_seconds"], 1.5)
        for v in r.values():
            self.assertIsInstance(v, (bool, int, float, str, type(None)))
        self.assertFalse({"draft", "pool_texts", "question", "title", "answer"} & set(r))
        r = cv.analyze_d0(rec([SUN, DEE]), "Who?", ["Rome"], ["Dee Wu"], DS, {"sun song"})
        self.assertEqual(r["n_pool_gold_not_in_corpus"], 1)                  # 实现检查用：池里的金标页必在语料里
        with self.assertRaises(ValueError):
            cv.analyze_d0(dict(rec([SUN]), pool_ids=[]), "Who?", ["Rome"], ["Dee Wu"], DS, CORPUS)

    def test_same_gold_counts_as_t0(self):
        """D0 与 T0 的金标页计数、取全与草稿答错逐题相同（D0 逐格对数的依据）。"""
        rng = random.Random(3)
        pages = [MOON, DEE, SUN, ROME, NOTITLE, '"Zed Lane"\nZed Lane was born in Rome.', 'Dee Wu\nUnquoted title.']
        for _ in range(60):
            pool = rng.sample(pages, rng.randint(0, len(pages)))
            titles = rng.sample(["Moon Song", "Dee Wu", "Zed Lane", "Sun Song (film)", "Lost"], rng.randint(0, 3))
            draft = rng.choice(["So the answer is Rome.", "So the answer is Bob.", None])
            routed = rng.random() < 0.15
            r0 = rec(pool, p0n=min(2, len(pool)), draft=draft, routed=routed)
            a = t0.analyze(r0, "Where was Dee Wu born?", ["Rome"], titles, DS)
            b = cv.analyze_d0(r0, "Where was Dee Wu born?", ["Rome"], titles, DS, CORPUS)
            self.assertEqual((a["routed"], a["n_gold_titles"], a["n_gold_in_pool"], a["all_gold_in_pool"],
                              a["draft_wrong"]),
                             (b["routed"], b["n_gold"], b["n_gold_in_pool"], b["all_gold_in_pool"], b["draft_em"] == 0))
            self.assertEqual(cv.t0_counts([b]), {k: v for k, v in t0.cell_counts([a]).items()
                                                 if k in cv.t0_counts([b])})


class TestCellAndVerdict(unittest.TestCase):
    def test_threshold_inclusive(self):
        self.assertEqual(cv.M_MIN_PP, 10.0)
        self.assertEqual(cv.d0_verdict(10.0), "pass")
        self.assertEqual(cv.d0_verdict(10.0 - 1e-12), "pass")
        self.assertEqual(cv.d0_verdict(9.99), "fail")
        self.assertEqual(cv.d0_verdict(None), "fail")

    def test_cell_counts_m(self):
        def row(cat, routed=False, em=0):
            return {"qid": cat, "routed": routed, "category": cat, "answer_kind": "entity", "n_gold": 2,
                    "n_gold_in_pool": 1, "all_gold_in_pool": False, "draft_em": em, "draft_contain": em,
                    "n_out_of_pool": 1, "n_key_question": 1, "n_key_draft": 0, "n_key_none": 0,
                    "n_pool_gold_not_in_corpus": 0, "answer_in_p0": False, "answer_in_pool": True,
                    "draft_seconds": 2.0}
        rows = ([row(cv.CAT_ROUTED, routed=True)] * 2 + [row(cv.CAT_CORRECT, em=1)] * 3 + [row(cv.CAT_L0)] * 2
                + [row(cv.CAT_L1_KEY)] * 2 + [row(cv.CAT_L1_NOKEY)] * 1)
        c = cv.cell_counts(rows)
        rates = cv.cell_rates(c)
        self.assertAlmostEqual(rates["M_pp"], 100.0 * 3 / 10)            # 路由题计入分母
        self.assertEqual(c["n_draft_wrong"], 5)
        self.assertAlmostEqual(rates["share_of_draft_wrong"][cv.CAT_L0], 0.4)
        self.assertEqual(c["keys"]["n_rows_L1_key_question_only"], 2)
        self.assertEqual(cv.draft_seconds_stats(rows)["median"], 2.0)
        m = cv.merge_counts([c, c])
        self.assertEqual(m["categories"][cv.CAT_L1_KEY], 4)
        self.assertAlmostEqual(cv.cell_rates(m)["M_pp"], 30.0)

    def test_corpus_share(self):
        s = cv.corpus_share({"a": ["x", "y"], "b": ["y"], "c": []}, {"y"})
        self.assertEqual((s["n_titles"], s["n_titles_in_corpus"], s["n_questions_with_gold"],
                          s["n_questions_all_in_corpus"]), (2, 1, 2, 1))


class TestCorpus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = self.tmp.name
        self.lines = [json.dumps({"id": str(10 + i), "contents": t}) for i, t in enumerate([MOON, DEE, SUN, ROME,
                                                                                            NOTITLE, MOON])]
        with open(os.path.join(d, "b.jsonl"), "w", encoding="utf-8") as f:
            f.write(self.lines[3] + "\n\n  \n" + "\n".join(self.lines[4:]) + "\n")
        with open(os.path.join(d, "a.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines[:3]) + "\n")
        with open(os.path.join(d, "notes.txt"), "w", encoding="utf-8") as f:
            f.write("not corpus\n")
        self.dir = d

    def test_files_order_same_as_tax_probe(self):
        self.assertEqual(cp.corpus_files(self.dir), tax.corpus_files(self.dir))
        self.assertEqual([os.path.basename(p) for p in cp.corpus_files(self.dir)], ["a.jsonl", "b.jsonl"])
        self.assertEqual(cp.CORPUS_LINES, tax.CORPUS_LINES)

    def test_iter_lines_positions_and_resume(self):
        files = cp.corpus_files(self.dir)
        got = list(cp.iter_lines(files))
        self.assertEqual(len(got), 6)                                 # 空行不计
        for row, (fi, off, line) in enumerate(got):
            fd = os.open(files[fi], os.O_RDONLY)
            try:
                self.assertEqual(cp.read_line_at(fd, off), line.rstrip(b"\n"))
            finally:
                os.close(fd)
            self.assertEqual(cp.parse_line(line, row)[0], str(10 + row))
            self.assertEqual(cp.unpack_pos(cp.pack_pos(fi, off)), (fi, off))
        fi, off, _ = got[4]
        self.assertEqual([x[2] for x in cp.iter_lines(files, fi, off)], [x[2] for x in got[4:]])
        rows = tax.scan_corpus(self.dir, {i: None for i in range(6)}, expected=6)   # 与 tax_probe 同一行号
        self.assertEqual([rows[i] for i in range(6)], [cp.parse_line(x[2], i)[1] for i, x in enumerate(got)])

    def test_scan_titles(self):
        found, n = cp.scan_titles(cp.corpus_files(self.dir), {"moon song", "rome", "lost page"})
        self.assertEqual((found, n), ({"moon song", "rome"}, 6))
        with open(os.path.join(self.dir, "c.jsonl"), "w", encoding="utf-8") as f:
            f.write("{not json\n")
        with self.assertRaises(cp.CorpusError):
            cp.scan_titles(cp.corpus_files(self.dir), {"rome"})
        with self.assertRaises(cp.CorpusError):
            cp.parse_line(b'{"contents": "x"}', 0)


if __name__ == "__main__":
    unittest.main()
