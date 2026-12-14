# -*- coding: utf-8 -*-
"""scripts/bka_probe.py（指南第 10.2 节，D-1 第 0 步）的 CPU 单测：假分词器、假模型、假检索，不需要 torch。

覆盖：统计公式（AUROC、ΔAUROC、P(W > 0)、knockoff+、按题 AUROC、W 的反对称与交叉打分的接线）、门槛与前提判定、
停止条件（停止文件、0b 的停止检查、出错即停）、替身名（规则与确定性）、类别规则、标题 / 实体 / 仿冒段落规则
（标题：第一行带外层双引号取引号内、否则取整行，只在第一行为空或只有空白时记 unparsed，反馈 #12）、
金标字段（含 FlashRAG 版 MuSiQue 的 question_decomposition[*].support_paragraph，反馈 #11）、题号清单的构造、
dry-run 不加载模型、参数与输入有误时在加载模型之前退出，以及 ids → 0a → 0b → 0c → 0d 全流程。"""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from fakes import ContextLM, WordTok
from steprag.lm import ReferenceSession
from steprag.prompts import closed_book_pieces, context_pieces
from steprag.retrieval import Passage

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test",
                                                  os.path.join(_HERE, "..", "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bka = load_script("bka_probe")
DS = "2wikimultihopqa"
LLAMA, QWEN = bka.RULE_BACKBONES
DEMO = "Question: What is it?\nAnswer: It is it. So the answer is it."

CORPUS = {
    "p1": '"Ann"\nAnn is a singer. She was born in Paris. Her son is Bob.',
    "p3": '"Paris"\nParis is the capital city, located on a river.',
    "p13": '"Blue Lake"\nBlue Lake is an album recorded by a band. The album was released.',
    "p9": '"Zed Lane"\nZed Lane is a politician. Lane married Eve.',
    "p4": '"Moon Song"\nMoon Song is a film directed by Dee Wu. The film was released.',
    "p5": '"Sun Song (film)"\nSun Song is a film starring Zed.',
    "p7": '"Acme Club"\nThe club was founded by a team.',
    "p10": '"Cat Hill"\nCat Hill is a writer. She wrote a novel. Hill died in Rome.',
    "p6": '"Rome"\nRome is a city in a region.',
    "p11": '"Old Town 42"\nOld Town 42 is a village in a county.',
    "u1": ' \t \nNo title line. Just text.',                     # 第一行只有空白：unparsed（反馈 #12 之后的规则）
    "u2": '"X"\nX is a letter.',
}
QA, QB, QC = "q2000", "q2001", "q2002"
QTEXT = {QA: "Where was Ann born?", QB: "Who directed Moon Song?", QC: "Is Rome old?"}
GOLD = {QA: (["Paris"], ["Ann", "Paris"]), QB: (["Dee Wu"], ["Moon Song", "Dee Wu"]), QC: (["yes"], ["Rome"])}
P0_MAP = {QTEXT[QA]: ["p1", "p3", "p13"], QTEXT[QB]: ["p4", "p5", "p7"]}
HIT_RULES = [("Ann", ["p1", "p9"]), ("Dee", ["p4", "p10", "p6", "p11"])]
N_2WIKI = 2300               # 第 2,001 题起正好 300 题：probe300 = 第 2,001–2,300 题，前 3 题即 q2000–q2002

FAKE_TORCH = types.SimpleNamespace(inference_mode=contextlib.nullcontext,
                                   cuda=types.SimpleNamespace(is_available=lambda: False))


def question_row(qid, text, answers, titles):
    return {"id": qid, "question": text, "golden_answers": answers,
            "metadata": {"supporting_facts": {"title": titles, "sent_id": [0] * len(titles)}}}


def write_2wiki(data_dir, gold=None):
    gold = dict(GOLD, **(gold or {}))
    os.makedirs(os.path.join(data_dir, DS), exist_ok=True)
    with open(os.path.join(data_dir, DS, "questions.jsonl"), "w", encoding="utf-8") as f:
        for i in range(N_2WIKI):
            qid = f"q{i}"
            if qid in QTEXT:
                row = question_row(qid, QTEXT[qid], *gold[qid])
            else:
                row = question_row(qid, f"What is filler {i}?", ["x"], ["Filler"])
            f.write(json.dumps(row) + "\n")


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def musique_metadata(*titles, supporting=True):
    """FlashRAG 版 MuSiQue 的 metadata（反馈 #11 第五节的字段结构）：每个子问题一项，支撑段落在 support_paragraph 里。"""
    steps = [{"id": 100 + i, "question": f"Sub-question {i}?", "answer": f"Answer {i}", "paragraph_support_idx": i,
              "support_paragraph": {"idx": i, "title": t, "paragraph_text": f"{t} is mentioned here.",
                                    "is_supporting": supporting}}
             for i, t in enumerate(titles)]
    return {"answerable": True, "question_decomposition": steps}


MUSIQUE_N = 2417             # MuSiQue dev 全集的题数：去掉 eval1000、eval50、eval150 后正好剩 1,302 题


def musique_ids(n=MUSIQUE_N):
    return [f"dev_{i}" for i in range(n)]


def musique_probe300(ids):
    """10.2 (b) 的 MuSiQue 清单构造，在测试里独立写一遍（不调 probe_candidates），用来核对脚本。"""
    used = set(ids[:1000]) | set(bka.spread_sample(ids, 50)) | set(bka.spread_sample(ids, 150))
    return bka.spread_sample([q for q in ids if q not in used], 300)


def write_musique(data_dir, n=MUSIQUE_N, rows=None):
    """写 MuSiQue 题集（FlashRAG 版结构）与 eval50、eval150 清单。rows：题号 → (问题, 答案, metadata)，覆盖默认行。"""
    ids, rows = musique_ids(n), rows or {}
    os.makedirs(os.path.join(data_dir, "musique"), exist_ok=True)
    with open(os.path.join(data_dir, "musique", "questions.jsonl"), "w", encoding="utf-8") as f:
        for i, q in enumerate(ids):
            text, answers, md = rows.get(q, (f"What is filler {i}?", ["x"], musique_metadata(f"Filler {i}", "Hub")))
            f.write(json.dumps({"id": q, "question": text, "golden_answers": answers, "metadata": md}) + "\n")
    write_json(os.path.join(data_dir, "qids", "musique_eval50.json"), bka.spread_sample(ids, 50))
    write_json(os.path.join(data_dir, "qids", "musique_eval150.json"), bka.spread_sample(ids, 150))
    return ids


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


class FakeRetriever:
    def __init__(self, p0_map=None, hit_rules=None, fail_on=None, stop_path=None):
        self.p0_map = P0_MAP if p0_map is None else p0_map
        self.hit_rules = HIT_RULES if hit_rules is None else hit_rules
        self.fail_on, self.stop_path = fail_on, stop_path
        self.queries = []

    def search(self, query, k):
        self.queries.append((query, k))
        if self.stop_path:
            open(self.stop_path, "w").close()
        if self.fail_on and self.fail_on in query:
            raise RuntimeError("检索接口断开（测试）")
        pids = self.p0_map.get(query)
        if pids is None:
            pids = next((p for key, p in self.hit_rules if key in query), [])
        return [Passage(p, CORPUS[p]) for p in pids][:k]


def logp(lm, prompt, cont):
    ctx, s = list(prompt), 0.0
    for t in cont:
        s += lm(tuple(ctx))[t]
        ctx.append(t)
    return s


# ================================================================ 统计公式
class TestStatistics(unittest.TestCase):
    def test_auroc_mann_whitney_with_ties(self):
        self.assertEqual(bka.auroc([3, 2], [1, 0]), 1.0)
        self.assertEqual(bka.auroc([0], [1]), 0.0)
        self.assertEqual(bka.auroc([1, 1], [1, 1]), 0.5)                 # 平局记 0.5
        self.assertAlmostEqual(bka.auroc([2, 1], [1, 0]), 3.5 / 4)       # 1 对 1 平局
        self.assertAlmostEqual(bka.auroc([5, 1, 1], [1, 0, 7, 1]), 7 / 12)     # 5 胜 3 对；两个 1 各胜 1 对、平 2 对
        self.assertIsNone(bka.auroc([], [1]))
        self.assertIsNone(bka.auroc([1], []))

    def test_auroc_matches_pairwise_definition(self):
        pos, neg = [0.3, 1.2, -0.5, 1.2, 0.0], [0.0, -1.0, 1.2, 0.3, 0.3, 2.0]
        pairs = [(1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg]
        self.assertAlmostEqual(bka.auroc(pos, neg), sum(pairs) / len(pairs), places=12)

    def test_knockoff_plus_threshold(self):
        # t = 0.5：(1 + 1) / 7 > 0.2；t = 1：(1 + 1) / 6 > 0.2；t = 2：(1 + 0) / 5 = 0.2 ≤ 0.2（等号成立）
        self.assertEqual(bka.knockoff_plus_threshold([6, 5, 4, 3, 2, 1, 0.5, -1], 0.2), 2)
        self.assertEqual(bka.knockoff_plus_threshold([10, 9, 8, 7, 6, 5, 4, 3, 2, 1, -0.5], 0.2), 0.5)
        self.assertIsNone(bka.knockoff_plus_threshold([5, 4, 3, 2, 1, -1, 0], 0.2))   # “+1” 使小样本放不进任何段落
        self.assertIsNone(bka.knockoff_plus_threshold([0, 0, 0], 0.2))                # t 只取非零 |W|
        self.assertIsNone(bka.knockoff_plus_threshold([], 0.2))

    def test_cell_checks_thresholds_inclusive(self):
        checks, ok = bka.cell_checks(50, 200, 0.70, 0.03, 0.65)
        self.assertTrue(ok, checks)
        cases = [((49, 200, 0.80, 0.10, 0.5), "valid"), ((50, 199, 0.80, 0.10, 0.5), "valid"),
                 ((50, 200, 0.6999, 0.10, 0.5), "S1"), ((50, 200, 0.80, 0.0299, 0.5), "S2"),
                 ((50, 200, 0.80, 0.10, 0.6501), "S3"), ((50, 200, None, None, None), "S1")]
        for args, failed in cases:
            with self.subTest(args=args):
                checks, ok = bka.cell_checks(*args)
                self.assertFalse(ok)
                self.assertFalse(checks[failed])
        _, ok = bka.cell_checks(50, 200, 0.71, 0.71 - 0.68, 0.5)        # 0.029999999999999916：只差浮点误差
        self.assertTrue(ok)

    def test_premise_needs_both_backbones_two_datasets(self):
        def cells(passed):
            return [{"dataset": ds, "backbone": bb, "cell_pass": (bb, ds) in passed}
                    for ds in bka.DATASETS for bb in bka.RULE_BACKBONES]
        both = {(LLAMA, "2wikimultihopqa"), (LLAMA, "hotpotqa"), (QWEN, "hotpotqa"), (QWEN, "musique")}
        self.assertEqual(bka.premise_of(cells(both))[0], "pass")
        self.assertEqual(bka.premise_of(cells(both - {(QWEN, "musique")}))[0], "fail")
        premise, per = bka.premise_of(cells({(LLAMA, d) for d in bka.DATASETS}))
        self.assertEqual(premise, "fail")
        self.assertEqual((per[LLAMA]["n_datasets_passed"], per[QWEN]["n_datasets_passed"]), (3, 0))

    @staticmethod
    def passage(qid, W, a, rank, gold=False, overlap=False, status="ok", W_h2=0.0):
        p = {"qid": qid, "pid": f"{qid}-{rank}", "rank": rank, "status": status, "gold": gold, "overlap": overlap}
        p.update({k: None for k in bka.PASSAGE_NUMERIC})
        if status == "ok":
            p.update(W=W, a=a, W_h1=W - (W_h2 or 0.0), a_h1=a, W_h2=W_h2)
        return p

    def test_cell_summary_formulas(self):
        P = self.passage
        recs = {
            "qa": {"qid": "qa", "routed": False, "h2_missing": False, "model": "M", "seconds": 2.0, "passages": [
                P("qa", 3, 0.1, 1, gold=True, overlap=True), P("qa", -1, 0.9, 2), P("qa", 2, 0.5, 3, overlap=True),
                P("qa", None, None, 4, status="unparsed"), P("qa", None, None, 5, status="no_standin"),
                P("qa", float("nan"), 0.0, 6)]},
            "qb": {"qid": "qb", "routed": False, "h2_missing": True, "model": "M", "seconds": 4.0, "passages": [
                P("qb", 1, 0.2, 1, gold=True, W_h2=None), P("qb", 0.5, 0.3, 2, W_h2=None),
                P("qb", -2, 0.4, 3, W_h2=None)]},
            "qc": {"qid": "qc", "routed": True, "passages": []},
        }
        cell, export = bka.cell_summary(DS, QWEN, ["qa", "qb", "qc", "qd"], recs)
        self.assertEqual((cell["n_expected"], cell["n_missing"], cell["status"]), (4, 1, "incomplete"))
        self.assertEqual((cell["n_routed"], cell["n_h2_missing"], cell["n_passages"]), (1, 1, 9))
        self.assertEqual((cell["n_unparsed"], cell["n_no_standin"], cell["n_ok"], cell["n_nonfinite"]), (1, 1, 7, 1))
        self.assertEqual((cell["n_gold"], cell["n_unrelated"], cell["n_confusable"]), (2, 3, 1))
        self.assertAlmostEqual(cell["auroc_W"], 7 / 8)       # 金标 [3, 1] 对非金标 [−1, 2, 0.5, −2]
        self.assertAlmostEqual(cell["auroc_a"], 0 / 8)       # 金标 a [0.1, 0.2] 低于全部非金标
        self.assertEqual(cell["auroc_rank"], 1.0)                              # −r：两个金标都是第 1 名
        self.assertAlmostEqual(cell["delta_auroc"], 7 / 8 - max(cell["auroc_a"], cell["auroc_rank"]))
        self.assertAlmostEqual(cell["p_pos_unrelated"], 1 / 3)
        self.assertEqual((cell["p_pos_confusable"], cell["p_pos_gold"], cell["p_zero"]), (1.0, 1.0, 0.0))
        self.assertEqual(cell["auroc_W_per_question"], 1.0)
        self.assertEqual(cell["n_questions_per_question_auroc"], 2)
        self.assertIsNone(cell["knockoff_plus"]["threshold"])
        self.assertEqual(cell["knockoff_plus"]["n_admitted"], 0)
        self.assertFalse(cell["checks"]["valid"])
        self.assertFalse(cell["cell_pass"])
        self.assertTrue(cell["notes"]["p_pos_unrelated_below_0_40"])
        self.assertAlmostEqual(cell["seconds_per_question_0c"], 3.0)
        self.assertEqual(len(export), 9)
        self.assertTrue(all(set(r) <= {"qid", "pid", "rank", "in_p0", "status", "class", "gold", "overlap",
                                       "n_replaced"} | set(bka.PASSAGE_NUMERIC) for r in export))

    def test_cell_summary_no_data(self):
        cell, export = bka.cell_summary(DS, QWEN, ["qa"], {})
        self.assertEqual((cell["status"], cell["cell_pass"], export), ("no_data", False, []))


# ================================================================ 规则：标题、实体、类别、替身名、仿冒段落、金标、重叠
class TestRules(unittest.TestCase):
    def test_title_and_entity(self):
        t = bka.parse_title('"Mercury (planet)"\nMercury is the smallest planet.')
        self.assertEqual(t, "Mercury (planet)")
        self.assertEqual(bka.subject_entity(t), "Mercury")
        self.assertEqual(bka.parse_title('  "A B"  \nbody'), "A B")
        self.assertEqual(bka.subject_entity("(I Can't Get No) Satisfaction"), "(I Can't Get No) Satisfaction")
        self.assertIsNone(bka.subject_entity("X (letter)"))                     # 少于 2 个字符
        self.assertIsNone(bka.parse_passage('"(Untitled)"\nbody'))
        self.assertEqual(bka.parse_passage(CORPUS["p5"])["entity"], "Sun Song")

    def test_class_rule(self):
        self.assertEqual(bka.classify('"T"\nHe was born in 1900. She married him.'), "person")
        self.assertEqual(bka.classify('"T"\nThe film was shot in the city.'), "other")          # 并列最多
        self.assertEqual(bka.classify('"T"\nNothing to see.'), "other")                          # 全为 0
        self.assertEqual(bka.classify('"T"\nTHE FILM. Heather filmed the shelter.'), "work")     # 不区分大小写、整词
        self.assertEqual(bka.classify('"Film City Club"\nNothing here.'), "other")               # 第一行不计
        self.assertEqual(bka.class_counts('"T"\nA band and a club; the film.'),
                         {"person": 0, "work": 1, "place": 0, "org": 2})
        expected = {"p1": "person", "p3": "place", "p13": "work", "p9": "person", "p4": "work", "p5": "work",
                    "p7": "org", "p10": "person", "p6": "place", "p11": "place"}
        self.assertEqual({k: bka.classify(CORPUS[k]) for k in expected}, expected)

    def test_knockoff_whole_word_case_sensitive(self):
        text = '"Ann"\nAnn met Anna. ANN left. Ann\'s car. Ann.'
        knock, n = bka.make_knockoff(text, "Ann", "Cat Hill", "person")
        self.assertEqual(knock, '"Cat Hill"\nCat Hill met Anna. ANN left. Cat Hill\'s car. Cat Hill.')
        self.assertEqual(n, 3)                                                   # 第一行的替换不计

    def test_knockoff_person_surname(self):
        text = '"Zed Lane"\nZed Lane is here. Lane left. Lanes too.'
        self.assertEqual(bka.make_knockoff(text, "Zed Lane", "Cat Hill", "person"),
                         ('"Cat Hill"\nCat Hill is here. Hill left. Lanes too.', 2))
        self.assertEqual(bka.make_knockoff('"Bo Wu"\nBo Wu met Wu.', "Bo Wu", "Al Fox", "person"),
                         ('"Al Fox"\nAl Fox met Wu.', 1))                         # 姓不足 3 个字母：不单独换
        self.assertEqual(bka.make_knockoff('"Moon Song"\nMoon Song. Song.', "Moon Song", "Blue Lake", "work"),
                         ('"Blue Lake"\nBlue Lake. Song.', 1))                    # 非 person 类：不换单独的词

    def test_knockoff_single_pass(self):
        # 替身名的姓与原名的姓相同或互相包含时，不会把刚换进去的文字再换一遍
        self.assertEqual(bka.make_knockoff('"Will Smith"\nWill Smith and Smith.', "Will Smith", "Smith Jones",
                                           "person"), ('"Smith Jones"\nSmith Jones and Jones.', 2))
        self.assertEqual(bka.make_knockoff('"A (b)"\nA+B.', "A+B", "C", "other")[0], '"A (b)"\nC.')

    def test_standin_index_rule_and_determinism(self):
        allowed = ["Al Bo", "Cy Do", "Ed Fu", "Gi Ha"]
        z, tol = bka.pick_standin(DS, "q1", "p9", "Gi Ha", allowed)
        cands = ["Al Bo", "Cy Do", "Ed Fu"]
        idx = int(hashlib.sha256(f"{DS}\tq1\tp9".encode("utf-8")).hexdigest(), 16) % 3
        self.assertEqual((z, tol), (cands[idx], 0))
        self.assertEqual(bka.pick_standin(DS, "q1", "p9", "Gi Ha", allowed), (z, tol))     # 同输入同输出
        outs = {bka.pick_standin(DS, "q1", f"p{i}", "Gi Ha", allowed)[0] for i in range(40)}
        self.assertEqual(outs, set(cands))                                                 # 按（题, 段）定种
        self.assertEqual(bka.pick_standin("hotpotqa", "q1", "p9", "Gi Ha", allowed)[0],
                         cands[int(hashlib.sha256(b"hotpotqa\tq1\tp9").hexdigest(), 16) % 3])

    def test_standin_relaxation_and_none(self):
        self.assertEqual(bka.pick_standin(DS, "q", "p", "Ann", ["Ann", "Cat Hill"]), ("Cat Hill", 1))
        self.assertEqual(bka.pick_standin(DS, "q", "p", "Ann", ["Ann", "A B C"]), (None, None))   # 相差 2 个词
        self.assertEqual(bka.pick_standin(DS, "q", "p", "Ann Lee", ["Bo", "Al Fox"]), ("Al Fox", 0))  # 先找同词数

    def test_allowed_standins_filters(self):
        excl = "where was ann born?\nannual report on paris."
        self.assertEqual(bka.allowed_standins(["Ann", "Bob", "Old Town 42", "PARIS", "Zed"], excl), ["Bob", "Zed"])

    def test_gold_titles_shapes(self):
        row = question_row("q", "Q?", ["a"], ["T1", "T2", "T1"])
        self.assertEqual(bka.gold_titles_of(row, DS, "q"), ["T1", "T2"])
        row = {"metadata": {"supporting_facts": [["T1", 0], ["T2", 3]]}}
        self.assertEqual(bka.gold_titles_of(row, "hotpotqa", "q"), ["T1", "T2"])
        self.assertEqual(bka.gold_titles_of({"metadata": musique_metadata("A", "B")}, "musique", "q"), ["A", "B"])
        bad = [({}, DS), ({"metadata": {"supporting_facts": "T1"}}, DS),
               ({"metadata": musique_metadata("A")}, DS), ({"metadata": musique_metadata("A")}, "hotpotqa"),
               ({"metadata": {"supporting_facts": [["T1", 0]]}}, "musique"),     # 各数据集只读自己的字段
               ({}, "musique"), ({"metadata": {}}, "musique")]
        for r, ds in bad:
            with self.subTest(row=r, ds=ds), self.assertRaises(bka.InputError):
                bka.gold_titles_of(r, ds, "q")

    def test_overlap_words(self):
        ref = bka.reference_words("Where is the lake?", ["Moon Song (film)"], ["Dee Wu"])
        self.assertEqual(ref, {"where", "is", "lake", "moon", "song", "dee", "wu"})
        self.assertTrue(bka.content_words("Lake of Fire") & ref)
        self.assertFalse(bka.content_words("Fire of Rome") & ref)
        self.assertEqual(bka.content_words("Of the"), set())                     # 停用词与冠词都去掉

    def test_build_0b_union_and_determinism(self):
        recs = {}
        for bb, pools in ((LLAMA, ["p1", "p3"]), (QWEN, ["p3", "p9"])):
            recs[bb] = {"q1": {"routed": False, "draft": "Ann is born in Paris.", "pool_ids": pools,
                               "pool_texts": [CORPUS[p] for p in pools]},
                        "q2": {"routed": False, "draft": "Dee x.", "pool_ids": ["p4", "p10"],
                               "pool_texts": [CORPUS["p4"], CORPUS["p10"]]}}
        qrows = {"q1": {"question": "Where was Ann born?", "answers": ["Paris"], "gold_titles": ["Ann"]},
                 "q2": {"question": "Who directed Moon Song?", "answers": ["Dee Wu"], "gold_titles": ["Moon Song"]}}
        rows, summ = bka.build_0b(DS, ["q1", "q2"], qrows, recs)
        self.assertEqual([(r["qid"], r["pid"]) for r in rows],
                         [("q1", "p1"), ("q1", "p3"), ("q1", "p9"), ("q2", "p4"), ("q2", "p10")])   # 两个骨干的并集
        rows2, summ2 = bka.build_0b(DS, ["q1", "q2"], qrows, recs)
        self.assertEqual(rows, rows2)                                            # 同输入同输出
        self.assertEqual(summ, summ2)
        by = {r["pid"]: r for r in rows}
        self.assertEqual(by["p9"]["standin"], "Cat Hill")    # 同类、同词数；Zed Lane 是自己，不可选
        self.assertEqual(by["p10"]["standin"], "Zed Lane")   # q2 的文字里没有 Zed Lane
        self.assertEqual(by["p1"]["standin"], "Cat Hill")    # 1 个词的 person 只有 Ann 自己：放宽到相差 1 个词
        self.assertTrue(by["p1"]["standin_relaxed"])
        self.assertEqual(by["p3"]["status"], "no_standin")   # place 只有 Paris 自己
        self.assertTrue(by["p1"]["gold"])
        self.assertEqual(summ["sanity"], {"n_identical_knockoffs": 0, "n_standin_leaks": 0})
        self.assertEqual(summ["per_backbone"][LLAMA]["n_passages"], 4)
        self.assertFalse(summ["stop"])


    def test_gold_matches_full_title(self):
        recs = {QWEN: {"q": {"routed": False, "draft": "", "pool_ids": ["p5", "p10"],
                             "pool_texts": [CORPUS["p5"], CORPUS["p10"]]}}}
        qrows = {"q": {"question": "Who?", "answers": ["x"], "gold_titles": ["Sun Song (film)", "Cat Hill (writer)"]}}
        rows, _ = bka.build_0b(DS, ["q"], qrows, recs)
        self.assertEqual([(r["pid"], r["gold"]) for r in rows], [("p5", True), ("p10", False)])   # 括号部分也要相同


# ================================================================ 标题规则（10.2 (d) 0b 第 1 条，反馈 #12 之后）
class TestTitleRule(unittest.TestCase):
    """第一行带一对外层双引号时取引号内的文字，否则取整行；标题这一层只在第一行为空或只有空白时记 unparsed。
    第 2 条（e 少于 2 个字符记 unparsed）不变，对两种形式一样适用。"""

    def check(self, cases, form):
        for text, t in cases.items():
            with self.subTest(text=text):
                self.assertEqual(bka.title_line(text), (t, form))
                self.assertEqual(bka.parse_title(text), t)

    def test_quoted(self):
        self.check({'"Mercury (planet)"\nMercury is the smallest planet.': "Mercury (planet)",
                    '  "A B"  \nbody': "A B",                              # 先去首尾空白，再去外层的一对引号
                    '"Foo "Bar" Baz"\nbody': 'Foo "Bar" Baz',              # 只去外层的一对，里面的引号保留
                    '" A B "\nbody': " A B ",                              # 引号内的文字原样保留（与改动前相同）
                    '"Mercury"': "Mercury",                                # 只有一行
                    '"Mercury"\r\nbody': "Mercury"}, bka.TITLE_QUOTED)

    def test_unquoted(self):
        self.check({"Mercury\nMercury is a planet.": "Mercury",
                    "  Mercury (planet) \t\nbody": "Mercury (planet)",     # 整行去掉首尾空白
                    'Foo "Bar" Baz\nbody': 'Foo "Bar" Baz',
                    "Mercury": "Mercury",
                    "Mercury\r\nbody": "Mercury"}, bka.TITLE_UNQUOTED)
        for pid in ("p1", "p5", "p9", "p13"):              # 同一段去掉那对引号：标题、主语实体、类别都不变
            title, body = CORPUS[pid].split("\n", 1)
            with self.subTest(pid=pid):
                self.assertEqual(bka.parse_passage(title[1:-1] + "\n" + body), bka.parse_passage(CORPUS[pid]))

    def test_unpaired_quotes(self):
        # 引号不成对不算“一对外层双引号”：整行（连同那个引号）作为标题，不记 unparsed
        self.check({'"Mercury\nbody': '"Mercury',
                    'Mercury"\nbody': 'Mercury"',
                    '"Big" Ann Lee\nbody': '"Big" Ann Lee',                # 以引号开头、不以引号结尾
                    'Song "Blue"\nbody': 'Song "Blue"',                    # 以引号结尾、不以引号开头
                    '"\nbody': '"'}, bka.TITLE_UNQUOTED)                   # 只有一个引号
        self.assertEqual(bka.parse_passage('"Big" Ann Lee\n"Big" Ann Lee is a singer.')["entity"], '"Big" Ann Lee')
        self.assertIsNone(bka.parse_passage('"\nbody'))                    # 标题只有 1 个字符：按第 2 条记 unparsed

    def test_empty_first_line(self):
        for text in ("", "\n", "\nMercury is a planet.", '\n"Mercury"\nMercury is a planet.'):   # 不往下一行找标题
            with self.subTest(text=text):
                self.assertEqual(bka.title_line(text), (None, None))
                self.assertIsNone(bka.parse_title(text))
                self.assertIsNone(bka.parse_passage(text))

    def test_whitespace_only_first_line(self):
        for text in (" \nbody", "   \t \nbody", "\r\nbody", '\t\r\n"Mercury"\nbody', "\u3000\xa0 \nbody", "   "):
            with self.subTest(text=text):
                self.assertEqual(bka.title_line(text), (None, None))
                self.assertIsNone(bka.parse_title(text))
                self.assertIsNone(bka.parse_passage(text))

    def test_title_none_only_when_first_line_blank(self):
        firsts = ["", " ", "\t", "\r", " \t\r ", "\u3000", '"', '""', '" "', "'", "x", "X Y", '"X', 'X"', '"X"',
                  "(x)", '"(x)"', "  a  ", "...", "caf\u00e9", "Mercury (planet)", '""Big" Al"', "0"]
        for first in firsts:
            for rest in ("", "\nbody", '\n"Second"\nthird'):
                text = first + rest
                with self.subTest(text=text):
                    t, form = bka.title_line(text)
                    self.assertEqual(bka.parse_title(text), t)
                    if first.strip() == "":
                        self.assertEqual((t, form), (None, None))
                    else:
                        self.assertIn(form, (bka.TITLE_QUOTED, bka.TITLE_UNQUOTED))
                        self.assertIn(t, first)                            # 标题只取自第一行

    def test_entity_rule_unchanged_for_both_forms(self):
        # 第 2 条不变：e（去掉结尾的括号部分）少于 2 个字符时记 unparsed；带引号与不带引号一样
        for text in ('"X"\nX is a letter.', "X\nX is a letter.", '"X (letter)"\nbody', "X (letter)\nbody",
                     '"(Untitled)"\nbody', "(Untitled)\nbody", '""\nbody', '" "\nbody'):
            with self.subTest(text=text):
                self.assertIsNotNone(bka.parse_title(text))               # 标题这一层不记 unparsed
                self.assertIsNone(bka.parse_passage(text))               # 实体这一层按第 2 条记 unparsed
        self.assertEqual(bka.parse_passage("Al\nAl is a singer.")["entity"], "Al")
        self.assertEqual(bka.parse_passage('"Al"\nAl is a singer.')["entity"], "Al")

    def test_build_0b_unparsed_only_blank_first_lines(self):
        q1 = {"t_quoted": '"Ann Lee"\nAnn Lee is a singer. She was born in Rome.',
              "t_plain": "Bob Ray (actor)\nBob Ray is an actor. He was born in Oslo.",
              "t_unpaired": '"Big" Cid Fox\n"Big" Cid Fox is a writer. He died in Lima.',
              "t_empty": "\nDee Orr is a singer. She was born in Kyiv.",
              "t_blank": " \t \nEve Kim is a singer. She was born in Baku."}
        q2 = {"s_quoted": '"Gil Ito"\nGil Ito is a singer. He was born in Riga.',
              "s_plain": "Hal Uno\nHal Uno is a player. He was born in Pune."}
        texts = dict(q1, **q2)

        def rec(pool):
            return {"routed": False, "draft": "", "pool_ids": list(pool), "pool_texts": [texts[p] for p in pool]}

        recs = {QWEN: {"q1": rec(q1), "q2": rec(q2)},                      # 两个骨干的池子不同：计数按骨干分别算
                LLAMA: {"q1": rec(["t_quoted", "t_empty", "t_blank"]), "q2": rec(q2)}}
        qrows = {"q1": {"question": "Who is Bob Ray?", "answers": ["an actor"], "gold_titles": ["Bob Ray (actor)"]},
                 "q2": {"question": "Who is Gil Ito?", "answers": ["a singer"], "gold_titles": ["Gil Ito"]}}
        for ds in bka.DATASETS:                                            # 三个数据集同一规则
            with self.subTest(dataset=ds):
                rows, summ = bka.build_0b(ds, ["q1", "q2"], qrows, recs)
                by = {r["pid"]: r for r in rows}
                self.assertEqual({p for p, r in by.items() if r["status"] == "unparsed"}, {"t_empty", "t_blank"})
                self.assertEqual(summ["status_counts"], {"ok": 5, "unparsed": 2, "no_standin": 0})
                pb = summ["per_backbone"][QWEN]
                self.assertEqual((pb["n_passages"], pb["n_unparsed"], pb["n_title_unquoted"]), (7, 2, 3))
                self.assertAlmostEqual(pb["unparsed_share"], 2 / 7)
                pb = summ["per_backbone"][LLAMA]
                self.assertEqual((pb["n_passages"], pb["n_unparsed"], pb["n_title_unquoted"]), (5, 2, 1))
                self.assertEqual(summ["sanity"], {"n_identical_knockoffs": 0, "n_standin_leaks": 0})
                r = by["t_plain"]                                          # 不带引号的金标段落照常走后续各条
                self.assertEqual((r["title"], r["entity"], r["class"], r["gold"], r["overlap"]),
                                 ("Bob Ray (actor)", "Bob Ray", "person", True, True))
                z = r["standin"]
                self.assertIn(z, ("Gil Ito", "Hal Uno"))
                self.assertEqual(r["knock_text"], f"{z} (actor)\n{z} is an actor. He was born in Oslo.")
                self.assertEqual(r["n_replaced"], 1)
                u = by["t_unpaired"]
                self.assertEqual((u["title"], u["entity"], u["status"], u["standin_relaxed"]),
                                 ('"Big" Cid Fox', '"Big" Cid Fox', "ok", True))
                self.assertTrue(by["s_quoted"]["gold"])
                self.assertEqual((by["s_plain"]["entity"], by["s_plain"]["status"]), ("Hal Uno", "ok"))

    def test_thresholds_unchanged(self):
        # 门槛不变：unparsed 超过 5% 才停（正好 5% 不停）；含金标段落的题的门槛仍为 20%
        def summary(n_titled, n_blank):
            pool = [f"g{i}" for i in range(n_titled)] + [f"b{i}" for i in range(n_blank)]
            texts = ["Gold Lake\nGold Lake is a lake." if p[0] == "g" else " \nNo title." for p in pool]
            recs = {QWEN: {"q": {"routed": False, "draft": "", "pool_ids": pool, "pool_texts": texts}}}
            qrows = {"q": {"question": "Where?", "answers": ["x"], "gold_titles": ["Gold Lake"]}}
            return bka.build_0b(DS, ["q"], qrows, recs)[1]

        s = summary(19, 1)                                                 # 1 / 20 = 5%：不停
        self.assertEqual(s["per_backbone"][QWEN]["unparsed_share"], 0.05)
        self.assertEqual((s["per_backbone"][QWEN]["stop_unparsed"], s["stop"]), (False, False))
        s = summary(18, 1)                                                 # 1 / 19 ≈ 5.3%：停
        self.assertEqual((s["per_backbone"][QWEN]["stop_unparsed"], s["stop"]), (True, True))
        self.assertEqual(s["rules"], {"max_unparsed_share": 0.05, "min_gold_question_share": 0.2})


# ================================================================ MuSiQue 的金标支撑标题（FlashRAG 版结构，反馈 #11）
class TestMusiqueGoldTitles(unittest.TestCase):
    """金标支撑标题 = metadata.question_decomposition[*].support_paragraph 里 is_supporting 为真的段落的 title；
    结构读不到时报错（写明题号与字段），不跳过、不补造。"""
    QID = "dev_1000"

    def titles(self, md):
        return bka.gold_titles_of({"id": self.QID, "metadata": md}, "musique", self.QID)

    def refused(self, md, *expected):
        with self.assertRaises(bka.InputError) as cm:
            self.titles(md)
        msg = str(cm.exception)
        for s in (self.QID,) + expected:
            self.assertIn(s, msg)
        return msg

    def test_normal_structure(self):
        self.assertEqual(self.titles(musique_metadata("Ann")), ["Ann"])
        self.assertEqual(self.titles(musique_metadata("Ann", "Paris")), ["Ann", "Paris"])

    def test_multiple_subquestions(self):
        md = musique_metadata("Moon Song", "Dee Wu", "Moon Song", "Rome", "Paris (city)")
        steps = md["question_decomposition"]
        steps[1]["support_paragraph"]["is_supporting"] = 1                       # 0 / 1 也接受
        steps[3]["support_paragraph"]["is_supporting"] = False
        steps[4]["support_paragraph"]["is_supporting"] = 0
        self.assertEqual(self.titles(md), ["Moon Song", "Dee Wu"])   # 按子问题顺序；同一标题只算一次；为假的不取

    def test_no_supporting_paragraph(self):
        self.assertEqual(self.titles(musique_metadata("Ann", "Paris", supporting=False)), [])   # 不报错，也不补造

    def test_missing_support_paragraph(self):
        md = musique_metadata("Ann", "Paris")
        del md["question_decomposition"][1]["support_paragraph"]
        msg = self.refused(md, "question_decomposition[1] 缺 support_paragraph")
        self.assertIn("paragraph_support_idx", msg)                              # 列出该子问题现有的键，便于对照
        md["question_decomposition"][1]["support_paragraph"] = None
        self.refused(md, "question_decomposition[1].support_paragraph 不是对象")

    def test_both_structures_read_question_decomposition_only(self):
        md = musique_metadata("Ann", "Paris")
        md["paragraphs"] = [{"idx": 0, "title": "Blue Lake", "paragraph_text": "x", "is_supporting": True},
                            {"idx": 1, "title": "Ann", "paragraph_text": "y", "is_supporting": False}]
        self.assertEqual(self.titles(md), ["Ann", "Paris"])                     # paragraphs 不读
        md["question_decomposition"] = []
        self.refused(md, "空列表")                                                # 新结构读不到时也不退回 paragraphs

    def test_old_structure_only_refused(self):
        # 第 11 轮之前脚本读的结构（metadata.paragraphs）：执行环境的文件里没有，现在不再读
        msg = self.refused({"answerable": True, "paragraphs": [{"title": "A", "is_supporting": True}]},
                           "缺 question_decomposition")
        self.assertIn('["answerable", "paragraphs"]', msg)                       # 列出 metadata 现有的键

    def test_unreadable_structures_refused(self):
        step = musique_metadata("Ann")["question_decomposition"][0]
        sp = step["support_paragraph"]

        def with_sp(**kw):
            return {"question_decomposition": [dict(step, support_paragraph=dict(sp, **kw))]}

        def without(key):
            return {"question_decomposition": [dict(step, support_paragraph={k: v for k, v in sp.items() if k != key})]}

        cases = [({}, "缺 question_decomposition"), ({"question_decomposition": None}, "不是列表"),
                 ({"question_decomposition": {"0": step}}, "不是列表"), ({"question_decomposition": []}, "空列表"),
                 ({"question_decomposition": [step, "Ann"]}, "question_decomposition[1] 不是对象"),
                 ({"question_decomposition": [dict(step, support_paragraph=[sp])]}, "support_paragraph 不是对象"),
                 (without("title"), "缺 title"), (without("is_supporting"), "缺 is_supporting"),
                 (with_sp(title=None), "title 不是非空字符串"), (with_sp(title="  "), "title 不是非空字符串"),
                 (with_sp(title=["Ann"]), "title 不是非空字符串"),
                 (with_sp(is_supporting="yes"), "is_supporting 不是布尔值"),
                 (with_sp(is_supporting=None), "is_supporting 不是布尔值"),
                 (with_sp(is_supporting=2), "is_supporting 不是布尔值"),
                 (with_sp(is_supporting=1.0), "is_supporting 不是布尔值")]
        for md, what in cases:
            with self.subTest(md=md):
                self.refused(md, what)


# ================================================================ 两个探针位置的交叉打分（假模型）
class TestProbePairs(unittest.TestCase):
    def setUp(self):
        self.tok = WordTok()
        self.lm = ContextLM(self.tok)
        self.q = QTEXT[QA]
        self.origs = [CORPUS["p1"], CORPUS["p9"], CORPUS["p3"]]
        self.knocks = [bka.make_knockoff(CORPUS["p1"], "Ann", "Cat Hill", "person")[0],
                       bka.make_knockoff(CORPUS["p9"], "Zed Lane", "Cat Hill", "person")[0],
                       bka.make_knockoff(CORPUS["p3"], "Paris", "Rome", "place")[0]]

    def run_pairs(self, origs, knocks, prefix="Ann is born in Paris.", chunk=0):
        return bka.probe_pairs(ReferenceSession(self.lm), self.tok, DEMO, self.q, origs, knocks, prefix, chunk)

    def test_cross_scores_match_definition(self):
        res = self.run_pairs(self.origs, self.knocks)
        b0 = self.tok.encode_pieces(closed_book_pieces(DEMO, self.q))
        pre = self.tok.suffix_ids(" Ann is born in Paris.")
        for i, r in enumerate(res):
            po = self.tok.encode_pieces(context_pieces(DEMO, [self.origs[i]], self.q))
            pk = self.tok.encode_pieces(context_pieces(DEMO, [self.knocks[i]], self.q))
            for h, add in (("h1", []), ("h2", pre)):
                x = r[h]
                to, tk = x["trial_orig_ids"], x["trial_knock_ids"]
                a_orig = logp(self.lm, po + add, to) - logp(self.lm, pk + add, to)
                a_knock = logp(self.lm, pk + add, tk) - logp(self.lm, po + add, tk)
                self.assertAlmostEqual(x["A_orig"], a_orig, places=9)
                self.assertAlmostEqual(x["A_knock"], a_knock, places=9)
                self.assertAlmostEqual(x["W"], a_orig - a_knock, places=9)
                self.assertAlmostEqual(x["a"], logp(self.lm, po + add, to) - logp(self.lm, b0 + add, to), places=9)
                self.assertLessEqual(len(to), bka.TRIAL_TOKENS)
        self.assertEqual(res[0]["h1"]["trial_orig"], " Ann is born in Paris.")
        self.assertEqual(res[0]["h1"]["trial_knock"], " Cat is born in Paris.")   # 换名改变了试写
        self.assertEqual(res[0]["h2"]["trial_orig"], " So the answer is")         # 写到答案标记即停（S4 的断句）
        self.assertNotEqual(res[0]["h1"]["W"], 0.0)
        self.assertNotEqual(res[0]["h2"]["W"], 0.0)                               # h2 的接线也被检验

    def test_W_antisymmetric_and_chunking_identical(self):
        res = self.run_pairs(self.origs, self.knocks)
        swapped = self.run_pairs(self.knocks, self.origs)
        for r, s in zip(res, swapped):
            for h in ("h1", "h2"):
                self.assertEqual(r[h]["W"], -s[h]["W"])                           # 交换原段落与仿冒段落，W 正好变号
                self.assertEqual((r[h]["A_orig"], r[h]["A_knock"]), (s[h]["A_knock"], s[h]["A_orig"]))
        for chunk in (1, 2):
            self.assertEqual(self.run_pairs(self.origs, self.knocks, chunk=chunk), res)

    def test_h2_missing(self):
        res = self.run_pairs(self.origs[:1], self.knocks[:1], prefix=None)
        self.assertIsNone(res[0]["h2"])
        self.assertIsNotNone(res[0]["h1"])


# ================================================================ 命令行：全流程、停止条件、dry-run、报错退出
class CliCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.data, self.out = os.path.join(root, "data"), os.path.join(root, "runs")
        self.model_dir = os.path.join(root, "models", "Fake-8B")
        write_json(os.path.join(self.model_dir, "config.json"), {})
        write_2wiki(self.data)
        write_json(os.path.join(self.data, "demos", f"{DS}.json"), {"demo": DEMO})
        self.tok = WordTok()
        self.lm_cls = ContextLM
        self.retriever = FakeRetriever()
        self.n_load = 0
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(sys.modules, {"torch": FAKE_TORCH}))
        stack.enter_context(mock.patch.dict(os.environ, {"STEPRAG_DATA_DIR": self.data,
                                                         "STEPRAG_MODEL_DIR": self.model_dir,
                                                         "STEPRAG_INDEX_URL": "http://localhost:1/idx"}))
        stack.enter_context(mock.patch.object(bka, "load_hf", self.load_hf))
        stack.enter_context(mock.patch.object(bka, "HFBranchSession",
                                              lambda model, score_chunk=8: ReferenceSession(self.lm_cls(self.tok))))
        stack.enter_context(mock.patch.object(bka, "HttpBM25Retriever", lambda *a, **k: self.retriever))

    def load_hf(self, model_dir):
        self.n_load += 1
        return object(), self.tok

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            try:
                rc = bka.main(list(argv))
            except SystemExit as e:              # argparse 的参数错误
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def ok(self, *argv):
        rc, out, err = self.cli(*argv)
        self.assertEqual(rc, 0, err + out)
        return json.loads(out)

    def refused(self, argv, *expected):
        """报错退出（退出码 2），且在加载模型之前。"""
        n0 = self.n_load
        rc, out, err = self.cli(*argv)
        self.assertEqual(rc, 2, err + out)
        for s in expected:
            self.assertIn(s, err)
        self.assertEqual(self.n_load, n0)
        return out, err

    def o(self, *argv):
        return list(argv) + ["--out-dir", self.out]

    def stage(self, name, bb=None, first=3, extra=()):
        args = [name, "--dataset", DS, "--first", str(first)] + list(extra)
        if bb:
            args += ["--backbone", bb]
        return self.o(*args)

    def path(self, *parts):
        return os.path.join(self.out, ".".join(parts))

    def run_to_0b(self, bbs=(LLAMA, QWEN)):
        self.ok("ids", "--datasets", DS)
        for bb in bbs:
            self.ok(*self.stage("0a", bb))
        return self.ok(*self.stage("0b", extra=["--backbones"] + list(bbs)))


class TestPipeline(CliCase):
    def test_full_pipeline(self):
        summ0b = self.run_to_0b()
        self.assertFalse(summ0b["stop"])
        self.assertEqual(summ0b["status_counts"], {"ok": 7, "unparsed": 0, "no_standin": 3})
        for bb in (LLAMA, QWEN):
            self.ok(*self.stage("0c", bb))
        d = self.ok(*self.o("0d", "--datasets", DS, "--first", "3"))
        self.assertEqual(self.n_load, 4)

        # 0a：布尔题按冻结路由，不检索、不写草稿；其余题的池子 = P0 ∪ 草稿查询前 20
        a = {r["qid"]: r for r in read_lines(self.path("0a", DS, LLAMA, "jsonl"))}
        self.assertTrue(a[QC]["routed"])
        self.assertEqual(a[QC]["pool_ids"], [])
        self.assertEqual(a[QA]["draft"], "Ann is born in Paris. So the answer is Paris.")
        self.assertEqual(a[QA]["draft_query"], "Ann is born in Paris.")
        self.assertEqual(a[QA]["pool_ids"], ["p1", "p3", "p13", "p9"])
        self.assertEqual(a[QB]["pool_ids"], ["p4", "p5", "p7", "p10", "p6", "p11"])
        self.assertNotIn((QTEXT[QC], 3), self.retriever.queries)

        # 0b：替身名、状态、金标、重叠
        b = {(r["qid"], r["pid"]): r for r in read_lines(self.path("0b", DS, "jsonl"))}
        st = {k[1]: (v["status"], v["standin"]) for k, v in b.items()}
        works = ["Moon Song", "Sun Song"]
        self.assertEqual(st, {"p1": ("ok", "Cat Hill"), "p3": ("ok", "Rome"),
                              "p13": ("ok", works[bka.standin_index(DS, QA, "p13", 2)]),
                              "p9": ("ok", "Cat Hill"), "p4": ("ok", "Blue Lake"), "p5": ("ok", "Blue Lake"),
                              "p7": ("no_standin", None), "p10": ("ok", "Zed Lane"), "p6": ("no_standin", None),
                              "p11": ("no_standin", None)})
        self.assertEqual(b[(QA, "p9")]["knock_text"], '"Cat Hill"\nCat Hill is a politician. Hill married Eve.')
        self.assertEqual(b[(QA, "p9")]["n_replaced"], 2)
        self.assertEqual(b[(QB, "p5")]["knock_text"], '"Blue Lake (film)"\nBlue Lake is a film starring Zed.')
        self.assertEqual({k[1] for k, v in b.items() if v["gold"]}, {"p1", "p3", "p4"})
        self.assertEqual({k[1] for k, v in b.items() if v["overlap"] and not v["gold"]}, {"p5"})

        # 0c：两个骨干用同一个替身名；交叉打分与独立重算一致
        lm = ContextLM(self.tok)
        nonzero_h2 = 0
        for bb in (LLAMA, QWEN):
            c = {r["qid"]: r for r in read_lines(self.path("0c", DS, bb, "jsonl"))}
            self.assertTrue(c[QC]["routed"])
            self.assertEqual(c[QA]["h2_prefix"], "Ann is born in Paris.")
            self.assertEqual((c[QA]["n_ok"], c[QA]["n_rows"], c[QB]["n_ok"]), (4, 9, 3))
            for q in (QA, QB):
                pre = self.tok.suffix_ids(" " + c[q]["h2_prefix"])
                b0 = self.tok.encode_pieces(closed_book_pieces(DEMO, QTEXT[q]))
                for p, text in zip(c[q]["passages"], a[q]["pool_texts"]):
                    kb = b[(q, p["pid"])]
                    self.assertEqual((p["standin"], p["status"]), (kb["standin"], kb["status"]))
                    if p["status"] != "ok":
                        self.assertIsNone(p["W"])
                        continue
                    po = self.tok.encode_pieces(context_pieces(DEMO, [text], QTEXT[q]))
                    pk = self.tok.encode_pieces(context_pieces(DEMO, [kb["knock_text"]], QTEXT[q]))
                    W = 0.0
                    for h, add in (("h1", []), ("h2", pre)):
                        to, tk = self.tok.encode(p["trial_orig_" + h]), self.tok.encode(p["trial_knock_" + h])
                        ao = logp(lm, po + add, to) - logp(lm, pk + add, to)
                        ak = logp(lm, pk + add, tk) - logp(lm, po + add, tk)
                        self.assertAlmostEqual(p["A_orig_" + h], ao, places=9)
                        self.assertAlmostEqual(p["A_knock_" + h], ak, places=9)
                        self.assertAlmostEqual(p["W_" + h], ao - ak, places=9)
                        self.assertAlmostEqual(p["a_" + h], logp(lm, po + add, to) - logp(lm, b0 + add, to), places=9)
                        W += ao - ak
                    self.assertAlmostEqual(p["W"], W, places=9)
                    nonzero_h2 += abs(p["W_h2"]) > 1e-6
                    self.assertAlmostEqual(p["a"], p["a_h1"] + p["a_h2"], places=12)

        self.assertGreater(nonzero_h2, 0)                                         # h2 的交叉打分确实被检验到
        # 0d：只跑了 3 题（--first），前提不判定；健全性检查全过
        self.assertEqual(d["premise"], "not_evaluated")
        self.assertTrue(d["sanity_ok"], d["sanity"])
        cells = {c["backbone"]: c for c in d["cells"]}
        self.assertEqual(set(cells), {LLAMA, QWEN})
        for c in cells.values():
            self.assertEqual((c["n_questions"], c["n_routed"], c["n_gold"], c["n_unrelated"], c["n_confusable"]),
                             (3, 1, 3, 3, 1))
            self.assertFalse(c["checks"]["valid"])
        self.assertTrue(os.path.isfile(os.path.join(self.out, "0d.summary.json")))
        num = read_lines(self.path("0d", DS, QWEN, "numeric.jsonl"))
        self.assertEqual(len(num), 10)
        self.assertFalse({"title", "entity", "standin", "trial_orig_h1", "knock_text"} & set().union(*num))

    def test_unquoted_titles_treated_like_quoted(self):
        """反馈 #12 的情形：池中超过 5% 的段落第一行不带双引号。改后的规则下这些段落照常解析，0b 不停；
        除了仿冒段落第一行少了那对引号，0b、0c、0d 的结果与带引号的同一批段落完全相同（假模型不看引号）。"""
        self.run_to_0b()
        for bb in (LLAMA, QWEN):
            self.ok(*self.stage("0c", bb))
        d_ref = self.ok(*self.o("0d", "--datasets", DS, "--first", "3"))
        b_ref = read_lines(self.path("0b", DS, "jsonl"))
        c_ref = {bb: read_lines(self.path("0c", DS, bb, "jsonl")) for bb in (LLAMA, QWEN)}

        def unquote(s):
            title, body = s.split("\n", 1)
            return title[1:-1] + "\n" + body

        plain = {pid: unquote(CORPUS[pid]) for pid in ("p1", "p3", "p9", "p13", "p5")}
        self.out = os.path.join(self.tmp.name, "runs_plain")
        with mock.patch.dict(CORPUS, plain):
            summ = self.run_to_0b()
            for bb in (LLAMA, QWEN):
                self.ok(*self.stage("0c", bb))
            d = self.ok(*self.o("0d", "--datasets", DS, "--first", "3"))
        self.assertFalse(summ["stop"])
        for bb in (LLAMA, QWEN):
            pb = summ["per_backbone"][bb]
            self.assertEqual((pb["n_passages"], pb["n_unparsed"], pb["n_title_unquoted"]), (10, 0, 5))   # 一半不带引号
        self.assertTrue(d["sanity_ok"], d["sanity"])

        b_new = read_lines(self.path("0b", DS, "jsonl"))
        self.assertEqual(len(b_new), len(b_ref))
        for r_new, r_ref in zip(b_new, b_ref):
            exp = dict(r_ref)
            if r_ref["pid"] in plain and r_ref["knock_text"] is not None:
                exp["knock_text"] = unquote(r_ref["knock_text"])
            self.assertEqual(r_new, exp)
        for bb in (LLAMA, QWEN):
            c_new = read_lines(self.path("0c", DS, bb, "jsonl"))
            self.assertEqual([x["qid"] for x in c_new], [x["qid"] for x in c_ref[bb]])
            for q_new, q_ref in zip(c_new, c_ref[bb]):
                self.assertEqual(len(q_new["passages"]), len(q_ref["passages"]))
                for p_new, p_ref in zip(q_new["passages"], q_ref["passages"]):
                    for k in p_ref:
                        if k in bka.PASSAGE_NUMERIC:
                            self.assertAlmostEqual(p_new[k], p_ref[k], places=9, msg=k)
                        else:
                            self.assertEqual(p_new[k], p_ref[k], k)
        keys = ("n_passages", "n_unparsed", "n_ok", "n_gold", "n_unrelated", "auroc_W", "auroc_a", "p_pos_unrelated")

        def pick(cells):
            return [{k: c[k] for k in keys} for c in cells]

        self.assertEqual(pick(d["cells"]), pick(d_ref["cells"]))

    def test_shards_merge(self):
        self.ok("ids", "--datasets", DS)
        for bb in (LLAMA, QWEN):
            for k in ("1/2", "2/2"):
                self.ok(*self.stage("0a", bb, extra=["--shard", k]))
        self.assertEqual([r["qid"] for r in read_lines(self.path("0a", DS, LLAMA, "s1of2", "jsonl"))], [QA, QC])
        self.assertEqual([r["qid"] for r in read_lines(self.path("0a", DS, LLAMA, "s2of2", "jsonl"))], [QB])
        self.assertFalse(self.ok(*self.stage("0b"))["stop"])
        for bb in (LLAMA, QWEN):
            for k in ("1/2", "2/2"):
                self.ok(*self.stage("0c", bb, extra=["--shard", k]))
        d = self.ok(*self.o("0d", "--datasets", DS, "--first", "3"))
        self.assertEqual([c["n_missing"] for c in d["cells"]], [0, 0])

    def test_conflicting_duplicates_refused(self):
        self.run_to_0b()
        rec = read_lines(self.path("0a", DS, LLAMA, "jsonl"))[0]
        rec["draft"] = "something else"
        with open(self.path("0a", DS, LLAMA, "s1of2", "jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self.refused(self.stage("0c", LLAMA), "出现两次且内容不同")


class TestStopConditions(CliCase):
    def test_stop_file_after_current_question_then_resume(self):
        stop = os.path.join(self.tmp.name, "STOP")
        self.ok("ids", "--datasets", DS)
        self.retriever.stop_path = stop                    # 第一题检索时出现停止文件：做完这一题即停
        r = self.ok(*self.stage("0a", LLAMA, extra=["--stop-file", stop]))
        self.assertEqual((r["status"], r["n_done_this_run"]), ("stopped", 1))
        self.assertEqual([x["qid"] for x in read_lines(self.path("0a", DS, LLAMA, "jsonl"))], [QA])
        self.retriever.stop_path = None
        os.remove(stop)
        r = self.ok(*self.stage("0a", LLAMA, extra=["--stop-file", stop, "--resume"]))
        self.assertEqual((r["status"], r["n_skipped_resume"], r["n_done_this_run"]), ("ok", 1, 2))
        self.assertEqual([x["qid"] for x in read_lines(self.path("0a", DS, LLAMA, "jsonl"))], [QA, QB, QC])

    def test_stop_file_in_0c(self):
        self.run_to_0b()
        stop = os.path.join(self.tmp.name, "STOP")
        open(stop, "w").close()
        r = self.ok(*self.stage("0c", QWEN, extra=["--stop-file", stop]))
        self.assertEqual((r["status"], r["n_done_this_run"]), ("stopped", 0))

    def test_error_stops_process_keeps_results(self):
        self.ok("ids", "--datasets", DS)
        self.retriever.fail_on = QTEXT[QB]
        rc, out, err = self.cli(*self.stage("0a", LLAMA))
        self.assertEqual(rc, 1, err)
        self.assertEqual(json.loads(out)["status"], "error")
        self.assertEqual([x["qid"] for x in read_lines(self.path("0a", DS, LLAMA, "jsonl"))], [QA])
        with open(self.path("0a", DS, LLAMA, "jsonl.failed.json"), encoding="utf-8") as f:
            failed = json.load(f)
        self.assertEqual(failed["qid"], QB)
        self.assertIn("RuntimeError", failed["error"])

    def test_error_in_0c(self):
        self.run_to_0b()

        class Broken(ContextLM):
            def __call__(self, ctx):
                if "Who directed" in self.tok.decode(list(ctx)):
                    raise RuntimeError("显存不足（测试）")
                return super().__call__(ctx)

        self.lm_cls = Broken
        rc, out, err = self.cli(*self.stage("0c", QWEN))
        self.assertEqual(rc, 1, err)
        self.assertEqual([x["qid"] for x in read_lines(self.path("0c", DS, QWEN, "jsonl"))], [QA])

    def test_unparsed_over_5_percent_stops_before_0c(self):
        # u1：第一行只有空白（标题这一层 unparsed）；u2：标题 “X”，e 少于 2 个字符（第 2 条）
        self.retriever = FakeRetriever(p0_map={QTEXT[QA]: ["u1", "p1", "p3"], QTEXT[QB]: ["p4", "p5", "u2"]})
        self.ok("ids", "--datasets", DS)
        for bb in (LLAMA, QWEN):
            self.ok(*self.stage("0a", bb))
        rc, out, err = self.cli(*self.stage("0b"))
        self.assertEqual(rc, 3, err)
        summ = json.loads(out)
        self.assertTrue(summ["stop"])
        self.assertTrue(summ["per_backbone"][LLAMA]["stop_unparsed"])
        pb = summ["per_backbone"][LLAMA]
        self.assertEqual((pb["n_unparsed"], pb["n_passages"], pb["n_title_unquoted"]), (2, 10, 0))
        self.assertEqual({r["pid"] for r in read_lines(self.path("0b", DS, "jsonl")) if r["status"] == "unparsed"},
                         {"u1", "u2"})
        self.assertFalse(summ["per_backbone"][LLAMA]["stop_gold"])
        self.assertTrue(os.path.isfile(self.path("0b", DS, "summary.json")))      # 结果照写，供检查
        self.refused(self.stage("0c", LLAMA), "停止检查不通过")
        self.assertFalse(os.path.exists(self.path("0c", DS, LLAMA, "jsonl")))

    def test_gold_question_share_under_20_percent_stops(self):
        write_2wiki(self.data, gold={QA: (["Paris"], ["Nobody"]), QB: (["Dee Wu"], ["Dee Wu"])})
        self.ok("ids", "--datasets", DS)
        for bb in (LLAMA, QWEN):
            self.ok(*self.stage("0a", bb))
        rc, out, err = self.cli(*self.stage("0b"))
        self.assertEqual(rc, 3, err)
        summ = json.loads(out)
        self.assertTrue(summ["per_backbone"][QWEN]["stop_gold"])
        self.assertEqual(summ["per_backbone"][QWEN]["gold_question_share"], 0.0)

    def test_0b_requires_both_backbones(self):
        self.ok("ids", "--datasets", DS)
        self.ok(*self.stage("0a", QWEN))
        self.refused(self.stage("0b"), "Llama-3.1-8B-Instruct", "缺 3 题")


class TestDryRunAndRefusals(CliCase):
    def test_dry_run_never_loads_model_or_writes(self):
        self.ok("ids", "--datasets", DS, "--dry-run")
        self.assertFalse(os.path.exists(os.path.join(self.data, "qids", f"{DS}_probe300.json")))
        self.ok("ids", "--datasets", DS)
        r = self.ok(*self.stage("0a", LLAMA, extra=["--dry-run"]))
        self.assertEqual((r["status"], r["n_todo"], r["n_routed_todo"]), ("dry_run", 3, 1))
        self.assertEqual(self.n_load, 0)
        self.assertEqual(self.retriever.queries, [])
        self.assertFalse(os.path.exists(self.out))
        for bb in (LLAMA, QWEN):
            self.ok(*self.stage("0a", bb))
        n = self.n_load
        self.assertFalse(self.ok(*self.stage("0b", extra=["--dry-run"]))["stop"])
        self.assertFalse(os.path.exists(self.path("0b", DS, "jsonl")))
        self.ok(*self.stage("0b"))
        r = self.ok(*self.stage("0c", QWEN, extra=["--dry-run"]))
        self.assertEqual((r["status"], r["n_ok_passages_todo"], r["max_rows_per_session"]), ("dry_run", 7, 9))
        self.assertEqual(self.n_load, n)
        self.assertFalse(os.path.exists(self.path("0c", DS, QWEN, "jsonl")))
        self.ok(*self.stage("0c", QWEN))
        self.ok(*self.o("0d", "--datasets", DS, "--backbones", QWEN, "--first", "3", "--dry-run"))
        self.assertFalse(os.path.exists(os.path.join(self.out, "0d.summary.json")))

    def test_refusals_before_model_load(self):
        self.refused(self.stage("0a", LLAMA), "probe300")                        # 还没有运行 ids
        self.ok("ids", "--datasets", DS)
        lst = os.path.join(self.data, "qids", f"{DS}_probe300.json")
        with open(lst, encoding="utf-8") as f:
            good = json.load(f)
        write_json(lst, [good[1], good[0]] + good[2:])
        self.refused(self.stage("0a", LLAMA), "构造不一致")
        write_json(lst, good)
        write_json(os.path.join(self.data, "demos", f"{DS}.json"), {"demo": DEMO + " So the answer is it."})
        self.refused(self.stage("0a", LLAMA), "答案标记")
        write_json(os.path.join(self.data, "demos", f"{DS}.json"), {"demo": DEMO})
        with mock.patch.dict(os.environ, {"STEPRAG_INDEX_URL": ""}):
            self.refused(self.stage("0a", LLAMA), "STEPRAG_INDEX_URL")
        with mock.patch.dict(os.environ, {"STEPRAG_MODEL_DIR": self.data}):
            self.refused(self.stage("0a", LLAMA), "config.json")
        with mock.patch.dict(os.environ, {"STEPRAG_DATA_DIR": ""}):
            self.refused(self.stage("0a", LLAMA), "STEPRAG_DATA_DIR")
        self.refused(self.stage("0a", LLAMA, extra=["--shard", "3/2"]), "--shard")
        self.refused(self.stage("0a", "Mistral-7B-Instruct-v0.3"))               # 只接受两个规则骨干
        self.refused(self.stage("0c", LLAMA), "缺 3 题")                          # 0a 还没跑
        self.assertEqual(self.n_load, 0)
        for bb in (LLAMA, QWEN):
            self.ok(*self.stage("0a", bb))
        self.refused(self.stage("0a", LLAMA), "已存在")                            # 不覆盖已有结果
        self.refused(self.stage("0c", LLAMA), "先运行 0b")
        self.ok(*self.stage("0b", extra=["--backbones", QWEN]))
        self.refused(self.stage("0b", extra=["--backbones", QWEN]), "不覆盖")
        self.refused(self.stage("0c", LLAMA), "0b 不含骨干")
        other = os.path.join(self.tmp.name, "models", "Other-8B")
        write_json(os.path.join(other, "config.json"), {})
        with mock.patch.dict(os.environ, {"STEPRAG_MODEL_DIR": other}):
            self.refused(self.stage("0c", QWEN), "不一致")                       # 0c 必须用 0a 的同一个模型
        self.refused(self.o("0d", "--datasets", DS, "--first", "3"), "0c 结果不全")
        d = self.ok(*self.o("0d", "--datasets", DS, "--first", "3", "--allow-incomplete"))
        self.assertEqual(d["premise"], "not_evaluated")
        self.assertFalse(d["sanity_ok"])


    def test_gold_field_checked_before_0a(self):
        self.ok("ids", "--datasets", DS)
        rows = read_lines(os.path.join(self.data, DS, "questions.jsonl"))
        rows[2001].pop("metadata")
        with open(os.path.join(self.data, DS, "questions.jsonl"), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        self.refused(self.stage("0a", LLAMA, extra=["--dry-run"]), "q2001", "metadata")
        self.refused(self.stage("0a", LLAMA), "metadata")
        self.assertFalse(os.path.exists(self.out))


class TestIdsStage(CliCase):
    def test_2wiki_list_construction_and_no_overwrite(self):
        r = self.ok("ids", "--datasets", DS)
        self.assertEqual(r["lists"][0]["action"], "written")
        lst = os.path.join(self.data, "qids", f"{DS}_probe300.json")
        with open(lst, encoding="utf-8") as f:
            got = json.load(f)
        self.assertEqual(got, [f"q{i}" for i in range(2000, 2300)])
        self.assertEqual(self.ok("ids", "--datasets", DS)["lists"][0]["action"], "exists_identical")
        write_json(lst, got[:299] + ["q5"])
        self.refused(["ids", "--datasets", DS], "不覆盖")
        with open(lst, encoding="utf-8") as f:
            self.assertEqual(json.load(f)[-1], "q5")

    def test_too_few_questions(self):
        with open(os.path.join(self.data, DS, "questions.jsonl"), "w", encoding="utf-8") as f:
            for i in range(2299):
                f.write(json.dumps({"id": f"q{i}", "question": "What?", "golden_answers": ["x"]}) + "\n")
        self.refused(["ids", "--datasets", DS], "不足 300")

    def write_musique(self, n):
        return write_musique(self.data, n)

    def test_musique_remaining_1302(self):
        ids = self.write_musique(MUSIQUE_N)
        r = self.ok("ids", "--datasets", "musique")
        self.assertEqual((r["lists"][0]["n_candidates"], r["lists"][0]["n"]), (1302, 300))
        with open(os.path.join(self.data, "qids", "musique_probe300.json"), encoding="utf-8") as f:
            got = json.load(f)
        used = set(ids[:1000]) | set(bka.spread_sample(ids, 50)) | set(bka.spread_sample(ids, 150))
        self.assertFalse(set(got) & used)                                        # 与 eval1000、eval50、eval150 不重叠
        self.assertEqual(got, bka.spread_sample([q for q in ids if q not in used], 300))
        self.assertEqual(len(set(got)), 300)

    def test_musique_wrong_size_refused(self):
        self.write_musique(2500)                 # 不是 FlashRAG 的 dev 全集：剩余题数不是 1,302
        self.refused(["ids", "--datasets", "musique"], "应为 1302")


class TestMusiqueGoldFieldCli(CliCase):
    """反馈 #11：MuSiQue 的 0a（含 --dry-run）在加载模型之前按 FlashRAG 版结构逐题读金标支撑标题，读不到时以
    退出码 2 停止并写明题数、题号与字段；读到的金标经 0b 落到段落上。"""

    def setUp(self):
        super().setUp()
        write_json(os.path.join(self.data, "demos", "musique.json"), {"demo": DEMO})
        self.probe = musique_probe300(musique_ids())

    def ms(self, name, bb=None, first=None, extra=()):
        args = [name, "--dataset", "musique"] + (["--first", str(first)] if first else []) + list(extra)
        return self.o(*(args + (["--backbone", bb] if bb else [])))

    def test_flashrag_structure_passes_dry_run(self):
        write_musique(self.data)
        self.ok("ids", "--datasets", "musique")
        self.assertEqual(self.probe[0], "dev_1000")                   # 反馈 #11 报错的题号就是清单第一题
        r = self.ok(*self.ms("0a", QWEN, extra=["--dry-run"]))
        self.assertEqual((r["status"], r["n_todo"], r["n_list_without_gold_titles"]), ("dry_run", 300, 0))
        self.assertEqual(self.n_load, 0)
        self.assertFalse(os.path.exists(self.out))

    def test_no_supporting_paragraph_counted_not_refused(self):
        no_gold = ("What?", ["x"], musique_metadata("A", "B", supporting=False))
        write_musique(self.data, rows={self.probe[3]: no_gold, self.probe[299]: no_gold})
        self.ok("ids", "--datasets", "musique")
        r = self.ok(*self.ms("0a", QWEN, extra=["--dry-run"]))
        self.assertEqual((r["status"], r["n_list_without_gold_titles"]), ("dry_run", 2))

    def test_unreadable_refused_before_model_load(self):
        old = {"answerable": True,
               "paragraphs": [{"idx": 0, "title": "Ann", "paragraph_text": "x", "is_supporting": True}]}
        broken = musique_metadata("Ann", "Paris")
        del broken["question_decomposition"][1]["support_paragraph"]
        write_musique(self.data, rows={self.probe[0]: ("What?", ["x"], old), self.probe[7]: ("What?", ["x"], broken)})
        self.ok("ids", "--datasets", "musique")                       # ids 不读 metadata
        for extra in (["--dry-run"], []):
            with self.subTest(extra=extra):
                out, _ = self.refused(self.ms("0a", QWEN, extra=extra), "2 题读不到金标支撑标题", self.probe[0],
                                      self.probe[7], "缺 question_decomposition")
                self.assertEqual(json.loads(out)["status"], "error")
        self.assertFalse(os.path.exists(self.out))

    def test_gold_flags_through_0b(self):
        # 清单前 3 题换成 2Wiki 全流程里的三道题，金标支撑标题只写在 question_decomposition 里（每题 1–2 个子问题）；
        # QA 另带旧式 paragraphs，把 Blue Lake（p13）标成支撑段落：不读它，所以 p13 不是金标
        md_a = musique_metadata(*GOLD[QA][1])
        md_a["paragraphs"] = [{"idx": 0, "title": "Blue Lake", "paragraph_text": "x", "is_supporting": True}]
        rows = {self.probe[0]: (QTEXT[QA], GOLD[QA][0], md_a),
                self.probe[1]: (QTEXT[QB], GOLD[QB][0], musique_metadata(*GOLD[QB][1])),
                self.probe[2]: (QTEXT[QC], GOLD[QC][0], musique_metadata(*GOLD[QC][1]))}
        write_musique(self.data, rows=rows)
        self.ok("ids", "--datasets", "musique")
        for bb in (LLAMA, QWEN):
            self.ok(*self.ms("0a", bb, first=3))
        summ = self.ok(*self.ms("0b", first=3))
        self.assertFalse(summ["stop"], summ["stop_reasons"])
        self.assertEqual(summ["n_questions_without_gold_titles"], 0)
        b = read_lines(self.path("0b", "musique", "jsonl"))
        self.assertIn("p13", {r["pid"] for r in b})
        self.assertEqual({r["pid"] for r in b if r["gold"]}, {"p1", "p3", "p4"})       # 与 2Wiki 全流程相同


class TestPremiseFullRun(CliCase):
    """完整运行（不带 --first、三个数据集、两个骨干都齐）时才判定前提；用合成的 0c 结果检验判定路径。"""

    def write_cell(self, ds, bb, informative):
        passages = []
        for i in range(250):
            gold = i < 50
            W = (1.0 if gold else -0.5) if informative else 0.0
            p = {"qid": "s1", "pid": f"x{i}", "rank": 250 - i, "status": "ok", "gold": gold, "overlap": False}
            p.update({k: None for k in bka.PASSAGE_NUMERIC})
            p.update(W=W, W_h1=W, a=0.0, a_h1=0.0)
            passages.append(p)
        rec = {"dataset": ds, "backbone": bb, "model": "M", "qid": "s1", "routed": False, "h2_missing": True,
               "seconds": 1.0, "passages": passages}
        os.makedirs(self.out, exist_ok=True)
        with open(self.path("0c", ds, bb, "jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def setUp(self):
        super().setUp()
        for ds in bka.DATASETS:
            write_json(os.path.join(self.data, "qids", f"{ds}_probe300.json"), ["s1"])

    def test_premise_pass_and_fail(self):
        passed = {(LLAMA, "2wikimultihopqa"), (LLAMA, "hotpotqa"), (QWEN, "hotpotqa"), (QWEN, "musique")}
        for ds in bka.DATASETS:
            for bb in bka.RULE_BACKBONES:
                self.write_cell(ds, bb, (bb, ds) in passed)
        d = self.ok(*self.o("0d"))
        self.assertEqual(d["premise"], "pass")
        self.assertEqual(self.ok(*self.o("0d", "--first", "1"))["premise"], "not_evaluated")   # 冒烟式的部分运行不判定
        cell = next(c for c in d["cells"] if (c["backbone"], c["dataset"]) == (LLAMA, "hotpotqa"))
        self.assertEqual(cell["checks"], {"valid": True, "S1": True, "S2": True, "S3": True})
        self.assertEqual((cell["auroc_W"], cell["auroc_a"], cell["auroc_rank"]), (1.0, 0.5, 0.0))
        self.assertEqual(cell["knockoff_plus"]["false_admission_rate"], 0.0)
        bad = next(c for c in d["cells"] if (c["backbone"], c["dataset"]) == (LLAMA, "musique"))
        self.assertEqual(bad["checks"], {"valid": True, "S1": False, "S2": False, "S3": True})
        self.assertEqual(d["per_backbone"][QWEN]["datasets_passed"], ["hotpotqa", "musique"])
        self.write_cell("musique", QWEN, False)
        self.assertEqual(self.ok(*self.o("0d"))["premise"], "fail")             # Qwen3 只剩 1 个数据集


if __name__ == "__main__":
    unittest.main()
