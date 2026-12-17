# -*- coding: utf-8 -*-
"""指南第 15 节（J1b，W1-1217-05）的规则单测：k1probe/k2.py（计划文法、抽取行、跨度核验、连接、日期与数的算子、
答案写法与计分、示例与登记）、k1probe/k2stats.py（margin、自助法与 J1a 逐位相同、T2 判据与判定、sc 的 k），以及
k1probe/batchgen.py 新增的停止串参数（缺省时行为不变）。只用 CPU，不需要 torch。"""
import json
import os
import random
import shutil
import tempfile
import unittest

from fakes import WordTok, _WORD_RE
from k1probe import k2, k2stats as ks, stats as st
from k1probe.batchgen import SamplingReferenceSession, batch_generate
from steprag.text import normalize_answer, score_all

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEMOS = os.path.join(ROOT, "demos")
DATASETS = ("2wikimultihopqa", "hotpotqa", "musique")

QUIST = ('"Lorvan Quist"\nLorvan Quist (12 May 1931 – 3 June 1998) was a Quellish painter. In 1960 he founded the '
         "Ostrel Guild, an artists' society in Osterhaun.")
ORCHARD = '"Glass Orchard"\nGlass Orchard is a 1974 Quellish drama film directed by Halvard Mintel and starring Oona Teel.'
MINTEL = ('"Halvard Mintel"\nHalvard Mintel (born 9 October 1938 in Pellmarsh) is a Quellish film director. He is the son '
          'of the singer Aud Mintel.')
LARK = '"Northern Lark"\nNorthern Lark is a Quellish literary magazine first published in April 1887 in Osterhaun.'
PELL = '"Pellwood Review"\nThe Pellwood Review is a quarterly magazine founded in March 1902 by Edda Lunn.'
FILM = '"Copper Summer (film)"\nCopper Summer is a 1983 film directed by Teodor Brask, based on the novel by Ina Varga.'
FILM2 = '"Copper Summer (1990 film)"\nCopper Summer is a 1990 film directed by Mira Olsk.'
Q_CHAIN = "Who is the mother of the director of film Glass Orchard?"
Q_CMP = "Which magazine was started first, Northern Lark or Pellwood Review?"
P_CHAIN = "#1 = Glass Orchard | director\n#2 = #1 | mother\nReturn: #2"
P_CMP = "#1 = Northern Lark | founding date\n#2 = Pellwood Review | founding date\nReturn: earlier #1 #2"


def plan(text, q):
    return k2.parse_plan(text, q)


def kept_of(passages, rows_by_passage, rels):
    texts = ["\n".join(r) if r else "NONE" for r in rows_by_passage]
    return k2.verify_isolated(texts, passages, rels)[0]


# ================================================================ 计划文法（15.3 (a)）
class TestPlanGrammar(unittest.TestCase):
    def test_chain_plan(self):
        p, why = plan(P_CHAIN, Q_CHAIN)
        self.assertEqual(why, "ok")
        self.assertEqual([(s.k, s.ref, s.relation, s.head, s.depth) for s in p.steps],
                         [(1, None, "director", 1, 1), (2, 1, "mother", 1, 2)])
        self.assertEqual((p.op, p.ret, p.relations(), p.needed()), (None, (2,), ["director", "mother"], [1, 2]))

    def test_comparison_plan_and_blank_lines(self):
        p, why = plan("\n" + P_CMP.replace("\n", "\n\n") + "\n", Q_CMP)
        self.assertEqual(why, "ok")
        self.assertEqual((p.op, p.ret, p.relations()), ("earlier", (1, 2), ["founding date"]))

    def test_subject_case_insensitive_whole_word(self):
        self.assertEqual(plan("#1 = glass orchard | director\nReturn: #1", Q_CHAIN)[1], "ok")
        self.assertEqual(plan("#1 = Glass Orch | director\nReturn: #1", Q_CHAIN)[1], "subject_not_in_question")
        self.assertEqual(k2.question_span("glass orchard", Q_CHAIN), "Glass Orchard")

    def test_invalid_plans(self):
        q = "Compare Ann Lee and Bob Ray."
        chain = lambda n, start="Ann Lee": "\n".join([f"#1 = {start} | r1"] + [f"#{k} = #{k - 1} | r{k}" for k in range(2, n + 1)])
        cases = {
            "": "empty",
            "I do not know": "bad_line",
            "#2 = Ann Lee | born\nReturn: #2": "step_number",
            chain(4) + "\n#5 = Bob Ray | r5\n#6 = #5 | r6\n#7 = #6 | r7\nReturn: #7": "too_many_steps",
            "#1 = #1 | born\nReturn: #1": "bad_ref",
            "#1 = Ann Lee | r1\n#2 = #3 | r2\nReturn: #2": "bad_ref",
            chain(5) + "\nReturn: #5": "chain_too_long",
            "#1 = Ann Lee | birth; place\nReturn: #1": "relation_chars",
            "#1 = Ann Lee | birth | place\nReturn: #1": "relation_chars",
            "#1 = Ann Lee | a b c d e f g\nReturn: #1": "relation_words",
            "#1 = Ann Lee | born\nReturn: #1\n#2 = #1 | x": "after_return",
            "#1 = Ann Lee | born": "no_return",
            "#1 = Ann Lee | born\nReturn: #2": "return_ref",
            "#1 = Ann Lee | father\n#2 = #1 | born\n#3 = Bob Ray | born\nReturn: earlier #1 #3": "op_not_chain_end",
            "#1 = Ann Lee | born\nReturn: earlier #1 #1": "op_same_chain",
            "#1 = Ann Lee | r1\n#2 = #1 | r2\n#3 = #1 | r3\nReturn: later #2 #3": "op_same_chain",
            "#1 = Ann Lee | a\nReturn: #1": "relation_words",                     # 冠词规范化后为空
            "#1 = Ann Lee | born\n#2 = ann lee | born\nReturn: earlier #1 #2": "op_same_head",
            "#1 = Ann Lee | born\n#2 = Bob Ray | born\nReturn: earlier #1, #2": "bad_line",
            "#1 = Ann Lee | born\n#2 = Bob Ray | born\nReturn: oldest #1 #2": "bad_line",
            "#1 = Zed Moe | born\nReturn: #1": "subject_not_in_question",
        }
        for text, why in cases.items():
            p, got = plan(text, q)
            self.assertIsNone(p, text)
            self.assertEqual(got, why, text)
            self.assertIn(got, k2.PLAN_REASONS)
        self.assertEqual(plan(chain(4) + "\nReturn: #4", q)[1], "ok")         # 4 步的链合法
        six = chain(3) + "\n#4 = Bob Ray | r4\n#5 = #4 | r5\n#6 = #5 | r6\nReturn: earlier #3 #6"
        self.assertEqual(plan(six, q)[1], "ok")                               # 6 步合法

    def test_needed_skips_unused_steps(self):
        q = "Compare Ann Lee and Bob Ray."
        p, _ = plan("#1 = Ann Lee | r1\n#2 = Bob Ray | r2\n#3 = #2 | r3\nReturn: #3", q)
        self.assertEqual(p.needed(), [2, 3])
        p, _ = plan("#1 = Ann Lee | Born In\n#2 = Bob Ray | born in\nReturn: earlier #1 #2", q)
        self.assertEqual(p.relations(), ["Born In"])                           # 规范化后相同的关系算一种


# ================================================================ 抽取行与跨度核验（15.3 (b)(c)(g)）
class TestRowsAndSpanCheck(unittest.TestCase):
    def test_parse_rows(self):
        rows, c = k2.parse_rows("Ann | born in | Paris\nNONE\nbroken line\nAnn | born\nAnn |  | Paris\n\n")
        self.assertEqual(rows, [(None, "Ann", "born in", "Paris")])
        self.assertEqual(c, {"n_lines": 5, "n_none": 1, "n_rows": 1, "n_bad": 3})
        rows, c = k2.parse_rows("[1] Ann | r | v\n[2] NONE\nAnn | r | v\nNONE", numbered=True)
        self.assertEqual(rows, [(1, "Ann", "r", "v")])
        self.assertEqual(c, {"n_lines": 4, "n_none": 2, "n_rows": 1, "n_bad": 1})

    def test_span_check_rules(self):
        rels = ["founder", "year of birth"]
        rows = [("Ostrel Guild", "founder", "Lorvan Quist"),            # 留
                ("Lorvan Quist", "year of birth", "1931"),               # 留
                ("Lorvan Quist", "spouse", "Anna"),                      # 关系不在 R
                ("Ostrel Guild", "founder", "Halvard Mintel"),           # 值不在本段
                ("Ostrel Guild", "founder", "a b c d e f g h i j k l m"),  # 值超过 12 个词
                ("Unknown Person", "founder", "Lorvan Quist"),           # 主语不在本段
                ("ostrel guild", "Founder", "lorvan quist."),            # 与第一行规范化后相同
                ("Lorvan Quist", "year of birth", "12 May 1931"),        # 留
                ("Lorvan Quist", "founder", "Ostrel Guild"),             # 留（第 4 行 = 2 × |R|）
                ("Osterhaun", "founder", "Lorvan Quist")]                # 超出封顶
        kept, drop = k2.verify_rows(rows, QUIST, [normalize_answer(r) for r in rels])
        self.assertEqual([(r.subject, r.value) for r in kept],
                         [("Ostrel Guild", "Lorvan Quist"), ("Lorvan Quist", "1931"), ("Lorvan Quist", "12 May 1931"),
                          ("Lorvan Quist", "Ostrel Guild")])
        self.assertEqual(dict(drop), {"relation": 1, "value_span": 1, "value": 1, "subject": 1, "duplicate": 1, "cap": 1})

    def test_subject_title_entity_or_in_text(self):
        rn = [normalize_answer("director")]
        for s in ("Copper Summer (film)", "Copper Summer", "Ina Varga"):
            self.assertEqual(len(k2.verify_rows([(s, "director", "Teodor Brask")], FILM, rn)[0]), 1, s)
        self.assertEqual(len(k2.verify_rows([("Copper Winter", "director", "Teodor Brask")], FILM, rn)[0]), 0)
        self.assertEqual(len(k2.verify_rows([("Copper Summer", "director", "Teodor")], FILM, rn)[0]), 1)  # 整词子串
        self.assertEqual(len(k2.verify_rows([("Copper Summer", "director", "Teo")], FILM, rn)[0]), 0)     # 不是整词

    def test_isolated_and_concatenated(self):
        rels = ["director", "mother"]
        kept, c = k2.verify_isolated(["Glass Orchard | director | Halvard Mintel",
                                      "Halvard Mintel | mother | Aud Mintel\nHalvard Mintel | mother | Oona Teel"],
                                     [ORCHARD, MINTEL], rels)
        self.assertEqual([len(x) for x in kept], [1, 1])                       # 第 2 段的 Oona Teel 不在本段
        self.assertEqual((c["n_rows"], c["n_kept"], c["dropped"]["value_span"]), (3, 2, 1))
        text = ("[1] Glass Orchard | director | Halvard Mintel\n[2] Halvard Mintel | mother | Aud Mintel\n"
                "[3] Glass Orchard | director | Halvard Mintel\n[1] Halvard Mintel | mother | Aud Mintel\nNONE")
        kept, c = k2.verify_concatenated(text, [ORCHARD, MINTEL], rels)
        self.assertEqual([len(x) for x in kept], [1, 1])
        self.assertEqual((c["dropped"]["index"], c["dropped"]["value_span"], c["n_none"]), (1, 1, 1))
        with self.assertRaises(ValueError):
            k2.verify_isolated(["NONE"], [ORCHARD, MINTEL], rels)


# ================================================================ 连接与算子（15.3 (d)(e)(f)）
class TestJoinAndOperators(unittest.TestCase):
    def test_chain_answer(self):
        p, _ = plan(P_CHAIN, Q_CHAIN)
        kept = kept_of([ORCHARD, MINTEL], [["Glass Orchard | director | Halvard Mintel"],
                                           ["Halvard Mintel | mother | Aud Mintel"]], p.relations())
        r = k2.evaluate(p, kept, Q_CHAIN)
        self.assertEqual((r.outcome, r.answer), ("answer", "Aud Mintel"))
        self.assertEqual(r.values, {1: "Halvard Mintel", 2: "Aud Mintel"})

    def test_no_row_and_plan_invalid(self):
        p, _ = plan(P_CHAIN, Q_CHAIN)
        kept = kept_of([ORCHARD, MINTEL], [["Glass Orchard | director | Halvard Mintel"], []], p.relations())
        r = k2.evaluate(p, kept, Q_CHAIN)
        self.assertEqual((r.outcome, r.step, r.answer), ("no_row", 2, None))
        self.assertEqual(k2.evaluate(None, kept, Q_CHAIN).outcome, "plan_invalid")

    def test_same_name_pages(self):
        q = "Who directed Copper Summer?"
        p, _ = plan("#1 = Copper Summer | director\nReturn: #1", q)
        kept = kept_of([FILM, FILM2], [["Copper Summer (film) | director | Teodor Brask"],
                                       ["Copper Summer | director | Mira Olsk"]], p.relations())
        self.assertEqual(k2.evaluate(p, kept, q).outcome, "ambiguous")          # 同名多页、值不同
        kept = kept_of([FILM, FILM2], [["Copper Summer (film) | director | Teodor Brask"], []], p.relations())
        self.assertEqual(k2.evaluate(p, kept, q).answer, "Teodor Brask")        # 括号消歧后匹配

    def test_same_value_takes_earliest_passage_form(self):
        q = "Who directed Glass Orchard?"
        p, _ = plan("#1 = Glass Orchard | director\nReturn: #1", q)
        other = '"Halvard Mintel filmography"\nGlass Orchard (1974) was directed by HALVARD MINTEL.'
        kept = kept_of([other, ORCHARD], [["Glass Orchard | director | HALVARD MINTEL"],
                                          ["Glass Orchard | director | Halvard Mintel"]], p.relations())
        r = k2.evaluate(p, kept, q)
        self.assertEqual((r.outcome, r.answer), ("answer", "HALVARD MINTEL"))

    def test_comparisons(self):
        p, _ = plan(P_CMP, Q_CMP)
        kept = kept_of([LARK, PELL], [["Northern Lark | founding date | April 1887"],
                                      ["Pellwood Review | founding date | March 1902"]], p.relations())
        self.assertEqual(k2.evaluate(p, kept, Q_CMP).answer, "Northern Lark")
        p2, _ = plan(P_CMP.replace("earlier", "later").replace("Northern Lark |", "northern lark |"), Q_CMP)
        self.assertEqual(k2.evaluate(p2, kept, Q_CMP).answer, "Pellwood Review")
        q = "Which band has more members, The Hollow Kites or Dunmore Static?"
        a = '"The Hollow Kites"\nThe Hollow Kites are a folk band. The band has 5 members.'
        b = '"Dunmore Static"\nDunmore Static is a rock band with 1,200 fans and 4 members.'
        for op, want in (("more", "The Hollow Kites"), ("less", "Dunmore Static")):
            pp, why = plan(f"#1 = The Hollow Kites | number of members\n#2 = Dunmore Static | number of members\n"
                           f"Return: {op} #1 #2", q)
            self.assertEqual(why, "ok")
            kept = kept_of([a, b], [["The Hollow Kites | number of members | 5 members"],
                                    ["Dunmore Static | number of members | 4 members"]], pp.relations())
            self.assertEqual(k2.evaluate(pp, kept, q).answer, want)

    def test_undecidable(self):
        p, _ = plan(P_CMP, Q_CMP)
        lark = LARK.replace("April 1887", "1902")
        kept = kept_of([lark, PELL], [["Northern Lark | founding date | 1902"],
                                      ["Pellwood Review | founding date | March 1902"]], p.relations())
        self.assertEqual(k2.evaluate(p, kept, Q_CMP).outcome, "undecidable")     # 年相同、一边没有月

    def test_dates(self):
        cases = {"4 March 1945": (1945, 3, 4), "March 4, 1945": (1945, 3, 4), "March 4th, 1945": (1945, 3, 4),
                 "March 1945": (1945, 3, None), "1945": (1945, None, None), "born 12 May 1931 in Pellmarsh": (1931, 5, 12),
                 "Sept. 9, 1950": (1950, 9, 9), "c. 1650": (1650, None, None), "300 BC": None, "unknown": None,
                 "1,234": None, "12.5": None}
        for v, want in cases.items():
            self.assertEqual(k2.parse_date(v), want, v)
        cmp = k2.compare_dates
        self.assertEqual(cmp((1945, 3, 4), (1946, None, None)), -1)
        self.assertEqual(cmp((1945, 3, 4), (1945, 2, None)), 1)
        self.assertIsNone(cmp((1945, 3, 4), (1945, None, None)))
        self.assertIsNone(cmp((1945, 3, 4), (1945, 3, None)))
        self.assertIsNone(cmp((1945, 3, 4), (1945, 3, 4)))
        self.assertIsNone(cmp(None, (1945, 3, 4)))

    def test_numbers(self):
        cases = {"1,234 people": 1234.0, "3.5 million": 3.5e6, "12 members": 12.0, "about 40,000": 40000.0,
                 "-5 degrees": -5.0, "none": None, "two": None}
        for v, want in cases.items():
            self.assertEqual(k2.parse_number(v), want, v)
        self.assertIsNone(k2.compare_numbers(5.0, 5.0))
        self.assertIsNone(k2.compare_numbers(None, 5.0))
        self.assertEqual(k2.compare_numbers(4.0, 5.0), -1)

    def test_answer_text_scores_like_direct_em(self):
        pairs = [("Aud Mintel", ["Aud Mintel"]), ("Aud Mintel", ["Halvard Mintel"]), ("1931", ["1931"]),
                 ("St. Louis", ["St. Louis"]), ("the Ostrel Guild", ["Ostrel Guild"]), ("April 1887", ["April 1887"]),
                 ("Northern Lark", ["northern lark"]), ("5 members", ["5"])]
        for ds in DATASETS:
            for a, golds in pairs:
                want = int(normalize_answer(a) in {normalize_answer(g) for g in golds})
                got = score_all(k2.answer_text(a), golds, ds)["strict_line"]["em"]
                self.assertEqual(int(got), want, (ds, a, golds))

    def test_free_pieces(self):
        rels = ["director", "mother"]
        kept = kept_of([ORCHARD, LARK, MINTEL], [["Glass Orchard | director | Halvard Mintel"], [],
                                                 ["Halvard Mintel | mother | Aud Mintel"]], rels)
        pieces = k2.free_pieces(kept, [ORCHARD, LARK, MINTEL])
        self.assertEqual(pieces, ['"Glass Orchard"\nGlass Orchard | director | Halvard Mintel',
                                  '"Halvard Mintel"\nHalvard Mintel | mother | Aud Mintel'])
        self.assertEqual(len(k2.pieces_sha256(pieces)), 64)


# ================================================================ 示例、提示与登记（15.4 (a)(b)）
class TestDemosAndPrompts(unittest.TestCase):
    def test_demos_load_and_registered(self):
        for ds in DATASETS:
            d = k2.load_plan_demo(os.path.join(DEMOS, k2.PLAN_FILE), ds)
            self.assertTrue(d.startswith(k2.PLAN_HEAD))
            self.assertTrue(6 <= d.count("\nPlan:\n") <= 8, ds)
        ext, cat = k2.load_extract_demo(os.path.join(DEMOS, k2.EXTRACT_FILE))
        self.assertTrue(4 <= ext.count("Passage:\n") <= 6)
        self.assertIn("Rows:\nNONE\n\n", ext)
        self.assertIn("Rows:\n[1] ", cat)
        self.assertEqual(k2.demo_hashes(DEMOS), k2.registered_hashes(DEMOS))
        self.assertEqual(k2.CAT_MAX_TOKENS, k2.EXTRACT_MAX_TOKENS * k2.N_MAX)
        self.assertEqual((k2.PLAN_MAX_TOKENS, k2.EXTRACT_MAX_TOKENS, k2.VALUE_MAX_WORDS, k2.ROWS_PER_RELATION),
                         (96, 64, 12, 2))

    def test_demo_violations_raise(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        bad_plan = {"datasets": {"hotpotqa": [{"question": "Who founded Ostrel Guild?",
                                               "plan": ["#1 = Ostrel Guild | founder", "Return: #2"]}]}}
        with open(os.path.join(tmp, "p.json"), "w") as f:
            json.dump(bad_plan, f)
        with self.assertRaises(k2.DemoError):
            k2.load_plan_demo(os.path.join(tmp, "p.json"), "hotpotqa")
        with self.assertRaises(k2.DemoError):
            k2.load_plan_demo(os.path.join(tmp, "p.json"), "musique")
        bad_ext = {"isolated": [{"passage": ORCHARD, "relations": ["director"], "rows": ["Glass Orchard | director | Bob"]}],
                   "concatenated": [{"passages": [ORCHARD], "relations": ["director"], "rows": ["NONE"]}]}
        with open(os.path.join(tmp, "e.json"), "w") as f:
            json.dump(bad_ext, f)
        with self.assertRaises(k2.DemoError):
            k2.load_extract_demo(os.path.join(tmp, "e.json"))

    def test_registry_detects_change(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        for name in (k2.PLAN_FILE, k2.EXTRACT_FILE, k2.REGISTRY):
            shutil.copy(os.path.join(DEMOS, name), os.path.join(tmp, name))
        self.assertEqual(k2.demo_hashes(tmp), k2.registered_hashes(tmp))
        with open(os.path.join(tmp, k2.PLAN_FILE), "a") as f:
            f.write("\n")
        self.assertNotEqual(k2.demo_hashes(tmp), k2.registered_hashes(tmp))

    def test_prompt_pieces(self):
        rels = ["director", "mother"]
        self.assertEqual("".join(k2.plan_pieces("D", Q_CHAIN)), f"DQuestion: {Q_CHAIN}\nPlan:\n")
        self.assertEqual("".join(k2.extract_pieces("D", ORCHARD, rels)),
                         f"DPassage:\n{ORCHARD}\nRelations: director; mother\nRows:\n")
        self.assertEqual("".join(k2.cat_pieces("D", [ORCHARD, MINTEL], rels)),
                         f"DPassages:\n[1] {ORCHARD}\n[2] {MINTEL}\nRelations: director; mother\nRows:\n")
        self.assertNotIn("Question", "".join(k2.extract_pieces("D", ORCHARD, rels)))   # 抽取不给问题


# ================================================================ k2stats（15.6）
def _unit(rng, arms):
    rows = []
    for _ in range(2):
        rows.append({a: {m: rng.randint(0, 1) for m in st.DIRECTION_METRICS} for a in arms})
    rows[0]["c1"] = {m: 1 for m in st.DIRECTION_METRICS}
    return st.unit_sums(rows, arms=arms)


class TestK2Stats(unittest.TestCase):
    def test_bootstrap_shared_stats_equal_j1a(self):
        rng = random.Random(5)
        strata = {ds: [_unit(rng, ks.ARMS) for _ in range(12)] for ds in DATASETS}
        a = ks.bootstrap(strata, "em", B=300)
        b = st.bootstrap(strata, "em", keys=st.H1_BOOT_KEYS, B=300, arms=st.H1_ARMS)
        for key in st.H1_BOOT_KEYS:
            self.assertEqual(a[key], b[key], key)
        self.assertEqual(set(a), set(ks.BOOT_KEYS))

    def test_block_margins(self):
        rng = random.Random(1)
        n, s = st.aggregate([_unit(rng, ks.ARMS) for _ in range(30)])
        self.assertGreater(ks.block(n, s, "em")["tau"], 0)
        b = ks.block(n, s, "em")
        for x in ks.MARGIN_ARMS:
            self.assertAlmostEqual(b[f"k2_minus_{x}"], b["rho_k2"] - b[f"rho_{x}"])
        sums = {f"{a}.em": 0.0 for a in ks.ARMS}
        b = ks.block(10, sums, "em")                                            # τ = 0：ρ 与 margin 都未定义
        self.assertTrue(all(b[f"k2_minus_{x}"] is None for x in ks.MARGIN_ARMS))

    def _blocks(self, **rho):
        em = {"rho_k2": 0.8, **{f"k2_minus_{x}": 0.5 for x in ks.MARGIN_ARMS}}
        em.update(rho)
        ct = {"rho_k2": 0.5, **{f"k2_minus_{x}": 0.3 for x in ks.MARGIN_ARMS}}
        return em, ct

    def test_verdicts(self):
        em, ct = self._blocks()
        c = ks.t2_checks(em, ct, 0.6, 0.5)
        self.assertEqual(ks.t2_verdict(c), {"verdict": "k2_pass", "narrow": False, "T2_1": True, "T2_2": True})
        self.assertTrue(ks.t2_verdict(ks.t2_checks(em, ct, 0.6, 0.29))["narrow"])
        for change, want in (({"rho_k2": 0.49}, "k2_fail"), ({"k2_minus_sc": 0.19}, "k2_fail"),
                             ({"k2_minus_rbm25": 0.1}, "k2_fail"), ({"k2_minus_iso": 0.0}, "k2_fail"),
                             ({"k2_minus_k2cat": 0.19}, "k2_not_isolation"),
                             ({"k2_minus_k2free": 0.19}, "k2_join_not_needed"),
                             ({"k2_minus_k2cat": 0.1, "k2_minus_k2free": 0.1}, "k2_not_isolation")):
            em, ct = self._blocks(**change)
            self.assertEqual(ks.t2_verdict(ks.t2_checks(em, ct, 0.6, 0.5))["verdict"], want, change)
        em, ct = self._blocks()
        self.assertEqual(ks.t2_verdict(ks.t2_checks(em, ct, 0.29, 0.5))["verdict"], "k2_fail")   # 下界不足
        ct["rho_k2"] = 0.0
        self.assertEqual(ks.t2_verdict(ks.t2_checks(em, ct, 0.6, 0.5))["verdict"], "k2_fail")    # 包含式不同向
        em, ct = self._blocks(**{"k2_minus_sc": 0.2 - 1e-12, "rho_k2": 0.5 - 1e-12})              # 门槛上（浮点容差）
        self.assertEqual(ks.t2_verdict(ks.t2_checks(em, ct, 0.3 - 1e-12, 0.3 - 1e-12))["verdict"], "k2_pass")

    def test_frozen_thresholds_and_sc_k_rule(self):
        self.assertEqual((ks.K2_MIN_RHO, ks.K2_MIN_RHO_LOWER, ks.K2_MIN_MARGIN, ks.COVERAGE_MIN), (0.5, 0.3, 0.2, 0.3))
        self.assertEqual(ks.T2_2_ARMS, ("sc", "rbm25", "iso"))
        self.assertEqual(ks.J1A_ARMS, st.H1_ARMS)
        rule = ks.sc_k_rule
        self.assertEqual([rule(10, 20), rule(20, 20), rule(21, 20), rule(40, 20), rule(100, 5)], [5, 5, 6, 10, 20])
        self.assertIsNone(rule(None, 5))
        self.assertIsNone(rule(5, 0))


# ================================================================ 成批生成的停止串（15.3 (k)）
class ScriptedLM:
    """按提示之后的位置写定的脚本（与 test_k1_batchgen.py 同一做法）。"""

    def __init__(self, tok, scripts):
        self.tok = tok
        self.scripts = [(tuple(p), [tok._id(w) for w in _WORD_RE.findall(s)]) for p, s in scripts]

    def __call__(self, ctx):
        ctx = tuple(ctx)
        best = max((x for x in self.scripts if ctx[:len(x[0])] == x[0]), key=lambda x: len(x[0]))
        pos = len(ctx) - len(best[0])
        lp = [-30.0] * len(self.tok.vocab)
        lp[best[1][pos] if pos < len(best[1]) else 0] = 0.0
        return lp


class TestStopStrings(unittest.TestCase):
    def setUp(self):
        self.tok = WordTok()
        self.prompts = [self.tok.encode(f"Demo text.\nQuestion: q{i}\nPlan:\n") for i in range(4)]
        scripts = ["#1 = Ann | born\nReturn: #1\n\nQuestion: next one",
                   "Ann lives here.\nQuestion: more text",
                   "x\nPassage: y\n\nz",
                   "Ann was born. So the answer is Paris.\nQuestion: z"]
        self.lm = ScriptedLM(self.tok, list(zip(self.prompts, scripts)))

    def gen(self, **kw):
        sess = SamplingReferenceSession(self.lm)
        return batch_generate(sess, self.tok, self.prompts, row_chunk=3, **kw)

    def test_default_equals_single_legacy_stop(self):
        a, b = self.gen(), self.gen(stop_strings=("\nQuestion:",))
        self.assertEqual([vars(x) for x in a], [vars(x) for x in b])
        self.assertEqual(a[1].text, "Ann lives here. So the answer is")      # 缺省：只认 "\nQuestion:"，照常收尾
        self.assertTrue(a[1].finalized)

    def test_new_stops_and_no_finalization(self):
        outs = self.gen(stop_strings=("\n\n", "\nPassage:", "\nQuestion:"), final_tokens=0, max_tokens=64)
        self.assertEqual([o.text for o in outs], ["#1 = Ann | born\nReturn: #1", "Ann lives here.", "x",
                                                  "Ann was born. So the answer is Paris."])
        self.assertTrue(all(o.stop_reason == "stop_string" and not o.finalized for o in outs))
        outs = self.gen(stop_strings=("\n\n",), final_tokens=0, max_tokens=3)
        self.assertEqual(outs[0].stop_reason, "max_tokens")

    def test_empty_stop_rejected(self):
        with self.assertRaises(ValueError):
            self.gen(stop_strings=("\n\n", ""))
        with self.assertRaises(ValueError):
            self.gen(stop_strings=())


if __name__ == "__main__":
    unittest.main()
