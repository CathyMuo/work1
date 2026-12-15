# -*- coding: utf-8 -*-
"""k1probe 的计票（voting）、局部 BM25（bm25local）、统计与判据（stats）、题集与金标段落（data）。"""
import json
import math
import os
import tempfile
import unittest

from k1probe import bm25local, data as kd, stats as st, voting as vt


class TestVoting(unittest.TestCase):
    def test_validity(self):
        self.assertTrue(vt.is_valid("dee wu", "moon song is directed by dee wu", None))
        self.assertFalse(vt.is_valid("dee", "moon song is directed by deewu", None))     # 整词
        self.assertFalse(vt.is_valid("", "anything", 3))
        self.assertFalse(vt.is_valid("yes", "yes it is", 1))                            # 是非题要 ≥ 2 个锚点
        self.assertTrue(vt.is_valid("no", "", 2))
        self.assertFalse(vt.is_valid("no", "", None))

    def test_vote_answer_uses_strict_line(self):
        self.assertEqual(vt.vote_answer("Ann was born there. So the answer is Paris.\nMore text.", "hotpotqa"), "paris")
        self.assertEqual(vt.vote_answer("no marker here", "hotpotqa"), "")

    def V(self, *items):
        return [vt.Vote(row=i, answer=a, weight=w, valid=v) for i, (a, w, v) in enumerate(items)]

    def test_decide_weighted_unique_max(self):
        votes = self.V(("paris", 0.3, True), ("rome", 0.5, True), ("paris", 0.3, True), ("lyon", 9.0, False))
        self.assertEqual(vt.decide(votes), 0)                  # paris 0.6 > rome 0.5；代表行取权重最大、行号最小
        self.assertIsNone(vt.decide(self.V(("a", 0.5, True), ("b", 0.5, True))))     # 并列退回
        self.assertIsNone(vt.decide(self.V(("a", 1.0, False))))                       # 没有有效票退回
        self.assertEqual(vt.decide(self.V(("a", 0.2, True), ("a", 0.9, True), ("b", 0.3, True))), 1)

    def test_decide_tau_report(self):
        votes = self.V(("a", 0.4, True), ("b", 0.35, True), ("c", 0.25, True))
        self.assertEqual(vt.decide(votes), 0)
        self.assertEqual(vt.decide(votes, tau=0.25), 0)
        self.assertIsNone(vt.decide(votes, tau=0.5))
        self.assertEqual((vt.TAU, vt.DELTA, vt.TAU_REPORT), (0.0, 0.0, (0.25, 0.5, 0.75)))


class TestBM25(unittest.TestCase):
    def test_formula_and_ranks(self):
        docs = ["moon song film", "moon moon river", "a b c d e f"]
        s = bm25local.bm25_scores("Moon film", docs)
        N, avg = 3, (3 + 3 + 6) / 3

        def idf(df):
            return math.log(1 + (N - df + 0.5) / (df + 0.5))

        def term(f, dl):
            return f * 2.2 / (f + 1.2 * (0.25 + 0.75 * dl / avg))
        self.assertAlmostEqual(s[0], idf(2) * term(1, 3) + idf(1) * term(1, 3))
        self.assertAlmostEqual(s[1], idf(2) * term(2, 3))
        self.assertEqual(s[2], 0.0)
        self.assertEqual(bm25local.ranks_from_scores(s), [1, 2, 3])
        self.assertEqual(bm25local.ranks_from_scores([0.0, 1.0, 0.0]), [2, 1, 3])     # 同分按输入顺序

    def test_query_terms_deduplicated(self):
        self.assertEqual(bm25local.bm25_scores("moon moon", ["moon x", "y"]), bm25local.bm25_scores("moon", ["moon x", "y"]))


def row(**acc):
    """一个（题, 骨干）的各臂对错：acc[arm] = (em, contain)；其余口径与 em 相同。"""
    out = {}
    for a in st.ARMS:
        em, ct = acc.get(a, (0, 0))
        out[a] = {"em": em, "contain": ct, "em_strict": em, "em_legacy": em}
    return out


class TestStats(unittest.TestCase):
    def test_block_formulas(self):
        rows = [row(c1=(1, 1), c2=(0, 0), c3=(1, 1), c4=(1, 1), k1=(1, 1)),
                row(c1=(1, 1), c2=(0, 1), c3=(0, 0), c4=(0, 0), k1=(0, 1)),
                row(c1=(0, 0), c2=(0, 0), c3=(0, 0), c4=(0, 0), k1=(0, 0)),
                row(c1=(1, 1), c2=(1, 1), c3=(1, 1), c4=(1, 1), k1=(1, 1))]
        n, s = st.unit_sums(rows)
        b = st.block(n, s, "em")
        self.assertEqual(b["acc_c1"], 75.0)
        self.assertEqual(b["acc_c2"], 25.0)
        self.assertEqual(b["tau"], 50.0)
        self.assertAlmostEqual(b["rho_k1"], 0.5)
        self.assertAlmostEqual(b["rho_c4"], 0.5)
        self.assertAlmostEqual(b["random_share"], 0.5)
        self.assertAlmostEqual(b["k1_minus_rs"], 1.0)            # rs 全错：ρ(rs) = (0 − 25) / 50 = −0.5
        none = st.block(*st.unit_sums([row(c1=(0, 0), c2=(1, 1))]), "em")
        self.assertIsNone(none["rho_k1"])
        self.assertIsNone(none["random_share"])

    def test_bootstrap_deterministic_and_brackets(self):
        strata = {"a": [st.unit_sums([row(c1=(1, 1), c2=(i % 2, i % 2), k1=(1, 1))]) for i in range(20)],
                  "b": [st.unit_sums([row(c1=(1, 1), c2=(0, 0), k1=(i % 3 == 0, 1))]) for i in range(20)]}
        b1 = st.bootstrap(strata, B=200, seed=7)
        b2 = st.bootstrap(strata, B=200, seed=7)
        self.assertEqual(b1, b2)
        point = st.block(*st.aggregate([u for s in strata.values() for u in s]), "em")
        self.assertLessEqual(b1["tau"]["lo"], point["tau"])
        self.assertGreaterEqual(b1["tau"]["hi"], point["tau"])
        bad = {"a": [st.unit_sums([row(c1=(0, 0), c2=(1, 1))])]}
        b3 = st.bootstrap(bad, B=10, seed=1)
        self.assertEqual(b3["rho_k1"]["lo"], -math.inf)
        self.assertEqual(b3["rho_k1"]["n_undefined"], 10)

    def passing(self):
        em = {"tau": 5.0, "rho_c4": 0.69, "random_share": 0.69, "rho_k1": 0.5, "k1_minus_rs": 0.2,
              "k1_minus_sc": 0.2, "k1_minus_rbm25": 0.2}
        ct = {"tau": 1.0, "rho_c4": 0.1, "random_share": 0.1, "rho_k1": 0.1, "k1_minus_rs": 0.1, "k1_minus_sc": 0.1,
              "k1_minus_rbm25": 0.1}
        return em, ct

    def test_thresholds_inclusive_and_strict(self):
        em, ct = self.passing()
        c = st.t1_checks(em, ct, 0.3)
        self.assertTrue(all(c.values()), c)
        self.assertEqual(st.t1_verdict(c)["verdict"], "k1_pass")
        for key, val, check in (("tau", 4.999, "T1_1_tax"), ("rho_c4", 0.70, "T1_2_not_position"),
                                ("random_share", 0.70, "T1_3_not_length"), ("rho_k1", 0.499, "T1_4_k1_recovers"),
                                ("k1_minus_sc", 0.199, "T1_5_k1_minus_sc")):
            e2 = dict(em, **{key: val})
            self.assertFalse(st.t1_checks(e2, ct, 0.3)[check], key)
        self.assertFalse(st.t1_checks(em, ct, 0.299)["T1_4_k1_recovers"])
        self.assertFalse(st.t1_checks(em, dict(ct, tau=0.0), 0.3)["T1_1_tax"])         # 包含式要同向
        self.assertFalse(st.t1_checks(em, dict(ct, random_share=0.8), 0.3)["T1_3_not_length"])

    def test_verdict_branches(self):
        em, ct = self.passing()
        self.assertEqual(st.t1_verdict(st.t1_checks(dict(em, tau=1.0), ct, 0.3))["verdict"], "h1_fail")
        self.assertEqual(st.t1_verdict(st.t1_checks(dict(em, random_share=0.9), ct, 0.3))["verdict"], "h1_fail")
        self.assertEqual(st.t1_verdict(st.t1_checks(dict(em, k1_minus_rbm25=0.1), ct, 0.3))["verdict"], "k1_fail")

    def test_direction_consistency(self):
        mk = lambda *ts: {m: {"tau": t} for m, t in zip(st.DIRECTION_METRICS, ts)}  # noqa: E731
        self.assertTrue(st.direction_consistent(mk(5.0, 3.0, 4.0, 0.0)))
        self.assertFalse(st.direction_consistent(mk(5.0, -1.0, 4.0, 2.0)))

    def test_registered_values(self):
        self.assertEqual((st.TAX_MIN_PP, st.POS_MAX_RECOVERY, st.LEN_MAX_SHARE, st.K1_MIN_RHO, st.K1_MIN_RHO_LOWER,
                          st.K1_MIN_MARGIN, st.BOOT_B), (5.0, 0.70, 0.70, 0.50, 0.30, 0.20, 2000))


HOT_MD = {"supporting_facts": {"title": ["Ann", "Paris"], "sent_id": [0, 1]},
          "context": {"title": ["Ann", "Zed", "Paris"],
                      "sentences": [["Ann is a singer. ", "She was born in Paris."], ["Zed."], ["Paris is a city."]]}}


class TestData(unittest.TestCase):
    def test_hkey_and_list_bytes(self):
        self.assertEqual(kd.hkey("s", "d", "q"), kd.hkey("s", "d", "q"))
        self.assertNotEqual(kd.hkey("s", "d", "q"), kd.hkey("t", "d", "q"))
        self.assertEqual(kd.list_bytes(["a", "b"]), json.dumps(["a", "b"]).encode())

    def test_context_shapes(self):
        cols = kd.context_paragraphs(HOT_MD, "q")
        self.assertEqual(cols[0], ("Ann", "Ann is a singer. She was born in Paris."))
        pairs = kd.context_paragraphs({"context": [["Ann", ["A.", " B."]], ["Zed", "Z."]]}, "q")
        self.assertEqual(pairs, [("Ann", "A. B."), ("Zed", "Z.")])
        dicts = kd.context_paragraphs({"context": [{"title": "Ann", "content": ["A."]}]}, "q")
        self.assertEqual(dicts, [("Ann", "A.")])
        with self.assertRaises(kd.StructureError):
            kd.context_paragraphs({"supporting_facts": {}}, "q")
        with self.assertRaises(kd.StructureError):
            kd.context_paragraphs({"context": {"title": ["a"], "sentences": [["x"], ["y"]]}}, "q")

    def test_gold_paragraphs(self):
        r = {"metadata": HOT_MD}
        self.assertEqual([t for t, _ in kd.gold_paragraphs(r, "hotpotqa", "q")], ["Ann", "Paris"])
        r2 = {"metadata": dict(HOT_MD, supporting_facts=[["Ann", 0], ["Nowhere", 1]])}
        self.assertIsNone(kd.gold_paragraphs(r2, "hotpotqa", "q"))
        with self.assertRaises(kd.StructureError):
            kd.gold_paragraphs({}, "hotpotqa", "q")

    def musique_md(self, *, text=True, supporting=(True, True, False)):
        steps = []
        for i, sup in enumerate(supporting):
            sp = {"idx": i, "title": f"T{i}", "is_supporting": sup}
            if text:
                sp["paragraph_text"] = f"Paragraph {i}."
            steps.append({"support_paragraph": sp})
        return {"answerable": True, "question_decomposition": steps,
                "paragraphs": [{"idx": i, "title": f"T{i}", "paragraph_text": f"Para {i}.", "is_supporting": True}
                               for i in range(3)]}

    def test_musique_support(self):
        md = self.musique_md()
        self.assertEqual(kd.musique_support(md, "q"), [("T0", "Paragraph 0."), ("T1", "Paragraph 1.")])
        self.assertEqual(kd.musique_support(self.musique_md(text=False), "q"), [("T0", "Para 0."), ("T1", "Para 1.")])
        with self.assertRaises(kd.StructureError):
            kd.musique_support({"question_decomposition": []}, "q")

    def test_eligibility(self):
        ok = {"question": "Where was Ann born?", "golden_answers": ["Paris"], "metadata": HOT_MD}
        self.assertEqual(kd.probe_eligibility(ok, "hotpotqa", "q"), "ok")
        self.assertEqual(kd.probe_eligibility(dict(ok, question="Is Ann a singer?"), "hotpotqa", "q"), "routed")
        self.assertEqual(kd.probe_eligibility(dict(ok, golden_answers=[]), "hotpotqa", "q"), "no_answer")
        one = dict(ok, metadata=dict(HOT_MD, supporting_facts={"title": ["Ann"], "sent_id": [0]}))
        self.assertEqual(kd.probe_eligibility(one, "hotpotqa", "q"), "n_gold")
        mu = {"question": "Who is it?", "golden_answers": ["x"], "metadata": dict(self.musique_md(), answerable=False)}
        self.assertEqual(kd.probe_eligibility(mu, "musique", "q"), "unanswerable")

    def test_train_sets(self):
        qs = [f"t{i}" for i in range(1000)]
        order = sorted((kd.hkey(kd.SALT_TRAIN, "hotpotqa", q), q) for q in qs)
        elig = {q: i % 2 == 0 for i, q in enumerate(qs)}
        ans = {q: True for q in qs}
        s = kd.train_sets(order, elig, ans)
        self.assertEqual([len(s[k]) for k in ("k1probe300", "k1tune100", "k1screen500")], [300, 100, 500])
        self.assertTrue(all(elig[q] for q in s["k1probe300"]))
        allq = s["k1probe300"] + s["k1tune100"] + s["k1screen500"]
        self.assertEqual(len(set(allq)), len(allq))
        rank = {q: i for i, (_, q) in enumerate(order)}
        self.assertEqual(s["k1probe300"], sorted(s["k1probe300"], key=rank.get))

    def test_iter_jsonl_both_forms(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.jsonl"), os.path.join(d, "b.json")
            with open(a, "w") as f:
                f.write('{"id": 1}\n\n{"id": 2}\n')
            with open(b, "w") as f:
                f.write('  [{"id": 3}]')
            self.assertEqual([r["id"] for r in kd.iter_jsonl(a)], [1, 2])
            self.assertEqual([r["id"] for r in kd.iter_jsonl(b)], [3])
            with open(a, "a") as f:
                f.write("{bad\n")
            with self.assertRaises(kd.StructureError):
                list(kd.iter_jsonl(a))


if __name__ == "__main__":
    unittest.main()
