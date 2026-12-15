# -*- coding: utf-8 -*-
"""n2probe/stats.py 与 n2probe/arms.py（指南第 12.4、12.5 节）：写死的数值、按题聚类分层自助法、D1 与 D2 的判据
（门槛边界）、B_r 的并列规则、上下文 P0 / C8 / C 的构造、RS 的种子与 Oracle 段落格式。"""
import importlib.util
import math
import os
import random
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))

from k1probe.data import hkey  # noqa: E402
from n2probe import arms, stats as st  # noqa: E402
from steprag.retrieval import Passage, baseline_context, build_pool  # noqa: E402

_spec = importlib.util.spec_from_file_location("tax_for_n2_stats", os.path.join(_HERE, "..", "scripts", "tax_probe.py"))
tax = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tax)


def ref_bootstrap(strata, stats, B, seed):
    """逐题字典累加的直白写法（与第 11.4 节同一抽样顺序），用来对照 st.bootstrap 的向量化写法。"""
    rng = random.Random(seed)
    names = sorted(strata)
    draws = {s: [] for s in stats}
    for _ in range(B):
        acc = {}
        for ds in names:
            u = strata[ds]
            for _ in range(len(u)):
                for k, v in u[rng.randrange(len(u))].items():
                    acc[k] = acc.get(k, 0.0) + v
        for s, fn in stats.items():
            x = fn(acc)
            draws[s].append(-math.inf if x is None else x)
    out = {}
    for s in stats:
        vals = sorted(draws[s])
        out[s] = (vals[math.ceil(0.025 * B) - 1], vals[math.ceil(0.975 * B) - 1])
    return out


class TestFrozenNumbers(unittest.TestCase):
    def test_values(self):
        self.assertEqual((st.BOOT_B, st.BOOT_SEED), (2000, 20261216))
        self.assertEqual((st.D1_MIN_DELTA_PP, st.MIN_POSITIVE_DATASETS, st.MAX_REPLAY_MISMATCH, st.E5_FLOOR_RATIO),
                         (5.0, 2, 0.01, 0.5))
        self.assertEqual((st.D2_MIN_DELTA_C_PP, st.D2_MIN_SEL_PP, st.D2_MIN_DELTA_SEL_PP, st.D2_MIN_NET_RATIO),
                         (5.0, 5.0, 2.0, 0.5))
        self.assertEqual(st.BASE_ARMS, ("iter1", "pool", "single"))
        self.assertEqual((arms.POOL_K, arms.QUESTION_K, arms.QUESTION_TOPKS), (20, 100, (3, 5, 10, 20, 50, 100)))
        self.assertEqual(arms.RS_SALT, "W1-1216-01-rs")


class TestBootstrap(unittest.TestCase):
    def rows(self, seed=1, n_q=40):
        rng = random.Random(seed)
        out = []
        for ds in ("musique", "hotpotqa", "2wikimultihopqa"):
            for i in range(n_q):
                for bb in ("A", "B"):                    # 同一题的两个骨干
                    out.append({"dataset": ds, "qid": f"{ds}{i}", "n": 1, "a": rng.random() < 0.6,
                                "b": rng.random() < 0.5, "note": "x"})
        return out

    def test_cluster_sums(self):
        s = st.cluster_sums(self.rows(), key=lambda r: (r["dataset"], r["qid"]))
        self.assertEqual(sorted(s), ["2wikimultihopqa", "hotpotqa", "musique"])
        self.assertEqual(len(s["hotpotqa"]), 40)
        self.assertTrue(all(u["n"] == 2.0 and "note" not in u and "qid" not in u for u in s["hotpotqa"]))
        self.assertEqual(st.total(s)["n"], 240.0)

    def test_same_as_reference_and_deterministic(self):
        s = st.cluster_sums(self.rows(), key=lambda r: (r["dataset"], r["qid"]))
        fns = {"d": st.diff_pp("a", "b"), "m": st.mean_pp("a")}
        got = st.bootstrap(s, fns, B=200, seed=st.BOOT_SEED)
        ref = ref_bootstrap(s, fns, 200, st.BOOT_SEED)
        for k in fns:
            self.assertAlmostEqual(got[k]["lo"], ref[k][0], places=9)
            self.assertAlmostEqual(got[k]["hi"], ref[k][1], places=9)
            self.assertEqual(got[k]["B"], 200)
        self.assertEqual(st.bootstrap(s, fns, B=200), got)
        self.assertLessEqual(got["d"]["lo"], fns["d"](st.total(s)))
        self.assertGreaterEqual(got["d"]["hi"], fns["d"](st.total(s)))

    def test_constant_and_undefined(self):
        s = {"x": [{"n": 1.0, "a": 1.0, "b": 0.0}] * 5, "y": [{"n": 1.0, "a": 1.0, "b": 0.0}] * 3}
        b = st.bootstrap(s, {"d": st.diff_pp("a", "b"), "u": lambda t: None}, B=50)
        self.assertEqual((b["d"]["lo"], b["d"]["hi"], b["d"]["n_undefined"]), (100.0, 100.0, 0))
        self.assertEqual((b["u"]["lo"], b["u"]["n_undefined"]), (-math.inf, 50))

    def test_per_dataset(self):
        s = {"x": [{"n": 1.0, "a": 1.0, "b": 0.0}, {"n": 1.0, "a": 0.0, "b": 0.0}], "y": [{"n": 1.0, "a": 0.0, "b": 1.0}],
             "z": []}
        p = st.per_dataset(s, st.diff_pp("a", "b"))
        self.assertEqual(p, {"x": 50.0, "y": -100.0, "z": None})
        self.assertEqual(st.n_positive(p), 1)


class TestD1(unittest.TestCase):
    def test_thresholds(self):
        ok = {"a": 1.0, "b": 0.5, "c": -1.0}
        self.assertEqual(st.all_pass(st.d1_checks(5.0, 0.01, ok)), "pass")
        self.assertEqual(st.all_pass(st.d1_checks(5.0 - 1e-12, 0.01, ok)), "pass")
        self.assertEqual(st.all_pass(st.d1_checks(4.99, 0.01, ok)), "fail")
        self.assertEqual(st.all_pass(st.d1_checks(9.0, 0.0, ok)), "fail")            # 下界须严格大于 0
        self.assertEqual(st.all_pass(st.d1_checks(9.0, 1.0, {"a": 1.0, "b": 0.0, "c": 3.0})), "pass")
        self.assertEqual(st.all_pass(st.d1_checks(9.0, 1.0, {"a": 1.0, "b": 0.0, "c": -3.0})), "fail")
        self.assertEqual(st.all_pass(st.d1_checks(None, 1.0, ok)), "fail")

    def test_implementation(self):
        self.assertTrue(all(st.d1_implementation(0.01, 0.30, 0.60).values()))
        self.assertFalse(st.d1_implementation(0.0101, 0.30, 0.60)["bm25_replay_ok"])
        self.assertFalse(st.d1_implementation(0.0, 0.29, 0.60)["e5_floor_ok"])
        self.assertFalse(st.d1_implementation(None, None, 0.60)["e5_floor_ok"])


class TestD2(unittest.TestCase):
    def test_best_base_ties(self):
        self.assertEqual(st.best_base({"iter1": 5, "pool": 5, "single": 5}), "iter1")
        self.assertEqual(st.best_base({"iter1": 5, "pool": 6, "single": 6}), "pool")
        self.assertEqual(st.best_base({"iter1": 5, "pool": 5, "single": 6}), "single")
        self.assertEqual(st.best_base({"iter1": 7, "pool": 6, "single": 6}), "iter1")

    def checks(self, **kw):
        a = dict(delta_c=5.0, delta_c_lower=0.1, sel_e5=5.0, dsel=2.0, dsel_lower=0.1,
                 dsel_per_ds={"a": 1.0, "b": 2.0, "c": -1.0}, selnet_e5=2.5, sel_e5_contain=0.1, dsel_contain=0.1)
        a.update(kw)
        return st.d2_checks(**a)

    def test_thresholds(self):
        self.assertEqual(st.all_pass(self.checks()), "pass")
        for kw, key in ((dict(delta_c=4.99), "D2_1_delta_c_ge_5"), (dict(delta_c_lower=0.0), "D2_1_lower_gt_0"),
                        (dict(sel_e5=4.99), "D2_2_sel_e5_ge_5"), (dict(dsel=1.99), "D2_3_delta_sel_ge_2"),
                        (dict(dsel_lower=0.0), "D2_3_lower_gt_0"),
                        (dict(dsel_per_ds={"a": 1.0, "b": 0.0, "c": 0.0}), "D2_3_datasets_positive_ge_2"),
                        (dict(selnet_e5=2.49), "D2_4_net_ge_half"), (dict(sel_e5_contain=0.0), "same_direction_contain"),
                        (dict(dsel_contain=-0.1), "same_direction_contain")):
            c = self.checks(**kw)
            self.assertFalse(c[key], key)
            self.assertEqual(st.all_pass(c), "fail")
        self.assertTrue(self.checks(sel_e5=8.0, selnet_e5=4.0)["D2_4_net_ge_half"])     # 0.5 倍含边界
        self.assertFalse(self.checks(sel_e5=None)["D2_4_net_ge_half"])


class TestArms(unittest.TestCase):
    def ps(self, ids):
        return [Passage(pid=str(i), text=f'"T{i}"\nbody {i}') for i in ids]

    def test_contexts(self):
        p0 = self.ps([1, 2, 3])
        hits = self.ps([2, 9, 9, 4] + list(range(10, 40)))
        c = arms.contexts(p0, hits)
        self.assertEqual([p.pid for p in c["p0"]], ["1", "2", "3"])
        self.assertEqual(c["c8"], baseline_context(p0, hits, 5))
        self.assertEqual(c["c"], build_pool(p0, hits, 20))
        self.assertEqual([p.pid for p in c["c8"]], ["1", "2", "3", "9", "4", "10"])
        self.assertLessEqual(len(c["c"]), 23)
        self.assertEqual(len(arms.contexts(self.ps([1]), self.ps(range(5, 60)))["c8"]), 6)
        self.assertEqual(len(arms.contexts(p0, self.ps(range(5, 60)))["c8"]), 8)
        with self.assertRaises(ValueError):
            arms.contexts(self.ps([1, 2, 3, 4]), [])

    def test_rs(self):
        s = arms.rs_seed("hotpotqa", "q1", "Qwen3-8B", "e5")
        self.assertEqual(s, hkey("W1-1216-01-rs", "hotpotqa", "q1|Qwen3-8B|e5") % (2 ** 32))
        self.assertNotEqual(s, arms.rs_seed("hotpotqa", "q1", "Qwen3-8B", "bm25"))
        idx = arms.rs_indices(23, 4, s)
        self.assertEqual(idx, sorted(set(idx)))
        self.assertEqual(len(idx), 4)
        self.assertEqual(idx, arms.rs_indices(23, 4, s))
        self.assertEqual(arms.rs_indices(5, 5, s), [0, 1, 2, 3, 4])
        with self.assertRaises(ValueError):
            arms.rs_indices(3, 4, s)

    def test_oracle_texts(self):
        par = [("Moon Song", "Moon Song is a film."), ("Dee Wu", "Dee Wu was a director.")]
        self.assertEqual(arms.oracle_texts(par), [tax.gold_text(t, x) for t, x in par])
        self.assertEqual(arms.oracle_texts(par)[0], '"Moon Song"\nMoon Song is a film.')


if __name__ == "__main__":
    unittest.main()
