# -*- coding: utf-8 -*-
"""scripts/k1_t0.py（指南第 11.3 节，T0，零 GPU）：单题的量、门槛、命令行（不覆盖、dry-run、0a 不全、清单被改）
与回传文件不含正文。"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("k1_t0_under_test", os.path.join(_HERE, "..", "scripts", "k1_t0.py"))
t0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t0)

DS = "2wikimultihopqa"
N_DEV = 2300                      # 第 2,001 题起正好 300 题：probe300 = 第 2,001–2,300 题
QA, QB, QC = "q2000", "q2001", "q2002"
QTEXT = {QA: "Who directed the film Moon Song?", QB: "Which film came out first, Moon Song or Sun Song?",
         QC: "Where was Zed Lane born?"}
GOLD = {QA: (["Dee Wu"], ["Moon Song", "Dee Wu"]), QB: (["Moon Song"], ["Moon Song", "Sun Song"]),
        QC: (["Rome"], ["Zed Lane"])}
MOON = '"Moon Song"\nMoon Song is a 1949 film directed by Dee Wu.'
DEE = '"Dee Wu"\nDee Wu was a director.'
SUN = '"Sun Song"\nSun Song is a 1950 film.'
POOLS = {QA: [MOON, DEE, '"Rome"\nRome is a city.'], QB: [SUN, MOON], QC: ['"Ann"\nAnn was born in Rome.']}
DRAFT = {QA: "Bob directed it. So the answer is Bob.", QB: "So the answer is Moon Song.", QC: "So the answer is Paris."}


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def write_dev(data_dir):
    os.makedirs(os.path.join(data_dir, DS), exist_ok=True)
    ids = [f"q{i}" for i in range(N_DEV)]
    with open(os.path.join(data_dir, DS, "questions.jsonl"), "w", encoding="utf-8") as f:
        for q in ids:
            text, (answers, titles) = (QTEXT[q], GOLD[q]) if q in QTEXT else (f"Is filler {q} old?", (["yes"], ["F"]))
            f.write(json.dumps({"id": q, "question": text, "golden_answers": answers,
                                "metadata": {"type": "compositional" if q in QTEXT else "comparison",
                                             "supporting_facts": {"title": titles, "sent_id": [0] * len(titles)}}})
                    + "\n")
    write_json(os.path.join(data_dir, "qids", f"{DS}_probe300.json"), ids[2000:])
    return ids[2000:]


def write_0a(run_dir, qids, bb, drop=()):
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, f"0a.{DS}.{bb}.jsonl"), "w", encoding="utf-8") as f:
        for q in qids:
            if q in drop:
                continue
            if q in POOLS:
                rec = {"qid": q, "routed": False, "draft": DRAFT[q], "pool_ids": [f"p{i}" for i in range(len(POOLS[q]))],
                       "pool_texts": POOLS[q]}
            else:
                rec = {"qid": q, "routed": True, "draft": None, "pool_ids": [], "pool_texts": []}
            f.write(json.dumps(rec) + "\n")


class TestAnalyze(unittest.TestCase):
    def rec(self, q):
        return {"qid": q, "routed": False, "draft": DRAFT[q], "pool_ids": list(range(len(POOLS[q]))),
                "pool_texts": POOLS[q]}

    def test_entity_question(self):
        r = t0.analyze(self.rec(QA), QTEXT[QA], *GOLD[QA], DS)
        self.assertEqual(r["answer_kind"], "entity")
        self.assertTrue(r["avail"] and r["chain_ok"] and r["exact_joinable"] and r["all_gold_in_pool"])
        self.assertTrue(r["draft_wrong"])
        self.assertEqual((r["n_gold_titles"], r["n_gold_in_pool"], r["n_anchors"]), (2, 2, 1))

    def test_in_question_uses_gold_cover(self):
        r = t0.analyze(self.rec(QB), QTEXT[QB], *GOLD[QB], DS)
        self.assertEqual(r["answer_kind"], "in_question")
        self.assertTrue(r["avail"])                       # 两个锚点的并联链含两个金标页
        self.assertFalse(r["draft_wrong"])
        r2 = t0.analyze(dict(self.rec(QB), pool_texts=[MOON], pool_ids=[0]), QTEXT[QB], *GOLD[QB], DS)
        self.assertFalse(r2["avail"])                     # 金标页不全

    def test_no_gold_page(self):
        r = t0.analyze(self.rec(QC), QTEXT[QC], *GOLD[QC], DS)
        self.assertEqual(r["n_gold_in_pool"], 0)
        self.assertFalse(r["avail"])

    def test_routed_and_overflow(self):
        r = t0.analyze({"qid": "x", "routed": True, "draft": None}, "Is it?", ["yes"], ["A"], DS)
        self.assertTrue(r["routed"])
        self.assertFalse(r["avail"])
        with mock.patch.object(t0.ch, "MAX_PATHS", 0):
            r = t0.analyze(self.rec(QA), QTEXT[QA], *GOLD[QA], DS)
        self.assertTrue(r["overflow"])
        self.assertFalse(r["avail"])

    def test_answer_kind(self):
        self.assertEqual(t0.answer_kind(["yes"], "Is it?")[0], "yesno")
        self.assertEqual(t0.answer_kind([""], "Who?")[0], "none")
        self.assertEqual(t0.answer_kind(["Paris", "Ann"], "Did Ann go?"), ("entity", ["paris"]))

    def test_verdict_thresholds_inclusive(self):
        v = t0.verdicts({"U_pp": 8.0, "avail_given_pool_gold": 0.5, "exact_joinable_given_nonrouted": 0.3})
        self.assertEqual((v["T0_K1"], v["T0_K2"]), ("pass", "j1b_eligible"))
        v = t0.verdicts({"U_pp": 7.99, "avail_given_pool_gold": 0.9, "exact_joinable_given_nonrouted": 0.29})
        self.assertEqual((v["T0_K1"], v["T0_K2"]), ("fail", "closed"))
        v = t0.verdicts({"U_pp": 20.0, "avail_given_pool_gold": 0.49, "exact_joinable_given_nonrouted": None})
        self.assertEqual((v["T0_K1"], v["T0_K2"]), ("fail", "closed"))
        self.assertEqual((t0.U_MIN_PP, t0.AVAIL_MIN, t0.K2_JOIN_MIN), (8.0, 0.50, 0.30))


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.data, self.bka_dir, self.out = (os.path.join(root, x) for x in ("data", "bka", "k1t0"))
        self.qids = write_dev(self.data)
        for bb in t0.BACKBONES:
            write_0a(self.bka_dir, self.qids, bb)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, {"STEPRAG_DATA_DIR": self.data}))

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            rc = t0.main(["--in-dir", self.bka_dir, "--out-dir", self.out, "--datasets", DS] + list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_counts_files_and_no_overwrite(self):
        rc, out, err = self.cli()
        self.assertEqual(rc, 0, err + out)
        s = json.loads(out)
        self.assertFalse(s["full_run"])
        self.assertEqual(s["verdict"]["T0_K1"], "not_evaluated")
        cell = s["cells"][0]
        self.assertEqual((cell["n"], cell["n_routed"], cell["n_nonrouted"], cell["n_pool_gold"]), (300, 297, 3, 2))
        self.assertEqual((cell["n_U"], cell["n_avail_in_pool_gold"], cell["n_exact_joinable"]), (1, 2, 2))
        self.assertAlmostEqual(cell["rates"]["U_pp"], 100 / 300)
        self.assertEqual(s["merged"]["n"], 600)
        with open(os.path.join(self.out, "t0.summary.json"), "rb") as f:
            f.read().decode("ascii")
        for bb in t0.BACKBONES:
            path = os.path.join(self.out, f"t0.{DS}.{bb}.numeric.jsonl")
            with open(path, encoding="ascii") as f:
                rows = [json.loads(x) for x in f]
            self.assertEqual(len(rows), 300)
            for r in rows:
                for v in r.values():
                    self.assertIsInstance(v, (bool, int, str))
                self.assertFalse({"draft", "pool_texts", "question", "title", "answer"} & set(r))
        rc, out, _ = self.cli()
        self.assertEqual(rc, 2)
        self.assertIn("不覆盖", json.loads(out)["error"])

    def test_dry_run_writes_nothing(self):
        rc, out, err = self.cli("--dry-run")
        self.assertEqual(rc, 0, err)
        self.assertFalse(os.path.exists(self.out))

    def test_incomplete_0a(self):
        write_0a(self.bka_dir, self.qids, t0.BACKBONES[0], drop={QA})
        rc, out, _ = self.cli()
        self.assertEqual(rc, 2)
        self.assertIn("缺 1 题", json.loads(out)["error"])
        rc, out, err = self.cli("--allow-incomplete", "--dry-run")
        self.assertEqual(rc, 0, err)
        self.assertTrue(json.loads(out)["incomplete"])

    def test_tampered_probe_list(self):
        write_json(os.path.join(self.data, "qids", f"{DS}_probe300.json"), list(reversed(self.qids)))
        rc, out, _ = self.cli("--dry-run")
        self.assertEqual(rc, 2)
        self.assertIn("构造不一致", json.loads(out)["error"])


if __name__ == "__main__":
    unittest.main()
