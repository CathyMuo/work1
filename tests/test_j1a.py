# -*- coding: utf-8 -*-
"""指南第 14 节（J1a：S1 下只测 H1，W1-1217-02）的 CPU 单测：假分词器、假模型、假检索、小语料，不需要 torch。

覆盖：k1probe.stats 的 arms 参数（默认时与第 11.4 节逐位相同；只给 H1 的五个臂时 τ、ρ(④)、随机税占比与自助区间
都与九个臂时相同）；h1_checks 与 t1_checks 的前三条在同一输入上一致；h1_verdict。tax_probe 的 C1 prep：② ③ 都取自
本数据集的 C1 库；行数、SHA-256 与建库记录核对；BM25 返回的段号必须在本库里、正文逐字相同；任一不通过即不写文件、
以退出码 3 停下；每次只做一个数据集；--corpus 与 --corpus-by-dataset 不能同时给；语料太小即停；--dry-run 不检索、
不写文件。--arm-set h1：读取计划只有五行，run 与 stats 从 prep 摘要读臂的集合，各数据集不一致即停；完整运行时给出
h1_pass 与 h1_fail；部分运行为 not_evaluated；回传文件不含正文。不给新参数时，摘要登记为 wiki18 / all，行为不变。"""
import contextlib
import hashlib
import importlib.util
import io
import itertools
import json
import os
import random
import sys
import tempfile
import types
import unittest
from unittest import mock

from fakes import ContextLM, WordTok
from k1probe import stats as st
from k1probe.batchgen import SamplingReferenceSession
from n2probe import c1 as c1m
from steprag.retrieval import Passage

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("tax_probe_j1a_under_test",
                                               os.path.join(_HERE, "..", "scripts", "tax_probe.py"))
tp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tp)

DS = "2wikimultihopqa"
N_DEV = 2300
N_TRAIN = 1200
N_C1 = 2500                  # C1 库的段数（每题预抽 8 段 × 300 题 = 2,400 段，要够）
N_WIKI = 2500                # 同上：wiki-18 模式也要够 300 × 8 段
OVERSAMPLE = 8
DEMO = "Question: What is it?\nAnswer: It is it. So the answer is it."
FAKE_TORCH = types.SimpleNamespace(inference_mode=contextlib.nullcontext,
                                   cuda=types.SimpleNamespace(is_available=lambda: False))
GOLD_MD = {"supporting_facts": {"title": ["Ann", "Paris"], "sent_id": [0, 0]},
           "context": {"title": ["Ann", "Paris", "Zed"],
                       "sentences": [["Ann was born in Paris."], ["Paris is a city."], ["Zed is a man."]]}}
WIKI_HITS = ([Passage("hg", '"Ann"\nAnn is also a name.'), Passage("ha", '"Other"\nOther lived in Paris.')]
             + [Passage(f"h{i}", f'"Hard {i}"\nBob lived in Rome {i}.') for i in range(10)])
RIGHT = "Ann is born in Paris. So the answer is Paris.\n"
WRONG = "Ann is born in Rome. So the answer is Rome.\n"


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_lines(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def train_rows(n=N_TRAIN):
    out = []
    for i in range(n):
        if i % 2 == 0:
            out.append({"id": f"t{i}", "question": "Where was Ann born?", "golden_answers": ["Paris"], "metadata": GOLD_MD})
        else:
            out.append({"id": f"t{i}", "question": "Is Ann old?", "golden_answers": ["yes"], "metadata": GOLD_MD})
    return out


def c1_rows(ds=DS, n=N_C1):
    """C1 库：第 0 段与金标同名、第 1 段含答案（都应被滤掉），第 2–11 段是难负例，其余是普通段（每 7 段一段含答案）。"""
    docs = [("Ann", "Ann is also a name."), ("Other", "Other lived in Paris.")]
    docs += [(f"Hard {i}", f"Bob lived in Rome {i}.") for i in range(10)]
    docs += [(f"Doc {j}", f"Doc {j} is in " + ("Paris." if j % 7 == 0 else "Rome.")) for j in range(n - len(docs))]
    return [{"id": c1m.pid_of(ds, i), "contents": c1m.contents_of(t, x)} for i, (t, x) in enumerate(docs)]


def write_c1(root, ds, rows, lines=None, sha=None):
    path = c1m.corpus_path(root, ds)
    write_lines(path, rows)
    with open(path, "rb") as f:
        real = hashlib.sha256(f.read()).hexdigest()
    write_json(c1m.record_path(root, ds),
               {"dataset": ds, "status": "ok", "format_version": c1m.FORMAT_VERSION, "checks": {"rows_ok": True},
                "corpus": {"file": c1m.CORPUS_FILE, "lines": len(rows) if lines is None else lines,
                           "sha256": sha or real}})


class Retriever:
    def __init__(self, hits):
        self.hits, self.queries = list(hits), []

    def search(self, query, k):
        self.queries.append((query, k))
        return list(self.hits)[:k]


# ================================================================ k1probe.stats：arms 参数与 H1 判据
class TestStatsArms(unittest.TestCase):
    @staticmethod
    def rows(seed=0, n=40):
        rng = random.Random(seed)
        return [{a: {m: rng.randint(0, 1) for m in st.DIRECTION_METRICS} for a in st.ARMS} for _ in range(n)]

    def test_default_unchanged_and_h1_subset_equal(self):
        rows = self.rows()
        n, s = st.unit_sums(rows)
        self.assertEqual((n, s), st.unit_sums(rows, arms=st.ARMS))
        rows_h1 = [{a: r[a] for a in st.H1_ARMS} for r in rows]          # 没有 K1 的四个臂也能算
        nh, sh = st.unit_sums(rows_h1, arms=st.H1_ARMS)
        self.assertEqual({k.split(".")[0] for k in sh}, set(st.H1_ARMS))
        for m in st.DIRECTION_METRICS:
            full_b, h1_b = st.block(n, s, m), st.block(nh, sh, m, st.H1_ARMS)
            self.assertEqual(full_b, st.block(n, s, m, st.ARMS))
            for k in ["tau", "random_share"] + [f"{p}_{a}" for p in ("acc", "rho") for a in st.H1_ARMS]:
                self.assertEqual(full_b[k], h1_b[k], k)
            self.assertFalse([k for k in h1_b if "k1" in k or k.endswith(("_rs", "_iso", "_sc"))])
        self.assertEqual(set(st.block(0, {}, "em", st.H1_ARMS)), {f"{p}_{a}" for p in ("acc", "rho") for a in st.H1_ARMS}
                         | {"tau", "random_share"})

    def test_bootstrap_same_draws(self):
        strata, strata_h1 = {}, {}
        for k, ds in enumerate(("a", "b", "c")):
            rows = self.rows(seed=k + 1, n=25)
            strata[ds] = [st.unit_sums([r]) for r in rows]
            strata_h1[ds] = [st.unit_sums([{a: r[a] for a in st.H1_ARMS}], arms=st.H1_ARMS) for r in rows]
        full = st.bootstrap(strata, "em", B=300)
        h1 = st.bootstrap(strata_h1, "em", keys=st.H1_BOOT_KEYS, B=300, arms=st.H1_ARMS)
        self.assertEqual(set(h1), set(st.H1_BOOT_KEYS))
        for k in ("tau", "rho_c4", "random_share"):
            self.assertEqual(full[k], h1[k], k)

    def test_h1_checks_same_as_first_three_t1_checks(self):
        taus = [None, -1.0, 0.0, 4.99, 5.0 - 1e-12, 5.0, 8.0]
        rhos = [None, -0.5, 0.69, 0.70 - 1e-12, 0.70, 0.9]
        ctaus = [None, -1.0, 0.0, 2.0]
        for tau, r4, rsh, ctau, cr4, crs in itertools.product(taus, rhos, rhos, ctaus, rhos, rhos):
            em = {"tau": tau, "rho_c4": r4, "random_share": rsh}
            ct = {"tau": ctau, "rho_c4": cr4, "random_share": crs}
            full = st.t1_checks(em, ct, None)
            self.assertEqual(st.h1_checks(em, ct), {k: full[k] for k in st.H1_CHECKS})

    def test_h1_verdict_and_frozen_thresholds(self):
        ok = {k: True for k in st.H1_CHECKS}
        self.assertEqual(st.h1_verdict(ok)["verdict"], "h1_pass")
        for k in st.H1_CHECKS:
            v = st.h1_verdict(dict(ok, **{k: False}))
            self.assertEqual((v["verdict"], v["H1"]), ("h1_fail", False))
        self.assertEqual((st.TAX_MIN_PP, st.POS_MAX_RECOVERY, st.LEN_MAX_SHARE), (5.0, 0.70, 0.70))
        self.assertEqual(st.H1_ARMS, tuple(tp.SINGLE_ARMS))


# ================================================================ tax_probe：C1 的 prep、--arm-set h1 的 run 与 stats
class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.data, self.out = os.path.join(root, "data"), os.path.join(root, "runs")
        self.c1root = os.path.join(root, "c1", "corpus")
        self.wiki = os.path.join(root, "wiki")
        self.model_dir = os.path.join(root, "models", "Fake-8B")
        write_json(os.path.join(self.model_dir, "config.json"), {})
        dev = [{"id": f"q{i}", "question": f"What is dev {i}?", "golden_answers": ["x"]} for i in range(N_DEV)]
        write_lines(os.path.join(self.data, DS, "questions.jsonl"), dev)
        write_json(os.path.join(self.data, "qids", f"{DS}_probe300.json"), [f"q{i}" for i in range(2000, 2300)])
        write_lines(os.path.join(self.data, DS, "train.jsonl"), train_rows())
        write_json(os.path.join(self.data, "demos", f"{DS}.json"), {"demo": DEMO})
        self.c1 = c1_rows()
        write_c1(self.c1root, DS, self.c1)
        write_lines(os.path.join(self.wiki, "wiki.jsonl"),
                    [{"id": str(i), "contents": f'"Doc {i}"\nDoc {i} is in ' + ("Paris." if i % 7 == 0 else "Rome.")}
                     for i in range(N_WIKI)])
        self.tok = WordTok()
        self.retriever = Retriever([Passage(r["id"], r["contents"]) for r in self.c1[:12]])
        self.n_load = 0
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(sys.modules, {"torch": FAKE_TORCH}))
        stack.enter_context(mock.patch.dict(os.environ, {"STEPRAG_DATA_DIR": self.data, "STEPRAG_MODEL_DIR": self.model_dir,
                                                         "STEPRAG_INDEX_URL": "http://localhost:1/idx",
                                                         "STEPRAG_CORPUS_DIR": os.path.join(root, "absent")}))
        stack.enter_context(mock.patch.object(tp, "CORPUS_LINES", N_WIKI))
        stack.enter_context(mock.patch.object(tp, "N_NEG", 3))
        stack.enter_context(mock.patch.object(tp, "RAND_OVERSAMPLE", OVERSAMPLE))
        stack.enter_context(mock.patch.object(tp, "load_hf", self.load_hf))
        stack.enter_context(mock.patch.object(tp, "SamplingHFSession",
                                              lambda model: SamplingReferenceSession(ContextLM(self.tok))))
        stack.enter_context(mock.patch.object(tp, "HttpBM25Retriever", lambda *a, **k: self.retriever))

    def load_hf(self, model_dir):
        self.n_load += 1
        return object(), self.tok

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            try:
                rc = tp.main(list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def ok(self, *argv):
        rc, out, err = self.cli(*argv)
        self.assertEqual(rc, 0, err + out)
        return out

    def refused(self, argv, text, code=2):
        n0 = self.n_load
        rc, out, err = self.cli(*argv)
        self.assertEqual(rc, code, err + out)
        self.assertIn(text, err + out)
        self.assertEqual(self.n_load, n0)
        return out

    def o(self, *argv):
        return list(argv) + ["--out-dir", self.out]

    def ids(self):
        return json.loads(self.ok("ids", "--datasets", DS))

    def c1_prep_argv(self, *extra, first=3):
        argv = ["prep", "--datasets", DS, "--corpus-by-dataset", self.c1root, "--arm-set", "h1", "--out-dir", self.out]
        return argv + (["--first", str(first)] if first else []) + list(extra)

    def prep_files(self):
        return [os.path.join(self.out, f"prep.{DS}{e}") for e in (".jsonl", ".summary.json")]


class TestC1Prep(Base):
    def test_contexts_from_own_corpus(self):
        self.ids()
        self.ok(*self.c1_prep_argv())
        summ = load_json(self.prep_files()[1])
        self.assertEqual((summ["setting"], summ["arm_set"], summ["guide"]), ("C1", "h1", "14.2"))
        self.assertEqual(summ["corpus_check"], {"file": "corpus.jsonl", "n_lines": N_C1, "expected": N_C1,
                                                "lines_ok": True, "sha256_ok": True})
        self.assertEqual(summ["index_check"]["n_hits"], 3 * 12)
        self.assertTrue(summ["index_check"]["ok"])
        self.assertEqual((summ["n_ok"], summ["stop"]), (3, False))
        self.assertEqual(set(summ["neg_words_mean_only_report"]), {"hard_c2", "random_c3"})
        corpus_texts = {r["contents"] for r in self.c1}
        for r in load_lines(self.prep_files()[0]):
            self.assertEqual(r["hard_ids"], [c1m.pid_of(DS, i) for i in (2, 3, 4)])   # 同名金标、含答案的两段被滤掉
            negs3 = [t for t, g in zip(r["c3"], r["c2_gold"]) if not g]
            self.assertTrue(all(t in corpus_texts and "Paris" not in t for t in negs3))  # ③ 也取自本数据集的库
            self.assertTrue(all(0 <= int(x) < N_C1 for x in r["rand_lines"]))
        self.assertEqual(self.retriever.queries[0], ("Where was Ann born?", tp.BM25_DEPTH))

    def test_dry_run_reads_record_only(self):
        self.ids()
        out = json.loads(self.ok(*self.c1_prep_argv("--dry-run", first=None)))
        self.assertEqual((out["setting"], out["arm_set"], out["rows_per_question"]), ("C1", "h1", 5))
        self.assertEqual(out["c1_corpus"]["lines_expected"], N_C1)
        self.assertEqual(out["n_questions"][DS], 300)
        self.assertEqual(self.retriever.queries, [])
        self.assertFalse(os.path.exists(self.out))

    def check_failed(self, field, key):
        rc, out, err = self.cli(*self.c1_prep_argv())
        self.assertEqual(rc, 3, err + out)
        res = json.loads(out)
        self.assertEqual(res["status"], "check_failed")
        self.assertFalse(any(os.path.exists(p) for p in self.prep_files()))         # 不写文件
        return res[field][key]

    def test_corpus_sha_and_lines_checked(self):
        self.ids()
        write_c1(self.c1root, DS, self.c1, sha="0" * 64)
        self.assertFalse(self.check_failed("corpus_check", "sha256_ok"))
        write_c1(self.c1root, DS, self.c1, lines=N_C1 + 1)
        self.assertFalse(self.check_failed("corpus_check", "lines_ok"))

    def test_index_must_serve_this_corpus(self):
        self.ids()
        self.retriever.hits = list(WIKI_HITS)                                       # 接到了 wiki-18 的接口
        self.assertEqual(self.check_failed("index_check", "n_not_in_corpus"), 3 * 12)
        self.retriever.hits = [Passage(self.c1[5]["id"], '"Hard 3"\nBob lived in Rome 99.')] + [
            Passage(r["id"], r["contents"]) for r in self.c1[2:12]]                 # 段号对、正文不对
        self.assertEqual(self.check_failed("index_check", "n_text_mismatch"), 3)

    def test_argument_guards(self):
        self.ids()
        argv = self.c1_prep_argv()
        self.refused(argv[:3] + ["hotpotqa"] + argv[3:], "每次只做一个数据集")
        self.refused(self.c1_prep_argv("--corpus", self.wiki), "不能同时给")
        os.remove(c1m.record_path(self.c1root, DS))
        self.refused(self.c1_prep_argv(), "建库记录")
        write_c1(self.c1root, DS, self.c1[:2000])                                   # 2,000 段 < 300 × 8
        self.refused(self.c1_prep_argv("--dry-run"), "不够每题预抽")
        self.assertEqual(self.retriever.queries, [])

    def test_wiki18_default_registered_and_unchanged(self):
        self.ids()
        self.retriever.hits = list(WIKI_HITS)
        self.ok("prep", "--datasets", DS, "--first", "3", "--corpus", self.wiki, "--out-dir", self.out)
        summ = load_json(self.prep_files()[1])
        self.assertEqual((summ["setting"], summ["arm_set"], summ["guide"]), ("wiki18", "all", "11.4"))
        self.assertNotIn("corpus_check", summ)
        rec = load_lines(self.prep_files()[0])[0]
        self.assertEqual(rec["hard_ids"], ["h0", "h1", "h2"])
        self.assertEqual([r["arm"] for r in tp.build_rows(rec, "h1")], list(tp.SINGLE_ARMS))
        self.assertEqual(tp.build_rows(rec)[:5], tp.build_rows(rec, "h1"))
        self.assertGreater(len(tp.build_rows(rec)), 5)
        out = json.loads(self.ok(*self.o("run", "--dataset", DS, "--backbone", tp.BACKBONES[0], "--first", "3",
                                         "--dry-run")))
        self.assertEqual(out["arm_set"], "all")
        self.assertGreater(out["rows_per_question_mean"], 5)


class TestH1RunStats(Base):
    def test_run_and_partial_stats(self):
        self.ids()
        self.ok(*self.c1_prep_argv())
        out = json.loads(self.ok(*self.o("run", "--dataset", DS, "--backbone", tp.BACKBONES[0], "--first", "3",
                                         "--dry-run")))
        self.assertEqual((out["n_rows_total"], out["rows_per_question_mean"], out["arm_set"], out["setting"]),
                         (15, 5, "h1", "C1"))
        self.assertEqual(self.n_load, 0)
        for bb in tp.BACKBONES:
            self.ok(*self.o("run", "--dataset", DS, "--backbone", bb, "--first", "3"))
        runs = load_lines(os.path.join(self.out, f"run.{DS}.{tp.BACKBONES[0]}.jsonl"))
        self.assertEqual([(x["arm"], x["j"]) for x in runs[0]["rows"]], [(a, 0) for a in tp.SINGLE_ARMS])
        self.assertTrue(all(isinstance(x["n_prompt"], int) and x["n_prompt"] > 0 for x in runs[0]["rows"]))
        s = json.loads(self.ok(*self.o("stats", "--datasets", DS, "--first", "3")))
        self.assertEqual((s["verdict"]["verdict"], s["guide"], s["setting"], s["arm_set"]),
                         ("not_evaluated", "14.5", "C1", "h1"))
        self.assertEqual(set(s["checks"]), set(st.H1_CHECKS))
        self.assertEqual(set(s["bootstrap_em"]), set(st.H1_BOOT_KEYS))
        self.assertNotIn("acc_k1", s["merged"]["em"])
        self.assertFalse([k for k in s["thresholds"] if k.startswith(("k1_", "vote_"))])
        self.assertEqual(s["merged"]["em"]["acc_c1"], 100.0)                       # 只有金标：假模型答 Paris
        lens = s["report_only"]["prompt_tokens_mean_by_dataset"][DS]
        self.assertTrue(all(lens[a] > 0 for a in tp.SINGLE_ARMS))
        self.assertGreater(lens["c2"], lens["c1"])
        for bb in tp.BACKBONES:
            with open(os.path.join(self.out, f"j1.{DS}.{bb}.numeric.jsonl"), encoding="ascii") as f:
                rows = [json.loads(x) for x in f]
            self.assertEqual(len(rows), 3)
            self.assertFalse(set(rows[0]) & {"k1", "rs", "iso", "sc"})
            text = json.dumps(rows)
            for bad in ("Paris", "Ann", "Rome", "Question"):
                self.assertNotIn(bad, text)
        self.refused(self.o("stats", "--datasets", DS, "--first", "3"), "不覆盖")

    def test_arm_set_guards(self):
        self.ids()
        self.ok(*self.c1_prep_argv())
        sp = self.prep_files()[1]
        summ = load_json(sp)
        write_json(sp, dict(summ, arm_set="weird"))
        self.refused(self.o("run", "--dataset", DS, "--backbone", tp.BACKBONES[0], "--first", "3"), "不认识")
        write_json(sp, summ)
        recs = load_lines(self.prep_files()[0])
        other = "hotpotqa"
        write_lines(os.path.join(self.out, f"prep.{other}.jsonl"), recs)
        write_json(os.path.join(self.out, f"prep.{other}.summary.json"), dict(summ, dataset=other, arm_set="all"))
        self.refused(self.o("stats", "--datasets", DS, other, "--first", "3", "--allow-incomplete"), "不一致")


class TestH1FullVerdict(Base):
    """完整运行（三个数据集、两个骨干、全部题、未用 --first）：直接写 prep 与 run 的文件，控制各臂对错。"""

    N_Q = 10

    def write_full(self, c4_right):
        gold = [("Ann", "Ann was born in Paris."), ("Paris", "Paris is a city.")]
        hard = [(f"x{i}", f'"Hard {i}"\nBob lived in Rome {i}.') for i in range(3)]
        rand = [(str(i), f'"Doc {i}"\nDoc {i} is in Rome.') for i in range(3)]
        right = {"c1": lambda i: True, "c2": lambda i: i < 5, "c3": lambda i: i < 8, "c4": c4_right,
                 "rbm25": lambda i: i < 5}
        for ds in tp.DATASETS:
            recs = [tp.build_question(ds, f"{ds}-{i}", "Where was Ann born?", ["Paris"], gold, hard, rand)
                    for i in range(self.N_Q)]
            write_lines(os.path.join(self.out, f"prep.{ds}.jsonl"), recs)
            write_json(os.path.join(self.out, f"prep.{ds}.summary.json"),
                       {"dataset": ds, "n_list": self.N_Q, "n_ok": self.N_Q, "stop": False, "first": None,
                        "setting": "C1", "arm_set": "h1", "guide": "14.2"})
            for bb in tp.BACKBONES:
                write_lines(os.path.join(self.out, f"run.{ds}.{bb}.jsonl"),
                            [{"qid": r["qid"], "rows": [{"arm": a, "j": 0, "text": RIGHT if right[a](i) else WRONG,
                                                         "n_prompt": 10} for a in tp.SINGLE_ARMS]}
                             for i, r in enumerate(recs)])

    def test_scoring_of_fixture_texts(self):
        for ds in tp.DATASETS:
            self.assertEqual(set(tp._score(RIGHT, ["Paris"], ds).values()), {1})
            self.assertEqual(set(tp._score(WRONG, ["Paris"], ds).values()), {0})

    def test_h1_pass(self):
        self.write_full(lambda i: i < 6)
        s = json.loads(self.ok(*self.o("stats")))
        self.assertTrue(s["full_run"])
        em = s["merged"]["em"]
        self.assertAlmostEqual(em["tau"], 50.0)
        self.assertAlmostEqual(em["rho_c4"], 0.2)
        self.assertAlmostEqual(em["random_share"], 0.4)
        self.assertEqual(s["checks"], {k: True for k in st.H1_CHECKS})
        self.assertEqual((s["verdict"]["verdict"], s["verdict"]["H1"]), ("h1_pass", True))
        self.assertTrue(os.path.exists(os.path.join(self.out, "j1.summary.json")))

    def test_h1_fail_when_position_explains_tax(self):
        self.write_full(lambda i: True)                                             # 金标置前收回全部的税
        s = json.loads(self.ok(*self.o("stats", "--dry-run")))
        self.assertAlmostEqual(s["merged"]["em"]["rho_c4"], 1.0)
        self.assertFalse(s["checks"]["T1_2_not_position"])
        self.assertEqual(s["verdict"]["verdict"], "h1_fail")
        self.assertFalse(os.path.exists(os.path.join(self.out, "j1.summary.json")))  # --dry-run 不写文件


if __name__ == "__main__":
    unittest.main()
