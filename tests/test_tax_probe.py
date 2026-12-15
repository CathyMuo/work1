# -*- coding: utf-8 -*-
"""scripts/tax_probe.py（指南第 11.4 节，J1 税探针）的 CPU 单测：假分词器、假模型、假检索、小语料，不需要 torch。

覆盖：题号清单的构造、核对与不覆盖（含确认集只在第 2 阶段写出、MuSiQue 确认集 1,002 题、与 dev 重叠即停）、
prep 的上下文构造（金标位置、负例过滤、局部名次、链、随机子集、种子）与确定性、负例不足的停止检查、语料行数核对、
run 的读取计划与 dry-run 不加载模型、--first 不一致即拒绝、stats 的计分与回传文件不含正文、行与计划不符即停。"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from fakes import ContextLM, WordTok
from k1probe.batchgen import SamplingReferenceSession
from steprag.retrieval import Passage

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("tax_probe_under_test", os.path.join(_HERE, "..", "scripts", "tax_probe.py"))
tp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tp)

DS = "2wikimultihopqa"
N_DEV = 2300
N_TRAIN = 1200
N_CORPUS = 2000
DEMO = "Question: What is it?\nAnswer: It is it. So the answer is it."
FAKE_TORCH = types.SimpleNamespace(inference_mode=contextlib.nullcontext,
                                   cuda=types.SimpleNamespace(is_available=lambda: False))
GOLD_MD = {"supporting_facts": {"title": ["Ann", "Paris"], "sent_id": [0, 0]},
           "context": {"title": ["Ann", "Paris", "Zed"],
                       "sentences": [["Ann was born in Paris."], ["Paris is a city."], ["Zed is a man."]]}}
HARD = ([Passage("hg", '"Ann"\nAnn is also a name.'), Passage("ha", '"Other"\nOther lived in Paris.')]
        + [Passage(f"h{i}", f'"Hard {i}"\nBob lived in Rome {i}.') for i in range(10)])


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


def train_rows(n=N_TRAIN, prefix="t"):
    out = []
    for i in range(n):
        if i % 2 == 0:
            out.append({"id": f"{prefix}{i}", "question": "Where was Ann born?", "golden_answers": ["Paris"],
                        "metadata": GOLD_MD})
        else:
            out.append({"id": f"{prefix}{i}", "question": "Is Ann old?", "golden_answers": ["yes"], "metadata": GOLD_MD})
    return out


def musique_train(n=N_TRAIN):
    steps = [{"support_paragraph": {"idx": k, "title": t, "paragraph_text": f"{t} text.", "is_supporting": True}}
             for k, t in enumerate(("Ann", "Paris"))]
    return [{"id": f"m{i}", "question": "Where was Ann born?", "golden_answers": ["Paris"],
             "metadata": {"answerable": True, "question_decomposition": steps}} for i in range(n)]


class Retriever:
    def __init__(self, hits=HARD):
        self.hits, self.queries = hits, []

    def search(self, query, k):
        self.queries.append((query, k))
        return list(self.hits)[:k]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.data, self.out = os.path.join(root, "data"), os.path.join(root, "runs")
        self.corpus = os.path.join(root, "corpus")
        self.model_dir = os.path.join(root, "models", "Fake-8B")
        write_json(os.path.join(self.model_dir, "config.json"), {})
        dev = [{"id": f"q{i}", "question": f"What is dev {i}?", "golden_answers": ["x"]} for i in range(N_DEV)]
        write_lines(os.path.join(self.data, DS, "questions.jsonl"), dev)
        write_json(os.path.join(self.data, "qids", f"{DS}_probe300.json"), [f"q{i}" for i in range(2000, 2300)])
        write_lines(os.path.join(self.data, DS, "train.jsonl"), train_rows())
        write_json(os.path.join(self.data, "demos", f"{DS}.json"), {"demo": DEMO})
        write_lines(os.path.join(self.corpus, "wiki.jsonl"),
                    [{"id": str(i), "contents": f'"Doc {i}"\nDoc {i} is in ' + ("Paris." if i % 7 == 0 else "Rome.")}
                     for i in range(N_CORPUS)])
        self.tok = WordTok()
        self.retriever = Retriever()
        self.n_load = 0
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(sys.modules, {"torch": FAKE_TORCH}))
        stack.enter_context(mock.patch.dict(os.environ, {"STEPRAG_DATA_DIR": self.data, "STEPRAG_MODEL_DIR": self.model_dir,
                                                         "STEPRAG_INDEX_URL": "http://localhost:1/idx",
                                                         "STEPRAG_CORPUS_DIR": self.corpus}))
        stack.enter_context(mock.patch.object(tp, "CORPUS_LINES", N_CORPUS))
        stack.enter_context(mock.patch.object(tp, "N_NEG", 3))
        stack.enter_context(mock.patch.object(tp, "RAND_OVERSAMPLE", 5))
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

    def o(self, *argv):
        return list(argv) + ["--out-dir", self.out]

    def ids(self, *extra):
        return json.loads(self.ok("ids", "--datasets", DS, *extra))


class TestIds(Base):
    def test_write_verify_and_confirm_stage2_only(self):
        s = self.ids()
        by = {x["name"]: x for x in s["lists"]}
        self.assertEqual({k: by[k]["n"] for k in by}, {"k1probe300": 300, "k1tune100": 100, "k1screen500": 500,
                                                        "k1confirm": 1000})
        self.assertEqual(by["k1confirm"]["action"], "not_written_stage2_only")
        qdir = os.path.join(self.data, "qids")
        self.assertFalse(os.path.exists(os.path.join(qdir, f"{DS}_k1confirm.json")))
        for name in ("k1probe300", "k1tune100", "k1screen500"):
            with open(os.path.join(qdir, f"{DS}_{name}.json"), "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), by[name]["sha256"])
        probe = load_json(os.path.join(qdir, f"{DS}_k1probe300.json"))
        self.assertTrue(all(int(q[1:]) % 2 == 0 for q in probe))           # 只取合格（非路由）题
        s2 = self.ids()
        self.assertTrue(all(x["action"] in ("exists_identical", "not_written_stage2_only") for x in s2["lists"]))
        s3 = self.ids("--write-confirm")
        conf = {x["name"]: x for x in s3["lists"]}["k1confirm"]
        self.assertEqual((conf["action"], conf["sha256"]), ("written", by["k1confirm"]["sha256"]))
        dev_used = {f"q{i}" for i in range(1000)} | {f"q{i}" for i in range(2000, 2300)}
        self.assertFalse(set(load_json(os.path.join(qdir, f"{DS}_k1confirm.json"))) & dev_used)
        write_json(os.path.join(qdir, f"{DS}_k1tune100.json"), probe[:100])
        self.refused(["ids", "--datasets", DS], "构造不同")

    def test_dry_run_writes_nothing(self):
        s = self.ids("--dry-run")
        self.assertTrue(all(x["action"] in ("would_write", "not_written_stage2_only") for x in s["lists"]))
        self.assertFalse(os.path.exists(os.path.join(self.data, "qids", f"{DS}_k1probe300.json")))

    def test_missing_train_and_overlap(self):
        os.remove(os.path.join(self.data, DS, "train.jsonl"))
        self.refused(["ids", "--datasets", DS], "缺 train 划分")
        write_lines(os.path.join(self.data, DS, "train.jsonl"), train_rows() + [dict(train_rows(1)[0], id="q5")])
        self.refused(["ids", "--datasets", DS], "出现在 dev 里")

    def test_structure_error_reported(self):
        rows = [dict(r, metadata={"supporting_facts": {"title": ["Ann"]}}) for r in train_rows()]
        write_lines(os.path.join(self.data, DS, "train.jsonl"), rows)
        self.refused(["ids", "--datasets", DS], "metadata 没有 context")

    def test_musique_confirm_count(self):
        ids = [f"dev_{i}" for i in range(2417)]
        write_lines(os.path.join(self.data, "musique", "questions.jsonl"),
                    [{"id": q, "question": "What?", "golden_answers": ["x"]} for q in ids])
        bka = tp.bka
        write_json(os.path.join(self.data, "qids", "musique_eval50.json"), bka.spread_sample(ids, 50))
        write_json(os.path.join(self.data, "qids", "musique_eval150.json"), bka.spread_sample(ids, 150))
        write_lines(os.path.join(self.data, "musique", "train.jsonl"), musique_train())
        s = json.loads(self.ok("ids", "--datasets", "musique", "--dry-run"))
        conf = {x["name"]: x for x in s["lists"]}["k1confirm"]
        self.assertEqual(conf["n"], 1002)


class TestPipeline(Base):
    def prep(self, out=None, first=3, code=0):
        rc, o, err = self.cli("prep", "--datasets", DS, "--first", str(first), "--out-dir", out or self.out)
        self.assertEqual(rc, code, err + o)
        return o

    def read_prep(self, out=None):
        with open(os.path.join(out or self.out, f"prep.{DS}.jsonl"), encoding="utf-8") as f:
            return [json.loads(x) for x in f]

    def test_end_to_end(self):
        self.ids()
        self.prep()
        recs = self.read_prep()
        self.assertEqual(len(recs), 3)
        for r in recs:
            n = r["n_gold"] + 3
            self.assertEqual((len(r["c2"]), len(r["c3"]), len(r["c4"]), len(r["ranks"])), (n, n, n, n))
            g2 = [i for i, t in enumerate(r["c2"]) if t in r["c1"]]
            g3 = [i for i, t in enumerate(r["c3"]) if t in r["c1"]]
            self.assertEqual(g2, g3)                                   # ② ③ 金标位置相同
            self.assertEqual(r["c4"][: r["n_gold"]], r["c1"])           # ④ 金标置前
            self.assertEqual(r["hard_ids"], ["h0", "h1", "h2"])         # 去掉同名金标与含答案的段
            self.assertTrue(all("Paris" not in t for t in r["c3"] if t not in r["c1"]))
            self.assertEqual(sorted(r["ranks"]), list(range(1, n + 1)))
            self.assertTrue(r["k1"])
            self.assertEqual([len(s["idx"]) for s in r["rs"]], [len(c["idx"]) for c in r["k1"]])
            self.assertEqual(len(r["sc_seeds"]), len(r["k1"]))
        self.assertEqual(self.retriever.queries[0], ("Where was Ann born?", tp.BM25_DEPTH))
        self.refused(self.o("run", "--dataset", DS, "--backbone", tp.BACKBONES[0]), "--first")
        out = json.loads(self.ok(*self.o("run", "--dataset", DS, "--backbone", tp.BACKBONES[0], "--first", "3",
                                         "--dry-run")))
        self.assertEqual(out["n_todo"], 3)
        self.assertEqual(self.n_load, 0)
        for bb in tp.BACKBONES:
            self.ok(*self.o("run", "--dataset", DS, "--backbone", bb, "--first", "3", "--row-chunk", "4"))
        runs = load_lines(os.path.join(self.out, f"run.{DS}.{tp.BACKBONES[0]}.jsonl"))
        self.assertEqual([(x["arm"], x["j"]) for x in runs[0]["rows"]],
                         [(x["arm"], x["j"]) for x in tp.build_rows(recs[0])])
        s = json.loads(self.ok(*self.o("stats", "--datasets", DS, "--first", "3")))
        self.assertEqual(s["verdict"]["verdict"], "not_evaluated")
        self.assertEqual(s["merged"]["em"]["acc_c1"], 100.0)            # 只有金标：假模型答 Paris
        self.assertIn("rho_k1", s["bootstrap_em"])
        with open(os.path.join(self.out, "j1.summary.json"), "rb") as f:
            f.read().decode("ascii")
        for bb in tp.BACKBONES:
            with open(os.path.join(self.out, f"j1.{DS}.{bb}.numeric.jsonl"), encoding="ascii") as f:
                rows = [json.loads(x) for x in f]
            self.assertEqual(len(rows), 3)
            text = json.dumps(rows)
            for bad in ("Paris", "Ann", "Rome", "Question"):
                self.assertNotIn(bad, text)
        self.refused(self.o("stats", "--datasets", DS, "--first", "3"), "不覆盖")
        path = os.path.join(self.out, f"run.{DS}.{tp.BACKBONES[1]}.jsonl")
        runs = load_lines(path)
        runs[0]["rows"] = runs[0]["rows"][:-1]
        write_lines(path, runs)
        os.remove(os.path.join(self.out, "j1.summary.json"))
        self.refused(self.o("stats", "--datasets", DS, "--first", "3"), "不一致")

    def test_prep_deterministic(self):
        self.ids()
        a, b = os.path.join(self.out, "a"), os.path.join(self.out, "b")
        self.prep(a)
        self.prep(b)
        self.assertEqual(self.read_prep(a), self.read_prep(b))
        self.refused(["prep", "--datasets", DS, "--first", "3", "--out-dir", a], "不覆盖")

    def test_prep_stop_when_negatives_short(self):
        self.ids()
        self.retriever.hits = HARD[:4]
        self.prep(first=3, code=3)
        with open(os.path.join(self.out, f"prep.{DS}.summary.json")) as f:
            summ = json.load(f)
        self.assertTrue(summ["stop"])
        self.assertEqual(summ["skipped"], {"hard_short": 3})
        self.refused(self.o("run", "--dataset", DS, "--backbone", tp.BACKBONES[0], "--first", "3"), "停止检查")

    def test_corpus_count_checked(self):
        self.ids()
        with mock.patch.object(tp, "CORPUS_LINES", N_CORPUS + 1):
            self.refused(self.o("prep", "--datasets", DS, "--first", "2"), "不符")

    def test_prep_dry_run(self):
        self.ids()
        out = json.loads(self.ok(*self.o("prep", "--datasets", DS, "--dry-run")))
        self.assertEqual(out["n_questions"][DS], 300)
        self.assertEqual(self.retriever.queries, [])
        self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
