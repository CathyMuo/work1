# -*- coding: utf-8 -*-
"""scripts/n2_probe.py（指南第 12.2、12.4、12.5 节）的命令行：D0（diag）的分类、M 的门槛（含边界）与 T0 逐格对数；
D1（cover）用假的 BM25 / E5 检索器；D2（run）用假的读取器与假的 torch 跑完整流程，再由 stats 判定。还有门控、
不覆盖、--dry-run、上游不全与回传文件不含正文。"""
import contextlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, "..", "scripts", file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


n2 = _load("n2_probe_under_test", "n2_probe.py")
t0 = _load("k1_t0_for_n2_probe", "k1_t0.py")

from n2probe import dense as dn  # noqa: E402
from steprag import lm as steprag_lm, stepread as steprag_stepread  # noqa: E402
from steprag.prompts import ANSWER_PIECE, QUESTION_PIECE  # noqa: E402
from steprag.retrieval import Passage, build_pool  # noqa: E402
from steprag.text import draft_query, normalize_answer  # noqa: E402

DSS = ("2wikimultihopqa", "hotpotqa")
BBS = ("Llama-3.1-8B-Instruct", "Qwen3-8B")
N_DEV = 2300
PAGES = {
    "Moon Song": '"Moon Song"\nMoon Song is a 1949 film directed by Dee Wu.',
    "Dee Wu": '"Dee Wu"\nDee Wu was a director born in Rome.',
    "Sun Song": '"Sun Song"\nSun Song is a 1950 film.',
    "Rome": '"Rome"\nRome is a city.',
    "Zed Lane": '"Zed Lane"\nZed Lane was born in Paris.',
    "Kay Lo": '"Kay Lo"\nKay Lo was a producer.',
    "Ann": '"Ann"\nAnn was born in Rome.',
    "Bob": '"Bob"\nBob is a name.',
}
PID = {t: f"c{i}" for i, t in enumerate(PAGES)}
# 题型：问题、金标答案、金标支撑标题、BM25 问题前 3、0a 草稿、BM25 草稿查询结果、E5 问题前 3、D0 类别
TYPES = {
    "L2": ("Who directed the film Moon Song?", ["Dee Wu"], ["Moon Song", "Dee Wu"], ["Moon Song", "Dee Wu", "Rome"],
           "Bob directed it. So the answer is Bob.", ["Bob", "Ann"], ["Moon Song", "Dee Wu", "Sun Song"], "L2"),
    "OK": ("Which film came out first, Moon Song or Sun Song?", ["Moon Song"], ["Moon Song", "Sun Song"],
           ["Sun Song", "Moon Song", "Rome"], "So the answer is Moon Song.", [], ["Sun Song", "Moon Song", "Ann"],
           "correct"),
    "POOL": ("Who was the director of the film Moon Song?", ["Dee Wu"], ["Moon Song", "Dee Wu"],
             ["Moon Song", "Sun Song", "Rome"], "Moon Song was made by a director. So the answer is Bob.",
             ["Dee Wu", "Bob"], ["Moon Song", "Dee Wu", "Sun Song"], "L1_pool"),
    "KEYQ": ("Where was Zed Lane born?", ["Paris"], ["Zed Lane"], ["Ann", "Rome", "Sun Song"],
             "Zed Lane was born in Rome. So the answer is Rome.", ["Rome", "Ann"], ["Zed Lane", "Ann", "Rome"],
             "L1_key"),
    "KEYD": ("Who produced the film Sun Song?", ["Kay Lo"], ["Sun Song", "Kay Lo"], ["Sun Song", "Rome", "Ann"],
             "Kay Lo produced it. So the answer is Bob.", ["Bob", "Rome"], ["Sun Song", "Kay Lo", "Rome"], "L1_key"),
    "NOKEY": ("Who wrote the film Sun Song?", ["Dee Wu"], ["Sun Song", "Dee Wu"], ["Rome", "Ann", "Bob"],
              "So the answer is Bob.", [], ["Rome", "Ann", "Bob"], "L1_nokey"),
    "L0": ("Who painted the picture Lost Page?", ["Ann"], ["Lost Page"], ["Ann", "Rome", "Bob"],
           "So the answer is Bob.", [], ["Ann", "Rome", "Bob"], "L0"),
    "NOGOLD": ("Who sang the song Bob?", ["Ann"], [], ["Bob", "Ann", "Rome"], "So the answer is Bob.", [],
               ["Bob", "Ann", "Rome"], "no_gold"),
}
GENERIC = ["Bob", "Ann"]          # 其他查询（D2 的新草稿查询）的结果


def plan(extra_keyq):
    """probe300 的前若干题依次是各题型（KEYQ 另加 extra_keyq 题），其余是路由题。"""
    order = ["L2", "OK", "POOL", "KEYQ", "KEYD", "NOKEY", "L0", "NOGOLD"] + ["KEYQ"] * extra_keyq
    return {f"q{2000 + i}": t for i, t in enumerate(order)}


def passages(titles):
    return [Passage(pid=PID[t], text=PAGES[t]) for t in titles]


class FakeRetriever:
    """按地址区分 BM25 与 E5；按查询文字查表（问题与 0a 的草稿查询），其他查询给 GENERIC。"""
    calls = []

    def __init__(self, url, text_field="txt", title_field="title"):
        self.kind = "e5" if "e5" in url else "bm25"

    def search(self, query, k):
        FakeRetriever.calls.append((self.kind, query, k))
        for t in TYPES.values():
            if query == t[0]:
                return passages(t[6] if self.kind == "e5" else t[3])[:k]
            if query == draft_query(t[4]) and query:
                return passages(t[5])[:k] if self.kind == "bm25" else passages(["Bob"])[:k]
        return passages(GENERIC)[:k]


def make_0a(ty):
    q, golds, titles, bq, draft, bd = TYPES[ty][:6]
    r = FakeRetriever("bm25")
    p0 = r.search(q, 3)
    dq = draft_query(draft)
    hits = r.search(dq, 20) if dq else []
    pool = build_pool(p0, hits, 20)
    return {"routed": False, "draft": draft, "draft_query": dq, "p0_ids": [p.pid for p in p0],
            "pool_ids": [p.pid for p in pool], "pool_texts": [p.text for p in pool],
            "seconds": {"retrieval": 0.01, "draft": 1.25}}


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def write_data(data_dir, pl):
    for ds in DSS:
        os.makedirs(os.path.join(data_dir, ds), exist_ok=True)
        ids = [f"q{i}" for i in range(N_DEV)]
        with open(os.path.join(data_dir, ds, "questions.jsonl"), "w", encoding="utf-8") as f:
            for q in ids:
                if q in pl:
                    text, golds, titles = TYPES[pl[q]][:3]
                    ctx = [[t, [PAGES[t].split("\n", 1)[1]]] for t in titles if t in PAGES]
                else:
                    text, golds, titles, ctx = f"Is filler {q} old?", ["yes"], ["F"], []
                f.write(json.dumps({"id": q, "question": text, "golden_answers": golds,
                                    "metadata": {"supporting_facts": {"title": titles, "sent_id": [0] * len(titles)},
                                                 "context": ctx}}) + "\n")
        write_json(os.path.join(data_dir, "qids", f"{ds}_probe300.json"), ids[2000:])
        write_json(os.path.join(data_dir, "demos", f"{ds}.json"),
                   {"demo": "Question: Who is X?\nAnswer: X is Y. So the answer is Y."})
    return [f"q{i}" for i in range(2000, N_DEV)]


def write_0a_files(run_dir, qids, pl, drop=()):
    os.makedirs(run_dir, exist_ok=True)
    for ds in DSS:
        for bb in BBS:
            with open(os.path.join(run_dir, f"0a.{ds}.{bb}.jsonl"), "w", encoding="utf-8") as f:
                for q in qids:
                    if q in drop:
                        continue
                    rec = make_0a(pl[q]) if q in pl else {"routed": True, "draft": None, "draft_query": None,
                                                         "p0_ids": [], "pool_ids": [], "pool_texts": [],
                                                         "seconds": {}}
                    rec.update(dataset=ds, backbone=bb, model=bb, qid=q)
                    f.write(json.dumps(rec) + "\n")


def write_corpus(d):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "wiki.jsonl"), "w", encoding="utf-8") as f:
        for t, text in PAGES.items():
            f.write(json.dumps({"id": PID[t], "contents": text}) + "\n")
            f.write(json.dumps({"id": PID[t] + "b", "contents": text + " More."}) + "\n")
    return 2 * len(PAGES)


# ---------------------------------------------------------------- D2 的假读取器与假的 torch
def fake_reader(prompt):
    """读到至多 2 段且其中有含答案的段时答对；否则答 Bob。草稿带一句正文（草稿查询非空）。"""
    q = prompt.split(QUESTION_PIECE)[-1].split(ANSWER_PIECE)[0].strip()
    golds = next(t[1] for t in TYPES.values() if t[0] == q)
    docs = prompt.split("\nContext:\n", 1)[1].split(QUESTION_PIECE)[0]
    n_docs = len(re.findall(r"(?m)^\[\d+\] ", docs))
    ok = n_docs <= 2 and any(normalize_answer(g) in normalize_answer(docs) for g in golds)
    return f"I read {n_docs} passages. So the answer is {golds[0] if ok else 'Bob'}."


class FakeTok:
    def encode_pieces(self, pieces):
        return "".join(pieces)


class FakeSession:
    def __init__(self, model, score_chunk=8):
        pass

    def sync(self):
        pass


def fake_torch():
    m = types.ModuleType("torch")
    m.inference_mode = contextlib.nullcontext
    return m


class Base(unittest.TestCase):
    EXTRA = 27

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.data, self.bka_dir, self.out, self.corpus, self.t0_dir = (
            os.path.join(root, x) for x in ("data", "bka", "n2", "corpus", "k1t0"))
        self.plan = plan(self.EXTRA)
        self.qids = write_data(self.data, self.plan)
        write_0a_files(self.bka_dir, self.qids, self.plan)
        n_lines = write_corpus(self.corpus)
        self.model = os.path.join(root, "models", "Qwen3-8B")
        os.makedirs(self.model)
        with open(os.path.join(self.model, "config.json"), "w") as f:
            f.write("{}")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, {
            "STEPRAG_DATA_DIR": self.data, "STEPRAG_CORPUS_DIR": self.corpus, "STEPRAG_MODEL_DIR": self.model,
            "STEPRAG_INDEX_URL": "http://localhost:9200/wiki18", "STEPRAG_E5_URL": "http://localhost:9201/wiki18_e5"}))
        stack.enter_context(mock.patch.object(n2, "DATASETS", DSS))
        stack.enter_context(mock.patch.object(n2.cp, "CORPUS_LINES", n_lines))
        stack.enter_context(mock.patch.object(n2, "HttpBM25Retriever", FakeRetriever))
        self.meta = {"format": dn.FORMAT, "model": "e5-base-v2", "recipe": dict(dn.RECIPE), "n_rows": n_lines,
                     "verified": True}
        self.meta_patch = stack.enter_context(mock.patch.object(n2.dn, "fetch_meta", return_value=self.meta))
        FakeRetriever.calls = []

    def cli(self, *argv, mod=None):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            rc = (mod or n2).main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def diag(self, *extra):
        return self.cli("diag", "--in-dir", self.bka_dir, "--out-dir", self.out, "--t0-summary",
                        os.path.join(self.t0_dir, "t0.summary.json"), *extra)

    def run_t0(self):
        with mock.patch.object(t0, "DATASETS", DSS):
            rc, out, err = self.cli("--in-dir", self.bka_dir, "--out-dir", self.t0_dir, "--datasets", *DSS, mod=t0)
        self.assertEqual(rc, 0, err + out)

    def read_numeric(self, name):
        with open(os.path.join(self.out, name), encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]


class TestDiag(Base):
    def test_categories_threshold_and_t0(self):
        self.run_t0()
        rc, out, err = self.diag()
        self.assertEqual(rc, 0, err + out)
        s = json.loads(out)
        self.assertTrue(s["full_run"])
        self.assertEqual(s["merged"]["n"], 1200)
        cats = s["merged"]["categories"]
        self.assertEqual((cats["routed"], cats["L2"], cats["correct"], cats["L1_pool"], cats["L1_key"], cats["L1_nokey"],
                          cats["L0"], cats["no_gold"]), (1200 - 4 * 35, 4, 4, 4, 4 * 29, 4, 4, 4))
        self.assertAlmostEqual(s["verdict"]["M_pp"], 10.0)                    # (28 + 1 + 1) / 300：恰在门槛上
        self.assertEqual(s["verdict"]["D0"], "pass")
        self.assertEqual(s["t0_crosscheck"]["status"], "match")
        self.assertTrue(all(r["n_mismatch"] == 0 for r in s["t0_crosscheck"]["rows_only_report"]))
        self.assertTrue(all(s["implementation_checks"].values()))
        self.assertEqual(s["merged"]["keys"]["n_key_draft_only"], 4)
        self.assertEqual(s["corpus"]["n_gold_titles_found"], 5)                # Lost Page（与填充题的 F）不在语料里
        self.assertEqual(len(s["probe300_sha256"]["hotpotqa"]), 64)
        out.encode("ascii")
        rows = self.read_numeric("d0.hotpotqa.Qwen3-8B.numeric.jsonl")
        self.assertEqual(len(rows), 300)
        by_q = {r["qid"]: r for r in rows}
        for q, ty in self.plan.items():
            self.assertEqual(by_q[q]["category"], TYPES[ty][7], (q, ty))
        self.assertEqual(by_q["q2004"]["n_key_draft"], 1)
        for r in rows:
            for k, v in r.items():
                self.assertNotIsInstance(v, (list, dict))
                if isinstance(v, str):
                    self.assertLessEqual(len(v), 16, (k, v))                  # 只有题号与类别，不含正文
        self.assertEqual(self.diag()[0], 2)                                     # 不覆盖

    def test_threshold_just_below(self):
        pl = plan(26)
        write_data(self.data, pl)
        write_0a_files(self.bka_dir, self.qids, pl)
        rc, out, err = self.diag()
        self.assertEqual(rc, 0, err + out)
        s = json.loads(out)
        self.assertAlmostEqual(s["verdict"]["M_pp"], 100.0 * 29 / 300)
        self.assertEqual((s["verdict"]["D0"], s["t0_crosscheck"]["status"]), ("fail", "absent"))

    def test_t0_mismatch_stops(self):
        self.run_t0()
        p = os.path.join(self.t0_dir, "t0.summary.json")
        with open(p, encoding="utf-8") as f:
            s = json.load(f)
        s["cells"][0]["n_all_gold"] += 1
        with open(p, "w", encoding="utf-8") as f:
            json.dump(s, f)
        rc, out, err = self.diag()
        self.assertEqual(rc, 3, err + out)
        s = json.loads(out)
        self.assertEqual(s["verdict"]["D0"], "implementation_check_failed")
        self.assertEqual(s["t0_crosscheck"]["mismatches"][0]["field"], "n_all_gold")

    def test_corpus_count_and_inputs(self):
        with mock.patch.object(n2.cp, "CORPUS_LINES", 99):
            rc, out, _ = self.diag()
        self.assertEqual(rc, 3)
        self.assertFalse(json.loads(out)["implementation_checks"]["corpus_lines_ok"])
        os.remove(os.path.join(self.out, "d0.summary.json"))
        with mock.patch.dict(os.environ, {"STEPRAG_CORPUS_DIR": ""}):
            self.assertEqual(self.diag()[0], 2)
        write_0a_files(self.bka_dir, self.qids, self.plan, drop={"q2003"})
        self.assertEqual(self.diag()[0], 2)                                     # 0a 不全
        rc, out, _ = self.diag("--allow-incomplete", "--dry-run")
        self.assertEqual(rc, 0)
        s = json.loads(out)
        self.assertEqual((s["status"], len(s["incomplete"])), ("dry_run", 4))
        self.assertFalse(os.path.exists(os.path.join(self.out, "d0.summary.json")))
        rc, out, _ = self.diag("--allow-incomplete", "--first", "10")
        self.assertEqual((rc, json.loads(out)["verdict"]["D0"]), (0, "not_evaluated"))


class TestCoverAndD2(Base):
    def d0(self):
        rc, out, err = self.diag()
        self.assertEqual(rc, 0, err + out)
        self.assertEqual(json.loads(out)["verdict"]["D0"], "pass")

    def cover(self, *extra):
        return self.cli("cover", "--in-dir", self.bka_dir, "--out-dir", self.out, *extra)

    def test_cover(self):
        rc, out, _ = self.cover()
        self.assertEqual(rc, 2)                                                 # D0 未通过：不做 D1
        rc, out, _ = self.cover("--dry-run")
        self.assertEqual(rc, 0)
        self.assertIn("d0.summary.json", json.loads(out)["gate_d0"])
        self.d0()
        rc, out, err = self.cover()
        self.assertEqual(rc, 0, err + out)
        s = json.loads(out)
        n = 4 * 35
        self.assertEqual(s["merged"]["n_nonrouted"], n)
        cnt = s["merged"]["counts"]
        self.assertEqual((cnt["bm25_c_all"], cnt["e5_c_all"], cnt["bm25_replay_ok"]), (4 * 3, 4 * 32, n))
        self.assertAlmostEqual(s["delta_c_pp"], 100.0 * (4 * 32 - 4 * 3) / n)
        self.assertGreater(s["bootstrap"]["delta_c_pp"]["lo"], 0)
        self.assertEqual(s["verdict"]["D1"], "pass")
        self.assertTrue(all(s["implementation_checks"].values()))
        self.assertEqual(s["by_d0_category_only_report"]["L1_key"]["e5_gain"], 4 * 29)
        rows = self.read_numeric("d1.2wikimultihopqa.Llama-3.1-8B-Instruct.numeric.jsonl")
        r = next(x for x in rows if x["qid"] == "q2003")                          # KEYQ 型
        self.assertEqual((r["bm25_c_all"], r["e5_c_all"], r["e5_p0_all"], r["d0_category"]), (False, True, True,
                                                                                               "L1_key"))
        ids = self.read_numeric("d1.2wikimultihopqa.Llama-3.1-8B-Instruct.ids.jsonl")
        self.assertEqual(next(x for x in ids if x["qid"] == "q2003")["e5_p0"], [PID["Zed Lane"], PID["Ann"], PID["Rome"]])
        n_q = sum(1 for c in FakeRetriever.calls if c[2] == 100)
        self.assertEqual(n_q, 2 * 2 * len(set(self.plan)))                     # 问题检索两个骨干共用
        self.assertEqual(self.cover()[0], 2)                                    # 不覆盖

    def test_cover_replay_mismatch_stops(self):
        self.d0()
        recs = []
        p = os.path.join(self.bka_dir, "0a.hotpotqa.Qwen3-8B.jsonl")
        with open(p, encoding="utf-8") as f:
            recs = [json.loads(x) for x in f]
        for r in recs:
            if not r["routed"]:
                r["pool_ids"] = list(reversed(r["pool_ids"]))
        with open(p, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in recs))
        rc, out, err = self.cover()
        self.assertEqual(rc, 3, err + out)
        self.assertFalse(json.loads(out)["implementation_checks"]["bm25_replay_ok"])

    def test_services(self):
        self.d0()
        self.meta_patch.return_value = {"hits": {"hits": []}}                 # E5 地址指向了 BM25 接口
        self.assertEqual(self.cover("--dry-run")[0], 2)
        self.meta_patch.side_effect = OSError("refused")
        rc, out, _ = self.cover("--dry-run")
        self.assertEqual(rc, 0)
        self.assertIn("refused", json.loads(out)["services_note"])
        self.assertEqual(self.cover()[0], 2)
        with mock.patch.dict(os.environ, {"STEPRAG_E5_URL": ""}):
            self.assertEqual(self.cover()[0], 2)

    def run_d2(self, ds, bb, *extra):
        return self.cli("run", "--dataset", ds, "--backbone", bb, "--in-dir", self.bka_dir, "--out-dir", self.out,
                        *extra)

    def test_d2_run_and_stats(self):
        self.d0()
        self.assertEqual(self.run_d2("hotpotqa", "Qwen3-8B")[0], 2)               # D1 未通过：不做 D2
        rc, out, err = self.cover()
        self.assertEqual(rc, 0, err + out)
        rc, out, err = self.run_d2("hotpotqa", "Qwen3-8B", "--dry-run", "--shard", "2/3")
        self.assertEqual(rc, 0, err + out)
        s = json.loads(out)
        self.assertEqual((s["n_shard"], s["gate_d1"], s["e5_model"]), (100, "pass", "e5-base-v2"))
        with mock.patch.dict(os.environ, {"STEPRAG_MODEL_DIR": os.path.join(self.tmp.name, "models")}):
            self.assertEqual(self.run_d2("hotpotqa", "Qwen3-8B", "--dry-run")[0], 2)
        with mock.patch.dict(sys.modules, {"torch": fake_torch()}), \
                mock.patch.object(steprag_lm, "load_hf", lambda d: (object(), FakeTok())), \
                mock.patch.object(steprag_lm, "HFBranchSession", FakeSession), \
                mock.patch.object(steprag_stepread, "generate_plain",
                                  lambda sess, tok, prompt: types.SimpleNamespace(prediction=fake_reader(prompt))):
            for ds in DSS:
                for bb in BBS:
                    with mock.patch.dict(os.environ, {"STEPRAG_MODEL_DIR": os.path.join(self.tmp.name, "models", bb)}):
                        os.makedirs(os.path.join(self.tmp.name, "models", bb), exist_ok=True)
                        with open(os.path.join(self.tmp.name, "models", bb, "config.json"), "w") as f:
                            f.write("{}")
                        for k in (1, 2):
                            rc, out, err = self.run_d2(ds, bb, "--shard", f"{k}/2")
                            self.assertEqual(rc, 0, err + out)
                        self.assertEqual(self.run_d2(ds, bb, "--shard", "1/2")[0], 2)          # 不覆盖
                        rc, out, err = self.run_d2(ds, bb, "--shard", "1/2", "--resume")
                        self.assertEqual((rc, json.loads(out)["n_todo"]), (0, 0), err)
        with open(os.path.join(self.out, "d2.hotpotqa.Qwen3-8B.s1of2.jsonl"), encoding="utf-8") as f:
            recs = {r["qid"]: r for r in map(json.loads, f)}
        with open(os.path.join(self.out, "d2.hotpotqa.Qwen3-8B.s2of2.jsonl"), encoding="utf-8") as f:
            recs.update({x["qid"]: x for x in map(json.loads, f)})
        r = recs["q2003"]                                                        # KEYQ 型（第 2,004 题）
        self.assertEqual(r["retrievers"]["e5"]["gold_idx"], [0])
        self.assertTrue(r["retrievers"]["e5"]["full"])
        self.assertFalse(r["retrievers"]["bm25"]["full"])
        self.assertIsNone(r["retrievers"]["bm25"]["pred"]["pg"])
        self.assertIn("the answer is Paris", r["retrievers"]["e5"]["pred"]["pg"])
        self.assertEqual(r["retrievers"]["e5"]["pool_ids"][:3], [PID["Zed Lane"], PID["Ann"], PID["Rome"]])
        self.assertEqual(sorted(r["seconds"]), ["bm25", "e5", "oracle"])
        self.assertIn("the answer is Paris", r["oracle"]["pred"])
        self.assertTrue(recs["q2010"]["routed"] is False and recs["q2299"]["routed"] is True)
        self.assertEqual(recs["q2299"]["retrievers"], {})

        rc, out, err = self.cli("stats", "--out-dir", self.out, "--dry-run")
        self.assertEqual(rc, 0, err + out)
        self.assertEqual(json.loads(out)["n_nonrouted"], 4 * 35)
        rc, out, err = self.cli("stats", "--out-dir", self.out)
        self.assertEqual(rc, 0, err + out)
        s = json.loads(out)
        self.assertTrue(s["full_run"])
        self.assertEqual(s["B"], {"bm25": "iter1", "e5": "iter1"})                # 三个基线都答错：并列取 Iter1
        rows = [x for ds in DSS for bb in BBS for x in self.read_numeric(f"d2.{ds}.{bb}.numeric.jsonl")]
        nr = [x for x in rows if not x["routed"]]
        self.assertEqual(len(nr), 4 * 35)
        for r_ in ("bm25", "e5"):
            sel = 100.0 * sum(x[f"{r_}_pg_em"] - x[f"{r_}_iter1_em"] for x in nr if x[f"{r_}_full"]) / len(nr)
            self.assertAlmostEqual(s["merged"][r_]["sel_pp"], sel)
        self.assertAlmostEqual(s["merged"]["delta_sel_pp"], s["merged"]["e5"]["sel_pp"] - s["merged"]["bm25"]["sel_pp"])
        self.assertGreater(s["merged"]["e5"]["sel_pp"], 5.0)
        self.assertEqual(s["verdict"]["D2"], "pass", json.dumps(s["checks"]))
        self.assertEqual(s["verdict"]["H_N2"], "holds")
        self.assertEqual(s["only_report"]["draft_matches_0a"]["share"], 0.0)
        self.assertEqual(s["only_report"]["oracle_on_d0_L0"]["em"]["n"], 0)       # Lost Page：没有金标段落
        out.encode("ascii")
        for x in rows:
            for k, v in x.items():
                self.assertNotIsInstance(v, (list, dict))
                if isinstance(v, str):
                    self.assertLessEqual(len(v), 16, (k, v))
        self.assertEqual(self.cli("stats", "--out-dir", self.out)[0], 2)            # 不覆盖


if __name__ == "__main__":
    unittest.main()
