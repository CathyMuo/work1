# -*- coding: utf-8 -*-
"""指南第 15 节（J1b，W1-1217-05）的流程单测：scripts/k2_probe.py 的 check / run / sck / stats / fmt / fmtstats 与
scripts/k2_t0_sens.py（15.1）。合成的 J1a prep 与 run（J1a 的 numeric 与 j1.summary.json 由 tax_probe.py stats 生成），
按提示写定的假模型（计划、逐页抽取、拼接抽取、读取器）与参考会话；不需要 torch，不联网。

覆盖：check 的各项核对与 J1a 哈希的记录；run 的前置条件（check 的哈希、示例登记、sc 的 k、已有结果）、--dry-run 不加载
模型、计划无效时不抽取不读、续跑与停止文件、写了一半的行；完整运行的四种判定（k2_pass、k2_not_isolation、
k2_join_not_needed、k2_fail）与实现检查；部分运行为 not_evaluated；J1a 文件变动、记录被改、示例改了不登记都判
implementation_check_failed；回传文件不含文字；sck 的五个数与 k；格式试跑与本轮结论；格式试跑题集的合格分类与交叉计数
（fmtsets，W1-1217-06）；15.1 的 Q47 与 S_a、S_b。"""
import contextlib
import importlib.util
import io
import json
import os
import random
import re
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

from fakes import WordTok
from k1probe import k2
from k1probe.batchgen import SamplingReferenceSession

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, ".."))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


k2p = _load("k2_probe_under_test", "k2_probe.py")
sens = _load("k2_t0_sens_under_test", "k2_t0_sens.py")
tp = k2p.tp
DATASETS, BACKBONES = k2p.DATASETS, k2p.BACKBONES
TAGS = {"2wikimultihopqa": "W", "hotpotqa": "H", "musique": "M"}
N_Q = 4
READER_DEMO = "Question: What is it?\nAnswer: It is it. So the answer is it."
FAKE_TORCH = types.SimpleNamespace(inference_mode=contextlib.nullcontext,
                                   cuda=types.SimpleNamespace(is_available=lambda: False))
TEXT_WORDS = ("Film", "Director", "Father", "Nobody", "Other", "Place", "Thing", "Stone", "released")


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def write_lines(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


# ================================================================ 合成数据
def make_questions(ds, n=N_Q, tag=None):
    """每个数据集：链式题、比较题、链式题、计划写不出的题（按顺序循环）。"""
    t = tag or TAGS[ds]
    out = []
    for i in range(n):
        kind = ("chain", "cmp", "chain", "bad")[i % 4]
        if kind == "chain":
            f, d, p = f"Film {t}{i}", f"Director {t}{i}", f"Father {t}{i}"
            q, ans = f"Who is the father of the director of film {f}?", p
            gold = [(f, f"{f} is a film directed by {d}."), (d, f"{d} is the son of {p}.")]
        elif kind == "cmp":
            a, b = f"Film {t}{i}a", f"Film {t}{i}b"
            q, ans = f"Which film came out first, {a} or {b}?", b
            gold = [(a, f"{a} was released in 1990."), (b, f"{b} was released in 1985.")]
        else:
            q, ans = f"Tell me about the thing {t}{i}?", f"Stone {t}{i}"
            gold = [(f"Thing {t}{i}", f"Thing {t}{i} is a stone."), (f"Stone {t}{i}", f"Stone {t}{i} is grey.")]
        negs = [(f"Other {t}{i} {j}", f"Other {t}{i} {j} is a film directed by Someone {t}{i} {j}.") if j % 2 == 0
                else (f"Place {t}{i} {j}", f"Place {t}{i} {j} is a village.") for j in range(17)]
        out.append({"qid": f"q{t}{i}", "question": q, "answer": ans, "gold": gold, "negs": negs})
    return out


def gtext(t, x):
    return f'"{t}"\n{x}'


def prep_record(ds, item, seed):
    gold = [gtext(*g) for g in item["gold"]]
    negs = [gtext(*g) for g in item["negs"]]
    n = len(gold) + len(negs)
    slots = sorted(random.Random(seed).sample(range(n), len(gold)))
    c2, flags, gi, hi = [], [], 0, 0
    for pos in range(n):
        if pos in slots:
            c2.append(gold[gi])
            flags.append(True)
            gi += 1
        else:
            c2.append(negs[hi])
            flags.append(False)
            hi += 1
    return {"dataset": ds, "qid": item["qid"], "question": item["question"], "golden_answers": [item["answer"]],
            "n_gold": len(gold), "c1": gold, "c2": c2, "c3": list(c2), "c4": gold + negs, "c2_gold": flags,
            "ranks": list(range(1, n + 1)), "rbm25_order": list(range(n)), "hard_ids": [], "rand_lines": [],
            "overflow": False, "k1": [], "rs": [], "n_anchors": 0, "anchor_masks": [0] * n, "n_candidates": 0,
            "iso_w": [1.0 / (60 + r) for r in range(1, n + 1)], "sc_seeds": []}


def right(a):
    return f"{a} is it. So the answer is {a}."


WRONG = "Nobody is it. So the answer is Nobody."


def j1a_run(p, bb):
    rows = [{"arm": a, "j": 0, "text": right(p["golden_answers"][0]) if a == "c1" else WRONG, "stop": "eos",
             "finalized": False, "n_tokens": 9, "n_prompt": 100} for a in tp.SINGLE_ARMS]
    return {"dataset": p["dataset"], "backbone": bb, "model": bb, "qid": p["qid"], "rows": rows,
            "n_prompt_tokens": 500, "seconds": 1.0, "gpu_peak_gib": None}


# ================================================================ 假模型：按提示写定的输出
class K2LM:
    """读完整的上下文，按最后一个触发串判断提示的种类，写出该种提示的固定输出（之后 EOS）：
      计划   "Who is the father of the director of film X?" 写两步链；"Which film came out first, A or B?" 写比较；其余写不成计划
      抽取   按段内的三种句式写 "主语 | 关系 | 值"（只写 R 里的关系），没有就写 NONE；拼接抽取在 cat_mode = "none" 时只写 NONE
      读取   reader_right 里的臂（free、iso、sc）答对，其余答 Nobody（不在上下文里，是无效票）"""

    TRIG = {"plan": "\nPlan:\n", "rows": "\nRows:\n", "answer": "\nAnswer:"}
    PAT = ((re.compile(r"^(.+?) is a film directed by (.+?)\.$"), "director"),
           (re.compile(r"^(.+?) is the son of (.+?)\.$"), "father"),
           (re.compile(r"^(.+?) was released in (.+?)\.$"), "release date"))

    def __init__(self, tok, golds, cat_mode="none", reader_right=()):
        self.tok, self.golds, self.cat_mode, self.reader_right = tok, golds, cat_mode, set(reader_right)
        self.trig = {k: tok.encode(v) for k, v in self.TRIG.items()}
        self.cache = {}

    @staticmethod
    def _last(ctx, pat):
        n = len(pat)
        for i in range(len(ctx) - n, -1, -1):
            if ctx[i] == pat[0] and tuple(ctx[i:i + n]) == tuple(pat):
                return i + n
        return -1

    def facts(self, passage, rels):
        body = passage.split("\n", 1)[1].strip() if "\n" in passage else passage
        out = []
        for rx, rel in self.PAT:
            m = rx.match(body)
            if m and rel in rels:
                out.append(f"{m.group(1)} | {rel} | {m.group(2)}")
        return out

    def intended(self, kind, prompt):
        if kind == "plan":
            q = prompt[prompt.rfind("Question:") + len("Question:"):prompt.rfind("\nPlan:\n")].strip()
            m = re.match(r"Who is the father of the director of film (.+)\?$", q)
            if m:
                return f"#1 = {m.group(1)} | director\n#2 = #1 | father\nReturn: #2\n\n"
            m = re.match(r"Which film came out first, (.+) or (.+)\?$", q)
            if m:
                return f"#1 = {m.group(1)} | release date\n#2 = {m.group(2)} | release date\nReturn: earlier #1 #2\n\n"
            return "I am not sure.\n\n"
        if kind == "rows":
            rels = prompt[prompt.rfind("Relations: ") + len("Relations: "):prompt.rfind("\nRows:\n")].split("; ")
            i_ext, i_cat = prompt.rfind("Passage:\n"), prompt.rfind("Passages:\n")
            if i_ext > i_cat:
                got = self.facts(prompt[i_ext + len("Passage:\n"):prompt.rfind("\nRelations: ")], rels)
                return ("\n".join(got) if got else "NONE") + "\n\n"
            if self.cat_mode == "none":
                return "NONE\n\n"
            docs = prompt[i_cat + len("Passages:\n"):prompt.rfind("Relations: ")]
            got = []
            for m in re.finditer(r"\[(\d+)\] (.*?)(?=\n\[\d+\] |\n$)", docs, flags=re.S):
                got += [f"[{m.group(1)}] {r}" for r in self.facts(m.group(2), rels)]
            return ("\n".join(got) if got else "NONE") + "\n\n"
        q = prompt[prompt.rfind("\nQuestion:") + len("\nQuestion:"):prompt.rfind("\nAnswer:")].strip()
        docs = prompt[prompt.rfind("\nContext:\n"):prompt.rfind("Answer in the same format")]
        n_docs = len(re.findall(r"\n\[\d+\] ", docs))
        arm = "free" if " | " in docs else ("iso" if n_docs == 1 else "sc")
        ans = self.golds.get(q, "Nobody") if arm in self.reader_right else "Nobody"
        return f" {ans} is it. So the answer is {ans}.\n"

    def __call__(self, ctx):
        ctx = list(ctx)
        ends = {k: self._last(ctx, v) for k, v in self.trig.items()}
        kind = max(ends, key=lambda k: ends[k])
        start = ends[kind]
        key = tuple(ctx[:start])
        if key not in self.cache:
            self.cache[key] = self.tok.encode(self.intended(kind, self.tok.decode(ctx[:start])))
        out = self.cache[key]
        pos = len(ctx) - start
        lp = [-1e9] * len(self.tok.vocab)
        lp[out[pos] if pos < len(out) else 0] = 0.0
        return lp


# ================================================================ 夹具
class Base(unittest.TestCase):
    cat_mode, reader_right = "none", ()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.data, self.j1a, self.out = (os.path.join(root, x) for x in ("data", "j1a", "j1b"))
        self.model_dir = os.path.join(root, "models", "Fake-8B")
        write_json(os.path.join(self.model_dir, "config.json"), {})
        for ds in DATASETS:
            write_json(os.path.join(self.data, "demos", f"{ds}.json"), {"demo": READER_DEMO})
        self.golds, self.preps = {}, {}
        for k, ds in enumerate(DATASETS):
            recs = [prep_record(ds, it, 100 * k + i) for i, it in enumerate(make_questions(ds))]
            for it in make_questions(ds):
                self.golds[it["question"]] = it["answer"]
            write_lines(os.path.join(self.j1a, f"prep.{ds}.jsonl"), recs)
            write_json(os.path.join(self.j1a, f"prep.{ds}.summary.json"),
                       {"arm_set": "h1", "setting": "C1", "stop": False, "first": None, "n_ok": len(recs)})
            for bb in BACKBONES:
                write_lines(os.path.join(self.j1a, f"run.{ds}.{bb}.jsonl"), [j1a_run(p, bb) for p in recs])
            self.preps[ds] = recs
        self.tok = WordTok()
        self.lm = K2LM(self.tok, self.golds, self.cat_mode, self.reader_right)
        self.n_load = 0
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(sys.modules, {"torch": FAKE_TORCH}))
        stack.enter_context(mock.patch.dict(os.environ, {"STEPRAG_DATA_DIR": self.data,
                                                         "STEPRAG_MODEL_DIR": self.model_dir}))
        stack.enter_context(mock.patch.object(k2p, "load_hf", self.load_hf))
        stack.enter_context(mock.patch.object(k2p, "SamplingHFSession", lambda model: SamplingReferenceSession(self.lm)))
        stack.enter_context(mock.patch.object(k2p, "N_PAIRS_FULL", N_Q * len(DATASETS) * len(BACKBONES)))
        rc, out, err = self._call(tp.main, ["stats", "--out-dir", self.j1a])      # J1a 的 numeric 与 j1.summary.json
        self.assertEqual(rc, 0, err + out)

    def load_hf(self, model_dir):
        self.n_load += 1
        return object(), self.tok

    @staticmethod
    def _call(fn, argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            try:
                rc = fn(list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def cli(self, *argv):
        return self._call(k2p.main, argv)

    def ok(self, *argv):
        rc, out, err = self.cli(*argv)
        self.assertEqual(rc, 0, err + out)
        return json.loads(out)

    def refused(self, argv, text, code=2):
        n0 = self.n_load
        rc, out, err = self.cli(*argv)
        self.assertEqual(rc, code, err + out)
        self.assertIn(text, err + out)
        self.assertEqual(self.n_load, n0)
        return out

    def j(self, stage, *argv, out=None):
        return [stage, "--prep-dir", self.j1a, "--j1a-run-dir", self.j1a, "--out-dir", out or self.out] + list(argv)

    def r(self, ds, bb, *argv, out=None):
        return ["run", "--dataset", ds, "--backbone", bb, "--prep-dir", self.j1a, "--out-dir", out or self.out,
                "--block", "3", "--row-chunk", "7", "--long-chunk", "3"] + list(argv)

    def full_run(self, out=None, k="5"):
        self.ok(*self.j("check", out=out))
        for ds in DATASETS:
            for bb in BACKBONES:
                self.ok(*self.r(ds, bb, "--sc-k", k, out=out))
        return self.ok(*self.j("stats", out=out))


# ================================================================ check、run 的前置条件
class TestCheckAndGuards(Base):
    def test_check(self):
        s = self.ok(*self.j("check", "--dry-run"))
        self.assertEqual(s["status"], "ok")
        self.assertTrue(all(s["checks"].values()), s["checks"])
        self.assertFalse(os.path.exists(os.path.join(self.out, k2p.J1A_SHA_FILE)))
        self.assertEqual((s["n_pairs"], s["j1a_counts"].get("missing", 0)), (24, 0))
        d = s["per_dataset"]["hotpotqa"]
        self.assertEqual((d["n_questions"], d["n_passages"]["min"], d["n_passages"]["max"]), (4, 19, 19))
        self.assertEqual(d["rows_per_question_upper_bound"]["max"], 1 + 19 + 1 + 1 + 5 + 19)
        self.assertEqual(s["j1a_recomputed_acc"]["em"]["c1"], 100.0)
        self.ok(*self.j("check"))
        with open(os.path.join(self.out, k2p.J1A_SHA_FILE), encoding="utf-8") as f:
            sha = json.load(f)
        self.assertIn("run/j1.summary.json", sha["files"])
        self.assertEqual(len([k for k in sha["files"] if k.startswith("run/run.")]), 6)
        self.refused(self.j("check"), "已存在")

    def test_check_fails_when_j1a_numeric_differs(self):
        p = os.path.join(self.j1a, "j1.hotpotqa.Qwen3-8B.numeric.jsonl")
        rows = load_lines(p)
        rows[0]["c1"]["em"] = 0
        write_lines(p, rows)
        rc, out, _ = self.cli(*self.j("check"))
        self.assertEqual(rc, 3)
        self.assertFalse(json.loads(out)["checks"]["j1a_numeric_match"])
        self.assertFalse(os.path.exists(os.path.join(self.out, k2p.J1A_SHA_FILE)))

    def test_run_guards(self):
        ds, bb = DATASETS[0], BACKBONES[0]
        self.refused(self.r(ds, bb, "--sc-k", "5"), "先运行 check")
        self.ok(*self.j("check"))
        dry = self.ok(*self.r(ds, bb, "--sc-k", "5", "--dry-run"))
        self.assertEqual((dry["status"], dry["n_todo"]["k2plan"], dry["n_todo"]["sc"]), ("dry_run", 4, 4))
        self.assertEqual(dry["rows_upper_bound_total"], 4 * (2 * 19 + 3 + 5))
        self.assertEqual(self.n_load, 0)
        self.refused(self.r(ds, bb, "--sc-k", "4"), "整数")
        self.refused(self.r(ds, bb), "--sc-k")
        kfile = os.path.join(self.tmp.name, "sc_k.json")
        write_json(kfile, {"k": 7, "stop": True})
        self.refused(self.r(ds, bb, "--sc-k-file", kfile), "停止")
        self.refused(self.r(ds, bb, "--sc-k", "5", "--sc-k-file", kfile), "只给一个")
        demo = os.path.join(self.tmp.name, "demos")
        shutil.copytree(os.path.join(ROOT, "demos"), demo)
        with open(os.path.join(demo, k2.PLAN_FILE), "a") as f:
            f.write("\n")
        self.refused(self.r(ds, bb, "--sc-k", "5", "--k2-demo-dir", demo), "登记")
        self.ok(*self.r(ds, bb, "--sc-k", "5", "--shard", "1/2"))
        self.refused(self.r(ds, bb, "--sc-k", "5", "--shard", "1/2"), "已存在")
        again = self.ok(*self.r(ds, bb, "--sc-k", "5", "--shard", "1/2", "--resume"))
        self.assertEqual(sum(again["n_done_this_run"].values()), 0)


# ================================================================ 完整运行与判定
class TestFullPass(Base):
    def test_pass_and_records(self):
        s = self.full_run()
        self.assertEqual(s["verdict"]["verdict"], "k2_pass", s["verdict"])
        self.assertFalse(s["verdict"]["narrow"])
        self.assertTrue(all(s["implementation_checks"].values()), s["implementation_checks"])
        self.assertTrue(s["full_run"])
        em = s["merged"]["em"]
        self.assertEqual((em["tau"], em["acc_k2"], em["acc_k2cat"], em["acc_sc"], em["acc_iso"], em["acc_k2free"]),
                         (100.0, 75.0, 0.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(s["coverage_k2"], 0.75)
        self.assertGreaterEqual(s["bootstrap_em"]["rho_k2"]["lo"], 0.30)
        rep = s["report_only"]
        self.assertEqual((rep["plan_valid_rate"], rep["k2"]["outcomes"]), (0.75, {"answer": 18, "plan_invalid": 6}))
        self.assertEqual(rep["k2cat"]["outcomes"], {"no_row": 18, "plan_invalid": 6})
        self.assertEqual((rep["nonnone_rate_gold"], rep["kept_rate_gold"]), (1.0, 1.0))
        self.assertEqual(rep["covered_paired_em"], {"n": 18, "k2": 1.0, "c2": 0.0})
        ext = load_lines(os.path.join(self.out, "k2ext.musique.Qwen3-8B.jsonl"))
        bad = [x for x in ext if x["skipped"]]
        self.assertEqual((len(bad), bad[0]["rows"], bad[0]["k2"]["outcome"]), (1, [], "plan_invalid"))
        self.assertTrue(all([r["j"] for r in x["rows"]] == list(range(19)) for x in ext if not x["skipped"]))
        free = load_lines(os.path.join(self.out, "k2free.musique.Qwen3-8B.jsonl"))
        self.assertEqual(sorted(x["read"] for x in free), [False, True, True, True])
        sc = load_lines(os.path.join(self.out, "sc.musique.Qwen3-8B.jsonl"))
        self.assertTrue(all(len(x["rows"]) == 5 and x["k"] == 5 for x in sc))
        for ds in DATASETS:
            for bb in BACKBONES:
                with open(os.path.join(self.out, f"j1b.{ds}.{bb}.numeric.jsonl"), encoding="ascii") as f:
                    text = f.read()
                self.assertEqual(len(text.splitlines()), N_Q)
                for w in TEXT_WORDS:
                    self.assertNotIn(w, text)
        self.refused(self.j("stats"), "不覆盖")

    def test_tampering_detected(self):
        self.full_run()
        p = os.path.join(self.out, "k2ext.hotpotqa.Qwen3-8B.jsonl")
        keep = load_lines(p)
        rows = [dict(x) for x in keep]
        rows[0]["k2"] = {"outcome": "answer", "answer": "Somebody"}
        write_lines(p, rows)
        s = self.ok(*self.j("stats", "--dry-run"))
        self.assertEqual(s["verdict"]["verdict"], "implementation_check_failed")
        self.assertEqual(s["verdict"]["failed"], ["reverify_ok"])
        write_lines(p, keep)
        sp = os.path.join(self.j1a, "prep.musique.summary.json")
        with open(sp, "a") as f:
            f.write("\n")
        s = self.ok(*self.j("stats", "--dry-run"))
        self.assertEqual(s["verdict"]["failed"], ["j1a_hash_unchanged"])


class TestNotIsolation(Base):
    cat_mode = "same"

    def test_verdict(self):
        s = self.full_run()
        self.assertEqual(s["verdict"]["verdict"], "k2_not_isolation", s["verdict"])
        self.assertEqual(s["merged"]["em"]["acc_k2cat"], 75.0)


class TestJoinNotNeeded(Base):
    reader_right = ("free",)

    def test_verdict(self):
        s = self.full_run()
        self.assertEqual(s["verdict"]["verdict"], "k2_join_not_needed", s["verdict"])


class TestFailOnCompute(Base):
    reader_right = ("sc",)

    def test_verdict(self):
        s = self.full_run()
        self.assertEqual(s["verdict"]["verdict"], "k2_fail", s["verdict"])
        self.assertEqual(s["merged"]["em"]["acc_sc"], 100.0)


# ================================================================ 冒烟（--first）、sck、续跑与停止文件
class TestSmokeAndResume(Base):
    def test_smoke_sck_then_formal_k(self):
        smoke = os.path.join(self.tmp.name, "j1b_smoke")
        self.ok(*self.j("check", "--first", "2", out=smoke))
        for ds in DATASETS:
            for bb in BACKBONES:
                for sh in ("1/2", "2/2"):
                    self.ok(*self.r(ds, bb, "--sc-k", "5", "--first", "2", "--shard", sh, out=smoke))
        s = self.ok(*self.j("stats", "--first", "2", out=smoke))
        self.assertEqual(s["verdict"]["verdict"], "not_evaluated")
        self.assertTrue(all(s["implementation_checks"].values()), s["implementation_checks"])
        self.assertEqual(s["report_only"]["n_pairs"], 12)
        k = self.ok("sck", "--out-dir", smoke)
        self.assertEqual(k["n_pairs"], 12)
        self.assertEqual(k["k"], max(k["k_by_time"], k["k_by_tokens"], 5))
        self.assertTrue(5 <= k["k"] <= 20)
        self.assertFalse(k["stop"])
        self.refused(["sck", "--out-dir", smoke], "不覆盖")
        kfile = os.path.join(smoke, k2p.SC_K_FILE)
        self.ok(*self.j("check"))
        self.ok(*self.r(DATASETS[0], BACKBONES[0], "--sc-k-file", kfile))
        sc = load_lines(os.path.join(self.out, f"sc.{DATASETS[0]}.{BACKBONES[0]}.jsonl"))
        self.assertTrue(all(x["k"] == k["k"] and len(x["rows"]) == k["k"] for x in sc))

    def test_sck_no_time_stop(self):
        # 不设墙钟或 GPU 小时上限：即使外推值再大，sck 也只报告，不停
        smoke = os.path.join(self.tmp.name, "j1b_smoke")
        self.ok(*self.j("check", "--first", "1", out=smoke))
        for ds in DATASETS:
            for bb in BACKBONES:
                self.ok(*self.r(ds, bb, "--sc-k", "5", "--first", "1", out=smoke))
        rc, out, _ = self.cli("sck", "--out-dir", smoke)
        self.assertEqual((rc, json.loads(out)["stop"]), (0, False))

    def test_stop_file_and_partial_line_resume(self):
        ds, bb = DATASETS[1], BACKBONES[1]
        self.ok(*self.j("check"))
        stop = os.path.join(self.tmp.name, "STOP")
        open(stop, "w").close()
        s = self.ok(*self.r(ds, bb, "--sc-k", "5", "--stop-file", stop))
        self.assertEqual((s["status"], sum(s["n_done_this_run"].values())), ("stopped", 0))
        os.remove(stop)
        self.ok(*self.r(ds, bb, "--sc-k", "5", "--resume"))
        p = os.path.join(self.out, f"iso.{ds}.{bb}.jsonl")
        with open(p, encoding="utf-8") as f:
            lines = f.read().splitlines()
        with open(p, "w", encoding="utf-8") as f:
            f.write(lines[0] + "\n" + lines[1][: len(lines[1]) // 2])         # 中断时写了一半的行
        s = self.ok(*self.r(ds, bb, "--sc-k", "5", "--resume"))
        self.assertEqual(s["n_done_this_run"], {"iso": 3})
        recs, bad = k2p.bka.read_records([p])
        self.assertEqual((len(recs), bad), (4, 1))


# ================================================================ 格式试跑（15.4 (c)）
class TestFormatTrial(Base):
    def setUp(self):
        super().setUp()
        for ds in ("2wikimultihopqa", "musique"):
            items = make_questions(ds, n=8, tag=TAGS[ds] + "T")
            rows = []
            for it in items:
                ps = it["gold"] + it["negs"][:8]
                if ds == "musique":
                    md = {"question_decomposition": [{"support_paragraph": {"title": t, "paragraph_text": x,
                                                                            "is_supporting": True}} for t, x in it["gold"]]}
                else:
                    md = {"context": {"title": [t for t, _ in ps], "sentences": [[x] for _, x in ps]},
                          "supporting_facts": {"title": [t for t, _ in it["gold"]], "sent_id": [0, 0]}}
                rows.append({"id": it["qid"], "question": it["question"], "golden_answers": [it["answer"]],
                             "metadata": md})
            write_lines(os.path.join(self.data, ds, "train.jsonl"), rows)
            write_json(os.path.join(self.data, "qids", f"{ds}_k1tune100.json"), [it["qid"] for it in items])

    def test_rounds(self):
        fmt = os.path.join(self.tmp.name, "fmt")
        for ds in ("2wikimultihopqa", "musique"):
            for bb in BACKBONES:
                for sh in ("1/2", "2/2"):
                    self.ok("fmt", "--dataset", ds, "--backbone", bb, "--round", "1", "--first", "8", "--shard", sh,
                            "--out-dir", fmt, "--block", "3")
        it = load_lines(os.path.join(fmt, "fmt.r1.k2ext.musique.Qwen3-8B.s1of2.jsonl"))
        self.assertTrue(all(len(x["rows"]) in (0, k2p.FMT_MUSIQUE_PASSAGES) for x in it))
        s = self.ok("fmtstats", "--round", "1", "--datasets", "2wikimultihopqa", "musique", "--out-dir", fmt)
        r = s["per_backbone"]["Qwen3-8B"]["rates"]
        self.assertEqual((r["plan_valid_rate"], r["extract_format_rate"]), (0.75, 1.0))
        self.assertEqual(s["decision"]["decision"], "revise")                  # 计划有效率 0.75 < 0.80
        self.assertEqual(s["per_backbone"]["Qwen3-8B"]["counts"]["plan_reasons"], {"ok": 12, "bad_line": 4})
        for ds in ("2wikimultihopqa", "musique"):
            for bb in BACKBONES:
                self.ok("fmt", "--dataset", ds, "--backbone", bb, "--round", "2", "--first", "8", "--out-dir", fmt)
        s2 = self.ok("fmtstats", "--round", "2", "--datasets", "2wikimultihopqa", "musique", "--out-dir", fmt)
        self.assertEqual(s2["decision"]["decision"], "freeze_round2")
        with mock.patch.object(k2p, "FMT_STOP_PLAN", 0.9):
            s3 = self.ok("fmtstats", "--round", "2", "--datasets", "2wikimultihopqa", "musique", "--out-dir", fmt,
                         "--dry-run")
        self.assertEqual(s3["decision"]["decision"], "stop")

    def test_musique_passages(self):
        ns = types.SimpleNamespace(ids_dir=None, first=8, id_field="id", question_field="question")
        items, meta = k2p.fmt_items(ns, "musique")
        self.assertEqual(meta["n_items"], 8)
        for x in items:
            titles = [k2p.ch.title_of(p) for p in x["c2"]]
            self.assertEqual(len(titles), k2p.FMT_MUSIQUE_PASSAGES)
            self.assertEqual(len(set(titles)), len(titles))

    def test_fmtsets(self):
        """15.4 (e)（W1-1217-06）：格式试跑的题按第 11.2 节合格条件分类（“Tell me about …?” 没有疑问词，冻结路由判为
        布尔题，即 routed），并与已有轮次的计划无效原因交叉计数；只读、不写文件，输出不含题号与文字。"""
        fmt = os.path.join(self.tmp.name, "fmt")
        argv = ("fmtsets", "--datasets", "2wikimultihopqa", "musique", "--first", "8", "--out-dir", fmt)
        s0 = self.ok(*argv)
        for ds in ("2wikimultihopqa", "musique"):
            self.assertEqual((s0["datasets"][ds]["n"], s0["datasets"][ds]["eligibility"]), (8, {"ok": 6, "routed": 2}))
            self.assertEqual(s0["datasets"][ds]["rounds"], {})
        self.assertFalse(os.path.exists(fmt))                                   # 不写文件
        self.ok("fmt", "--dataset", "musique", "--backbone", "Qwen3-8B", "--round", "1", "--first", "6", "--out-dir", fmt)
        files = sorted(os.listdir(fmt))
        rc, out, err = self.cli(*argv)
        self.assertEqual(rc, 0, err + out)
        s1 = json.loads(out)
        self.assertEqual(s1["datasets"]["musique"]["rounds"],
                         {"1": {"Qwen3-8B": {"ok": {"ok": 5, "absent": 1}, "routed": {"bad_line": 1, "absent": 1}}}})
        self.assertEqual(s1["datasets"]["2wikimultihopqa"]["rounds"], {})
        self.assertEqual(sorted(os.listdir(fmt)), files)                       # 只读
        for w in ("Tell me", "qMT", "qWT", "Film", "Stone"):                     # 不含题号与文字
            self.assertNotIn(w, out)


# ================================================================ 15.1：k2_t0_sens.py
N_DEV, N_TRAIN = 2300, 50
MISSING = {2003, 2010, 2020}          # 金标标题按原来源不在库里
EMPTY_ONLY = 2030                     # 金标标题只出现在正文为空的段里（只有 T0 的规范化算找到）
VIA_TRAIN = 2040                      # 本题 context 缺，但 train 里有


class TestT0Sensitivity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.data, self.t0 = os.path.join(root, "data"), os.path.join(root, "k1t0")
        dev = []
        for i in range(N_DEV):
            g = [f"Gold {i} a", f"Gold {i} b"]
            ctx = [(g[0], f"Gold {i} a is here."), (g[1], f"Gold {i} b is there."), (f"Dis {i}", "Nothing.")]
            if i in MISSING or i == VIA_TRAIN:
                ctx = ctx[:1] + ctx[2:]
            if i == EMPTY_ONLY:
                ctx[1] = (g[1], "")
            dev.append({"id": f"q{i}", "question": f"What is {i}?", "golden_answers": ["x"],
                        "metadata": {"supporting_facts": {"title": g, "sent_id": [0, 0]},
                                     "context": {"title": [t for t, _ in ctx], "sentences": [[x] for _, x in ctx]}}})
        train = [{"id": f"t{i}", "question": "x?", "golden_answers": ["x"],
                  "metadata": {"context": {"title": [f"Train {i}", f"Gold {VIA_TRAIN} b"] if i == 0 else [f"Train {i}"],
                                           "sentences": [["A."], ["B."]] if i == 0 else [["A."]]}}} for i in range(N_TRAIN)]
        self.dev_path, self.train_path = os.path.join(self.data, "hotpotqa", "questions.jsonl"), os.path.join(self.data, "hotpotqa", "train.jsonl")
        write_lines(self.dev_path, dev)
        write_lines(self.train_path, train)
        write_json(os.path.join(self.data, "qids", "hotpotqa_probe300.json"), [f"q{i}" for i in range(2000, 2300)])
        self.q47 = {f"q{i}" for i in MISSING | {EMPTY_ONLY}}
        cells, merged_nr, merged_ej = [], 0, 0
        rng = random.Random(3)
        self.expect = {}
        for ds in DATASETS:
            for bb in BACKBONES:
                qids = [f"q{i}" for i in range(2000, 2300)] if ds == "hotpotqa" else [f"{ds[:2]}{i}" for i in range(300)]
                rows = []
                for q in qids:
                    routed = rng.random() < 0.1 and q not in self.q47
                    ej = (not routed) and (q in self.q47 or rng.random() < 0.3)
                    rows.append({"qid": q, "routed": routed, "exact_joinable": ej})
                write_lines(os.path.join(self.t0, f"t0.{ds}.{bb}.numeric.jsonl"), rows)
                nr = sum(1 for r in rows if not r["routed"])
                ej = sum(1 for r in rows if r["exact_joinable"])
                cells.append({"dataset": ds, "backbone": bb, "n_nonrouted": nr, "n_exact_joinable": ej})
                merged_nr += nr
                merged_ej += ej
        write_json(os.path.join(self.t0, "t0.summary.json"),
                   {"cells": cells, "merged": {"n_nonrouted": merged_nr, "n_exact_joinable": merged_ej}})
        self.nr, self.ej = merged_nr, merged_ej
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, {"STEPRAG_DATA_DIR": self.data}))
        stack.enter_context(mock.patch.dict(sens.c1m.EXPECTED_ROWS, {"hotpotqa": {"train": N_TRAIN, "dev": N_DEV}}))
        stack.enter_context(mock.patch.object(sens, "EXPECT_FOUND", 600 - len(MISSING) - 1))
        stack.enter_context(mock.patch.object(sens, "EXPECT_Q47", len(MISSING) + 1))
        stack.enter_context(mock.patch.object(sens, "EXPECT_NONROUTED", merged_nr))
        stack.enter_context(mock.patch.object(sens, "EXPECT_EJ", merged_ej))

    def argv(self, *extra):
        return ["--t0-dir", self.t0, "--train", self.train_path, "--dev-orig", self.dev_path] + list(extra)

    def run_main(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            rc = sens.main(self.argv(*extra))
        return rc, out.getvalue(), err.getvalue()

    def test_counts(self):
        path = os.path.join(self.tmp.name, "out", "k2_t0_sens.json")
        rc, out, err = self.run_main("--out", path)
        self.assertEqual(rc, 0, err + out)
        s = json.loads(out)
        self.assertEqual((s["n_q47"], s["n_gold_titles"], s["n_gold_titles_found"]), (4, 600, 596))
        self.assertTrue(all(s["implementation_checks"].values()) and all(s["t0_checks"].values()))
        x = s["sensitivity"]
        self.assertEqual(x["Y"], 2 * len(self.q47))                             # Q47 在两个骨干下都非路由
        self.assertEqual(x["X"], 2 * len(self.q47))                             # 合成数据里 Q47 都是 exact_joinable
        self.assertAlmostEqual(x["S_a"], (self.ej - x["X"]) / self.nr)
        self.assertAlmostEqual(x["S_b"], (self.ej - x["X"]) / (self.nr - x["Y"]))
        self.assertAlmostEqual(x["S_orig"], self.ej / self.nr)
        bb = x["by_backbone"][BACKBONES[0]]
        self.assertEqual((bb["Y"], bb["X"]), (4, 4))
        alt = s["report_only_t0_normalization"]
        self.assertEqual((alt["n_q47"], alt["same_set"]), (3, False))           # 空正文段只在 T0 规范化下算找到
        self.assertEqual(s["sensitivity_t0_normalization"]["X"], 6)
        self.assertNotIn("q20", out)                                            # 输出不含题号
        self.assertTrue(os.path.isfile(path))
        rc, out, _ = self.run_main("--out", path)
        self.assertEqual(rc, 2)
        self.assertIn("不覆盖", json.loads(out)["error"])

    def test_checks_stop(self):
        with mock.patch.object(sens, "EXPECT_Q47", 47):
            rc, out, _ = self.run_main("--dry-run")
        self.assertEqual(rc, 3)
        self.assertEqual(json.loads(out)["status"], "check_failed")
        with open(os.path.join(self.t0, "t0.summary.json"), encoding="utf-8") as f:
            s = json.load(f)
        s["cells"][0]["n_exact_joinable"] += 1
        write_json(os.path.join(self.t0, "t0.summary.json"), s)
        rc, out, _ = self.run_main("--dry-run")
        self.assertEqual((rc, json.loads(out)["t0_checks"]["cells_match_summary"]), (3, False))


if __name__ == "__main__":
    unittest.main()
