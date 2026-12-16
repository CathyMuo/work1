# -*- coding: utf-8 -*-
"""指南第 14.3 节冒烟规格的改动（W1-1217-03）：冒烟从每个数据集前 5 题改为前 40 题（目录 runs/c1/j1a_smoke40），
scripts/tax_probe.py 一字不改。CPU 单测，夹具同 tests/test_j1a.py（假检索、假模型、小语料；N_NEG = 3，每题预抽 8 段）。

钉住这一改动所依据的事实：
1. 停止规则不变（MAX_SKIP_SHARE = 0.05，“超过 5%”才停）。清单下标 2 的题难负例不足（同厂内 #22 的 train_14800）：
   --first 5 为 1/5，stop 为 true、退出码 3，run 拒绝运行；1/19 也停；1/20 恰为 5%，不停；--first 40 为 1/40，不停，
   run 接受；完整的 300 题为 1/300，不停。冒烟不能在旧目录重做（不覆盖），run 的 --first 必须与 prep 登记的相同。
2. 冒烟的 prep 是正式 prep 的前缀：--first n 写出的每一行，与不加 --first 的 prep 的前若干行逐字相同（随机段按整份
   清单的长度与题的位置抽，难负例只取决于问题），所以冒烟跳过哪些题，正式 prep 已经定了。
3. 指南 14.3 的命令自洽：tax_probe.py 各条的 --first 都是 40、--out-dir 都是 runs/c1/j1a_smoke40，端口与数据集一一
   对应，不再出现旧目录；14.3 (a) 的逐行比对与 14.3 (b) 的 GPU 推算两条 python -c 照抄指南原文运行，输出符合预期。
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import unittest

import test_j1a as tj        # 夹具与 tests/test_j1a.py 相同（同一模块对象；Base 本身没有测试）
from steprag.retrieval import Passage

tp, c1m, DS = tj.tp, tj.c1m, tj.DS
GUIDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "EXPERIMENT_GUIDE_FACTORY.md")
SMOKE_FIRST = 40
SMOKE_DIR = "runs/c1/j1a_smoke40"
FORMAL_DIR = "runs/c1/j1a"
PORTS = {"2wikimultihopqa": 9211, "hotpotqa": 9212, "musique": 9213}
QWEN = "Qwen3-8B"
SHORT_Q = "Where was Ann born first?"          # 只有这一题的难负例不足


class ShortRetriever(tj.Retriever):
    """假 BM25：问题为 SHORT_Q 时只返回前 3 段（同名金标一段被滤掉，至多剩 2 段难负例 < N_NEG = 3），其余返回全部。"""

    def search(self, query, k):
        self.queries.append((query, k))
        return list(self.hits[:3] if query == SHORT_Q else self.hits)[:k]


class SmokeBase(tj.Base):
    """清单下标 2 的题换成 SHORT_Q，按 hard_short 跳过。C1 库里不放含答案的普通段，随机段不会不足：只跳过这一题。"""

    def setUp(self):
        super().setUp()
        docs = [("Ann", "Ann is also a name."), ("Other", "Other lived in Paris.")]
        docs += [(f"Hard {i}", f"Bob lived in Rome {i}.") for i in range(10)]
        docs += [(f"Doc {j}", f"Doc {j} is in Rome.") for j in range(tj.N_C1 - len(docs))]
        self.c1 = [{"id": c1m.pid_of(DS, i), "contents": c1m.contents_of(t, x)} for i, (t, x) in enumerate(docs)]
        tj.write_c1(self.c1root, DS, self.c1)
        self.ids()
        self.probe = tp.read_qid_list(os.path.join(self.data, "qids", f"{DS}_k1probe300.json"))
        self.short_qid = self.probe[2]
        rows = tj.train_rows()
        for r in rows:
            if r["id"] == self.short_qid:
                r["question"] = SHORT_Q
        tj.write_lines(os.path.join(self.data, DS, "train.jsonl"), rows)
        self.retriever = ShortRetriever([Passage(r["id"], r["contents"]) for r in self.c1[:12]])
        self.formal_dir = os.path.join(self.tmp.name, *FORMAL_DIR.split("/"))
        self.smoke_dir = os.path.join(self.tmp.name, *SMOKE_DIR.split("/"))

    def prep(self, first, code=0, out=None):
        out = out or os.path.join(self.out, f"first_{first or 'all'}")
        argv = ["prep", "--datasets", DS, "--corpus-by-dataset", self.c1root, "--arm-set", "h1", "--out-dir", out]
        rc, so, se = self.cli(*(argv + (["--first", str(first)] if first else [])))
        self.assertEqual(rc, code, se + so)
        return out, tj.load_json(os.path.join(out, f"prep.{DS}.summary.json"))

    @staticmethod
    def lines(out, ds=DS):
        with open(os.path.join(out, f"prep.{ds}.jsonl"), encoding="utf-8") as f:
            return [x for x in f if x.strip()]

    @staticmethod
    def run_argv(out, first, dry=True):
        return (["run", "--dataset", DS, "--backbone", QWEN, "--out-dir", out] + (["--dry-run"] if dry else [])
                + (["--first", str(first)] if first else []))


def guide_section_143():
    with open(GUIDE, encoding="utf-8") as f:
        text = f.read()
    return text[text.index("\n### 14.3 "):text.index("\n### 14.4 ")]


def guide_commands():
    """14.3 各 bash 代码块里的命令行（续行合并，去掉注释与空行）。"""
    blocks = re.findall(r"```bash\n(.*?)```", guide_section_143(), re.S)
    lines = [x.strip() for b in blocks for x in b.replace("\\\n", " ").splitlines()]
    return [x for x in lines if x and not x.startswith("#")]


def guide_python_c(marker):
    found = [x for x in guide_commands() if x.startswith('python -c "') and marker in x]
    if len(found) != 1:
        raise AssertionError(f"14.3 里含 {marker} 的 python -c 应恰有一条，实有 {len(found)} 条")
    argv = shlex.split(found[0])
    if argv[:2] != ["python", "-c"] or len(argv) != 3:
        raise AssertionError(f"不是单独一条 python -c：{found[0][:60]}")
    return argv[2]


def run_python_c(code, cwd):
    r = subprocess.run([sys.executable, "-I", "-c", code], cwd=cwd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise AssertionError(r.stderr)
    return [x.split() for x in r.stdout.splitlines() if x.strip()]


# ================================================================ 1. 停止规则不变
class TestStopRuleOnSmokeSizes(SmokeBase):
    def test_one_short_question(self):
        for first, stop in ((5, True), (19, True), (20, False), (21, False), (SMOKE_FIRST, False), (None, False)):
            with self.subTest(first=first):
                out, s = self.prep(first, code=3 if stop else 0)
                n = first or 300
                self.assertEqual((s["n_list"], s["n_ok"], s["skipped"], s["stop"], s["first"]),
                                 (n, n - 1, {"hard_short": 1}, stop, first))
                self.assertAlmostEqual(s["skip_share"], 1 / n, places=12)
                self.assertTrue(s["corpus_check"]["lines_ok"] and s["index_check"]["ok"])
                if stop:
                    self.refused(self.run_argv(out, first), "停止检查不通过")
                else:
                    info = json.loads(self.ok(*self.run_argv(out, first)))
                    self.assertEqual((info["n_prep"], info["arm_set"], info["rows_per_question_mean"]), (n - 1, "h1", 5))
        self.assertEqual(self.retriever.queries.count((SHORT_Q, tp.BM25_DEPTH)), 6)

    def test_smoke_dirs_kept_apart(self):
        old, _ = self.prep(5, code=3)                                               # #22 的旧冒烟目录
        self.refused(["prep", "--datasets", DS, "--corpus-by-dataset", self.c1root, "--arm-set", "h1",
                      "--first", str(SMOKE_FIRST), "--out-dir", old], "不覆盖")     # 不在旧目录重做：换新目录
        new, _ = self.prep(SMOKE_FIRST, out=self.smoke_dir)
        self.refused(self.run_argv(new, 5), "分开目录")
        self.refused(self.run_argv(new, None), "分开目录")                          # 正式的 run 读不了冒烟的 prep
        formal, _ = self.prep(None, out=self.formal_dir)
        self.refused(self.run_argv(formal, SMOKE_FIRST), "分开目录")


class TestRegisteredConstants(unittest.TestCase):
    def test_unchanged(self):                     # 不经夹具（夹具把 N_NEG、RAND_OVERSAMPLE 调小了）
        self.assertEqual((tp.MAX_SKIP_SHARE, tp.N_NEG, tp.BM25_DEPTH, tp.RAND_OVERSAMPLE), (0.05, 17, 100, 40))
        self.assertLessEqual(1 / SMOKE_FIRST, tp.MAX_SKIP_SHARE / 2)                # 冒烟里一题跳过只占门槛的一半


# ================================================================ 2. 冒烟的 prep 是正式 prep 的前缀
class TestSmokePrepIsPrefix(SmokeBase):
    def test_prefix_of_formal_prep(self):
        _, full = self.prep(None, out=self.formal_dir)
        formal = self.lines(self.formal_dir)
        self.assertEqual((len(formal), full["skipped"]), (299, {"hard_short": 1}))
        for first in (5, SMOKE_FIRST):
            with self.subTest(first=first):
                d, _ = self.prep(first, code=3 if first == 5 else 0)
                smoke = self.lines(d)
                self.assertEqual(smoke, formal[:len(smoke)])                        # 逐字相同
                self.assertEqual([json.loads(x)["qid"] for x in smoke],
                                 [q for q in self.probe[:first] if q != self.short_qid])

    def test_guide_compare_command(self):
        """14.3 (a) 第 4 步：照抄指南原文，在执行环境的相对路径下运行。"""
        self.prep(None, out=self.formal_dir)
        self.prep(SMOKE_FIRST, out=self.smoke_dir)
        for d in ("hotpotqa", "musique"):
            for src in (self.formal_dir, self.smoke_dir):
                shutil.copy(os.path.join(src, f"prep.{DS}.jsonl"), os.path.join(src, f"prep.{d}.jsonl"))
        bad = os.path.join(self.smoke_dir, "prep.musique.jsonl")
        rows = self.lines(self.smoke_dir, "musique")
        with open(bad, "w", encoding="utf-8") as f:                                 # 少了第一题：不再是前缀
            f.writelines(rows[1:])
        out = run_python_c(guide_python_c(SMOKE_DIR + "/prep."), self.tmp.name)
        self.assertEqual(out, [["2wikimultihopqa", "39", "True"], ["hotpotqa", "39", "True"], ["musique", "38", "False"]])


# ================================================================ 3. 冒烟全流程与指南命令
class TestSmokeFlow(SmokeBase):
    def test_run_stats_and_gpu_estimate(self):
        _, s = self.prep(SMOKE_FIRST, out=self.smoke_dir)
        self.assertEqual((s["n_ok"], s["stop"], s["skip_share"]), (39, False, 0.025))
        info = json.loads(self.ok(*self.run_argv(self.smoke_dir, SMOKE_FIRST, dry=False)))
        self.assertEqual((info["status"], info["n_done_this_run"], info["arm_set"], info["rows_per_question_mean"]),
                         ("ok", 39, "h1", 5))
        st_ = json.loads(self.ok("stats", "--datasets", DS, "--backbones", QWEN, "--first", str(SMOKE_FIRST),
                                 "--out-dir", self.smoke_dir))
        self.assertEqual((st_["guide"], st_["verdict"]["verdict"], st_["incomplete"], st_["full_run"], st_["first"]),
                         ("14.5", "not_evaluated", [], False, SMOKE_FIRST))
        path = os.path.join(self.smoke_dir, f"run.{DS}.{QWEN}.jsonl")              # 真 run 文件，只把计时与显存改成定值
        recs = tj.load_lines(path)
        self.assertEqual(len(recs), 39)
        for i, r in enumerate(recs):
            r["seconds"], r["gpu_peak_gib"] = 3.0, (20.5 if i == 7 else None)
        tj.write_lines(path, recs)
        for name in (f"run.{DS}.out.json", f"run.{DS}.stderr.log"):                # 14.3 (b) 写在同一目录的两个文件不应被读到
            with open(os.path.join(self.smoke_dir, name), "w", encoding="utf-8") as f:
                f.write('{"seconds": 999}\n')
        out = run_python_c(guide_python_c(SMOKE_DIR + "/run."), self.tmp.name)    # 14.3 (b) 最后一行
        self.assertEqual(out, [["39", "3.0", "1.5", "20.5"]])                       # 3.0 × 1800 / 3600 = 1.5 GPU 小时


class TestGuideSmokeCommands(unittest.TestCase):
    def test_flags_ports_and_dirs(self):
        cmds = guide_commands()
        tax = [x for x in cmds if "scripts/tax_probe.py" in x]
        self.assertEqual([re.search(r"tax_probe\.py (\w+)", x).group(1) for x in tax], ["prep"] * 3 + ["run", "stats"])
        for x in tax:
            self.assertEqual(re.findall(r"--first (\S+)", x), [str(SMOKE_FIRST)], x)
            self.assertEqual(re.findall(r"--out-dir (\S+)", x), [SMOKE_DIR], x)
        preps = {}
        for x in tax[:3]:
            ds = re.search(r"--datasets (\S+)", x).group(1)
            self.assertIn("--arm-set h1", x)
            self.assertIn('--corpus-by-dataset "$STEPRAG_C1_DIR/corpus"', x)
            self.assertIn(f"> {SMOKE_DIR}.prep.{ds}.out.json", x)
            preps[ds] = x
        self.assertEqual(set(preps), set(PORTS))
        n_url = 0
        for x in cmds:
            for port, ds in re.findall(r"localhost:(\d+)/c1_(\w+)", x):
                n_url += 1
                self.assertEqual(int(port), PORTS[ds], x)
                for flag in re.findall(r"--datasets? (\w+)", x):
                    self.assertEqual(flag, ds, x)
                for idx in re.findall(r'bm25/(\w+)"', x):
                    self.assertEqual(idx, ds, x)
        self.assertGreaterEqual(n_url, 6)
        shims = [re.search(r'bm25/(\w+)" python scripts/bm25_shim\.py --port (\d+)', x) for x in cmds
                 if "bm25_shim.py" in x]
        self.assertEqual({m.group(1): int(m.group(2)) for m in shims}, PORTS)
        self.assertFalse([x for x in cmds if re.search(r"j1a_smoke[/.]", x)])        # 旧目录不再出现在命令里


if __name__ == "__main__":
    unittest.main()
