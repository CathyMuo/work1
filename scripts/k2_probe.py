#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指南第 15 节：J1b，S1 下检验 K2-mini（逐页隔离抽取 + 精确连接）能否收回税（W1-1217-05 实现；四卡）。

子命令（K2 的规则在 k1probe/k2.py，判据在 k1probe/k2stats.py；运行前写死，不得事后修改）：
  check     （CPU）15.5 (a)：每个数据集的题数、每题段数与行数上界、J1a 文件的 SHA-256、J1a 的 run 是否齐全、由 J1a 的
            run 重算的 ①–④ 与 rbm25（逐题对 J1a 的 numeric 文件；完整运行另对 j1.summary.json）、② 上的 exact_joinable
            比例（只报告）、K2 示例与模板的 SHA-256 是否与登记相同。--dry-run 只打印；不加时另把 J1a 文件的 SHA-256 写进
            <out-dir>/j1a_sha256.json（J1b 之前的一次；run 要求它存在，stats 用它核对 J1b 之后的一次）。
  fmt       （GPU）15.4 (c) 格式试跑：每个数据集 30 题，只跑计划、逐页抽取与拼接抽取，不计分。第 1 轮为 k1tune100 的前
            30 题；第 2 轮为 15.4 (f) 的题集（W1-1217-07：k1tune100 中合格的前 30 题，不足时从三份 train 清单之外的合格题
            按 hkey 顺序补足）。
  fmtstats  （CPU）格式试跑的格式量与本轮的结论（freeze / revise / stop，规则见 15.4 (c)）；第 2 轮另核对每条记录都用
            15.4 (f) 的同一题集。
  fmtsets   （CPU，只报告；W1-1217-06 加，15.4 (e)；W1-1217-07 加 --round）某一轮的格式试跑题集按第 11.2 节的合格条件
            （与 k1probe300 同一判定）分类计数，给出题集的来源、哈希与段数，并与该轮已有的计划无效原因交叉计数。不改任何
            判据与结果文件，不写文件，不输出题号与文字。
  run       （GPU）每（数据集, 骨干[, 分片]）：k2（计划 + 逐页抽取）、k2cat、sc、iso、k2free 的全部读取。按块（--block 题）
            逐臂成批，可以跨题；每个臂一个结果文件，逐题一行；续跑按臂、按题跳过已写的题。
  sck       （CPU）冒烟之后：冒烟的五个数与 sc 的 k（15.5 (b)），写 <冒烟目录>/sc_k.json。
  stats     （CPU）计分、计票、τ、ρ、margin、自助区间、T2 判据与判定（15.6）；写只含数值的回传文件。

输出（--out-dir；正式 runs/c1/j1b，冒烟 runs/c1/j1b_smoke，格式试跑 runs/c1/j1b_fmt）：
  j1a_sha256.json                                     check 写：J1a 文件在 J1b 之前的 SHA-256
  <臂>.<数据集>.<骨干>[.s<k>of<n>].jsonl               run 写；臂为 k2plan、k2ext、k2cat、sc、iso、k2free；含计划、
                                                      抽取行与生成文字（只留在执行环境，不回传）
  fmt.r<轮>.<臂>.<数据集>.<骨干>[.s<k>of<n>].jsonl      fmt 写（臂为 k2plan、k2ext、k2cat）；fmt.r<轮>.summary.json
  sc_k.json                                           sck 写
  j1b.summary.json、j1b.<数据集>.<骨干>.numeric.jsonl   stats 写（纯 ASCII；numeric 每题一行，只有题号与数值）
退出码：0 正常（含遇到停止文件后停下）；1 运行中出错（已写的保留，报错写入 *.failed.json）；2 参数或输入有误（在加载
模型之前退出，标准输出为 {"status": "error", ...}）；3 check 的核对不通过。
--dry-run：不加载模型、不写文件，只检查输入并打印摘要（fmtstats、sck、stats 照常计算，只是不写文件）。
四卡布局（格式试跑、冒烟、正式都用，同 14.4）：8 个槽位，每卡 2 个进程，槽位 s 用第 s ÷ 2 号卡；24 个作业 = 3 个数据集
× 2 个骨干 × 4 片，槽位 s 依次做第 s、s + 8、s + 16 个作业。
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import random
import sys
import time
import traceback
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import bka_probe as bka  # noqa: E402
import tax_probe as tp  # noqa: E402
from k1_t0 import answer_kind  # noqa: E402
from k1probe import chains as ch, data as kd, k2, k2stats as ks, stats as st, voting as vt  # noqa: E402
from k1probe.batchgen import SamplingHFSession, batch_generate  # noqa: E402
from n2probe import c1 as c1m  # noqa: E402
from steprag.config import ANSWER_MARKER  # noqa: E402
from steprag.io_utils import append_jsonl  # noqa: E402
from steprag.lm import load_hf  # noqa: E402
from steprag.prompts import context_pieces  # noqa: E402
from steprag.text import normalize_answer  # noqa: E402

# ================================================================ 预先登记的数值（指南第 15 节，W1-1217-05 定；不得事后修改）
DATASETS = bka.DATASETS
BACKBONES = bka.RULE_BACKBONES
InputError = bka.InputError
EXIT_OK, EXIT_RUNTIME, EXIT_INPUT, EXIT_STOP = 0, 1, 2, 3
TASK = k2.TASK
PLAN, EXT, CAT, SC, ISO, FREE = "k2plan", "k2ext", "k2cat", "sc", "iso", "k2free"
RUN_STAGES = (PLAN, EXT, CAT, SC, ISO, FREE)
FMT_STAGES = (PLAN, EXT, CAT)
K2_STAGES = (PLAN, EXT, CAT, FREE)          # 记录里带 K2 示例与模板哈希的臂
READER_STAGES = (FREE, SC, ISO)             # 读取器臂（生成规则与 J1a 相同）
SC_K0, SC_K_MAX = 5, 20                     # 15.5 (b)：k 从 5 起，至多 20
FMT_FIRST = 30                              # 15.4 (c)：每个数据集 30 题（第 1 轮 k1tune100 的前 30 题；第 2 轮见 15.4 (f)）
FMT_MUSIQUE_PASSAGES = 10                   # MuSiQue 格式试跑：本题金标段 + 清单中后面各题的金标段，补到 10 段
# 15.4 (f)（W1-1217-07 登记，第 2 轮运行之前）：各轮题集的规则名与登记的任务
FMT_SET_RULES = {1: "k1tune100_first", 2: "eligible_first"}
FMT_SET_TASKS = {1: "W1-1217-05", 2: "W1-1217-07"}
FMT_PLAN_MIN, FMT_FORMAT_MIN, FMT_STOP_PLAN = 0.80, 0.90, 0.50
FMT_ROUNDS = (1, 2)
ONE_PROC_GIB = 35.0                         # 单进程显存峰值超过即正式运行改为每卡 1 个进程
N_PAIRS_FULL = 1796                         # J1a 的（题, 骨干）数
N_RANGE = (19, 21)                          # ② 的段数（金标 2–4 段 + 17 段难负例）
J1A_SHA_FILE, SC_K_FILE, SUMMARY = "j1a_sha256.json", "sc_k.json", "j1b.summary.json"
DEFAULT_DEMO_DIR = os.path.join(REPO, "demos")
EPS = st.EPS


def log(msg: str) -> None:
    print(f"[k2_probe] {msg}", file=sys.stderr, flush=True)


def _uniq(xs):
    return list(dict.fromkeys(xs))


def _mean(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs)) if xs else None


def _rate(a, b) -> Optional[float]:
    return (a / b) if b else None


def _dist(xs) -> dict:
    xs = list(xs)
    if not xs:
        return {"n": 0, "min": None, "max": None, "mean": None}
    return {"n": len(xs), "min": min(xs), "max": max(xs), "mean": sum(xs) / len(xs)}


def _read_json(path: str, what: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, ValueError) as e:
        raise InputError(f"读不到 {what}（{os.path.basename(path)}）：{e}") from e
    if not isinstance(obj, dict):
        raise InputError(f"{what}（{os.path.basename(path)}）不是 JSON 对象")
    return obj


# ================================================================ 示例、prep 与 J1a 的输入
def demo_dir(args) -> str:
    return getattr(args, "k2_demo_dir", None) or DEFAULT_DEMO_DIR


def k2_hashes(args) -> Tuple[Dict[str, str], Dict[str, str]]:
    """（当前示例文件与模板的 SHA-256, 登记的 SHA-256）。"""
    d = demo_dir(args)
    try:
        return k2.demo_hashes(d), k2.registered_hashes(d)
    except (k2.DemoError, OSError) as e:
        raise InputError(f"K2 示例或其登记读不到：{e}") from e


def k2_demos(args, ds: str) -> Tuple[str, str, str, Dict[str, str]]:
    """计划示例（本数据集）、逐页抽取示例、拼接抽取示例与它们的 SHA-256。与登记不符即停（15.4 (a)）。"""
    d = demo_dir(args)
    cur, reg = k2_hashes(args)
    if cur != reg:
        raise InputError(f"K2 示例或提示模板的 SHA-256 与登记（demos/{k2.REGISTRY}）不同（15.4 (a)）：改了就要重新登记")
    try:
        plan_demo = k2.load_plan_demo(os.path.join(d, k2.PLAN_FILE), ds)
        ext_demo, cat_demo = k2.load_extract_demo(os.path.join(d, k2.EXTRACT_FILE))
    except k2.DemoError as e:
        raise InputError(f"K2 示例不合规定：{e}") from e
    return plan_demo, ext_demo, cat_demo, cur


def reader_demo(args, ds: str) -> Tuple[str, str]:
    """读取器示例（同 J1a：$STEPRAG_DATA_DIR/demos/<数据集>.json）与其 SHA-256。"""
    path = bka.demo_path(args, ds)
    demo = bka.check_demo(path)
    return demo, kd.sha256_file(path)


def read_prep_checked(prep_dir: str, ds: str, first: Optional[int]) -> List[dict]:
    """J1a 的正式 prep（15.2）；first 给出时只取前 first 条记录（冒烟）。"""
    recs, summ = tp.read_prep(prep_dir, ds)
    if tp.arm_set_of(summ) != "h1" or summ.get("setting") != tp.SETTING_C1:
        raise InputError(f"prep.{ds} 不是 J1a 的 prep（arm_set 应为 h1，setting 应为 C1）：停止并报告")
    if summ.get("stop"):
        raise InputError(f"prep.{ds} 的停止检查不通过：J1b 不运行")
    if summ.get("first") is not None:
        raise InputError(f"prep.{ds} 是冒烟的 prep（first = {summ.get('first')}）：J1b 的冒烟与正式运行都读 J1a 的正式 prep")
    for r in recs:
        n = len(r.get("c2") or [])
        if not 1 <= n <= k2.N_MAX:
            raise InputError(f"prep.{ds} 题 {r.get('qid')} 的 ② 有 {n} 段，不在 1–{k2.N_MAX} 之间：停止并报告")
    return recs[:first] if first else recs


def j1a_files(args, dss: Sequence[str], bbs: Sequence[str]) -> Dict[str, str]:
    """J1a 的文件（15.2 的只读核对）：prep 与其摘要、各片 run、numeric 与 j1.summary.json。键为 prep/<名> 或 run/<名>。"""
    out: Dict[str, str] = {}
    for ds in dss:
        for suf in (".jsonl", ".summary.json"):
            out[f"prep/prep.{ds}{suf}"] = os.path.join(args.prep_dir, f"prep.{ds}{suf}")
        for bb in bbs:
            for p in bka.stage_files(args.j1a_run_dir, "run", ds, bb):
                out["run/" + os.path.basename(p)] = p
            name = f"j1.{ds}.{bb}.numeric.jsonl"
            out["run/" + name] = os.path.join(args.j1a_run_dir, name)
    out["run/j1.summary.json"] = os.path.join(args.j1a_run_dir, "j1.summary.json")
    return out


def hash_files(files: Dict[str, str]) -> Dict[str, Optional[str]]:
    return {k: (kd.sha256_file(p) if os.path.isfile(p) else None) for k, p in sorted(files.items())}


def read_j1a_sha(out_dir: str) -> dict:
    path = os.path.join(out_dir, J1A_SHA_FILE)
    if not os.path.isfile(path):
        raise InputError(f"{out_dir} 里没有 {J1A_SHA_FILE}：先运行 check（不加 --dry-run），记下 J1a 文件在 J1b 之前的 SHA-256")
    obj = _read_json(path, J1A_SHA_FILE)
    if not isinstance(obj.get("files"), dict):
        raise InputError(f"{J1A_SHA_FILE} 缺 files")
    return obj


def read_numeric(path: str) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out[str(r.get("qid"))] = r
    return out


def j1a_cell(args, ds: str, recs: Sequence[dict], bb: str) -> Tuple[Dict[str, dict], Counter]:
    """一格的 J1a 读取：题号 → {res（五个单读臂、四种口径）, c2_text}，与核对计数（missing、rows_bad、numeric_mismatch）。
    重算用 tax_probe.question_result（与 J1a 的 stats 同一函数），逐题对 J1a 的 numeric 文件。"""
    rr, n_bad = bka.read_records(bka.stage_files(args.j1a_run_dir, "run", ds, bb))
    num = read_numeric(os.path.join(args.j1a_run_dir, f"j1.{ds}.{bb}.numeric.jsonl"))
    out: Dict[str, dict] = {}
    c: Counter = Counter()
    c["bad_lines"] += n_bad
    for p in recs:
        q = p["qid"]
        r = rr.get(q)
        if r is None:
            c["missing"] += 1
            continue
        try:
            qr = tp.question_result(p, r, ds, "h1")
        except InputError:
            c["rows_bad"] += 1
            continue
        res = {a: qr["res"][a] for a in st.H1_ARMS}
        nr = num.get(q)
        if nr is None or any(nr.get(a) != res[a] for a in st.H1_ARMS):
            c["numeric_mismatch"] += 1
        out[q] = {"res": res, "c2_text": next(x["text"] for x in r["rows"] if x["arm"] == "c2")}
    return out, c


def j1a_summary_ok(args, n: int, sums: Dict[str, float]) -> bool:
    """完整运行时：重算的 ①–④、rbm25 准确率（两种口径）与 j1.summary.json 相同。"""
    try:
        with open(os.path.join(args.j1a_run_dir, "j1.summary.json"), encoding="utf-8") as f:
            js = json.load(f)
    except (OSError, ValueError):
        return False
    if js.get("arm_set") != "h1" or js.get("full_run") is not True:
        return False
    for m in st.METRICS:
        b = st.block(n, sums, m, st.H1_ARMS)
        ref = (js.get("merged") or {}).get(m) or {}
        for a in st.H1_ARMS:
            v, w = b.get(f"acc_{a}"), ref.get(f"acc_{a}")
            if v is None or not isinstance(w, (int, float)) or abs(v - w) > 1e-9:
                return False
    return True


def c2_exact_joinable(p: dict, ds: str) -> bool:
    """只报告：② 上的 exact_joinable（与 T0 同一函数；金标标题取自 c1，金标位掩码按页标题算，同 k1_t0.py）。"""
    titles = [ch.title_of(x) for x in p["c1"]]
    gnorm = list(dict.fromkeys(n for n in (normalize_answer(t) for t in titles if t) if n))
    if not gnorm:
        return False
    try:
        cs = ch.build_chains(p["question"], p["c2"], p["ranks"], ds)
        gbits = [sum(1 << i for i, g in enumerate(gnorm) if normalize_answer(pg.title) == g) for pg in cs.pages]
        return bool(ch.exact_joinable(cs, gbits, len(gnorm)))
    except ch.ChainOverflow:
        return False


def sc_k_of(args) -> int:
    """sc 的行数：冒烟 --sc-k 5；正式 --sc-k-file <冒烟目录>/sc_k.json（15.5 (b)）。"""
    if getattr(args, "sc_k", None) is not None and getattr(args, "sc_k_file", None):
        raise InputError("--sc-k 与 --sc-k-file 只给一个")
    if getattr(args, "sc_k_file", None):
        obj = _read_json(args.sc_k_file, SC_K_FILE)
        if obj.get("stop"):
            raise InputError("sc_k.json 记的是停止（冒烟外推超过预算）：不进正式运行，回报 A")
        k = obj.get("k")
    else:
        k = getattr(args, "sc_k", None)
    if k is None:
        raise InputError("要给 --sc-k（冒烟为 5）或 --sc-k-file（正式运行，取冒烟写的 sc_k.json）")
    if not isinstance(k, int) or isinstance(k, bool) or not SC_K0 <= k <= SC_K_MAX:
        raise InputError(f"sc 的 k 应为 {SC_K0}–{SC_K_MAX} 的整数，收到 {k!r}")
    return k


# ================================================================ check（15.5 (a)）
def stage_check(args) -> int:
    dss, bbs = _uniq(args.datasets), _uniq(args.backbones)
    k = args.sc_k if args.sc_k is not None else SC_K0
    cur, reg = k2_hashes(args)
    demos_ok = cur == reg
    if demos_ok:
        for ds in dss:
            k2_demos(args, ds)
    readers = {ds: reader_demo(args, ds)[1] for ds in dss}
    sha = hash_files(j1a_files(args, dss, bbs))
    full = args.first is None and set(dss) == set(DATASETS) and set(bbs) == set(BACKBONES)
    per_ds, c_all = {}, Counter()
    n_all, sums_all, n_pairs = 0, {}, 0
    ns_all: List[int] = []
    ej_all: List[bool] = []
    for ds in dss:
        recs = read_prep_checked(args.prep_dir, ds, args.first)
        ns = [len(p["c2"]) for p in recs]
        ns_all += ns
        cells = {}
        for bb in bbs:
            cells[bb], c = j1a_cell(args, ds, recs, bb)
            c_all.update(c)
        for p in recs:
            rows = [cells[bb][p["qid"]]["res"] for bb in bbs if p["qid"] in cells[bb]]
            if rows:
                n, s = st.unit_sums(rows, arms=st.H1_ARMS)
                n_all += n
                for key, v in s.items():
                    sums_all[key] = sums_all.get(key, 0.0) + v
                n_pairs += n
        ej = [c2_exact_joinable(p, ds) for p in recs]
        ej_all += ej
        per_ds[ds] = {"n_questions": len(recs), "n_passages": _dist(ns),
                      "rows_per_question_upper_bound": _dist(2 * n + 3 + k for n in ns),
                      "exact_joinable_share_report_only": _rate(sum(ej), len(ej))}
    acc = {m: {a: st.block(n_all, sums_all, m, st.H1_ARMS).get(f"acc_{a}") for a in st.H1_ARMS} for m in st.METRICS}
    checks = {
        "j1a_files_present": all(v is not None for v in sha.values()),
        "j1a_run_complete": c_all["missing"] == 0 and c_all["rows_bad"] == 0,
        "j1a_numeric_match": c_all["numeric_mismatch"] == 0,
        "j1a_summary_match": j1a_summary_ok(args, n_all, sums_all) if full else True,
        "n_pairs_full": (n_pairs == N_PAIRS_FULL) if full else True,
        "n_passages_19_21": all(N_RANGE[0] <= n <= N_RANGE[1] for n in ns_all),
        "k2_demos_registered": demos_ok,
    }
    ok = all(checks.values())
    summary = {"status": "ok" if ok else "check_failed", "stage": "check", "guide": "15.5a", "task": TASK,
               "datasets": dss, "backbones": bbs, "first": args.first, "full": full, "sc_k_for_bound": k,
               "per_dataset": per_ds, "n_pairs": n_pairs, "j1a_counts": dict(c_all), "j1a_recomputed_acc": acc,
               "exact_joinable_share_report_only": _rate(sum(ej_all), len(ej_all)),
               "k2_hashes": cur, "k2_registered": reg, "reader_demo_sha256": readers, "j1a_sha256": sha,
               "checks": checks}
    if ok and not args.dry_run:
        path = os.path.join(args.out_dir, J1A_SHA_FILE)
        if os.path.exists(path):
            raise InputError(f"{J1A_SHA_FILE} 已存在：不覆盖（J1b 之前的哈希只记一次）")
        bka.write_atomic(path, bka.dump_ascii({"task": TASK, "datasets": dss, "backbones": bbs, "files": sha}))
    print(bka.dump_ascii(summary))
    if not ok:
        log("check 不通过：停下回报（15.8），不要改规则重跑。" + json.dumps(checks))
        return EXIT_STOP
    return EXIT_OK


# ================================================================ 读取（15.3 (k)；fmt 与 run 共用）
def _row(j: int, o, x) -> dict:
    return {"j": j, "text": o.text, "stop": o.stop_reason, "finalized": o.finalized, "n_tokens": o.n_tokens,
            "n_prompt": len(x)}


class Runner:
    """一个作业的读取：按块（block 题）逐臂成批，可以跨题；每个臂一个结果文件，逐题一行，写完即刷盘。
    臂的顺序：k2plan → k2ext → k2cat → sc → iso → k2free（后者要用前者的结果）。计划无效的题不抽取、k2cat 不读、
    k2free 不读（15.3 (a)），照样写一行（rows 为空，skipped 写明原因），以便逐题核对行数。
    秒数：本块该臂的总秒数按各题的行数分摊；只报告，另用来定 sc 的 k（15.5 (b)）。
    rec_extra：每条记录都加的固定字段（格式试跑写 fmt_set，见 15.4 (f)；run 不给，记录与原来相同）。"""

    def __init__(self, *, ds, bb, model, sess, tok, mem, paths, prior, stages, plan_demo, ext_demo, cat_demo,
                 hashes, reader=None, k=None, row_chunk=24, long_chunk=8, rec_extra=None):
        self.ds, self.bb, self.model = ds, bb, model
        self.sess, self.tok, self.mem = sess, tok, mem
        self.paths, self.stages = paths, tuple(stages)
        self.recs = {s: dict(prior.get(s, {})) for s in self.stages}
        self.plan_demo, self.ext_demo, self.cat_demo = plan_demo, ext_demo, cat_demo
        self.hashes, self.reader, self.k = hashes, reader, k
        self.rec_extra = dict(rec_extra or {})
        self.row_chunk, self.long_chunk = row_chunk, long_chunk
        self.fn = {PLAN: self.do_plan, EXT: self.do_ext, CAT: self.do_cat, SC: self.do_sc, ISO: self.do_iso,
                   FREE: self.do_free}
        self.seconds: Counter = Counter()
        self.peak: Optional[float] = None

    def _gen(self, prompts, chunk, **kw):
        if not prompts:
            return [], 0.0, None
        if self.mem:
            self.mem[0]()
        self.sess.sync()
        t0 = time.perf_counter()
        outs = batch_generate(self.sess, self.tok, prompts, row_chunk=chunk, **kw)
        self.sess.sync()
        peak = self.mem[1]() if self.mem else None
        if peak is not None:
            self.peak = peak if self.peak is None else max(self.peak, peak)
        return outs, time.perf_counter() - t0, peak

    def _enc(self, pieces):
        return self.tok.encode_pieces(pieces)

    def _emit(self, stage, todo, rows_by_q, sec, peak, extra):
        total = sum(len(v) for v in rows_by_q.values())
        self.seconds[stage] += sec
        for p in todo:
            q = p["qid"]
            rows = rows_by_q.get(q, [])
            rec = {"dataset": self.ds, "backbone": self.bb, "model": self.model, "qid": q, "stage": stage,
                   "task": TASK, "rows": rows, "seconds": (sec * len(rows) / total) if total else 0.0,
                   "gpu_peak_gib": peak, "hashes": self.hashes}
            rec.update(self.rec_extra)
            rec.update(extra.get(q, {}))
            append_jsonl(self.paths[stage], rec)
            self.recs[stage][q] = rec

    def plan_of(self, p):
        return k2.parse_plan(self.recs[PLAN][p["qid"]]["rows"][0]["text"], p["question"])[0]

    def do_plan(self, todo):
        prompts = [self._enc(k2.plan_pieces(self.plan_demo, p["question"])) for p in todo]
        outs, sec, peak = self._gen(prompts, self.row_chunk, max_tokens=k2.PLAN_MAX_TOKENS, final_tokens=0,
                                    stop_strings=k2.PLAN_STOPS)
        rows, extra = {}, {}
        for p, o, x in zip(todo, outs, prompts):
            plan, why = k2.parse_plan(o.text, p["question"])
            rows[p["qid"]] = [_row(0, o, x)]
            extra[p["qid"]] = {"plan_ok": plan is not None, "plan_reason": why}
        self._emit(PLAN, todo, rows, sec, peak, extra)

    def do_ext(self, todo):
        spec, rels = [], {}
        for p in todo:
            plan = self.plan_of(p)
            if plan is not None:
                rels[p["qid"]] = plan.relations()
                spec += [(p, i) for i in range(len(p["c2"]))]
        prompts = [self._enc(k2.extract_pieces(self.ext_demo, p["c2"][i], rels[p["qid"]])) for p, i in spec]
        outs, sec, peak = self._gen(prompts, self.row_chunk, max_tokens=k2.EXTRACT_MAX_TOKENS, final_tokens=0,
                                    stop_strings=k2.EXTRACT_STOPS)
        rows: Dict[str, list] = {}
        for (p, i), o, x in zip(spec, outs, prompts):
            rows.setdefault(p["qid"], []).append(_row(i, o, x))
        extra = {}
        for p in todo:
            q = p["qid"]
            plan = self.plan_of(p)
            if plan is None:
                extra[q] = {"skipped": k2.OUT_PLAN_INVALID, "relations": [], "n_kept": 0,
                            "k2": {"outcome": k2.OUT_PLAN_INVALID, "answer": None}}
                continue
            kept, cnt = k2.verify_isolated([r["text"] for r in rows[q]], p["c2"], rels[q])
            res = k2.evaluate(plan, kept, p["question"])
            extra[q] = {"skipped": None, "relations": rels[q], "n_kept": cnt["n_kept"],
                        "k2": {"outcome": res.outcome, "answer": res.answer}}
        self._emit(EXT, todo, rows, sec, peak, extra)

    def do_cat(self, todo):
        spec, rels = [], {}
        for p in todo:
            plan = self.plan_of(p)
            if plan is not None:
                rels[p["qid"]] = plan.relations()
                spec.append(p)
        prompts = [self._enc(k2.cat_pieces(self.cat_demo, p["c2"], rels[p["qid"]])) for p in spec]
        outs, sec, peak = self._gen(prompts, self.long_chunk, max_tokens=k2.CAT_MAX_TOKENS, final_tokens=0,
                                    stop_strings=k2.CAT_STOPS)
        rows = {p["qid"]: [_row(0, o, x)] for p, o, x in zip(spec, outs, prompts)}
        extra = {}
        for p in todo:
            q = p["qid"]
            plan = self.plan_of(p)
            if plan is None:
                extra[q] = {"skipped": k2.OUT_PLAN_INVALID, "n_kept": 0, "hit_cap": False,
                            "k2cat": {"outcome": k2.OUT_PLAN_INVALID, "answer": None}}
                continue
            r0 = rows[q][0]
            kept, cnt = k2.verify_concatenated(r0["text"], p["c2"], rels[q])
            res = k2.evaluate(plan, kept, p["question"])
            extra[q] = {"skipped": None, "n_kept": cnt["n_kept"], "hit_cap": r0["stop"] == "max_tokens",
                        "k2cat": {"outcome": res.outcome, "answer": res.answer}}
        self._emit(CAT, todo, rows, sec, peak, extra)

    def do_sc(self, todo):
        spec = [(p, j) for p in todo for j in range(self.k)]
        pq = {p["qid"]: self._enc(context_pieces(self.reader, p["c2"], p["question"])) for p in todo}
        prompts = [pq[p["qid"]] for p, _ in spec]
        seeds = [tp.seed_of("sc", self.ds, p["qid"]) + j for p, j in spec]
        outs, sec, peak = self._gen(prompts, self.long_chunk, temperatures=[tp.SC_TEMPERATURE] * len(spec),
                                    seeds=seeds)
        rows: Dict[str, list] = {}
        for (p, j), o, x in zip(spec, outs, prompts):
            rows.setdefault(p["qid"], []).append(_row(j, o, x))
        self._emit(SC, todo, rows, sec, peak, {p["qid"]: {"k": self.k} for p in todo})

    def do_iso(self, todo):
        spec = [(p, j) for p in todo for j in range(len(p["c2"]))]
        prompts = [self._enc(context_pieces(self.reader, [p["c2"][j]], p["question"])) for p, j in spec]
        outs, sec, peak = self._gen(prompts, self.row_chunk)
        rows: Dict[str, list] = {}
        for (p, j), o, x in zip(spec, outs, prompts):
            rows.setdefault(p["qid"], []).append(_row(j, o, x))
        self._emit(ISO, todo, rows, sec, peak, {})

    def do_free(self, todo):
        spec, extra = [], {}
        for p in todo:
            q = p["qid"]
            plan = self.plan_of(p)
            pieces: List[str] = []
            if plan is not None:
                kept, _ = k2.verify_isolated([r["text"] for r in self.recs[EXT][q]["rows"]], p["c2"], plan.relations())
                pieces = k2.free_pieces(kept, p["c2"])
            read = plan is not None and bool(pieces)
            extra[q] = {"read": read, "n_pieces": len(pieces),
                        "pieces_sha256": k2.pieces_sha256(pieces) if read else None,
                        "skipped": None if read else (k2.OUT_PLAN_INVALID if plan is None else "no_rows")}
            if read:
                spec.append((p, pieces))
        prompts = [self._enc(context_pieces(self.reader, pieces, p["question"])) for p, pieces in spec]
        outs, sec, peak = self._gen(prompts, self.row_chunk)
        rows = {p["qid"]: [_row(0, o, x)] for (p, _), o, x in zip(spec, outs, prompts)}
        self._emit(FREE, todo, rows, sec, peak, extra)

    def run(self, items, block: int, stop_file: str, label: str) -> Tuple[int, bool, Counter]:
        done: Counter = Counter()
        t0 = time.time()
        blocks = [items[i:i + block] for i in range(0, len(items), block)]
        for b, blk in enumerate(blocks):
            for stage in self.stages:
                todo = [p for p in blk if p["qid"] not in self.recs[stage]]
                if not todo:
                    continue
                if stop_file and os.path.exists(stop_file):
                    log(f"{label}：发现停止文件，在第 {b + 1}/{len(blocks)} 块的 {stage} 之前停下")
                    return EXIT_OK, True, done
                try:
                    self.fn[stage](todo)
                except Exception as e:  # noqa: BLE001 - 任何报错都停止该进程并记录
                    info = {"stage": stage, "qids": [p["qid"] for p in todo], "error": repr(e),
                            "traceback": traceback.format_exc(), "n_done_this_run": dict(done)}
                    bka.write_atomic(self.paths[stage] + ".failed.json", json.dumps(info, ensure_ascii=True, indent=1))
                    log(f"{label}：第 {b + 1} 块的 {stage} 出错，已停止：{e!r}")
                    return EXIT_RUNTIME, False, done
                done[stage] += len(todo)
            log(f"{label}：{b + 1}/{len(blocks)} 块，{time.time() - t0:.0f} 秒")
        return EXIT_OK, False, done


def _fix_tail(path: str) -> None:
    """续跑前：文件末尾若是中断时写了一半的行（没有换行），补一个换行，免得新的一行接在它后面（坏行由 read_records 计数跳过）。"""
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
        if last != b"\n":
            with open(path, "ab") as f:
                f.write(b"\n")


def _run_job(args, *, label: str, ds: str, bb: str, shard, items: Sequence[dict], paths: Dict[str, str],
             stages: Sequence[str], demos: Tuple[str, str, str], hashes: dict, reader: Optional[str],
             k: Optional[int], mdir: str, info_extra: dict, rec_extra: Optional[dict] = None) -> int:
    exists = [s for s in stages if os.path.exists(paths[s])]
    if exists and not args.resume:
        raise InputError(f"结果文件已存在：{os.path.basename(paths[exists[0]])}（续跑加 --resume，否则换 --out-dir）")
    mine = bka.shard_select(list(items), shard)
    prior = {s: bka.read_records([paths[s]])[0] for s in exists} if args.resume else {}
    todo = {s: sum(1 for p in mine if p["qid"] not in prior.get(s, {})) for s in stages}
    info = {"stage": label, "dataset": ds, "backbone": bb, "model": bka.model_name(mdir),
            "shard": f"{shard[0]}/{shard[1]}", "n_items": len(items), "n_shard": len(mine), "n_todo": todo,
            "row_chunk": args.row_chunk, "long_chunk": args.long_chunk, "block": args.block, "sc_k": k,
            "out": [os.path.basename(paths[s]) for s in stages], "hashes": hashes, **info_extra}
    if args.dry_run:
        print(bka.dump_ascii(dict(status="dry_run", **info)))
        return EXIT_OK
    for s in exists:
        _fix_tail(paths[s])
    import torch
    t0 = time.time()
    model, tok = load_hf(mdir)
    sess = SamplingHFSession(model)
    mem = bka._memory_hooks(torch)
    runner = Runner(ds=ds, bb=bb, model=bka.model_name(mdir), sess=sess, tok=tok, mem=mem, paths=paths, prior=prior,
                    stages=stages, plan_demo=demos[0], ext_demo=demos[1], cat_demo=demos[2], hashes=hashes,
                    reader=reader, k=k, row_chunk=args.row_chunk, long_chunk=args.long_chunk, rec_extra=rec_extra)
    with torch.inference_mode():
        rc, stopped, done = runner.run(mine, args.block, args.stop_file, f"{label} {ds} {bb}")
    print(bka.dump_ascii(dict(status="error" if rc else ("stopped" if stopped else "ok"), n_done_this_run=dict(done),
                              elapsed_s=round(time.time() - t0, 1),
                              seconds_by_stage={s: round(v, 3) for s, v in runner.seconds.items()},
                              gpu_peak_gib=runner.peak, **info)))
    return rc


# ================================================================ run（15.3、15.5 (b)(c)）
def stage_run(args) -> int:
    ds, bb = args.dataset, args.backbone
    shard = bka.parse_shard(args.shard)
    k = sc_k_of(args)
    recs = read_prep_checked(args.prep_dir, ds, args.first)
    plan_demo, ext_demo, cat_demo, hashes = k2_demos(args, ds)
    reader, reader_sha = reader_demo(args, ds)
    before = read_j1a_sha(args.out_dir)
    for suf in (".jsonl", ".summary.json"):
        key = f"prep/prep.{ds}{suf}"
        if before["files"].get(key) != kd.sha256_file(os.path.join(args.prep_dir, f"prep.{ds}{suf}")):
            raise InputError(f"prep.{ds}{suf} 的 SHA-256 与 check 记下的不同（或 check 没有记这个数据集）：停止并报告")
    mdir = bka.model_dir_checked()
    paths = {s: bka.stage_path(args.out_dir, s, ds, bb, shard) for s in RUN_STAGES}
    ns = [len(p["c2"]) for p in bka.shard_select(recs, shard)]
    return _run_job(args, label="run", ds=ds, bb=bb, shard=shard, items=recs, paths=paths, stages=RUN_STAGES,
                    demos=(plan_demo, ext_demo, cat_demo), hashes=dict(hashes, reader_demo=reader_sha), reader=reader,
                    k=k, mdir=mdir, info_extra={"first": args.first,
                                                "rows_upper_bound_total": sum(2 * n + 3 + k for n in ns)})


# ================================================================ fmt 与 fmtstats（15.4 (c)；第 2 轮的题集见 15.4 (f)，W1-1217-07）
def _clean_text(t) -> str:
    return c1m.clean(t)


def fmt_passages(ds: str, qids: Sequence[str], rows: Dict[str, dict], i: int) -> List[str]:
    """格式试跑的段落（只用 train，不碰 k1probe300）。2Wiki、HotpotQA：本题 metadata.context 的全部段落（源文件顺序，
    至多 21 段）；MuSiQue（FlashRAG 版只有支撑段）：本题金标段，再按清单顺序取后面各题的金标段（标题不重复），补到
    10 段，按种子打乱。写法同 ②：\"标题\"\\n正文（空白先合并，同 C1）。"""
    q = qids[i]
    row = rows[q]
    if ds != "musique":
        md = row.get("metadata")
        if not isinstance(md, dict):
            raise kd.StructureError(f"题 {q} 没有 metadata")
        out = [(_clean_text(t), _clean_text(x)) for t, x in kd.context_paragraphs(md, q)]
        return [tp.gold_text(t, x) for t, x in out if t and x][: k2.N_MAX]
    gold = kd.gold_paragraphs(row, ds, q) or []
    out = [(_clean_text(t), _clean_text(x)) for t, x in gold]
    seen = {normalize_answer(t) for t, _ in out}
    j = i
    while len(out) < FMT_MUSIQUE_PASSAGES:
        j = (j + 1) % len(qids)
        if j == i:
            break
        try:
            g = kd.gold_paragraphs(rows[qids[j]], ds, qids[j]) or []
        except kd.StructureError:
            g = []
        for t, x in g:
            t, x = _clean_text(t), _clean_text(x)
            n = normalize_answer(t)
            if n and x and n not in seen and len(out) < FMT_MUSIQUE_PASSAGES:
                seen.add(n)
                out.append((t, x))
    random.Random(tp.seed_of("fmt", ds, q)).shuffle(out)
    return [tp.gold_text(t, x) for t, x in out if t and x]


def eligibility_of(args, row: dict, ds: str, q: str) -> str:
    """第 11.2 节的合格条件，与建 k1probe300 同一判定 kd.probe_eligibility（"ok"、"routed"、"no_answer"、"unanswerable"、
    "missing_paragraph"、"n_gold" 等）；字段结构读不到时记 "structure"（同 tax_probe.scan_train）。"""
    try:
        return kd.probe_eligibility(row, ds, q, args.question_field, args.answers_field)
    except kd.StructureError:
        return "structure"


def _train_error(ds: str, e: Exception) -> InputError:
    return InputError(f"{ds}/train.jsonl 读不到：{e}")


def fmt_set(args, ds: str, rnd: int) -> Tuple[List[str], Dict[str, dict], dict]:
    """格式试跑第 rnd 轮的题集（15.4 (c)(f)）。返回（L, rows, info）：本轮的题是 L 的前 first 个；L 也是 MuSiQue 补段用的
    清单顺序；rows 含 L 中各题在 train 里的行；info 只有规则名、计数与哈希，不含题号与文字。
      第 1 轮（W1-1217-05）：L = k1tune100。
      第 2 轮（W1-1217-07，15.4 (f)）：先取 k1tune100 中合格的题（eligibility_of 为 ok，按清单顺序）；不足 first 题时，
        再取 train 中不在 k1probe300、k1tune100、k1screen500 里的合格题，按 hkey(SALT_TRAIN) 升序补足。够 first 题时，
        L 为 k1tune100 中合格的全部题（MuSiQue 的题都合格时，L 与第 1 轮的相同），否则 L 为补足后的 first 题。挑题只依据
        冻结路由与合格条件，以及与三份清单不重叠；不看准确率、覆盖率、段落、题目与生成文字。
        train 只读一遍：清单之外的题先算 hkey，用有界堆只留 hkey 最小的 first 个合格题；堆满后 hkey 不小于堆中最大者的
        题不再判合格（结果与“全部判合格、排序后取前 first 个”相同，单测按后者核对）。"""
    first = args.first
    tune = tp.read_list_checked(args, ds, "k1tune100")
    tune_set = set(tune)
    path = tp.train_path(args, ds)
    rows: Dict[str, dict] = {}
    if rnd == 1:
        try:
            for row in kd.iter_jsonl(path):
                if isinstance(row, dict) and str(row.get(args.id_field)) in tune_set:
                    rows[str(row[args.id_field])] = row
        except (OSError, kd.StructureError) as e:
            raise _train_error(ds, e) from e
    else:
        probe_set = set(tp.read_list_checked(args, ds, "k1probe300"))
        excl = tune_set | probe_set | set(tp.read_list_checked(args, ds, "k1screen500"))
        heap: List[Tuple[int, str]] = []          # (−hkey, 题号)：清单之外 hkey 最小的 first 个合格题
        cand: Dict[str, dict] = {}                # 堆中各题的行
        probe_text, seen = set(), set()
        try:
            for row in kd.iter_jsonl(path):
                if not isinstance(row, dict) or args.id_field not in row:
                    raise InputError(f"{ds}/train.jsonl 有行缺少 {args.id_field} 字段")
                q = str(row[args.id_field])
                if q in seen:
                    raise InputError(f"{ds}/train.jsonl 中题号 {q} 重复")
                seen.add(q)
                if q in tune_set:
                    rows[q] = row
                elif q in probe_set:
                    probe_text.add(normalize_answer(str(row.get(args.question_field) or "")))
                elif q not in excl:
                    key = kd.hkey(kd.SALT_TRAIN, ds, q)
                    if len(heap) >= first and key >= -heap[0][0]:
                        continue
                    if eligibility_of(args, row, ds, q) != "ok":
                        continue
                    cand[q] = row
                    if len(heap) < first:
                        heapq.heappush(heap, (-key, q))
                    else:
                        cand.pop(heapq.heapreplace(heap, (-key, q))[1])
        except (OSError, kd.StructureError) as e:
            raise _train_error(ds, e) from e
    miss = [q for q in tune if q not in rows]
    if miss:
        raise InputError(f"{ds}：k1tune100 中 {len(miss)} 题在 train 里找不到")
    if rnd == 1:
        L = tune
        info = {"rule": FMT_SET_RULES[1], "registered": FMT_SET_TASKS[1],
                "source": {"k1tune100": min(first, len(L)), "outside_lists": 0}}
    else:
        why = {q: eligibility_of(args, rows[q], ds, q) for q in tune}
        e_tune = [q for q in tune if why[q] == "ok"]
        tail = [q for _, q in sorted((-nk, q) for nk, q in heap)]          # hkey 升序
        need = max(0, first - len(e_tune))
        if len(tail) < need:
            raise InputError(f"{ds}：合格题不足 {first} 个（k1tune100 中 {len(e_tune)} 个，三份 train 清单之外 "
                             f"{len(tail)} 个）：停止并报告")
        L = e_tune + tail[:need] if need else e_tune
        rows.update({q: cand[q] for q in tail[:need]})
        round1 = set(tune[:first])
        info = {"rule": FMT_SET_RULES[2], "registered": FMT_SET_TASKS[2],
                "source": {"k1tune100": first - need, "outside_lists": need},
                "k1tune100_eligibility": dict(Counter(why.values())),
                "n_overlap_round1": sum(1 for q in L[:first] if q in round1),
                "n_question_text_in_k1probe300_report_only": sum(
                    1 for q in L[:first] if normalize_answer(str(rows[q].get(args.question_field) or "")) in probe_text)}
    chosen = L[:first]
    info.update(n=len(chosen), sha256=hashlib.sha256(kd.list_bytes(chosen)).hexdigest())
    return L, rows, info


def fmt_build(ds: str, L: Sequence[str], rows: Dict[str, dict], first: int, question_field: str
              ) -> Tuple[List[dict], dict]:
    """L 的前 first 题：问题与段落（fmt_passages）。题面为空、结构读不到或没有段落的题跳过并计数。"""
    items, skipped = [], Counter()
    for i, q in enumerate(L[:first]):
        question = rows[q].get(question_field)
        if not isinstance(question, str) or not question.strip():
            skipped["question"] += 1
            continue
        try:
            ps = fmt_passages(ds, L, rows, i)
        except kd.StructureError:
            skipped["structure"] += 1
            continue
        if not ps:
            skipped["no_passages"] += 1
            continue
        items.append({"dataset": ds, "qid": q, "question": question, "c2": ps})
    meta = {"n_list": len(L), "n_first": min(first, len(L)), "n_items": len(items),
            "skipped": dict(skipped), "passages_per_question": _dist(len(x["c2"]) for x in items)}
    return items, meta


def fmt_items(args, ds: str) -> Tuple[List[dict], dict]:
    """本轮（args.round）的题与段落。第 2 轮的题都合格，不应有题被跳过；有则报错停下，不跳过（15.4 (f)）。"""
    L, rows, info = fmt_set(args, ds, args.round)
    items, meta = fmt_build(ds, L, rows, args.first, args.question_field)
    if args.round == 2 and meta["skipped"]:
        raise InputError(f"{ds}：第 2 轮的题集里有题建不出问题或段落（{meta['skipped']}）：合格题不应如此，停止并报告")
    return items, dict(meta, set=info)


def stage_fmt(args) -> int:
    ds, bb = args.dataset, args.backbone
    shard = bka.parse_shard(args.shard)
    items, meta = fmt_items(args, ds)
    plan_demo, ext_demo, cat_demo, hashes = k2_demos(args, ds)
    mdir = bka.model_dir_checked()
    paths = {s: bka.stage_path(args.out_dir, f"fmt.r{args.round}.{s}", ds, bb, shard) for s in FMT_STAGES}
    fs = meta["set"]
    return _run_job(args, label=f"fmt r{args.round}", ds=ds, bb=bb, shard=shard, items=items, paths=paths,
                    stages=FMT_STAGES, demos=(plan_demo, ext_demo, cat_demo), hashes=hashes, reader=None, k=None,
                    mdir=mdir, info_extra={"round": args.round, **meta},
                    rec_extra={"fmt_set": {"rule": fs["rule"], "sha256": fs["sha256"], "n": fs["n"]}})


def _merge_counts(dst: dict, src: dict) -> dict:
    for key, v in src.items():
        if isinstance(v, dict):
            _merge_counts(dst.setdefault(key, {}), v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            dst[key] = dst.get(key, 0) + v
    return dst


def fmt_counts(recs: Dict[str, Dict[str, dict]]) -> dict:
    plan = recs[PLAN]
    out = {"n": len(plan), "n_plan_ok": sum(1 for r in plan.values() if r.get("plan_ok")),
           "plan_reasons": dict(Counter(str(r.get("plan_reason")) for r in plan.values()))}
    for stage, numbered in ((EXT, False), (CAT, True)):
        c: Counter = Counter()
        for r in recs[stage].values():
            for row in r.get("rows", []):
                _, cnt = k2.parse_rows(row["text"], numbered=numbered)
                c.update(cnt)
                c["n_outputs"] += 1
                c["n_empty"] += int(cnt["n_lines"] == 0)
                c["n_hit_cap"] += int(row.get("stop") == "max_tokens")
            c["n_kept"] += int(r.get("n_kept") or 0)
        out[stage] = {key: int(c.get(key, 0)) for key in ("n_outputs", "n_lines", "n_none", "n_rows", "n_bad",
                                                        "n_empty", "n_hit_cap", "n_kept")}
    return out


def fmt_rates(c: dict) -> dict:
    out = {"plan_valid_rate": _rate(c["n_plan_ok"], c["n"])}
    for stage, key in ((EXT, "extract"), (CAT, "cat")):
        s = c[stage]
        out[f"{key}_format_rate"] = _rate(s["n_none"] + s["n_rows"], s["n_lines"] + s["n_empty"])
        out[f"{key}_kept_share_report_only"] = _rate(s["n_kept"], s["n_rows"])
        out[f"{key}_hit_cap_share_report_only"] = _rate(s["n_hit_cap"], s["n_outputs"])
    return out


def fmt_decision(rnd: int, rates_by_bb: Dict[str, dict], prev_plan_min: Optional[float]) -> dict:
    """15.4 (c)（W1-1217-05 定）。第 1 轮：两个骨干的计划有效率都 ≥ 0.80、逐页抽取格式合规率都 ≥ 0.90 时 freeze（冻结
    示例，进冒烟），否则 revise（B 只按本摘要的格式计数改一次示例或指令措辞，登记 SHA-256 与理由，做第 2 轮）。
    第 2 轮：两个骨干中较低的计划有效率 < 0.50 时 stop（停下回报，不进冒烟）；否则冻结两轮中较低计划有效率更高的那一轮
    的示例（相同取第 2 轮）。准确率与覆盖率不算，也不看。"""
    pv = [rates_by_bb[bb]["plan_valid_rate"] or 0.0 for bb in rates_by_bb]
    ef = [rates_by_bb[bb]["extract_format_rate"] or 0.0 for bb in rates_by_bb]
    pmin, fmin = (min(pv) if pv else 0.0), (min(ef) if ef else 0.0)
    if rnd == 1:
        d = "freeze" if (pmin >= FMT_PLAN_MIN - EPS and fmin >= FMT_FORMAT_MIN - EPS) else "revise"
    elif pmin < FMT_STOP_PLAN - EPS:
        d = "stop"
    elif prev_plan_min is not None and prev_plan_min > pmin + EPS:
        d = "freeze_round1"
    else:
        d = "freeze_round2"
    return {"decision": d, "plan_valid_min": pmin, "extract_format_min": fmin, "prev_round_plan_valid_min": prev_plan_min}


def round2_set_of(ds: str, bb: str, recs: Dict[str, Dict[str, dict]], prev: Optional[dict]) -> dict:
    """第 2 轮（15.4 (f)）的实现检查：每条记录都带 fmt_set，规则为 eligible_first，三个臂与两个骨干只有一种，题数与
    记录相同。W1-1217-07 之前的代码不写 fmt_set，用它跑的第 2 轮在这里报错。"""
    got = {json.dumps(x.get("fmt_set"), sort_keys=True) for s in FMT_STAGES for x in recs[s].values()}
    fs = json.loads(got.pop()) if len(got) == 1 else None
    if (not isinstance(fs, dict) or fs.get("rule") != FMT_SET_RULES[2] or fs.get("n") != len(recs[PLAN])
            or (prev is not None and fs != prev)):
        raise InputError(f"格式试跑第 2 轮 {ds}/{bb} 的记录不是用 15.4 (f) 的同一题集跑的（fmt_set 缺失、规则不符、不止一种"
                         f"或题数不符；W1-1217-07 之前的代码不写 fmt_set）：停止并报告")
    return fs


def stage_fmtstats(args) -> int:
    dss, bbs = _uniq(args.datasets), _uniq(args.backbones)
    r = args.round
    spath = os.path.join(args.out_dir, f"fmt.r{r}.summary.json")
    if os.path.exists(spath) and not args.dry_run:
        raise InputError(f"fmt.r{r}.summary.json 已存在：不覆盖")
    cells, pooled, hashes, sets = [], {}, set(), {}
    for ds in dss:
        for bb in bbs:
            recs = {s: bka.read_records(bka.stage_files(args.out_dir, f"fmt.r{r}.{s}", ds, bb))[0] for s in FMT_STAGES}
            if not recs[PLAN] or any(set(recs[s]) != set(recs[PLAN]) for s in FMT_STAGES):
                raise InputError(f"格式试跑第 {r} 轮 {ds}/{bb} 不齐（三个臂的题不一致或没有结果）：先跑完")
            for s in FMT_STAGES:
                hashes.update(json.dumps(x.get("hashes"), sort_keys=True) for x in recs[s].values())
            if r == 2:
                sets[ds] = round2_set_of(ds, bb, recs, sets.get(ds))
            c = fmt_counts(recs)
            cells.append({"dataset": ds, "backbone": bb, "counts": c, "rates": fmt_rates(c)})
            _merge_counts(pooled.setdefault(bb, {}), c)
    if len(hashes) != 1:
        raise InputError(f"格式试跑第 {r} 轮的记录用了 {len(hashes)} 种示例：不同轮或改过示例的结果混在一起，停止并报告")
    rates_by_bb = {bb: fmt_rates(pooled[bb]) for bb in bbs}
    prev = None
    if r == 2:
        p1 = os.path.join(args.out_dir, "fmt.r1.summary.json")
        if os.path.isfile(p1):
            prev = (_read_json(p1, "fmt.r1.summary.json").get("decision") or {}).get("plan_valid_min")
    summary = {"status": "ok", "stage": "fmtstats", "guide": "15.4c", "task": TASK, "round": r, "datasets": dss,
               "backbones": bbs, "hashes": json.loads(hashes.pop()),
               "thresholds": {"plan_min": FMT_PLAN_MIN, "format_min": FMT_FORMAT_MIN, "stop_plan": FMT_STOP_PLAN},
               "per_backbone": {bb: {"counts": pooled[bb], "rates": rates_by_bb[bb]} for bb in bbs}, "cells": cells,
               "decision": fmt_decision(r, rates_by_bb, prev)}
    if r == 2:
        # 15.4 (f)：两轮的题集不同（第 1 轮 k1tune100 的前 30 题）。第 1 轮较低的计划有效率低于 0.50 时，第 2 轮只要不判
        # stop，就必然判 freeze_round2；比较规则（fmt_decision）不改。这里只记下两轮各自的题集规则与第 2 轮的哈希。
        summary["sets"] = {"round1_rule": FMT_SET_RULES[1], "round2": sets}
    if not args.dry_run:
        bka.write_atomic(spath, bka.dump_ascii(summary))
    print(bka.dump_ascii(summary))
    return EXIT_OK


# ================================================================ fmtsets（15.4 (e)；W1-1217-06 加，W1-1217-07 加 --round；CPU，只报告）
FMTSETS_TASK = "W1-1217-06"


def fmt_eligibility(args, ds: str) -> Tuple[List[str], Dict[str, str], dict, dict]:
    """第 args.round 轮的格式试跑题（fmt_set 的前 first 题，顺序同 fmt_items）按第 11.2 节的合格条件分类（eligibility_of，
    与建 k1probe300 同一判定）。返回（这些题号, 题号 → 原因, 题集的 info, 建段落的计数）。"""
    L, rows, info = fmt_set(args, ds, args.round)
    qids = L[: args.first]
    _, meta = fmt_build(ds, L, rows, args.first, args.question_field)
    return qids, {q: eligibility_of(args, rows[q], ds, q) for q in qids}, info, meta


def stage_fmtsets(args) -> int:
    """15.4 (e)(f)：每个数据集，第 --round 轮的格式试跑题（第 1 轮 k1tune100 的前 first 题；第 2 轮 15.4 (f) 的题集）按
    合格条件的分类计数，题集的来源、哈希与段数；out-dir 里已有该轮某骨干的计划结果时，另给（合格原因 → 计划无效原因 →
    题数）的交叉计数（没有这一题的记录时记 "absent"）。只读、只打印，不写文件；输出只有计数与哈希，不含题号与文字。"""
    dss, bbs = _uniq(args.datasets), _uniq(args.backbones)
    r = args.round
    out = {"status": "ok", "stage": "fmtsets", "guide": "15.4e", "task": FMTSETS_TASK, "round": r, "first": args.first,
           "datasets": {}}
    for ds in dss:
        qids, why, info, meta = fmt_eligibility(args, ds)
        cell = {"n": len(qids), "eligibility": dict(Counter(why.values())), "set": info,
                "n_items": meta["n_items"], "skipped": meta["skipped"],
                "passages_per_question": meta["passages_per_question"], "rounds": {}}
        per_bb = {}
        for bb in bbs:
            files = bka.stage_files(args.out_dir, f"fmt.r{r}.{PLAN}", ds, bb)
            if not files:
                continue
            recs = bka.read_records(files)[0]
            tab: Dict[str, Counter] = {}
            for q in qids:
                reason = str(recs[q].get("plan_reason")) if q in recs else "absent"
                tab.setdefault(why[q], Counter())[reason] += 1
            per_bb[bb] = {e: dict(c) for e, c in tab.items()}
        if per_bb:
            cell["rounds"][str(r)] = per_bb
        out["datasets"][ds] = cell
    print(bka.dump_ascii(out))
    return EXIT_OK


# ================================================================ sck（15.5 (b)）
def _tokens(rec: dict) -> int:
    return sum(int(r.get("n_prompt") or 0) + int(r.get("n_tokens") or 0) for r in rec.get("rows", []))


def stage_sck(args) -> int:
    """冒烟之后：五个数（题数、每题秒数、外推 GPU 小时、单进程显存峰值、各臂每题秒数）与 sc 的 k。冒烟与正式运行同一
    四卡布局，所以外推 = 每个（题, 骨干）的平均秒数 × 1,796 ÷ 3,600（不再乘单卡到四卡的系数）；k > 5 时加上多出的 sc 行。
    k 取“按耗时”与“按 token 数（提示 + 生成）”两条规则中较大的一个（W1-1217-05 定，对对照臂更保守）。"""
    dss, bbs = _uniq(args.datasets), _uniq(args.backbones)
    path = os.path.join(args.out_dir, SC_K_FILE)
    if os.path.exists(path) and not args.dry_run:
        raise InputError(f"{SC_K_FILE} 已存在：不覆盖")
    secs: Dict[str, List[float]] = {s: [] for s in RUN_STAGES}
    tok_k2, tok_sc, peaks, kseen = [], [], [], set()
    for ds in dss:
        for bb in bbs:
            recs = {s: bka.read_records(bka.stage_files(args.out_dir, s, ds, bb))[0] for s in RUN_STAGES}
            qs = set(recs[PLAN])
            if not qs or any(set(recs[s]) != qs for s in RUN_STAGES):
                raise InputError(f"冒烟 {ds}/{bb} 不齐（六个臂的题不一致或没有结果）：先跑完")
            for q in sorted(qs):
                for s in RUN_STAGES:
                    secs[s].append(float(recs[s][q].get("seconds") or 0.0))
                    if recs[s][q].get("gpu_peak_gib") is not None:
                        peaks.append(float(recs[s][q]["gpu_peak_gib"]))
                tok_k2.append(_tokens(recs[PLAN][q]) + _tokens(recs[EXT][q]))
                tok_sc.append(_tokens(recs[SC][q]))
                kseen.add(recs[SC][q].get("k"))
    if kseen != {SC_K0}:
        raise InputError(f"冒烟的 sc 应为 {SC_K0} 行，记录里是 {sorted(map(str, kseen))}")
    n = len(secs[PLAN])
    per_arm = {s: _mean(secs[s]) for s in RUN_STAGES}
    per_pair = sum(per_arm[s] or 0.0 for s in RUN_STAGES)
    t_k2, t_sc = (per_arm[PLAN] or 0.0) + (per_arm[EXT] or 0.0), per_arm[SC]
    c_k2, c_sc = _mean(tok_k2), _mean(tok_sc)
    k_time, k_tok = ks.sc_k_rule(t_k2, t_sc), ks.sc_k_rule(c_k2, c_sc)
    k = max(x for x in (k_time, k_tok, SC_K0) if x is not None)
    gpu_h = per_pair * N_PAIRS_FULL / 3600.0
    gpu_h_k = (per_pair + (k - SC_K0) * (t_sc or 0.0) / SC_K0) * N_PAIRS_FULL / 3600.0
    peak = max(peaks) if peaks else None
    stop = False  # 不设时间或 GPU 小时上限：外推值只报告，不影响运行
    res = {"status": "stop" if stop else "ok", "stage": "sck", "guide": "15.5b", "task": TASK,
           "n_pairs": n, "seconds_per_pair": per_pair, "gpu_hours_extrapolated_k5": gpu_h,
           "gpu_hours_extrapolated_with_k": gpu_h_k, "gpu_peak_gib_single_process": peak,
           "seconds_per_pair_by_arm": per_arm, "T_k2_seconds": t_k2, "T_sc5_seconds": t_sc,
           "C_k2_tokens": c_k2, "C_sc5_tokens": c_sc, "k_by_time": k_time, "k_by_tokens": k_tok, "k": k,
           "stop": stop,
           "one_process_per_gpu": peak is not None and peak > ONE_PROC_GIB + EPS, "one_process_line_gib": ONE_PROC_GIB}
    if not args.dry_run:
        bka.write_atomic(path, bka.dump_ascii(res))
    print(bka.dump_ascii(res))
    return EXIT_OK


# ================================================================ stats（15.6）
def _votes_pick(p: dict, ds: str, rows: Sequence[dict], norm_c2: Sequence[str], idx_of, weight_of) -> Optional[int]:
    """计票同第 11.4 节 (f)（与 tax_probe.question_result 同一写法）：有效票要求答案作为整词序列出现在该行读的段里；
    yes / no 票要求该行的段覆盖至少 2 个锚点；唯一最高票胜出；并列或没有有效票时返回 None（退回 ②）。"""
    votes = []
    for r in rows:
        idx = idx_of(r["j"])
        ctx = " ".join(norm_c2[i] for i in idx)
        mask = 0
        for i in idx:
            mask |= p["anchor_masks"][i]
        ans = vt.vote_answer(r["text"], ds)
        votes.append(vt.Vote(row=len(votes), answer=ans, weight=weight_of(r["j"]),
                             valid=vt.is_valid(ans, ctx, bin(mask).count("1"))))
    return vt.decide(votes)


def audit_values(res, kept, passages: Sequence[str], rels: Sequence[str], plan, question: str) -> bool:
    """15.6 的实现检查：凡进入连接或答案的值，都要能在核验后留下的行里找到，并且对其来源段再做一遍 (c) 的核验也通过；
    输出的答案要么是 Return 那一步的值，要么（算子）是问题原文里的实体。"""
    rn = [normalize_answer(r) for r in rels]
    for v in (res.values or {}).values():
        ok = False
        for i, rows in enumerate(kept):
            for row in rows:
                if row.value == v and k2.verify_rows([(row.subject, row.relation, row.value)], passages[i], rn)[0]:
                    ok = True
                    break
            if ok:
                break
        if not ok:
            return False
    if res.outcome == k2.OUT_ANSWER:
        if plan.op is None:
            return res.answer == (res.values or {}).get(plan.ret[0])
        return k2.question_span(res.answer, question) is not None
    return True


def question_j1b(p: dict, ds: str, j1a: dict, rr: Dict[str, dict], k2_reg: Dict[str, str]) -> dict:
    """一个（题, 骨干）：十个臂的计分、过程量与实现检查（bad 列出不通过的项）。rr：六个臂的 run 记录。"""
    golds, q, c2 = p["golden_answers"], p["question"], p["c2"]
    n = len(c2)
    bad: List[str] = []
    for s in K2_STAGES:
        h = rr[s].get("hashes") or {}
        if {key: h.get(key) for key in k2_reg} != k2_reg:
            bad.append("hashes")
            break
    prow = rr[PLAN]["rows"]
    if len(prow) != 1:
        bad.append("rows_plan")
    plan, why = k2.parse_plan(prow[0]["text"] if prow else "", q)
    valid = plan is not None
    if rr[PLAN].get("plan_ok") != valid:
        bad.append("reverify_plan")
    erows, crows, srows, irows, frows = (rr[EXT]["rows"], rr[CAT]["rows"], rr[SC]["rows"], rr[ISO]["rows"],
                                         rr[FREE]["rows"])
    k = rr[SC].get("k")
    if [r["j"] for r in erows] != (list(range(n)) if valid else []):
        bad.append("rows_ext")
    if len(crows) != (1 if valid else 0):
        bad.append("rows_cat")
    if not isinstance(k, int) or [r["j"] for r in srows] != list(range(k)):
        bad.append("rows_sc")
    if [r["j"] for r in irows] != list(range(n)):
        bad.append("rows_iso")
    rels = plan.relations() if valid else []
    kept = [[] for _ in c2]
    cnt = cnt_c = None
    per_passage: List[dict] = []
    if valid and "rows_ext" not in bad:
        kept, cnt = k2.verify_isolated([r["text"] for r in erows], c2, rels)
        per_passage = [k2.parse_rows(r["text"])[1] for r in erows]
        res = k2.evaluate(plan, kept, q)
        if not audit_values(res, kept, c2, rels, plan, q):
            bad.append("audit_k2")
    else:
        res = k2.Result(k2.OUT_PLAN_INVALID)
    if (rr[EXT].get("k2") or {}) != {"outcome": res.outcome, "answer": res.answer}:
        bad.append("reverify_k2")
    if valid and crows:
        kept_c, cnt_c = k2.verify_concatenated(crows[0]["text"], c2, rels)
        res_c = k2.evaluate(plan, kept_c, q)
        if not audit_values(res_c, kept_c, c2, rels, plan, q):
            bad.append("audit_k2cat")
    else:
        res_c = k2.Result(k2.OUT_PLAN_INVALID)
    if (rr[CAT].get("k2cat") or {}) != {"outcome": res_c.outcome, "answer": res_c.answer}:
        bad.append("reverify_k2cat")
    pieces = k2.free_pieces(kept, c2) if valid else []
    read = valid and bool(pieces)
    if len(frows) != (1 if read else 0) or bool(rr[FREE].get("read")) != read:
        bad.append("rows_free")
    elif read and rr[FREE].get("pieces_sha256") != k2.pieces_sha256(pieces):
        bad.append("reverify_free")
    c2_text = j1a["c2_text"]
    t_k2 = k2.answer_text(res.answer) if res.outcome == k2.OUT_ANSWER else c2_text
    t_cat = k2.answer_text(res_c.answer) if res_c.outcome == k2.OUT_ANSWER else c2_text
    t_free = frows[0]["text"] if (read and len(frows) == 1) else c2_text
    norm_c2 = [normalize_answer(t) for t in c2]
    all_idx = list(range(n))
    pick_sc = _votes_pick(p, ds, srows, norm_c2, lambda j: all_idx, lambda j: 1.0)
    pick_iso = _votes_pick(p, ds, irows, norm_c2, lambda j: [j], lambda j: p["iso_w"][j])
    t_sc = srows[pick_sc]["text"] if pick_sc is not None else c2_text
    t_iso = irows[pick_iso]["text"] if pick_iso is not None else c2_text
    scores = dict(j1a["res"])
    for a, t in (("k2", t_k2), ("k2cat", t_cat), ("k2free", t_free), ("sc", t_sc), ("iso", t_iso)):
        scores[a] = tp._score(t, golds, ds)
    sc5 = None
    if isinstance(k, int) and k > SC_K0:
        pk5 = _votes_pick(p, ds, srows[:SC_K0], norm_c2, lambda j: all_idx, lambda j: 1.0)
        sc5 = tp._score(srows[pk5]["text"] if pk5 is not None else c2_text, golds, ds)
    gold_idx = [i for i, g in enumerate(p["c2_gold"]) if g]
    neg_idx = [i for i, g in enumerate(p["c2_gold"]) if not g]
    kind, _ = answer_kind(golds, q)
    gnorm = {normalize_answer(a) for a in golds}
    diag = {
        "n": n, "n_gold": p.get("n_gold"), "plan_ok": valid, "plan_reason": why,
        "n_steps": len(plan.steps) if valid else 0, "op": (plan.op or "return") if valid else None,
        "n_relations": len(rels), "k2_outcome": res.outcome, "k2cat_outcome": res_c.outcome,
        "k2_counts": cnt, "k2cat_counts": cnt_c, "k2cat_hit_cap": bool(rr[CAT].get("hit_cap")),
        "k2free_read": read, "n_pieces": len(pieces),
        "nonnone_gold": sum(1 for i in gold_idx if per_passage and per_passage[i]["n_rows"] > 0),
        "nonnone_neg": sum(1 for i in neg_idx if per_passage and per_passage[i]["n_rows"] > 0),
        "kept_gold": sum(1 for i in gold_idx if kept[i]), "kept_neg": sum(1 for i in neg_idx if kept[i]),
        "n_gold_passages": len(gold_idx), "n_neg_passages": len(neg_idx), "answer_kind": kind,
        "gold_value_extracted": (any(row.vn in gnorm for i in gold_idx for row in kept[i]) if valid else None),
        "sc_k": k, "sc_fallback": pick_sc is None, "iso_fallback": pick_iso is None,
        "seconds": {s: float(rr[s].get("seconds") or 0.0) for s in RUN_STAGES},
        "tokens": {s: _tokens(rr[s]) for s in RUN_STAGES},
        "marker_multi": {s: sum(1 for r in rr[s]["rows"] if r["text"].count(ANSWER_MARKER) >= 2) for s in READER_STAGES},
        "reader_rows": {s: len(rr[s]["rows"]) for s in READER_STAGES},
    }
    return {"res": scores, "sc5": sc5, "diag": diag, "bad": bad,
            "reader_sha": {s: (rr[s].get("hashes") or {}).get("reader_demo") for s in READER_STAGES}}


def _process(rows: Sequence[dict], key: str) -> dict:
    """只报告：k2（key = k2）或 k2cat（key = k2cat）的过程量。"""
    n = len(rows)
    valid = [r for r in rows if r["plan_ok"]]
    out = {"n_pairs": n, "coverage": _rate(sum(1 for r in rows if r[f"{key}_outcome"] == k2.OUT_ANSWER), n),
           "outcomes": dict(Counter(r[f"{key}_outcome"] for r in rows))}
    tot: Counter = Counter()
    drop: Counter = Counter()
    n_pass = 0
    for r in valid:
        c = r[f"{key}_counts"]
        if c:
            tot.update({x: c[x] for x in ("n_lines", "n_none", "n_rows", "n_bad", "n_kept")})
            drop.update(c["dropped"])
            n_pass += r["n"]
    out["rows_kept_per_passage"] = _rate(tot["n_kept"], n_pass)
    out["format_bad_share"] = _rate(tot["n_bad"], tot["n_lines"])
    out["drop_share_of_rows"] = {x: _rate(drop[x], tot["n_rows"]) for x in k2.DROP_REASONS}
    return out


def stage_stats(args) -> int:
    dss, bbs = _uniq(args.datasets), _uniq(args.backbones)
    spath = os.path.join(args.out_dir, SUMMARY)
    if os.path.exists(spath) and not args.dry_run:
        raise InputError(f"{SUMMARY} 已存在：不覆盖（每一步只完整运行一次；查看请加 --dry-run）")
    cur, reg = k2_hashes(args)
    before = read_j1a_sha(args.out_dir)
    after = hash_files(j1a_files(args, dss, bbs))
    hash_ok = after == before["files"]
    full = (args.first is None and set(dss) == set(DATASETS) and set(bbs) == set(BACKBONES)
            and args.boot == st.BOOT_B)
    strata, exports, incomplete, all_q = {}, {}, [], []
    bad_all: Counter = Counter()
    j1a_c: Counter = Counter()
    n_j1a, sums_j1a = 0, {}
    sc5_sums: Dict[str, float] = {}
    n_sc5 = 0
    reader_sha: Dict[str, set] = {}
    for ds in dss:
        recs = read_prep_checked(args.prep_dir, ds, args.first)
        qset = {p["qid"] for p in recs}
        ej = {p["qid"]: c2_exact_joinable(p, ds) for p in recs}
        per_q: Dict[str, List[dict]] = {}
        for bb in bbs:
            j1a, c = j1a_cell(args, ds, recs, bb)
            j1a_c.update(c)
            runs = {s: bka.read_records(bka.stage_files(args.out_dir, s, ds, bb))[0] for s in RUN_STAGES}
            extra = sorted({q for s in RUN_STAGES for q in runs[s]} - qset)
            if extra:
                bad_all["question_set"] += len(extra)
            miss = [p["qid"] for p in recs if p["qid"] not in j1a or any(p["qid"] not in runs[s] for s in RUN_STAGES)]
            if miss and not args.allow_incomplete:
                raise InputError(f"{ds}/{bb} 缺 {len(miss)} 题（J1a 或 J1b 的某个臂；运行中查看部分结果时加 --allow-incomplete）")
            if miss:
                incomplete.append(f"{ds}/{bb} missing {len(miss)}")
            for p in recs:
                qid = p["qid"]
                if qid in miss:
                    continue
                qr = question_j1b(p, ds, j1a[qid], {s: runs[s][qid] for s in RUN_STAGES}, reg)
                bad_all.update(qr["bad"])
                for s, h in qr["reader_sha"].items():
                    reader_sha.setdefault(ds, set()).add(h)
                d = dict(qr["diag"], exact_joinable=ej[qid])
                per_q.setdefault(qid, []).append(qr["res"])
                all_q.append((ds, bb, qr["res"], d))
                if qr["sc5"] is not None:
                    n_sc5 += 1
                    for m, v in qr["sc5"].items():
                        sc5_sums[m] = sc5_sums.get(m, 0.0) + v
                exports.setdefault((ds, bb), []).append({"qid": qid, **d, **{a: qr["res"][a] for a in ks.ARMS}})
        units = []
        for qid in [p["qid"] for p in recs]:
            if qid in per_q:
                u = st.unit_sums(per_q[qid], arms=ks.ARMS)
                units.append(u)
                n, s = st.unit_sums(per_q[qid], arms=st.H1_ARMS)
                n_j1a += n
                for key, v in s.items():
                    sums_j1a[key] = sums_j1a.get(key, 0.0) + v
        strata[ds] = units
    full = full and not incomplete
    n_all, sums_all = st.aggregate([u for s in strata.values() for u in s])
    blocks = {m: ks.block(n_all, sums_all, m) for m in st.DIRECTION_METRICS}
    boot = ks.bootstrap(strata, "em", B=args.boot) if n_all else {}
    lo = (boot.get("rho_k2") or {}).get("lo") if boot else None
    cov = _rate(sum(1 for _, _, _, d in all_q if d["k2_outcome"] == k2.OUT_ANSWER), len(all_q))
    checks = ks.t2_checks(blocks["em"], blocks["contain"], lo, cov)
    consistent = st.direction_consistent(blocks)
    impl = {
        "j1a_recompute_ok": (j1a_c["numeric_mismatch"] == 0 and j1a_c["rows_bad"] == 0
                             and (j1a_summary_ok(args, n_j1a, sums_j1a) if full else True)),
        "j1a_hash_unchanged": hash_ok,
        "question_set_same": bad_all["question_set"] == 0 and (n_all == N_PAIRS_FULL if full else True),
        "rows_match_plan": not any(bad_all[x] for x in ("rows_plan", "rows_ext", "rows_cat", "rows_sc", "rows_iso",
                                                         "rows_free")),
        "reverify_ok": not any(bad_all[x] for x in ("reverify_plan", "reverify_k2", "reverify_k2cat", "reverify_free",
                                                     "audit_k2", "audit_k2cat")),
        "demos_registered": cur == reg and bad_all["hashes"] == 0,
        "reader_demo_uniform": all(len(v) == 1 for v in reader_sha.values()),
        "sc_k_uniform": len({d["sc_k"] for _, _, _, d in all_q}) <= 1,
        "direction_consistent": consistent if full else True,
    }
    if not all(impl.values()):
        verdict = {"verdict": "implementation_check_failed", "failed": [k for k, v in impl.items() if not v]}
    elif not full:
        verdict = {"verdict": "not_evaluated", "reason": "partial run (--first, a subset, or incomplete run)"}
    else:
        verdict = ks.t2_verdict(checks)
    cells = []
    for ds in dss:
        n, s = st.aggregate(strata[ds])
        cells.append({"dataset": ds, "n_pairs": n, "em": ks.block(n, s, "em"), "contain": ks.block(n, s, "contain")})
    per_bb = {}
    for bb in bbs:
        rows = [r for _, b, r, _ in all_q if b == bb]
        n, s = st.unit_sums(rows, arms=ks.ARMS) if rows else (0, {})
        per_bb[bb] = {"n": n, "em": ks.block(n, s, "em"), "contain": ks.block(n, s, "contain")}
    ds_rows = [d for _, _, _, d in all_q]
    tot = len(ds_rows)
    rep: dict = {"n_pairs": tot}
    if tot:
        valid = [d for d in ds_rows if d["plan_ok"]]
        rep["plan_valid_rate"] = _rate(len(valid), tot)
        rep["plan_reasons"] = dict(Counter(d["plan_reason"] for d in ds_rows))
        rep["plan_steps"] = dict(Counter(str(d["n_steps"]) for d in valid))
        rep["plan_ops"] = dict(Counter(d["op"] for d in valid))
        rep["k2"] = _process(ds_rows, "k2")
        rep["k2cat"] = _process(ds_rows, "k2cat")
        rep["k2cat_hit_cap_share"] = _rate(sum(1 for d in valid if d["k2cat_hit_cap"]), len(valid))
        cov_rows = [(r, d) for _, _, r, d in all_q if d["k2_outcome"] == k2.OUT_ANSWER]
        rep["covered_paired_em"] = {"n": len(cov_rows), "k2": _mean([r["k2"]["em"] for r, _ in cov_rows]),
                                    "c2": _mean([r["c2"]["em"] for r, _ in cov_rows])}
        rep["nonnone_rate_gold"] = _rate(sum(d["nonnone_gold"] for d in valid), sum(d["n_gold_passages"] for d in valid))
        rep["nonnone_rate_neg"] = _rate(sum(d["nonnone_neg"] for d in valid), sum(d["n_neg_passages"] for d in valid))
        rep["kept_rate_gold"] = _rate(sum(d["kept_gold"] for d in valid), sum(d["n_gold_passages"] for d in valid))
        rep["kept_rate_neg"] = _rate(sum(d["kept_neg"] for d in valid), sum(d["n_neg_passages"] for d in valid))
        ent = [d for d in valid if d["answer_kind"] == "entity"]
        rep["entity_gold_value_extracted"] = {"n": len(ent), "share": _rate(sum(1 for d in ent
                                                                                if d["gold_value_extracted"]), len(ent))}
        rep["exact_joinable_c2"] = _rate(sum(1 for d in ds_rows if d["exact_joinable"]), tot)
        rep["exact_joinable_x_k2_answered"] = {
            f"ej_{int(a)}_ans_{int(b)}": sum(1 for d in ds_rows if d["exact_joinable"] == a
                                             and (d["k2_outcome"] == k2.OUT_ANSWER) == b)
            for a in (True, False) for b in (True, False)}
        rep["seconds_per_pair"] = {s: _mean([d["seconds"][s] for d in ds_rows]) for s in RUN_STAGES}
        rep["tokens_per_pair"] = {s: _mean([d["tokens"][s] for d in ds_rows]) for s in RUN_STAGES}
        sp, tk = rep["seconds_per_pair"], rep["tokens_per_pair"]
        rep["k2_to_sc_ratio"] = {"seconds": _rate((sp[PLAN] or 0) + (sp[EXT] or 0), sp[SC] or 0),
                                 "tokens": _rate((tk[PLAN] or 0) + (tk[EXT] or 0), tk[SC] or 0)}
        rep["sc_fallback_share"] = _rate(sum(1 for d in ds_rows if d["sc_fallback"]), tot)
        rep["iso_fallback_share"] = _rate(sum(1 for d in ds_rows if d["iso_fallback"]), tot)
        rep["marker_multi_share"] = {s: _rate(sum(d["marker_multi"][s] for d in ds_rows),
                                              sum(d["reader_rows"][s] for d in ds_rows)) for s in READER_STAGES}
        if n_sc5:
            rep["sc_first5_acc"] = {m: 100.0 * sc5_sums.get(m, 0.0) / n_sc5 for m in st.DIRECTION_METRICS}
    thresholds = {"k2_min_rho": ks.K2_MIN_RHO, "k2_min_rho_lower": ks.K2_MIN_RHO_LOWER,
                  "k2_min_margin": ks.K2_MIN_MARGIN, "coverage_min": ks.COVERAGE_MIN, "eps": st.EPS,
                  "vote_tau": vt.TAU, "vote_delta": vt.DELTA, "boot_B": args.boot}
    summary = {"status": "ok", "stage": "stats", "guide": "15.6", "task": TASK, "setting": tp.SETTING_C1,
               "datasets": dss, "backbones": bbs, "full_run": full, "first": args.first,
               "sc_k": sorted({d["sc_k"] for d in ds_rows if d["sc_k"] is not None}), "coverage_k2": cov,
               "thresholds": thresholds, "merged": blocks, "bootstrap_em": boot, "checks": checks,
               "implementation_checks": impl, "implementation_counts": dict(bad_all), "j1a_counts": dict(j1a_c),
               "verdict": verdict, "per_dataset": cells, "per_backbone": per_bb, "report_only": rep,
               "k2_hashes": cur, "incomplete": incomplete}
    if not args.dry_run:
        for (ds, bb), rows in exports.items():
            bka.write_atomic(os.path.join(args.out_dir, f"j1b.{ds}.{bb}.numeric.jsonl"),
                             "".join(json.dumps(bka._clean(r), ensure_ascii=True) + "\n" for r in rows))
        bka.write_atomic(spath, bka.dump_ascii(summary))
    print(bka.dump_ascii(summary))
    return EXIT_OK


# ================================================================ 命令行
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="指南第 15 节：J1b，S1 下检验 K2-mini（四卡）")
    sub = ap.add_subparsers(dest="stage", required=True)
    j1b_dir, smoke_dir, fmt_dir = (os.path.join("runs", "c1", x) for x in ("j1b", "j1b_smoke", "j1b_fmt"))
    j1a_dir = os.path.join("runs", "c1", "j1a")

    def common(p, out_default):
        p.add_argument("--out-dir", default=out_default, help=f"结果目录（默认 {out_default}）")
        p.add_argument("--dry-run", action="store_true", help="不加载模型、不写文件，只检查并打印摘要")
        p.add_argument("--k2-demo-dir", default=None, help="K2 示例与登记所在目录；默认仓库的 demos/")
        p.add_argument("--demo", default=None, help="读取器示例；默认 $STEPRAG_DATA_DIR/demos/<数据集>.json（同 J1a）")

    def j1a_inputs(p, run_dir=True):
        p.add_argument("--prep-dir", default=j1a_dir, help="J1a 的正式 prep 目录（默认 runs/c1/j1a）")
        if run_dir:
            p.add_argument("--j1a-run-dir", default=j1a_dir, help="J1a 的 run、numeric 与 j1.summary.json 所在目录")
        p.add_argument("--first", type=bka._pos_int, default=None, help="只用每个数据集 prep 的前 n 条记录（冒烟 40）")

    def run_opts(p):
        p.add_argument("--dataset", required=True, choices=DATASETS)
        p.add_argument("--backbone", required=True, choices=BACKBONES)
        p.add_argument("--shard", default="1/1", help="k/n：只做下标 mod n = k − 1 的题（各片写各自的文件）")
        p.add_argument("--resume", action="store_true", help="按臂、按题跳过本片结果文件里已有的题")
        p.add_argument("--stop-file", default="", help="该文件存在时，做完当前块的当前臂即停")
        p.add_argument("--row-chunk", type=bka._pos_int, default=24, help="短行（计划、逐页抽取、iso、k2free）一批至多几行")
        p.add_argument("--long-chunk", type=bka._pos_int, default=8, help="长行（sc、k2cat）一批至多几行")
        p.add_argument("--block", type=bka._pos_int, default=24, help="每块几题（块内逐臂成批）")

    def sets(p):
        p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
        p.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))

    p = sub.add_parser("check", help="15.5 (a)：核对输入（CPU）；不加 --dry-run 时记下 J1a 文件的 SHA-256")
    common(p, j1b_dir)
    j1a_inputs(p)
    sets(p)
    p.add_argument("--sc-k", type=int, default=None, help="只用于打印每题行数的上界（默认 5）")

    p = sub.add_parser("fmt", help="15.4 (c)：格式试跑（GPU）")
    common(p, fmt_dir)
    run_opts(p)
    p.add_argument("--round", type=int, choices=FMT_ROUNDS, required=True)
    p.add_argument("--first", type=bka._pos_int, default=FMT_FIRST,
                   help="本轮题集的前 n 题（默认 30；第 1 轮为 k1tune100 的前 n 题，第 2 轮见 15.4 (f)）")
    p.add_argument("--ids-dir", default=None, help="题号清单目录；默认 $STEPRAG_DATA_DIR/qids")
    p.add_argument("--id-field", default="id")
    p.add_argument("--question-field", default="question")
    p.add_argument("--answers-field", default="golden_answers")

    p = sub.add_parser("fmtstats", help="15.4 (c)：格式试跑的格式量与结论（CPU）")
    common(p, fmt_dir)
    sets(p)
    p.add_argument("--round", type=int, choices=FMT_ROUNDS, required=True)

    p = sub.add_parser("fmtsets", help="15.4 (e)：格式试跑题集按第 11.2 节合格条件的分类与各轮计划无效原因的交叉计数"
                                       "（CPU；只报告，不写文件）")
    p.add_argument("--out-dir", default=fmt_dir, help=f"格式试跑的结果目录，只读（默认 {fmt_dir}）")
    sets(p)
    p.add_argument("--round", type=int, choices=FMT_ROUNDS, default=1,
                   help="看哪一轮的题集（默认 1：k1tune100 的前 n 题；2：15.4 (f) 的题集）；交叉计数只看这一轮的结果")
    p.add_argument("--first", type=bka._pos_int, default=FMT_FIRST, help="本轮题集的前 n 题（默认 30，同 fmt）")
    p.add_argument("--ids-dir", default=None, help="题号清单目录；默认 $STEPRAG_DATA_DIR/qids")
    p.add_argument("--id-field", default="id")
    p.add_argument("--question-field", default="question")
    p.add_argument("--answers-field", default="golden_answers")

    p = sub.add_parser("run", help="15.3：五个新臂的读取（GPU）")
    common(p, j1b_dir)
    j1a_inputs(p, run_dir=False)
    run_opts(p)
    p.add_argument("--sc-k", type=int, default=None, help="sc 的行数（冒烟 5）")
    p.add_argument("--sc-k-file", default=None, help="正式运行：冒烟写的 sc_k.json")

    p = sub.add_parser("sck", help="15.5 (b)：冒烟的五个数与 sc 的 k（CPU）")
    common(p, smoke_dir)
    sets(p)

    p = sub.add_parser("stats", help="15.6：计分、计票与判定（CPU）")
    common(p, j1b_dir)
    j1a_inputs(p)
    sets(p)
    p.add_argument("--allow-incomplete", action="store_true", help="run 未跑完时也给出部分统计（判定记 not_evaluated）")
    p.add_argument("--boot", type=bka._pos_int, default=st.BOOT_B, help=argparse.SUPPRESS)
    return ap


STAGES = {"check": stage_check, "fmt": stage_fmt, "fmtstats": stage_fmtstats, "fmtsets": stage_fmtsets,
          "run": stage_run, "sck": stage_sck, "stats": stage_stats}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return STAGES[args.stage](args)
    except InputError as e:
        print(json.dumps({"status": "error", "stage": args.stage, "error": str(e)}, ensure_ascii=True))
        log(f"输入有误：{e}")
        return EXIT_INPUT


if __name__ == "__main__":
    sys.exit(main())
