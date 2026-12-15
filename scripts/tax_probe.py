#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指南第 11.4 节：J1 税探针（第 0 阶段，四卡，只推理不训练）。四个子命令，按顺序运行：

  ids    （CPU）在 FlashRAG 的 train 划分上生成或核对 k1probe300、k1tune100、k1screen500（第 11.2 节），在 dev 上
          按规则算出 k1confirm（第 2 阶段的确认集）但不写文件（第 2 阶段才加 --write-confirm）；打印四份清单的
          SHA-256 与题数，供 A 记入 DECISION_LOG。清单已存在时只核对，不覆盖。
  prep   （CPU，要检索服务与 wiki-18 语料）每题构造 ①–④ 的段落、局部 BM25 名次、K1 的链、随机子集、逐段隔离、
          自洽的种子（第 11.4 节 (b)–(d)）。三个数据集一次做完（语料只扫一遍）。
  run    （GPU）每（数据集, 骨干[, 分片]）：九个臂的全部读取，逐行记生成文字（第 11.4 节 (e)）。
  stats  （CPU）计票、计分、τ、ρ、自助区间与 T1 判定（第 11.4 节 (f)–(g)）；写只含数值的回传文件。

九个臂（每个（题, 骨干））：
  c1 只有金标段；c2 金标 + 17 段难负例（金标位置随机）；c3 金标 + 17 段随机段（金标位置与 c2 相同）；
  c4 同 c2 但金标置前；rbm25 c2 的段落按局部 BM25 名次重排后拼接；
  k1 K1-mini：在 c2 的段落上按 chains.py 建链，每条链单读，出处门加权计票，不成则退回 c2；
  rs 随机子集：与 k1 各链段数相同的随机子集，单读计票（权重 = 段名次的几何平均先验）；
  iso 逐段隔离（REPLUG 式）：c2 的每段单读，计票权重 1/(60 + 名次)；
  sc 同调用数自洽：c2 全文以温度 0.7 读 m 次（m = k1 的链数），等权计票。
所有读取用同一提示（steprag.prompts.context_pieces）、同一示例、同一生成规则（k1probe.batchgen）。

输出（--out-dir，默认 runs/j1）：
  prep.<数据集>.jsonl / prep.<数据集>.summary.json    每题的上下文构造（含段落正文，只留在执行环境）与计数
  run.<数据集>.<骨干>[.s<k>of<n>].jsonl              每题一行：各臂各行的生成文字（只留在执行环境）
  j1.summary.json                                   计数、准确率、τ、ρ、自助区间、判据与判定（纯 ASCII）
  j1.<数据集>.<骨干>.numeric.jsonl                   每题一行，只有题号与数值（回传用）
退出码：0 正常（含遇到停止文件后停下）；1 运行中出错（已写的保留，报错写入 *.failed.json）；2 参数或输入有误
（在加载模型之前退出，标准输出为 {"status": "error", ...}）；3 prep 的停止检查不通过（run 拒绝运行）。
--dry-run：不加载模型、不检索、不扫语料、不写文件，只检查输入并打印摘要（stats 照常计算、不写文件）。
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import bka_probe as bka  # noqa: E402
from k1probe import bm25local, chains as ch, data as kd, stats as st, voting as vt  # noqa: E402
from k1probe.batchgen import SamplingHFSession, batch_generate  # noqa: E402
from steprag.config import ANSWER_MARKER, ENV_INDEX_URL, ENV_MODEL_DIR, get_env  # noqa: E402
from steprag.io_utils import QidListError, done_ids, read_qid_list  # noqa: E402
from steprag.lm import load_hf  # noqa: E402
from steprag.prompts import context_pieces  # noqa: E402
from steprag.retrieval import HttpBM25Retriever  # noqa: E402
from steprag.text import entity_answer, normalize_answer, score_all  # noqa: E402

# ================================================================ 预先登记的数值（指南第 11.4 节，不得事后修改）
DATASETS = bka.DATASETS
BACKBONES = bka.RULE_BACKBONES
N_NEG = 17                   # ② ③ 各加 17 段负例
BM25_DEPTH = 100             # 难负例取自问题的 BM25 前 100
RAND_OVERSAMPLE = 40         # 每题预抽 40 段随机段，过滤后取前 17
CORPUS_LINES = 21_015_324    # wiki-18 的段数（扫描时核对）
MAX_SKIP_SHARE = 0.05        # prep 停止检查：任一数据集因负例不足跳过的题超过 5%
SC_TEMPERATURE = 0.7
SEED_SALT = "W1-1215-03-j1"
MARKER_MULTI_REPORT = 0.05   # 只报告：某臂答案标记出现 ≥ 2 次的行超过 5% 时注明
TAU_REPORT = vt.TAU_REPORT
EXIT_OK, EXIT_RUNTIME, EXIT_INPUT, EXIT_STOP = 0, 1, 2, 3
ENV_CORPUS_DIR = "STEPRAG_CORPUS_DIR"
InputError = bka.InputError
VOTE_ARMS = ("k1", "rs", "iso", "sc")
SINGLE_ARMS = ("c1", "c2", "c3", "c4", "rbm25")


def log(msg: str) -> None:
    print(f"[tax_probe] {msg}", file=sys.stderr, flush=True)


def seed_of(tag: str, ds: str, qid: str) -> int:
    return kd.hkey(f"{SEED_SALT}/{tag}", ds, qid) % (2 ** 61 - 1)


def list_path(args, ds: str, name: str) -> str:
    return os.path.join(bka.ids_dir(args), f"{ds}_{name}.json")


def train_path(args, ds: str) -> str:
    return os.path.join(bka.data_dir(), ds, "train.jsonl")


# ================================================================ ids（第 11.2 节）
def scan_train(path: str, ds: str, id_field: str, question_field: str, answers_field: str) -> dict:
    """逐行读 train：返回按 hkey 排好的题号、合格与有答案的标记、不合格原因的计数与结构报错。"""
    if not os.path.isfile(path):
        raise InputError(f"缺 train 划分：{ds}/train.jsonl 不存在（FlashRAG 的 train 划分；请 A 准备后再运行）")
    seen, elig, answered, reasons = set(), {}, {}, Counter()
    struct_err, first_err, questions = 0, "", {}
    try:
        for row in kd.iter_jsonl(path):
            if not isinstance(row, dict) or id_field not in row:
                raise InputError(f"{ds}/train.jsonl 有行缺少 {id_field} 字段")
            q = str(row[id_field])
            if q in seen:
                raise InputError(f"{ds}/train.jsonl 中题号 {q} 重复")
            seen.add(q)
            try:
                r = kd.probe_eligibility(row, ds, q, question_field, answers_field)
            except kd.StructureError as e:
                struct_err += 1
                first_err = first_err or str(e)
                r = "structure"
            reasons[r] += 1
            elig[q] = r == "ok"
            answered[q] = kd.has_answer(row, answers_field) and isinstance(row.get(question_field), str)
            if elig[q]:
                questions[q] = normalize_answer(str(row.get(question_field)))
    except kd.StructureError as e:
        raise InputError(str(e)) from e
    if struct_err and (struct_err > 0.01 * max(1, len(seen)) or not any(elig.values())):
        raise InputError(f"{ds}/train.jsonl 有 {struct_err} 题的字段结构读不到（超过 1%，多半整份文件的结构与预期不同）；"
                         f"第一题：{first_err}")
    order = sorted((kd.hkey(kd.SALT_TRAIN, ds, q), q) for q in seen)
    return {"order": order, "elig": elig, "answered": answered, "reasons": dict(reasons), "n": len(seen),
            "n_structure_error": struct_err, "questions": questions}


def confirm_list(args, ds: str, file_ids: Sequence[str], by_id: Dict[str, dict]) -> Tuple[List[str], dict]:
    """dev 上的确认集（第 11.2 节）：扣除 eval1000、eval50、eval150（若有清单）与第 10.2 节的 probe300。"""
    d1 = bka.expected_probe_list(ds, file_ids, bka.ids_dir(args))
    p = bka.probe_list_path(args, ds)
    if os.path.exists(p):
        try:
            have = read_qid_list(p)
        except QidListError as e:
            raise InputError(f"{os.path.basename(p)} 读不了：{e}") from e
        if have != d1:
            raise InputError(f"{os.path.basename(p)} 与第 10.2 节 (b) 的构造不一致：停止并报告")
    used = set(file_ids[:bka.EVAL1000_N]) | set(d1)
    for name in ("eval50", "eval150", "eval1000"):
        f = os.path.join(bka.ids_dir(args), f"{ds}_{name}.json")
        if os.path.exists(f):
            try:
                used |= set(read_qid_list(f))
            except QidListError as e:
                raise InputError(f"{os.path.basename(f)} 读不了：{e}") from e
    rest = [q for q in file_ids if q not in used]
    if ds == "musique":
        if len(rest) != kd.MUSIQUE_CONFIRM_EXPECTED:
            raise InputError(f"MuSiQue 扣除已用题后剩 {len(rest)} 题，应为 {kd.MUSIQUE_CONFIRM_EXPECTED}：停止并报告")
        conf = list(rest)
    else:
        conf = [q for _, q in sorted((kd.hkey(kd.SALT_CONFIRM, ds, q), q) for q in rest)][:kd.CONFIRM_N]
        if len(conf) < kd.CONFIRM_N:
            raise InputError(f"{ds} dev 扣除已用题后只剩 {len(rest)} 题，不足 {kd.CONFIRM_N}")
    info = {"n_dev": len(file_ids), "n_used": len(used), "n_remaining": len(rest),
            "n_without_answer": sum(1 for q in conf if not kd.has_answer(by_id[q], args.answers_field))}
    return conf, info


def build_lists(args, ds: str) -> Tuple[Dict[str, List[str]], dict]:
    tr = scan_train(train_path(args, ds), ds, args.id_field, args.question_field, args.answers_field)
    sets = kd.train_sets(tr["order"], tr["elig"], tr["answered"])
    need = {"k1probe300": kd.PROBE_N, "k1tune100": kd.TUNE_N, "k1screen500": kd.SCREEN_N}
    for name, n in need.items():
        if len(sets[name]) < n:
            raise InputError(f"{ds} train 的 {name} 只有 {len(sets[name])} 题，不足 {n}（合格题太少）：停止并报告")
    file_ids, by_id = bka.read_question_rows(bka.questions_path(args, ds), args.id_field)
    conf, cinfo = confirm_list(args, ds, file_ids, by_id)
    sets["k1confirm"] = conf
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if set(sets[a]) & set(sets[b]):
                raise InputError(f"{ds}：{a} 与 {b} 有重叠题号（实现检查失败）：停止并报告")
    dev = set(file_ids)
    for name in ("k1probe300", "k1tune100", "k1screen500"):
        if set(sets[name]) & dev:
            raise InputError(f"{ds}：train 清单 {name} 的题号出现在 dev 里（实现检查失败）：停止并报告")
    dev_q = {normalize_answer(str(by_id[q].get(args.question_field, ""))) for q in file_ids}
    info = {"train_n": tr["n"], "train_reasons": tr["reasons"], "train_n_structure_error": tr["n_structure_error"],
            "probe_questions_also_in_dev_text": sum(1 for q in sets["k1probe300"] if tr["questions"].get(q) in dev_q),
            "confirm": cinfo}
    return sets, info


def stage_ids(args) -> int:
    out = {"status": "ok", "stage": "ids", "dry_run": bool(args.dry_run), "lists": []}
    plans = []
    for ds in args.datasets:
        sets, info = build_lists(args, ds)
        for name, qids in sets.items():
            path = list_path(args, ds, name)
            body = kd.list_bytes(qids)
            if os.path.exists(path):
                try:
                    have = read_qid_list(path)
                except QidListError as e:
                    raise InputError(f"{os.path.basename(path)} 已存在但读不了：{e}（不覆盖；停止并报告）") from e
                if have != list(qids):
                    raise InputError(f"{os.path.basename(path)} 已存在且与第 11.2 节的构造不同：不覆盖；停止并报告")
                action = "exists_identical"
            elif name == "k1confirm" and not args.write_confirm:
                action = "not_written_stage2_only"
            else:
                action = "would_write" if args.dry_run else "written"
            plans.append((path, body, action))
            out["lists"].append({"dataset": ds, "name": name, "file": os.path.basename(path), "n": len(qids),
                                 "sha256": hashlib.sha256(body).hexdigest(), "action": action})
        out.setdefault("info", {})[ds] = info
    if not args.dry_run:
        for path, body, action in plans:
            if action == "written":
                bka.write_atomic(path, body.decode("utf-8"))
    print(bka.dump_ascii(out))
    return EXIT_OK


def read_list_checked(args, ds: str, name: str) -> List[str]:
    try:
        return read_qid_list(list_path(args, ds, name))
    except QidListError as e:
        raise InputError(f"{ds}_{name}.json 有误（先运行 ids）：{e}") from e


def probe_qids_checked(args, ds: str) -> List[str]:
    """读 k1probe300 并核对：与调参、筛选清单不重叠，且与确认集（已写出时读文件）不重叠。"""
    probe = read_list_checked(args, ds, "k1probe300")
    others = set(read_list_checked(args, ds, "k1tune100")) | set(read_list_checked(args, ds, "k1screen500"))
    cpath = list_path(args, ds, "k1confirm")
    if os.path.exists(cpath):
        others |= set(read_list_checked(args, ds, "k1confirm"))
    bad = [q for q in probe if q in others]
    if bad:
        raise InputError(f"{ds}：k1probe300 与其他清单有 {len(bad)} 个重叠题号（实现检查失败）：停止并报告")
    return probe


# ================================================================ prep（第 11.4 节 (b)–(d)）
def corpus_files(path: str) -> List[str]:
    if os.path.isfile(path):
        return [path]
    files = sorted(glob.glob(os.path.join(path, "*.jsonl")) + glob.glob(os.path.join(path, "*.json")))
    if not files:
        raise InputError(f"语料目录里没有 *.jsonl 文件：{os.path.basename(os.path.normpath(path))}")
    return files


def scan_corpus(path: str, wanted: Dict[int, None], expected: Optional[int] = None) -> Dict[int, str]:
    """按行号（从 0 起，跨文件连续，空行不计）取 wanted 中各行的 contents；最后核对总行数。"""
    expected = CORPUS_LINES if expected is None else expected
    got: Dict[int, str] = {}
    n = 0
    for fp in corpus_files(path):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                if n in wanted:
                    try:
                        got[n] = str(json.loads(line).get("contents", ""))
                    except ValueError as e:
                        raise InputError(f"语料第 {n} 行不是合法的 JSON：{e}") from e
                n += 1
    if n != expected:
        raise InputError(f"语料共 {n} 段，与登记的 {expected} 段不符（不是 wiki-18 全集？）：停止并报告")
    return got


def gold_text(title: str, text: str) -> str:
    return f'"{title}"\n{text}'


def _negatives(cands: Sequence[Tuple[str, str]], gold_norm_titles: set, gold_norm_texts: set, ents: Sequence[str],
               n: int) -> List[Tuple[str, str]]:
    """按顺序过滤候选 (编号, 正文)：去掉标题与金标同名的、正文与金标相同的、含答案别名（实体题）的、正文重复的。"""
    out, seen = [], set()
    for pid, text in cands:
        if not text or text in seen:
            continue
        t = ch.title_of(text)
        nt = normalize_answer(text)
        if (t is not None and normalize_answer(t) in gold_norm_titles) or nt in gold_norm_texts:
            continue
        if any(ch.contains_norm(nt, e) for e in ents):
            continue
        seen.add(text)
        out.append((pid, text))
        if len(out) >= n:
            break
    return out


def geo_prior(ranks: Sequence[int]) -> float:
    return math.exp(-sum(math.log(ch.PRIOR_C + r) for r in ranks) / len(ranks))


def build_question(ds: str, qid: str, question: str, golds: Sequence[str], gold: Sequence[Tuple[str, str]],
                   hard: Sequence[Tuple[str, str]], rand: Sequence[Tuple[str, str]]) -> dict:
    """一题的 ①–④ 与各臂的读取计划（不含模型；第 11.4 节 (c)–(d)）。"""
    gtexts = [gold_text(t, x) for t, x in gold]
    ng, n = len(gtexts), len(gtexts) + N_NEG
    rng = random.Random(seed_of("slots", ds, qid))
    slots = sorted(rng.sample(range(n), ng))
    c2, c3, c2_gold = [], [], []
    gi = hi = 0
    for pos in range(n):
        if pos in slots:
            c2.append(gtexts[gi]); c3.append(gtexts[gi]); c2_gold.append(True); gi += 1
        else:
            c2.append(hard[hi][1]); c3.append(rand[hi][1]); c2_gold.append(False); hi += 1
    c4 = gtexts + [h[1] for h in hard]
    ranks = bm25local.ranks_from_scores(bm25local.bm25_scores(question, c2))
    rbm25 = sorted(range(n), key=lambda i: ranks[i])
    rec = {"dataset": ds, "qid": qid, "question": question, "golden_answers": list(golds), "n_gold": ng,
           "c1": gtexts, "c2": c2, "c3": c3, "c4": c4, "c2_gold": c2_gold, "ranks": ranks, "rbm25_order": rbm25,
           "hard_ids": [h[0] for h in hard], "rand_lines": [r[0] for r in rand], "overflow": False,
           "k1": [], "rs": [], "n_anchors": 0, "anchor_masks": [0] * n, "n_candidates": 0}
    try:
        cs = ch.build_chains(question, c2, ranks, ds)
    except ch.ChainOverflow:
        rec["overflow"] = True
        cs = None
    if cs is not None:
        masks = [0] * n
        for b, a in enumerate(cs.anchors):
            st_pages = set(a.start)
            for i in range(n):
                if cs.page_of[i] in st_pages:
                    masks[i] |= 1 << b
        rec.update(n_anchors=len(cs.anchors), anchor_masks=masks, n_candidates=len(cs.candidates),
                   k1=[{"idx": cs.passages_of(c), "prior": c.prior, "kind": c.kind} for c in cs.selected])
    rr = random.Random(seed_of("rs", ds, qid))
    for c in rec["k1"]:
        idx = sorted(rr.sample(range(n), len(c["idx"])))
        rec["rs"].append({"idx": idx, "w": geo_prior([ranks[i] for i in idx])})
    rec["iso_w"] = [1.0 / (ch.PRIOR_C + r) for r in ranks]
    base = seed_of("sc", ds, qid)
    rec["sc_seeds"] = [base + j for j in range(len(rec["k1"]))]
    return rec


def load_probe_rows(args, ds: str, qids: Sequence[str]) -> Dict[str, dict]:
    want = set(qids)
    rows: Dict[str, dict] = {}
    try:
        for row in kd.iter_jsonl(train_path(args, ds)):
            q = str(row.get(args.id_field))
            if q in want:
                rows[q] = row
    except kd.StructureError as e:
        raise InputError(str(e)) from e
    miss = [q for q in qids if q not in rows]
    if miss:
        raise InputError(f"{ds}：k1probe300 中 {len(miss)} 题在 train 里找不到")
    return rows


def stage_prep(args) -> int:
    dss = list(dict.fromkeys(args.datasets))
    for ds in dss:
        for ext in (".jsonl", ".summary.json"):
            p = os.path.join(args.out_dir, f"prep.{ds}{ext}")
            if os.path.exists(p) and not args.dry_run:
                raise InputError(f"{os.path.basename(p)} 已存在：不覆盖（换 --out-dir）")
    index_url = get_env(ENV_INDEX_URL)
    corpus = args.corpus or get_env(ENV_CORPUS_DIR)
    if not index_url:
        raise InputError(f"缺少环境变量 {ENV_INDEX_URL}（检索接口，见指南第 4 节）")
    if not corpus or not os.path.exists(corpus):
        raise InputError(f"缺少语料：设 {ENV_CORPUS_DIR}（wiki-18 的 JsonCollection 目录）或 --corpus")
    plan = {}
    for ds in dss:
        full = probe_qids_checked(args, ds)
        qids = full[: args.first] if args.first else full
        rows = load_probe_rows(args, ds, qids)
        items = []
        try:
            for i, q in enumerate(qids):
                row = rows[q]
                r = kd.probe_eligibility(row, ds, q, args.question_field, args.answers_field)
                if r != "ok":
                    raise InputError(f"{ds}：k1probe300 的题 {q} 不合格（{r}）：清单与规则不一致，停止并报告")
                items.append({"pos": i, "qid": q, "question": str(row[args.question_field]),
                              "golds": kd.answers_of(row.get(args.answers_field)),
                              "gold": kd.gold_paragraphs(row, ds, q)})
        except kd.StructureError as e:
            raise InputError(str(e)) from e
        plan[ds] = (full, items)
    if args.dry_run:
        print(bka.dump_ascii({"status": "dry_run", "stage": "prep", "datasets": dss,
                              "n_questions": {ds: len(plan[ds][1]) for ds in dss},
                              "n_gold_paragraphs": {ds: dict(Counter(len(x["gold"]) for x in plan[ds][1])) for ds in dss}}))
        return EXIT_OK
    retriever = HttpBM25Retriever(index_url, args.text_field, args.title_field)
    wanted: Dict[int, None] = {}
    assign: Dict[Tuple[str, int], List[int]] = {}
    for ds in dss:
        full, items = plan[ds]
        rng = random.Random(seed_of("rand", ds, "corpus"))
        lines = rng.sample(range(CORPUS_LINES), len(full) * RAND_OVERSAMPLE)
        for x in items:
            mine = lines[x["pos"] * RAND_OVERSAMPLE:(x["pos"] + 1) * RAND_OVERSAMPLE]
            assign[(ds, x["pos"])] = mine
            for ln in mine:
                wanted[ln] = None
    t0 = time.time()
    hits: Dict[Tuple[str, int], List[Tuple[str, str]]] = {}
    for ds in dss:
        for x in plan[ds][1]:
            hits[(ds, x["pos"])] = [(p.pid, p.text) for p in retriever.search(x["question"], BM25_DEPTH)]
    log(f"BM25：{len(hits)} 题，{time.time() - t0:.0f} 秒；开始扫语料")
    texts = scan_corpus(corpus, wanted)
    stops = []
    for ds in dss:
        recs, skipped = [], Counter()
        for x in plan[ds][1]:
            kind_ents = [e for e in (entity_answer(a, x["question"]) for a in x["golds"]) if e]
            gnt = {normalize_answer(t) for t, _ in x["gold"]}
            gtx = {normalize_answer(gold_text(t, s)) for t, s in x["gold"]}
            hard = _negatives(hits[(ds, x["pos"])], gnt, gtx, kind_ents, N_NEG)
            rand = _negatives([(str(ln), texts.get(ln, "")) for ln in assign[(ds, x["pos"])]], gnt, gtx, kind_ents,
                              N_NEG)
            if len(hard) < N_NEG or len(rand) < N_NEG:
                skipped["hard_short" if len(hard) < N_NEG else "rand_short"] += 1
                continue
            recs.append(build_question(ds, x["qid"], x["question"], x["golds"], x["gold"], hard, rand))
        n = len(plan[ds][1])
        share = (n - len(recs)) / n if n else 0.0
        summ = {"dataset": ds, "n_list": n, "n_ok": len(recs), "skipped": dict(skipped), "skip_share": share,
                "stop": share > MAX_SKIP_SHARE + 1e-12, "first": args.first,
                "n_with_anchor": sum(1 for r in recs if r["n_anchors"] > 0),
                "n_with_chain": sum(1 for r in recs if r["k1"]), "n_overflow": sum(1 for r in recs if r["overflow"]),
                "mean_chains": (sum(len(r["k1"]) for r in recs) / len(recs)) if recs else None,
                "n_gold_chain_selected": sum(1 for r in recs if gold_chain_selected(r))}
        bka.write_atomic(os.path.join(args.out_dir, f"prep.{ds}.jsonl"),
                         "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
        bka.write_atomic(os.path.join(args.out_dir, f"prep.{ds}.summary.json"), bka.dump_ascii(summ))
        print(bka.dump_ascii(summ))
        if summ["stop"]:
            stops.append(ds)
    return EXIT_STOP if stops else EXIT_OK


def gold_chain_selected(rec: dict) -> bool:
    """只报告：是否有一条选中的链含全部金标段。"""
    gold = {i for i, g in enumerate(rec["c2_gold"]) if g}
    return any(gold <= set(c["idx"]) for c in rec["k1"])


def read_prep(out_dir: str, ds: str) -> Tuple[List[dict], dict]:
    p, sp = os.path.join(out_dir, f"prep.{ds}.jsonl"), os.path.join(out_dir, f"prep.{ds}.summary.json")
    if not (os.path.isfile(p) and os.path.isfile(sp)):
        raise InputError(f"没有 prep 的结果（prep.{ds}.jsonl 与 .summary.json）：先运行 prep")
    with open(sp, encoding="utf-8") as f:
        summ = json.load(f)
    recs = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs, summ


# ================================================================ run（第 11.4 节 (e)）
def build_rows(p: dict) -> List[dict]:
    """一题的全部读取：[{arm, j, texts, temp, seed}]。顺序固定。"""
    c2 = p["c2"]
    rows = [{"arm": "c1", "j": 0, "texts": p["c1"]}, {"arm": "c2", "j": 0, "texts": c2},
            {"arm": "c3", "j": 0, "texts": p["c3"]}, {"arm": "c4", "j": 0, "texts": p["c4"]},
            {"arm": "rbm25", "j": 0, "texts": [c2[i] for i in p["rbm25_order"]]}]
    rows += [{"arm": "k1", "j": j, "texts": [c2[i] for i in c["idx"]]} for j, c in enumerate(p["k1"])]
    rows += [{"arm": "rs", "j": j, "texts": [c2[i] for i in s["idx"]]} for j, s in enumerate(p["rs"])]
    rows += [{"arm": "iso", "j": i, "texts": [c2[i]]} for i in range(len(c2))]
    rows += [{"arm": "sc", "j": j, "texts": c2, "temp": SC_TEMPERATURE, "seed": s} for j, s in enumerate(p["sc_seeds"])]
    for r in rows:
        r.setdefault("temp", 0.0)
        r.setdefault("seed", 0)
    return rows


def run_question(p: dict, *, backbone: str, model: str, demo: str, sess, tok, row_chunk: int, mem=None) -> dict:
    rows = build_rows(p)
    prompts = [tok.encode_pieces(context_pieces(demo, r["texts"], p["question"])) for r in rows]
    if mem:
        mem[0]()
    sess.sync()
    t0 = time.perf_counter()
    outs = batch_generate(sess, tok, prompts, temperatures=[r["temp"] for r in rows], seeds=[r["seed"] for r in rows],
                          row_chunk=row_chunk)
    sess.sync()
    return {"dataset": p["dataset"], "backbone": backbone, "model": model, "qid": p["qid"],
            "rows": [{"arm": r["arm"], "j": r["j"], "text": o.text, "stop": o.stop_reason, "finalized": o.finalized,
                      "n_tokens": o.n_tokens} for r, o in zip(rows, outs)],
            "n_prompt_tokens": sum(len(x) for x in prompts), "seconds": time.perf_counter() - t0,
            "gpu_peak_gib": mem[1]() if mem else None}


def stage_run(args) -> int:
    ds, bb = args.dataset, args.backbone
    shard = bka.parse_shard(args.shard)
    recs, summ = read_prep(args.out_dir, ds)
    if summ.get("stop"):
        raise InputError(f"prep.{ds} 的停止检查不通过（skip_share = {summ.get('skip_share')}）：run 拒绝运行")
    if (summ.get("first") or None) != (args.first or None):
        raise InputError(f"prep 用的 --first 为 {summ.get('first')}，与本次 {args.first} 不同：冒烟与正式运行要分开目录")
    probe = set(probe_qids_checked(args, ds))
    bad = [r["qid"] for r in recs if r["qid"] not in probe]
    if bad:
        raise InputError(f"prep.{ds} 有 {len(bad)} 题不在 k1probe300 里（实现检查失败）：停止并报告")
    demo = bka.check_demo(bka.demo_path(args, ds))
    mdir = bka.model_dir_checked()
    out = bka.stage_path(args.out_dir, "run", ds, bb, shard)
    if os.path.exists(out) and not args.resume:
        raise InputError(f"结果文件已存在：{os.path.basename(out)}（续跑加 --resume，否则换 --out-dir）")
    mine = bka.shard_select(recs, shard)
    skip = done_ids(out) if args.resume else set()
    todo = [r for r in mine if r["qid"] not in skip]
    n_rows = [len(build_rows(r)) for r in todo]
    info = {"stage": "run", "dataset": ds, "backbone": bb, "model": bka.model_name(mdir),
            "shard": f"{shard[0]}/{shard[1]}", "n_prep": len(recs), "n_shard": len(mine), "n_todo": len(todo),
            "n_rows_total": sum(n_rows), "rows_per_question_mean": (sum(n_rows) / len(n_rows)) if n_rows else None,
            "row_chunk": args.row_chunk, "out": os.path.basename(out)}
    if args.dry_run:
        print(bka.dump_ascii(dict(status="dry_run", **info)))
        return EXIT_OK
    import torch
    t0 = time.time()
    model, tok = load_hf(mdir)
    sess = SamplingHFSession(model)
    mem = bka._memory_hooks(torch)

    def one(p):
        return run_question(p, backbone=bb, model=bka.model_name(mdir), demo=demo, sess=sess, tok=tok,
                            row_chunk=args.row_chunk, mem=mem)

    with torch.inference_mode():
        rc, n_done, stopped = bka.run_loop(todo, out, one, args.stop_file, f"run {ds} {bb}")
    print(bka.dump_ascii(dict(status="error" if rc else ("stopped" if stopped else "ok"), n_done_this_run=n_done,
                              elapsed_s=round(time.time() - t0, 1), **info)))
    return rc


# ================================================================ stats（第 11.4 节 (f)–(g)）
def _score(text: str, golds: Sequence[str], ds: str) -> Dict[str, int]:
    s = score_all(text, golds, ds)
    return {"em": int(s["strict_line"]["em"]), "contain": int(s["strict_line"]["contain"]),
            "em_strict": int(s["strict"]["em"]), "em_legacy": int(s["legacy"]["em"])}


def row_context(p: dict, arm: str, j: int) -> Tuple[List[int], Optional[List[str]]]:
    """（c2 中的段号, 或不在 c2 中的正文）——计票只用于 k1 / rs / iso / sc，都在 c2 上。"""
    if arm == "k1":
        return p["k1"][j]["idx"], None
    if arm == "rs":
        return p["rs"][j]["idx"], None
    if arm == "iso":
        return [j], None
    if arm == "sc":
        return list(range(len(p["c2"]))), None
    raise KeyError(arm)


def arm_weight(p: dict, arm: str, j: int) -> float:
    return {"k1": lambda: p["k1"][j]["prior"], "rs": lambda: p["rs"][j]["w"], "iso": lambda: p["iso_w"][j],
            "sc": lambda: 1.0}[arm]()


def question_result(p: dict, run: dict, ds: str) -> dict:
    """一个（题, 骨干）：各臂是否答对（四种口径）与诊断量。"""
    rows = run["rows"]
    exp = [(r["arm"], r["j"]) for r in build_rows(p)]
    got = [(r["arm"], r["j"]) for r in rows]
    if got != exp:
        raise InputError(f"run 题 {p['qid']} 的行与 prep 的计划不一致（{len(got)} 行，应为 {len(exp)}）：停止并报告")
    by = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(r)
    golds = p["golden_answers"]
    c2_text = by["c2"][0]["text"]
    norm_c2 = [normalize_answer(t) for t in p["c2"]]
    res = {a: _score(by[a][0]["text"], golds, ds) for a in SINGLE_ARMS}
    diag = {"m": len(p["k1"]), "n_iso": len(p["c2"]), "n_anchors": p["n_anchors"], "overflow": bool(p["overflow"]),
            "gold_chain_selected": gold_chain_selected(p)}
    for a in VOTE_ARMS:
        rs_ = by.get(a, [])
        votes = []
        for r in rs_:
            idx, _ = row_context(p, a, r["j"])
            ctx = " ".join(norm_c2[i] for i in idx)
            mask = 0
            for i in idx:
                mask |= p["anchor_masks"][i]
            ans = vt.vote_answer(r["text"], ds)
            votes.append(vt.Vote(row=len(votes), answer=ans, weight=arm_weight(p, a, r["j"]),
                                 valid=vt.is_valid(ans, ctx, bin(mask).count("1"))))
        pick = vt.decide(votes)
        text = rs_[pick]["text"] if pick is not None else c2_text
        res[a] = _score(text, golds, ds)
        diag[f"{a}_fallback"] = pick is None
        diag[f"{a}_n_valid"] = sum(1 for v in votes if v.valid)
        if a == "k1":
            for t in TAU_REPORT:
                pk = vt.decide(votes, tau=t)
                res[f"k1_tau{t}"] = _score(rs_[pk]["text"] if pk is not None else c2_text, golds, ds)
    diag["marker_multi"] = {a: sum(1 for r in by.get(a, []) if r["text"].count(ANSWER_MARKER) >= 2)
                            for a in SINGLE_ARMS + VOTE_ARMS}
    diag["n_rows"] = {a: len(by.get(a, [])) for a in SINGLE_ARMS + VOTE_ARMS}
    return {"res": res, "diag": diag}


def stage_stats(args) -> int:
    dss = list(dict.fromkeys(args.datasets))
    bbs = list(dict.fromkeys(args.backbones))
    spath = os.path.join(args.out_dir, "j1.summary.json")
    if os.path.exists(spath) and not args.dry_run:
        raise InputError("j1.summary.json 已存在：不覆盖（第 0 阶段只完整运行一次；查看请加 --dry-run）")
    strata, exports, cells, incomplete, all_res = {}, {}, [], [], []
    prep_first = set()
    for ds in dss:
        recs, summ = read_prep(args.out_dir, ds)
        prep_first.add(summ.get("first"))
        if summ.get("stop"):
            incomplete.append(f"{ds} prep stop")
        runs = {}
        for bb in bbs:
            rr, bad = bka.read_records(bka.stage_files(args.out_dir, "run", ds, bb))
            miss = [p["qid"] for p in recs if p["qid"] not in rr]
            if miss and not args.allow_incomplete:
                raise InputError(f"run {ds} {bb} 缺 {len(miss)} 题（运行中查看部分结果时加 --allow-incomplete）")
            if miss:
                incomplete.append(f"{ds}/{bb} missing {len(miss)}")
            runs[bb] = rr
        units = []
        for p in recs:
            per_bb = []
            for bb in bbs:
                if p["qid"] not in runs[bb]:
                    continue
                qr = question_result(p, runs[bb][p["qid"]], ds)
                per_bb.append(qr["res"])
                all_res.append((ds, bb, qr))
                exports.setdefault((ds, bb), []).append({"qid": p["qid"], "n_gold": p["n_gold"], **qr["diag"],
                                                         **{a: qr["res"][a] for a in st.ARMS}})
            if per_bb:
                units.append(st.unit_sums(per_bb))
        strata[ds] = units
    full = (args.first is None and set(dss) == set(DATASETS) and set(bbs) == set(BACKBONES) and not incomplete
            and prep_first == {None} and args.boot == st.BOOT_B)
    n_all, sums_all = st.aggregate([u for s in strata.values() for u in s])
    blocks = {m: st.block(n_all, sums_all, m) for m in st.DIRECTION_METRICS}
    for ds in dss:
        n, s = st.aggregate(strata[ds])
        cells.append({"dataset": ds, "n_pairs": n, "em": st.block(n, s, "em"), "contain": st.block(n, s, "contain")})
    per_bb = {}
    for bb in bbs:
        rows = [qr["res"] for d, b, qr in all_res if b == bb]
        n, s = st.unit_sums(rows) if rows else (0, {})
        per_bb[bb] = {"n": n, "em": st.block(n, s, "em"), "contain": st.block(n, s, "contain")}
    boot = st.bootstrap(strata, "em", B=args.boot) if n_all else {}
    k1_lo = boot.get("rho_k1", {}).get("lo") if boot else None
    checks = st.t1_checks(blocks["em"], blocks["contain"], k1_lo)
    consistent = st.direction_consistent(blocks)
    if not full:
        verdict = {"verdict": "not_evaluated", "reason": "partial run (--first, a subset, incomplete run, or prep stop)"}
    elif not consistent:
        verdict = {"verdict": "implementation_check_failed", "reason": "tau has opposite signs across scoring conventions"}
    else:
        verdict = st.t1_verdict(checks)
    diag = {"n_pairs": n_all}
    if all_res:
        tot = len(all_res)
        for a in VOTE_ARMS:
            diag[f"{a}_fallback_share"] = sum(1 for _, _, q in all_res if q["diag"][f"{a}_fallback"]) / tot
        diag["anchor_found_share"] = sum(1 for _, _, q in all_res if q["diag"]["n_anchors"] > 0) / tot
        diag["gold_chain_selected_share"] = sum(1 for _, _, q in all_res if q["diag"]["gold_chain_selected"]) / tot
        diag["mean_chains"] = sum(q["diag"]["m"] for _, _, q in all_res) / tot
        mm = {}
        for a in SINGLE_ARMS + VOTE_ARMS:
            rows_a = sum(q["diag"]["n_rows"][a] for _, _, q in all_res)
            multi = sum(q["diag"]["marker_multi"][a] for _, _, q in all_res)
            mm[a] = {"share": multi / rows_a if rows_a else None, "flag": bool(rows_a) and multi / rows_a > MARKER_MULTI_REPORT}
        diag["marker_multi"] = mm
        diag["k1_tau_report_em"] = {str(t): 100.0 * sum(q["res"][f"k1_tau{t}"]["em"] for _, _, q in all_res) / tot
                                    for t in TAU_REPORT}
    summary = {"status": "ok", "stage": "stats", "guide": "11.4", "datasets": dss, "backbones": bbs, "full_run": full,
               "first": args.first, "thresholds": {"tax_min_pp": st.TAX_MIN_PP, "pos_max_recovery": st.POS_MAX_RECOVERY,
                                                   "len_max_share": st.LEN_MAX_SHARE, "k1_min_rho": st.K1_MIN_RHO,
                                                   "k1_min_rho_lower": st.K1_MIN_RHO_LOWER,
                                                   "k1_min_margin": st.K1_MIN_MARGIN, "eps": st.EPS,
                                                   "vote_tau": vt.TAU, "vote_delta": vt.DELTA, "boot_B": args.boot},
               "merged": blocks, "bootstrap_em": boot, "checks": checks, "direction_consistent": consistent,
               "verdict": verdict, "per_dataset": cells, "per_backbone": per_bb, "report_only": diag,
               "incomplete": incomplete}
    if not args.dry_run:
        for (ds, bb), rows in exports.items():
            bka.write_atomic(os.path.join(args.out_dir, f"j1.{ds}.{bb}.numeric.jsonl"),
                             "".join(json.dumps(bka._clean(r), ensure_ascii=True) + "\n" for r in rows))
        bka.write_atomic(spath, bka.dump_ascii(summary))
    print(bka.dump_ascii(summary))
    return EXIT_OK


# ================================================================ 命令行
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="指南第 11.4 节：J1 税探针（第 0 阶段）")
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--out-dir", default=os.path.join("runs", "j1"), help="结果目录（默认 runs/j1）")
        p.add_argument("--dry-run", action="store_true", help="不加载模型、不检索、不写文件，只检查并打印摘要")
        p.add_argument("--ids-dir", default=None, help="题号清单目录；默认 $STEPRAG_DATA_DIR/qids")
        p.add_argument("--id-field", default="id")
        p.add_argument("--question-field", default="question")
        p.add_argument("--answers-field", default="golden_answers")
        p.add_argument("--first", type=bka._pos_int, default=None, help="只用 k1probe300 的前 n 题（冒烟用，换目录）")

    p = sub.add_parser("ids", help="生成或核对题号清单（CPU）")
    common(p)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--write-confirm", action="store_true", help="写出 k1confirm（只在第 2 阶段用）")

    p = sub.add_parser("prep", help="构造上下文与读取计划（CPU，要检索服务与语料）")
    common(p)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--corpus", default=None, help=f"wiki-18 语料目录或文件；默认 ${ENV_CORPUS_DIR}")
    p.add_argument("--text-field", default="txt")
    p.add_argument("--title-field", default="title")

    p = sub.add_parser("run", help="九个臂的读取（GPU）")
    common(p)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--backbone", required=True, choices=BACKBONES)
    p.add_argument("--shard", default="1/1", help="k/n：只做下标 mod n = k − 1 的题（各片写各自的文件）")
    p.add_argument("--resume", action="store_true", help="跳过本片结果文件里已有的题")
    p.add_argument("--stop-file", default="", help="该文件存在时，做完当前题即停")
    p.add_argument("--demo", default=None, help="示例文件；默认 $STEPRAG_DATA_DIR/demos/<数据集>.json")
    p.add_argument("--row-chunk", type=bka._pos_int, default=24, help="一批至多几行（显存不足时调小；不影响结果的规则）")

    p = sub.add_parser("stats", help="计票、计分与判定（CPU）")
    common(p)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    p.add_argument("--allow-incomplete", action="store_true", help="run 未跑完时也给出部分统计（判定记 not_evaluated）")
    p.add_argument("--boot", type=bka._pos_int, default=st.BOOT_B, help=argparse.SUPPRESS)
    return ap


STAGES = {"ids": stage_ids, "prep": stage_prep, "run": stage_run, "stats": stage_stats}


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
