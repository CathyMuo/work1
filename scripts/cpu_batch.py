#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指南第 16 节（W1-1222-02）：零 GPU 的 CPU 批。一个作业给出三项诊断读数：
  甲      缺页的可达性分解（cpubatch/jia.py）
  T0-①′  已知金标桥值时的链级可达率（cpubatch/chainreach.py）
  T0-②   跨题复现率与神谕上界（cpubatch/recur.py）
不加载模型、不占卡、不联网；检索只访问本机的 C1 BM25 接口。金标标注只用于诊断与上界；三项读数只用于停走判断，
通过也不自动进入占卡实验。

子命令：
  check  逐项核对输入是否存在、字段是否齐全（只读，不写文件）。任何一项不符以退出码 2 停下，不找替代文件。
  run    先做与 check 相同的核对，再算三项读数并写结果（--out-dir 里已有 cpu_batch.summary.json 时拒绝覆盖）。
输入（第 16.1 节）：
  $STEPRAG_C1_DIR/corpus/<数据集>/corpus.jsonl 与 <数据集>.build.json           C1 库与建库记录（第 13.2 节）
  $STEPRAG_C1_DIR/src/2wikimultihopqa/train.json、dev.json                     2Wiki 官方发布包（要有 evidences）
  $STEPRAG_DATA_DIR/<数据集>/questions.jsonl、train.jsonl                       FlashRAG 的 dev 与 train
  $STEPRAG_DATA_DIR/qids/ 下的 probe300、k1probe300、k1tune100、k1screen500 与 MuSiQue 的 eval50、eval150 清单
  --in-dir 下 C1 的 0a 记录（12 个分片）；--d0-dir 下 C1 的 D0 逐题数值（6 个 d0.*.numeric.jsonl）
  --bm25 2wikimultihopqa=<接口> --bm25 musique=<接口>                          C1 的 BM25 接口（第 13.2 节 (c)）
输出（--out-dir）：
  cpu_batch.summary.json              计数、比例、门槛、判定（纯 ASCII；rejudge_counts 是改线后重判用的原始计数）
  cpu_batch.summary.md                一页可读摘要
  jia.<数据集>.<骨干>.numeric.jsonl、t01p.<数据集>.numeric.jsonl、t02.numeric.jsonl   逐题数值（没有正文、标题、答案）
退出码：0 正常（判定为停也是 0）；1 运行中出错（例如检索接口断开；没有写结果，修好后重跑）；2 参数或输入有误；3 实现检查不通过（结果照写，判定记
implementation_check_failed，不算否定，停下回报）。
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import bka_probe as bka  # noqa: E402
import tax_probe as tp  # noqa: E402
from cpubatch import chainreach as cr, jia, mentions as mt, recur as rc  # noqa: E402
from k1probe import data as kd  # noqa: E402
from n2probe import c1, corpus as cp, cover as cv  # noqa: E402
from steprag.config import get_env  # noqa: E402
from steprag.io_utils import QidListError, read_qid_list  # noqa: E402
from steprag.retrieval import HttpBM25Retriever  # noqa: E402
from steprag.text import normalize_answer  # noqa: E402

TASK = "W1-1222-02"
WIKI2, HOTPOT, MUSIQUE = DATASETS = bka.DATASETS
BACKBONES = bka.RULE_BACKBONES
N_PER_CELL = bka.PROBE_N
EXIT_OK, EXIT_RUNTIME, EXIT_INPUT, EXIT_CHECK = 0, 1, 2, 3
InputError = bka.InputError
SUMMARY, REPORT = "cpu_batch.summary.json", "cpu_batch.summary.md"
TRAIN_LISTS = ("k1probe300", "k1tune100", "k1screen500")
FIELDS_0A = ("qid", "routed", "draft", "draft_query", "p0_ids", "pool_ids", "pool_texts")
HEAD_ROWS = 200              # check：每个题集只看前 200 题的字段
HEAD_CHARS = 1 << 23
MAX_BAD_SHARE = 0.01         # 对不上官方题、或金标页不在库里的比例超过 1%：实现检查不通过
# 冻结的确认集 k1confirm 的 SHA-256（第 11.2 节的规则；执行环境反馈 #14 的登记值）：只用来保证把它完整排除
CONFIRM_SHA256 = {WIKI2: "253114bb682638a4ba531ef6eaf4b40fc64b32b62cb50fd623f080ed4a5006b5",
                  HOTPOT: "3aadadb6d1fae35196dc57566156e3d2d16d838942af64bc01a46a0cf3cab4ba",
                  MUSIQUE: "9424f4886ac52a6fe5601a4350ff117ff81cebd422664b34efc9436a08c1982b"}


def log(msg: str) -> None:
    print(f"[cpu_batch] {msg}", file=sys.stderr, flush=True)


# ================================================================ 路径与小工具
def no_paths(e: object) -> str:
    """报错文字要回传：把两个数据目录换成环境变量名，其余绝对路径只留文件名。"""
    s = str(e)
    for name in (c1.ENV_C1_DIR, bka.ENV_DATA_DIR):
        d = get_env(name)
        if d:
            s = s.replace(d.rstrip("/"), "$" + name)
    return re.sub(r"(?<![\w.$:/])/(?:[^/\s'\"]+/)+", "", s)


def c1_base() -> str:
    d = get_env(c1.ENV_C1_DIR)
    if not d:
        raise InputError(f"缺少环境变量 {c1.ENV_C1_DIR}（C1 的工作目录，第 13.1 节）")
    return d


def corpus_root() -> str:
    return os.path.join(c1_base(), "corpus")


def wiki2_path(split: str) -> str:
    return os.path.join(c1_base(), "src", WIKI2, f"{split}.json")


def flash_path(ds: str, split: str) -> str:
    return os.path.join(bka.data_dir(), ds, "questions.jsonl" if split == "dev" else "train.jsonl")


def bm25_urls(pairs: Sequence[str]) -> Dict[str, str]:
    out = {}
    for p in pairs:
        ds, _, url = p.partition("=")
        if ds not in cr.DATASETS or not url:
            raise InputError(f"--bm25 要写成 <数据集>=<接口地址>，数据集为 {' 或 '.join(cr.DATASETS)}")
        out[ds] = url
    miss = [ds for ds in cr.DATASETS if ds not in out]
    if miss:
        raise InputError(f"--bm25 缺 {', '.join(miss)} 的 C1 接口（第 13.2 节 (c)）")
    return out


def head_rows(path: str, k: int = HEAD_ROWS) -> List[dict]:
    """题集的前 k 条（JSON 数组或 JSON Lines），不读完整个文件。"""
    with open(path, encoding="utf-8") as f:
        text = f.read(HEAD_CHARS)
    dec, out, i = json.JSONDecoder(), [], 0
    while len(out) < k:
        while i < len(text) and text[i] in " \t\r\n,[":
            i += 1
        try:
            row, i = dec.raw_decode(text, i)
        except ValueError:                       # 读到末尾，或最后一条被截断
            break
        out.append(row)
    return out


def meta(row: dict) -> dict:
    md = row.get("metadata")
    return md if isinstance(md, dict) else {}


def wiki2_titles(row: dict) -> List[str]:
    return kd.support_titles(row, str(row.get("_id")))


# ================================================================ check：逐项核对输入
def fields_ok(ds: str, official: bool, row: dict) -> bool:
    try:
        if official:
            return (isinstance(row.get("question"), str) and "_id" in row and bool(wiki2_titles(row))
                    and bool(row.get("evidences")) and rc.facts_2wiki(row["evidences"], []) is not None)
        if not isinstance(row.get("question"), str) or "id" not in row or "golden_answers" not in row:
            return False
        if ds == MUSIQUE:
            return cr.valid_steps(meta(row).get("question_decomposition"))
        return bool(bka.gold_titles_of(row, ds, str(row["id"])))
    except (kd.StructureError, InputError):
        return False


def check_inputs(args, urls: Dict[str, str]) -> List[dict]:
    items: List[dict] = []

    def item(name: str, fn) -> None:
        try:
            ok, detail = fn()
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as e:
            ok, detail = False, {"error": f"{type(e).__name__}: {no_paths(e)}"[:300]}
        items.append({"item": name, "ok": bool(ok), "detail": detail})

    def corpus(ds):
        rec = c1.read_record(corpus_root(), ds)
        c1.corpus_files_checked(corpus_root(), ds)
        return True, {"lines": rec["corpus"]["lines"]}

    def rows(ds, path, official):
        rs = head_rows(path)
        bad = sum(1 for r in rs if not isinstance(r, dict) or not fields_ok(ds, official, r))
        keys = sorted({str(k) for r in rs if isinstance(r, dict) for k in r})
        mkeys = sorted({str(k) for r in rs if isinstance(r, dict) for k in meta(r)})
        return bool(rs) and bad == 0, {"n_rows_checked": len(rs), "n_bad": bad, "keys": keys, "metadata_keys": mkeys}

    def same_source(split):
        want = c1.read_record(corpus_root(), WIKI2)["sources"][split]["sha256"]
        return kd.sha256_file(wiki2_path(split)) == want, {"sha256_expected": want}

    def qid_list(name):
        return True, {"n": len(read_qid_list(os.path.join(bka.ids_dir(args), f"{name}.json")))}

    def drafts(ds, bb):
        recs, bad = bka.read_records(bka.stage_files(args.in_dir, "0a", ds, bb))
        lack = sorted({k for r in recs.values() for k in (FIELDS_0A if not r.get("routed") else FIELDS_0A[:2])
                       if k not in r})
        return len(recs) >= N_PER_CELL and not lack, {"n": len(recs), "bad_lines": bad, "missing_fields": lack}

    def d0(ds, bb):
        n = len(read_d0(args, ds, bb))
        return n == N_PER_CELL, {"n": n}

    def index(ds):
        hits = HttpBM25Retriever(urls[ds]).search("Who directed the film?", cr.TOP_K)
        prefix = c1.pid_of(ds, 0)[:-c1.ID_WIDTH]
        return bool(hits) and all(h.pid.startswith(prefix) for h in hits), {"n_hits": len(hits)}

    for ds in DATASETS:
        item(f"c1_corpus/{ds}", lambda: corpus(ds))
        item(f"flashrag_dev/{ds}", lambda: rows(ds, flash_path(ds, "dev"), False))
        item(f"flashrag_train/{ds}", lambda: rows(ds, flash_path(ds, "train"), False))
        for name in ("probe300",) + (TRAIN_LISTS if ds != HOTPOT else ()):
            item(f"qids/{ds}_{name}", lambda: qid_list(f"{ds}_{name}"))
        for bb in BACKBONES:
            item(f"0a/{ds}/{bb}", lambda: drafts(ds, bb))
            item(f"d0_numeric/{ds}/{bb}", lambda: d0(ds, bb))
    for name in ("musique_eval50", "musique_eval150"):
        item(f"qids/{name}", lambda: qid_list(name))
    for split in c1.SPLITS:
        item(f"2wiki_official_fields/{split}", lambda: rows(WIKI2, wiki2_path(split), True))
        item(f"2wiki_official_same_as_c1_source/{split}", lambda: same_source(split))
    for ds in cr.DATASETS:
        item(f"bm25/{ds}", lambda: index(ds))
    return items


def read_d0(args, ds: str, bb: str) -> Dict[str, dict]:
    with open(os.path.join(args.d0_dir, f"d0.{ds}.{bb}.numeric.jsonl"), encoding="utf-8") as f:
        return {str(r["qid"]): r for r in (json.loads(x) for x in f if x.strip())}


# ================================================================ dev：题集、清单、金标事实
def load_dev(args, ds: str) -> dict:
    """dev 题集、probe300、冻结的确认集（只为排除而算出，不写文件）与其他可用的题。"""
    ns = SimpleNamespace(ids_dir=args.ids_dir, answers_field="golden_answers")
    file_ids, by_id = bka.read_question_rows(flash_path(ds, "dev"), "id")
    probe = bka.load_probe_qids(ns, ds, file_ids)
    confirm, _ = tp.confirm_list(ns, ds, file_ids, by_id)
    if hashlib.sha256(kd.list_bytes(confirm)).hexdigest() != CONFIRM_SHA256[ds]:
        raise InputError(f"{ds}：重算的冻结确认集与登记的 SHA-256 不同，不能保证把它完整排除：停止并报告")
    ban = set(confirm) | set(probe)
    return {"by_id": by_id, "probe": probe[:args.first] if args.first else probe,
            "others": [q for q in file_ids if q not in ban], "n_confirm": len(confirm)}


def align_2wiki(rows: Dict[str, dict], path: str) -> Tuple[Dict[str, tuple], int]:
    """FlashRAG 题号 → 官方题的（evidences, 支撑标题）：规范化后的问题相同，且支撑标题集合相同；同时配上几题而它们的
    evidences 不同时算配不上。返回（配上的题, 配不上的题数）。"""
    def key(question, titles):
        return normalize_answer(question), frozenset(normalize_answer(t) for t in titles)
    table: Dict[tuple, list] = {}
    for r in kd.iter_jsonl(path):
        t = wiki2_titles(r)
        table.setdefault(key(r["question"], t), []).append((r.get("evidences"), t))
    out = {}
    for q, r in rows.items():
        hit = table.get(key(r["question"], bka.gold_titles_of(r, WIKI2, q)), [])
        if hit and all(h[0] == hit[0][0] for h in hit):
            out[q] = hit[0]
    return out, len(rows) - len(out)


def dev_facts(ds: str, dev: dict) -> Tuple[Dict[str, rc.Facts], dict]:
    """probe300 与其他可用题的金标事实。读不到事实的题：probe300 只用页，其他题不进题流（都计数）。"""
    rows = {q: dev["by_id"][q] for q in dev["probe"] + dev["others"]}
    facts: Dict[str, rc.Facts] = {}
    official = align_2wiki(rows, wiki2_path("dev"))[0] if ds == WIKI2 else {}
    n_bad = 0
    for q, r in rows.items():
        titles = bka.gold_titles_of(r, ds, q)
        if ds == HOTPOT:
            x = rc.facts_hotpot(titles)
        elif ds == MUSIQUE:
            x = rc.facts_musique(meta(r).get("question_decomposition"))
        else:
            x = rc.facts_2wiki(*official[q]) if q in official else None
        if x is None:
            n_bad += 1
        else:
            facts[q] = x
    for q in dev["probe"]:
        facts.setdefault(q, rc.facts_hotpot(bka.gold_titles_of(rows[q], ds, q)))
    dev["others"] = [q for q in dev["others"] if q in facts]
    return facts, {"n_questions": len(rows), "n_without_facts": n_bad}


# ================================================================ train：抽 T0-①′ 的题，并数 train → dev 的复现
def train_job(ds: str, path: str, known: rc.Facts, ban_ids: Set[str], ban_questions: Set[str], n_sample: int) -> dict:
    """known：dev 题的事实、页、实体的并集；返回其中在 train 里出现过的部分，以及抽出的 T0-①′ 题。"""
    seen = [set(), set(), set()]
    pool, types, n = [], {}, 0
    for r in kd.iter_jsonl(path):
        n += 1
        if ds == HOTPOT:
            x = rc.facts_hotpot(bka.gold_titles_of(r, ds, str(r["id"])))
        elif ds == WIKI2:
            titles = wiki2_titles(r)
            x, hops = rc.facts_2wiki(r.get("evidences"), titles), cr.hops_2wiki(r.get("evidences"), titles)
            qid, qtype = str(r["_id"]), str(r.get("type"))
        else:
            steps = meta(r).get("question_decomposition")
            x, hops = rc.facts_musique(steps), cr.hops_musique(steps)
            qid, qtype = str(r["id"]), f"{len(steps or [])}hop"
        for acc, have, want in zip(seen, x or (), known):
            acc |= have & want
        if ds == HOTPOT:
            continue
        why = ("unanswerable" if meta(r).get("answerable") is False else "no_hops" if hops is None
               else "eligible" if cr.eligible(hops) else "no_bridge")
        types.setdefault(qtype, {}).setdefault(why, 0)
        types[qtype][why] += 1
        if why == "eligible" and qid not in ban_ids and normalize_answer(r["question"]) not in ban_questions:
            pool.append((kd.hkey(cr.SALT, ds, qid), qid, qtype, hops))
    return {"n_rows": n, "types": types, "n_candidates": len(pool), "seen": rc.Facts(*map(frozenset, seen)),
            "sample": [p[1:] for p in heapq.nsmallest(n_sample, pool, key=lambda p: p[:2])]}


def train_bans(args, ds: str) -> Tuple[Set[str], Set[str]]:
    """T0-①′ 不用已冻结的三份 train 清单里的题：MuSiQue 按题号排除，2Wiki 的官方题号不同，按问题文字排除。"""
    if ds == HOTPOT:
        return set(), set()
    ids = {q for name in TRAIN_LISTS for q in read_qid_list(os.path.join(bka.ids_dir(args), f"{ds}_{name}.json"))}
    if ds == MUSIQUE:
        return ids, set()
    return set(), {normalize_answer(r["question"]) for r in kd.iter_jsonl(flash_path(ds, "train")) if str(r["id"]) in ids}


# ================================================================ 三项读数
def part_jia(cells: Dict[tuple, Dict[str, dict]], scans: Dict[str, mt.Scan], full: bool) -> Tuple[dict, dict]:
    rows = {k: [jia.analyze(st, scans[k[0]]) for st in sts.values()] for k, sts in cells.items()}
    by = {ds: jia.summarize([r for k, v in rows.items() if k[0] == ds for r in v]) for ds in DATASETS}
    merged = jia.summarize([r for v in rows.values() for r in v])
    ideal, deploy = merged["main_pp"]["ideal"], merged["main_pp"]["deploy"]
    out = {"thresholds": {"pass_pp": jia.PASS_PP, "drop_pp": jia.DROP_PP, "weak_pp": jia.WEAK_PP,
                          "deploy_seeds": jia.SEEDS_DEPLOY, "inlink_cap_only_report": jia.INLINK_CAP},
           "n_deploy": merged["group"]["deploy"]["n_main"], "n_ideal": merged["group"]["ideal"]["n_main"],
           "deploy_pp": deploy, "ideal_pp": ideal,
           **(jia.verdict(ideal, deploy) if full else {"verdict": "not_evaluated"}), "merged": merged, "by_dataset": by,
           "cells": [{"dataset": ds, "backbone": bb, **jia.summarize(v)} for (ds, bb), v in rows.items()]}
    return out, {f"jia.{ds}.{bb}.numeric.jsonl": v for (ds, bb), v in rows.items()}


def part_t01p(train: Dict[str, dict], scans: Dict[str, mt.Scan], urls: Dict[str, str], full: bool) -> Tuple[dict, dict]:
    rows, foreign = {}, 0
    for ds in cr.DATASETS:
        retr = HttpBM25Retriever(urls[ds])
        rows[ds] = []
        log(f"T0-①′：{ds} {len(train[ds]['sample'])} 题，BM25 逐跳检索")
        for qid, qtype, hops in train[ds]["sample"]:
            done = []
            for h in hops:
                hits = retr.search(h["query"], cr.TOP_K)
                foreign += sum(1 for p in hits if not scans[ds].same_text(p.pid, p.text))
                done.append(cr.run_hop(h, scans[ds].pages, hits))
            rows[ds].append(cr.question_row(qid, qtype, done))
    merged = cr.summarize([r for v in rows.values() for r in v])
    rate = merged["rates"]["chain"]
    out = {"thresholds": {"reach_min": cr.REACH_MIN, "top_k": cr.TOP_K, "n_per_dataset": cr.N_PER_DATASET},
           "chain_reach": rate, "verdict": cr.verdict(rate) if full else "not_evaluated", "merged": merged,
           "by_dataset": {ds: {**cr.summarize(v), "by_type": cr.by_type(v)} for ds, v in rows.items()},
           "train": {ds: {k: train[ds][k] for k in ("n_rows", "types", "n_candidates")} for ds in cr.DATASETS},
           "n_hits_not_in_corpus": foreign}
    return out, {f"t01p.{ds}.numeric.jsonl": v for ds, v in rows.items()}


def part_t02(cells: Dict[tuple, Dict[str, dict]], dev: Dict[str, dict], facts: Dict[str, dict], train: Dict[str, dict],
             full: bool) -> Tuple[dict, dict]:
    n_rows = {ds: sum(len(v) for k, v in cells.items() if k[0] == ds) for ds in DATASETS}
    total = sum(n_rows.values())
    wrong = {ds: {} for ds in DATASETS}
    for (ds, bb), sts in cells.items():
        for q, w in rc.wrong_rows(sts, f"{ds}/{bb}").items():
            wrong[ds].setdefault(q, []).append(w)
    keys = [w["key"] for ds in DATASETS for ws in wrong[ds].values() for w in ws]
    hits: Dict[str, Set[str]] = {}
    lengths = []
    for n in rc.LENGTHS:
        per = {ds: [rc.run_stream(rc.stream(ds, dev[ds]["others"], dev[ds]["probe"], s, n), facts[ds], wrong[ds])
                    for s in rc.SEEDS] for ds in DATASETS}
        name = "all" if n is None else str(n)
        for i, s in enumerate(rc.SEEDS):
            hits[f"{name}/{s}"] = {k for ds in DATASETS for k in per[ds][i]["hit_keys"]}
        n_hit = [len(hits[f"{name}/{s}"]) for s in rc.SEEDS]
        lengths.append({
            "length": name, "seeds": list(rc.SEEDS), "n_hit_by_seed": n_hit,
            "U_pp_by_seed": [100.0 * x / total for x in n_hit], "U_pp": 100.0 * sum(n_hit) / len(n_hit) / total,
            "share_of_wrong_rows": sum(n_hit) / len(n_hit) / len(keys) if keys else None,
            "by_dataset": {ds: {"n_stream": per[ds][0]["n_stream"], "capped": n is not None and per[ds][0]["n_stream"] < n,
                                "R": mean(x["n_recur"] / x["n_second_half"] for x in per[ds]),
                                "R_fact": mean(x["n_recur_fact"] / x["n_second_half"] for x in per[ds]),
                                "R_page": mean(x["n_recur_page"] / x["n_second_half"] for x in per[ds]),
                                "U_pp": mean(100.0 * x["n_hit"] / n_rows[ds] for x in per[ds]),
                                "U_outside_pool_pp": mean(100.0 * x["n_hit_outside_pool"] / n_rows[ds] for x in per[ds]),
                                "U_same_page_pp": mean(100.0 * x["n_hit_same_page"] / n_rows[ds] for x in per[ds]),
                                "by_seed": [{k: v for k, v in x.items() if k != "hit_keys"} for x in per[ds]]}
                           for ds in DATASETS}})
    at = next(x for x in lengths if x["length"] == str(rc.VERDICT_LENGTH))
    from_train = {}
    for ds in DATASETS:
        s = train[ds]["seen"]
        ws = [w for v in wrong[ds].values() for w in v]

        def rate(qs):
            fs = [facts[ds][q] for q in qs]
            return {"n": len(fs), "n_fact": sum(1 for x in fs if x.facts & s.facts),
                    "n_page": sum(1 for x in fs if x.pages & s.pages),
                    "n_any": sum(1 for x in fs if x.facts & s.facts or x.pages & s.pages)}
        from_train[ds] = {"probe300": rate(dev[ds]["probe"]), "dev_available": rate(dev[ds]["probe"] + dev[ds]["others"]),
                          "n_wrong_rows": len(ws),
                          "n_wrong_hit": sum(1 for w in ws if any(x & s.ents for x in w["missing"].values()))}
    out = {"thresholds": {"pass_pp": rc.PASS_PP, "drop_pp": rc.DROP_PP, "verdict_length": rc.VERDICT_LENGTH},
           "U_pp": at["U_pp"], "verdict": rc.verdict(at["U_pp"]) if full else "not_evaluated", "n_total": total,
           "n_wrong_rows": len(keys), "lengths": lengths, "train_to_dev_only_report": from_train}
    return out, {"t02.numeric.jsonl": [{"key": k, "hit": {n: k in v for n, v in hits.items()}} for k in keys]}


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


# ================================================================ 可读摘要
VERDICT_TEXT = {
    "jia": {"pass": "过线：可以做实验二（同预算 CPU 检索对照，仍不占卡）", "drop": "放弃",
            "stop_seed_identification": "停：先要解决种子识别，不进实验二",
            "conflict": "两条规则相反（部署种子过线、理想种子不过线），由 A 裁决"},
    "t01p": {"pass": "过线", "stop": "停：就算每跳都读对，链也闭合不了"},
    "t02": {"pass": "过线", "gray": "灰区：只考虑作附加模块", "stop": "停"}}


def render(s: dict) -> str:
    def say(part):
        v = s[part]["verdict"]
        return VERDICT_TEXT[part].get(v, {"not_evaluated": "未判定（部分运行）"}.get(v, "实现检查不通过，不下结论"))

    def pct(x):
        return "—" if x is None else f"{100 * x:.1f}%"
    j, a, b = s["jia"], s["t01p"], s["t02"]
    g = j["merged"]["group"]
    out = [f"# CPU 批摘要（{s['task']}，指南第 16 节）", "",
           "金标标注只用于诊断与上界，不是方法的输入。三项读数只用于停走判断；即使通过，也不自动进入占卡实验。", "",
           "| 读数 | 数值 | 门槛 | 判定 |", "|---|---|---|---|",
           f"| 甲：部署种子下的 n | {j['n_deploy']} / {j['merged']['n_total']} 题次，{j['deploy_pp']:.2f} 个百分点"
           f"（理想种子 {j['n_ideal']}，{j['ideal_pp']:.2f}） | ≥ 5 过线，2–5 只记录，< 2 放弃；理想种子也要 ≥ 5 | {say('jia')} |",
           f"| T0-①′：链级可达率 | {pct(a['chain_reach'])}（{a['merged']['n_chain']} / {a['merged']['n_questions']} 题） "
           f"| ≥ 60% | {say('t01p')} |",
           f"| T0-②：神谕上界 U（题流 ≤ {rc.VERDICT_LENGTH} 题） | {b['U_pp']:.2f} 个百分点 | ≥ 10 过线，3–10 灰区，< 3 停 "
           f"| {say('t02')} |", ""]
    if j.get("experiment2_expected_weak"):
        out += ["**实验二预期偏弱**：甲的 n 落在 5–10 个百分点，实验二要接近完美的排序才能过线。", ""]
    if not s["full_run"]:
        out += ["本次是部分运行（--first），数值只用来检查流程。", ""]
    out += ["## 甲：缺页怎样才够得着", "",
            f"主分组（草稿答错、无钥、池中已有部分金标页）{j['merged']['n_group']} 个题次，每个缺页归一类：", "",
            "| 种子 | 仅反向 | 仅正向 | 双向 | 都没有 | 可补一页 | 可全部补齐 | n |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v, name in (("ideal", "理想（池中金标页）"), ("deploy", "部署（池中前 4 个标题）")):
        t = g[v]
        out.append(f"| {name} | " + " | ".join(str(t["page_types"][c]) for c in jia.CODES)
                   + f" | {t['n_fill_one']} | {t['n_fill_all']} | {t['n_main']} |")
    out += ["", "前四列数缺页，后三列数题次。分数据集的 n（部署种子）："
            + "，".join(f"{ds} {x['group']['deploy']['n_main']}" for ds, x in j["by_dataset"].items()) + "。", "",
            f"部署种子的 {j['n_deploy']} 个题次里，{j['merged']['n_deploy_main_within_cap']} 个所依赖的种子至多被 {jia.INLINK_CAP} "
            f"个外页提及（反向预取一定看得到）；部署种子只留金标页时 n 为 {g['deploy_gold_seeds']['n_main']}。这两个数只报告。", "",
            "## T0-①′：已知桥值时能不能走到下一页", "", "| 数据集 | 题数 | 链级可达 | 桥跳可达 | 桥值与页标题对不上 |",
            "|---|---:|---:|---:|---:|"]
    for ds, x in a["by_dataset"].items():
        r = x["rates"]
        out.append(f"| {ds} | {x['n_questions']} | {pct(r['chain'])} | {pct(r['hop_reach'])} "
                   f"| {pct(r['value_not_title'])} |")
    why = {k: sum(t.get(k, 0) for t in a["train"][WIKI2]["types"].values()) for k in ("eligible", "no_hops")}
    out += ["", f"2Wiki 的 train 里有 {why['no_hops']} 题因三元组与支撑标题配不上而没有参加（有桥跳且配得上的 {why['eligible']} 题）。"
            "这些题的桥值更难对上，所以占比越大，链级可达率越偏高。"]
    out += ["", "## T0-②：题流多长才有复现", "", "| 题流长度 | U（个百分点） | " + " | ".join(f"R {ds}" for ds in DATASETS) + " |",
            "|---|---:|---:|---:|---:|"]
    for x in b["lengths"]:
        cells = [pct(x["by_dataset"][ds]["R"]) + (f"（只有 {x['by_dataset'][ds]['n_stream']} 题）"
                                                  if x["by_dataset"][ds]["capped"] else "") for ds in DATASETS]
        out.append(f"| {'全部可用' if x['length'] == 'all' else x['length']} | {x['U_pp']:.2f} | " + " | ".join(cells) + " |")
    bad = [k for k, v in s["implementation_checks"].items() if not v]
    out += ["", f"实现检查：{'全部通过' if not bad else '不通过：' + '、'.join(bad)}。用时 {s['elapsed_s']:.0f} 秒，GPU 0。", ""]
    return "\n".join(out)


# ================================================================ 主流程
def run_jobs(jobs: Dict[str, tuple], workers: int) -> Dict[str, object]:
    if workers <= 1:
        return {k: fn(*a) for k, (fn, *a) in jobs.items()}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut = {k: ex.submit(fn, *a) for k, (fn, *a) in jobs.items()}
        return {k: f.result() for k, f in fut.items()}


def same_as_d0(st: dict, d0: Optional[dict]) -> bool:
    keys = ("category", "n_gold", "n_gold_in_p0", "n_gold_in_pool", "draft_em", "n_key_none")
    return d0 is not None and all(d0.get(k) == st["d0"][k] for k in keys)


def stage_check(args) -> int:
    items = check_inputs(args, bm25_urls(args.bm25))
    bad = [x["item"] for x in items if not x["ok"]]
    print(bka.dump_ascii({"status": "ok" if not bad else "error", "stage": "check", "guide": "16.2", "task": TASK,
                          "failed": bad, "items": items}))
    if bad:
        log(f"{len(bad)} 项输入不符，停下回报（不找替代文件）：{', '.join(bad)}")
    return EXIT_INPUT if bad else EXIT_OK


def stage_run(args) -> int:
    t0 = time.time()
    spath = os.path.join(args.out_dir, SUMMARY)
    if os.path.exists(spath):
        raise InputError(f"{SUMMARY} 已存在：不覆盖（只完整运行一次；重做换 --out-dir）")
    urls = bm25_urls(args.bm25)
    bad = [x["item"] for x in check_inputs(args, urls) if not x["ok"]]
    if bad:
        raise InputError(f"输入核对不通过：{', '.join(bad)}（用 check 子命令看细节）")
    dev = {ds: load_dev(args, ds) for ds in DATASETS}
    cells: Dict[tuple, Dict[str, dict]] = {}
    recs, d0_same, gold = {}, True, {}
    for ds in DATASETS:
        titles = {q: bka.gold_titles_of(dev[ds]["by_id"][q], ds, q) for q in dev[ds]["probe"]}
        gold[ds] = {g for t in titles.values() for g in cv.gold_norms(t)}
        for bb in BACKBONES:
            recs[(ds, bb)], _ = bka.read_records(bka.stage_files(args.in_dir, "0a", ds, bb))
            miss = [q for q in dev[ds]["probe"] if q not in recs[(ds, bb)]]
            if miss:
                raise InputError(f"0a {ds} {bb} 缺 {len(miss)} 题")
            d0 = read_d0(args, ds, bb)
            cells[(ds, bb)] = {}
            for q in dev[ds]["probe"]:
                r = dev[ds]["by_id"][q]
                # 金标页都在库里（L0 = 0）先当作成立，扫库之后由 gold_titles_in_corpus_ok 核对
                try:
                    st = jia.row_state(recs[(ds, bb)][q], r["question"], bka.answers_of(r["golden_answers"]), titles[q],
                                       ds, gold[ds])
                except ValueError as e:                 # 0a 记录的段号与正文不等长
                    raise InputError(str(e)) from e
                cells[(ds, bb)][q] = st
                d0_same = d0_same and same_as_d0(st, d0.get(q))
    facts, finfo = {}, {}
    for ds in DATASETS:
        facts[ds], finfo[ds] = dev_facts(ds, dev[ds])
    jobs = {}
    for ds in DATASETS:
        sts = [st for k, v in cells.items() if k[0] == ds for st in v.values() if st["missing_pool"]]
        seeds = {s for st in sts for s in st["ideal"] + st["deploy"]}
        jobs[f"scan/{ds}"] = (mt.scan, ds, c1.corpus_path(corpus_root(), ds),
                              seeds | {p for st in sts for p in st["missing_pool"]}, seeds)
        known = rc.Facts(*(frozenset().union(*(f[i] for f in facts[ds].values())) for i in range(3)))
        jobs[f"train/{ds}"] = (train_job, ds, wiki2_path("train") if ds == WIKI2 else flash_path(ds, "train"), known,
                               *train_bans(args, ds), args.first or cr.N_PER_DATASET)
    log(f"扫描三个 C1 库与三份 train（{args.workers} 个进程）")
    done = run_jobs(jobs, args.workers)
    scans = {ds: done[f"scan/{ds}"] for ds in DATASETS}
    train = {ds: done[f"train/{ds}"] for ds in DATASETS}
    full = (args.first is None and all(len(v) == N_PER_CELL for v in cells.values())
            and all(len(train[ds]["sample"]) == cr.N_PER_DATASET for ds in cr.DATASETS))
    try:
        t01p, n2 = part_t01p(train, scans, urls, full)
    except RuntimeError as e:
        print(bka.dump_ascii({"status": "error", "stage": "run", "error": no_paths(e)}))
        log(f"检索出错，没有写结果：{no_paths(e)}")
        return EXIT_RUNTIME
    ja, n1 = part_jia(cells, scans, full)
    t02, n3 = part_t02(cells, dev, facts, train, full)
    records = {ds: c1.read_record(corpus_root(), ds)["corpus"] for ds in DATASETS}
    checks = {
        "corpus_ok": all(scans[ds].n_lines == records[ds]["lines"] and scans[ds].sha256 == records[ds]["sha256"]
                         and scans[ds].ids_sequential for ds in DATASETS),
        "pool_in_corpus_ok": all(scans[k[0]].same_text(i, t) for k, rs in recs.items() for q in cells[k]
                                 for i, t in zip(rs[q].get("pool_ids") or [], rs[q].get("pool_texts") or [])),
        "gold_titles_in_corpus_ok": all(gold[ds] <= scans[ds].pages for ds in DATASETS),
        "d0_rows_match_ok": d0_same,
        "dev_facts_ok": all(x["n_without_facts"] <= MAX_BAD_SHARE * x["n_questions"] for x in finfo.values()),
        "bm25_hits_in_corpus_ok": t01p["n_hits_not_in_corpus"] == 0,
        "t01p_gold_pages_in_corpus_ok":
            t01p["merged"]["n_gold_page_not_in_corpus"] <= MAX_BAD_SHARE * t01p["merged"]["n_hops"]}
    ok = all(checks.values())
    if not ok:
        for p in (ja, t01p, t02):
            p["verdict"] = "implementation_check_failed"
    summary = {
        "status": "ok" if ok else "check_failed", "stage": "cpu_batch", "guide": "16", "task": TASK, "setting": "C1",
        "first": args.first, "full_run": full, "gold_annotations": "diagnosis_and_upper_bound_only",
        "auto_proceed_to_gpu": False, "gpu_hours": 0, "implementation_checks": checks,
        "rejudge_counts": {
            "jia": {"n_total": ja["merged"]["n_total"], "n_group": ja["merged"]["n_group"],
                    "n_deploy_main_within_cap": ja["merged"]["n_deploy_main_within_cap"],
                    **{v: {k: ja["merged"]["group"][v][k] for k in ("n_fill_one", "n_fill_all", "n_main", "n_any_rev")}
                       for v in jia.VARIANTS}},
            "t01p": {k: t01p["merged"][k] for k in ("n_questions", "n_chain", "n_chain_fill", "n_chain_bm25",
                                                     "n_chain_all_hops", "n_bridge_hops", "n_hop_reach")},
            "t02": {"n_total": t02["n_total"], "n_wrong_rows": t02["n_wrong_rows"],
                    "n_hit_by_length_and_seed": {x["length"]: x["n_hit_by_seed"] for x in t02["lengths"]},
                    "n_hit_outside_pool_by_length_and_seed": {
                        x["length"]: [sum(d["by_seed"][i]["n_hit_outside_pool"] for d in x["by_dataset"].values())
                                      for i in range(len(rc.SEEDS))] for x in t02["lengths"]}}},
        "jia": ja, "t01p": t01p, "t02": t02,
        "dev": {ds: {"n_probe": len(dev[ds]["probe"]), "n_other_available": len(dev[ds]["others"]),
                     "n_confirm_excluded": dev[ds]["n_confirm"], **finfo[ds]} for ds in DATASETS},
        "elapsed_s": round(time.time() - t0, 1)}
    os.makedirs(args.out_dir, exist_ok=True)
    for name, rows in {**n1, **n2, **n3}.items():
        bka.write_atomic(os.path.join(args.out_dir, name), "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows))
    bka.write_atomic(os.path.join(args.out_dir, REPORT), render(summary))
    bka.write_atomic(spath, bka.dump_ascii(summary))
    print(bka.dump_ascii({**{k: summary[k] for k in ("status", "full_run", "implementation_checks", "rejudge_counts",
                                                     "elapsed_s")},
                          "verdicts": {k: summary[k]["verdict"] for k in ("jia", "t01p", "t02")}}))
    if not ok:
        log("实现检查不通过：不下结论，停下回报。" + json.dumps(checks))
    return EXIT_OK if ok else EXIT_CHECK


# ================================================================ 命令行
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="指南第 16 节：零 GPU 的 CPU 批（甲的可达性分解、T0-①′、T0-②）")
    sub = ap.add_subparsers(dest="stage", required=True)
    for name, text in (("check", "逐项核对输入（只读）"), ("run", "核对输入后算三项读数并写结果")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--in-dir", default=os.path.join("runs", "c1", "bka"), help="C1 的 0a 目录")
        p.add_argument("--d0-dir", default=os.path.join("runs", "c1", "n2"), help="C1 的 D0 目录")
        p.add_argument("--ids-dir", default=None, help="题号清单目录；默认 $STEPRAG_DATA_DIR/qids")
        p.add_argument("--bm25", action="append", default=[], metavar="数据集=接口",
                       help="C1 的 BM25 接口，2wikimultihopqa 与 musique 各给一次")
        if name == "run":
            p.add_argument("--out-dir", default=os.path.join("runs", "c1", "cpu_batch"))
            p.add_argument("--first", type=bka._pos_int, default=None, help="冒烟：probe300 与 T0-①′ 的题都只取前 n 题（不判定）")
            p.add_argument("--workers", type=bka._pos_int, default=6, help="扫库与读 train 的进程数（默认 6）")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return {"check": stage_check, "run": stage_run}[args.stage](args)
    except (InputError, QidListError, kd.StructureError, c1.C1Error, cp.CorpusError) as e:
        print(json.dumps({"status": "error", "stage": args.stage, "error": no_paths(e)}, ensure_ascii=True))
        log(f"输入有误：{no_paths(e)}")
        return EXIT_INPUT


if __name__ == "__main__":
    sys.exit(main())
