#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指南第 11.3 节：T0（零 GPU）。读第 10.2 节 0a 已有的池子记录，按 K1 的链规则（k1probe/chains.py）建链，
计算 T0-K1 与 T0-K2 的量，并按运行前写死的门槛给出判定。只用 CPU，不加载模型、不检索。

输入：
  --in-dir（默认 runs/bka）下的 0a.<数据集>.<骨干>[.s<k>of<n>].jsonl（第 10.2 节，每题含 draft、pool_texts）；
  $STEPRAG_DATA_DIR/<数据集>/questions.jsonl（金标答案与金标支撑标题，读法与 bka_probe 相同）；
  $STEPRAG_DATA_DIR/qids/<数据集>_probe300.json（与第 10.2 节 (b) 的构造逐题核对）。
输出（--out-dir，默认 runs/k1t0；已有 t0.summary.json 时拒绝覆盖）：
  t0.summary.json                    计数、比例、门槛与判定（纯 ASCII，同时打印到标准输出）
  t0.<数据集>.<骨干>.numeric.jsonl    每题一行，只有题号、题型与数值标记（不含正文、标题、答案），供回传

每个（题, 骨干）的量（定义见指南第 11.3 节 (c)；“链”指 chains.py 文法内的路径链或并联链）：
  answer_kind   金标答案的类别：yesno / entity（不在问题里）/ in_question / none
  avail         成链可得：entity 题，有一条链的某页含规范化金标答案（任一别名，整词序列）；
                in_question 与 yesno 题，有一条链含全部金标标题的页面（这两类题“链中含答案”恒真或恒假，不能用）
  chain_ok      有一条链含全部金标标题的页面（entity 题还要该链某页含答案）——只报告
  *_topM        同上，但只看实际会读的前 M = 12 条链——只报告
  exact_joinable  T0-K2：全部金标标题都有页面在池中，且能从“与锚点同名的金标页”只经精确度为 1 的连边与金标页走遍
  draft_wrong   草稿（0a 的 draft，即 Single(q, P0) 的回答）strict_line EM = 0；包含式另报
U = P(draft_wrong ∧ avail)，分母为全部（题, 骨干），路由题计入分母、不计入分子。

判定（只在完整运行时给出：三个数据集、两个骨干、每格 300 题齐全、未用 --first；否则为 not_evaluated）：
  T0-K1 通过 ⇔ 合并 U ≥ 8.0 个百分点，且 P(avail | 非路由 ∧ 池中至少有一个金标标题的页面) ≥ 0.50；否则 K1 出局。
  T0-K2：合并 P(exact_joinable | 非路由) ≥ 0.30 时 K2 保留做 J1b 的资格（还要 J1 的 H1 成立），否则 K2 关闭。
门槛比较留 1e-9 的浮点容差。退出码：0 正常；2 参数或输入有误（标准输出为 {"status": "error", ...}）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import bka_probe as bka  # noqa: E402
from k1probe import chains as ch  # noqa: E402
from steprag.text import entity_answer, normalize_answer, score_all  # noqa: E402

# ================================================================ 预先登记的数值（指南第 11.3 节，不得事后修改）
DATASETS = bka.DATASETS
BACKBONES = bka.RULE_BACKBONES
N_PER_CELL = bka.PROBE_N
U_MIN_PP = 8.0               # T0-K1：U ≥ 8 个百分点（合并口径）
AVAIL_MIN = 0.50             # T0-K1：P(avail | 池中有金标页) ≥ 0.50
K2_JOIN_MIN = 0.30           # T0-K2：P(exact_joinable | 非路由) ≥ 0.30
EPS = 1e-9
EXIT_OK, EXIT_INPUT = 0, 2
InputError = bka.InputError
FLAGS = ("avail", "avail_topM", "chain_ok", "chain_ok_topM", "exact_joinable")


def log(msg: str) -> None:
    print(f"[k1_t0] {msg}", file=sys.stderr, flush=True)


# ================================================================ 单题
def answer_kind(golds: Sequence[str], question: str) -> Tuple[str, List[str]]:
    norm = [n for n in (normalize_answer(a) for a in golds) if n]
    if not norm:
        return "none", []
    if any(n in ("yes", "no") for n in norm):
        return "yesno", []
    ents = sorted({e for e in (entity_answer(a, question) for a in golds) if e})
    return ("entity", ents) if ents else ("in_question", [])


_TYPE_SAFE = re.compile(r"[^A-Za-z0-9_\-]")


def question_type(row: dict, ds: str) -> str:
    """题型（只报告）：2Wiki、HotpotQA 取 metadata.type；MuSiQue 取子问题数（"2hop" 等）。读不到记 unknown。"""
    md = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    if ds == "musique":
        qd = md.get("question_decomposition")
        return f"{len(qd)}hop" if isinstance(qd, list) and qd else "unknown"
    t = md.get("type")
    if not isinstance(t, str):
        return "unknown"
    return _TYPE_SAFE.sub("", t)[:32] or "unknown"


def _popcount(x: int) -> int:
    return bin(x).count("1")


def analyze(rec: dict, question: str, golds: Sequence[str], gold_titles: Sequence[str], ds: str,
            m: int = ch.M_CHAINS) -> dict:
    """一个（题, 骨干）的 T0 量（只有数值与标记）。"""
    kind, ents = answer_kind(golds, question)
    gnorm = list(dict.fromkeys(n for n in (normalize_answer(t) for t in gold_titles) if n))
    n_gold = len(gnorm)
    sc = score_all(rec.get("draft") or "", golds, ds)
    out = {"qid": str(rec["qid"]), "routed": bool(rec.get("routed")), "answer_kind": kind, "n_gold_titles": n_gold,
           "draft_em": int(sc["strict_line"]["em"]), "draft_contain": int(sc["strict_line"]["contain"]),
           "n_pool": 0, "n_pages": 0, "n_anchors": 0, "n_candidates": 0, "n_selected": 0, "n_gold_in_pool": 0,
           "all_gold_in_pool": False, "answer_in_pool": False, "overflow": False}
    out.update({f: False for f in FLAGS})
    out["draft_wrong"] = out["draft_em"] == 0
    out["draft_wrong_contain"] = out["draft_contain"] == 0
    if out["routed"]:
        return out
    texts = rec.get("pool_texts") or []
    if len(texts) != len(rec.get("pool_ids") or []):
        raise InputError(f"0a 题 {out['qid']} 的 pool_ids 与 pool_texts 长度不同")
    out["n_pool"] = len(texts)
    try:
        cs = ch.build_chains(question, texts, list(range(1, len(texts) + 1)), ds, m)
    except ch.ChainOverflow:
        out["overflow"] = True
        return out
    pages = cs.pages
    gbits = [sum(1 << i for i, g in enumerate(gnorm) if normalize_answer(p.title) == g) for p in pages]
    abit = 1 << n_gold
    abits = [abit if kind == "entity" and any(ch.contains_norm(p.norm_text, e) for e in ents) else 0 for p in pages]
    bits = [g | a for g, a in zip(gbits, abits)]
    have = 0
    for b in bits:
        have |= b
    full = (1 << n_gold) - 1
    out.update(n_pages=len(pages), n_anchors=len(cs.anchors), n_candidates=len(cs.candidates),
               n_selected=len(cs.selected), n_gold_in_pool=_popcount(have & full),
               all_gold_in_pool=n_gold > 0 and (have & full) == full, answer_in_pool=bool(have & abit))
    t_avail = abit if kind == "entity" else (full if n_gold > 0 else None)
    t_ok = (full | (abit if kind == "entity" else 0)) if n_gold > 0 else None
    try:
        for name, t in (("avail", t_avail), ("chain_ok", t_ok)):
            feasible = t is not None and (have & t) == t
            out[name] = feasible and ch.cover_exists(cs, bits, t)
            out[name + "_topM"] = feasible and ch.selected_cover(cs, bits, t)
        out["exact_joinable"] = n_gold > 0 and ch.exact_joinable(cs, gbits, n_gold)
    except ch.ChainOverflow:
        out["overflow"] = True
        out.update({f: False for f in FLAGS})
    return out


# ================================================================ 汇总
def _rate(a: int, b: int) -> Optional[float]:
    return a / b if b else None


def cell_counts(rows: Sequence[dict]) -> dict:
    nr = [r for r in rows if not r["routed"]]
    pool_gold = [r for r in nr if r["n_gold_in_pool"] > 0]
    all_gold = [r for r in nr if r["all_gold_in_pool"]]
    c = {"n": len(rows), "n_routed": len(rows) - len(nr), "n_nonrouted": len(nr),
         "n_with_anchor": sum(1 for r in nr if r["n_anchors"] > 0),
         "n_pool_gold": len(pool_gold), "n_all_gold": len(all_gold), "n_overflow": sum(1 for r in nr if r["overflow"]),
         "n_draft_wrong": sum(1 for r in nr if r["draft_wrong"]),
         "n_draft_wrong_contain": sum(1 for r in nr if r["draft_wrong_contain"])}
    for f in FLAGS:
        c[f"n_{f}"] = sum(1 for r in nr if r[f])
    c["n_U"] = sum(1 for r in nr if r["draft_wrong"] and r["avail"])
    c["n_U_contain"] = sum(1 for r in nr if r["draft_wrong_contain"] and r["avail"])
    c["n_U_strict"] = sum(1 for r in nr if r["draft_wrong"] and r["chain_ok"])
    c["n_U_topM"] = sum(1 for r in nr if r["draft_wrong"] and r["avail_topM"])
    c["n_avail_in_pool_gold"] = sum(1 for r in pool_gold if r["avail"])
    c["n_chain_ok_in_all_gold"] = sum(1 for r in all_gold if r["chain_ok"])
    c["n_chain_ok_topM_in_all_gold"] = sum(1 for r in all_gold if r["chain_ok_topM"])
    c["kinds"] = {k: sum(1 for r in nr if r["answer_kind"] == k) for k in ("entity", "in_question", "yesno", "none")}
    return c


def cell_rates(c: dict) -> dict:
    n = c["n"]
    return {
        "U_pp": 100.0 * c["n_U"] / n if n else None,
        "U_contain_pp": 100.0 * c["n_U_contain"] / n if n else None,
        "U_strict_pp": 100.0 * c["n_U_strict"] / n if n else None,
        "U_topM_pp": 100.0 * c["n_U_topM"] / n if n else None,
        "avail_given_pool_gold": _rate(c["n_avail_in_pool_gold"], c["n_pool_gold"]),
        "chain_ok_given_all_gold": _rate(c["n_chain_ok_in_all_gold"], c["n_all_gold"]),
        "chain_ok_topM_given_all_gold": _rate(c["n_chain_ok_topM_in_all_gold"], c["n_all_gold"]),
        "exact_joinable_given_nonrouted": _rate(c["n_exact_joinable"], c["n_nonrouted"]),
        "anchor_found_given_nonrouted": _rate(c["n_with_anchor"], c["n_nonrouted"]),
        "draft_wrong_share_nonrouted": _rate(c["n_draft_wrong"], c["n_nonrouted"]),
    }


def merge_counts(cells: Sequence[dict]) -> dict:
    out: dict = {}
    for c in cells:
        for k, v in c.items():
            if isinstance(v, dict):
                d = out.setdefault(k, {})
                for kk, vv in v.items():
                    d[kk] = d.get(kk, 0) + vv
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = out.get(k, 0) + v
    return out


def by_type(rows: Sequence[dict], types: Dict[str, str]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for r in rows:
        t = types.get(r["qid"], "unknown")
        d = out.setdefault(t, {"n": 0, "n_nonrouted": 0, "n_avail": 0, "n_chain_ok": 0, "n_exact_joinable": 0})
        d["n"] += 1
        if not r["routed"]:
            d["n_nonrouted"] += 1
            d["n_avail"] += int(r["avail"])
            d["n_chain_ok"] += int(r["chain_ok"])
            d["n_exact_joinable"] += int(r["exact_joinable"])
    return out


def verdicts(rates: dict) -> dict:
    u, a, j = rates["U_pp"], rates["avail_given_pool_gold"], rates["exact_joinable_given_nonrouted"]
    k1_u = u is not None and u >= U_MIN_PP - EPS
    k1_a = a is not None and a >= AVAIL_MIN - EPS
    return {"T0_K1_U": k1_u, "T0_K1_avail": k1_a, "T0_K1": "pass" if (k1_u and k1_a) else "fail",
            "T0_K2": "j1b_eligible" if (j is not None and j >= K2_JOIN_MIN - EPS) else "closed"}


# ================================================================ 主流程
def run(args) -> int:
    dss = list(dict.fromkeys(args.datasets))
    bbs = list(dict.fromkeys(args.backbones))
    summary_path = os.path.join(args.out_dir, "t0.summary.json")
    if not args.dry_run and os.path.exists(summary_path):
        raise InputError(f"{summary_path} 已存在：不覆盖（换 --out-dir；第 0 阶段只完整运行一次）")
    t0 = time.time()
    cells, exports, all_rows, types_all, missing_all = [], {}, [], {}, []
    for ds in dss:
        file_ids, by_id = bka.read_question_rows(os.path.join(bka.data_dir(), ds, "questions.jsonl"), args.id_field)
        ns = SimpleNamespace(ids_dir=args.ids_dir, first=args.first)
        qids = bka.load_probe_qids(ns, ds, file_ids)
        miss = [q for q in qids if q not in by_id]
        if miss:
            raise InputError(f"{ds}：清单中 {len(miss)} 个题号在题集里找不到，前 5 个：{json.dumps(miss[:5])}")
        types = {q: question_type(by_id[q], ds) for q in qids}
        types_all.update({(ds, q): t for q, t in types.items()})
        for bb in bbs:
            files = bka.stage_files(args.in_dir, "0a", ds, bb)
            recs, bad = bka.read_records(files)
            missing = [q for q in qids if q not in recs]
            if missing and not args.allow_incomplete:
                raise InputError(f"0a {ds} {bb} 缺 {len(missing)} 题（找到 {len(files)} 个文件）：T0 要求 0a 完整"
                                 "（查看部分结果时加 --allow-incomplete）")
            if missing:
                missing_all.append(f"{ds}/{bb} missing {len(missing)}")
            rows = []
            for q in qids:
                if q not in recs:
                    continue
                row = by_id[q]
                question = bka._question_text(row, args.question_field, q)
                golds = bka.answers_of(row.get(args.answers_field))
                rows.append(analyze(recs[q], question, golds, bka.gold_titles_of(row, ds, q), ds))
            c = cell_counts(rows)
            cells.append({"dataset": ds, "backbone": bb, "n_files": len(files), "bad_lines": bad,
                          "n_missing": len(missing), **c, "rates": cell_rates(c), "by_type": by_type(rows, types)})
            exports[(ds, bb)] = [dict(r, qtype=types[r["qid"]]) for r in rows]
            all_rows.extend(rows)
    merged = merge_counts([{k: v for k, v in c.items() if k not in ("rates", "by_type")} for c in cells])
    full = (args.first is None and set(dss) == set(DATASETS) and set(bbs) == set(BACKBONES) and not missing_all
            and all(c["n"] == N_PER_CELL for c in cells))
    rates = cell_rates(merged)
    v = verdicts(rates)
    summary = {
        "status": "ok", "stage": "t0", "guide": "11.3", "first": args.first, "datasets": dss, "backbones": bbs,
        "full_run": full, "rules": {"M": ch.M_CHAINS, "H_max": ch.H_MAX, "prior_c": ch.PRIOR_C,
                                     "partial_link": ch.PARTIAL_LINK, "union_side_topk": ch.UNION_SIDE_TOPK},
        "thresholds": {"U_min_pp": U_MIN_PP, "avail_min": AVAIL_MIN, "k2_join_min": K2_JOIN_MIN, "eps": EPS},
        "merged": merged, "merged_rates": rates,
        "verdict": v if full else {"T0_K1": "not_evaluated", "T0_K2": "not_evaluated",
                                   "reason": "partial run (--first, a subset, or incomplete 0a)"},
        "incomplete": missing_all, "cells": cells, "elapsed_s": round(time.time() - t0, 1),
    }
    if not args.dry_run:
        os.makedirs(args.out_dir, exist_ok=True)
        for (ds, bb), rows in exports.items():
            bka.write_atomic(os.path.join(args.out_dir, f"t0.{ds}.{bb}.numeric.jsonl"),
                             "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows))
        bka.write_atomic(summary_path, bka.dump_ascii(summary))
    print(bka.dump_ascii(summary))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="指南第 11.3 节：T0（零 GPU，读 0a 池子记录）")
    ap.add_argument("--in-dir", default=os.path.join("runs", "bka"), help="0a 结果目录（默认 runs/bka）")
    ap.add_argument("--out-dir", default=os.path.join("runs", "k1t0"), help="结果目录（默认 runs/k1t0）")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    ap.add_argument("--first", type=bka._pos_int, default=None, help="只用清单的前 n 题（冒烟用；判定记 not_evaluated）")
    ap.add_argument("--ids-dir", default=None, help="题号清单目录；默认 $STEPRAG_DATA_DIR/qids")
    ap.add_argument("--id-field", default="id")
    ap.add_argument("--question-field", default="question")
    ap.add_argument("--answers-field", default="golden_answers")
    ap.add_argument("--allow-incomplete", action="store_true", help="0a 不全时也给出部分统计（判定记 not_evaluated）")
    ap.add_argument("--dry-run", action="store_true", help="照常计算并打印，不写文件")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except InputError as e:
        print(json.dumps({"status": "error", "stage": "t0", "error": str(e)}, ensure_ascii=True))
        log(f"输入有误：{e}")
        return EXIT_INPUT


if __name__ == "__main__":
    sys.exit(main())
