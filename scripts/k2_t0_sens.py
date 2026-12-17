#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指南第 15.1 节（W1-1217-05）：零 GPU 的敏感性计数——按原来源（FlashRAG dev 的 metadata.context）重算 T0-K2 的合并值。
只用 CPU 与标准库：不联网、不检索、不加载模型、不写库。规则运行前写死：

  Q47   用建库的同一段代码（n2probe/c1.py 的 build_corpus，sink = None，不写文件）在 HotpotQA 的 train 与原来源 dev
        （--dev-orig，即 $STEPRAG_DATA_DIR/hotpotqa/questions.jsonl）上求 found；wanted 取 probe300 的金标标题，读法与
        规范化同 c1_corpus.py build（bka.gold_titles_of、cover.gold_norms；题号清单按第 10.2 节 (b) 逐题核对）。
        Q47 = probe300 中至少有一个金标标题不在 found 里的题。
        实现检查：两个源文件的题数与 C1 建库记录相同（train 90,447、dev 7,405），n_gold_titles_found = 547，|Q47| = 47
        （#18、DL-1217-01）；不符即停（退出码 3），只回传这几个数，不往下算。
        只报告：改用 T0 的规范化（对源文件里的原始标题直接 normalize_answer：不先合并空白、不跳过空正文的段）时 Q47 是否
        不变；有差别时两种都报。
  计数  只读 t0.summary.json 与 6 个 t0.<数据集>.<骨干>.numeric.jsonl。先核对：6 个文件中非路由题次之和为 1,678、
        exact_joinable 之和为 519，逐格与 t0.summary.json 相同（不符即停，退出码 3）。再算：
          Y    Q47 在两个骨干下的非路由题次数
          X    这 Y 个题次里，C1 T0 中 exact_joinable 为 true 的个数（按骨干分列）
          S_a  (519 − X) / 1678（主）：按原来源，Q47 不可能 exact_joinable，其余题次不变
          S_b  (519 − X) / (1678 − Y)（副）：把 Q47 排除在外
          逐骨干的 S_a 与 S_b（分母、分子取该骨干三个数据集之和）
输出只有计数与比例（ASCII JSON），不含题目文字与题号。用法（15.1 (e)，写死）：只报告，不改 T0-K2 已登记的判定
j1b_eligible；W1-1217-05 定：S_a 不论高低，J1b 照做，S_a 写进报告与论文。
退出码：0 正常；2 参数或输入有误（文件缺失、结果已存在、字段读不到）；3 实现检查不通过。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import bka_probe as bka  # noqa: E402
from k1probe import data as kd  # noqa: E402
from n2probe import c1 as c1m, cover as cv  # noqa: E402
from steprag.text import normalize_answer  # noqa: E402

# ================================================================ 预先登记的数值（指南第 15.1 节，不得事后修改）
TASK = "W1-1217-05"
DS = "hotpotqa"
DATASETS = bka.DATASETS
BACKBONES = bka.RULE_BACKBONES
EXPECT_FOUND = 547           # #18、DL-1217-01：按原来源，probe300 的 598 个金标标题中在库 547 个
EXPECT_Q47 = 47              # 按原来源缺金标标题的题数
EXPECT_NONROUTED = 1678      # #21：T0 的非路由题次
EXPECT_EJ = 519              # #21：其中 exact_joinable
K2_JOIN_MIN = 0.30           # T0-K2 的门槛（只用来报告 S_a、S_b 是否不低于它）
EPS = 1e-9
EXIT_OK, EXIT_INPUT, EXIT_CHECK = 0, 2, 3
InputError = bka.InputError


def log(msg: str) -> None:
    print(f"[k2_t0_sens] {msg}", file=sys.stderr, flush=True)


def probe_gold(args) -> Dict[str, List[str]]:
    """probe300 → 规范化的金标标题（与 c1_corpus.py 的 probe_reference 同一读法）。"""
    file_ids, by_id = bka.read_question_rows(args.dev_orig, args.id_field)
    ns = SimpleNamespace(ids_dir=args.ids_dir, first=None)
    qids = bka.load_probe_qids(ns, DS, file_ids)
    miss = [q for q in qids if q not in by_id]
    if miss:
        raise InputError(f"{DS}：probe300 中 {len(miss)} 个题号在原来源 dev 里找不到")
    return {q: cv.gold_norms(bka.gold_titles_of(by_id[q], DS, q)) for q in qids}


def raw_titles(paths: Sequence[str]) -> Set[str]:
    """只报告用：两个源文件里全部段落的原始标题直接 normalize_answer（T0 的规范化；不合并空白、不跳过空正文的段）。"""
    out: Set[str] = set()
    for path in paths:
        n = 0
        for row in kd.iter_jsonl(path):
            n += 1
            if not isinstance(row, dict):
                continue
            try:
                _, paras = c1m.paragraphs_of(row, DS, str(row.get("id", f"#{n}")))
            except kd.StructureError:
                continue
            for t, _ in paras:
                v = normalize_answer(str(t))
                if v:
                    out.add(v)
    return out


def missing_questions(gold_by_q: Dict[str, List[str]], found: Set[str]) -> List[str]:
    return [q for q, gs in gold_by_q.items() if any(g not in found for g in gs)]


def read_t0(t0_dir: str) -> Tuple[Dict[Tuple[str, str], Dict[str, dict]], Dict[str, bool], dict]:
    """6 个 numeric 文件（按格、按题号）与核对结果。"""
    sp = os.path.join(t0_dir, "t0.summary.json")
    try:
        with open(sp, encoding="utf-8") as f:
            summ = json.load(f)
    except (OSError, ValueError) as e:
        raise InputError(f"读不到 t0.summary.json：{e}") from e
    cells = {(c.get("dataset"), c.get("backbone")): c for c in summ.get("cells", [])}
    rows: Dict[Tuple[str, str], Dict[str, dict]] = {}
    tot_nr = tot_ej = 0
    cell_ok = True
    counts = {}
    for ds in DATASETS:
        for bb in BACKBONES:
            p = os.path.join(t0_dir, f"t0.{ds}.{bb}.numeric.jsonl")
            if not os.path.isfile(p):
                raise InputError(f"缺 t0.{ds}.{bb}.numeric.jsonl")
            with open(p, encoding="utf-8") as f:
                rs = [json.loads(x) for x in f if x.strip()]
            nr = sum(1 for r in rs if not r["routed"])
            ej = sum(1 for r in rs if not r["routed"] and r["exact_joinable"])
            tot_nr += nr
            tot_ej += ej
            c = cells.get((ds, bb)) or {}
            if c.get("n_nonrouted") != nr or c.get("n_exact_joinable") != ej:
                cell_ok = False
            counts[f"{ds}/{bb}"] = {"n_nonrouted": nr, "n_exact_joinable": ej}
            rows[(ds, bb)] = {str(r["qid"]): r for r in rs}
    merged = summ.get("merged") or {}
    checks = {"nonrouted_is_1678": tot_nr == EXPECT_NONROUTED, "exact_joinable_is_519": tot_ej == EXPECT_EJ,
              "cells_match_summary": cell_ok,
              "merged_match_summary": merged.get("n_nonrouted") == tot_nr and merged.get("n_exact_joinable") == tot_ej}
    return rows, checks, {"n_nonrouted": tot_nr, "n_exact_joinable": tot_ej, "cells": counts}


def _ratio(a: int, b: int) -> Optional[float]:
    return a / b if b else None


def sensitivity(rows: Dict[Tuple[str, str], Dict[str, dict]], q47: Sequence[str]) -> dict:
    """Y、X、S_a、S_b（合并与逐骨干）。"""
    out = {"by_backbone": {}}
    tot_nr = tot_ej = Y = X = 0
    for bb in BACKBONES:
        nr_bb = sum(1 for ds in DATASETS for r in rows[(ds, bb)].values() if not r["routed"])
        ej_bb = sum(1 for ds in DATASETS for r in rows[(ds, bb)].values() if not r["routed"] and r["exact_joinable"])
        cell = rows[(DS, bb)]
        y = [q for q in q47 if q in cell and not cell[q]["routed"]]
        x = sum(1 for q in y if cell[q]["exact_joinable"])
        out["by_backbone"][bb] = {"n_nonrouted": nr_bb, "n_exact_joinable": ej_bb, "Y": len(y), "X": x,
                                  "S_orig": _ratio(ej_bb, nr_bb), "S_a": _ratio(ej_bb - x, nr_bb),
                                  "S_b": _ratio(ej_bb - x, nr_bb - len(y))}
        tot_nr += nr_bb
        tot_ej += ej_bb
        Y += len(y)
        X += x
    sa, sb = _ratio(tot_ej - X, tot_nr), _ratio(tot_ej - X, tot_nr - Y)
    out.update(n_nonrouted=tot_nr, n_exact_joinable=tot_ej, Y=Y, X=X, S_orig=_ratio(tot_ej, tot_nr), S_a=sa, S_b=sb,
               S_a_ge_0_30=sa is not None and sa >= K2_JOIN_MIN - EPS,
               S_b_ge_0_30=sb is not None and sb >= K2_JOIN_MIN - EPS,
               X_needed_to_fall_below=None)
    # 只报告：合并值跌破 0.30 所需的最小 X（519 − X < 0.30 × 1678）
    need = 0
    while tot_nr and (tot_ej - need) / tot_nr >= K2_JOIN_MIN - EPS:
        need += 1
    out["X_needed_to_fall_below"] = need if tot_nr else None
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="指南第 15.1 节：按原来源重算 T0-K2 合并值的敏感性计数（CPU）")
    ap.add_argument("--t0-dir", required=True, help="T0 的结果目录（runs/c1/k1t0）")
    ap.add_argument("--train", required=True, help="HotpotQA 的 train（$STEPRAG_DATA_DIR/hotpotqa/train.jsonl）")
    ap.add_argument("--dev-orig", required=True, help="原来源 dev（$STEPRAG_DATA_DIR/hotpotqa/questions.jsonl）")
    ap.add_argument("--out", default=None, help="结果文件（runs/c1/j1b/k2_t0_sens.json）；已存在时拒绝覆盖")
    ap.add_argument("--ids-dir", default=None, help="题号清单目录；默认 $STEPRAG_DATA_DIR/qids")
    ap.add_argument("--id-field", default="id")
    ap.add_argument("--dry-run", action="store_true", help="照常计算并打印，不写文件")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not args.dry_run and not args.out:
            raise InputError("不加 --dry-run 时要给 --out")
        if args.out and os.path.exists(args.out) and not args.dry_run:
            raise InputError(f"{os.path.basename(args.out)} 已存在：不覆盖（只完整运行一次）")
        for what, p in (("train", args.train), ("原来源 dev", args.dev_orig)):
            if not os.path.isfile(p):
                raise InputError(f"找不到 {what} 源文件 {os.path.basename(p)}")
        gold_by_q = probe_gold(args)
        wanted = {g for gs in gold_by_q.values() for g in gs}
        try:
            res = c1m.build_corpus(DS, {"train": args.train, "dev": args.dev_orig}, wanted, sink=None, log=log)
        except c1m.SourceError as e:
            raise InputError(f"源文件的结构读不到：{e}") from e
        found = res["found"]
        q47 = missing_questions(gold_by_q, found)
        rows_src = {s: res["sources"][s]["rows"] for s in c1m.SPLITS}
        n_found = len(wanted & found)
        impl = {"source_rows_ok": rows_src == c1m.EXPECTED_ROWS[DS], "n_gold_titles_found_is_547": n_found == EXPECT_FOUND,
                "q47_is_47": len(q47) == EXPECT_Q47}
        head = {"stage": "k2_t0_sens", "guide": "15.1", "task": TASK, "dataset": DS, "source_rows": rows_src,
                "n_probe_questions": len(gold_by_q), "n_gold_titles": len(wanted), "n_gold_titles_found": n_found,
                "n_q47": len(q47), "implementation_checks": impl}
        if not all(impl.values()):
            print(bka.dump_ascii(dict(status="check_failed", **head)))
            log("Q47 的实现检查不通过：停下回报这几个数，不往下算（15.1 (b)）")
            return EXIT_CHECK
        alt = raw_titles([args.train, args.dev_orig])
        q47_alt = missing_questions(gold_by_q, alt)
        rows, checks, t0 = read_t0(args.t0_dir)
        head["t0_checks"] = checks
        head["t0_counts"] = t0
        if not all(checks.values()):
            print(bka.dump_ascii(dict(status="check_failed", **head)))
            log("T0 文件的核对不通过：停下回报（15.1 (c)）")
            return EXIT_CHECK
        same = set(q47_alt) == set(q47)
        out = dict(status="ok", **head, report_only_t0_normalization={"n_q47": len(q47_alt), "same_set": same,
                                                                       "n_gold_titles_found": len(wanted & alt)},
                   sensitivity=sensitivity(rows, q47),
                   sensitivity_t0_normalization=None if same else sensitivity(rows, q47_alt),
                   usage="report only; T0-K2 registered verdict j1b_eligible unchanged; J1b proceeds regardless of S_a "
                         "(W1-1217-05)")
        if not args.dry_run:
            bka.write_atomic(args.out, bka.dump_ascii(out))
        print(bka.dump_ascii(out))
        return EXIT_OK
    except InputError as e:
        print(json.dumps({"status": "error", "stage": "k2_t0_sens", "error": str(e)}, ensure_ascii=True))
        log(f"输入有误：{e}")
        return EXIT_INPUT


if __name__ == "__main__":
    sys.exit(main())
