#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指南第 12 节：N2（把 BM25 换成 E5 稠密检索，语料与读取器不变）的 D0、D1、D2。只推理，不训练。

四个子命令（完整命令见指南第 12.2、12.4、12.5 节；判据运行前写死，见 n2probe/cover.py 与 n2probe/stats.py）：
  diag   D0，即 N1 的失分复诊（CPU，主要耗时是扫描一遍语料，约 5–10 分钟）：读第 10.2 节 0a 的记录（probe300 × 两个骨干，
         1,800 个题次），把草稿答错的非路由题次分成 L0 / L2 / L1_pool / L1_key / L1_nokey，算 M 并判定 D0；
         同时与 T0 的汇总（runs/k1t0/t0.summary.json）逐格对数。
         C1（第 13.4 节）加 --corpus-by-dataset <根>：每个数据集扫自己的库（c1_corpus.py build 的产物），另做 C1 的
         实现检查（行数与 SHA-256 与建库记录相同、probe300 金标标题全在库里、0a 池中段号都在本数据集的库里且正文相同；
         给了 --probe300-ref 时，probe300 清单的 SHA-256 与旧设定的汇总相同）；verdict.D0 在 C1 里只报告。
         不给 --corpus-by-dataset 时与第 12.2 节完全相同。
  cover  D1，检索层检验（CPU；要 BM25 与 E5 两个检索服务在跑）：同一份 0a 草稿，只换检索器，比较 P0、C8、C 三种上下文的
         金标页覆盖，判定 D1。完整运行要求 D0 已通过。
  run    D2 的读取（GPU）：每种检索器 r ∈ {bm25, e5} 跑 Single、Iter1、Pool、PG、RS 五个臂，另加 Oracle。
         每个（数据集, 骨干）可用 --shard k/n 切片。完整运行要求 D1 已通过（且 A 下令）。
  stats  D2 的统计与判定（CPU）。

输出（--out-dir，默认 runs/n2；结果文件已存在时拒绝覆盖，run 续跑加 --resume）：
  d0.summary.json、d0.<数据集>.<骨干>.numeric.jsonl
  d1.summary.json、d1.<数据集>.<骨干>.numeric.jsonl、d1.<数据集>.<骨干>.ids.jsonl（只有段号）
  d2.<数据集>.<骨干>[.s<k>of<n>].jsonl（含生成文字，只留在执行环境）、d2.summary.json、d2.<数据集>.<骨干>.numeric.jsonl
  汇总都是纯 ASCII 的 JSON，同时打印到标准输出；numeric 文件每个题次一行，只有题号、类别与数值，不含正文、标题或答案。
每一步的汇总都记下 probe300 三份清单的 SHA-256（A 记入 DECISION_LOG）。
退出码：0 正常（含遇到停止文件后停下；判定为 fail 也是 0）；1 run 运行中出错（已写的保留，报错写入 *.failed.json）；
2 参数或输入有误（在加载模型之前退出，标准输出为 {"status": "error", ...}）；3 实现检查不通过（汇总照写，判定记
implementation_check_failed；不算否定，停下回报）。
--dry-run：只检查输入并打印摘要，不扫语料、不检索、不加载模型、不写文件。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import bka_probe as bka  # noqa: E402
from k1probe import data as kd  # noqa: E402
from n2probe import arms, c1, corpus as cp, cover as cv, dense as dn, stats as st  # noqa: E402
from steprag.config import ENV_INDEX_URL, P0_TOP_K, get_env  # noqa: E402
from steprag.io_utils import done_ids  # noqa: E402
from steprag.retrieval import HttpBM25Retriever  # noqa: E402
from steprag.text import draft_query, routes_to_closed_book, score_all  # noqa: E402

DATASETS = bka.DATASETS
BACKBONES = bka.RULE_BACKBONES
N_PER_CELL = bka.PROBE_N
TASK = "W1-1216-02"
EXIT_OK, EXIT_RUNTIME, EXIT_INPUT, EXIT_CHECK = 0, 1, 2, 3
InputError = bka.InputError
T0_FIELDS = ("n_nonrouted", "n_pool_gold", "n_all_gold", "n_draft_wrong")
ARMS_R = ("single", "iter1", "pool", "pg", "rs")
SHOW = 5


def log(msg: str) -> None:
    print(f"[n2_probe] {msg}", file=sys.stderr, flush=True)


# ================================================================ 公共输入
def load_inputs(args, ds: str) -> dict:
    """题集、probe300 清单（逐题核对第 10.2 节 (b) 的构造）、金标答案与金标支撑标题、清单文件的 SHA-256。"""
    file_ids, by_id = bka.read_question_rows(os.path.join(bka.data_dir(), ds, "questions.jsonl"), args.id_field)
    ns = SimpleNamespace(ids_dir=args.ids_dir, first=args.first)
    qids = bka.load_probe_qids(ns, ds, file_ids)
    miss = [q for q in qids if q not in by_id]
    if miss:
        raise InputError(f"{ds}：清单中 {len(miss)} 个题号在题集里找不到，前 {SHOW} 个：{json.dumps(miss[:SHOW])}")
    rows = {}
    for q in qids:
        r = by_id[q]
        titles = bka.gold_titles_of(r, ds, q)
        rows[q] = {"question": bka._question_text(r, args.question_field, q),
                   "golds": bka.answers_of(r.get(args.answers_field)), "gold_titles": titles,
                   "gnorms": cv.gold_norms(titles), "raw": r}
    return {"qids": qids, "rows": rows, "list_sha256": kd.sha256_file(bka.probe_list_path(ns, ds))}


def load_0a(args, ds: str, bb: str, qids: Sequence[str]) -> Tuple[Dict[str, dict], int, List[str]]:
    files = bka.stage_files(args.in_dir, "0a", ds, bb)
    recs, bad = bka.read_records(files)
    missing = [q for q in qids if q not in recs]
    if missing and not args.allow_incomplete:
        raise InputError(f"0a {ds} {bb} 缺 {len(missing)} 题（找到 {len(files)} 个文件）：本步要求 0a 完整"
                         "（查看部分结果时加 --allow-incomplete）")
    return recs, bad, missing


def write_outputs(out_dir: str, summary_name: str, summary: dict, numeric: Dict[str, List[dict]]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, rows in numeric.items():
        bka.write_atomic(os.path.join(out_dir, name), "".join(json.dumps(bka._clean(r), ensure_ascii=True) + "\n"
                                                              for r in rows))
    bka.write_atomic(os.path.join(out_dir, summary_name), bka.dump_ascii(summary))


def refuse_existing(path: str, dry_run: bool) -> None:
    if not dry_run and os.path.exists(path):
        raise InputError(f"{os.path.basename(path)} 已存在：不覆盖（每一步只完整运行一次；重做换 --out-dir）")


def gate_status(path: str, key: str) -> Optional[str]:
    """上一步是否已通过（D1 要 D0 通过，D2 要 D1 通过）：通过时返回 None，否则返回原因。"""
    try:
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
    except (OSError, ValueError) as e:
        return f"读不到 {os.path.basename(path)}：{e}"
    v = (s.get("verdict") or {}).get(key)
    if v != "pass" or not s.get("full_run"):
        return f"{os.path.basename(path)} 的 {key} 为 {v!r}（full_run = {s.get('full_run')}）"
    return None


def check_gate(args, path: str, key: str, what: str) -> Optional[str]:
    """上一步未通过时报错退出（--first 冒烟也一样）；--dry-run 只报告。"""
    why = gate_status(path, key)
    if why and not args.dry_run:
        raise InputError(f"{why}：{what}；按第 12.6 节停下，不进入下一步")
    return why


def check_services(args) -> Tuple[Optional[str], Optional[str], Optional[dict], Optional[str]]:
    """BM25 与 E5 两个检索服务的地址与 E5 的元数据。完整运行时缺地址、取不到元数据或元数据不对都报错退出；
    --dry-run 时只有元数据不对（例如 E5 地址指向了 BM25 接口）才报错，服务没起来只报告。"""
    bm25_url, e5_url = get_env(ENV_INDEX_URL), get_env(dn.ENV_E5_URL)
    if not bm25_url or not e5_url:
        msg = f"缺少检索服务地址：{ENV_INDEX_URL}（BM25）与 {dn.ENV_E5_URL}（E5）都要设置"
        if not args.dry_run:
            raise InputError(msg)
        return bm25_url, e5_url, None, msg
    try:
        meta = dn.fetch_meta(e5_url)
    except Exception as e:  # noqa: BLE001 - 服务没起来或地址不对
        msg = f"E5 检索服务的元数据取不到（{dn.ENV_E5_URL} 是否正确、服务是否在跑）：{e!r}"
        if not args.dry_run:
            raise InputError(msg) from e
        return bm25_url, e5_url, None, msg
    try:
        dn.check_service_meta(meta, cp.CORPUS_LINES)
    except dn.DenseError as e:
        raise InputError(str(e)) from e
    return bm25_url, e5_url, meta, None


def full_run_of(args, dss, bbs, cells: Sequence[dict], missing_any: bool) -> bool:
    return (args.first is None and set(dss) == set(DATASETS) and set(bbs) == set(BACKBONES) and not missing_any
            and all(c["n"] == N_PER_CELL for c in cells))


def read_numeric(path: str) -> Optional[Dict[str, dict]]:
    if not os.path.isfile(path):
        return None
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[str(r["qid"])] = r
    return out


# ================================================================ D0（diag）
def t0_crosscheck(path: str, first, cells: Sequence[dict], rows_by_cell: Dict[Tuple[str, str], List[dict]]) -> dict:
    """与 T0 的汇总逐格对数（非路由题次、池中至少一个金标页、金标页全在池、草稿答错四个计数必须完全相同）。
    汇总不在时记 absent（照常判定）。逐题对数（T0 的 numeric 文件在时）只报告。"""
    if not os.path.isfile(path):
        return {"status": "absent"}
    try:
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
    except (OSError, ValueError) as e:
        raise InputError(f"T0 汇总读不了：{e}") from e
    if s.get("first") != first:
        return {"status": "not_comparable", "reason": f"t0 first = {s.get('first')}, d0 first = {first}"}
    t0cells = {(c.get("dataset"), c.get("backbone")): c for c in s.get("cells") or []}
    over = sum(int(c.get("n_overflow") or 0) for c in t0cells.values())
    if over:       # T0 的溢出题次把池中金标页记为 0（#14 报 0 题溢出）：有溢出时不对数，只报告
        return {"status": "not_comparable", "reason": f"t0 has {over} overflow rows"}
    mism, rows_report = [], []
    for c in cells:
        key = (c["dataset"], c["backbone"])
        t = t0cells.get(key)
        if t is None:
            mism.append({"dataset": key[0], "backbone": key[1], "field": "cell", "d0": None, "t0": None})
            continue
        for fld in T0_FIELDS:
            if t.get(fld) != c[fld]:
                mism.append({"dataset": key[0], "backbone": key[1], "field": fld, "d0": c[fld], "t0": t.get(fld)})
        num = read_numeric(os.path.join(os.path.dirname(path), f"t0.{key[0]}.{key[1]}.numeric.jsonl"))
        if num is not None:
            bad = []
            for r in rows_by_cell[key]:
                x = num.get(r["qid"])
                same = x is not None and (bool(x.get("routed")) == r["routed"]
                                          and x.get("n_gold_titles") == r["n_gold"]
                                          and x.get("n_gold_in_pool") == r["n_gold_in_pool"]
                                          and bool(x.get("all_gold_in_pool")) == r["all_gold_in_pool"]
                                          and bool(x.get("draft_wrong")) == (r["draft_em"] == 0))
                if not same:
                    bad.append(r["qid"])
            rows_report.append({"dataset": key[0], "backbone": key[1], "n_rows": len(rows_by_cell[key]),
                                "n_mismatch": len(bad), "first_mismatch_qids": bad[:SHOW]})
    return {"status": "match" if not mism else "mismatch", "mismatches": mism, "rows_only_report": rows_report}


def c1_check_dirs(args) -> None:
    """C1 的 D0 必须显式给出 C1 自己的 0a 目录、结果目录与 T0 汇总，不能落到第 12 节的默认目录（旧设定的结果），
    且 T0 必须已经跑完（第 13.4 节）。"""
    defaults = {"--in-dir": (args.in_dir, os.path.join("runs", "bka")),
                "--out-dir": (args.out_dir, os.path.join("runs", "n2")),
                "--t0-summary": (args.t0_summary, os.path.join("runs", "k1t0", "t0.summary.json"))}
    bad = [k for k, (v, d) in defaults.items() if os.path.abspath(v) == os.path.abspath(d)]
    if bad:
        raise InputError(f"C1 的 D0 不能用第 12 节的默认目录（旧设定的结果）：{', '.join(bad)}；按第 13.4 节给出 runs/c1/ 下的目录")
    if args.corpus:
        raise InputError("--corpus 与 --corpus-by-dataset 只能给一个（C1 用后者，第 13.4 节）")
    if not os.path.isfile(args.t0_summary):
        raise InputError(f"找不到 C1 的 T0 汇总 {os.path.basename(args.t0_summary)}：C1 的 D0 在 T0 之后运行（第 13.4 节）")


def c1_scan(args, dss, bbs, inputs, recs, c1in) -> Dict[str, dict]:
    """C1：每个数据集扫自己的库，记行数、SHA-256、找到的金标标题，并核对 0a 池中的段号与正文。"""
    out = {}
    for ds in dss:
        wanted = {g for x in inputs[ds]["rows"].values() for g in x["gnorms"]}
        ds_recs = [r for bb in bbs for r in recs[(ds, bb)].values()]
        ids = {str(p) for r in ds_recs for p in (r.get("pool_ids") or [])}
        files = c1in[ds]["files"]
        log(f"C1：扫描 {ds} 的库，找 {len(wanted)} 个金标标题、{len(ids)} 个池中段号")
        try:
            found, n_lines, digests, dup = c1.scan(files, wanted, ids, log)
            cons = c1.pool_consistency(ds_recs, digests)
        except c1.C1Error as e:
            raise InputError(str(e)) from e
        out[ds] = {"found": found, "wanted": wanted, "n_lines": n_lines, "sha256": kd.sha256_file(files[0]),
                   "dup": dup, "cons": cons}
    return out


def c1_corpus_summary(dss, c1in, c1s, n_files: int, scan_s: float) -> dict:
    by_ds = {}
    for ds in dss:
        rec, s = c1in[ds]["record"]["corpus"], c1s[ds]
        by_ds[ds] = {"file": rec["file"], "n_lines": s["n_lines"], "expected": rec["lines"], "sha256": s["sha256"],
                     "sha256_expected": rec["sha256"], "n_gold_titles_wanted": len(s["wanted"]),
                     "n_gold_titles_found": len(s["found"] & s["wanted"]), "n_pool_ids": s["cons"]["n_pool_ids"],
                     "n_pool_ids_not_in_corpus": s["cons"]["n_not_in_corpus"],
                     "n_pool_text_mismatch": s["cons"]["n_text_mismatch"], "n_duplicate_pool_ids_in_corpus": s["dup"],
                     "first_pool_ids_not_in_corpus": s["cons"]["first_ids_not_in_corpus"]}
    return {"n_lines": sum(v["n_lines"] for v in by_ds.values()), "expected": sum(v["expected"] for v in by_ds.values()),
            "n_files": n_files, "n_gold_titles_wanted": sum(v["n_gold_titles_wanted"] for v in by_ds.values()),
            "n_gold_titles_found": sum(v["n_gold_titles_found"] for v in by_ds.values()), "scan_s": round(scan_s, 1),
            "by_dataset": by_ds}


def c1_predictions(mrates: dict, t0_path: str) -> dict:
    """H-cov 的预测 P1–P3（决策报告第 5 节）的读数：只用于解读，不作门槛。P2、P3 读 T0 汇总的判定（完整运行时）。"""
    p1 = mrates.get("all_gold_in_pool_given_nonrouted")
    v = None
    try:
        with open(t0_path, encoding="utf-8") as f:
            s = json.load(f)
        v = s.get("verdict") if s.get("full_run") else None
    except (OSError, ValueError):
        v = None
    return {"P1_all_gold_in_pool_given_nonrouted": p1, "P1_min": c1.P1_MIN,
            "P1_holds": None if p1 is None else bool(p1 >= c1.P1_MIN - cv.EPS),
            "P2_T0_K2_retained": None if not v else v.get("T0_K2") == "j1b_eligible",
            "P3_T0_K1_avail": None if not v else v.get("T0_K1_avail"),
            "note": "predictions of H-cov; for interpretation only, not gates (guide 13.4)"}


def c1_probe_ref(path: Optional[str], sha: Dict[str, str]) -> dict:
    """C1：probe300 各清单的 SHA-256 与旧设定的汇总（例如 runs/n2/d1.summary.json）里的 probe300_sha256 逐个比对，
    以便与旧设定逐题配对（第 13.4 节）。不给时记 absent，由 A 与 DECISION_LOG 比对。"""
    if not path:
        return {"status": "absent", "file": None, "mismatched": []}
    name = os.path.basename(path)
    try:
        with open(path, encoding="utf-8") as f:
            ref = json.load(f).get("probe300_sha256")
    except (OSError, ValueError, AttributeError) as e:
        raise InputError(f"读不到 --probe300-ref 里的 probe300_sha256（{name}）：{e}") from e
    if not isinstance(ref, dict) or any(not isinstance(ref.get(ds), str) for ds in sha):
        raise InputError(f"{name} 的 probe300_sha256 缺数据集：要有 {sorted(sha)}")
    bad = [ds for ds in sha if ref[ds] != sha[ds]]
    return {"status": "mismatch" if bad else "match", "file": name, "mismatched": bad}


def stage_diag(args) -> int:
    dss, bbs = list(dict.fromkeys(args.datasets)), list(dict.fromkeys(args.backbones))
    spath = os.path.join(args.out_dir, "d0.summary.json")
    refuse_existing(spath, args.dry_run)
    c1in = None
    if args.corpus_by_dataset:
        c1_check_dirs(args)
        c1in = {}
        for ds in dss:
            try:
                c1in[ds] = {"record": c1.read_record(args.corpus_by_dataset, ds),
                            "files": c1.corpus_files_checked(args.corpus_by_dataset, ds)}
            except c1.C1Error as e:
                raise InputError(str(e)) from e
        files = [f for ds in dss for f in c1in[ds]["files"]]
    else:
        if args.probe300_ref:
            raise InputError("--probe300-ref 只用于 C1：与 --corpus-by-dataset 一起给（第 13.4 节）")
        corpus = args.corpus or get_env(cp.ENV_CORPUS_DIR)
        if not corpus:
            raise InputError(f"缺少语料：设 {cp.ENV_CORPUS_DIR}（wiki-18 的 JsonCollection 目录）或 --corpus")
        try:
            files = cp.corpus_files(corpus)
        except cp.CorpusError as e:
            raise InputError(str(e)) from e
    t_start = time.time()
    inputs = {ds: load_inputs(args, ds) for ds in dss}
    recs, bads, missing_all = {}, {}, []
    for ds in dss:
        for bb in bbs:
            r, bad, miss = load_0a(args, ds, bb, inputs[ds]["qids"])
            recs[(ds, bb)], bads[(ds, bb)] = r, bad
            if miss:
                missing_all.append(f"{ds}/{bb} missing {len(miss)}")
    wanted = {g for ds in dss for x in inputs[ds]["rows"].values() for g in x["gnorms"]}
    sha = {ds: inputs[ds]["list_sha256"] for ds in dss}
    pref = None if c1in is None else c1_probe_ref(args.probe300_ref, sha)
    if args.dry_run:
        extra = {} if c1in is None else {
            "setting": "C1", "guide": "13.4", "probe300_ref": pref,
            "c1_corpus_lines_expected": {ds: c1in[ds]["record"]["corpus"]["lines"] for ds in dss}}
        print(bka.dump_ascii({"status": "dry_run", "stage": "d0", "guide": "12.2", "datasets": dss, "backbones": bbs,
                              "probe300_sha256": sha, "n_corpus_files": len(files), "n_gold_titles_wanted": len(wanted),
                              "n_0a_records": {f"{d}/{b}": len(v) for (d, b), v in recs.items()},
                              "incomplete": missing_all, "t0_summary_present": os.path.isfile(args.t0_summary),
                              **extra}))
        return EXIT_OK
    log(f"扫描语料（{len(files)} 个文件），找 {len(wanted)} 个金标标题")
    t_scan = time.time()
    c1s = None
    if c1in is None:
        try:
            found, n_lines = cp.scan_titles(files, wanted, log)
        except cp.CorpusError as e:
            raise InputError(str(e)) from e
        found_by_ds = {ds: found for ds in dss}
    else:
        c1s = c1_scan(args, dss, bbs, inputs, recs, c1in)
        found_by_ds = {ds: c1s[ds]["found"] for ds in dss}
    scan_s = time.time() - t_scan
    cells, numeric, rows_by_cell = [], {}, {}
    for ds in dss:
        inp = inputs[ds]
        for bb in bbs:
            rows = []
            for q in inp["qids"]:
                if q not in recs[(ds, bb)]:
                    continue
                x = inp["rows"][q]
                try:
                    rows.append(cv.analyze_d0(recs[(ds, bb)][q], x["question"], x["golds"], x["gold_titles"], ds,
                                              found_by_ds[ds]))
                except ValueError as e:
                    raise InputError(str(e)) from e
            c = cv.cell_counts(rows)
            cells.append({"dataset": ds, "backbone": bb, "bad_lines": bads[(ds, bb)],
                          "n_missing": len([q for q in inp["qids"] if q not in recs[(ds, bb)]]), **c,
                          "rates": cv.cell_rates(c), "draft_seconds": cv.draft_seconds_stats(rows)})
            numeric[f"d0.{ds}.{bb}.numeric.jsonl"] = rows
            rows_by_cell[(ds, bb)] = rows
    merged = cv.merge_counts([{k: v for k, v in c.items() if k not in ("rates", "draft_seconds", "bad_lines",
                                                                        "n_missing")} for c in cells])
    mrates = cv.cell_rates(merged)
    per_bb_secs = {bb: cv.draft_seconds_stats([r for (d, b), rs in rows_by_cell.items() if b == bb for r in rs])
                   for bb in bbs}
    corpus_by_ds = {ds: cv.corpus_share({q: x["gnorms"] for q, x in inputs[ds]["rows"].items()}, found_by_ds[ds])
                    for ds in dss}
    t0 = t0_crosscheck(args.t0_summary, args.first, cells, rows_by_cell)
    if c1s is None:
        impl = {"corpus_lines_ok": n_lines == cp.CORPUS_LINES,
                "pool_gold_in_corpus_ok": merged.get("n_pool_gold_not_in_corpus", 0) == 0,
                "t0_crosscheck_ok": t0["status"] != "mismatch"}
        corpus_summary = {"n_lines": n_lines, "expected": cp.CORPUS_LINES, "n_files": len(files),
                          "n_gold_titles_wanted": len(wanted), "n_gold_titles_found": len(found),
                          "scan_s": round(scan_s, 1)}
    else:       # C1（第 13.4 节）：行数改与建库记录比，另加 SHA-256 与三项 C1 检查
        corpus_summary = c1_corpus_summary(dss, c1in, c1s, len(files), scan_s)
        by = corpus_summary["by_dataset"]
        impl = {"corpus_lines_ok": all(v["n_lines"] == v["expected"] for v in by.values()),
                "corpus_sha256_ok": all(v["sha256"] == v["sha256_expected"] for v in by.values()),
                "pool_gold_in_corpus_ok": merged.get("n_pool_gold_not_in_corpus", 0) == 0,
                "t0_crosscheck_ok": t0["status"] != "mismatch",
                "all_gold_titles_in_corpus_ok": all(v["n_gold_titles_found"] == v["n_gold_titles_wanted"]
                                                    for v in by.values()),
                "pool_ids_in_corpus_ok": all(v["n_pool_ids_not_in_corpus"] == 0 and v["n_pool_text_mismatch"] == 0
                                             and v["n_duplicate_pool_ids_in_corpus"] == 0 for v in by.values()),
                "probe300_sha256_ok": pref["status"] != "mismatch"}
    full = full_run_of(args, dss, bbs, cells, bool(missing_all))
    m_pp = mrates["M_pp"]
    if not all(impl.values()):
        verdict = "implementation_check_failed"
    elif not full:
        verdict = "not_evaluated"
    else:
        verdict = cv.d0_verdict(m_pp)
    summary = {
        "status": "ok", "stage": "d0", "guide": "12.2", "task": TASK, "first": args.first, "datasets": dss,
        "backbones": bbs, "full_run": full, "probe300_sha256": sha,
        "thresholds": {"M_min_pp": cv.M_MIN_PP, "eps": cv.EPS},
        "corpus": corpus_summary,
        "corpus_share_only_report": corpus_by_ds, "merged": merged, "merged_rates": mrates,
        "draft_seconds_by_backbone": per_bb_secs, "t0_crosscheck": t0, "implementation_checks": impl,
        "verdict": {"D0": verdict, "M_pp": m_pp,
                    "reason": None if full else "partial run (--first, a subset, or incomplete 0a)"},
        "incomplete": missing_all, "cells": cells, "elapsed_s": round(time.time() - t_start, 1),
    }
    if c1s is not None:
        summary.update(guide="13.4", task=c1.TASK, setting="C1", probe300_ref=pref,
                       c1_predictions_only_report=c1_predictions(mrates, args.t0_summary))
        summary["verdict"]["role"] = "only_report_in_C1"
    write_outputs(args.out_dir, "d0.summary.json", summary, numeric)
    print(bka.dump_ascii(summary))
    if verdict == "implementation_check_failed":
        log("D0 的实现检查不通过：不下结论，停下回报（第 12.6 节；C1 见第 13.5 节）。" + json.dumps(impl))
        return EXIT_CHECK
    return EXIT_OK


# ================================================================ D1（cover）
def d1_keys() -> List[str]:
    keys = []
    for r in arms.RETRIEVERS:
        for c in arms.CONTEXTS:
            keys += [f"{r}_{c}_all", f"{r}_{c}_any"]
        for k in arms.QUESTION_TOPKS:
            keys += [f"{r}_q{k}_all", f"{r}_q{k}_any"]
    return keys + ["union_c_all", "union_c_any", "bm25_p0_replay_ok", "bm25_pool_replay_ok", "bm25_replay_ok"]


def d1_row(qid: str, rec: dict, x: dict, qres: Dict[str, tuple], hits: Dict[str, list]) -> Tuple[dict, dict]:
    """一个非路由（题, 骨干）的 D1 量（数值行）与段号行。qres[r] = (问题前 3, 问题前 100)；hits[r] = 草稿查询前 20。"""
    gn = x["gnorms"]
    kind, ents = cv.answer_kind(x["golds"], x["question"])
    out = {"qid": qid, "routed": False, "n_gold": len(gn), "answer_kind": kind}
    ids = {"qid": qid}
    ctxs = {}
    for r in arms.RETRIEVERS:
        p0, q100 = qres[r]
        ctx = arms.contexts(p0, hits[r])
        ctxs[r] = ctx
        for c, ps in ctx.items():
            texts = [p.text for p in ps]
            n_in, full, anyg = cv.coverage(gn, texts)
            out.update({f"{r}_{c}_n_gold": n_in, f"{r}_{c}_all": full, f"{r}_{c}_any": anyg, f"{r}_{c}_len": len(ps),
                        f"{r}_{c}_answer": cv.answer_in(ents, texts) if kind == "entity" else None})
            ids[f"{r}_{c}"] = [p.pid for p in ps]
        for k in arms.QUESTION_TOPKS:
            _, full, anyg = cv.coverage(gn, [p.text for p in q100[:k]])
            out.update({f"{r}_q{k}_all": full, f"{r}_q{k}_any": anyg})
        ids[f"{r}_q{arms.QUESTION_K}"] = [p.pid for p in q100]
    _, full, anyg = cv.coverage(gn, [p.text for r in arms.RETRIEVERS for p in ctxs[r]["c"]])
    p0_ok = [p.pid for p in ctxs["bm25"]["p0"]] == [str(v) for v in (rec.get("p0_ids") or [])]
    pool_ok = [p.pid for p in ctxs["bm25"]["c"]] == [str(v) for v in (rec.get("pool_ids") or [])]
    out.update(union_c_all=full, union_c_any=anyg, bm25_p0_replay_ok=p0_ok, bm25_pool_replay_ok=pool_ok,
               bm25_replay_ok=p0_ok and pool_ok,
               draft_query_consistent=(rec.get("draft_query") or "") == draft_query(rec.get("draft") or ""))
    return out, ids


def d1_cell(rows: Sequence[dict]) -> dict:
    nr = [r for r in rows if not r["routed"]]
    ent = [r for r in nr if r.get("answer_kind") == "entity"]
    c = {"n": len(rows), "n_routed": len(rows) - len(nr), "n_nonrouted": len(nr), "n_entity": len(ent),
         "counts": {k: sum(1 for r in nr if r.get(k)) for k in d1_keys()},
         "gold_pages": {f"{r_}_{c_}": sum(r[f"{r_}_{c_}_n_gold"] for r in nr) for r_ in arms.RETRIEVERS
                        for c_ in arms.CONTEXTS},
         "context_len": {f"{r_}_{c_}": sum(r[f"{r_}_{c_}_len"] for r in nr) for r_ in arms.RETRIEVERS
                         for c_ in arms.CONTEXTS},
         "answer_in_context": {f"{r_}_{c_}": sum(1 for r in ent if r.get(f"{r_}_{c_}_answer")) for r_ in arms.RETRIEVERS
                               for c_ in arms.CONTEXTS},
         "n_draft_query_inconsistent": sum(1 for r in nr if not r.get("draft_query_consistent"))}
    return c


def d1_rates(c: dict) -> dict:
    n, ne = c["n_nonrouted"], c["n_entity"]
    rate = {k: (v / n if n else None) for k, v in c["counts"].items()}
    rate.update({f"mean_gold_pages_{k}": (v / n if n else None) for k, v in c["gold_pages"].items()})
    rate.update({f"mean_len_{k}": (v / n if n else None) for k, v in c["context_len"].items()})
    rate.update({f"answer_in_{k}_given_entity": (v / ne if ne else None) for k, v in c["answer_in_context"].items()})
    cnt = c["counts"]
    rate["delta_c_pp"] = 100.0 * (cnt["e5_c_all"] - cnt["bm25_c_all"]) / n if n else None
    rate["delta_c8_pp"] = 100.0 * (cnt["e5_c8_all"] - cnt["bm25_c8_all"]) / n if n else None
    rate["delta_p0_pp"] = 100.0 * (cnt["e5_p0_all"] - cnt["bm25_p0_all"]) / n if n else None
    rate["replay_mismatch_share"] = (n - cnt["bm25_replay_ok"]) / n if n else None
    return rate


def stage_cover(args) -> int:
    dss, bbs = list(dict.fromkeys(args.datasets)), list(dict.fromkeys(args.backbones))
    spath = os.path.join(args.out_dir, "d1.summary.json")
    refuse_existing(spath, args.dry_run)
    gate = check_gate(args, os.path.join(args.d0_dir or args.out_dir, "d0.summary.json"), "D0", "D1 要求 D0 已通过")
    t_start = time.time()
    inputs = {ds: load_inputs(args, ds) for ds in dss}
    recs, missing_all = {}, []
    for ds in dss:
        for bb in bbs:
            r, _, miss = load_0a(args, ds, bb, inputs[ds]["qids"])
            recs[(ds, bb)] = r
            if miss:
                missing_all.append(f"{ds}/{bb} missing {len(miss)}")
    bm25_url, e5_url, meta, svc_note = check_services(args)
    sha = {ds: inputs[ds]["list_sha256"] for ds in dss}
    if args.dry_run:
        print(bka.dump_ascii({"status": "dry_run", "stage": "d1", "guide": "12.4", "datasets": dss, "backbones": bbs,
                              "probe300_sha256": sha, "gate_d0": gate or "pass", "e5_meta": meta,
                              "services_note": svc_note, "incomplete": missing_all,
                              "n_0a_records": {f"{d}/{b}": len(v) for (d, b), v in recs.items()},
                              "n_nonrouted_0a": sum(1 for v in recs.values() for r in v.values()
                                                    if not r.get("routed"))}))
        return EXIT_OK
    retr = {"bm25": HttpBM25Retriever(bm25_url, args.text_field, args.title_field),
            "e5": HttpBM25Retriever(e5_url, args.text_field, args.title_field)}
    qcache: Dict[Tuple[str, str, str], tuple] = {}
    cells, numeric, all_rows = [], {}, []
    d0_dir = args.d0_dir or args.out_dir
    for ds in dss:
        inp = inputs[ds]
        for bb in bbs:
            d0num = read_numeric(os.path.join(d0_dir, f"d0.{ds}.{bb}.numeric.jsonl")) or {}
            rows, idrows = [], []
            for i, q in enumerate(inp["qids"]):
                rec = recs[(ds, bb)].get(q)
                if rec is None:
                    continue
                x = inp["rows"][q]
                if rec.get("routed"):
                    rows.append({"qid": q, "routed": True, "n_gold": len(x["gnorms"])})
                    continue
                qres = {}
                for r, R in retr.items():
                    key = (ds, q, r)
                    if key not in qcache:
                        qcache[key] = (R.search(x["question"], P0_TOP_K), R.search(x["question"], arms.QUESTION_K))
                    qres[r] = qcache[key]
                dq = rec.get("draft_query") or ""
                hits = {r: (R.search(dq, arms.POOL_K) if dq else []) for r, R in retr.items()}
                row, ids = d1_row(q, rec, x, qres, hits)
                row["d0_category"] = (d0num.get(q) or {}).get("category")
                rows.append(row)
                idrows.append(ids)
                if (i + 1) % 50 == 0:
                    log(f"D1 {ds} {bb}：{i + 1}/{len(inp['qids'])}")
            c = d1_cell(rows)
            cells.append({"dataset": ds, "backbone": bb, **c, "rates": d1_rates(c)})
            numeric[f"d1.{ds}.{bb}.numeric.jsonl"] = rows
            numeric[f"d1.{ds}.{bb}.ids.jsonl"] = idrows
            all_rows.extend(dict(r, dataset=ds, backbone=bb) for r in rows)
    merged = cv.merge_counts([{k: v for k, v in c.items() if k not in ("rates",)} for c in cells])
    mrates = d1_rates(merged)
    nr = [r for r in all_rows if not r["routed"]]
    strata = st.cluster_sums([{"dataset": r["dataset"], "qid": r["qid"], "n": 1, "e5_c_all": r["e5_c_all"],
                               "bm25_c_all": r["bm25_c_all"]} for r in nr], key=lambda r: (r["dataset"], r["qid"]))
    stat = st.diff_pp("e5_c_all", "bm25_c_all")
    boot = st.bootstrap(strata, {"delta_c_pp": stat}) if strata else {"delta_c_pp": {"lo": None, "hi": None}}
    per_ds = st.per_dataset(strata, stat)
    checks = st.d1_checks(mrates["delta_c_pp"], boot["delta_c_pp"]["lo"], per_ds)
    impl = st.d1_implementation(mrates["replay_mismatch_share"], mrates.get("e5_q100_any"), mrates.get("bm25_q100_any"))
    by_cat: Dict[str, dict] = {}
    for r in nr:
        d = by_cat.setdefault(str(r.get("d0_category")), {"n": 0, "e5_gain": 0, "e5_loss": 0})
        d["n"] += 1
        d["e5_gain"] += int(r["e5_c_all"] and not r["bm25_c_all"])
        d["e5_loss"] += int(r["bm25_c_all"] and not r["e5_c_all"])
    full = full_run_of(args, dss, bbs, cells, bool(missing_all))
    if not all(impl.values()):
        verdict = "implementation_check_failed"
    elif not full:
        verdict = "not_evaluated"
    else:
        verdict = st.all_pass(checks)
    summary = {
        "status": "ok", "stage": "d1", "guide": "12.4", "task": TASK, "first": args.first, "datasets": dss,
        "backbones": bbs, "full_run": full, "probe300_sha256": sha, "e5_meta": meta,
        "thresholds": {"delta_c_min_pp": st.D1_MIN_DELTA_PP, "min_positive_datasets": st.MIN_POSITIVE_DATASETS,
                       "max_replay_mismatch": st.MAX_REPLAY_MISMATCH, "e5_floor_ratio": st.E5_FLOOR_RATIO,
                       "boot_B": st.BOOT_B, "boot_seed": st.BOOT_SEED, "eps": st.EPS},
        "merged": merged, "merged_rates": mrates, "delta_c_pp": mrates["delta_c_pp"], "bootstrap": boot,
        "delta_c_pp_by_dataset": per_ds, "checks": checks, "implementation_checks": impl,
        "by_d0_category_only_report": by_cat,
        "verdict": {"D1": verdict, "reason": None if full else "partial run (--first, a subset, or incomplete 0a)"},
        "incomplete": missing_all, "cells": cells, "elapsed_s": round(time.time() - t_start, 1),
    }
    write_outputs(args.out_dir, "d1.summary.json", summary, numeric)
    print(bka.dump_ascii(summary))
    if verdict == "implementation_check_failed":
        log("D1 的实现检查不通过：不下结论，停下回报（第 12.6 节）。" + json.dumps(impl))
        return EXIT_CHECK
    return EXIT_OK


# ================================================================ D2（run）
def run_d2_question(item: dict, *, dataset: str, backbone: str, model: str, demo: str, retrievers: dict,
                    gen, mem=None) -> dict:
    """一个（题, 骨干）的 D2 读取。gen(段落列表) → (生成文字, GPU 秒)，用冻结的 context_pieces 与 generate_plain。"""
    from steprag.prompts import context_pieces
    q, qid = item["question"], item["qid"]
    rec = {"dataset": dataset, "backbone": backbone, "model": model, "qid": qid,
           "routed": routes_to_closed_book(q), "n_gold": len(item["gnorms"]), "retrievers": {}, "oracle": None,
           "draft_matches_0a": None, "seconds": {}, "gpu_peak_gib": None}
    # 计时都放在顶层 seconds 里（read_records 比较重复记录时忽略它）：seconds[r][臂]、seconds[r]["retrieval"]、
    # seconds["oracle"]
    if rec["routed"]:
        return rec
    if mem is not None:
        mem[0]()

    def read(texts: Sequence[str]) -> Tuple[str, float]:
        return gen(context_pieces(demo, list(texts), q))

    for r in arms.RETRIEVERS:
        R = retrievers[r]
        t0 = time.perf_counter()
        p0 = R.search(q, P0_TOP_K)
        t_ret = time.perf_counter() - t0
        pred, secs = {}, {}
        pred["single"], secs["single"] = read([p.text for p in p0])
        dq = draft_query(pred["single"])
        t0 = time.perf_counter()
        hits = R.search(dq, arms.POOL_K) if dq else []
        t_ret += time.perf_counter() - t0
        ctx = arms.contexts(p0, hits)
        ctexts = [p.text for p in ctx["c"]]
        pred["iter1"], secs["iter1"] = read([p.text for p in ctx["c8"]])
        pred["pool"], secs["pool"] = read(ctexts)
        gidx = cv.gold_indices(item["gnorms"], ctexts)
        n_in, full, anyg = cv.coverage(item["gnorms"], ctexts)
        ridx: List[int] = []
        pred["pg"] = pred["rs"] = secs["pg"] = secs["rs"] = None
        if gidx:
            pred["pg"], secs["pg"] = read([ctexts[i] for i in gidx])
            ridx = arms.rs_indices(len(ctexts), len(gidx), arms.rs_seed(dataset, qid, backbone, r))
            pred["rs"], secs["rs"] = read([ctexts[i] for i in ridx])
        rec["retrievers"][r] = {"p0_ids": [p.pid for p in p0], "draft_query": dq, "c8_ids": [p.pid for p in ctx["c8"]],
                                "pool_ids": [p.pid for p in ctx["c"]], "gold_idx": gidx, "rs_idx": ridx,
                                "n_gold_in_pool": n_in, "full": full, "any": anyg, "pred": pred}
        rec["seconds"][r] = dict(secs, retrieval=t_ret)
    if item.get("oracle"):
        p, s = read(arms.oracle_texts(item["oracle"]))
        rec["oracle"] = {"n": len(item["oracle"]), "pred": p}
        rec["seconds"]["oracle"] = s
    if item.get("draft0a") is not None:
        rec["draft_matches_0a"] = rec["retrievers"]["bm25"]["pred"]["single"] == item["draft0a"]
    if mem is not None:
        rec["gpu_peak_gib"] = mem[1]()
    return rec


def stage_run(args) -> int:
    ds, bb = args.dataset, args.backbone
    shard = bka.parse_shard(args.shard)
    gate = check_gate(args, os.path.join(args.d1_dir or args.out_dir, "d1.summary.json"), "D1", "D2 要求 D1 已通过")
    inp = load_inputs(args, ds)
    demo = bka.check_demo(bka.demo_path(args, ds))
    recs0a, _, _ = load_0a(args, ds, bb, inp["qids"])
    mdir = bka.model_dir_checked()
    models = {str(r.get("model")) for r in recs0a.values() if r.get("model")}
    if models and models != {bka.model_name(mdir)}:
        raise InputError(f"STEPRAG_MODEL_DIR（{bka.model_name(mdir)}）与 0a 记录的模型 {sorted(models)} 不一致")
    bm25_url, e5_url, meta, svc_note = check_services(args)
    out = bka.stage_path(args.out_dir, "d2", ds, bb, shard)
    if os.path.exists(out) and not args.resume:
        raise InputError(f"结果文件已存在：{os.path.basename(out)}（续跑加 --resume，否则换 --out-dir）")
    mine = bka.shard_select(inp["qids"], shard)
    skip = done_ids(out) if args.resume else set()
    todo, n_no_oracle, oracle_err = [], 0, []
    for q in mine:
        if q in skip:
            continue
        x = inp["rows"][q]
        oracle = None
        if not routes_to_closed_book(x["question"]):
            try:
                oracle = kd.gold_paragraphs(x["raw"], ds, q)
            except kd.StructureError as e:      # Oracle 只报告：读不到时该题不跑 Oracle，计数并写明第一条原因
                oracle_err.append(str(e))
            n_no_oracle += int(oracle is None)
        r0 = recs0a.get(q) or {}
        todo.append({"qid": q, "question": x["question"], "gnorms": x["gnorms"], "oracle": oracle,
                     "draft0a": r0.get("draft")})
    info = {"stage": "d2-run", "guide": "12.5", "dataset": ds, "backbone": bb, "model": bka.model_name(mdir),
            "shard": f"{shard[0]}/{shard[1]}", "n_list": len(inp["qids"]), "n_shard": len(mine),
            "n_skipped_resume": len(mine) - len(todo), "n_todo": len(todo),
            "n_routed_todo": sum(1 for x in todo if routes_to_closed_book(x["question"])),
            "n_without_oracle_todo": n_no_oracle, "n_oracle_structure_error": len(oracle_err),
            "oracle_first_error": oracle_err[0][:200] if oracle_err else None,
            "probe300_sha256": {ds: inp["list_sha256"]},
            "e5_model": (meta or {}).get("model"), "out": os.path.basename(out)}
    if args.dry_run:
        print(bka.dump_ascii(dict(status="dry_run", gate_d1=gate or "pass", services_note=svc_note, **info)))
        return EXIT_OK
    if not todo:
        print(bka.dump_ascii(dict(status="ok", n_done_this_run=0, **info)))
        return EXIT_OK
    import torch
    from steprag.lm import HFBranchSession, load_hf
    from steprag.stepread import generate_plain
    t_start = time.time()
    model, tok = load_hf(mdir)
    sess = HFBranchSession(model, score_chunk=args.score_chunk)
    mem = bka._memory_hooks(torch)
    retr = {"bm25": HttpBM25Retriever(bm25_url, args.text_field, args.title_field),
            "e5": HttpBM25Retriever(e5_url, args.text_field, args.title_field)}

    def gen(pieces) -> Tuple[str, float]:
        sess.sync()
        t0 = time.perf_counter()
        o = generate_plain(sess, tok, tok.encode_pieces(pieces))
        sess.sync()
        return o.prediction, time.perf_counter() - t0

    def one(item):
        return run_d2_question(item, dataset=ds, backbone=bb, model=bka.model_name(mdir), demo=demo,
                               retrievers=retr, gen=gen, mem=mem)

    with torch.inference_mode():
        rc, n_done, stopped = bka.run_loop(todo, out, one, args.stop_file, f"D2 {ds} {bb}")
    print(bka.dump_ascii(dict(status="error" if rc else ("stopped" if stopped else "ok"), n_done_this_run=n_done,
                              elapsed_s=round(time.time() - t_start, 1), **info)))
    return rc


# ================================================================ D2（stats）
def _score(pred: Optional[str], golds: Sequence[str], ds: str) -> Tuple[Optional[int], Optional[int], Optional[float]]:
    if pred is None:
        return None, None, None
    s = score_all(pred, golds, ds)["strict_line"]
    return int(s["em"]), int(s["contain"]), float(s["f1"])


def d2_row(rec: dict, golds: Sequence[str], ds: str, d0: Optional[dict]) -> dict:
    out = {"qid": str(rec["qid"]), "routed": bool(rec.get("routed")), "n_gold": int(rec.get("n_gold") or 0),
           "d0_category": (d0 or {}).get("category"), "d0_all_gold_in_corpus": (d0 or {}).get("all_gold_in_corpus")}
    if out["routed"]:
        return out
    secs_all = rec.get("seconds") if isinstance(rec.get("seconds"), dict) else {}
    for r in arms.RETRIEVERS:
        x = (rec.get("retrievers") or {}).get(r)
        if not isinstance(x, dict):
            raise InputError(f"D2 题 {out['qid']} 缺检索器 {r} 的记录")
        secs = secs_all.get(r) if isinstance(secs_all.get(r), dict) else {}
        out.update({f"{r}_full": bool(x.get("full")), f"{r}_any": bool(x.get("gold_idx")),
                    f"{r}_n_gold_in_pool": int(x.get("n_gold_in_pool") or 0), f"{r}_n_pool": len(x.get("pool_ids") or []),
                    f"{r}_n_c8": len(x.get("c8_ids") or []), f"{r}_n_pg": len(x.get("gold_idx") or [])})
        if out[f"{r}_full"] and (x.get("pred") or {}).get("pg") is None:
            raise InputError(f"D2 题 {out['qid']}（{r}）金标页取全却没有 PG 臂的结果")
        for a in ARMS_R:
            em, ct, f1 = _score((x.get("pred") or {}).get(a), golds, ds)
            out.update({f"{r}_{a}_em": em, f"{r}_{a}_contain": ct, f"{r}_{a}_f1": f1,
                        f"{r}_{a}_seconds": secs.get(a)})
    o = rec.get("oracle")
    em, ct, f1 = _score(o.get("pred") if isinstance(o, dict) else None, golds, ds)
    out.update(oracle_em=em, oracle_contain=ct, oracle_f1=f1,
               oracle_seconds=secs_all.get("oracle") if isinstance(o, dict) else None,
               draft_matches_0a=rec.get("draft_matches_0a"))
    return out


def _acc(rows: Sequence[dict], key: str) -> dict:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return {"n": len(vals), "mean_pp": 100.0 * sum(vals) / len(vals) if vals else None}


def d2_aggregate(rows: Sequence[dict], base: Optional[Dict[str, str]] = None) -> dict:
    """非路由行上的 D2 量。base 给出时沿用（各单元格与分数据集用合并口径选出的 B_r），否则按本组的合并 EM 选。"""
    nr = [r for r in rows if not r["routed"]]
    n = len(nr)
    out: dict = {"n_nonrouted": n}
    if base is None:
        base = {r: st.best_base({a: sum(x[f"{r}_{a}_em"] or 0 for x in nr) for a in st.BASE_ARMS})
                for r in arms.RETRIEVERS}
    out["B"] = dict(base)
    for r in arms.RETRIEVERS:
        b = base[r]
        full = sum(1 for x in nr if x[f"{r}_full"])
        sel = {m: sum((x[f"{r}_pg_{m}"] - x[f"{r}_{b}_{m}"]) for x in nr if x[f"{r}_full"]) for m in ("em", "contain")}
        net = sum((x[f"{r}_pg_em"] - x[f"{r}_rs_em"]) for x in nr if x[f"{r}_full"])
        out[r] = {"n_full": full, "full_pp": 100.0 * full / n if n else None,
                  "sel_pp": 100.0 * sel["em"] / n if n else None,
                  "sel_contain_pp": 100.0 * sel["contain"] / n if n else None,
                  "selnet_pp": 100.0 * net / n if n else None,
                  "accuracy": {f"{a}_{m}": _acc(nr, f"{r}_{a}_{m}") for a in ARMS_R for m in ("em", "contain", "f1")}}
    e, bm = out["e5"], out["bm25"]
    out["delta_c_pp"] = (e["full_pp"] - bm["full_pp"]) if n else None
    out["delta_sel_pp"] = (e["sel_pp"] - bm["sel_pp"]) if n else None
    out["delta_sel_contain_pp"] = (e["sel_contain_pp"] - bm["sel_contain_pp"]) if n else None
    out["e2e_e5_minus_bm25_pp"] = {f"{a}_{m}": (None if e["accuracy"][f"{a}_{m}"]["mean_pp"] is None
                                                or bm["accuracy"][f"{a}_{m}"]["mean_pp"] is None
                                                else e["accuracy"][f"{a}_{m}"]["mean_pp"]
                                                - bm["accuracy"][f"{a}_{m}"]["mean_pp"])
                                   for a in ("single", "iter1", "pool") for m in ("em", "contain", "f1")}
    out["oracle"] = {m: _acc(nr, f"oracle_{m}") for m in ("em", "contain", "f1")}
    return out


def failure_decomposition(rows: Sequence[dict], base: Dict[str, str]) -> Dict[str, dict]:
    """只报告：B_r 答错（EM = 0）的非路由题次按 无金标标题 / 语料缺页 / 检索未取全 / 择页可救 / 读取受限（Oracle 也错）
    / 其他 依次归类。语料缺页要 D0 的 numeric 文件（没有时记 unknown_corpus）。"""
    out = {}
    for r in arms.RETRIEVERS:
        b = base[r]
        d = {k: 0 for k in ("n_wrong", "no_gold", "corpus_missing", "unknown_corpus", "not_retrieved", "selectable",
                            "reader_limited", "other")}
        for x in rows:
            if x["routed"] or x[f"{r}_{b}_em"]:
                continue
            d["n_wrong"] += 1
            if x["n_gold"] == 0:
                d["no_gold"] += 1
            elif x.get("d0_all_gold_in_corpus") is None and not x[f"{r}_full"]:
                d["unknown_corpus"] += 1
            elif x.get("d0_all_gold_in_corpus") is False:
                d["corpus_missing"] += 1
            elif not x[f"{r}_full"]:
                d["not_retrieved"] += 1
            elif x[f"{r}_pg_em"]:
                d["selectable"] += 1
            elif x.get("oracle_em") == 0:
                d["reader_limited"] += 1
            else:
                d["other"] += 1
        out[r] = d
    return out


def stage_stats(args) -> int:
    dss, bbs = list(dict.fromkeys(args.datasets)), list(dict.fromkeys(args.backbones))
    spath = os.path.join(args.out_dir, "d2.summary.json")
    refuse_existing(spath, args.dry_run)
    inputs = {ds: load_inputs(args, ds) for ds in dss}
    d0_dir = args.d0_dir or args.out_dir
    cells_rows, missing_all, bads = {}, [], {}
    for ds in dss:
        inp = inputs[ds]
        for bb in bbs:
            recs, bad = bka.read_records(bka.stage_files(args.out_dir, "d2", ds, bb))
            missing = [q for q in inp["qids"] if q not in recs]
            if missing and not args.allow_incomplete:
                raise InputError(f"D2 {ds} {bb} 缺 {len(missing)} 题：stats 要求 run 完整（查看部分结果加 --allow-incomplete）")
            if missing:
                missing_all.append(f"{ds}/{bb} missing {len(missing)}")
            d0num = read_numeric(os.path.join(d0_dir, f"d0.{ds}.{bb}.numeric.jsonl")) or {}
            rows = [d2_row(recs[q], inp["rows"][q]["golds"], ds, d0num.get(q)) for q in inp["qids"] if q in recs]
            cells_rows[(ds, bb)] = rows
            bads[(ds, bb)] = bad
    all_rows = [dict(r, dataset=ds, backbone=bb) for (ds, bb), rows in cells_rows.items() for r in rows]
    if args.dry_run:
        print(bka.dump_ascii({"status": "dry_run", "stage": "d2-stats", "guide": "12.5", "datasets": dss,
                              "backbones": bbs, "probe300_sha256": {ds: inputs[ds]["list_sha256"] for ds in dss},
                              "n_records": {f"{d}/{b}": len(v) for (d, b), v in cells_rows.items()},
                              "bad_lines": {f"{d}/{b}": v for (d, b), v in bads.items()},
                              "n_nonrouted": sum(1 for r in all_rows if not r["routed"]), "incomplete": missing_all}))
        return EXIT_OK
    merged = d2_aggregate(all_rows)
    base = merged["B"]
    nr = [r for r in all_rows if not r["routed"]]

    def unit(r: dict) -> dict:
        u = {"dataset": r["dataset"], "qid": r["qid"], "n": 1}
        for rr in arms.RETRIEVERS:
            b = base[rr]
            u[f"full_{rr}"] = int(r[f"{rr}_full"])
            u[f"sel_{rr}"] = (r[f"{rr}_pg_em"] - r[f"{rr}_{b}_em"]) if r[f"{rr}_full"] else 0
        return u

    strata = st.cluster_sums([unit(r) for r in nr], key=lambda r: (r["dataset"], r["qid"]))
    f_dc, f_ds = st.diff_pp("full_e5", "full_bm25"), st.diff_pp("sel_e5", "sel_bm25")
    boot = (st.bootstrap(strata, {"delta_c_pp": f_dc, "delta_sel_pp": f_ds}) if strata
            else {"delta_c_pp": {"lo": None}, "delta_sel_pp": {"lo": None}})
    dsel_by_ds = st.per_dataset(strata, f_ds)
    checks = st.d2_checks(merged["delta_c_pp"], boot["delta_c_pp"]["lo"], merged["e5"]["sel_pp"],
                          merged["delta_sel_pp"], boot["delta_sel_pp"]["lo"], dsel_by_ds, merged["e5"]["selnet_pp"],
                          merged["e5"]["sel_contain_pp"], merged["delta_sel_contain_pp"])
    cells = []
    numeric = {}
    for (ds, bb), rows in cells_rows.items():
        agg = d2_aggregate(rows, base)
        cells.append({"dataset": ds, "backbone": bb, "n": len(rows), "bad_lines": bads[(ds, bb)],
                      "n_routed": sum(1 for r in rows if r["routed"]), **agg})
        numeric[f"d2.{ds}.{bb}.numeric.jsonl"] = rows
    by_ds = {ds: d2_aggregate([r for r in all_rows if r["dataset"] == ds], base) for ds in dss}
    l0 = [r for r in nr if r.get("d0_category") == cv.CAT_L0]
    matches = [r["draft_matches_0a"] for r in nr if r.get("draft_matches_0a") is not None]
    secs = {f"{rr}_{a}": [r[f"{rr}_{a}_seconds"] for r in nr if r.get(f"{rr}_{a}_seconds") is not None]
            for rr in arms.RETRIEVERS for a in ARMS_R}
    secs["oracle"] = [r["oracle_seconds"] for r in nr if r.get("oracle_seconds") is not None]
    full = (args.first is None and set(dss) == set(DATASETS) and set(bbs) == set(BACKBONES) and not missing_all
            and all(len(rows) == N_PER_CELL for rows in cells_rows.values()))
    verdict = st.all_pass(checks) if full else "not_evaluated"
    summary = {
        "status": "ok", "stage": "d2", "guide": "12.5", "task": TASK, "first": args.first, "datasets": dss,
        "backbones": bbs, "full_run": full, "probe300_sha256": {ds: inputs[ds]["list_sha256"] for ds in dss},
        "thresholds": {"delta_c_min_pp": st.D2_MIN_DELTA_C_PP, "sel_e5_min_pp": st.D2_MIN_SEL_PP,
                       "delta_sel_min_pp": st.D2_MIN_DELTA_SEL_PP, "net_ratio_min": st.D2_MIN_NET_RATIO,
                       "min_positive_datasets": st.MIN_POSITIVE_DATASETS, "boot_B": st.BOOT_B,
                       "boot_seed": st.BOOT_SEED, "eps": st.EPS},
        "B": base, "merged": merged, "bootstrap": boot, "delta_sel_pp_by_dataset": dsel_by_ds, "checks": checks,
        "verdict": {"D2": verdict, "H_N2": "holds" if verdict == "pass" else ("not_evaluated" if not full
                                                                              else "rejected"),
                    "reason": None if full else "partial run (--first, a subset, or incomplete d2)"},
        "only_report": {
            "failure_decomposition": failure_decomposition(nr, base),
            "oracle_on_d0_L0": {m: _acc(l0, f"oracle_{m}") for m in ("em", "contain", "f1")},
            "draft_matches_0a": {"n": len(matches), "share": (sum(matches) / len(matches)) if matches else None},
            "gpu_seconds": {k: {"n": len(v), "sum": sum(v), "mean": (sum(v) / len(v)) if v else None}
                            for k, v in secs.items()},
            "by_dataset": by_ds},
        "incomplete": missing_all, "cells": cells,
    }
    write_outputs(args.out_dir, "d2.summary.json", summary, numeric)
    print(bka.dump_ascii(summary))
    return EXIT_OK


# ================================================================ 命令行
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="指南第 12 节：N2 的 D0、D1、D2")
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p, multi: bool = True):
        p.add_argument("--out-dir", default=os.path.join("runs", "n2"), help="结果目录（默认 runs/n2）")
        p.add_argument("--in-dir", default=os.path.join("runs", "bka"), help="0a 记录所在目录（默认 runs/bka）")
        p.add_argument("--dry-run", action="store_true", help="只检查输入并打印摘要（不扫语料、不检索、不加载模型、不写文件）")
        p.add_argument("--first", type=bka._pos_int, default=None, help="只用清单的前 n 题（冒烟用；判定记 not_evaluated）")
        p.add_argument("--ids-dir", default=None, help="题号清单目录；默认 $STEPRAG_DATA_DIR/qids")
        p.add_argument("--id-field", default="id")
        p.add_argument("--question-field", default="question")
        p.add_argument("--answers-field", default="golden_answers")
        p.add_argument("--allow-incomplete", action="store_true", help="上游结果不全时也给出部分统计（判定记 not_evaluated）")
        if multi:
            p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
            p.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))

    def retrieval(p):
        p.add_argument("--text-field", default="txt")
        p.add_argument("--title-field", default="title")

    p = sub.add_parser("diag", help="D0：零 GPU 的失分复诊（CPU）")
    common(p)
    p.add_argument("--corpus", default=None, help=f"wiki-18 语料目录或文件；默认 ${cp.ENV_CORPUS_DIR}")
    p.add_argument("--t0-summary", default=os.path.join("runs", "k1t0", "t0.summary.json"),
                   help="T0 的汇总（逐格对数用；默认 runs/k1t0/t0.summary.json）")
    p.add_argument("--corpus-by-dataset", default=None,
                   help="C1（第 13.4 节）：每个数据集一个库的根目录（c1_corpus.py build 的 --root，通常为 "
                        "$STEPRAG_C1_DIR/corpus）；给出时不读 wiki-18，--in-dir、--out-dir、--t0-summary 必须显式给出")
    p.add_argument("--probe300-ref", default=None,
                   help="C1：旧设定的汇总（含 probe300_sha256，例如 runs/n2/d1.summary.json），逐个数据集比对清单的 "
                        "SHA-256（第 13.4 节）；不给时记 absent")

    p = sub.add_parser("cover", help="D1：检索层检验（CPU；要 BM25 与 E5 两个检索服务）")
    common(p)
    retrieval(p)
    p.add_argument("--d0-dir", default=None, help="D0 的结果目录（默认与 --out-dir 相同）")

    p = sub.add_parser("run", help="D2：四卡读取（GPU）")
    common(p, multi=False)
    retrieval(p)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--backbone", required=True, choices=BACKBONES)
    p.add_argument("--shard", default="1/1", help="k/n：只做清单中下标 mod n = k − 1 的题（各片写各自的文件）")
    p.add_argument("--resume", action="store_true", help="跳过本片结果文件里已有的题")
    p.add_argument("--stop-file", default="", help="该文件存在时，做完当前题即停")
    p.add_argument("--demo", default=None, help="示例文件；默认 $STEPRAG_DATA_DIR/demos/<数据集>.json")
    p.add_argument("--score-chunk", type=bka._pos_int, default=8)
    p.add_argument("--d1-dir", default=None, help="D1 的结果目录（默认与 --out-dir 相同）")

    p = sub.add_parser("stats", help="D2：统计与判定（CPU）")
    common(p)
    p.add_argument("--d0-dir", default=None, help="D0 的结果目录（只报告项用；默认与 --out-dir 相同）")
    return ap


STAGES = {"diag": stage_diag, "cover": stage_cover, "run": stage_run, "stats": stage_stats}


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
