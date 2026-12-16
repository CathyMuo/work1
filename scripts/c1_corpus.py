#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指南第 13 节（C1，W1-1217-01）：用各数据集自带的段落建语料（N1-语料），并在 0a 之前核对 BM25 接口接的是哪个库。
只用 CPU 与标准库，不联网，不加载模型。建库规则写在 n2probe/c1.py 文首（运行前写定，不得事后修改）。

两个子命令：
  build        --dataset <数据集>：读 train 与 dev 两个源文件，写 <根>/<数据集>/corpus.jsonl 与建库记录
               <根>/<数据集>.build.json（<根> 默认 $STEPRAG_C1_DIR/corpus）。核对（13.2 (b)）不通过时不写语料，
               以退出码 3 停下。
               --dry-run：列出源文件的字段结构（只有键名、类型与计数，不含任何值），照常计数与核对，不写文件；
               打印的 corpus.sha256 就是正式建库会写出的语料的 SHA-256。
  check-index  --dataset <数据集>：启动该数据集的 shim 之后，用 probe300 中前 n 个非路由题的问题向 $STEPRAG_INDEX_URL
               检索前 k 段，核对返回的段号都在本数据集的库里、正文与库里逐字相同；不符时以退出码 3 停下（接错了索引）。
源文件默认（13.1）：--train $STEPRAG_DATA_DIR/<数据集>/train.jsonl，--dev $STEPRAG_DATA_DIR/<数据集>/questions.jsonl，
即 FlashRAG 版，只适用于 HotpotQA；2Wiki 与 MuSiQue 必须用 --train、--dev 指向官方发布包。
probe300 的金标标题（核对用）始终取 $STEPRAG_DATA_DIR/<数据集>/questions.jsonl（FlashRAG 的 dev，即 0a、T0、D0 用的
题集）与 qids/<数据集>_probe300.json（逐题核对第 10.2 节 (b) 的构造），读法与规范化同 D0。
输出都是纯 ASCII 的 JSON（打印到标准输出）；建库记录只有文件名、哈希、计数、字段结构与核对，不含正文与路径。
退出码：0 正常；1 检索出错；2 参数或输入有误（文件缺失、字段读不到、结果已存在；标准输出为 {"status": "error", ...}）；
3 核对不通过。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace
from typing import Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import bka_probe as bka  # noqa: E402
from k1probe import data as kd  # noqa: E402
from n2probe import c1, cover as cv  # noqa: E402
from steprag.config import ENV_INDEX_URL, get_env  # noqa: E402
from steprag.retrieval import HttpBM25Retriever  # noqa: E402
from steprag.text import normalize_answer, routes_to_closed_book  # noqa: E402

DATASETS = bka.DATASETS
EXIT_OK, EXIT_RUNTIME, EXIT_INPUT, EXIT_CHECK = 0, 1, 2, 3
InputError = bka.InputError
SHOW = 5


def log(msg: str) -> None:
    print(f"[c1_corpus] {msg}", file=sys.stderr, flush=True)


def root_of(args) -> str:
    if args.root:
        return args.root
    base = get_env(c1.ENV_C1_DIR)
    if not base:
        raise InputError(f"缺少 C1 的工作目录：设 {c1.ENV_C1_DIR}（放在本地盘，第 13.1 节）或给 --root")
    return os.path.join(base, "corpus")


def probe_reference(args, ds: str) -> dict:
    """probe300 的金标标题（与 D0 同一读法与规范化）与金标段落的正文键（只报告）。"""
    file_ids, by_id = bka.read_question_rows(os.path.join(bka.data_dir(), ds, "questions.jsonl"), args.id_field)
    ns = SimpleNamespace(ids_dir=args.ids_dir, first=None)
    qids = bka.load_probe_qids(ns, ds, file_ids)
    miss = [q for q in qids if q not in by_id]
    if miss:
        raise InputError(f"{ds}：清单中 {len(miss)} 个题号在题集里找不到，前 {SHOW} 个：{json.dumps(miss[:SHOW])}")
    gold_by_q, texts, n_unreadable = {}, set(), 0
    for q in qids:
        row = by_id[q]
        gold_by_q[q] = cv.gold_norms(bka.gold_titles_of(row, ds, q))
        try:
            paras = kd.gold_paragraphs(row, ds, q)
        except kd.StructureError:
            paras = None
        if paras is None:
            n_unreadable += 1
            continue
        for t, x in paras:
            texts.add((normalize_answer(t), c1.digest(c1.clean(x))))
    return {"qids": qids, "by_id": by_id, "gold_by_q": gold_by_q,
            "wanted": {g for gs in gold_by_q.values() for g in gs}, "gold_texts": texts,
            "n_unreadable": n_unreadable, "list_sha256": kd.sha256_file(bka.probe_list_path(ns, ds))}


# ================================================================ build
def stage_build(args) -> int:
    ds = args.dataset
    root = root_of(args)
    cdir, out_path, rec_path = c1.corpus_dir(root, ds), c1.corpus_path(root, ds), c1.record_path(root, ds)
    data = bka.data_dir()
    sources = {"train": args.train or os.path.join(data, ds, "train.jsonl"),
               "dev": args.dev or os.path.join(data, ds, "questions.jsonl")}
    for split, p in sources.items():
        if not os.path.isfile(p):
            raise InputError(f"找不到 {ds} 的 {split} 源文件 {os.path.basename(p)}（第 13.1 节；2Wiki 与 MuSiQue 要用官方发布包）")
    if not args.dry_run:
        if os.path.exists(rec_path) or os.path.exists(out_path):
            raise InputError(f"{ds} 的 C1 语料或建库记录已存在：不覆盖（每个库只建一次；重建换 --root）")
        if os.path.isdir(cdir) and any(n.endswith((".json", ".jsonl")) for n in os.listdir(cdir)):
            raise InputError(f"{ds} 的 C1 语料目录里已有 *.json / *.jsonl 文件：目录必须是空的（pyserini 会读目录里的全部文件）")
    ref = probe_reference(args, ds)
    t_start = time.time()
    tmp = out_path + ".tmp"
    fh = None
    keep = False
    try:
        if not args.dry_run:
            os.makedirs(cdir, exist_ok=True)
            fh = open(tmp, "wb")
        try:
            res = c1.build_corpus(ds, sources, ref["wanted"], sink=fh.write if fh else None,
                                  struct_rows=args.struct_rows, log=log)
        except c1.SourceError as e:
            print(bka.dump_ascii({"status": "error", "stage": "build", "guide": "13.1", "dataset": ds, "error": str(e),
                                  "sources": e.sources}))
            log(f"源文件的结构读不到，停下回报（回传上面的字段结构）：{e}")
            return EXIT_INPUT
        if fh is not None:
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()
            fh = None
        for split, p in sources.items():
            res["sources"][split].update(sha256=kd.sha256_file(p), bytes=os.path.getsize(p))
        checks = c1.build_checks(ds, res, ref["wanted"])
        if not args.dry_run:
            checks["written_sha256_ok"] = kd.sha256_file(tmp) == res["corpus"]["sha256"]
        ok = all(checks.values())
        missing = [q for q, gs in ref["gold_by_q"].items() if any(g not in res["found"] for g in gs)]
        summary = {
            "status": "ok" if ok else "check_failed", "stage": "build", "guide": "13.2", "task": c1.TASK,
            "format_version": c1.FORMAT_VERSION, "dataset": ds, "dry_run": bool(args.dry_run),
            "id_prefix": c1.pid_of(ds, 0)[:-c1.ID_WIDTH], "expected_rows": c1.EXPECTED_ROWS[ds],
            "min_median_paragraphs": c1.MIN_MEDIAN_PARAGRAPHS, "sources": res["sources"], "counts": res["counts"],
            "corpus": res["corpus"],
            "probe300": {"list_sha256": ref["list_sha256"], "n_questions": len(ref["qids"]),
                         "n_gold_titles": len(ref["wanted"]), "n_gold_titles_found": len(ref["wanted"] & res["found"]),
                         "n_questions_missing_gold": len(missing), "first_questions_missing_gold": missing[:SHOW]},
            "gold_text_only_report": {"n_gold_paragraphs": len(ref["gold_texts"]),
                                      "n_found_same_text": len(ref["gold_texts"] & res["gold_text_keys"]),
                                      "n_questions_unreadable": ref["n_unreadable"]},
            "checks": checks, "elapsed_s": round(time.time() - t_start, 1),
        }
        if ok and not args.dry_run:
            os.replace(tmp, out_path)
            keep = True
            bka.write_atomic(rec_path, bka.dump_ascii(summary))
        print(bka.dump_ascii(summary))
        if not ok:
            log("建库核对不通过：不写语料，停下回报（第 13.5 节）。" + json.dumps(checks))
            return EXIT_CHECK
        return EXIT_OK
    finally:
        if fh is not None:
            fh.close()
        if not keep and os.path.exists(tmp):
            os.remove(tmp)


# ================================================================ check-index
def stage_check_index(args) -> int:
    ds = args.dataset
    root = root_of(args)
    try:
        rec = c1.read_record(root, ds)
        files = c1.corpus_files_checked(root, ds)
    except c1.C1Error as e:
        raise InputError(str(e)) from e
    url = get_env(ENV_INDEX_URL)
    if not url:
        raise InputError(f"缺少环境变量 {ENV_INDEX_URL}（设为 {ds} 的 C1 接口，第 13.2 节 (c)）")
    file_ids, by_id = bka.read_question_rows(os.path.join(bka.data_dir(), ds, "questions.jsonl"), args.id_field)
    qids = bka.load_probe_qids(SimpleNamespace(ids_dir=args.ids_dir, first=None), ds, file_ids)
    qs = []
    for q in qids:
        text = bka._question_text(by_id[q], args.question_field, q)
        if not routes_to_closed_book(text):
            qs.append(text)
        if len(qs) >= args.n:
            break
    info = {"stage": "check_index", "guide": "13.2", "task": c1.TASK, "dataset": ds, "n_queries": len(qs),
            "k": args.k, "corpus_lines_expected": rec["corpus"]["lines"]}
    if args.dry_run:
        print(bka.dump_ascii(dict(status="dry_run", **info)))
        return EXIT_OK
    retr = HttpBM25Retriever(url, args.text_field, args.title_field)
    hits = []
    n_empty = 0
    try:
        for q in qs:
            hs = retr.search(q, args.k)
            n_empty += int(not hs)
            hits.extend((p.pid, c1.digest(p.text)) for p in hs)
    except RuntimeError as e:
        print(bka.dump_ascii(dict(status="error", error=repr(e), **info)))
        log(f"检索出错：{e!r}")
        return EXIT_RUNTIME
    _, n_lines, digests, dup = c1.scan(files, set(), {pid for pid, _ in hits}, log)
    foreign = [pid for pid, _ in hits if pid not in digests]
    mismatch = sum(1 for pid, d in hits if pid in digests and digests[pid] != d)
    checks = {"corpus_sha256_ok": kd.sha256_file(files[0]) == rec["corpus"]["sha256"],
              "corpus_lines_ok": n_lines == rec["corpus"]["lines"], "hits_ok": len(hits) > 0,
              "ids_in_corpus_ok": not foreign and dup == 0, "texts_match_ok": mismatch == 0}
    ok = all(checks.values())
    print(bka.dump_ascii(dict(status="ok" if ok else "check_failed", **info, n_hits=len(hits), n_empty_results=n_empty,
                              n_ids_not_in_corpus=len(foreign), n_text_mismatch=mismatch,
                              first_ids_not_in_corpus=list(dict.fromkeys(foreign))[:SHOW], checks=checks)))
    if not ok:
        log(f"{ds} 的接口没有接到本数据集的 C1 库（或语料被改过）：不进 0a，停下回报。" + json.dumps(checks))
        return EXIT_CHECK
    return EXIT_OK


# ================================================================ 命令行
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="指南第 13 节（C1）：N1-语料的建库与 BM25 接口核对（CPU）")
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p):
        p.add_argument("--dataset", required=True, choices=DATASETS)
        p.add_argument("--root", default=None, help="C1 语料的根目录；默认 $STEPRAG_C1_DIR/corpus")
        p.add_argument("--ids-dir", default=None, help="题号清单目录；默认 $STEPRAG_DATA_DIR/qids")
        p.add_argument("--id-field", default="id", help="FlashRAG 题集的题号字段（默认 id）")
        p.add_argument("--dry-run", action="store_true", help="只核对并打印，不写文件（check-index 不检索）")

    p = sub.add_parser("build", help="建一个数据集的 C1 语料与建库记录")
    common(p)
    p.add_argument("--train", default=None,
                   help="train 源文件；默认 $STEPRAG_DATA_DIR/<数据集>/train.jsonl（FlashRAG 版，只适用于 HotpotQA）")
    p.add_argument("--dev", default=None, help="dev 源文件；默认 $STEPRAG_DATA_DIR/<数据集>/questions.jsonl")
    p.add_argument("--struct-rows", type=bka._pos_int, default=c1.STRUCT_ROWS, help="字段结构只看每个文件的前 n 行")

    p = sub.add_parser("check-index", help="核对 $STEPRAG_INDEX_URL 接的是该数据集的 C1 库")
    common(p)
    p.add_argument("--n", type=bka._pos_int, default=20, help="用 probe300 中前 n 个非路由题（默认 20）")
    p.add_argument("--k", type=bka._pos_int, default=bka.POOL_K, help="每题检索前 k 段（默认 20）")
    p.add_argument("--question-field", default="question")
    p.add_argument("--text-field", default="txt")
    p.add_argument("--title-field", default="title")
    return ap


STAGES = {"build": stage_build, "check-index": stage_check_index}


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
