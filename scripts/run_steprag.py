#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 5 步：主实验（只在冒烟通过后运行）。单卡、只推理、不训练。

对题集逐题运行 S1–S7（布尔题走闭卷答案），逐题追加写入结果；支持断点续跑（--resume）与
停止文件（--stop-file：文件出现后，做完当前这道题即停下，让出显卡）。
题的范围：默认整个题集；--limit n 只跑文件顺序的前 n 题；--ids 只跑题号清单中的题，按清单顺序
（题号缺失、清单为空或有重复都报错退出；与 --limit 不能同时给出）。
每题记录 StepRead 的答案、每一句的出处段落、成本，以及 StepRead 与草稿（即 Single 的输出）
在三种抽取口径下的 EM、F1、包含式。最后在标准输出打印纯 ASCII 的汇总 JSON
（给了 --ids 时只汇总清单中的题）。

本仓库目前只实现 StepRead 与 Single；其余对照臂另行补充。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steprag.config import ENV_INDEX_URL, ENV_MODEL_DIR, K_CHOICES, P0_TOP_K, SHALLOW_K, require_env  # noqa: E402
from steprag.io_utils import (QidListError, append_jsonl, default_demo_path, default_questions_path,  # noqa: E402
                              done_ids, load_questions, mean, read_jsonl, read_qid_list)
from steprag.lm import HFBranchSession, load_hf  # noqa: E402
from steprag.prompts import context_pieces, load_demo  # noqa: E402
from steprag.retrieval import HttpBM25Retriever  # noqa: E402
from steprag.stepread import generate_plain, run_question  # noqa: E402
from steprag.text import CONVENTIONS, score_all  # noqa: E402


def summarize(rows, dataset):
    out = {"dataset": dataset, "n": len(rows), "n_routed": sum(1 for r in rows if r["routed"])}
    for arm in ("steprag", "single"):
        key = "scores" if arm == "steprag" else "single_scores"
        out[arm] = {conv: {m: mean(100.0 * r[key][conv][m] for r in rows)
                           for m in ("em", "f1", "contain", "correct")} for conv in CONVENTIONS}
    nr = [r for r in rows if not r["routed"]]
    out["seconds_per_question"] = {k: mean(r["seconds"].get(k, 0.0) for r in nr)
                                   for k in ("draft", "stepread", "retrieval")}
    out["mean_pool_size"] = mean(len(r["pool_ids"]) for r in nr)
    out["mean_sentences"] = mean(len(r["sentences"]) for r in nr)
    out["closed_book_sentence_share"] = mean(
        sum(1 for s in r["sentences"] if s["branch"] == 0) / max(1, len(r["sentences"])) for r in nr)
    out["stop_reasons"] = {k: sum(1 for r in nr if r["stop_reason"] == k) for k in sorted({r["stop_reason"] for r in nr})}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="StepRead 主实验（单卡，只推理）")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--k", type=int, default=None, choices=(SHALLOW_K,) + tuple(K_CHOICES),
                    help="池子深度：V0 定下的 K（深池），或 5（浅池）")
    ap.add_argument("--out", required=True, help="逐题结果（JSON Lines，追加写入）")
    ap.add_argument("--questions", default="", help="题集文件；默认 $STEPRAG_DATA_DIR/<数据集>/questions.jsonl")
    ap.add_argument("--demo", default="", help="示例文件；默认 $STEPRAG_DATA_DIR/demos/<数据集>.json")
    ap.add_argument("--id-field", default="id")
    ap.add_argument("--question-field", default="question")
    ap.add_argument("--answers-field", default="golden_answers")
    ap.add_argument("--text-field", default="txt")
    ap.add_argument("--title-field", default="title")
    ap.add_argument("--limit", type=int, default=None, help="只跑题集文件顺序的前 n 题；不能与 --ids 同时给出")
    ap.add_argument("--ids", default=None,
                    help="题号清单（JSON：字符串数组，或 {\"qids\": [...]} 对象）：只跑清单中的题，按清单顺序；"
                         "题号按 --id-field（默认 id，即 FlashRAG 的 id）精确匹配；不能与 --limit 同时给出")
    ap.add_argument("--resume", action="store_true", help="跳过结果文件里已有的题")
    ap.add_argument("--stop-file", default="", help="该文件存在时，做完当前题即停")
    ap.add_argument("--score-chunk", type=int, default=8)
    ap.add_argument("--drafts-only", action="store_true",
                    help="只生成草稿（Single 的输出），写成 {id, draft, p0_ids}，供 V0 使用；此时 --k 不起作用")
    args = ap.parse_args()
    if not args.drafts_only and args.k is None:
        ap.error("缺少 --k（只生成草稿时才可以不给）")
    if args.ids is not None and args.limit is not None:
        ap.error("--ids 与 --limit 不能同时给出（两者含义冲突，不自动组合）：按题号清单运行时请去掉 --limit")
    qids = None
    if args.ids is not None:
        try:
            qids = read_qid_list(args.ids)
        except QidListError as e:
            print(f"--ids 有误：{e}", file=sys.stderr)
            return 2

    if os.path.exists(args.out) and not args.resume:
        print(f"结果文件已存在：{args.out}（续跑请加 --resume，否则换一个文件名）", file=sys.stderr)
        return 2
    import torch
    model_dir = require_env(ENV_MODEL_DIR)
    retriever = HttpBM25Retriever(require_env(ENV_INDEX_URL), args.text_field, args.title_field)
    demo = load_demo(args.demo or default_demo_path(args.dataset))
    try:
        qs = load_questions(args.questions or default_questions_path(args.dataset), args.id_field,
                            args.question_field, args.answers_field, args.limit, qids=qids)
    except QidListError as e:
        print(f"--ids 有误：{e}", file=sys.stderr)
        return 2
    ids_info = {} if qids is None else {"ids_file": os.path.basename(args.ids), "n_ids": len(qids)}
    skip = done_ids(args.out) if args.resume else set()
    model, tok = load_hf(model_dir)
    sess = HFBranchSession(model, score_chunk=args.score_chunk)

    t0 = time.time()
    n_done = 0
    with torch.inference_mode():
        for i, q in enumerate(qs):
            if q["qid"] in skip:
                continue
            if args.stop_file and os.path.exists(args.stop_file):
                print(f"[run] 发现停止文件，已在第 {i} 题前停下", file=sys.stderr)
                break
            if args.drafts_only:
                p0 = retriever.search(q["question"], P0_TOP_K)
                out = generate_plain(sess, tok, tok.encode_pieces(context_pieces(demo, [p.text for p in p0],
                                                                                 q["question"])))
                append_jsonl(args.out, {"id": q["qid"], "qid": q["qid"], "dataset": args.dataset,
                                        "draft": out.prediction, "p0_ids": [p.pid for p in p0]})
                n_done += 1
                continue
            res = run_question(q["qid"], q["question"], demo=demo, retriever=retriever, sess=sess, tok=tok,
                               K=args.k, draft=q.get("draft"), closed_book=q.get("closed_book"))
            row = res.to_json()
            row["dataset"] = args.dataset
            row["scores"] = score_all(res.prediction, q["answers"], args.dataset)
            row["single_scores"] = score_all(res.draft if not res.routed else res.prediction, q["answers"],
                                             args.dataset)
            append_jsonl(args.out, row)
            n_done += 1
            if n_done % 20 == 0:
                print(f"[run] {i + 1}/{len(qs)}，{time.time() - t0:.0f} 秒", file=sys.stderr, flush=True)

    if args.drafts_only:
        print(json.dumps({"dataset": args.dataset, "drafts_written_this_run": n_done,
                          "elapsed_s_this_run": round(time.time() - t0, 1), **ids_info}, ensure_ascii=True))
        return 0
    rows = [r for r in read_jsonl(args.out) if r.get("dataset") == args.dataset]
    if qids is not None:            # 只汇总清单中的题；结果文件里清单以外的题（例如续跑了别的清单）单独计数
        wanted = set(qids)
        ids_info["n_rows_not_in_ids"] = sum(1 for r in rows if r.get("qid") not in wanted)
        rows = [r for r in rows if r.get("qid") in wanted]
    summary = summarize(rows, args.dataset)
    summary.update({"k": args.k, "model": os.path.basename(os.path.normpath(model_dir)),
                    "elapsed_s_this_run": round(time.time() - t0, 1), "n_this_run": n_done})
    summary.update(ids_info)
    print(json.dumps(summary, ensure_ascii=True, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
