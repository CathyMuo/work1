#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 4 步：冒烟（单卡；每个骨干单独运行一次；两个骨干合计约 0.3 GPU 小时）。只推理，不训练。

对前 n 道非布尔题（默认 20；或用 --ids 指定题号清单，按清单顺序取其中的非布尔题，清单中的布尔题按本规则
排除并在标准错误与汇总里列出；--ids 与 --n 不能同时给出），每题依次：
  1. 检索 P0，按对照臂的 Single 提示贪心生成草稿，计时；
  2. StepRead@浅池（K = 5）与 StepRead@深池（K = V0 定下的值），各自计时（只计生成，不含检索）；
  3. 结构检查（每道题）：各分支已落笔长度同步；每句的结束原因与文字相符（句号 / 换行 / 答案标记 / EOS /
     用完预算）；试写不超过 L = 12 个 token；落笔以胜者自己的试写开头（S6）；每句都记下出处；
  4. 抽查（前 --verify-questions 道题的深池）：对每句的胜者、支持度最高的落选证据分支与闭卷分支，
     不用缓存重算试写的对数概率（分支自己与闭卷两种条件），与缓存路径记下的值比较，并核对试写是贪心结果。
判定：结构检查全部通过、抽查在容差内、且（草稿 + 深池第二遍）的平均每题 GPU 秒不超过 Single 的 8 倍，
记为“通过”。汇总写到标准输出（JSON），逐题记录追加写到 --out。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steprag.config import (ANSWER_MARKER, ENV_INDEX_URL, ENV_MODEL_DIR, K_CHOICES, P0_TOP_K, SHALLOW_K,  # noqa: E402
                            SMOKE_MAX_COST_RATIO, TRIAL_TOKENS, require_env)
from steprag.io_utils import (QidListError, append_jsonl, default_demo_path, default_questions_path,  # noqa: E402
                              load_questions, mean, read_qid_list)
from steprag.lm import HFBranchSession, full_context_logprobs, load_hf  # noqa: E402
from steprag.prompts import context_pieces, load_demo  # noqa: E402
from steprag.retrieval import HttpBM25Retriever  # noqa: E402
from steprag.stepread import generate_plain, run_question  # noqa: E402
from steprag.text import (END_BUDGET, END_EOS, END_MARKER, END_NEWLINE, END_PERIOD, ends_with_full_stop,  # noqa: E402
                          routes_to_closed_book)

# 抽查的数值容差（bf16 下缓存路径与完整重算之间的正常差异远小于这些值；缓存、掩码或位置出错时差异是几个 nat）
TOL_MEDIAN_ABS = 0.05        # 逐 token 对数概率差的中位数上限
TOL_MAX_ABS = 1.0            # 逐 token 对数概率差的最大值上限
MIN_GREEDY_AGREE = 0.95      # 试写 token 与完整重算下贪心 token 一致的比例下限
DEFAULT_N = 20               # 不给 --n 也不给 --ids 时的题数


def structural_errors(res, eos_ids) -> list:
    errs = []
    if not res.sync_ok:
        errs.append("分支已落笔长度不同步")
    rounds = (res.debug or {}).get("rounds") or []
    prev_text = ""
    for j, rd in enumerate(rounds):
        trials, w, toks, end, text = rd["trials"], rd["winner"], rd["tokens"], rd["end"], rd["text"]
        if not 0 <= w < len(trials):
            errs.append(f"第 {j + 1} 句：胜者编号越界")
            continue
        if any(len(t) > TRIAL_TOKENS for t in trials):
            errs.append(f"第 {j + 1} 句：试写超过 {TRIAL_TOKENS} 个 token")
        tw = trials[w]
        m = min(len(tw), len(toks))
        if toks[:m] != tw[:m] or (rd["phase"] == "body" and end != END_EOS and len(toks) < len(tw)):
            errs.append(f"第 {j + 1} 句：落笔没有以胜者自己的试写开头")
        if rd["phase"] == "body":
            ok = {END_NEWLINE: "\n" in text,
                  END_PERIOD: ends_with_full_stop(text),
                  END_MARKER: ANSWER_MARKER in prev_text + text and ANSWER_MARKER not in prev_text,
                  END_EOS: True, END_BUDGET: True}.get(end, False)
            if not ok:
                errs.append(f"第 {j + 1} 句：结束原因 {end} 与文字不符：{text[-40:]!r}")
            prev_text += text
    for s in res.sentences:
        if (s["branch"] == 0) != (s["passage_id"] is None):
            errs.append("出处记录与分支编号不一致")
            break
    if len(res.sentences) != len(rounds):
        errs.append("出处记录条数与句数不一致")
    return errs


def spot_check(model, res, max_rows: int) -> dict:
    """不用缓存重算试写的对数概率，与缓存路径记下的值比较。"""
    prompts = res.debug["prompts"]
    diffs, agree, total = [], 0, 0
    committed = []
    for rd in res.debug["rounds"]:
        if rd["phase"] != "body":
            break
        sup = rd["supports"]
        rows = [rd["winner"]]
        losers = sorted((i + 1 for i in range(len(sup)) if i + 1 != rd["winner"]), key=lambda r: -sup[r - 1])
        rows += losers[:1] + [0]
        rows = list(dict.fromkeys(rows))[:max_rows]
        for r in rows:
            trial = rd["trials"][r]
            if not trial:
                continue
            lp, greedy = full_context_logprobs(model, prompts[r] + committed, trial)
            diffs += [abs(a - b) for a, b in zip(lp, rd["own"][r])]
            agree += sum(int(g == t) for g, t in zip(greedy, trial))
            total += len(trial)
            if r >= 1:
                lp0, _ = full_context_logprobs(model, prompts[0] + committed, trial)
                diffs += [abs(a - b) for a, b in zip(lp0, rd["base"][r - 1])]
        committed = committed + list(rd["tokens"])
    return {"n_values": len(diffs), "median_abs": statistics.median(diffs) if diffs else None,
            "max_abs": max(diffs) if diffs else None, "greedy_agree": (agree / total) if total else None}


def main() -> int:
    ap = argparse.ArgumentParser(description="StepRead 冒烟（单卡）")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--deep-k", type=int, required=True, choices=K_CHOICES, help="V0 定下的 K")
    ap.add_argument("--n", type=int, default=None,
                    help=f"题数（只取非布尔题；默认 {DEFAULT_N}）；不能与 --ids 同时给出")
    ap.add_argument("--ids", default=None,
                    help="题号清单（JSON：字符串数组，或 {\"qids\": [...]} 对象）：按清单顺序取其中的非布尔题；"
                         "题号按 --id-field（默认 id，即 FlashRAG 的 id）精确匹配；不能与 --n 同时给出")
    ap.add_argument("--out", required=True, help="逐题记录（JSON Lines，追加写入）")
    ap.add_argument("--questions", default="", help="题集文件；默认 $STEPRAG_DATA_DIR/<数据集>/questions.jsonl")
    ap.add_argument("--demo", default="", help="示例文件；默认 $STEPRAG_DATA_DIR/demos/<数据集>.json")
    ap.add_argument("--id-field", default="id")
    ap.add_argument("--question-field", default="question")
    ap.add_argument("--answers-field", default="golden_answers")
    ap.add_argument("--text-field", default="txt")
    ap.add_argument("--title-field", default="title")
    ap.add_argument("--verify-questions", type=int, default=2)
    ap.add_argument("--verify-rows", type=int, default=3)
    ap.add_argument("--score-chunk", type=int, default=8)
    args = ap.parse_args()
    if args.ids is not None and args.n is not None:
        ap.error("--ids 与 --n 不能同时给出（两者含义冲突，不自动组合）：按题号清单运行时请去掉 --n")
    qids = None
    if args.ids is not None:
        try:
            qids = read_qid_list(args.ids)
        except QidListError as e:
            print(f"--ids 有误：{e}", file=sys.stderr)
            return 2
    elif args.n is None:
        args.n = DEFAULT_N

    import torch
    model_dir = require_env(ENV_MODEL_DIR)
    retriever = HttpBM25Retriever(require_env(ENV_INDEX_URL), args.text_field, args.title_field)
    demo = load_demo(args.demo or default_demo_path(args.dataset))
    try:
        loaded = load_questions(args.questions or default_questions_path(args.dataset), args.id_field,
                                args.question_field, args.answers_field, qids=qids)
    except QidListError as e:
        print(f"--ids 有误：{e}", file=sys.stderr)
        return 2
    qs = [q for q in loaded if not routes_to_closed_book(q["question"])]
    ids_info = {}
    if qids is None:
        qs = qs[: args.n]
    else:
        skipped = [q["qid"] for q in loaded if routes_to_closed_book(q["question"])]
        ids_info = {"ids_file": os.path.basename(args.ids), "n_ids": len(qids), "ids_skipped_boolean": skipped}
        if skipped:
            print(f"[smoke] 清单中有 {len(skipped)} 道布尔题（走闭卷，不经过 StepRead），按冒烟规则不测："
                  f"{json.dumps(skipped[:5], ensure_ascii=False)}{' 等' if len(skipped) > 5 else ''}",
                  file=sys.stderr, flush=True)
        if not qs:
            print("--ids 有误：清单中没有非布尔题，冒烟无题可测", file=sys.stderr)
            return 2
    t_load = time.perf_counter()
    model, tok = load_hf(model_dir)
    load_s = time.perf_counter() - t_load
    sess = HFBranchSession(model, score_chunk=args.score_chunk)
    torch.cuda.reset_peak_memory_stats()

    per_q, all_errs, checks = [], [], []
    with torch.inference_mode():
        for i, q in enumerate(qs):
            p0 = retriever.search(q["question"], P0_TOP_K)
            sess.sync()
            t0 = time.perf_counter()
            single = generate_plain(sess, tok, tok.encode_pieces(context_pieces(demo, [p.text for p in p0],
                                                                                q["question"])))
            sess.sync()
            t_single = time.perf_counter() - t0
            verify = i < args.verify_questions
            row = {"qid": q["qid"], "single": {"prediction": single.prediction, "seconds": t_single,
                                                "stop_reason": single.stop_reason}}
            for name, k in (("shallow", SHALLOW_K), ("deep", args.deep_k)):
                res = run_question(q["qid"], q["question"], demo=demo, retriever=retriever, sess=sess, tok=tok,
                                   K=k, draft=single.prediction, p0=p0, record=True)
                errs = structural_errors(res, tok.eos_ids)
                all_errs += [f"{q['qid']} {name}：{e}" for e in errs]
                if verify and name == "deep":
                    sc = spot_check(model, res, args.verify_rows)
                    checks.append(sc)
                out = res.to_json()
                out["structural_errors"] = errs
                if not verify:
                    out.pop("debug", None)
                else:
                    out["debug"].pop("prompts", None)
                row[name] = out
            append_jsonl(args.out, row)
            per_q.append(row)
            print(f"[smoke] {i + 1}/{len(qs)} Single {t_single:.2f}s  浅池 {row['shallow']['seconds']['stepread']:.2f}s"
                  f"  深池 {row['deep']['seconds']['stepread']:.2f}s（N = {len(row['deep']['pool_ids'])}）",
                  file=sys.stderr, flush=True)

    s_single = mean(r["single"]["seconds"] for r in per_q)
    s_shallow = mean(r["shallow"]["seconds"]["stepread"] for r in per_q)
    s_deep = mean(r["deep"]["seconds"]["stepread"] for r in per_q)
    ratio_total = (s_single + s_deep) / s_single if s_single else None
    diffs_med = [c["median_abs"] for c in checks if c["median_abs"] is not None]
    diffs_max = [c["max_abs"] for c in checks if c["max_abs"] is not None]
    agrees = [c["greedy_agree"] for c in checks if c["greedy_agree"] is not None]
    spot_ok = bool(checks) and all(x <= TOL_MEDIAN_ABS for x in diffs_med) and all(x <= TOL_MAX_ABS for x in diffs_max) \
        and all(x >= MIN_GREEDY_AGREE for x in agrees)
    cost_ok = ratio_total is not None and ratio_total <= SMOKE_MAX_COST_RATIO
    passed = (not all_errs) and spot_ok and cost_ok

    def rate(name, pred):
        xs = [pred(r[name]) for r in per_q]
        return sum(xs) / len(xs) if xs else None

    summary = {
        "model": os.path.basename(os.path.normpath(model_dir)),
        "dataset": args.dataset, "n_questions": len(per_q), "deep_k": args.deep_k,
        "seconds_per_question": {"single": s_single, "stepread_shallow": s_shallow, "stepread_deep": s_deep},
        "cost_ratio_draft_plus_deep_over_single": ratio_total,
        "cost_ratio_deep_second_pass_over_single": (s_deep / s_single) if s_single else None,
        "cost_gate": SMOKE_MAX_COST_RATIO,
        "mean_pool_size": {"shallow": mean(len(r["shallow"]["pool_ids"]) for r in per_q),
                           "deep": mean(len(r["deep"]["pool_ids"]) for r in per_q)},
        "mean_sentences": {"shallow": mean(len(r["shallow"]["sentences"]) for r in per_q),
                           "deep": mean(len(r["deep"]["sentences"]) for r in per_q)},
        "closed_book_sentence_share_deep": mean(
            sum(1 for s in r["deep"]["sentences"] if s["branch"] == 0) / max(1, len(r["deep"]["sentences"]))
            for r in per_q),
        "answer_line_rate": {"shallow": rate("shallow", lambda x: int(ANSWER_MARKER in x["prediction"])),
                             "deep": rate("deep", lambda x: int(ANSWER_MARKER in x["prediction"]))},
        "stop_reasons_deep": {k: sum(1 for r in per_q if r["deep"]["stop_reason"] == k)
                              for k in sorted({r["deep"]["stop_reason"] for r in per_q})},
        "structural_errors": all_errs[:50], "n_structural_errors": len(all_errs),
        "spot_check": checks,
        "spot_check_tolerance": {"median_abs": TOL_MEDIAN_ABS, "max_abs": TOL_MAX_ABS,
                                 "greedy_agree": MIN_GREEDY_AGREE},
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
        "model_load_seconds": load_s,
        "result": "通过" if passed else "不通过",
        "failed_parts": [x for x, ok in (("结构检查", not all_errs), ("抽查", spot_ok), ("成本", cost_ok)) if not ok],
    }
    summary.update(ids_info)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
