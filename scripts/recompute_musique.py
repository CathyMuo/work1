#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指南第 10.1 节（D-1 的第 −1 步，零 GPU）：对 MuSiQue 的逐题输出重新计分，比较 StepRead 与 Single。

只读输入；不用 GPU，不依赖 torch。输入是 run_steprag.py 写出的逐题结果（JSON Lines），每行同时含两个臂：
StepRead 的输出在 prediction，Single 的输出在 draft；布尔题路由到闭卷时，两个臂都取 prediction（与
run_steprag.py 的 single_scores 相同）。两个臂取自同一行，按题天然对齐；任一臂缺字段的行，两个臂一起剔除。
金标答案取题集文件（默认 $STEPRAG_DATA_DIR/musique/questions.jsonl）。

计分只用 steprag/text.py 的 score_all 与 contains_answer，不另写计分：
  * 原口径：strict、strict_line、legacy 三种抽取口径下的 EM、F1、包含式与是否答对（score_all）；
  * 截断口径（诊断用）：原文中答案标记出现两次及以上时，先用 cut_repeated_marker 截掉第二个标记起的文字，
    再用 score_all 计分。只改送进计分的文字，不改冻结的抽取与计分规则；
  * 全文包含：contains_answer(整段输出, 金标)，只作描述，不进入判定。

输入文件：--runs-dir 目录下（不进子目录）文件名形如 musique.<骨干>.k<K>.<子集>[.<任意后缀>].jsonl 的文件，
子集为 eval1000、eval150、eval50；同一（骨干, K, 子集）的多个文件（分片）合并。文件名不合此式时用 --manifest：
  {"runs": [{"backbone": "Qwen3-8B", "k": 20, "subset": "eval1000", "files": ["a.jsonl", "b.jsonl"]}, ...]}
（files 为相对 --runs-dir 的路径；不给 --runs-dir 时相对清单文件所在目录；k 可省略）。
结果按（骨干, K, 子集）分组，另按（K, 子集）合并全部骨干；判定规则见指南第 10.1 节。
汇总 JSON（纯 ASCII）打印到标准输出；输入有误时打印 {"status": "error", ...} 并以退出码 2 结束。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steprag.config import ANSWER_MARKER, ENV_DATA_DIR, FINAL_SUFFIX, get_env  # noqa: E402
from steprag.io_utils import QidListError, load_questions, read_qid_list  # noqa: E402
from steprag.text import CONVENTIONS, contains_answer, score_all  # noqa: E402

DATASET = "musique"
ENV_RUNS_DIR = "STEPRAG_RUNS_DIR"
ARMS = ("stepread", "single")
METRICS = ("em", "f1", "contain", "correct")
BINARY_METRICS = ("em", "contain", "correct")
VERDICT_CONVENTIONS = ("strict", "strict_line")     # 判定同时看这两种口径，方向一致才下结论
SUBSET_ORDER = ("eval1000", "eval150", "eval50")
VERDICT_K = 20                                      # 判定只用深池 K = 20 的 eval1000
EVAL1000_N = 1000
SHOW = 5                                            # 报错时最多列出的题号个数
RUN_NAME = re.compile(r"^musique\.(?P<backbone>.+?)\.k(?P<k>\d+)\.(?P<subset>eval1000|eval150|eval50)"
                      r"(?:\.[^/\\]+)?\.jsonl$")
CUT_LEAD = FINAL_SUFFIX.strip()[: -len(ANSWER_MARKER)]   # "So "：答案后缀里位于答案标记之前的引导词
CUT_RULE = ("cut at the 2nd answer marker, drop the lead word '%s' right before it and trailing spaces; "
            "then score_all" % CUT_LEAD.strip())

GroupKey = Tuple[str, Optional[int], str]           # （骨干, K, 子集）


class InputError(ValueError):
    """输入不能用：目录或文件读不到、没有可用的逐题输出、清单格式不对、同一题号有两种不同的输出。"""


# ================================================================ 截断口径（诊断用）
def cut_repeated_marker(text: str) -> str:
    """答案标记在原文中出现两次及以上时，从第二个标记处截断，并去掉紧挨在它前面的引导词 "So "（答案后缀
    FINAL_SUFFIX 中位于标记之前的部分）与结尾空白；出现少于两次时原样返回。只改文字，不计分。"""
    first = text.find(ANSWER_MARKER)
    if first < 0:
        return text
    second = text.find(ANSWER_MARKER, first + len(ANSWER_MARKER))
    if second < 0:
        return text
    head = text[:second]
    if head.endswith(CUT_LEAD):
        head = head[: -len(CUT_LEAD)]
    return head.rstrip()


def score_text(text: str, golds: Sequence[str]) -> Dict:
    """一个臂的一道题：原口径与截断口径的 score_all、全文包含、答案标记出现的次数。"""
    orig = score_all(text, golds, DATASET)
    cut_text = cut_repeated_marker(text)
    cut = orig if cut_text == text else score_all(cut_text, golds, DATASET)
    return {"orig": orig, "cut": cut, "anywhere": contains_answer(text, golds),
            "markers": text.count(ANSWER_MARKER)}


# ================================================================ 读输入
def read_rows(path: str) -> Tuple[List[dict], int]:
    """逐行读 JSON Lines：空行跳过；解析失败的行（例如中断时只写了一半的最后一行）与非对象的行计数后跳过。"""
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
    return rows, bad


def row_qid(row: dict) -> Optional[str]:
    q = row.get("qid", row.get("id"))
    if isinstance(q, bool) or not isinstance(q, (str, int)) or str(q) == "":
        return None
    return str(q)


def arm_texts(row: dict) -> Optional[Tuple[str, str]]:
    """（StepRead 的输出, Single 的输出）。与 run_steprag.py 相同：路由到闭卷的题两个臂都取 prediction。
    缺字段或类型不对时返回 None。"""
    pred, routed = row.get("prediction"), row.get("routed")
    if not isinstance(pred, str) or not isinstance(routed, bool):
        return None
    if routed:
        return pred, pred
    draft = row.get("draft")
    if not isinstance(draft, str):
        return None
    return pred, draft


def discover(runs_dir: str) -> Dict[GroupKey, List[str]]:
    """按文件名分组（只看 runs_dir 本层，不进子目录）。"""
    if not os.path.isdir(runs_dir):
        raise InputError(f"读不到逐题输出目录：{runs_dir}")
    groups: Dict[GroupKey, List[str]] = {}
    for name in sorted(os.listdir(runs_dir)):
        m = RUN_NAME.match(name)
        path = os.path.join(runs_dir, name)
        if m and os.path.isfile(path):
            groups.setdefault((m.group("backbone"), int(m.group("k")), m.group("subset")), []).append(path)
    return groups


def read_manifest(path: str, base_dir: str) -> Dict[GroupKey, List[str]]:
    try:
        with open(path, encoding="utf-8-sig") as f:
            obj = json.load(f)
    except OSError as e:
        raise InputError(f"读不到清单文件 {path}：{e}") from e
    except ValueError as e:
        raise InputError(f"清单文件 {path} 不是合法的 JSON：{e}") from e
    runs = obj.get("runs") if isinstance(obj, dict) else None
    if not isinstance(runs, list) or not runs:
        raise InputError(f"清单文件 {path} 需要非空的 runs 数组")
    groups: Dict[GroupKey, List[str]] = {}
    for i, r in enumerate(runs):
        k = r.get("k") if isinstance(r, dict) else None
        ok = (isinstance(r, dict) and isinstance(r.get("backbone"), str) and r["backbone"]
              and isinstance(r.get("subset"), str) and r["subset"]
              and isinstance(r.get("files"), list) and r["files"]
              and all(isinstance(x, str) and x for x in r["files"])
              and (k is None or (isinstance(k, int) and not isinstance(k, bool))))
        if not ok:
            raise InputError(f"清单文件 {path} 的第 {i + 1} 项格式不对：需要 backbone、subset（非空字符串）与 "
                             f"files（非空字符串数组），k 可省略或为整数")
        key = (r["backbone"], k, r["subset"])
        if key in groups:
            raise InputError(f"清单文件 {path} 中（{key[0]}, k={key[1]}, {key[2]}）出现不止一次")
        groups[key] = [x if os.path.isabs(x) else os.path.join(base_dir, x) for x in r["files"]]
    return groups


def collect(paths: Sequence[str], golds: Dict[str, List[str]], show_dir: str):
    """读一组文件，返回（逐题记录, 计数, 文件清单, 见到的题号）。同一题号出现多次：内容相同只留一份并计数；
    内容不同报错（多半是把不同轮次或不同运行的文件放到了一起）。"""
    counts = {"rows": 0, "bad_lines": 0, "no_qid": 0, "other_dataset": 0, "missing_fields": 0, "no_gold": 0,
              "duplicate_rows": 0}
    seen: Dict[str, Optional[Tuple[str, str]]] = {}
    conflicts: List[str] = []
    items, files = [], []
    for path in paths:
        try:
            rows, bad = read_rows(path)
        except OSError as e:
            raise InputError(f"读不到逐题输出 {path}：{e}") from e
        files.append({"file": show_path(path, show_dir), "rows": len(rows), "bad_lines": bad})
        counts["rows"] += len(rows)
        counts["bad_lines"] += bad
        for row in rows:
            qid = row_qid(row)
            if qid is None:
                counts["no_qid"] += 1
                continue
            ds = row.get("dataset")
            if ds is not None and ds != DATASET:
                counts["other_dataset"] += 1
                continue
            texts = arm_texts(row)
            if qid in seen:
                if seen[qid] == texts:
                    counts["duplicate_rows"] += 1
                else:
                    conflicts.append(qid)
                continue
            seen[qid] = texts
            if texts is None:
                counts["missing_fields"] += 1
                continue
            g = golds.get(qid)
            if not g:
                counts["no_gold"] += 1
                continue
            items.append({"qid": qid, "stepread": score_text(texts[0], g), "single": score_text(texts[1], g),
                          "stored": {"stepread": row.get("scores"), "single": row.get("single_scores")}})
    if conflicts:
        raise InputError(f"同一组文件里有 {len(conflicts)} 个题号出现多次且输出不同，前 {SHOW} 个："
                         f"{json.dumps(conflicts[:SHOW], ensure_ascii=False)}；请只放同一轮次的文件，或用 --manifest")
    return items, counts, files, set(seen)


def show_path(path: str, base: str) -> str:
    """输出里只写相对路径（不写本机绝对路径）。"""
    rel = os.path.relpath(path, base) if base else os.path.basename(path)
    return os.path.basename(path) if rel.startswith("..") else rel


# ================================================================ 统计
def pp(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(100.0 * x, 4)


def _mean(xs) -> Optional[float]:
    xs = [float(x) for x in xs]
    return sum(xs) / len(xs) if xs else None


def sign_test_p(b: int, c: int) -> float:
    """配对二值结果的精确双侧符号检验（McNemar 精确检验）：只看两臂结果不同的题，b、c 为两个方向的题数。"""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return float("%.4g" % min(1.0, (2 * tail) / (2 ** n)))     # 整数相除，题数多时也不溢出


def stored_matches(stored, ours: Dict) -> bool:
    """逐题结果里原有的计分（scores / single_scores）与重算结果是否一致（数值差 ≤ 1e-9；原有 pred 时也比 pred）。"""
    try:
        for conv in CONVENTIONS:
            for m in METRICS:
                if abs(float(stored[conv][m]) - float(ours[conv][m])) > 1e-9:
                    return False
            if "pred" in stored[conv] and stored[conv]["pred"] != ours[conv]["pred"]:
                return False
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
    return True


def score_block(items: List[Dict], variant: str, conv: str) -> Dict:
    block = {arm: {m: pp(_mean(it[arm][variant][conv][m] for it in items)) for m in METRICS} for arm in ARMS}
    block["diff"] = {m: pp(_mean(it["stepread"][variant][conv][m] - it["single"][variant][conv][m] for it in items))
                     for m in METRICS}
    disc = {}
    for m in BINARY_METRICS:
        b = sum(1 for it in items if it["stepread"][variant][conv][m] > it["single"][variant][conv][m])
        c = sum(1 for it in items if it["stepread"][variant][conv][m] < it["single"][variant][conv][m])
        disc[m] = {"stepread_only": b, "single_only": c, "p_exact": sign_test_p(b, c)}
    block["discordant"] = disc
    return block


def gap_block(items: List[Dict], conv: str) -> Dict:
    """EM 与包含式之差的分解（原口径）。恒等式：contain_minus_em_pp = repeated_marker_pp + other_pp − em_not_contain_pp。"""
    n = len(items)
    out = {}
    for arm in ARMS:
        rows = [it[arm] for it in items]
        ce = [r for r in rows if r["orig"][conv]["contain"] == 1 and r["orig"][conv]["em"] == 0]
        rep = [r for r in ce if ANSWER_MARKER in r["orig"][conv]["pred"]]
        n_ec = sum(1 for r in rows if r["orig"][conv]["em"] == 1 and r["orig"][conv]["contain"] == 0)
        out[arm] = {
            "n_contain_not_em": len(ce),
            "repeated_marker": len(rep),
            "repeated_marker_fixed_by_cut": sum(1 for r in rep if r["cut"][conv]["em"] == 1),
            "other": len(ce) - len(rep),
            "n_em_not_contain": n_ec,
            "contain_minus_em_pp": pp((len(ce) - n_ec) / n),
            "repeated_marker_pp": pp(len(rep) / n),
            "other_pp": pp((len(ce) - len(rep)) / n),
            "em_not_contain_pp": pp(n_ec / n),
            "em_up_by_cut": sum(1 for r in rows if r["cut"][conv]["em"] > r["orig"][conv]["em"]),
            "em_down_by_cut": sum(1 for r in rows if r["cut"][conv]["em"] < r["orig"][conv]["em"]),
        }
    s, g = out["stepread"], out["single"]
    out["diff_pp"] = {k: round(s[k + "_pp"] - g[k + "_pp"], 4)
                      for k in ("contain_minus_em", "repeated_marker", "other", "em_not_contain")}
    return out


def _fmt(x: float) -> str:
    return "%+.1f" % x


def group_verdict(scores: Optional[Dict]) -> Dict:
    """判定（预先写死，见指南第 10.1 节）：strict 与 strict_line 两种口径方向一致才下结论。
    contain：包含式下 StepRead − Single > 0 为 leading，≤ 0 为 not_leading；
    em_after_cut：截断口径下 EM 的 StepRead − Single > 0 为 leading，≤ 0 为 not_leading；方向不一致为 inconsistent。"""
    if not scores:
        return {"contain": "no_data", "em_after_cut": "no_data", "by_convention": None, "statements": []}
    by = {}
    for conv in VERDICT_CONVENTIONS:
        orig, cut = scores[conv]["diff"], scores[conv + ".cut"]["diff"]
        by[conv] = {"contain_diff_pp": orig["contain"], "em_diff_pp": orig["em"], "em_diff_pp_cut": cut["em"],
                    "stepread_leads_on_contain": orig["contain"] > 0, "stepread_leads_on_em_after_cut": cut["em"] > 0,
                    "stepread_leads_on_em": orig["em"] > 0}

    def code(flags):
        return "leading" if all(flags) else ("not_leading" if not any(flags) else "inconsistent")

    contain = code([by[c]["stepread_leads_on_contain"] for c in VERDICT_CONVENTIONS])
    em_cut = code([by[c]["stepread_leads_on_em_after_cut"] for c in VERDICT_CONVENTIONS])
    em_orig = code([by[c]["stepread_leads_on_em"] for c in VERDICT_CONVENTIONS])
    s, sl = by["strict"], by["strict_line"]
    nums = "（strict / strict_line）"
    st = [f"包含式{nums}：StepRead − Single = {_fmt(s['contain_diff_pp'])} / {_fmt(sl['contain_diff_pp'])} 分。" + {
        "not_leading": "StepRead 在 MuSiQue 上不领先。",
        "leading": "StepRead 在 MuSiQue 上领先。",
        "inconsistent": "两种口径方向不一致，不下结论。"}[contain]]
    em_text = (f"EM{nums}：原口径 {_fmt(s['em_diff_pp'])} / {_fmt(sl['em_diff_pp'])} 分，"
               f"截断口径 {_fmt(s['em_diff_pp_cut'])} / {_fmt(sl['em_diff_pp_cut'])} 分。")
    if em_cut == "leading":
        em_text += "EM 差仍在：截断重复的答案标记后 StepRead 的 EM 仍高于 Single，EM 与包含式之差的分解见 gap。"
    elif em_cut == "not_leading" and em_orig == "leading":
        em_text += "截断重复的答案标记后 EM 领先消失：原口径下的 EM 领先来自重复的答案标记（格式假差）。"
    elif em_cut == "not_leading":
        em_text += "StepRead 的 EM 在截断前后都不领先。"
    else:
        em_text += "截断口径下两种口径方向不一致，不下结论。"
    st.append(em_text)
    return {"contain": contain, "em_after_cut": em_cut, "em_original": em_orig, "by_convention": by,
            "statements": st}


def summarize(items: List[Dict], counts: Dict, expected: Optional[Sequence[str]] = None,
              seen_qids: Optional[set] = None) -> Dict:
    n = len(items)
    out: Dict = {"n_paired": n, "counts": counts}
    if expected is not None and seen_qids is not None:
        exp = set(expected)
        out["expected"] = {"n_expected": len(exp), "n_missing": len(exp - seen_qids),
                           "n_extra": len(seen_qids - exp)}
    else:
        out["expected"] = None
    if n == 0:
        out.update({"markers": None, "contain_anywhere": None, "stored_check": None, "scores": None, "gap": None})
        out["verdict"] = group_verdict(None)
        return out
    out["markers"] = {arm: {"0": sum(1 for it in items if it[arm]["markers"] == 0),
                            "1": sum(1 for it in items if it[arm]["markers"] == 1),
                            "2+": sum(1 for it in items if it[arm]["markers"] >= 2),
                            "share_2plus_pct": pp(_mean(it[arm]["markers"] >= 2 for it in items))} for arm in ARMS}
    ca = {arm: pp(_mean(it[arm]["anywhere"] for it in items)) for arm in ARMS}
    ca["diff"] = round(ca["stepread"] - ca["single"], 4)
    out["contain_anywhere"] = ca
    chk = {}
    for arm in ARMS:
        present = [it for it in items if isinstance(it["stored"][arm], dict)]
        chk[arm] = {"checked": len(present), "absent": n - len(present),
                    "mismatch": sum(1 for it in present if not stored_matches(it["stored"][arm], it[arm]["orig"]))}
    out["stored_check"] = chk
    scores = {}
    for variant in ("orig", "cut"):
        for conv in CONVENTIONS:
            scores[conv if variant == "orig" else conv + ".cut"] = score_block(items, variant, conv)
    out["scores"] = scores
    out["gap"] = {conv: gap_block(items, conv) for conv in CONVENTIONS}
    out["verdict"] = group_verdict(scores)
    return out


def _subset_rank(subset: str) -> int:
    return SUBSET_ORDER.index(subset) if subset in SUBSET_ORDER else len(SUBSET_ORDER)


def _key_sort(key: GroupKey):
    backbone, k, subset = key
    return (backbone, -1 if k is None else k, _subset_rank(subset), subset)


# ================================================================ 主流程
def run(args) -> Dict:
    runs_dir = args.runs_dir or get_env(ENV_RUNS_DIR)
    if args.manifest:
        base = runs_dir or os.path.dirname(os.path.abspath(args.manifest))
        groups = read_manifest(args.manifest, base)
    elif runs_dir:
        base = runs_dir
        groups = discover(runs_dir)
    else:
        raise InputError(f"缺少逐题输出目录：给 --runs-dir，或设置环境变量 {ENV_RUNS_DIR}")
    if not groups:
        raise InputError(f"没有找到 MuSiQue 的逐题输出（文件名应形如 musique.<骨干>.k<K>.<子集>.jsonl，"
                         f"子集为 eval1000、eval150、eval50；否则用 --manifest）：{runs_dir}")

    data_dir = get_env(ENV_DATA_DIR)
    qpath = args.questions or (os.path.join(data_dir, DATASET, "questions.jsonl") if data_dir else "")
    if not qpath:
        raise InputError(f"缺少题集文件：给 --questions，或设置环境变量 {ENV_DATA_DIR}")
    try:
        qs = load_questions(qpath, args.id_field, "question", args.answers_field)
    except OSError as e:
        raise InputError(f"读不到题集文件 {qpath}：{e}") from e
    except (KeyError, ValueError) as e:
        raise InputError(f"题集文件 {qpath} 格式不对（需要 {args.id_field}、question、{args.answers_field}）：{e!r}") from e
    golds = {q["qid"]: q["answers"] for q in qs}
    qids_in_order = [q["qid"] for q in qs]
    ids_dir = args.ids_dir if args.ids_dir is not None else (os.path.join(data_dir, "qids") if data_dir else "")

    runs, pooled_items, pooled_counts, pooled_backbones, file_list = [], {}, {}, {}, []
    for key in sorted(groups, key=_key_sort):
        backbone, k, subset = key
        items, counts, files, seen_qids = collect(groups[key], golds, base)
        expected = None
        if subset == "eval1000":
            expected = qids_in_order[:EVAL1000_N]
        elif ids_dir and subset in SUBSET_ORDER:
            p = os.path.join(ids_dir, f"{DATASET}_{subset}.json")
            if os.path.isfile(p):
                try:
                    expected = read_qid_list(p)
                except QidListError as e:
                    raise InputError(str(e)) from e
        g = {"backbone": backbone, "k": k, "subset": subset, "files": files}
        g.update(summarize(items, counts, expected, seen_qids))
        runs.append(g)
        file_list.extend(files)
        pk = (k, subset)
        pooled_items.setdefault(pk, []).extend(items)
        pooled_backbones.setdefault(pk, []).append(backbone)
        acc = pooled_counts.setdefault(pk, {c: 0 for c in counts})
        for c, v in counts.items():
            acc[c] += v
    if not any(r["n_paired"] for r in runs):
        raise InputError("没有可用的逐题输出：所有文件都为空，或所有行都缺字段、没有金标")

    pooled = []
    for pk in sorted(pooled_items, key=lambda x: (-1 if x[0] is None else x[0], _subset_rank(x[1]), x[1])):
        g = {"backbone": "ALL", "backbones": pooled_backbones[pk], "k": pk[0], "subset": pk[1]}
        g.update(summarize(pooled_items[pk], pooled_counts[pk]))
        pooled.append(g)

    basis = next((g for g in pooled if g["k"] == VERDICT_K and g["subset"] == "eval1000" and g["n_paired"]), None)
    verdict = {"basis": None, "contain": "no_data", "em_after_cut": "no_data", "statements": []}
    if basis is not None:
        v = basis["verdict"]
        verdict = {"basis": f"pooled eval1000, k={VERDICT_K}, backbones={len(basis['backbones'])}",
                   "contain": v["contain"], "em_after_cut": v["em_after_cut"], "em_original": v["em_original"],
                   "statements": v["statements"]}
    verdict["per_backbone_eval1000"] = {
        r["backbone"]: {"contain": r["verdict"]["contain"], "em_after_cut": r["verdict"]["em_after_cut"]}
        for r in runs if r["k"] == VERDICT_K and r["subset"] == "eval1000" and r["n_paired"]}

    return {
        "status": "ok", "step": "guide 10.1 (D-1 step -1, zero GPU)", "dataset": DATASET,
        "arms": {"stepread": "prediction", "single": "draft (prediction when routed)"},
        "conventions": list(CONVENTIONS), "verdict_conventions": list(VERDICT_CONVENTIONS),
        "cut_rule": CUT_RULE,
        "inputs": {"runs_dir": os.path.basename(os.path.normpath(runs_dir)) if runs_dir else None,
                   "manifest": os.path.basename(args.manifest) if args.manifest else None,
                   "questions": os.path.basename(qpath), "n_questions": len(qs),
                   "ids_dir_used": bool(ids_dir and os.path.isdir(ids_dir)), "n_files": len(file_list)},
        "verdict": verdict, "runs": runs, "pooled": pooled,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="第 10.1 节：MuSiQue 两臂重新计分（零 GPU，只读）")
    ap.add_argument("--runs-dir", default=None, help=f"逐题输出所在目录（不进子目录）；默认 ${ENV_RUNS_DIR}")
    ap.add_argument("--manifest", default=None, help="可选：显式列出各（骨干, 子集）的文件（JSON，格式见文首）")
    ap.add_argument("--questions", default=None, help="题集文件（取金标答案）；默认 $STEPRAG_DATA_DIR/musique/questions.jsonl")
    ap.add_argument("--ids-dir", default=None,
                    help="题号清单目录（核对 eval150 / eval50 是否齐全）；默认 $STEPRAG_DATA_DIR/qids，给空串则不核对")
    ap.add_argument("--id-field", default="id")
    ap.add_argument("--answers-field", default="golden_answers")
    args = ap.parse_args(argv)
    try:
        summary = run(args)
    except InputError as e:
        print(json.dumps({"status": "error", "error": str(e)}, ensure_ascii=True))
        print(f"[recompute_musique] {e}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=True, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
