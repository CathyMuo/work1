#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指南第 10.2 节（D-1 的第 0 步）：绑定仿冒（binding knockoff）的前提检验。只推理，不训练。

五个子命令，按顺序运行（完整命令见指南第 10.2 节 (g)）：
  ids  （CPU）按 10.2 (b) 生成 $STEPRAG_DATA_DIR/qids/<数据集>_probe300.json；文件已存在时只核对，不覆盖。
  0a   （GPU）每题、每个骨干：P0 = BM25 前 3（以问题为查询）；草稿 d = Single(q, P0)（与 run_steprag.py 相同的
        提示与贪心生成）；池子 C = P0 ∪ 草稿查询的 BM25 前 20（build_pool，K = 20）。布尔题按冻结路由记
        routed = true，不做后续步骤。
  0b   （CPU）两个骨干的 0a 都完成后：解析标题与主语实体、分类、选替身名、构造仿冒段落、标金标与重叠
        （10.2 (d) 0b 的第 1–7 条），并做 0a 之后的停止检查（10.2 (f)）。检查不通过时以退出码 3 结束，0c 拒绝运行。
  0c   （GPU）两个探针位置（h1 空前缀；h2 草稿正文第一句）上，闭卷分支、各原段落分支、各仿冒段落分支一起试写：
        直接调用 StepRead 的 S4 与支持度（stepread._round，预算取 L = 12，所以不进入 S6 落笔），再在对方分支上
        强制解码（BranchSession.score）：
          A(x, y) = log P(t(x) | x, h) − log P(t(x) | y, h)；W(h) = A(c, c̃) − A(c̃, c)；
          a(h) = log P(t(c) | c, h) − log P(t(c) | b0, h)（StepRead 的支持度 support）；W = W(h1) + W(h2)。
  0d   （CPU）统计与判定（10.2 (d) 0d 与 (h)）：每个（数据集, 骨干）的 AUROC、ΔAUROC、P(W > 0)、knockoff+，
        S1–S3 与该格是否通过；顶层为每个骨干通过的数据集数与前提判定 premise。

输出（都在 --out-dir，默认 runs/bka；<骨干> 即 --backbone 的值）：
  0a.<数据集>.<骨干>[.s<k>of<n>].jsonl    每题一行；含池中段落正文 pool_texts（只留在执行环境，不回传）
  0b.<数据集>.jsonl                       每个（题, 段）一行（两个骨干池子的并集）；含仿冒段落正文 knock_text
  0b.<数据集>.summary.json                计数与停止检查（纯 ASCII）
  0c.<数据集>.<骨干>[.s<k>of<n>].jsonl    每题一行；段落记录在 passages 数组里（字段见 10.2 (e)）
  0d.summary.json                         汇总与判定（纯 ASCII，同时打印到标准输出）
  0d.<数据集>.<骨干>.numeric.jsonl         每段一行，只有题号、段号、数值与标记（不含正文、标题、替身名与试写），供回传
  <结果文件>.failed.json                  0a / 0c 出错时的题号与报错

退出码：0 正常（含遇到停止文件后停下）；1 运行中出错（已写的结果保留，报错写入 *.failed.json）；
2 参数或输入有误（在加载模型之前退出，标准输出为 {"status": "error", ...}）；3 0b 的停止检查不通过。
--dry-run：不加载模型、不检索、不写任何文件。0a、0c 只检查输入（环境变量、题集、清单与其构造、示例、上游文件）
并打印摘要（0a 另逐题读一遍金标支撑标题，有题读不到即报错并写明题数与题号，免得 0a 占卡之后才在 0b 发现）；
0b、0d 照常计算并打印，只是不写文件；ids 只核对、不写清单。
门槛比较留 1e-9 的浮点容差（只消除浮点误差，不改变门槛）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from bisect import bisect_left, bisect_right
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steprag.config import (ANSWER_MARKER, ENV_DATA_DIR, ENV_INDEX_URL, ENV_MODEL_DIR, P0_TOP_K,  # noqa: E402
                            TRIAL_TOKENS, get_env)
from steprag.io_utils import QidListError, append_jsonl, done_ids, read_jsonl, read_qid_list  # noqa: E402
from steprag.lm import HFBranchSession, load_hf  # noqa: E402
from steprag.prompts import closed_book_pieces, context_pieces, load_demo  # noqa: E402
from steprag.retrieval import HttpBM25Retriever, build_pool  # noqa: E402
from steprag.stepread import _round, generate_plain, support  # noqa: E402
from steprag.text import draft_body_sentences, draft_query, normalize_answer, routes_to_closed_book  # noqa: E402

# ================================================================ 预先登记的数值（指南第 10.2 节，不得事后修改）
DATASETS = ("2wikimultihopqa", "hotpotqa", "musique")
RULE_BACKBONES = ("Llama-3.1-8B-Instruct", "Qwen3-8B")      # 第 0 节的规则骨干
POOL_K = 20                  # 第 0 节：K = 20（与 StepRead 相同）
PROBE_N = 300                # 每个数据集的题数
EVAL1000_N = 1000
HOLDOUT_START = 2000         # 2Wiki、HotpotQA：dev 文件顺序第 2,001 题起（第 1,001–2,000 题本步不用）
MUSIQUE_REMAINING = 1302     # MuSiQue：dev 去掉 eval1000、eval50、eval150 后剩下的题数
ALPHA = 0.2                  # knockoff+ 的 α（只报告）
MIN_GOLD = 50                # 有效：金标段落 ≥ 50
MIN_UNRELATED = 200          #       且无关段落 ≥ 200
S1_MIN_AUROC = 0.70          # S1：AUROC(W) ≥ 0.70
S2_MIN_DELTA = 0.03          # S2：AUROC(W) − max(AUROC(a), AUROC(−r)) ≥ 0.03
S3_MAX_P_POS = 0.65          # S3：P(W > 0 | 无关段落) ≤ 0.65
NULL_LOW = 0.40              # 只报告：P(W > 0 | 无关段落) 低于 0.40 时注明
MAX_UNPARSED_SHARE = 0.05    # 0a 之后的停止条件：unparsed 段落超过 5%
MIN_GOLD_QUESTION_SHARE = 0.20   # 或至少含一个金标段落的题不到 20%
MIN_DATASETS_PASSED = 2      # 前提成立 = 两个骨干各自在至少 2 个数据集上通过
EPS = 1e-9                   # 门槛比较的浮点容差

CLASS_KEYWORDS = {
    "person": ("he", "she", "his", "her", "him", "born", "died", "married", "wife", "husband", "son", "daughter",
               "actor", "actress", "singer", "player", "politician", "writer"),
    "work": ("film", "album", "song", "novel", "book", "series", "episode", "released", "directed", "starring",
             "recorded", "published", "single", "game"),
    "place": ("city", "town", "village", "county", "river", "located", "population", "district", "province",
              "capital", "region", "municipality", "island", "mountain"),
    "org": ("company", "university", "college", "school", "founded", "team", "club", "band", "party",
            "organization", "organisation", "corporation", "headquartered", "members"),
}
OTHER = "other"
OVERLAP_STOPWORDS = frozenset(("of in on at to for by and or from with de la le les el del da di du der die das von van "
                               "y").split())
STATUS_OK, STATUS_UNPARSED, STATUS_NO_STANDIN = "ok", "unparsed", "no_standin"
TITLE_QUOTED, TITLE_UNQUOTED = "quoted", "unquoted"     # 第一行的两种形式（10.2 (d) 0b 第 1 条）

EXIT_OK, EXIT_RUNTIME, EXIT_INPUT, EXIT_STOP = 0, 1, 2, 3
VOLATILE_FIELDS = ("seconds", "gpu_peak_gib", "stats")       # 重复记录比较时忽略的字段
SHOW = 5


class InputError(ValueError):
    """参数或输入不能用：在加载模型之前报错退出（退出码 2）。"""


def log(msg: str) -> None:
    print(f"[bka_probe] {msg}", file=sys.stderr, flush=True)


def _clean(x):
    """写 JSON 前把非有限的浮点数换成 None（汇总必须是合法 JSON）。"""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def dump_ascii(obj, indent: Optional[int] = 1) -> str:
    return json.dumps(_clean(obj), ensure_ascii=True, indent=indent)


def _show(xs) -> str:
    return json.dumps(list(xs)[:SHOW], ensure_ascii=False)


# ================================================================ 题集与清单（10.2 (b)）
def spread_sample(qids: Sequence[str], n: int) -> List[str]:
    """均匀取 n 个（与指南第 2 节、GMST 的 run_kgd_sweep.py 相同）。"""
    if n >= len(qids):
        return list(qids)
    if n == 1:
        return [qids[0]]
    sel, last, tot = [], -1, len(qids)
    for i in range(n):
        if i == n - 1:
            idx = tot - 1
        else:
            raw = round(i * (tot - 1) / (n - 1))
            idx = min(max(raw, last + 1), tot - (n - i))
        sel.append(qids[idx])
        last = idx
    return sel


def data_dir() -> str:
    d = get_env(ENV_DATA_DIR)
    if not d:
        raise InputError(f"缺少环境变量 {ENV_DATA_DIR}（数据根目录，见指南第 2 节）")
    return d


def questions_path(args, ds: str) -> str:
    return getattr(args, "questions", None) or os.path.join(data_dir(), ds, "questions.jsonl")


def ids_dir(args) -> str:
    return getattr(args, "ids_dir", None) or os.path.join(data_dir(), "qids")


def probe_list_path(args, ds: str) -> str:
    return os.path.join(ids_dir(args), f"{ds}_probe300.json")


def demo_path(args, ds: str) -> str:
    return getattr(args, "demo", None) or os.path.join(data_dir(), "demos", f"{ds}.json")


def read_question_rows(path: str, id_field: str) -> Tuple[List[str], Dict[str, dict]]:
    """读题集（FlashRAG 的 dev 文件）：返回文件顺序的题号与 题号 → 原始行。题号重复时报错。"""
    try:
        rows = read_jsonl(path)
    except OSError as e:
        raise InputError(f"读不到题集文件 {path}：{e}") from e
    except ValueError as e:
        raise InputError(f"题集文件 {path} 不是合法的 JSON Lines：{e}") from e
    ids: List[str] = []
    by_id: Dict[str, dict] = {}
    dup: List[str] = []
    for r in rows:
        if not isinstance(r, dict) or id_field not in r:
            raise InputError(f"题集文件 {path} 有行缺少 {id_field} 字段")
        q = str(r[id_field])
        if q in by_id:
            dup.append(q)
        by_id[q] = r
        ids.append(q)
    if dup:
        raise InputError(f"题集文件 {path} 中有 {len(dup)} 个题号重复，前 {SHOW} 个：{_show(dup)}")
    return ids, by_id


def probe_candidates(ds: str, ids: Sequence[str], ids_dir_: str) -> List[str]:
    """10.2 (b) 的候选题：2Wiki、HotpotQA 为 dev 文件顺序第 2,001 题起的全部题；MuSiQue 为 dev 去掉 eval1000
    （前 1,000 题）、eval50、eval150 之后剩下的题（必须正好 1,302 题）。"""
    if ds == "musique":
        used = set(ids[:EVAL1000_N])
        for name in ("musique_eval50.json", "musique_eval150.json"):
            try:
                used |= set(read_qid_list(os.path.join(ids_dir_, name)))
            except QidListError as e:
                raise InputError(f"MuSiQue 的 {name} 有误（第 2 节）：{e}") from e
        cand = [q for q in ids if q not in used]
        if len(cand) != MUSIQUE_REMAINING:
            raise InputError(f"MuSiQue 去掉 eval1000、eval50、eval150 后剩 {len(cand)} 题，应为 {MUSIQUE_REMAINING}"
                             "（题集文件可能不是 FlashRAG 的 dev 全集，或 eval 清单不对）：停止并报告")
        return cand
    cand = list(ids[HOLDOUT_START:])
    if len(cand) < PROBE_N:
        raise InputError(f"{ds} 从第 {HOLDOUT_START + 1} 题起只有 {len(cand)} 题，不足 {PROBE_N}"
                         "（题集文件可能不是 dev 全集）：停止并报告")
    return cand


def expected_probe_list(ds: str, ids: Sequence[str], ids_dir_: str) -> List[str]:
    return spread_sample(probe_candidates(ds, ids, ids_dir_), PROBE_N)


def load_probe_qids(args, ds: str, file_ids: Optional[Sequence[str]] = None) -> List[str]:
    """读 probe300 清单；给出 file_ids（题集文件顺序的题号）时再核对清单与 10.2 (b) 的构造完全相同。
    --first n 时只取清单的前 n 题（冒烟用）。"""
    path = probe_list_path(args, ds)
    try:
        qids = read_qid_list(path)
    except QidListError as e:
        raise InputError(f"probe300 清单有误（先运行 ids 子命令）：{e}") from e
    if file_ids is not None:
        exp = expected_probe_list(ds, file_ids, ids_dir(args))
        if qids != exp:
            n_diff = len(set(qids) ^ set(exp)) or sum(1 for a, b in zip(qids, exp) if a != b)
            raise InputError(f"{os.path.basename(path)} 与 10.2 (b) 的构造不一致（{n_diff} 处不同）：清单被改过，"
                             "或题集文件不是 FlashRAG 的 dev 全集；停止并报告")
    if getattr(args, "first", None) is not None:
        qids = qids[: args.first]
    return qids


def answers_of(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    return [str(value)]


def _keys(d: dict) -> str:
    """报错时列出对象现有的键（只有字段名，不含内容），便于执行环境对照实际结构。"""
    return json.dumps(sorted(str(k) for k in d)[:20], ensure_ascii=False)


def musique_support_titles(md: dict, qid: str) -> List[str]:
    """MuSiQue（FlashRAG 版，反馈 #11 第五节）的金标支撑标题：按子问题顺序遍历
    metadata.question_decomposition[*].support_paragraph，取 is_supporting 为真的段落的 title。只读这条路径：
    metadata 里另有 paragraphs 也不读，这条路径读不到时也不退回 paragraphs。
    结构读不到（缺字段、列表为空、类型不符）时报错，写明题号与字段，不跳过、不补造；每个 support_paragraph
    都要有非空字符串 title 与布尔值 is_supporting（也接受 0 / 1）。结构完整而没有 is_supporting 为真的段落时
    返回空列表（该题没有金标标题，计入 n_list_without_gold_titles）。"""
    where = f"题 {qid} 的 metadata.question_decomposition"
    if "question_decomposition" not in md:
        raise InputError(f"题 {qid} 的 metadata 缺 question_decomposition（MuSiQue 的金标支撑标题读 "
                         f"metadata.question_decomposition[*].support_paragraph，10.2 (d) 0b 第 6 条；"
                         f"metadata 现有的键：{_keys(md)}）：停止并报告")
    steps = md["question_decomposition"]
    if not isinstance(steps, list):
        raise InputError(f"{where} 不是列表（{type(steps).__name__}）：停止并报告")
    if not steps:
        raise InputError(f"{where} 是空列表：停止并报告")
    out: List[str] = []
    for i, step in enumerate(steps):
        w = f"{where}[{i}]"
        if not isinstance(step, dict):
            raise InputError(f"{w} 不是对象（{type(step).__name__}）：停止并报告")
        if "support_paragraph" not in step:
            raise InputError(f"{w} 缺 support_paragraph（现有的键：{_keys(step)}）：停止并报告")
        sp = step["support_paragraph"]
        w += ".support_paragraph"
        if not isinstance(sp, dict):
            raise InputError(f"{w} 不是对象（{type(sp).__name__}）：停止并报告")
        for k in ("title", "is_supporting"):
            if k not in sp:
                raise InputError(f"{w} 缺 {k}（现有的键：{_keys(sp)}）：停止并报告")
        title, v = sp["title"], sp["is_supporting"]
        if not isinstance(title, str) or not title.strip():
            raise InputError(f"{w}.title 不是非空字符串（{title!r:.40}）：停止并报告")
        if not (isinstance(v, bool) or (isinstance(v, int) and v in (0, 1))):
            raise InputError(f"{w}.is_supporting 不是布尔值（{v!r:.40}）：停止并报告")
        if v:
            out.append(title)
    return out


def gold_titles_of(row: dict, ds: str, qid: str) -> List[str]:
    """金标支撑标题（10.2 (d) 0b 第 6 条）：2Wiki、HotpotQA 取 metadata.supporting_facts 里的标题（列式
    {"title": [...], ...} 或 [[标题, 句号], ...] 两种形状）；MuSiQue 取 metadata.question_decomposition[*]
    .support_paragraph 里 is_supporting 为真的段落的 title（见 musique_support_titles）。字段读不到或形状不认识
    时报错（停止并报告，不猜）。同一标题只留一个，保持首次出现的顺序。"""
    md = row.get("metadata")
    if not isinstance(md, dict):
        raise InputError(f"题 {qid} 没有 metadata 字段，读不到金标支撑标题（10.2 (d) 0b 第 6 条）：停止并报告")
    out: List[str] = []
    if ds == "musique":
        out = musique_support_titles(md, qid)
    else:
        sf = md.get("supporting_facts")
        if isinstance(sf, dict) and isinstance(sf.get("title"), list):
            out = [str(t) for t in sf["title"]]
        elif isinstance(sf, list) and all(isinstance(x, (list, tuple)) and x and isinstance(x[0], str) for x in sf):
            out = [x[0] for x in sf]
        else:
            raise InputError(f"题 {qid} 的 metadata.supporting_facts 读不到标题：停止并报告")
    return list(dict.fromkeys(out))


def count_without_gold_titles(by_id: Dict[str, dict], qids: Sequence[str], ds: str) -> int:
    """0a 运行前逐题读金标支撑标题，返回读到空列表的题数。有题读不到时把清单读完再报错，写明读不到的题数、
    前几个题号与第一题的原因（一次回传就能看出是个别题还是整个文件的结构不对）。"""
    bad: List[str] = []
    first = ""
    n_empty = 0
    for q in qids:
        try:
            if not gold_titles_of(by_id[q], ds, q):
                n_empty += 1
        except InputError as e:
            bad.append(q)
            first = first or str(e)
    if bad:
        raise InputError(f"清单中 {len(bad)} 题读不到金标支撑标题（10.2 (d) 0b 第 6 条），前 {SHOW} 个：{_show(bad)}；"
                         f"第一题：{first}")
    return n_empty


def check_demo(path: str) -> str:
    """示例文件：每条示例恰好一个答案标记（MuSiQue 若仍是旧示例，标记数是示例数的两倍，见第 9.2 节 (a) 第 3 条）。"""
    try:
        demo = load_demo(path)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise InputError(f"读不到示例文件 {path}：{e!r}") from e
    n_ex, n_mark = demo.count("Question:"), demo.count(ANSWER_MARKER)
    if n_ex == 0 or n_mark != n_ex:
        raise InputError(f"示例文件 {os.path.basename(path)} 有 {n_ex} 条示例、{n_mark} 个答案标记，两者应相等"
                         "（MuSiQue 是 16 个标记时仍是旧示例，先做第 9.2 节 (a) 第 3 条）")
    return demo


def model_dir_checked() -> str:
    d = get_env(ENV_MODEL_DIR)
    if not d:
        raise InputError(f"缺少环境变量 {ENV_MODEL_DIR}（具体模型的目录，见指南第 1 节）")
    if not os.path.isfile(os.path.join(d, "config.json")):
        raise InputError(f"{ENV_MODEL_DIR} 指向的目录里没有 config.json："
                         f"{os.path.basename(os.path.normpath(d))}")
    return d


def model_name(model_dir: str) -> str:
    return os.path.basename(os.path.normpath(model_dir))


# ================================================================ 文件与分片
_SHARD = re.compile(r"^(\d+)/(\d+)$")


def parse_shard(s: str) -> Tuple[int, int]:
    m = _SHARD.match(str(s).strip())
    if not m or not 1 <= int(m.group(1)) <= int(m.group(2)):
        raise InputError(f"--shard 应写成 k/n（1 ≤ k ≤ n），收到 {s!r}")
    return int(m.group(1)), int(m.group(2))


def shard_select(qids: Sequence[str], shard: Tuple[int, int]) -> List[str]:
    """第 k 片取清单中下标 i 满足 i mod n = k − 1 的题（各片互不重叠，合起来正好是整个清单）。"""
    k, n = shard
    return [q for i, q in enumerate(qids) if i % n == k - 1]


def stage_path(out_dir: str, stage: str, ds: str, bb: Optional[str] = None,
               shard: Tuple[int, int] = (1, 1), ext: str = ".jsonl") -> str:
    name = ".".join([stage, ds] + ([bb] if bb else []))
    if shard != (1, 1):
        name += f".s{shard[0]}of{shard[1]}"
    return os.path.join(out_dir, name + ext)


def stage_files(out_dir: str, stage: str, ds: str, bb: str) -> List[str]:
    """某（阶段, 数据集, 骨干）的全部结果文件：不分片的一个，加上各分片。"""
    if not os.path.isdir(out_dir):
        return []
    rx = re.compile("^" + re.escape(f"{stage}.{ds}.{bb}") + r"(?:\.s\d+of\d+)?\.jsonl$")
    return sorted(os.path.join(out_dir, n) for n in os.listdir(out_dir) if rx.match(n))


def _stable(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in VOLATILE_FIELDS}


def read_records(paths: Sequence[str]) -> Tuple[Dict[str, dict], int]:
    """读逐题结果并按题号合并分片。解析失败的行（例如中断时写了一半的最后一行）计数后跳过；同一题号出现
    多次时，除计时字段外内容相同则只留一份，不同则报错（多半是混入了不同运行的文件）。"""
    recs: Dict[str, dict] = {}
    bad = 0
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if not isinstance(obj, dict) or "qid" not in obj:
                    bad += 1
                    continue
                q = str(obj["qid"])
                if q in recs:
                    if _stable(recs[q]) != _stable(obj):
                        raise InputError(f"{os.path.basename(p)}：题 {q} 出现两次且内容不同（多半混入了不同运行的文件）")
                    continue
                recs[q] = obj
    return recs, bad


def require_complete(recs: Dict[str, dict], qids: Sequence[str], what: str) -> None:
    missing = [q for q in qids if q not in recs]
    if missing:
        raise InputError(f"{what} 缺 {len(missing)} 题，前 {SHOW} 个：{_show(missing)}（先把它跑完）")


def write_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ================================================================ 0b：标题、实体、类别、替身名、仿冒段落
_PAREN_TAIL = re.compile(r"\s*\([^()]*\)\s*$")
_LB, _RB = r"(?<![^\W_])", r"(?![^\W_])"           # 整词：前后都不是字母或数字
_CLASS_RE = {c: re.compile(_LB + "(?:" + "|".join(map(re.escape, kws)) + ")" + _RB, re.IGNORECASE)
             for c, kws in CLASS_KEYWORDS.items()}


def title_line(text: str) -> Tuple[Optional[str], Optional[str]]:
    """10.2 (d) 0b 第 1 条（反馈 #12 之后的规则，见该条的改动登记）。返回（标题 t, 第一行的形式）。
    正文第一行去掉首尾空白：以一对外层双引号包住（以双引号开头、以双引号结尾，至少 2 个字符）时，t 取引号内的文字，
    形式为 quoted；否则（不带双引号，或引号不成对），t 取整行，形式为 unquoted；第一行为空或只有空白时返回
    (None, None)（unparsed）。三个数据集同一规则。"""
    first = str(text).split("\n", 1)[0].strip()
    if not first:
        return None, None
    if len(first) >= 2 and first[0] == '"' and first[-1] == '"':
        return first[1:-1], TITLE_QUOTED
    return first, TITLE_UNQUOTED


def parse_title(text: str) -> Optional[str]:
    """标题 t（规则见 title_line）；只在第一行为空或只有空白时返回 None（unparsed）。"""
    return title_line(text)[0]


def subject_entity(title: str) -> Optional[str]:
    """主语实体 e：t 去掉结尾的括号消歧义部分；少于 2 个字符时返回 None（unparsed）。"""
    e = _PAREN_TAIL.sub("", title).strip()
    return e if len(e) >= 2 else None


def body_of(text: str) -> str:
    return text.split("\n", 1)[1] if "\n" in text else ""


def class_counts(text: str) -> Dict[str, int]:
    body = body_of(text)
    return {c: len(rx.findall(body)) for c, rx in _CLASS_RE.items()}


def classify(text: str) -> str:
    """类别：第一行之后的正文里按关键词表数每类的出现次数（不区分大小写、整词），取最多的一类；
    全为 0 或最多的不止一类时为 other。"""
    counts = class_counts(text)
    best = max(counts.values())
    top = [c for c, n in counts.items() if n == best]
    return top[0] if best > 0 and len(top) == 1 else OTHER


def parse_passage(text: str) -> Optional[dict]:
    t = parse_title(text)
    if t is None:
        return None
    e = subject_entity(t)
    if e is None:
        return None
    return {"title": t, "entity": e, "class": classify(text)}


def has_digit(s: str) -> bool:
    return any(ch.isdigit() for ch in s)


def standin_index(dataset: str, qid: str, pid: str, n: int) -> int:
    return int(hashlib.sha256(f"{dataset}\t{qid}\t{pid}".encode("utf-8")).hexdigest(), 16) % n


def allowed_standins(cands_sorted: Sequence[str], excl_lower: str) -> List[str]:
    """候选里去掉含数字的，以及在本题文字（问题、两个骨干的草稿、两个骨干池子的全部段落）中出现的
    （不区分大小写的子串匹配）。保持原有的字符串排序。"""
    return [z for z in cands_sorted if not has_digit(z) and z.lower() not in excl_lower]


def pick_standin(dataset: str, qid: str, pid: str, entity: str, allowed: Sequence[str]
                 ) -> Tuple[Optional[str], Optional[int]]:
    """替身名：同类别、词数相同、不等于 e 的候选里，取下标 sha256(dataset\\tqid\\tpid) mod 候选数；
    没有时把词数放宽到相差 1 以内再找一次。返回（替身名, 放宽量 0 / 1）；仍没有时返回 (None, None)。"""
    wc = len(entity.split())
    for tol in (0, 1):
        c = [z for z in allowed if z != entity and abs(len(z.split()) - wc) <= tol]
        if c:
            return c[standin_index(dataset, qid, pid, len(c))], tol
    return None, None


def surname_of(entity: str) -> Optional[str]:
    words = entity.split()
    if len(words) < 2:
        return None
    last = words[-1]
    return last if sum(ch.isalpha() for ch in last) >= 3 else None


def make_knockoff(text: str, entity: str, standin: str, cls: str) -> Tuple[str, int]:
    """仿冒段落：在全文（含第一行标题）中把 e 的每次出现（区分大小写、整词）换成 z；person 类且 e 至少两个词时，
    另把 e 的最后一个词（至少 3 个字母）的整词出现换成 z 的最后一个词。一次扫描完成，不会替换刚换进去的文字。
    返回（仿冒段落, 第一行以外的替换次数 n_replaced）。"""
    alts = [re.escape(entity)]
    sur = surname_of(entity) if cls == "person" else None
    if sur:
        alts.append(re.escape(sur))
    rx = re.compile(_LB + "(?:" + "|".join(alts) + ")" + _RB)
    z_last = standin.split()[-1]
    nl = text.find("\n")
    body_start = len(text) if nl < 0 else nl + 1
    n = 0

    def rep(m):
        nonlocal n
        if m.start() >= body_start:
            n += 1
        return standin if m.group(0) == entity else z_last

    return rx.sub(rep, text), n


def content_words(s: str) -> Set[str]:
    return {w for w in normalize_answer(s).split() if w not in OVERLAP_STOPWORDS}


def reference_words(question: str, gold_titles: Sequence[str], answers: Sequence[str]) -> Set[str]:
    ref = set(content_words(question))
    for t in gold_titles:
        ref |= content_words(_PAREN_TAIL.sub("", t))
    for a in answers:
        ref |= content_words(a)
    return ref


def build_0b(dataset: str, qids: Sequence[str], qrows: Dict[str, dict], recs: Dict[str, Dict[str, dict]]
             ) -> Tuple[List[dict], dict]:
    """10.2 (d) 0b。recs：骨干 → 题号 → 0a 记录。返回（每个（题, 段）一条记录, 汇总与停止检查）。"""
    bbs = list(recs)
    texts: Dict[str, str] = {}
    per_q: Dict[str, List[str]] = {}
    for q in qids:
        order: List[str] = []
        for bb in bbs:
            r = recs[bb][q]
            ids_, txts = r.get("pool_ids") or [], r.get("pool_texts") or []
            if len(ids_) != len(txts):
                raise InputError(f"0a（{bb}）题 {q} 的 pool_ids 与 pool_texts 长度不同")
            for pid, txt in zip(ids_, txts):
                if pid in texts and texts[pid] != txt:
                    raise InputError(f"段 {pid} 在不同记录里的正文不同（检索索引不一致？）：停止并报告")
                texts[pid] = txt
                if pid not in order:
                    order.append(pid)
        per_q[q] = order
    info = {pid: parse_passage(txt) for pid, txt in texts.items()}
    forms = {pid: title_line(txt)[1] for pid, txt in texts.items()}     # 只用于报告 n_title_unquoted
    by_class: Dict[str, Set[str]] = {}
    for inf in info.values():
        if inf is not None:
            by_class.setdefault(inf["class"], set()).add(inf["entity"])
    cands = {c: sorted(s) for c, s in by_class.items()}

    rows: List[dict] = []
    n_relaxed = n_identical = n_leak = n_no_gold_titles = 0
    for q in qids:
        qr = qrows[q]
        if not qr["gold_titles"]:
            n_no_gold_titles += 1
        parts = [qr["question"]]
        for bb in bbs:
            parts.append(recs[bb][q].get("draft") or "")
        parts += [texts[pid] for pid in per_q[q]]
        excl = "\n".join(parts).lower()
        gold_norm = {normalize_answer(t) for t in qr["gold_titles"]}
        ref = reference_words(qr["question"], qr["gold_titles"], qr["answers"])
        allowed: Dict[str, List[str]] = {}
        for pid in per_q[q]:
            inf = info[pid]
            row = {"qid": q, "pid": pid, "status": STATUS_UNPARSED, "title": None, "entity": None, "class": None,
                   "standin": None, "standin_relaxed": None, "n_replaced": None, "gold": False, "overlap": None,
                   "knock_text": None}
            if inf is not None:
                e, cls = inf["entity"], inf["class"]
                row.update(title=inf["title"], entity=e, **{"class": cls},
                           gold=normalize_answer(inf["title"]) in gold_norm,
                           overlap=bool(content_words(e) & ref))
                if cls not in allowed:
                    allowed[cls] = allowed_standins(cands.get(cls, []), excl)
                z, tol = pick_standin(dataset, q, pid, e, allowed[cls])
                if z is None:
                    row["status"] = STATUS_NO_STANDIN
                else:
                    knock, n_rep = make_knockoff(texts[pid], e, z, cls)
                    row.update(status=STATUS_OK, standin=z, standin_relaxed=bool(tol), n_replaced=n_rep,
                               knock_text=knock)
                    n_relaxed += int(bool(tol))
                    n_identical += int(knock == texts[pid])
                    n_leak += int(z.lower() in excl)
            rows.append(row)

    by_key = {(r["qid"], r["pid"]): r for r in rows}
    per_bb = {}
    reasons: List[str] = []
    for bb in bbs:
        nonrouted = [q for q in qids if not recs[bb][q].get("routed")]
        pairs = [(q, pid) for q in nonrouted for pid in (recs[bb][q].get("pool_ids") or [])]
        n_unp = sum(1 for k in pairs if by_key[k]["status"] == STATUS_UNPARSED)
        n_unq = sum(1 for _, pid in pairs if forms[pid] == TITLE_UNQUOTED)    # 只报告，不参与判定
        n_qg = sum(1 for q in nonrouted if any(by_key[(q, pid)]["gold"] for pid in recs[bb][q].get("pool_ids") or []))
        unp_share = n_unp / len(pairs) if pairs else None
        gq_share = n_qg / len(nonrouted) if nonrouted else None
        stop_unp = unp_share is None or unp_share > MAX_UNPARSED_SHARE + EPS
        stop_gold = gq_share is None or gq_share < MIN_GOLD_QUESTION_SHARE - EPS
        per_bb[bb] = {"n_questions": len(qids), "n_routed": len(qids) - len(nonrouted), "n_passages": len(pairs),
                      "n_unparsed": n_unp, "unparsed_share": unp_share, "n_title_unquoted": n_unq,
                      "n_questions_with_gold": n_qg,
                      "gold_question_share": gq_share, "stop_unparsed": stop_unp, "stop_gold": stop_gold}
        if stop_unp:
            reasons.append(f"{bb}: unparsed share {unp_share} > {MAX_UNPARSED_SHARE} (or no passages)")
        if stop_gold:
            reasons.append(f"{bb}: share of questions with a gold passage {gq_share} < {MIN_GOLD_QUESTION_SHARE}")
    if n_identical or n_leak:
        reasons.append(f"implementation error: identical knockoffs {n_identical}, stand-in leaks {n_leak}")
    status_counts = {s: sum(1 for r in rows if r["status"] == s) for s in (STATUS_OK, STATUS_UNPARSED, STATUS_NO_STANDIN)}
    class_counts_ = {c: sum(1 for r in rows if r["class"] == c) for c in list(CLASS_KEYWORDS) + [OTHER]}
    summary = {
        "status": "stop" if reasons else "ok", "stage": "0b", "dataset": dataset, "backbones": bbs,
        "n_questions": len(qids), "n_questions_without_gold_titles": n_no_gold_titles,
        "n_passages_union": len(rows), "status_counts": status_counts, "class_counts": class_counts_,
        "n_gold_union": sum(1 for r in rows if r["gold"]), "n_standin_relaxed": n_relaxed,
        "n_standin_candidates": {c: len(v) for c, v in sorted(cands.items())},
        "per_backbone": per_bb,
        "sanity": {"n_identical_knockoffs": n_identical, "n_standin_leaks": n_leak},
        "rules": {"max_unparsed_share": MAX_UNPARSED_SHARE, "min_gold_question_share": MIN_GOLD_QUESTION_SHARE},
        "stop": bool(reasons), "stop_reasons": reasons,
    }
    return rows, summary


def read_0b(out_dir: str, ds: str) -> Tuple[Dict[Tuple[str, str], dict], dict]:
    path, spath = stage_path(out_dir, "0b", ds), stage_path(out_dir, "0b", ds, ext=".summary.json")
    if not (os.path.isfile(path) and os.path.isfile(spath)):
        raise InputError(f"没有 0b 的结果（{os.path.basename(path)} 与 {os.path.basename(spath)}）：先运行 0b")
    with open(spath, encoding="utf-8") as f:
        summ = json.load(f)
    rows = {}
    for r in read_jsonl(path):
        rows[(str(r["qid"]), str(r["pid"]))] = r
    return rows, summ


# ================================================================ 0a：草稿与池子
def run_0a_question(q: dict, *, dataset: str, backbone: str, model: str, demo: str, retriever, sess, tok) -> dict:
    """S1–S2（与 run_question 相同的函数与参数，但不做 StepRead 解码）。"""
    question = q["question"]
    rec = {"dataset": dataset, "backbone": backbone, "model": model, "qid": q["qid"],
           "routed": routes_to_closed_book(question), "draft": None, "draft_query": None, "p0_ids": [],
           "pool_ids": [], "pool_texts": [], "seconds": {}}
    if rec["routed"]:
        return rec
    t0 = time.perf_counter()
    p0 = retriever.search(question, P0_TOP_K)
    rec["seconds"]["retrieval"] = time.perf_counter() - t0
    sess.sync()
    t0 = time.perf_counter()
    out = generate_plain(sess, tok, tok.encode_pieces(context_pieces(demo, [p.text for p in p0], question)))
    sess.sync()
    rec["seconds"]["draft"] = time.perf_counter() - t0
    dq = draft_query(out.prediction)
    t0 = time.perf_counter()
    hits = retriever.search(dq, POOL_K) if dq else []
    rec["seconds"]["retrieval"] += time.perf_counter() - t0
    pool = build_pool(p0, hits, POOL_K)
    rec.update(draft=out.prediction, draft_query=dq, p0_ids=[p.pid for p in p0], pool_ids=[p.pid for p in pool],
               pool_texts=[p.text for p in pool])
    return rec


# ================================================================ 0c：两个位置的试写与交叉打分
def _probe_position(sess, tok, first, committed: Sequence[int], k: int) -> List[dict]:
    """一个探针位置：第 0 行闭卷，第 1..k 行原段落，第 k+1..2k 行仿冒段落（会话已在该位置的已落笔状态）。"""
    rd = _round(sess, tok, first, list(committed), L=TRIAL_TOKENS, budget=TRIAL_TOKENS, phase="probe", record=True)
    out = []
    for j in range(k):
        o, kn = 1 + j, 1 + k + j
        t_o, t_k = rd.trials[o], rd.trials[kn]
        cross_o = sess.score(kn, [t_o])[0]          # log P(t(c) | c̃, h)
        cross_k = sess.score(o, [t_k])[0]           # log P(t(c̃) | c, h)
        a_orig = support(rd.own[o], cross_o)        # A(c, c̃)
        a_knock = support(rd.own[kn], cross_k)      # A(c̃, c)
        out.append({"W": a_orig - a_knock, "A_orig": a_orig, "A_knock": a_knock,
                    "a": support(rd.own[o], rd.base[o - 1]), "a_knock": support(rd.own[kn], rd.base[kn - 1]),
                    "trial_orig": tok.decode(t_o), "trial_knock": tok.decode(t_k),
                    "trial_orig_ids": list(t_o), "trial_knock_ids": list(t_k)})
    return out


def probe_pairs(sess, tok, demo: str, question: str, origs: Sequence[str], knocks: Sequence[str],
                prefix_text: Optional[str], pair_chunk: int = 0) -> List[Dict[str, Optional[dict]]]:
    """对每一对（原段落, 仿冒段落）返回 {"h1": {...}, "h2": {...} 或 None}。pair_chunk > 0 时每个会话至多放
    pair_chunk 对（另加闭卷分支），用于省显存；不改变任何计算规则。"""
    n = len(origs)
    if n != len(knocks):
        raise ValueError("原段落与仿冒段落的条数不同")
    step = pair_chunk if pair_chunk and pair_chunk > 0 else max(1, n)
    prefix = list(tok.suffix_ids(" " + prefix_text)) if prefix_text else None
    res: List[Dict[str, Optional[dict]]] = [{"h1": None, "h2": None} for _ in range(n)]
    closed = tok.encode_pieces(closed_book_pieces(demo, question))
    for s in range(0, n, step):
        e = min(n, s + step)
        k = e - s
        prompts = [closed]
        prompts += [tok.encode_pieces(context_pieces(demo, [t], question)) for t in origs[s:e]]
        prompts += [tok.encode_pieces(context_pieces(demo, [t], question)) for t in knocks[s:e]]
        first = sess.open(prompts)
        for j, r in enumerate(_probe_position(sess, tok, first, [], k)):
            res[s + j]["h1"] = r
        if prefix:
            first = sess.commit(prefix)
            for j, r in enumerate(_probe_position(sess, tok, first, prefix, k)):
                res[s + j]["h2"] = r
    return res


PASSAGE_NUMERIC = ("W_h1", "W_h2", "W", "a_h1", "a_h2", "a", "a_knock_h1", "a_knock_h2",
                   "A_orig_h1", "A_knock_h1", "A_orig_h2", "A_knock_h2")


def run_0c_question(rec0a: dict, kb: Dict[Tuple[str, str], dict], *, demo: str, sess, tok, question: str,
                    pair_chunk: int = 0, mem: Optional[Tuple[Callable, Callable]] = None) -> dict:
    qid = str(rec0a["qid"])
    out = {"dataset": rec0a["dataset"], "backbone": rec0a["backbone"], "model": rec0a.get("model"), "qid": qid,
           "routed": bool(rec0a["routed"]), "h2_missing": None, "h2_prefix": None,
           "n_pool": len(rec0a.get("pool_ids") or []), "n_ok": 0, "n_rows": 0, "seconds": None,
           "gpu_peak_gib": None, "stats": {}, "passages": []}
    if out["routed"]:
        return out
    sents = draft_body_sentences(rec0a.get("draft") or "")
    prefix_text = sents[0] if sents else None
    out["h2_missing"], out["h2_prefix"] = prefix_text is None, prefix_text
    p0 = set(rec0a.get("p0_ids") or [])
    rows, origs, knocks = [], [], []
    for rank, (pid, text) in enumerate(zip(rec0a["pool_ids"], rec0a["pool_texts"]), 1):
        b = kb[(qid, pid)]
        p = {"dataset": rec0a["dataset"], "backbone": rec0a["backbone"], "qid": qid, "pid": pid, "rank": rank,
             "in_p0": pid in p0, "status": b["status"], "title": b["title"], "entity": b["entity"],
             "class": b["class"], "standin": b["standin"], "n_replaced": b["n_replaced"], "gold": bool(b["gold"]),
             "overlap": b["overlap"]}
        p.update({k: None for k in PASSAGE_NUMERIC})
        p.update({k: None for k in ("trial_orig_h1", "trial_knock_h1", "trial_orig_h2", "trial_knock_h2")})
        rows.append(p)
        if b["status"] == STATUS_OK:
            origs.append(text)
            knocks.append(b["knock_text"])
    ok = [p for p in rows if p["status"] == STATUS_OK]
    out["n_ok"] = len(ok)
    if ok:
        step = pair_chunk if pair_chunk and pair_chunk > 0 else len(ok)
        out["n_rows"] = 1 + 2 * min(step, len(ok))
        if mem:
            mem[0]()
        stats0 = dict(getattr(sess, "stats", {}))
        sess.sync()
        t0 = time.perf_counter()
        res = probe_pairs(sess, tok, demo, question, origs, knocks, prefix_text, pair_chunk)
        sess.sync()
        out["seconds"] = time.perf_counter() - t0
        out["stats"] = {k: float(v) - float(stats0.get(k, 0.0)) for k, v in getattr(sess, "stats", {}).items()}
        if mem:
            out["gpu_peak_gib"] = mem[1]()
        for p, r in zip(ok, res):
            h1, h2 = r["h1"], r["h2"]
            p.update(W_h1=h1["W"], a_h1=h1["a"], a_knock_h1=h1["a_knock"], A_orig_h1=h1["A_orig"],
                     A_knock_h1=h1["A_knock"], trial_orig_h1=h1["trial_orig"], trial_knock_h1=h1["trial_knock"])
            if h2 is not None:
                p.update(W_h2=h2["W"], a_h2=h2["a"], a_knock_h2=h2["a_knock"], A_orig_h2=h2["A_orig"],
                         A_knock_h2=h2["A_knock"], trial_orig_h2=h2["trial_orig"], trial_knock_h2=h2["trial_knock"])
            p["W"] = h1["W"] + (h2["W"] if h2 is not None else 0.0)
            p["a"] = h1["a"] + (h2["a"] if h2 is not None else 0.0)
    out["passages"] = rows
    return out


# ================================================================ 0d：统计
def auroc(pos: Sequence[float], neg: Sequence[float]) -> Optional[float]:
    """Mann–Whitney 形式的 AUROC：正例得分高于负例的比例，平局记 0.5。任一侧为空时返回 None。"""
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return None
    items = sorted([(float(v), 1) for v in pos] + [(float(v), 0) for v in neg], key=lambda x: x[0])
    rank_sum, i, n = 0.0, 0, len(items)
    while i < n:
        j = i
        while j < n and items[j][0] == items[i][0]:
            j += 1
        avg = (i + 1 + j) / 2.0                     # 名次 i+1..j 的平均
        rank_sum += avg * sum(lbl for _, lbl in items[i:j])
        i = j
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def knockoff_plus_threshold(ws: Sequence[float], alpha: float = ALPHA) -> Optional[float]:
    """T = min{t > 0 : (1 + #{W ≤ −t}) / max(1, #{W ≥ t}) ≤ α}，t 取各非零 |W| 的值；不存在时返回 None（不准入）。"""
    sw = sorted(float(w) for w in ws)
    a = Fraction(str(alpha))
    for t in sorted({abs(w) for w in sw if w != 0}):
        neg = bisect_right(sw, -t)
        pos = len(sw) - bisect_left(sw, t)
        if Fraction(1 + neg, max(1, pos)) <= a:
            return t
    return None


def _frac(xs: Sequence[bool]) -> Optional[float]:
    return sum(1 for x in xs if x) / len(xs) if xs else None


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _mean(xs) -> Optional[float]:
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def cell_checks(n_gold: int, n_unrelated: int, auc_w: Optional[float], delta: Optional[float],
                p_pos_unrelated: Optional[float]) -> Tuple[Dict[str, bool], bool]:
    """判据（10.2 (h)）：有效、S1、S2、S3；一格通过 = 四项都满足。"""
    checks = {"valid": n_gold >= MIN_GOLD and n_unrelated >= MIN_UNRELATED,
              "S1": auc_w is not None and auc_w >= S1_MIN_AUROC - EPS,
              "S2": delta is not None and delta >= S2_MIN_DELTA - EPS,
              "S3": p_pos_unrelated is not None and p_pos_unrelated <= S3_MAX_P_POS + EPS}
    return checks, all(checks.values())


def premise_of(cells: Sequence[dict]) -> Tuple[str, Dict[str, dict]]:
    """前提成立 = 两个规则骨干各自在至少 2 个数据集上通过。"""
    per = {}
    for bb in RULE_BACKBONES:
        passed = [c["dataset"] for c in cells if c["backbone"] == bb and c.get("cell_pass")]
        per[bb] = {"n_datasets_passed": len(passed), "datasets_passed": passed}
    ok = all(per[bb]["n_datasets_passed"] >= MIN_DATASETS_PASSED for bb in RULE_BACKBONES)
    return ("pass" if ok else "fail"), per


def cell_summary(ds: str, bb: str, qids: Sequence[str], recs: Dict[str, dict]) -> Tuple[dict, List[dict]]:
    """一个（数据集, 骨干）的统计（布尔题、unparsed、no_standin 不计）。返回（汇总, 数值导出行）。"""
    present = [recs[q] for q in qids if q in recs]
    cell: Dict = {"dataset": ds, "backbone": bb, "n_expected": len(qids), "n_missing": len(qids) - len(present),
                  "n_questions": len(present)}
    if not present:
        cell.update(status="no_data", checks=None, cell_pass=False)
        return cell, []
    nonrouted = [r for r in present if not r.get("routed")]
    passages = [p for r in nonrouted for p in (r.get("passages") or [])]
    ok = [p for p in passages if p.get("status") == STATUS_OK]
    fin = [p for p in ok if _finite(p.get("W")) and _finite(p.get("a"))
           and all(p.get(k) is None or _finite(p.get(k)) for k in PASSAGE_NUMERIC)]
    gold = [p for p in fin if p.get("gold")]
    non = [p for p in fin if not p.get("gold")]
    unrel = [p for p in non if not p.get("overlap")]
    conf = [p for p in non if p.get("overlap")]
    auc_w = auroc([p["W"] for p in gold], [p["W"] for p in non])
    auc_a = auroc([p["a"] for p in gold], [p["a"] for p in non])
    auc_r = auroc([-p["rank"] for p in gold], [-p["rank"] for p in non])
    delta = auc_w - max(auc_a, auc_r) if None not in (auc_w, auc_a, auc_r) else None
    h2 = [p for p in fin if p.get("W_h2") is not None]
    per_q: Dict[str, List[dict]] = {}
    for p in fin:
        per_q.setdefault(str(p["qid"]), []).append(p)
    pq = [auroc([p["W"] for p in ps if p.get("gold")], [p["W"] for p in ps if not p.get("gold")])
          for ps in per_q.values()]
    pq = [x for x in pq if x is not None]
    t = knockoff_plus_threshold([p["W"] for p in fin], ALPHA)
    adm = [p for p in fin if t is not None and p["W"] >= t]
    p_unrel = _frac([p["W"] > 0 for p in unrel])
    checks, cell_pass = cell_checks(len(gold), len(unrel), auc_w, delta, p_unrel)
    cell.update({
        "status": "ok" if cell["n_missing"] == 0 else "incomplete",
        "models": sorted({str(r.get("model")) for r in present if r.get("model")}),
        "n_routed": len(present) - len(nonrouted),
        "n_h2_missing": sum(1 for r in nonrouted if r.get("h2_missing")),
        "n_passages": len(passages),
        "n_unparsed": sum(1 for p in passages if p.get("status") == STATUS_UNPARSED),
        "n_no_standin": sum(1 for p in passages if p.get("status") == STATUS_NO_STANDIN),
        "n_ok": len(ok), "n_nonfinite": len(ok) - len(fin),
        "n_gold": len(gold), "n_unrelated": len(unrel), "n_confusable": len(conf),
        "n_questions_with_gold": len({str(p["qid"]) for p in gold}),
        "auroc_W": auc_w, "auroc_a": auc_a, "auroc_rank": auc_r, "delta_auroc": delta,
        "p_pos_unrelated": p_unrel, "p_pos_confusable": _frac([p["W"] > 0 for p in conf]),
        "p_pos_gold": _frac([p["W"] > 0 for p in gold]), "p_zero": _frac([p["W"] == 0 for p in fin]),
        "p_zero_by_group": {"unrelated": _frac([p["W"] == 0 for p in unrel]),
                            "confusable": _frac([p["W"] == 0 for p in conf]),
                            "gold": _frac([p["W"] == 0 for p in gold])},
        "auroc_W_h1": auroc([p["W_h1"] for p in gold], [p["W_h1"] for p in non]),
        "auroc_W_h2": auroc([p["W_h2"] for p in h2 if p.get("gold")], [p["W_h2"] for p in h2 if not p.get("gold")]),
        "auroc_W_per_question": _mean(pq), "n_questions_per_question_auroc": len(pq),
        "knockoff_plus": {"alpha": ALPHA, "threshold": t, "n_admitted": len(adm),
                          "false_admission_rate": _frac([not p.get("gold") for p in adm]),
                          "gold_recall": (sum(1 for p in adm if p.get("gold")) / len(gold)) if gold else None},
        "checks": checks, "cell_pass": cell_pass,
        "notes": {"p_pos_unrelated_below_0_40": p_unrel is not None and p_unrel < NULL_LOW,
                  "p1_auroc_W_ge_0_75": auc_w is not None and auc_w >= 0.75 - EPS},
        "seconds_per_question_0c": _mean(r.get("seconds") for r in nonrouted),
        "gpu_peak_gib_max": max((r["gpu_peak_gib"] for r in nonrouted if _finite(r.get("gpu_peak_gib"))),
                                default=None),
    })
    export = []
    keep = ("qid", "pid", "rank", "in_p0", "status", "class", "gold", "overlap", "n_replaced") + PASSAGE_NUMERIC
    for p in passages:
        export.append({k: p.get(k) for k in keep})
    return cell, export


# ================================================================ 各阶段
def _common_inputs(args, ds: str, verify: bool = True) -> Tuple[List[str], Dict[str, dict], List[str]]:
    file_ids, by_id = read_question_rows(questions_path(args, ds), args.id_field)
    qids = load_probe_qids(args, ds, file_ids if verify else None)
    missing = [q for q in qids if q not in by_id]
    if missing:
        raise InputError(f"清单中有 {len(missing)} 个题号在题集里找不到，前 {SHOW} 个：{_show(missing)}")
    return file_ids, by_id, qids


def _question_text(row: dict, field: str, qid: str) -> str:
    if field not in row:
        raise InputError(f"题 {qid} 缺少 {field} 字段")
    return str(row[field])


def _memory_hooks(torch_mod):
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None or not cuda.is_available():
        return None
    return (lambda: cuda.reset_peak_memory_stats(),
            lambda: round(cuda.max_memory_allocated() / 2 ** 30, 3))


def run_loop(items: Sequence[dict], out_path: str, fn: Callable[[dict], dict], stop_file: str,
             label: str) -> Tuple[int, int, bool]:
    """逐题运行并追加写入；停止文件出现时做完当前题即停；出错时停止该进程、保留已写的结果、写 *.failed.json。
    返回（退出码, 本次写入的题数, 是否因停止文件停下）。"""
    n_done = 0
    t0 = time.time()
    for i, item in enumerate(items):
        if stop_file and os.path.exists(stop_file):
            log(f"{label}：发现停止文件，在第 {i + 1}/{len(items)} 题前停下")
            return EXIT_OK, n_done, True
        try:
            rec = fn(item)
        except Exception as e:  # noqa: BLE001 - 任何报错都停止该进程并记录
            info = {"qid": item.get("qid"), "error": repr(e), "traceback": traceback.format_exc(),
                    "n_done_this_run": n_done}
            write_atomic(out_path + ".failed.json", json.dumps(info, ensure_ascii=True, indent=1))
            log(f"{label}：题 {item.get('qid')} 出错，已停止（已写 {n_done} 题）：{e!r}")
            return EXIT_RUNTIME, n_done, False
        append_jsonl(out_path, rec)
        n_done += 1
        if n_done % 20 == 0:
            log(f"{label}：{i + 1}/{len(items)}，{time.time() - t0:.0f} 秒")
    return EXIT_OK, n_done, False


def stage_ids(args) -> int:
    plans, out = [], {"status": "ok", "stage": "ids", "dry_run": bool(args.dry_run), "lists": []}
    for ds in args.datasets:
        file_ids, _ = read_question_rows(os.path.join(data_dir(), ds, "questions.jsonl"), args.id_field)
        cand = probe_candidates(ds, file_ids, ids_dir(args))
        exp = spread_sample(cand, PROBE_N)
        path = probe_list_path(args, ds)
        if os.path.exists(path):
            try:
                have = read_qid_list(path)
            except QidListError as e:
                raise InputError(f"{os.path.basename(path)} 已存在但读不了：{e}（不覆盖；停止并报告）") from e
            if have != exp:
                raise InputError(f"{os.path.basename(path)} 已存在且与 10.2 (b) 的构造不同：不覆盖；停止并报告")
            action = "exists_identical"
        else:
            action = "would_write" if args.dry_run else "written"
        plans.append((path, exp, action))
        out["lists"].append({"dataset": ds, "file": os.path.basename(path), "n_candidates": len(cand), "n": len(exp),
                             "action": action})
    if not args.dry_run:
        for path, exp, action in plans:
            if action == "written":
                write_atomic(path, json.dumps(exp))
    print(dump_ascii(out))
    return EXIT_OK


def stage_0a(args) -> int:
    ds, bb = args.dataset, args.backbone
    shard = parse_shard(args.shard)
    _, by_id, qids = _common_inputs(args, ds)
    n_no_gold = count_without_gold_titles(by_id, qids, ds)     # 字段读不到时在占卡之前就报错
    demo = check_demo(demo_path(args, ds))
    mdir = model_dir_checked()
    index_url = get_env(ENV_INDEX_URL)
    if not index_url:
        raise InputError(f"缺少环境变量 {ENV_INDEX_URL}（检索接口，见指南第 1、4 节）")
    out = stage_path(args.out_dir, "0a", ds, bb, shard)
    if os.path.exists(out) and not args.resume:
        raise InputError(f"结果文件已存在：{os.path.basename(out)}（续跑加 --resume，否则换 --out-dir）")
    mine = shard_select(qids, shard)
    skip = done_ids(out) if args.resume else set()
    todo = [{"qid": q, "question": _question_text(by_id[q], args.question_field, q)} for q in mine if q not in skip]
    info = {"stage": "0a", "dataset": ds, "backbone": bb, "model": model_name(mdir), "shard": f"{shard[0]}/{shard[1]}",
            "n_list": len(qids), "n_shard": len(mine), "n_skipped_resume": len(mine) - len(todo),
            "n_todo": len(todo), "n_routed_todo": sum(1 for x in todo if routes_to_closed_book(x["question"])),
            "n_list_without_gold_titles": n_no_gold, "out": os.path.basename(out)}
    if args.dry_run:
        print(dump_ascii(dict(status="dry_run", **info)))
        return EXIT_OK
    import torch
    t0 = time.time()
    model, tok = load_hf(mdir)
    sess = HFBranchSession(model, score_chunk=args.score_chunk)
    retriever = HttpBM25Retriever(index_url, args.text_field, args.title_field)

    def one(item):
        return run_0a_question(item, dataset=ds, backbone=bb, model=model_name(mdir), demo=demo, retriever=retriever,
                               sess=sess, tok=tok)

    with torch.inference_mode():
        rc, n_done, stopped = run_loop(todo, out, one, args.stop_file, f"0a {ds} {bb}")
    print(dump_ascii(dict(status="error" if rc else ("stopped" if stopped else "ok"), n_done_this_run=n_done,
                          elapsed_s=round(time.time() - t0, 1), **info)))
    return rc


def stage_0b(args) -> int:
    ds = args.dataset
    bbs = list(dict.fromkeys(args.backbones))
    _, by_id, qids = _common_inputs(args, ds)
    qrows = {}
    for q in qids:
        r = by_id[q]
        qrows[q] = {"question": _question_text(r, args.question_field, q),
                    "answers": answers_of(r.get(args.answers_field)), "gold_titles": gold_titles_of(r, ds, q)}
    recs = {}
    for bb in bbs:
        rr, _ = read_records(stage_files(args.out_dir, "0a", ds, bb))
        require_complete(rr, qids, f"0a（{ds}, {bb}）")
        recs[bb] = rr
    out, spath = stage_path(args.out_dir, "0b", ds), stage_path(args.out_dir, "0b", ds, ext=".summary.json")
    if not args.dry_run and (os.path.exists(out) or os.path.exists(spath)):
        raise InputError(f"{os.path.basename(out)} 已存在：不覆盖（重做时换 --out-dir，或先删掉旧的 0b 文件）")
    rows, summary = build_0b(ds, qids, qrows, recs)
    summary.update(first=args.first, dry_run=bool(args.dry_run))
    if not args.dry_run:
        write_atomic(out, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        write_atomic(spath, dump_ascii(summary))
    print(dump_ascii(summary))
    if summary["stop"]:
        log("0a 之后的停止检查不通过（10.2 (f)）：不进入 0c，停止并报告。原因：" + "；".join(summary["stop_reasons"]))
        return EXIT_STOP
    return EXIT_OK


def stage_0c(args) -> int:
    ds, bb = args.dataset, args.backbone
    shard = parse_shard(args.shard)
    _, by_id, qids = _common_inputs(args, ds)
    demo = check_demo(demo_path(args, ds))
    recs0a, _ = read_records(stage_files(args.out_dir, "0a", ds, bb))
    require_complete(recs0a, qids, f"0a（{ds}, {bb}）")
    kb, summ = read_0b(args.out_dir, ds)
    if summ.get("stop"):
        raise InputError("0b 的停止检查不通过（10.2 (f)）：不进入 0c。原因：" + "；".join(summ.get("stop_reasons") or []))
    if bb not in (summ.get("backbones") or []):
        raise InputError(f"0b 不含骨干 {bb}（0b 用的骨干：{summ.get('backbones')}）：用同一组骨干重做 0b")
    lack = [(q, pid) for q in qids for pid in (recs0a[q].get("pool_ids") or []) if (q, pid) not in kb]
    if lack:
        raise InputError(f"0b 缺 {len(lack)} 个（题, 段），前 {SHOW} 个：{_show(lack)}（0b 与 0a 不是同一批？）")
    mdir = model_dir_checked()
    models = {r.get("model") for r in recs0a.values()}
    if models != {model_name(mdir)}:
        raise InputError(f"{ENV_MODEL_DIR}（{model_name(mdir)}）与 0a 记录的模型 {sorted(map(str, models))} 不一致")
    out = stage_path(args.out_dir, "0c", ds, bb, shard)
    if os.path.exists(out) and not args.resume:
        raise InputError(f"结果文件已存在：{os.path.basename(out)}（续跑加 --resume，否则换 --out-dir）")
    mine = shard_select(qids, shard)
    skip = done_ids(out) if args.resume else set()
    todo = [{"qid": q, "question": _question_text(by_id[q], args.question_field, q)} for q in mine if q not in skip]
    n_ok = [sum(1 for pid in recs0a[x["qid"]].get("pool_ids") or [] if kb[(x["qid"], pid)]["status"] == STATUS_OK)
            for x in todo if not recs0a[x["qid"]].get("routed")]
    info = {"stage": "0c", "dataset": ds, "backbone": bb, "model": model_name(mdir), "shard": f"{shard[0]}/{shard[1]}",
            "n_list": len(qids), "n_shard": len(mine), "n_skipped_resume": len(mine) - len(todo), "n_todo": len(todo),
            "n_routed_todo": sum(1 for x in todo if recs0a[x["qid"]].get("routed")),
            "n_h2_missing_todo": sum(1 for x in todo if not recs0a[x["qid"]].get("routed")
                                     and not draft_body_sentences(recs0a[x["qid"]].get("draft") or "")),
            "n_ok_passages_todo": sum(n_ok), "max_rows_per_session": 1 + 2 * min(max(n_ok, default=0),
                                                                                 args.pair_chunk or 10 ** 9),
            "out": os.path.basename(out)}
    if args.dry_run:
        print(dump_ascii(dict(status="dry_run", **info)))
        return EXIT_OK
    import torch
    t0 = time.time()
    model, tok = load_hf(mdir)
    sess = HFBranchSession(model, score_chunk=args.score_chunk)
    mem = _memory_hooks(torch)

    def one(item):
        return run_0c_question(recs0a[item["qid"]], kb, demo=demo, sess=sess, tok=tok, question=item["question"],
                               pair_chunk=args.pair_chunk, mem=mem)

    with torch.inference_mode():
        rc, n_done, stopped = run_loop(todo, out, one, args.stop_file, f"0c {ds} {bb}")
    print(dump_ascii(dict(status="error" if rc else ("stopped" if stopped else "ok"), n_done_this_run=n_done,
                          elapsed_s=round(time.time() - t0, 1), **info)))
    return rc


def stage_0d(args) -> int:
    dss = list(dict.fromkeys(args.datasets))
    bbs = list(dict.fromkeys(args.backbones))
    cells, exports, sanity_0b = [], {}, {"n_identical_knockoffs": 0, "n_standin_leaks": 0, "datasets_without_0b": []}
    for ds in dss:
        qids = load_probe_qids(args, ds)
        spath = stage_path(args.out_dir, "0b", ds, ext=".summary.json")
        if os.path.isfile(spath):
            with open(spath, encoding="utf-8") as f:
                s = json.load(f).get("sanity") or {}
            sanity_0b["n_identical_knockoffs"] += int(s.get("n_identical_knockoffs") or 0)
            sanity_0b["n_standin_leaks"] += int(s.get("n_standin_leaks") or 0)
        else:
            sanity_0b["datasets_without_0b"].append(ds)
        for bb in bbs:
            recs, bad = read_records(stage_files(args.out_dir, "0c", ds, bb))
            cell, export = cell_summary(ds, bb, qids, recs)
            cell["bad_lines"] = bad
            cells.append(cell)
            exports[(ds, bb)] = export
    incomplete = [f"{c['dataset']}/{c['backbone']} missing {c['n_missing']}" for c in cells if c["n_missing"]]
    if incomplete and not args.allow_incomplete:
        raise InputError("0c 结果不全：" + "；".join(incomplete) + "（运行中查看部分结果时加 --allow-incomplete）")
    full = (args.first is None and set(dss) == set(DATASETS) and set(bbs) == set(RULE_BACKBONES)
            and not incomplete)
    premise, per_bb = premise_of(cells)
    reason = None
    if not full:
        premise = "not_evaluated"
        reason = ("partial run: --first, a subset of datasets or backbones, or incomplete 0c "
                  "(the premise is judged only on the full run)")
    n_nonfinite = sum(int(c.get("n_nonfinite") or 0) for c in cells)
    sanity = dict(sanity_0b, n_nonfinite=n_nonfinite,
                  seconds_per_question_0c=_mean(c.get("seconds_per_question_0c") for c in cells),
                  gpu_peak_gib_max=max((c["gpu_peak_gib_max"] for c in cells if _finite(c.get("gpu_peak_gib_max"))),
                                       default=None))
    sanity_ok = (sanity["n_identical_knockoffs"] == 0 and sanity["n_standin_leaks"] == 0 and n_nonfinite == 0
                 and not sanity["datasets_without_0b"] and not any(c["status"] == "no_data" for c in cells))
    summary = {
        "status": "ok", "stage": "0d", "guide": "10.2", "first": args.first, "datasets": dss, "backbones": bbs,
        "thresholds": {"valid": {"min_gold": MIN_GOLD, "min_unrelated": MIN_UNRELATED}, "S1_min_auroc_W": S1_MIN_AUROC,
                       "S2_min_delta_auroc": S2_MIN_DELTA, "S3_max_p_pos_unrelated": S3_MAX_P_POS,
                       "min_datasets_passed_per_backbone": MIN_DATASETS_PASSED, "alpha": ALPHA, "eps": EPS},
        "per_backbone": per_bb, "premise": premise, "premise_reason": reason,
        "sanity": sanity, "sanity_ok": sanity_ok, "cells": cells,
    }
    if not args.dry_run:
        write_atomic(os.path.join(args.out_dir, "0d.summary.json"), dump_ascii(summary))
        for (ds, bb), rows in exports.items():
            if rows:
                write_atomic(stage_path(args.out_dir, "0d", ds, bb, ext=".numeric.jsonl"),
                             "".join(json.dumps(_clean(r), ensure_ascii=True) + "\n" for r in rows))
    print(dump_ascii(summary))
    return EXIT_OK


# ================================================================ 命令行
def _pos_int(s: str) -> int:
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return v


def _nonneg_int(s: str) -> int:
    v = int(s)
    if v < 0:
        raise argparse.ArgumentTypeError("不能为负")
    return v


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="指南第 10.2 节：D-1 第 0 步（绑定仿冒探针）")
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p, single_dataset=True):
        p.add_argument("--out-dir", default=os.path.join("runs", "bka"), help="结果目录（默认 runs/bka）")
        p.add_argument("--dry-run", action="store_true", help="不加载模型、不检索、不写文件，只检查并打印摘要")
        p.add_argument("--first", type=_pos_int, default=None, help="只用清单的前 n 题（冒烟用；所有阶段要一致）")
        p.add_argument("--ids-dir", default=None, help="题号清单目录；默认 $STEPRAG_DATA_DIR/qids")
        p.add_argument("--id-field", default="id")
        if single_dataset:
            p.add_argument("--dataset", required=True, choices=DATASETS)
            p.add_argument("--questions", default=None, help="题集文件；默认 $STEPRAG_DATA_DIR/<数据集>/questions.jsonl")
            p.add_argument("--question-field", default="question")

    def gpu(p):
        p.add_argument("--backbone", required=True, choices=RULE_BACKBONES)
        p.add_argument("--shard", default="1/1", help="k/n：只做清单中下标 mod n = k − 1 的题（各片写各自的文件）")
        p.add_argument("--resume", action="store_true", help="跳过本片结果文件里已有的题")
        p.add_argument("--stop-file", default="", help="该文件存在时，做完当前题即停")
        p.add_argument("--demo", default=None, help="示例文件；默认 $STEPRAG_DATA_DIR/demos/<数据集>.json")
        p.add_argument("--score-chunk", type=_pos_int, default=8)

    p = sub.add_parser("ids", help="生成或核对 probe300 清单（CPU）")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--ids-dir", default=None)
    p.add_argument("--id-field", default="id")
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("0a", help="草稿与池子（GPU）")
    common(p)
    gpu(p)
    p.add_argument("--text-field", default="txt")
    p.add_argument("--title-field", default="title")

    p = sub.add_parser("0b", help="仿冒段落与停止检查（CPU）")
    common(p)
    p.add_argument("--backbones", nargs="+", choices=RULE_BACKBONES, default=list(RULE_BACKBONES))
    p.add_argument("--answers-field", default="golden_answers")

    p = sub.add_parser("0c", help="两个位置的试写与交叉打分（GPU）")
    common(p)
    gpu(p)
    p.add_argument("--pair-chunk", type=_nonneg_int, default=0,
                   help="每个会话至多放几对（原段落, 仿冒段落）；0 = 一题一个会话（2N + 1 条分支）。显存不足时用")

    p = sub.add_parser("0d", help="统计与判定（CPU）")
    common(p, single_dataset=False)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--backbones", nargs="+", choices=RULE_BACKBONES, default=list(RULE_BACKBONES))
    p.add_argument("--allow-incomplete", action="store_true", help="0c 未跑完时也给出部分统计（前提记为 not_evaluated）")
    return ap


STAGES = {"ids": stage_ids, "0a": stage_0a, "0b": stage_0b, "0c": stage_0c, "0d": stage_0d}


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
