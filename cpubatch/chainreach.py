# -*- coding: utf-8 -*-
"""T0-①′：已知金标桥值时的链级可达率（指南第 16.4 节，运行前写死，不得事后修改）。只用标准库。

只用 train 侧的题（2Wiki 官方 train 的 evidences 三元组；MuSiQue 的 question_decomposition）。HotpotQA 没有分解字段，不参加。
一道题的各跳：
  2Wiki    每个三元组（主语, 关系, 值）是一跳；主语等于另一个三元组的值时是桥跳，该值就是金标桥值。
           金标页 = 支撑标题中与主语相同的一个（先比规范化标题，再比去掉结尾括号的标题；只剩一跳与一个标题没有配上时
           直接配对；仍配不上的题不合格，只计数）。
  MuSiQue  每个子问题是一跳；子问题里有 #k（引用第 k 步的答案）时是桥跳，被引用的答案就是金标桥值。
           金标页 = 该步 support_paragraph 的标题。
桥跳的检索（主口径）：先用桥值查标题（规范化后相同）。查到就只看查到的页；一个都查不到才用 BM25 查“主语加关系词”，
看前 3 段。金标页在其中，这一跳可达。
链级可达 = 该题的全部桥跳都可达。只有至少一个桥跳的题参加（2Wiki 的 comparison 题没有桥值，不参加）。
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set

from k1probe.chains import entity_of
from n2probe.cover import title_norm
from steprag.text import normalize_answer

# ================================================================ 预先登记的数值（指南第 16.4 节，不得事后修改）
DATASETS = ("2wikimultihopqa", "musique")
SALT = "W1-1222-02-t01p"     # 题的抽取：合格题按 hkey(SALT, 数据集, 题号) 升序取前 N_PER_DATASET
N_PER_DATASET = 1000
TOP_K = 3
REACH_MIN = 0.60             # 2Wiki 与 MuSiQue 合并的链级可达率 ≥ 0.60
EPS = 1e-9
_REF = re.compile(r"#(\d+)")


def _entity_norm(title: str) -> str:
    e = entity_of(title)
    return normalize_answer(e) if e else ""


def _hop(values: Sequence[str], query: str, gold: str, bridge: bool) -> dict:
    return {"values": list(values), "query": " ".join(query.split()), "gold": normalize_answer(gold),
            "gold_entity": _entity_norm(gold), "bridge": bridge}


def hops_2wiki(evidences, titles: Sequence[str]) -> Optional[List[dict]]:
    """2Wiki 一题的各跳；三元组读不到、或有一跳配不上金标页时返回 None。"""
    if not isinstance(evidences, list) or not evidences:
        return None
    tri = []
    for e in evidences:
        if not isinstance(e, (list, tuple)) or len(e) != 3 or not all(isinstance(x, str) and x.strip() for x in e):
            return None
        tri.append(tuple(e))
    titles = list(dict.fromkeys(titles))
    page: Dict[int, str] = {}
    for same in (normalize_answer, _entity_norm):
        for i, (s, _, _) in enumerate(tri):
            if i not in page:
                hit = [t for t in titles if same(t) and same(t) == normalize_answer(s)]
                if len({normalize_answer(t) for t in hit}) == 1:       # 去括号后有几页同名时不猜
                    page[i] = hit[0]
    subjects = {normalize_answer(tri[i][0]) for i in range(len(tri)) if i not in page}
    left = [t for t in titles if t not in page.values()]
    if len(subjects) == 1 and len(left) == 1:
        page.update({i: left[0] for i in range(len(tri)) if i not in page})
    if len(page) != len(tri):
        return None
    vals = [normalize_answer(o) for _, _, o in tri]
    return [_hop([s], f"{s} {r}", page[i],
                 any(j != i and v and v == normalize_answer(s) for j, v in enumerate(vals)))
            for i, (s, r, _) in enumerate(tri)]


def resolve_refs(steps: Sequence[dict], i: int) -> Optional[tuple]:
    """第 i 步（从 0 起）的（把 #k 换成答案后的子问题, 被引用的答案）；引用了自己、后面的步或不存在的步时返回 None。"""
    q = str(steps[i]["question"])
    refs = [int(x) - 1 for x in _REF.findall(q)]
    if any(not 0 <= k < i for k in refs):
        return None
    text = _REF.sub(lambda m: str(steps[int(m.group(1)) - 1]["answer"]), q)
    return " ".join(text.replace(">>", " ").split()), [str(steps[k]["answer"]) for k in dict.fromkeys(refs)]


def valid_steps(steps) -> bool:
    """MuSiQue 的分解字段齐全：每步有 question、answer 与 support_paragraph.title。"""
    return (isinstance(steps, list) and bool(steps)
            and all(isinstance(s, dict) and isinstance(s.get("question"), str) and "answer" in s
                    and isinstance(s.get("support_paragraph"), dict)
                    and isinstance(s["support_paragraph"].get("title"), str) for s in steps))


def hops_musique(steps) -> Optional[List[dict]]:
    if not valid_steps(steps):
        return None
    out = []
    for i, st in enumerate(steps):
        r = resolve_refs(steps, i)
        if r is None:
            return None
        text, values = r
        raw = str(st["question"])
        entry = [raw.split(">>", 1)[0].strip()] if ">>" in raw and not values else []
        out.append(_hop(values or entry, text, st["support_paragraph"]["title"], bool(values)))
    return out


def eligible(hops: Optional[List[dict]]) -> bool:
    return bool(hops) and any(h["bridge"] for h in hops)


# ================================================================ 检索与逐题结果
def run_hop(hop: dict, pages: Set[str], hits: Sequence) -> dict:
    """hits：BM25 查 hop["query"] 的前 3 段（steprag.retrieval.Passage）。只输出标记。"""
    found = list(dict.fromkeys(v for v in (normalize_answer(x) for x in hop["values"]) if v in pages))[:TOP_K]
    bm25 = [title_norm(p.text) for p in hits][:TOP_K]
    gold = hop["gold"]
    vals = {normalize_answer(x) for x in hop["values"]}
    return {"bridge": hop["bridge"], "title_found": bool(found),
            "reach": gold in found if found else gold in bm25,
            "reach_fill": gold in (found + bm25)[:TOP_K], "reach_bm25": gold in bm25,
            "value_is_title": gold in vals, "value_is_entity": gold in vals or hop["gold_entity"] in vals,
            "gold_in_corpus": gold in pages}


def question_row(qid: str, qtype: str, hops: Sequence[dict]) -> dict:
    b = [h for h in hops if h["bridge"]]
    return {"qid": qid, "qtype": qtype, "n_hops": len(hops), "n_bridge": len(b), "hops": list(hops),
            "chain": all(h["reach"] for h in b), "chain_fill": all(h["reach_fill"] for h in b),
            "chain_bm25": all(h["reach_bm25"] for h in b), "chain_all_hops": all(h["reach"] for h in hops)}


# ================================================================ 汇总
CHAIN_KEYS = ("chain", "chain_fill", "chain_bm25", "chain_all_hops")


def summarize(rows: Sequence[dict]) -> dict:
    b = [h for r in rows for h in r["hops"] if h["bridge"]]
    n, nb = len(rows), len(b)
    out = {"n_questions": n, "n_bridge_hops": nb, **{f"n_{k}": sum(1 for r in rows if r[k]) for k in CHAIN_KEYS},
           "n_hop_reach": sum(1 for h in b if h["reach"]), "n_hop_title_found": sum(1 for h in b if h["title_found"]),
           "n_hop_title_found_but_other_page": sum(1 for h in b if h["title_found"] and not h["reach"]),
           "n_hop_value_not_title": sum(1 for h in b if not h["value_is_title"]),
           "n_hop_value_not_entity": sum(1 for h in b if not h["value_is_entity"]),
           "n_gold_page_not_in_corpus": sum(1 for r in rows for h in r["hops"] if not h["gold_in_corpus"]),
           "n_hops": sum(len(r["hops"]) for r in rows)}
    out["rates"] = {**{k: out[f"n_{k}"] / n if n else None for k in CHAIN_KEYS},
                    "hop_reach": out["n_hop_reach"] / nb if nb else None,
                    "value_not_title": out["n_hop_value_not_title"] / nb if nb else None,
                    "value_not_entity": out["n_hop_value_not_entity"] / nb if nb else None}
    return out


def by_type(rows: Sequence[dict]) -> Dict[str, dict]:
    return {t: {"n_questions": len(x), "n_chain": sum(1 for r in x if r["chain"])}
            for t in sorted({r["qtype"] for r in rows}) for x in [[r for r in rows if r["qtype"] == t]]}


def verdict(rate: float) -> str:
    return "pass" if rate >= REACH_MIN - EPS else "stop"
