# -*- coding: utf-8 -*-
"""标题、金标页判定、覆盖、有钥与 D0 的失分分类（指南第 12.2 节，运行前写死，不得事后修改）。只用标准库。

金标页：段落正文第一行按第 10.2 节 (d) 0b 第 1 条取标题（k1probe.chains.title_of），规范化（normalize_answer）后
与某个金标支撑标题（同样规范化）相同的页面；同一标题的各段算同一页。与 0b、T0 的判定相同（T0 的
n_gold_in_pool、all_gold_in_pool 由同一规则得出，D0 逐格对数）。

D0 的类别（只分草稿答错的非路由题次；按下列顺序取第一个符合的）：
  routed      路由题（冻结路由交给闭卷）
  correct     草稿答对（strict_line EM = 1），不再细分
  no_gold     草稿答错，但没有金标标题
  L0          至少一个金标页不在语料里（语料缺页）
  L2          金标页全在 P0（在场读错）
  L1_pool     金标页全在语料，不全在 P0，但全在池（已在池）
  L1_key      金标页不全在池，池外的金标页都有钥（池外有钥）
  L1_nokey    池外至少有一个金标页无钥（池外无钥）
有钥：金标页的实体（金标标题去掉结尾的括号部分）规范化后，作为整词序列出现在规范化后的问题里（问题有钥），
或不在问题里、只出现在 0a 的草稿查询里（草稿有钥；草稿查询即 0a 实际用来检索的文字）。
M = (L1_key + L1_nokey 的题次数) ÷ 全部题次（路由题计入分母，与 T0 的 U 同一口径）；M ≥ 10.0 个百分点时 D0 通过。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from k1probe.chains import contains_norm, entity_of, title_of
from steprag.text import entity_answer, normalize_answer, score_all

# ================================================================ 预先登记的数值（指南第 12.2 节，不得事后修改）
M_MIN_PP = 10.0              # D0：M ≥ 10.0 个百分点
EPS = 1e-9                   # 门槛比较的浮点容差（只消除浮点误差，不改变门槛）

CAT_ROUTED, CAT_CORRECT, CAT_NO_GOLD = "routed", "correct", "no_gold"
CAT_L0, CAT_L2, CAT_L1_POOL, CAT_L1_KEY, CAT_L1_NOKEY = "L0", "L2", "L1_pool", "L1_key", "L1_nokey"
CATEGORIES = (CAT_ROUTED, CAT_CORRECT, CAT_NO_GOLD, CAT_L0, CAT_L2, CAT_L1_POOL, CAT_L1_KEY, CAT_L1_NOKEY)
WRONG_CATEGORIES = (CAT_NO_GOLD, CAT_L0, CAT_L2, CAT_L1_POOL, CAT_L1_KEY, CAT_L1_NOKEY)   # 草稿答错的非路由题次
M_CATEGORIES = (CAT_L1_KEY, CAT_L1_NOKEY)
KEY_QUESTION, KEY_DRAFT = "question", "draft"


# ================================================================ 标题与金标页
def title_norm(text: str) -> Optional[str]:
    """段落的标题（规范化后）；第一行为空时返回 None（该段没有标题，不算任何页）。"""
    t = title_of(text)
    return None if t is None else normalize_answer(t)


def gold_keys(gold_titles: Sequence[str]) -> List[Tuple[str, str]]:
    """金标页：[(规范化标题, 规范化实体)]，按规范化标题去重（保持首次出现的顺序），丢掉规范化后为空的标题。
    实体 = 标题去掉结尾的括号部分（不足 2 个字符时为空串，该页不可能有钥）。"""
    out: Dict[str, str] = {}
    for t in gold_titles:
        n = normalize_answer(t)
        if n and n not in out:
            e = entity_of(str(t))
            out[n] = normalize_answer(e) if e else ""
    return list(out.items())


def gold_norms(gold_titles: Sequence[str]) -> List[str]:
    return [g for g, _ in gold_keys(gold_titles)]


def page_set(texts: Iterable[str]) -> Set[str]:
    """一组段落覆盖的页面（规范化标题的集合）。"""
    out = set()
    for t in texts:
        n = title_norm(t)
        if n is not None:
            out.add(n)
    return out


def coverage(gnorms: Sequence[str], texts: Iterable[str]) -> Tuple[int, bool, bool]:
    """（在场的金标页数, 金标页取全, 至少一个金标页）。没有金标标题时为 (0, False, False)。"""
    pages = page_set(texts)
    k = sum(1 for g in gnorms if g in pages)
    return k, bool(gnorms) and k == len(gnorms), k > 0


def gold_indices(gnorms: Sequence[str], texts: Sequence[str]) -> List[int]:
    """池中属于金标页的各段的下标（按池中顺序）：D2 的择页神谕 PG 读的就是这些段。"""
    gs = set(gnorms)
    return [i for i, t in enumerate(texts) if title_norm(t) in gs]


def key_of(entity_norm: str, question_norm: str, draft_query_norm: str) -> Optional[str]:
    if entity_norm and contains_norm(question_norm, entity_norm):
        return KEY_QUESTION
    if entity_norm and contains_norm(draft_query_norm, entity_norm):
        return KEY_DRAFT
    return None


# ================================================================ 答案类别（与 scripts/k1_t0.py 的 answer_kind 相同）
def answer_kind(golds: Sequence[str], question: str) -> Tuple[str, List[str]]:
    norm = [n for n in (normalize_answer(a) for a in golds) if n]
    if not norm:
        return "none", []
    if any(n in ("yes", "no") for n in norm):
        return "yesno", []
    ents = sorted({e for e in (entity_answer(a, question) for a in golds) if e})
    return ("entity", ents) if ents else ("in_question", [])


def answer_in(ents: Sequence[str], texts: Iterable[str]) -> bool:
    texts = [normalize_answer(t) for t in texts]
    return any(contains_norm(t, e) for t in texts for e in ents)


# ================================================================ D0：单个（题, 骨干）
def classify(routed: bool, draft_em: int, n_gold: int, in_corpus: Sequence[bool], in_p0: Sequence[bool],
             in_pool: Sequence[bool], keys: Sequence[Optional[str]]) -> str:
    """keys 与金标页一一对应，只看不在池中的金标页。"""
    if routed:
        return CAT_ROUTED
    if draft_em:
        return CAT_CORRECT
    if n_gold == 0:
        return CAT_NO_GOLD
    if not all(in_corpus):
        return CAT_L0
    if all(in_p0):
        return CAT_L2
    if all(in_pool):
        return CAT_L1_POOL
    out_keys = [k for k, p in zip(keys, in_pool) if not p]
    return CAT_L1_KEY if all(k is not None for k in out_keys) else CAT_L1_NOKEY


def _draft_seconds(rec: dict) -> Optional[float]:
    s = rec.get("seconds")
    v = s.get("draft") if isinstance(s, dict) else None
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def analyze_d0(rec: dict, question: str, golds: Sequence[str], gold_titles: Sequence[str], dataset: str,
               in_corpus: Set[str]) -> dict:
    """一个（题, 骨干）的 D0 量。只有题号、类别与数值标记（不含正文、标题、答案），可直接回传。
    rec 是第 10.2 节 0a 的记录（routed、draft、draft_query、p0_ids、pool_ids、pool_texts、seconds）。"""
    gk = gold_keys(gold_titles)
    gn = [g for g, _ in gk]
    sc = score_all(rec.get("draft") or "", golds, dataset)["strict_line"]
    kind, ents = answer_kind(golds, question)
    out = {"qid": str(rec["qid"]), "routed": bool(rec.get("routed")), "category": "", "answer_kind": kind,
           "n_gold": len(gn), "n_gold_in_corpus": sum(1 for g in gn if g in in_corpus), "n_gold_in_p0": 0,
           "n_gold_in_pool": 0, "all_gold_in_corpus": bool(gn) and all(g in in_corpus for g in gn),
           "all_gold_in_p0": False, "all_gold_in_pool": False, "n_out_of_pool": 0, "n_key_question": 0,
           "n_key_draft": 0, "n_key_none": 0, "n_pool_gold_not_in_corpus": 0,
           "draft_em": int(sc["em"]), "draft_contain": int(sc["contain"]), "answer_in_p0": False,
           "answer_in_pool": False, "n_p0": 0, "n_pool": 0, "draft_seconds": _draft_seconds(rec)}
    if out["routed"]:
        out["category"] = CAT_ROUTED
        return out
    texts = list(rec.get("pool_texts") or [])
    ids = [str(x) for x in (rec.get("pool_ids") or [])]
    if len(texts) != len(ids):
        raise ValueError(f"0a 题 {out['qid']} 的 pool_ids 与 pool_texts 长度不同")
    p0 = {str(x) for x in (rec.get("p0_ids") or [])}
    p0_texts = [t for t, pid in zip(texts, ids) if pid in p0]
    pool_pages, p0_pages = page_set(texts), page_set(p0_texts)
    in_c = [g in in_corpus for g in gn]
    in_p = [g in p0_pages for g in gn]
    in_q = [g in pool_pages for g in gn]
    qn, dn = normalize_answer(question), normalize_answer(rec.get("draft_query") or "")
    keys = [key_of(e, qn, dn) if not inq else None for (_, e), inq in zip(gk, in_q)]
    out.update(n_gold_in_p0=sum(in_p), n_gold_in_pool=sum(in_q), all_gold_in_p0=bool(gn) and all(in_p),
               all_gold_in_pool=bool(gn) and all(in_q), n_out_of_pool=sum(1 for x in in_q if not x),
               n_key_question=sum(1 for k, x in zip(keys, in_q) if not x and k == KEY_QUESTION),
               n_key_draft=sum(1 for k, x in zip(keys, in_q) if not x and k == KEY_DRAFT),
               n_key_none=sum(1 for k, x in zip(keys, in_q) if not x and k is None),
               n_pool_gold_not_in_corpus=sum(1 for c, x in zip(in_c, in_q) if x and not c),
               n_p0=len(p0_texts), n_pool=len(texts))
    if kind == "entity":
        out["answer_in_p0"] = answer_in(ents, p0_texts)
        out["answer_in_pool"] = answer_in(ents, texts)
    out["category"] = classify(False, out["draft_em"], len(gn), in_c, in_p, in_q, keys)
    return out


# ================================================================ D0：汇总
def _rate(a: float, b: float) -> Optional[float]:
    return a / b if b else None


def _median(xs: Sequence[float]) -> Optional[float]:
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else 0.5 * (xs[m - 1] + xs[m])


def t0_counts(rows: Sequence[dict]) -> Dict[str, int]:
    """与 T0 汇总逐格对数的四个计数（定义与 scripts/k1_t0.py 的 cell_counts 相同）。"""
    nr = [r for r in rows if not r["routed"]]
    return {"n_nonrouted": len(nr), "n_pool_gold": sum(1 for r in nr if r["n_gold_in_pool"] > 0),
            "n_all_gold": sum(1 for r in nr if r["all_gold_in_pool"]),
            "n_draft_wrong": sum(1 for r in nr if r["draft_em"] == 0)}


def cell_counts(rows: Sequence[dict]) -> dict:
    nr = [r for r in rows if not r["routed"]]
    wrong = [r for r in nr if r["draft_em"] == 0]
    l1 = [r for r in wrong if r["category"] in M_CATEGORIES]
    ent_wrong = [r for r in wrong if r["answer_kind"] == "entity"]
    secs = [r["draft_seconds"] for r in nr if r.get("draft_seconds") is not None]
    c = {"n": len(rows), "n_routed": len(rows) - len(nr), **t0_counts(rows),
         "n_draft_wrong_contain": sum(1 for r in nr if r["draft_contain"] == 0),
         "categories": {k: sum(1 for r in rows if r["category"] == k) for k in CATEGORIES},
         "keys": {"n_pages_out_of_pool": sum(r["n_out_of_pool"] for r in l1),
                  "n_key_question": sum(r["n_key_question"] for r in l1),
                  "n_key_draft_only": sum(r["n_key_draft"] for r in l1),
                  "n_key_none": sum(r["n_key_none"] for r in l1),
                  "n_rows_L1_key_question_only": sum(1 for r in l1 if r["category"] == CAT_L1_KEY
                                                     and r["n_key_draft"] == 0)},
         "answers": {"n_entity_draft_wrong": len(ent_wrong),
                     "n_answer_in_p0": sum(1 for r in ent_wrong if r["answer_in_p0"]),
                     "n_answer_in_pool": sum(1 for r in ent_wrong if r["answer_in_pool"])},
         "n_pool_gold_not_in_corpus": sum(r["n_pool_gold_not_in_corpus"] for r in nr),
         "draft_seconds_sum": sum(secs), "draft_seconds_n": len(secs)}
    return c


def cell_rates(c: dict) -> dict:
    n, nw = c["n"], c["n_draft_wrong"]
    cats = c["categories"]
    return {"M_pp": 100.0 * sum(cats[k] for k in M_CATEGORIES) / n if n else None,
            "share_of_draft_wrong": {k: _rate(cats[k], nw) for k in WRONG_CATEGORIES},
            "draft_wrong_share_nonrouted": _rate(nw, c["n_nonrouted"]),
            "all_gold_in_pool_given_nonrouted": _rate(c["n_all_gold"], c["n_nonrouted"]),
            "pool_gold_given_nonrouted": _rate(c["n_pool_gold"], c["n_nonrouted"]),
            "answer_in_p0_given_entity_wrong": _rate(c["answers"]["n_answer_in_p0"],
                                                     c["answers"]["n_entity_draft_wrong"]),
            "answer_in_pool_given_entity_wrong": _rate(c["answers"]["n_answer_in_pool"],
                                                       c["answers"]["n_entity_draft_wrong"])}


def draft_seconds_stats(rows: Sequence[dict]) -> dict:
    xs = [r["draft_seconds"] for r in rows if not r["routed"] and r.get("draft_seconds") is not None]
    return {"n": len(xs), "mean": (sum(xs) / len(xs)) if xs else None, "median": _median(xs)}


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


def d0_verdict(m_pp: Optional[float]) -> str:
    return "pass" if (m_pp is not None and m_pp >= M_MIN_PP - EPS) else "fail"


def corpus_share(gold_by_q: Dict[str, List[str]], in_corpus: Set[str]) -> dict:
    """金标标题在语料中的比例（只报告）：按标题算一次（本数据集各题金标标题的并集），按题算一次（有金标标题的题中，
    全部金标标题都在语料里的题）。gold_by_q：题号 → 规范化金标标题。"""
    titles = {g for gs in gold_by_q.values() for g in gs}
    qs = [gs for gs in gold_by_q.values() if gs]
    n_t = sum(1 for g in titles if g in in_corpus)
    n_q = sum(1 for gs in qs if all(g in in_corpus for g in gs))
    return {"n_titles": len(titles), "n_titles_in_corpus": n_t, "title_share": _rate(n_t, len(titles)),
            "n_questions_with_gold": len(qs), "n_questions_all_in_corpus": n_q, "question_share": _rate(n_q, len(qs))}
