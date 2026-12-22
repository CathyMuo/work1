# -*- coding: utf-8 -*-
"""甲：缺页的可达性分解（指南第 16.3 节，运行前写死，不得事后修改）。只用标准库。

对象：C1 的 0a 记录（probe300 × 两个骨干，共 1,800 个题次）。主分组 = 草稿答错、非路由、池外至少一个金标页无钥
（D0 的 L1_nokey），并且池中已有至少一个金标页。缺页 = 不在池 C 里的金标页。
种子：
  理想种子  池中全部金标页（要用金标才知道，只作上界）
  部署种子  池子按原有次序（P0 在前，其后按草稿检索名次）去重后的前 4 个不同标题（不用金标）
缺页 p 的类型（对一组种子，只走一步）：
  rev   只有反向提及：p 的正文提及某个种子的完整标题，而没有种子提及 p
  fwd   只有正向提及：某个种子的正文提及 p 的完整标题，而 p 不提及任何种子
  both  两者都有；none  两者都没有
页的正文取库中同标题的全部段落（正反两个方向相同）。
只报告的口径（VARIANTS 其余各项，不参加判定）：deploy_gold_seeds 只留部署种子里的金标页（部署种子里的干扰页若是很多页都
提及的热门页，会把 n 抬高，甚至超过理想种子）；deploy_fwd_visible 的正向提及只看池中可见的段；*_entity 另加去括号的标题。
n = 主分组里“缺页可全部补齐（每个缺页都不是 none），且至少一页是 rev”的题次数；百分点的分母是全部题次（含路由题）。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

from k1probe.chains import entity_of, occurs
from n2probe import cover as cv

from .mentions import Scan

# ================================================================ 预先登记的数值（指南第 16.3 节，不得事后修改）
SEEDS_DEPLOY = 4             # 部署种子：前 4 个不同标题
INLINK_CAP = 25              # 每个种子至多看 25 个外页（只用于只报告的读数）
PASS_PP = 5.0                # n ≥ 5 个百分点（1,800 题次即 90）：过线
DROP_PP = 2.0                # n < 2 个百分点：放弃
WEAK_PP = 10.0               # n 在 5–10 个百分点：过线，但实验二预期偏弱
EPS = 1e-9
REV, FWD, BOTH, NONE = "rev", "fwd", "both", "none"
CODES = (REV, FWD, BOTH, NONE)
VARIANTS = ("ideal", "deploy", "deploy_gold_seeds", "deploy_fwd_visible", "ideal_entity", "deploy_entity")


# ================================================================ 单个题次
def row_state(rec: dict, question: str, golds: Sequence[str], gold_titles: Sequence[str], ds: str,
              in_corpus: Set[str]) -> dict:
    """D0 的逐题量（n2probe.cover.analyze_d0，原样）加上缺页、种子与池中段号。只留在内存里。"""
    d0 = cv.analyze_d0(rec, question, golds, gold_titles, ds, in_corpus)
    keys = cv.gold_keys(gold_titles)
    st = {"d0": d0, "gold": keys, "missing_pool": [], "missing_p0": [], "ideal": [], "deploy": [], "pool_ids": []}
    if d0["routed"]:
        return st
    texts, ids = list(rec.get("pool_texts") or []), [str(x) for x in (rec.get("pool_ids") or [])]
    p0 = {str(x) for x in (rec.get("p0_ids") or [])}
    order = list(dict.fromkeys(t for t in (cv.title_norm(x) for x in texts) if t))
    pool, first = set(order), cv.page_set(t for t, i in zip(texts, ids) if i in p0)
    st.update(missing_pool=[g for g, _ in keys if g not in pool], missing_p0=[g for g, _ in keys if g not in first],
              ideal=[g for g, _ in keys if g in pool], deploy=order[:SEEDS_DEPLOY], pool_ids=ids)
    return st


def in_group(st: dict) -> bool:
    return st["d0"]["category"] == cv.CAT_L1_NOKEY and st["d0"]["n_gold_in_pool"] > 0


def _entity_hit(scan: Scan, src: str, dst: str) -> bool:
    """只报告的宽口径：src 的正文里出现 dst 去掉结尾括号后的标题（区分大小写、整词，不做最长匹配）。"""
    ents = {entity_of(t) for _, t, _ in scan.passages.get(dst, ())} - {None}
    return any(occurs(e, body) for _, _, body in scan.passages.get(src, ()) for e in ents)


def page_codes(scan: Scan, missing: Sequence[str], seeds: Sequence[str], visible: Optional[Set[int]] = None,
               entity: bool = False) -> List[str]:
    """每个缺页的类型。visible：正向提及只看这些行（池中可见的段）；entity：另加去括号的宽口径。"""
    out = []
    for p in missing:
        said = scan.mentioned(p)
        rev = any(s in said for s in seeds)
        fwd = any(p in scan.mentioned(s, visible) for s in seeds)
        if entity:
            rev = rev or any(_entity_hit(scan, p, s) for s in seeds)
            fwd = fwd or any(_entity_hit(scan, s, p) for s in seeds)
        out.append(BOTH if rev and fwd else REV if rev else FWD if fwd else NONE)
    return out


def flags(codes: Sequence[str]) -> Dict[str, bool]:
    one, full = any(c != NONE for c in codes), bool(codes) and all(c != NONE for c in codes)
    return {"fill_one": one, "fill_all": full, "main": full and REV in codes,
            "any_rev": full and any(c in (REV, BOTH) for c in codes)}


def analyze(st: dict, scan: Scan) -> dict:
    """一个题次的逐题输出：只有题号、类别、计数与类型码（不含标题与正文），可回传。"""
    d0 = st["d0"]
    out = {"qid": d0["qid"], "category": d0["category"], "draft_em": d0["draft_em"], "n_gold": d0["n_gold"],
           "n_gold_in_pool": d0["n_gold_in_pool"], "n_missing": len(st["missing_pool"]), "group": in_group(st),
           "n_deploy_seeds": len(st["deploy"]), "codes": {}, "deploy_within_cap": False, "rev_inlinks": []}
    if d0["routed"] or not st["missing_pool"]:
        return out
    miss, rows = st["missing_pool"], {scan.row_of(i) for i in st["pool_ids"]}
    out["codes"] = {"ideal": page_codes(scan, miss, st["ideal"]), "deploy": page_codes(scan, miss, st["deploy"]),
                    "deploy_gold_seeds": page_codes(scan, miss, [s for s in st["deploy"] if s in st["ideal"]]),
                    "deploy_fwd_visible": page_codes(scan, miss, st["deploy"], visible=rows),
                    "ideal_entity": page_codes(scan, miss, st["ideal"], entity=True),
                    "deploy_entity": page_codes(scan, miss, st["deploy"], entity=True)}
    # 部署种子下每个 rev 缺页所依赖的种子的外页数 N_s，取最小的那个；都 ≤ 25 时无论怎样预取都看得到它
    for p, c in zip(miss, out["codes"]["deploy"]):
        if c == REV:
            said = scan.mentioned(p)
            out["rev_inlinks"].append(min(scan.n_inlinks.get(s, 0) for s in st["deploy"] if s in said))
    out["deploy_within_cap"] = flags(out["codes"]["deploy"])["main"] and all(x <= INLINK_CAP for x in out["rev_inlinks"])
    return out


# ================================================================ 汇总
def tally(rows: Sequence[dict], variant: str) -> dict:
    """一组题次在一种口径下的计数。row_types 只数单缺页的题次；多缺页的题次看 fill_one 与 fill_all。"""
    codes = [r["codes"][variant] for r in rows]
    f = [flags(c) for c in codes]
    return {"n_rows": len(rows), "n_single_missing": sum(1 for c in codes if len(c) == 1),
            "n_multi_missing": sum(1 for c in codes if len(c) > 1),
            "single_missing_row_types": {k: sum(1 for c in codes if c == [k]) for k in CODES},
            "page_types": {k: sum(c.count(k) for c in codes) for k in CODES},
            **{f"n_{k}": sum(1 for x in f if x[k]) for k in ("fill_one", "fill_all", "main", "any_rev")},
            "n_multi_fill_one": sum(1 for c, x in zip(codes, f) if len(c) > 1 and x["fill_one"]),
            "n_multi_fill_all": sum(1 for c, x in zip(codes, f) if len(c) > 1 and x["fill_all"])}


def summarize(rows: Sequence[dict]) -> dict:
    """rows：若干格的全部逐题输出（含路由题）。extended 只报告：不看草稿对错与有没有钥，凡非路由且缺页的题次。"""
    group = [r for r in rows if r["group"]]
    ext = [r for r in rows if r["codes"]]
    inl = sorted(x for r in group for x in r["rev_inlinks"])
    n = len(rows)
    out = {"n_total": n, "n_group": len(group), "group": {v: tally(group, v) for v in VARIANTS},
           "extended_only_report": {v: tally(ext, v) for v in ("ideal", "deploy")},
           "n_deploy_main_within_cap": sum(1 for r in group if r["deploy_within_cap"]),
           "rev_seed_inlinks": {"n": len(inl), "median": inl[len(inl) // 2] if inl else None,
                                "n_le_cap": sum(1 for x in inl if x <= INLINK_CAP)}}
    out["main_pp"] = {v: 100.0 * out["group"][v]["n_main"] / n if n else None for v in VARIANTS}
    return out


def verdict(ideal_pp: float, deploy_pp: float) -> dict:
    """门槛表见 W1-1222-01 第 4.2 节实验一。理想种子不到 5 点或部署种子不到 2 点都判放弃；理想过线而部署不过线时
    另记 seed_identification；两条规则相反（部署过线、理想不过线）时不自行裁决，记 conflict，交 A 定。"""
    ok_i, ok_d = ideal_pp >= PASS_PP - EPS, deploy_pp >= PASS_PP - EPS
    band = "pass" if ok_d else "gray" if deploy_pp >= DROP_PP - EPS else "drop"
    if ok_i and ok_d:
        v = "pass"
    elif ok_d:
        v = "conflict"
    elif not ok_i or band == "drop":
        v = "drop"
    else:
        v = "stop_seed_identification"
    return {"verdict": v, "deploy_band": band, "ideal_passes": ok_i, "seed_identification": ok_i and not ok_d,
            "experiment2_expected_weak": ok_d and deploy_pp <= WEAK_PP + EPS}
