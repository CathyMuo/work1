# -*- coding: utf-8 -*-
"""T0-②：跨题复现率 R(n) 与神谕上界 U_②(n)（指南第 16.5 节，运行前写死，不得事后修改）。只用标准库。

题流（每个数据集各一条，3 个种子）：前面是 n − 300 道其他 dev 题，末尾是 probe300；两段各自按
hkey(SALT/种子, 数据集, 题号) 升序排列，所以同一种子下短题流的题都在长题流里。
其他 dev 题 = dev 扣除 probe300 与冻结的确认集 k1confirm（确认集的标注一律不进入任何读数）。
一道题的金标事实：
  2Wiki     evidences 三元组；页 = 支撑标题
  MuSiQue   （#k 换成答案后的子问题, 子答案）；页 = 各步支撑段标题
  HotpotQA  没有分解字段，只有页 = 支撑标题
事实、页与实体都规范化后比较。一道题的实体 = 各页的标题与去掉结尾括号的标题，加上 2Wiki 的主语与值、MuSiQue 的子答案。
R(n)：题流后半段（位置 ≥ n // 2）的题里，至少有一个事实或一个页在它前面的题里出现过的比例。
U_②(n)：probe300 中草稿答错的 L1_pool、L1_key、L1_nokey 题次里，至少有一个缺失金标页的实体在它前面的题的实体里出现过的
题次数 ÷ 全部题次（路由题计入分母，与 D0 的 M 同一口径）。缺失 = 不在首轮上下文 P0 里：草稿只读过 P0，而且 L1_pool 的
金标页全在池里，按“不在池里”算它永远不会命中。只算池外缺页的计数（n_hit_outside_pool）另报，不参加判定。
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List, NamedTuple, Optional, Sequence, Set

from k1probe.chains import entity_of
from k1probe.data import hkey
from n2probe import cover as cv
from steprag.text import normalize_answer

from .chainreach import resolve_refs, valid_steps

# ================================================================ 预先登记的数值（指南第 16.5 节，不得事后修改）
SALT = "W1-1222-02-stream"
SEEDS = (0, 1, 2)
LENGTHS = (300, 1000, 3000, None)    # None = 全部可用的 dev 题
VERDICT_LENGTH = 3000                # 判定用的题流长度：每个数据集至多 3,000 题（不足时取全部可用的题）
PASS_PP = 10.0                       # U_② ≥ 10 个百分点：过线
DROP_PP = 3.0                        # U_② < 3 个百分点：停；其间为灰区
EPS = 1e-9
WRONG_CATS = (cv.CAT_L1_POOL, cv.CAT_L1_KEY, cv.CAT_L1_NOKEY)


class Facts(NamedTuple):
    facts: FrozenSet[str]
    pages: FrozenSet[str]
    ents: FrozenSet[str]


def names_of(title: str) -> Set[str]:
    e = entity_of(str(title))
    return {normalize_answer(title), normalize_answer(e) if e else ""} - {""}


def _make(facts: Iterable[Sequence[str]], titles: Iterable[str], values: Iterable[str]) -> Facts:
    titles = list(titles)
    pages = {normalize_answer(t) for t in titles} - {""}
    ents = {x for t in titles for x in names_of(t)} | ({normalize_answer(v) for v in values} - {""})
    return Facts(frozenset("\t".join(normalize_answer(x) for x in f) for f in facts), frozenset(pages), frozenset(ents))


def facts_2wiki(evidences, titles: Sequence[str]) -> Optional[Facts]:
    if not isinstance(evidences, list) or not all(isinstance(e, (list, tuple)) and len(e) == 3 for e in evidences):
        return None
    return _make(evidences, titles, [x for s, _, o in evidences for x in (s, o)])


def facts_musique(steps) -> Optional[Facts]:
    if not valid_steps(steps):
        return None
    fs = []
    for i, st in enumerate(steps):
        r = resolve_refs(steps, i)
        fs.append((r[0] if r else str(st["question"]), str(st["answer"])))
    return _make(fs, [s["support_paragraph"]["title"] for s in steps], [str(s["answer"]) for s in steps])


def facts_hotpot(titles: Sequence[str]) -> Facts:
    return _make([], titles, [])


# ================================================================ 题流
def stream(ds: str, others: Sequence[str], probe: Sequence[str], seed: int, n: Optional[int]) -> List[str]:
    """n 为 None 或超过可用题数时取全部可用的题。"""
    def order(xs):
        return sorted(xs, key=lambda q: hkey(f"{SALT}/{seed}", ds, q))
    k = len(others) if n is None else max(0, min(n - len(probe), len(others)))
    return order(others)[:k] + order(probe)


def run_stream(qids: Sequence[str], facts: Dict[str, Facts], wrong: Dict[str, List[dict]]) -> dict:
    """wrong：probe300 题号 → 该题（至多两个骨干）答错题次的 {"key", "missing": {缺页: 名字集合}, "outside_pool": [池外的缺页]}。"""
    seen_f: Set[str] = set()
    seen_p: Set[str] = set()
    seen_e: Set[str] = set()
    half = len(qids) // 2
    c = {"n_stream": len(qids), "n_second_half": len(qids) - half, "n_recur": 0, "n_recur_fact": 0, "n_recur_page": 0,
         "n_hit": 0, "n_hit_outside_pool": 0, "n_hit_same_page": 0}
    hit_keys: List[str] = []
    for i, q in enumerate(qids):
        x = facts[q]
        if i >= half:
            f, p = bool(x.facts & seen_f), bool(x.pages & seen_p)
            c["n_recur"] += f or p
            c["n_recur_fact"] += f
            c["n_recur_page"] += p
        for r in wrong.get(q, ()):
            if any(names & seen_e for names in r["missing"].values()):
                c["n_hit"] += 1
                hit_keys.append(r["key"])
            c["n_hit_outside_pool"] += any(r["missing"][p] & seen_e for p in r["outside_pool"])
            c["n_hit_same_page"] += any(page in seen_p for page in r["missing"])
        seen_f |= x.facts
        seen_p |= x.pages
        seen_e |= x.ents
    return {**c, "hit_keys": hit_keys}


def wrong_rows(states: Dict[str, dict], key: str) -> Dict[str, dict]:
    """题号 → 答错题次；missing：不在 P0 的金标页（规范化标题）→ 它的名字集合（标题与去括号的标题）。"""
    out = {}
    for q, st in states.items():
        if st["d0"]["category"] in WRONG_CATS:
            ent = dict(st["gold"])
            out[q] = {"key": f"{key}/{q}", "missing": {g: {g, ent[g]} - {""} for g in st["missing_p0"]},
                      "outside_pool": list(st["missing_pool"])}
    return out


def verdict(u_pp: float) -> str:
    return "pass" if u_pp >= PASS_PP - EPS else "gray" if u_pp >= DROP_PP - EPS else "stop"
