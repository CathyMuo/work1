# -*- coding: utf-8 -*-
"""K1 的链规则（指南第 11.3 节，运行前写死，不得事后修改）。只用标准库。

一道题给出一组段落（按名次排好）。规则分六步：

1 页面：段落正文第一行按第 10.2 节 (d) 0b 第 1 条取标题（外层一对双引号包住时取引号内，否则取整行；第一行为空时
  该段没有标题，不进入链图，但仍可出现在拼接上下文里）。同一标题（原样字符串）的各段合成一页；页面的名次取其各段
  名次的最小值；实体 = 标题去掉结尾的括号消歧（第 10.2 节 (d) 0b 第 2 条）。实体规范化后不足 2 个字符、是
  STOP_ENTITIES 中的虚词、或不含任何字母（如年份页 "1990"），该页不能做锚点，也不能做连边的终点。
2 锚点：问题里与某页实体（规范化）逐词相同的连续词串，且串中至少一个词在问题原文中首字母大写、并且不是问题的
  第一个词（专名检查）。被更长的锚点完全盖住的出现不算；一个锚点至少要有一处没被盖住的出现。
  锚点的起始页 = 实体等于该锚点的页（同名页） ∪ 正文（第一行之后）里出现该锚点原样实体串的页（区分大小写、整词）。
3 连边：页 u → 页 v（u ≠ v，且两页实体规范化后不同），当 v 的原样实体串在 u 的正文里出现（区分大小写、整词）。
  链接精确度：另有页与 v 的
  实体同名（规范化后相同）时为 PARTIAL_LINK = 0.5，除非 v 的完整标题（含括号）原样出现在 u 的正文里；否则为 1。
4 链：
  - 路径链：从任一锚点的起始页出发、沿连边走的简单路径，至多 H 页（H 见 H_MAX：2Wiki、HotpotQA 为 2，MuSiQue 为 4）；
    只保留“极大”的路径：长度为 H，或末页没有通往路径外的连边。
  - 并联链（问题至少有两个锚点时）：对每一对锚点（按在问题中首次出现的先后），各取该锚点在 2 页以内的极大路径
    （长 2，或长 1 且末页没有通往路径外的连边）中先验最高的 UNION_SIDE_TOPK = 4 条，两两并起来（先放前一条的页，
    再放后一条里新出现的页）。
  - 按页面集合去重，保留先验最高的一条。
5 先验：π(c) = [Π_{u∈c} 1/(PRIOR_C + 名次(u))]^{1/|c|} × Π_{所用连边} 链接精确度，PRIOR_C = 60。
  只用检索名次与链接，不用读取器。（几何平均使不同长度的链可以直接比较；乘积形式会让单页链永远排在两页链前面。）
6 选链：按（−π，各页名次排序后的元组，页数，页面编号）排序，取前 M_CHAINS = 12 条。读取时，链的上下文按链上
  页面的先后排列，同一页的各段按输入顺序。

另有两个检验用的函数（不参与选链）：``cover_exists``（某种覆盖要求能否由文法内任一条链满足，路径与并联都算，
不受 M 与 4 条的限制）与 ``exact_joinable``（K2 的精确可连接）。
图太稠密、一次枚举超过 MAX_PATHS 条路径时抛 ChainOverflow：T0 记该题“无链”（保守）并计数，J1 的 K1 臂退回 ②。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from steprag.text import normalize_answer

# ================================================================ 预先登记的常量（指南第 11.3 节，不得事后修改）
PRIOR_C = 60                 # 先验 1 / (60 + 名次)
PARTIAL_LINK = 0.5           # 同名多页且没有完整标题时的链接精确度
M_CHAINS = 12                # 每题至多读 12 条链
H_MAX = {"2wikimultihopqa": 2, "hotpotqa": 2, "musique": 4}
UNION_SIDE_MAX = 2           # 并联链每一侧至多 2 页
UNION_SIDE_TOPK = 4          # 并联链每一侧至多取先验最高的 4 条
MIN_ENTITY_CHARS = 2
MAX_PATHS = 200_000          # 每次枚举至多展开的路径数；超过时抛 ChainOverflow（调用者按“该题无链”处理并计数）

STOP_ENTITIES = frozenset("""
i me my we our you your he him his she her it its they them their this that these those there here who whom whose what
which when where why how is am are was were be been being has have had do does did not no yes nor and or but if then
than so as of in on at by for from with to into onto upon over under after before during about against between through
also however although though while since until unless because whether either neither both each every all any some such
other another one first last only own same very can could would should will shall may might must
""".split())

_PAREN_TAIL = re.compile(r"\s*\([^()]*\)\s*$")
_LETTER = re.compile(r"[^\W\d_]")
_LB, _RB = r"(?<![^\W_])", r"(?![^\W_])"           # 整词：前后都不是字母或数字（与 bka_probe 相同）


# ================================================================ 标题与实体（与 scripts/bka_probe.py 的 title_line / subject_entity 相同）
def title_of(text: str) -> Optional[str]:
    first = str(text).split("\n", 1)[0].strip()
    if not first:
        return None
    if len(first) >= 2 and first[0] == '"' and first[-1] == '"':
        return first[1:-1]
    return first


def entity_of(title: Optional[str]) -> Optional[str]:
    if title is None:
        return None
    e = _PAREN_TAIL.sub("", title).strip()
    return e if len(e) >= MIN_ENTITY_CHARS else None


def body_of(text: str) -> str:
    text = str(text)
    return text.split("\n", 1)[1] if "\n" in text else ""


@lru_cache(maxsize=200_000)
def _word_rx(s: str):
    return re.compile(_LB + re.escape(s) + _RB)


def occurs(needle: str, hay: str) -> bool:
    """needle 作为整词（区分大小写）出现在 hay 里。"""
    return bool(needle) and _word_rx(needle).search(hay) is not None


def contains_norm(hay_norm: str, needle_norm: str) -> bool:
    """规范化后的整词序列包含（与 steprag.text.contains_answer 同一判定）。"""
    return bool(needle_norm) and (" " + needle_norm + " ") in (" " + hay_norm + " ")


# ================================================================ 页面
@dataclass
class Page:
    key: int                      # 页面编号（按名次先后，从 0 起）
    title: str
    entity: Optional[str]
    norm_entity: str
    linkable: bool                # 能否做锚点与连边终点
    passages: Tuple[int, ...]     # 该页各段在输入列表中的下标（按输入顺序）
    rank: int                     # 各段名次的最小值
    body: str                     # 各段正文（第一行之后）以换行连接
    norm_text: str                # 各段全文规范化后以空格连接


def build_pages(texts: Sequence[str], ranks: Sequence[int]) -> Tuple[List[Page], List[Optional[int]]]:
    """返回（页面列表, 每段所属页面的编号或 None）。ranks[i] 是第 i 段的名次（从 1 起）。"""
    if len(texts) != len(ranks):
        raise ValueError("段落与名次的条数不同")
    groups: Dict[str, List[int]] = {}
    for i, t in enumerate(texts):
        ti = title_of(t)
        if ti is None:
            continue
        groups.setdefault(ti, []).append(i)
    order = sorted(groups, key=lambda ti: (min(int(ranks[i]) for i in groups[ti]), groups[ti][0]))
    pages: List[Page] = []
    of: List[Optional[int]] = [None] * len(texts)
    for k, ti in enumerate(order):
        idx = tuple(groups[ti])
        ent = entity_of(ti)
        ne = normalize_answer(ent) if ent else ""
        pages.append(Page(key=k, title=ti, entity=ent, norm_entity=ne,
                          linkable=bool(ent) and len(ne) >= MIN_ENTITY_CHARS and ne not in STOP_ENTITIES
                          and _LETTER.search(ne) is not None,
                          passages=idx, rank=min(int(ranks[i]) for i in idx),
                          body="\n".join(body_of(texts[i]) for i in idx),
                          norm_text=" ".join(normalize_answer(texts[i]) for i in idx)))
        for i in idx:
            of[i] = k
    return pages, of


# ================================================================ 锚点
@dataclass
class Anchor:
    norm: str                     # 规范化实体（锚点的身份）
    raw_forms: Tuple[str, ...]    # 同名页的原样实体串
    titled: Tuple[int, ...]       # 同名页
    start: Tuple[int, ...]        # 起始页 = 同名页 ∪ 正文提及页（按页面编号）
    first_pos: int                # 第一处未被盖住的出现在问题词序列中的位置


def question_tokens(question: str) -> List[Tuple[str, bool]]:
    """问题的规范化词序列，每个词带“专名”标记：问题原文中该词（按空白切分）的第一个字母数字字符是大写字母，
    且不是问题的第一个词。"""
    out: List[Tuple[str, bool]] = []
    for i, w in enumerate(str(question).split()):
        n = normalize_answer(w)
        if not n:
            continue
        m = re.search(r"[^\W_]", w)
        cap = i > 0 and m is not None and m.group(0).isalpha() and m.group(0).isupper()
        for t in n.split():
            out.append((t, cap))
    return out


def find_anchors(question: str, pages: Sequence[Page]) -> List[Anchor]:
    qt = question_tokens(question)
    words = [t for t, _ in qt]
    by_norm: Dict[str, List[Page]] = {}
    for p in pages:
        if p.linkable:
            by_norm.setdefault(p.norm_entity, []).append(p)
    occ: Dict[str, List[Tuple[int, int]]] = {}
    for ne in by_norm:
        et = ne.split()
        n = len(et)
        spans = [(s, s + n) for s in range(len(words) - n + 1)
                 if words[s:s + n] == et and any(c for _, c in qt[s:s + n])]
        if spans:
            occ[ne] = spans
    anchors: List[Anchor] = []
    for ne, spans in occ.items():
        free = [s for s in spans
                if not any(o != ne and s2 <= s[0] and s[1] <= e2 and (e2 - s2) > (s[1] - s[0])
                           for o, sp in occ.items() for s2, e2 in sp)]
        if not free:
            continue
        titled = tuple(sorted(p.key for p in by_norm[ne]))
        raws = tuple(sorted({p.entity for p in by_norm[ne] if p.entity}))
        start = set(titled)
        for p in pages:
            if p.key not in start and any(occurs(r, p.body) for r in raws):
                start.add(p.key)
        anchors.append(Anchor(norm=ne, raw_forms=raws, titled=titled, start=tuple(sorted(start)),
                              first_pos=min(s for s, _ in free)))
    anchors.sort(key=lambda a: (a.first_pos, a.norm))
    return anchors


# ================================================================ 连边
def build_edges(pages: Sequence[Page]) -> Dict[int, List[Tuple[int, float]]]:
    """u → [(v, 精确度)]，按 v 的名次排序。"""
    same: Dict[str, int] = {}
    for p in pages:
        if p.linkable:
            same[p.norm_entity] = same.get(p.norm_entity, 0) + 1
    adj: Dict[int, List[Tuple[int, float]]] = {p.key: [] for p in pages}
    for u in pages:
        if not u.body:
            continue
        for v in pages:
            if v.key == u.key or not v.linkable or v.norm_entity == u.norm_entity or not occurs(v.entity, u.body):
                continue
            prec = 1.0
            if same[v.norm_entity] > 1 and not occurs(v.title, u.body):
                prec = PARTIAL_LINK
            adj[u.key].append((v.key, prec))
    for u in adj:
        adj[u].sort(key=lambda e: (pages[e[0]].rank, e[0]))
    return adj


# ================================================================ 链
@dataclass(frozen=True)
class Chain:
    pages: Tuple[int, ...]
    precisions: Tuple[float, ...]
    kind: str                     # path / union
    anchors: FrozenSet[str]
    prior: float


def chain_prior(pages: Sequence[Page], keys: Sequence[int], precisions: Sequence[float]) -> float:
    g = math.exp(-sum(math.log(PRIOR_C + pages[k].rank) for k in keys) / len(keys))
    for x in precisions:
        g *= float(x)
    return g


def sort_key(pages: Sequence[Page], c: Chain):
    return (-c.prior, tuple(sorted(pages[k].rank for k in c.pages)), len(c.pages), c.pages)


@dataclass
class ChainSet:
    pages: List[Page]
    page_of: List[Optional[int]]
    anchors: List[Anchor]
    adj: Dict[int, List[Tuple[int, float]]]
    H: int
    candidates: List[Chain] = field(default_factory=list)
    selected: List[Chain] = field(default_factory=list)

    def covered_anchors(self, keys: Sequence[int]) -> FrozenSet[str]:
        ks = set(keys)
        return frozenset(a.norm for a in self.anchors if ks & set(a.start))

    def passages_of(self, c: Chain) -> List[int]:
        out: List[int] = []
        for k in c.pages:
            out.extend(self.pages[k].passages)
        return out


class ChainOverflow(RuntimeError):
    """链枚举超过 MAX_PATHS。"""


def _paths_from(adj, start: int, H: int, counter: List[int]):
    """从 start 出发、至多 H 页的全部简单路径（含长度 1），以及每条路径所用连边的精确度。"""
    stack = [((start,), ())]
    while stack:
        path, precs = stack.pop()
        counter[0] += 1
        if counter[0] > MAX_PATHS:
            raise ChainOverflow(f"链枚举超过 {MAX_PATHS} 条路径")
        yield path, precs
        if len(path) < H:
            for v, pr in reversed(adj[path[-1]]):
                if v not in path:
                    stack.append((path + (v,), precs + (pr,)))


def _is_maximal(adj, path: Tuple[int, ...], H: int) -> bool:
    return len(path) >= H or not any(v not in path for v, _ in adj[path[-1]])


def build_chains(question: str, texts: Sequence[str], ranks: Sequence[int], dataset: str,
                 m: int = M_CHAINS) -> ChainSet:
    if dataset not in H_MAX:
        raise ValueError(f"未登记的数据集：{dataset}")
    pages, page_of = build_pages(texts, ranks)
    anchors = find_anchors(question, pages)
    adj = build_edges(pages)
    cs = ChainSet(pages=pages, page_of=page_of, anchors=anchors, adj=adj, H=H_MAX[dataset])
    counter = [0]
    cands: List[Chain] = []

    def mk(keys, precs, kind):
        return Chain(pages=tuple(keys), precisions=tuple(precs), kind=kind, anchors=cs.covered_anchors(keys),
                     prior=chain_prior(pages, keys, precs))

    starts = sorted({s for a in anchors for s in a.start})
    for s in starts:
        for path, precs in _paths_from(adj, s, cs.H, counter):
            if _is_maximal(adj, path, cs.H):
                cands.append(mk(path, precs, "path"))
    if len(anchors) >= 2:
        side: Dict[str, List[Chain]] = {}
        for a in anchors:
            lst, seen = [], set()
            for s in a.start:
                for path, precs in _paths_from(adj, s, UNION_SIDE_MAX, counter):
                    if _is_maximal(adj, path, UNION_SIDE_MAX):
                        lst.append(mk(path, precs, "path"))
            lst.sort(key=lambda c: sort_key(pages, c))
            top = []
            for c in lst:
                fs = frozenset(c.pages)
                if fs not in seen:
                    seen.add(fs)
                    top.append(c)
                if len(top) >= UNION_SIDE_TOPK:
                    break
            side[a.norm] = top
        for i in range(len(anchors)):
            for j in range(i + 1, len(anchors)):
                for ca in side[anchors[i].norm]:
                    for cb in side[anchors[j].norm]:
                        keys = list(ca.pages) + [k for k in cb.pages if k not in ca.pages]
                        cands.append(mk(keys, ca.precisions + cb.precisions, "union"))
    cands.sort(key=lambda c: sort_key(pages, c))
    uniq, seen = [], set()
    for c in cands:
        fs = frozenset(c.pages)
        if fs in seen:
            continue
        seen.add(fs)
        uniq.append(c)
    cs.candidates = uniq
    cs.selected = uniq[: int(m)]
    return cs


# ================================================================ 检验用：覆盖与精确可连接（不参与选链）
def chain_mask(c: Chain, page_bits: Sequence[int]) -> int:
    m = 0
    for k in c.pages:
        m |= page_bits[k]
    return m


def cover_exists(cs: ChainSet, page_bits: Sequence[int], target: int) -> bool:
    """文法内是否存在一条链（路径链：起始页出发、至多 H 页的任一简单路径；并联链：两个不同锚点各一条至多 2 页的
    路径之并），其各页的位掩码之或包含 target。不受 M 与每侧 4 条的限制（上界口径）。target 为 0 时只问有没有链。"""
    if not cs.anchors:
        return False
    counter = [0]
    starts = sorted({s for a in cs.anchors for s in a.start})
    for s in starts:
        for path, _ in _paths_from(cs.adj, s, cs.H, counter):
            m = 0
            for k in path:
                m |= page_bits[k]
            if m & target == target:
                return True
    if len(cs.anchors) >= 2:
        masks: Dict[str, Set[int]] = {}
        for a in cs.anchors:
            ms = set()
            for s in a.start:
                for path, _ in _paths_from(cs.adj, s, UNION_SIDE_MAX, counter):
                    m = 0
                    for k in path:
                        m |= page_bits[k]
                    ms.add(m & target)
            masks[a.norm] = ms
        for i in range(len(cs.anchors)):
            for j in range(i + 1, len(cs.anchors)):
                for ma in masks[cs.anchors[i].norm]:
                    for mb in masks[cs.anchors[j].norm]:
                        if (ma | mb) & target == target:
                            return True
    return False


def selected_cover(cs: ChainSet, page_bits: Sequence[int], target: int) -> bool:
    return any(chain_mask(c, page_bits) & target == target for c in cs.selected)


def exact_joinable(cs: ChainSet, gold_of_page: Sequence[int], n_gold: int) -> bool:
    """K2 的精确可连接（T0-K2）：每个金标标题都有页面在池中，且每个金标标题都有一页能从“与锚点同名的金标页”出发、
    只经过精确度为 1 的连边与金标页到达（与锚点同名的金标页自身算到达）。gold_of_page[k] 为第 k 页命中的金标位掩码。"""
    full = (1 << n_gold) - 1
    if n_gold <= 0:
        return False
    have = 0
    for b in gold_of_page:
        have |= b
    if have & full != full:
        return False
    titled = {k for a in cs.anchors for k in a.titled}
    frontier = [k for k in titled if gold_of_page[k]]
    seen = set(frontier)
    while frontier:
        u = frontier.pop()
        for v, pr in cs.adj[u]:
            if pr == 1.0 and gold_of_page[v] and v not in seen:
                seen.add(v)
                frontier.append(v)
    reached = 0
    for k in seen:
        reached |= gold_of_page[k]
    return reached & full == full
