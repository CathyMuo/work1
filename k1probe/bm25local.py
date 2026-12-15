# -*- coding: utf-8 -*-
"""小集合上的 BM25（指南第 11.4 节 (c)，写死）：J1 的段落名次只在本题 ② 的段落之间计算。

分词：小写后取 [^\\W_]+（Unicode 字母数字串），不去停用词、不词干。查询词去重（保留首次出现的顺序）。
k1 = 1.2，b = 0.75；IDF = ln(1 + (N − df + 0.5) / (df + 0.5))，N、df、平均长度都只在本集合内统计。
名次：分数降序，同分按输入顺序；名次从 1 起。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Sequence

K1 = 1.2
B = 0.75
_TOK = re.compile(r"[^\W_]+")


def tokens(s: str) -> List[str]:
    return [t.lower() for t in _TOK.findall(str(s))]


def bm25_scores(query: str, docs: Sequence[str], k1: float = K1, b: float = B) -> List[float]:
    q = list(dict.fromkeys(tokens(query)))
    D = [tokens(d) for d in docs]
    N = len(D)
    if N == 0:
        return []
    avgdl = (sum(len(d) for d in D) / N) or 1.0
    df = Counter()
    for d in D:
        df.update(set(d))
    tf = [Counter(d) for d in D]
    out = []
    for d, c in zip(D, tf):
        s = 0.0
        for t in q:
            f = c.get(t, 0)
            if not f:
                continue
            idf = math.log(1.0 + (N - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * f * (k1 + 1.0) / (f + k1 * (1.0 - b + b * len(d) / avgdl))
        out.append(s)
    return out


def ranks_from_scores(scores: Sequence[float]) -> List[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    rank = [0] * len(scores)
    for r, i in enumerate(order, 1):
        rank[i] = r
    return rank
