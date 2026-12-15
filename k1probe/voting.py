# -*- coding: utf-8 -*-
"""出处门与加权计票（指南第 11.4 节 (e)，运行前写死）。K1、随机子集、逐段隔离与同调用数自洽共用同一条规则。

每一行（一次读取）的票：
  y = normalize_answer(strict_line 口径抽出的答案)；
  有效票 v = 1，当 y 非空，且
      y 是 yes / no 时：该行的上下文覆盖了至少 2 个锚点（K1 的是非题规则；其余臂没有锚点信息，按 0 计）；
      否则：y 作为完整词序列出现在该行上下文（各段全文规范化后）里。
  s(y) = Σ 有效票的权重；S = Σ s(y)。
判定：S > 0，最高的 s(y*) ≥ TAU × S，且领先第二名 > DELTA × S 时输出 y*（取投 y* 的行里权重最大的那一行的全文；
权重相同取行号小的）；否则退回（J1 中退回到 ② 的拼接全文读取）。TAU = 0、DELTA = 0：即“唯一的最高票”，并列时退回。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from steprag.text import extract_answer, normalize_answer

TAU = 0.0
DELTA = 0.0
TAU_REPORT = (0.25, 0.5, 0.75)   # 只报告（不参与判定）
EPS = 1e-12
YES_NO = ("yes", "no")


@dataclass
class Vote:
    row: int
    answer: str          # 规范化答案
    weight: float
    valid: bool


def vote_answer(text: str, dataset: str) -> str:
    return normalize_answer(extract_answer(text, "strict_line", dataset))


def is_valid(answer: str, context_norm: str, n_anchors: Optional[int]) -> bool:
    if not answer:
        return False
    if answer in YES_NO:
        return n_anchors is not None and n_anchors >= 2
    return (" " + answer + " ") in (" " + context_norm + " ")


def decide(votes: Sequence[Vote], tau: float = TAU, delta: float = DELTA) -> Optional[int]:
    """返回代表行的行号；退回时返回 None。"""
    tot: Dict[str, float] = {}
    for v in votes:
        if v.valid and v.weight > 0:
            tot[v.answer] = tot.get(v.answer, 0.0) + float(v.weight)
    S = sum(tot.values())
    if S <= 0:
        return None
    ranked = sorted(tot.items(), key=lambda kv: -kv[1])
    best_y, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    if best < tau * S - EPS:
        return None
    if not best - second > delta * S + EPS:
        return None
    rows = [v for v in votes if v.valid and v.weight > 0 and v.answer == best_y]
    rows.sort(key=lambda v: (-v.weight, v.row))
    return rows[0].row


def vote_stats(votes: Sequence[Vote]) -> Dict[str, float]:
    """描述用：有效票数、不同答案数、最高票占比。"""
    tot: Dict[str, float] = {}
    n_valid = 0
    for v in votes:
        if v.valid and v.weight > 0:
            n_valid += 1
            tot[v.answer] = tot.get(v.answer, 0.0) + float(v.weight)
    S = sum(tot.values())
    return {"n_rows": len(votes), "n_valid": n_valid, "n_answers": len(tot),
            "top_share": (max(tot.values()) / S) if S > 0 else None}


def rows_to_votes(texts: Sequence[str], contexts_norm: Sequence[str], weights: Sequence[float], dataset: str,
                  n_anchors: Optional[Sequence[Optional[int]]] = None) -> List[Vote]:
    out = []
    for i, (t, c, w) in enumerate(zip(texts, contexts_norm, weights)):
        a = vote_answer(t, dataset)
        na = None if n_anchors is None else n_anchors[i]
        out.append(Vote(row=i, answer=a, weight=float(w), valid=is_valid(a, c, na)))
    return out
