# -*- coding: utf-8 -*-
"""D1、D2 的上下文与臂的构造（指南第 12.4、12.5 节，运行前写死）。只用标准库。

每种检索器 r ∈ {bm25, e5}：
  P0_r = r(问题) 前 3；草稿查询的前 20 记为 hits；
  C8_r = P0 ∪ hits 前 5（去重，至多 8 段；即两遍流程基线的上下文，steprag.retrieval.baseline_context）；
  C_r  = P0 ∪ hits 前 20（去重，至多 23 段；即标准池，steprag.retrieval.build_pool，K = 20）。
D2 的臂：Single_r 读 P0_r（即草稿）；Iter1_r 读 C8_r；Pool_r 读整个 C_r；PG_r 读 C_r 里金标页的各段（按池中顺序，
池中至少一个金标页时才跑）；RS_r 从 C_r 随机取与 PG_r 同样多的段（按池中顺序排列）；Oracle 读题集自带的金标段落
（格式 "标题"\\n正文，按支撑顺序；与检索器无关，每个题次一次）。
RS 的种子：hkey("W1-1216-01-rs", 数据集, 题号 + "|" + 骨干 + "|" + 检索器) mod 2^32（hkey 与第 11.2 节相同）。
"""
from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

from k1probe.data import hkey
from steprag.config import P0_TOP_K, SHALLOW_K
from steprag.retrieval import Passage, baseline_context, build_pool

POOL_K = 20                  # 第 0 节：K = 20
QUESTION_K = 100             # D1：问题检索取前 100
QUESTION_TOPKS = (3, 5, 10, 20, 50, 100)
RETRIEVERS = ("bm25", "e5")
CONTEXTS = ("p0", "c8", "c")
RS_SALT = "W1-1216-01-rs"


def contexts(p0: Sequence[Passage], hits: Sequence[Passage]) -> Dict[str, List[Passage]]:
    if len(p0) > P0_TOP_K:
        raise ValueError(f"P0 多于 {P0_TOP_K} 段")
    return {"p0": list(p0), "c8": baseline_context(p0, hits, SHALLOW_K), "c": build_pool(p0, hits, POOL_K)}


def rs_seed(dataset: str, qid: str, backbone: str, retriever: str) -> int:
    return hkey(RS_SALT, dataset, f"{qid}|{backbone}|{retriever}") % (2 ** 32)


def rs_indices(n_pool: int, m: int, seed: int) -> List[int]:
    """从 0..n_pool−1 中无放回取 m 个，按池中顺序（升序）返回。"""
    if not 0 <= m <= n_pool:
        raise ValueError(f"随机子集的段数 {m} 不在 0..{n_pool} 之间")
    return sorted(random.Random(seed).sample(range(n_pool), m))


def oracle_texts(paragraphs: Sequence[Tuple[str, str]]) -> List[str]:
    """题集自带的金标段落（k1probe.data.gold_paragraphs 的结果）按 wiki-18 的格式写成段落正文。"""
    return [f'"{t}"\n{x}' for t, x in paragraphs]
