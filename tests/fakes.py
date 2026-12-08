# -*- coding: utf-8 -*-
"""单元测试用的假分词器与按位置写好的假模型（纯 Python，只用 CPU）。"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence

EOS = 0
# 用多字母词：单个字母后的句号按冻结规则不算句末（视作姓名缩写）
VOCAB = ["<eos>", " Ann", " Bob", " Cat", ".", "\n", " So", " the", " answer", " is", " Xen", " Yan", "Question:",
         " 3", "5", " Dr", " Zed", " Wu", " Quo", " no"]
TOK = {s: i for i, s in enumerate(VOCAB)}
V = len(VOCAB)


def ids(*words: str) -> List[int]:
    return [TOK[w] for w in words]


class FakeTok:
    """decode 把 token 文字直接拼接（EOS 写成 "<eos>"）；答案后缀固定编码为 " So the answer is"。"""

    eos_ids = frozenset({EOS})

    def decode(self, toks: Sequence[int]) -> str:
        return "".join(VOCAB[t] for t in toks)

    def suffix_ids(self, suffix: str) -> List[int]:
        assert suffix == " So the answer is"
        return ids(" So", " the", " answer", " is")


class ScriptLM:
    """每行提示是单个 token（1000 + 行号）。第 r 行在“答案第 pos 个位置”想写 script[r](pos)，
    其概率为 conf[r]，其余 token 均分剩下的概率。与上下文内容无关，只看位置。"""

    def __init__(self, scripts: Dict[int, Callable[[int], int]], conf: Dict[int, float]):
        self.scripts = scripts
        self.conf = conf

    def row_of(self, ctx) -> int:
        return ctx[0] - 1000

    def prob(self, row: int, pos: int, t: int) -> float:
        want = self.scripts[row](pos)
        p = self.conf[row]
        return p if t == want else (1.0 - p) / (V - 1)

    def __call__(self, ctx) -> List[float]:
        row, pos = self.row_of(ctx), len(ctx) - 1
        return [math.log(self.prob(row, pos, t)) for t in range(V)]

    def expected_support(self, row: int, start: int, trial: Sequence[int]) -> float:
        return sum(math.log(self.prob(row, start + k, t)) - math.log(self.prob(0, start + k, t))
                   for k, t in enumerate(trial))


def seq_script(tokens: Sequence[int], after: int = EOS) -> Callable[[int], int]:
    toks = list(tokens)
    return lambda pos: toks[pos] if pos < len(toks) else after


def prompts(n_rows: int) -> List[List[int]]:
    return [[1000 + r] for r in range(n_rows)]
