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


# ---------------------------------------------------------------- 第 0 步探针（bka_probe.py）用：按词切分的假分词器与读上下文的假模型
import re as _re

_WORD_RE = _re.compile(r"\n|[ \t]*[A-Za-z0-9_:']+|[ \t]*[^A-Za-z0-9_:'\s]|[ \t]+")
OUT_WORDS = ["<eos>", ".", "\n", " So", " the", " answer", " is", " Ann", " Bob", " Cat", " Dee", " Zed", " born", " in",
             " Paris", " Rome"]
NAMES = (" Ann", " Bob", " Cat", " Dee", " Zed")
CITIES = (" Paris", " Rome")


class WordTok:
    """按词切分：每个词（连同前导空格）、每个标点、每个换行各是一个 token；decode 直接拼接，与原文逐字相同。
    第 0 至 len(OUT_WORDS) − 1 号是假模型能写出的词（EOS = 0）；其余词在第一次出现时依次编号，只出现在提示里。"""

    eos_ids = frozenset({0})

    def __init__(self):
        self.vocab = list(OUT_WORDS)
        self.index = {w: i for i, w in enumerate(self.vocab)}

    def _id(self, w: str) -> int:
        if w not in self.index:
            self.index[w] = len(self.vocab)
            self.vocab.append(w)
        return self.index[w]

    def encode(self, text: str) -> List[int]:
        return [self._id(w) for w in _WORD_RE.findall(text)]

    def decode(self, toks: Sequence[int]) -> str:
        return "".join(self.vocab[t] for t in toks)

    def encode_pieces(self, pieces: Sequence[str]) -> List[int]:
        return self.encode("".join(pieces))

    def suffix_ids(self, suffix: str) -> List[int]:
        return self.encode(suffix)


def _count_word(text: str, word: str) -> int:
    return len(_re.findall(r"(?<![A-Za-z])" + _re.escape(word) + r"(?![A-Za-z])", text))


class ContextLM:
    """读上下文的假模型（供 ReferenceSession 使用）。在最后一个 “Answer:” 之后按位置写
    “<名字> is born in <城市>. So the answer is <城市>.\\n” 然后 EOS：名字取证据段落里出现最多的（问题里出现的另加分），
    城市取证据段落里出现最多的；证据段落里名字越多，模板词的置信度越低，段落里有问题中出现的名字（绑定）时越高
    （使不同分支、原段落与仿冒段落在每个位置上的概率都不同）。
    返回 OUT_WORDS 上的对数概率。"""

    TEMPLATE = {1: " is", 2: " born", 3: " in", 5: ".", 6: " So", 7: " the", 8: " answer", 9: " is", 11: ".", 12: "\n"}

    def __init__(self, tok: WordTok):
        self.tok = tok
        self.answer_id = tok.encode("Answer:")[0]
        self.wid = {w: i for i, w in enumerate(OUT_WORDS)}

    def __call__(self, ctx) -> List[float]:
        ctx = list(ctx)
        last = len(ctx) - 1 - ctx[::-1].index(self.answer_id)
        pos = len(ctx) - last - 1
        head = self.tok.decode(ctx[: last + 1])
        q_beg = head.rfind("\nQuestion:")
        question = head[q_beg:] if q_beg >= 0 else ""
        c_beg, c_end = head.rfind("\nContext:\n"), head.rfind("Answer in the same format")
        passage = head[c_beg:c_end] if 0 <= c_beg < c_end else ""
        names = {w: _count_word(passage, w.strip()) for w in NAMES}
        logits = [0.0] * len(OUT_WORDS)
        if pos == 0:
            for w in NAMES:
                logits[self.wid[w]] = 1.0 + 1.5 * names[w] + 1.0 * _count_word(question, w.strip())
        elif pos in (4, 10):
            for w in CITIES:
                logits[self.wid[w]] = 1.0 + 1.5 * _count_word(passage, w.strip())
        else:
            w = self.TEMPLATE.get(pos, "<eos>")
            bound = sum(1 for n in NAMES if names[n] and _count_word(question, n.strip()))
            logits[self.wid[w]] = (8.0 if w == "<eos>" else 5.0) - 0.25 * sum(names.values()) + 0.75 * bound
        m = max(logits)
        lse = m + math.log(sum(math.exp(x - m) for x in logits))
        return [x - lse for x in logits]
