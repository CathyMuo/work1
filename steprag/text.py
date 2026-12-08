# -*- coding: utf-8 -*-
"""纯字符串规则（只用标准库）：答案规范化与计分、答案抽取三口径、草稿查询、布尔题路由、
实体答案题与覆盖、断句。规则与对照臂共用，写死，不按测试题调整（S8）。
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .config import ANSWER_MARKER

# ================================================================ 规范化与计分
_PUNCT = frozenset(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_YES_NO = ("yes", "no", "noanswer")


def normalize_answer(s) -> str:
    """小写 → 去标点 → 去冠词 a/an/the → 合并空白（常用的 SQuAD 式规范化，顺序固定）。"""
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def em_f1(pred: str, golds: Iterable[str]) -> Tuple[int, float]:
    """对全部金标（含别名）取最大的 EM 与 token 级 F1。

    yes / no / noanswer 只与自己相同的金标比较（预测或金标是这三者之一、且两者不同则该金标记 0）。
    """
    golds = list(dict.fromkeys(str(g) for g in golds))
    if not golds:
        return 0, 0.0
    p = normalize_answer(pred)
    em = max(int(p == normalize_answer(g)) for g in golds)
    p_toks = p.split()
    best = 0.0
    for g in golds:
        gn = normalize_answer(g)
        if p in _YES_NO and p != gn:
            continue
        if gn in _YES_NO and p != gn:
            continue
        g_toks = gn.split()
        same = sum((Counter(p_toks) & Counter(g_toks)).values())
        if same == 0:
            continue
        precision, recall = same / len(p_toks), same / len(g_toks)
        best = max(best, 2 * precision * recall / (precision + recall))
    return em, best


def contains_answer(pred: str, golds: Iterable[str]) -> int:
    """包含式：某个规范化后的金标作为完整词序列出现在规范化后的预测里，记 1。"""
    p = " " + normalize_answer(pred) + " "
    for g in golds:
        gn = normalize_answer(g)
        if gn and (" " + gn + " ") in p:
            return 1
    return 0


# ================================================================ 答案抽取三口径
SPLIT_WORDS = ("Question:", "#10000000", "Note:")
CONVENTIONS = ("strict", "strict_line", "legacy")

_DATASET_KIND = {
    "2wikimultihopqa": "wiki2", "2wiki": "wiki2",
    "hotpotqa": "span", "musique": "span",
    "iirc": "iirc",
    "strategyqa": "bool",
}


def dataset_kind(name: str) -> str:
    """数据集的抽取类型：wiki2 / span / iirc / bool；未登记的数据集按 span 处理。"""
    return _DATASET_KIND.get(str(name).strip().lower(), "span")


def legacy_cut(text: str) -> str:
    """在 SPLIT_WORDS 首次出现处截断（出现在开头的不截）。"""
    for w in SPLIT_WORDS:
        pos = text.find(w)
        if pos > 0:
            text = text[:pos]
    return text


def tail_after_marker(text: str, dataset: str) -> str:
    """逐数据集的旧抽取器：取第一个答案标记之后（跳过紧随的一个字符）的文字，再去掉结尾标记。

    没有答案标记时：wiki2 类返回原文，其余返回空串。bool 类按标记后前 3 个字符判 yes / no。
    结尾依次去掉 ``</s>``、``<|endoftext|>``、句点（iirc 类在句点前还去掉换行），每种只去一次。
    """
    kind = dataset_kind(dataset)
    if ANSWER_MARKER not in text:
        return text if kind == "wiki2" else ""
    pred = text[text.find(ANSWER_MARKER) + len(ANSWER_MARKER) + 1:]
    if kind == "bool":
        return "yes" if pred[0:3].lower() == "yes" else "no"
    suffixes = ("</s>", "<|endoftext|>", "\n", ".") if kind == "iirc" else ("</s>", "<|endoftext|>", ".")
    for suf in suffixes:
        if pred.endswith(suf):
            pred = pred[: len(pred) - len(suf)]
    return pred


def extract_answer(text: str, convention: str, dataset: str) -> str:
    """答案抽取三口径。

    * strict      ：先按 SPLIT_WORDS 截断；没有答案标记则为空；否则取标记之后的全部文字。
    * strict_line ：同 strict，但答案只取到标记之后的第一个换行为止（再去掉行尾空白）。
    * legacy      ：不截断，直接用旧抽取器（wiki2 类无标记时返回原文）。
    """
    if convention == "legacy":
        return tail_after_marker(text, dataset)
    if convention not in ("strict", "strict_line"):
        raise ValueError(f"未知抽取口径：{convention}")
    text = legacy_cut(text)
    if ANSWER_MARKER not in text:
        return ""
    if convention == "strict_line":
        beg = text.find(ANSWER_MARKER) + len(ANSWER_MARKER) + 1
        nl = text.find("\n", beg)
        if nl >= 0:
            text = text[:nl]
        text = text.rstrip()
    return tail_after_marker(text, dataset)


def score_prediction(pred: str, golds: Sequence[str], dataset: str) -> Dict[str, float]:
    em, f1 = em_f1(pred, golds)
    correct = int(em == 1) if dataset_kind(dataset) == "bool" else int(f1 >= 0.5)
    return {"em": em, "f1": f1, "contain": contains_answer(pred, golds), "correct": correct}


def score_all(text: str, golds: Sequence[str], dataset: str) -> Dict[str, Dict[str, float]]:
    """三种抽取口径各自的 EM、F1、包含式与是否答对；同时给出抽到的答案。"""
    out = {}
    for conv in CONVENTIONS:
        pred = extract_answer(text, conv, dataset)
        row = score_prediction(pred, golds, dataset)
        row["pred"] = pred
        out[conv] = row
    return out


# ================================================================ 草稿查询（与两遍流程基线相同的冻结函数）
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_TRAILING_CONNECTIVE = re.compile(r"\b(So|Thus|Therefore),?\s*$")
DRAFT_MIN_CHARS = 12         # 草稿正文句至少 12 个字符
DRAFT_MAX_SENTENCES = 4      # 至多取前 4 句


def split_sentences(text: str) -> List[str]:
    return [s for s in _SENT_SPLIT.split(text.strip()) if s]


def draft_body_sentences(draft: str) -> List[str]:
    """草稿正文句：答案标记之前的文字，去掉结尾的 So / Thus / Therefore，按句末标点切句，
    丢掉不足 12 个字符的句子，至多取前 4 句。"""
    body = draft[: draft.find(ANSWER_MARKER)] if ANSWER_MARKER in draft else draft
    body = _TRAILING_CONNECTIVE.sub("", body.strip())
    sents = [s.strip() for s in split_sentences(body) if len(s.strip()) >= DRAFT_MIN_CHARS]
    return sents[:DRAFT_MAX_SENTENCES]


def draft_query(draft: str) -> str:
    """S2 的草稿查询：正文句以一个空格连接，不带问题。为空时不检索（池子只剩 P0）。"""
    return " ".join(draft_body_sentences(draft))


# ================================================================ 布尔题路由（冻结）
AUX_VERBS = ("is", "are", "was", "were", "do", "does", "did", "can", "could", "would", "should", "has", "have",
             "had", "will", "might", "may", "must", "shall")
_WH = re.compile(r"\b(what|which|who|whom|whose|when|where|why|how)\b", re.I)


def routes_to_closed_book(question: str) -> bool:
    """首词是助动词，或全句没有疑问词时，判为布尔题，交给闭卷答案（S1；与两遍流程基线相同）。"""
    words = question.strip().split()
    first_aux = bool(words) and words[0].lower().strip("\"'(") in AUX_VERBS
    return first_aux or not _WH.search(question)


# ================================================================ 实体答案题与覆盖
def entity_answer(answer: str, question: str) -> Optional[str]:
    """实体答案题返回规范化答案：不是 yes / no / 空，且不出现在问题里；否则返回 None。"""
    a = normalize_answer(answer)
    if a in ("yes", "no", ""):
        return None
    if a in normalize_answer(question):
        return None
    return a


def answer_in_passages(answer_norm: str, passages: Iterable[str]) -> bool:
    """覆盖：规范化答案是某段规范化正文的子串。"""
    return any(answer_norm in normalize_answer(p) for p in passages if p)


# ================================================================ 断句（S4 / S6 的“句末”，写死）
# 句末只有三种：句号、换行、答案标记；另有 EOS（与对照臂相同，结束整个答案）。
END_PERIOD = "period"        # 句号，且下一个 token 以空白开头（或是 EOS）
END_NEWLINE = "newline"      # 本 token 含换行
END_MARKER = "marker"        # 本 token 使答案标记首次完整出现
END_EOS = "eos"
END_BUDGET = "budget"        # 答案 token 用完（不是句末，只是停止）

_ABBREV = frozenset({"mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "inc", "co", "ltd", "vs", "no",
                     "gen", "col", "lt", "sgt", "capt", "gov", "rev", "mt", "ft", "u.s", "u.k", "e.g",
                     "i.e", "etc", "jan", "feb", "aug", "sept", "oct", "nov", "dec"})
_FULL_STOP = re.compile(r"\.[\"')\]]*$")
_CLOSERS = re.compile(r"[\"')\]]*$")


def ends_with_full_stop(text: str) -> bool:
    """文字（去掉结尾空白后）以句号结尾（句号后可跟引号或右括号），且句号前的词不是常见缩写或单个字母。"""
    t = text.rstrip()
    if not t or not _FULL_STOP.search(t):
        return False
    body = _CLOSERS.sub("", t)[:-1]
    words = body.split()
    last = words[-1].strip("(\"'").lower() if words else ""
    if last in _ABBREV or (len(last) == 1 and last.isalpha()):
        return False
    return True


class SentenceCutter:
    """逐 token 判定一句是否结束。

    ``feed(piece, is_eos)`` 返回 ``(include, end)``：
      * include 为 False：上一个 token 以句号结尾，而本 token 以空白开头（或是 EOS），所以句子在上一个
        token 处已经结束，本 token 不属于本句（end = period）。小数点（“3.5”）因此不会断句。
      * end 为 None：句子还没结束。
    ``piece`` 是该 token 在上下文中解码出的文字。
    """

    def __init__(self, marker_in_prefix: bool, prefix_tail: str = ""):
        self.marker_in_prefix = bool(marker_in_prefix)
        self.prefix_tail = prefix_tail
        self.text = ""
        self.pending = False

    def feed(self, piece: str, is_eos: bool) -> Tuple[bool, Optional[str]]:
        if self.pending and (is_eos or piece == "" or piece[:1].isspace()):
            return False, END_PERIOD
        self.pending = False
        if is_eos:
            return True, END_EOS
        self.text += piece
        if "\n" in piece:
            return True, END_NEWLINE
        if not self.marker_in_prefix and ANSWER_MARKER in (self.prefix_tail + self.text):
            return True, END_MARKER
        if ends_with_full_stop(self.text):
            self.pending = True
        return True, None
