# -*- coding: utf-8 -*-
"""提示（S1、S3）与逐段编码。

提示格式与对照臂相同（不套聊天模板）：
  闭卷：  示例 + "\\nQuestion:" + 问题 + "\\nAnswer:"
  带证据：示例 + "\\nContext:\\n" + "[1] 段落\\n[2] 段落\\n…" + "Answer in the same format as before.\\n"
          + "\\nQuestion:" + 问题 + "\\nAnswer:"
S3 的分支：b_0 是闭卷提示；b_i 是只带第 i 段证据的提示。示例部分各分支完全相同。

提示按“段”逐段编码（BOS 只保留在第一段），使示例部分的 token 在各分支之间逐个相同，
可以只编码一次、各分支共用。对每次编码都在开头加空格的 SentencePiece 分词器，
第二段起先在前面接一个换行哨兵再编码、然后去掉哨兵的 token（每次都核对）。
"""
from __future__ import annotations

import json
from typing import List, Sequence, Tuple

QUESTION_PIECE = "\nQuestion:"
ANSWER_PIECE = "\nAnswer:"
CONTEXT_INTRO = "\nContext:\n"
CONTEXT_OUTRO = "Answer in the same format as before.\n"


# ---------------------------------------------------------------- 示例
def demo_from_cases(cases: Sequence[dict]) -> str:
    """由示例条目拼出示例文本。每条：{"question", "cot"（字符串或字符串列表）, "answer"}，
    格式为 "Question: {question}\\nAnswer: {cot} So the answer is {answer}."，条目之间以换行连接。"""
    out = []
    for c in cases:
        cot = c.get("cot", "")
        if not isinstance(cot, str):
            cot = "".join(cot)
        out.append(f"Question: {c['question']}\nAnswer: {cot} So the answer is {c['answer']}.")
    return "\n".join(out)


def load_demo(path: str) -> str:
    """读取示例文件（JSON）：{"demo": "<完整示例文本>"} 或 {"cases": [...]}（见 demo_from_cases）。"""
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, dict) and isinstance(obj.get("demo"), str):
        return obj["demo"]
    if isinstance(obj, dict) and isinstance(obj.get("cases"), list):
        return demo_from_cases(obj["cases"])
    raise ValueError(f"示例文件格式不对（需要 demo 或 cases 字段）：{path}")


# ---------------------------------------------------------------- 提示的段
def closed_book_pieces(demo: str, question: str) -> List[str]:
    return [demo, QUESTION_PIECE, question, ANSWER_PIECE]


def context_pieces(demo: str, passages: Sequence[str], question: str) -> List[str]:
    docs = "".join(f"[{i + 1}] {p}\n" for i, p in enumerate(passages))
    return [demo, CONTEXT_INTRO, docs, CONTEXT_OUTRO, QUESTION_PIECE, question, ANSWER_PIECE]


def branch_pieces(demo: str, question: str, pool_texts: Sequence[str]) -> List[List[str]]:
    """S3：[b_0, b_1, …, b_N]。"""
    return [closed_book_pieces(demo, question)] + [context_pieces(demo, [t], question) for t in pool_texts]


# ---------------------------------------------------------------- 逐段编码
_PROBE = ("Question: Who is Y?", "\nAnswer:", " Y is X.")


def _plain_encode(tok, pieces: Sequence[str]) -> List[int]:
    ids: List[int] = []
    bos = getattr(tok, "bos_token_id", None)
    for k, piece in enumerate(pieces):
        t = list(tok.encode(piece))
        if k > 0 and bos is not None and t and t[0] == bos:
            t = t[1:]
        ids.extend(t)
    return ids


def plain_pieces_roundtrip(tok) -> bool:
    """逐段直接编码后能否解码回拼接后的原文（字节级 BPE 分词器为 True；每次编码都在开头加空格的
    SentencePiece 分词器为 False）。"""
    ok = getattr(tok, "_steprag_plain_ok", None)
    if ok is None:
        ids = _plain_encode(tok, _PROBE)
        ok = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) == "".join(_PROBE)
        try:
            tok._steprag_plain_ok = ok
        except Exception:  # noqa: BLE001
            pass
    return ok


def encode_pieces(tok, pieces: Sequence[str]) -> List[int]:
    """逐段编码；解码结果与拼接后的提示原文相同。"""
    if plain_pieces_roundtrip(tok):
        return _plain_encode(tok, pieces)
    base = list(tok.encode("\n", add_special_tokens=False))
    ids: List[int] = []
    for k, piece in enumerate(pieces):
        if k == 0:
            ids.extend(tok.encode(piece))
            continue
        full = list(tok.encode("\n" + piece, add_special_tokens=False))
        if full[: len(base)] != base:
            raise ValueError(f"换行哨兵与第 {k} 段合并了：{piece[:40]!r}")
        ids.extend(full[len(base):])
    return ids


def suffix_ids(tok, suffix: str) -> List[int]:
    """把一段接在已有文字后面的后缀按上下文编码（去掉前置字母 'a' 的 token）。"""
    base = list(tok.encode("a", add_special_tokens=False))
    full = list(tok.encode("a" + suffix, add_special_tokens=False))
    if full[: len(base)] == base:
        return full[len(base):]
    return list(tok.encode(suffix, add_special_tokens=False))


def common_prefix_len(seqs: Sequence[Sequence[int]]) -> int:
    """若干 token 序列的最长公共前缀长度。"""
    if not seqs:
        return 0
    n = min(len(s) for s in seqs)
    first = seqs[0]
    for i in range(n):
        x = first[i]
        if any(s[i] != x for s in seqs[1:]):
            return i
    return n


def describe_prompt_lengths(prompts: Sequence[Sequence[int]]) -> Tuple[int, int, int]:
    """(公共前缀长度, 最短提示长度, 最长提示长度)，供成本记录使用。"""
    if not prompts:
        return 0, 0, 0
    return common_prefix_len(prompts), min(len(p) for p in prompts), max(len(p) for p in prompts)
