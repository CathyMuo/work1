# -*- coding: utf-8 -*-
"""K2-mini（逐页隔离抽取 + 精确连接）的规则（指南第 15.3 节；W1-1217-05 实现；运行前写死，不得事后修改）。只用标准库。

  计划 Parse(q)   只看问题、不看任何段落的关系程序（15.3 (a)）：
                    #k = <问题中的实体> | <关系>      或      #k = #j | <关系>
                    Return: #k                        或      Return: <earlier|later|more|less> #i #j
  逐页抽取         每行只读 ② 的一段与关系集合 R（不给问题、不给草稿、不给其他段），写 "主语 | 关系 | 值" 或 NONE（(b)）
  跨度核验         由程序做（(c)）：关系 ∈ R；值非空、至多 12 词、规范化后是本段规范化全文的整词序列；主语是本段的
                   标题或实体，或本段全文的整词序列；一段至多留 2 × |R| 行（按输出顺序；完全相同的行只留一行）
  连接             按计划逐步求值（(d)）：候选行的值规范化后恰好一种才取，写法取 ② 中最靠前那一段的原文；
                   没有候选行记 no_row，两种以上记 ambiguous
  确定性算子       earlier / later 比日期，more / less 比数（(e)）；比不出记 undecidable
  输出与退回       每一步都有核验过的跨度且结果唯一时输出 "So the answer is <答案>."，否则不输出（(f)）
  k2cat            同一计划、同一核验与连接，只把抽取改为一次读整个 ②，行首写 [i]（(g)）
  k2free           k2 核验过的行按来源页写成上下文，交给读取器自由作答（(h)）

另有提示模板与示例文件的读法（15.4）：示例由 B 手写，用虚构的实体；读入时逐条核对（计划合乎文法、抽取行通过核验），
不合就报错。示例文件与模板的 SHA-256 登记在 demos/k2_demos.sha256.json，run 与 stats 都核对。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from k1probe.chains import contains_norm, entity_of, title_of
from steprag.text import normalize_answer

# ================================================================ 预先登记的数值（指南第 15.3 节，不得事后修改）
TASK = "W1-1217-05"
MAX_STEPS = 6                # 计划至多 6 步
MAX_CHAIN = 4                # 每条链至多 4 步（MuSiQue 至多 4 跳）
REL_MAX_WORDS = 6            # 关系 1–6 个词
VALUE_MAX_WORDS = 12         # 值至多 12 个词
ROWS_PER_RELATION = 2        # 一段至多留 2 × |R| 行
OPS_DATE = ("earlier", "later")
OPS_NUM = ("more", "less")
OPS = OPS_DATE + OPS_NUM
N_MAX = 21                   # ② 至多 21 段（金标至多 4 段 + 17 段难负例）
PLAN_MAX_TOKENS = 96
EXTRACT_MAX_TOKENS = 64
CAT_MAX_TOKENS = EXTRACT_MAX_TOKENS * N_MAX     # 1,344：与 k2 一题的抽取总上限相同（W1-1217-05 定，见 15.9）
NONE_LINE = "NONE"
PLAN_STOPS = ("\n\n", "\nQuestion:")
EXTRACT_STOPS = ("\n\n", "\nPassage:", "\nQuestion:")
CAT_STOPS = ("\n\n", "\nPassages:", "\nQuestion:")
FORBIDDEN_REL_CHARS = "|#;"

OUT_ANSWER, OUT_PLAN_INVALID, OUT_NO_ROW, OUT_AMBIGUOUS, OUT_UNDECIDABLE = (
    "answer", "plan_invalid", "no_row", "ambiguous", "undecidable")
OUTCOMES = (OUT_ANSWER, OUT_PLAN_INVALID, OUT_NO_ROW, OUT_AMBIGUOUS, OUT_UNDECIDABLE)
PLAN_REASONS = ("ok", "empty", "bad_line", "step_number", "too_many_steps", "bad_ref", "subject_not_in_question",
                "chain_too_long", "relation_chars", "relation_words", "after_return", "no_return", "return_ref",
                "op_not_chain_end", "op_same_chain", "op_same_head")
DROP_REASONS = ("relation", "value", "value_span", "subject", "duplicate", "cap", "index")

# ================================================================ 提示模板（随实现写定；SHA-256 登记，见 template_sha256）
# PLAN_HEAD 在格式试跑第 1 轮判 revise 后按 15.4 (c) 改过一次（W1-1217-06，登记见指南 15.4 (d)）：只依据第 1 轮的
# 格式计数，把文法写全（只写计划行、步号连续、一个 "|"、主语照抄问题、关系不含 | # ;、至多 6 步且每条链至多 4 步、
# 比较词只能是四个小写词及常见说法的对应、两个步号空格分隔且其后不写别的）。第 1 轮的写法见提交 6701b98。
# EXTRACT_HEAD、CAT_HEAD 与其余各段写法、停止串、token 上限都没有改。
PLAN_HEAD = ("Break the question into lookup steps. Write only the plan lines, with no explanation, note or answer. "
             "Each step is one line \"#k = subject | relation\", numbered #1, #2, #3 in order, with a single \"|\": "
             "the subject is an entity copied word for word from the question, or an earlier step \"#j\"; the "
             "relation is a short phrase of one to six words, without \"|\", \"#\" or \";\". Use at most six steps, "
             "and at most four in a chain where each step uses the one before. The last line is "
             "\"Return: #k\" to return the value of step k, or \"Return: earlier #i #j\" to compare the values of "
             "steps i and j and return the question entity whose value wins. The comparison word is exactly one of "
             "earlier, later, more and less, in lower case: earlier or later for dates (first or older: earlier; "
             "last, younger or more recent: later), more or less for numbers (larger, longer or higher: more; fewer, "
             "smaller or shorter: less). The two step numbers are separated by a space, and nothing follows them."
             "\n\n")
EXTRACT_HEAD = ("Copy from the passage the facts it states for the given relations, one per line as \"subject | "
                "relation | value\". The subject is the passage title or another entity named in the passage, the "
                "relation is one of the given relations, and the value is copied word for word from the passage. "
                "Write NONE if the passage states none of them.\n\n")
CAT_HEAD = ("Copy from the passages the facts they state for the given relations, one per line as \"[i] subject | "
            "relation | value\", where i is the number of the passage that states it. The subject is that passage's "
            "title or another entity named in it, the relation is one of the given relations, and the value is "
            "copied word for word from that passage. Write NONE if no passage states any of them.\n\n")
PLAN_Q, PLAN_TAIL = "Question:", "\nPlan:\n"
EXT_P, EXT_R, EXT_TAIL = "Passage:\n", "\nRelations: ", "\nRows:\n"
CAT_P, CAT_R = "Passages:\n", "Relations: "
REL_SEP = "; "
ROW_SEP = " | "


def template_sha256() -> str:
    obj = {"PLAN_HEAD": PLAN_HEAD, "EXTRACT_HEAD": EXTRACT_HEAD, "CAT_HEAD": CAT_HEAD, "PLAN_Q": PLAN_Q,
           "PLAN_TAIL": PLAN_TAIL, "EXT_P": EXT_P, "EXT_R": EXT_R, "EXT_TAIL": EXT_TAIL, "CAT_P": CAT_P, "CAT_R": CAT_R,
           "REL_SEP": REL_SEP, "ROW_SEP": ROW_SEP, "NONE_LINE": NONE_LINE, "PLAN_STOPS": PLAN_STOPS,
           "EXTRACT_STOPS": EXTRACT_STOPS, "CAT_STOPS": CAT_STOPS, "PLAN_MAX_TOKENS": PLAN_MAX_TOKENS,
           "EXTRACT_MAX_TOKENS": EXTRACT_MAX_TOKENS, "CAT_MAX_TOKENS": CAT_MAX_TOKENS}
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest()


# ================================================================ 计划（15.3 (a)）
_WB_L, _WB_R = r"(?<![^\W_])", r"(?![^\W_])"
_STEP = re.compile(r"^#(\d+)\s*=\s*(.*?)\s*\|\s*(.*?)\s*$")
_RET1 = re.compile(r"^Return:\s*#(\d+)\s*$")
_RET2 = re.compile(r"^Return:\s*(" + "|".join(OPS) + r")\s+#(\d+)\s+#(\d+)\s*$")
_REF = re.compile(r"^#(\d+)$")


@dataclass(frozen=True)
class Step:
    k: int
    subject: str                 # 计划里写的主语（问题实体的原文，或 "#j"）
    ref: Optional[int]           # 主语为 #j 时为 j
    relation: str
    head: int                    # 链头的步号
    depth: int                   # 链上第几步（链头为 1）


@dataclass(frozen=True)
class Plan:
    steps: Tuple[Step, ...]
    op: Optional[str]            # None：Return: #k
    ret: Tuple[int, ...]         # (k,) 或 (i, j)

    def relations(self) -> List[str]:
        """R：各步关系按首次出现的顺序去重（规范化后相同的算一种，写法取第一次出现的）。"""
        out, seen = [], set()
        for s in self.steps:
            n = normalize_answer(s.relation)
            if n not in seen:
                seen.add(n)
                out.append(s.relation)
        return out

    def needed(self) -> List[int]:
        """Return 用到的步及其祖先（按步号升序）；其余的步不求值。"""
        need, stack = set(), list(self.ret)
        while stack:
            k = stack.pop()
            if k in need:
                continue
            need.add(k)
            r = self.steps[k - 1].ref
            if r is not None:
                stack.append(r)
        return sorted(need)


def question_span(subject: str, question: str) -> Optional[str]:
    """subject 在问题里（不区分大小写、整词）第一次出现处的原文；不出现时为 None。"""
    s = str(subject).strip()
    if not s:
        return None
    m = re.search(_WB_L + re.escape(s) + _WB_R, str(question), flags=re.IGNORECASE)
    return question[m.start():m.end()] if m else None


def parse_plan(text: str, question: str) -> Tuple[Optional[Plan], str]:
    """解析计划；返回 (计划或 None, 原因)。原因为 PLAN_REASONS 之一（有效时为 "ok"）。空行忽略。"""
    lines = [ln.strip() for ln in str(text).split("\n")]
    lines = [ln for ln in lines if ln]
    if not lines:
        return None, "empty"
    steps: List[Step] = []
    ret: Optional[Tuple[Optional[str], Tuple[int, ...]]] = None
    for ln in lines:
        if ret is not None:
            return None, "after_return"
        m2, m1 = _RET2.match(ln), _RET1.match(ln)
        if m2:
            ret = (m2.group(1), (int(m2.group(2)), int(m2.group(3))))
            continue
        if m1:
            ret = (None, (int(m1.group(1)),))
            continue
        m = _STEP.match(ln)
        if not m:
            return None, "bad_line"
        k = int(m.group(1))
        if k != len(steps) + 1:
            return None, "step_number"
        if k > MAX_STEPS:
            return None, "too_many_steps"
        subj, rel = m.group(2).strip(), m.group(3).strip()
        rm = _REF.match(subj)
        if rm:
            j = int(rm.group(1))
            if not 1 <= j < k:
                return None, "bad_ref"
            parent = steps[j - 1]
            head, depth, ref = parent.head, parent.depth + 1, j
        else:
            if question_span(subj, question) is None:
                return None, "subject_not_in_question"
            head, depth, ref = k, 1, None
        if depth > MAX_CHAIN:
            return None, "chain_too_long"
        if any(c in rel for c in FORBIDDEN_REL_CHARS):
            return None, "relation_chars"
        if not 1 <= len(rel.split()) <= REL_MAX_WORDS or not normalize_answer(rel):
            return None, "relation_words"
        steps.append(Step(k=k, subject=subj, ref=ref, relation=rel, head=head, depth=depth))
    if ret is None:
        return None, "no_return"
    op, idx = ret
    if any(not 1 <= i <= len(steps) for i in idx):
        return None, "return_ref"
    if op is not None:
        i, j = idx
        if i == j:
            return None, "op_same_chain"
        used = {s.ref for s in steps if s.ref is not None}
        if i in used or j in used:
            return None, "op_not_chain_end"
        hi, hj = steps[i - 1].head, steps[j - 1].head
        if hi == hj:
            return None, "op_same_chain"
        if normalize_answer(steps[hi - 1].subject) == normalize_answer(steps[hj - 1].subject):
            return None, "op_same_head"
    return Plan(steps=tuple(steps), op=op, ret=tuple(idx)), "ok"


# ================================================================ 抽取行（15.3 (b)、(g)）与跨度核验（(c)）
@dataclass(frozen=True)
class Row:
    subject: str
    relation: str
    value: str
    sn: str                      # 规范化后的主语、关系、值
    rn: str
    vn: str


_NUMBERED = re.compile(r"^\[(\d+)\]\s*(.*)$")


def parse_rows(text: str, numbered: bool = False) -> Tuple[List[Tuple[Optional[int], str, str, str]], Dict[str, int]]:
    """把抽取输出拆成行。返回 ([(段号 i（从 1 起；numbered 为假时为 None）, 主语, 关系, 值)], 计数)。
    计数：n_lines（非空行）、n_none（NONE 行）、n_rows（合乎格式的三元组行）、n_bad（其余，即格式不合）。
    numbered 为真（k2cat）时，三元组行必须以 [i] 开头；NONE 行写不写 [i] 都算合乎格式。"""
    rows: List[Tuple[Optional[int], str, str, str]] = []
    c = {"n_lines": 0, "n_none": 0, "n_rows": 0, "n_bad": 0}
    for ln in str(text).split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        c["n_lines"] += 1
        i: Optional[int] = None
        rest = ln
        if numbered:
            m = _NUMBERED.match(ln)
            if m:
                i, rest = int(m.group(1)), m.group(2).strip()
        if rest == NONE_LINE:
            c["n_none"] += 1
            continue
        if numbered and i is None:
            c["n_bad"] += 1
            continue
        parts = [p.strip() for p in rest.split("|")]
        if len(parts) != 3 or not all(parts):
            c["n_bad"] += 1
            continue
        rows.append((i, parts[0], parts[1], parts[2]))
        c["n_rows"] += 1
    return rows, c


def verify_rows(rows: Sequence[Tuple[str, str, str]], passage: str, rel_norms: Sequence[str]
                ) -> Tuple[List[Row], Counter]:
    """一段的跨度核验（15.3 (c)）。rows：[(主语, 关系, 值)]，按输出顺序。返回（留下的行, 丢弃原因的计数）。"""
    title = title_of(passage)
    ent = entity_of(title)
    pnorm = normalize_answer(passage)
    names = {normalize_answer(x) for x in (title, ent) if x}
    rset = set(rel_norms)
    cap = ROWS_PER_RELATION * len(rset)
    kept: List[Row] = []
    seen = set()
    drop: Counter = Counter()
    for s, r, v in rows:
        rn = normalize_answer(r)
        if rn not in rset:
            drop["relation"] += 1
            continue
        vn = normalize_answer(v)
        if not vn or len(str(v).split()) > VALUE_MAX_WORDS:
            drop["value"] += 1
            continue
        if not contains_norm(pnorm, vn):
            drop["value_span"] += 1
            continue
        sn = normalize_answer(s)
        if not sn or not (sn in names or contains_norm(pnorm, sn)):
            drop["subject"] += 1
            continue
        key = (sn, rn, vn)
        if key in seen:
            drop["duplicate"] += 1
            continue
        if len(kept) >= cap:
            drop["cap"] += 1
            continue
        seen.add(key)
        kept.append(Row(subject=s, relation=r, value=v, sn=sn, rn=rn, vn=vn))
    return kept, drop


def verify_isolated(texts: Sequence[str], passages: Sequence[str], rels: Sequence[str]
                    ) -> Tuple[List[List[Row]], dict]:
    """k2：第 i 行抽取输出只对第 i 段核验。返回（每段留下的行, 计数）。"""
    if len(texts) != len(passages):
        raise ValueError("抽取行数与段数不同")
    rn = [normalize_answer(r) for r in rels]
    kept_all: List[List[Row]] = []
    tot = Counter()
    drop = Counter()
    for t, p in zip(texts, passages):
        rows, c = parse_rows(t, numbered=False)
        tot.update(c)
        kept, d = verify_rows([(s, r, v) for _, s, r, v in rows], p, rn)
        drop.update(d)
        kept_all.append(kept)
    return kept_all, _counts(tot, drop, kept_all)


def verify_concatenated(text: str, passages: Sequence[str], rels: Sequence[str]) -> Tuple[List[List[Row]], dict]:
    """k2cat：一行输出里的 [i] 行按第 i 段核验（规则同 verify_rows，每段各自封顶）；i 越界的行丢弃（index）。"""
    rn = [normalize_answer(r) for r in rels]
    rows, c = parse_rows(text, numbered=True)
    by: Dict[int, List[Tuple[str, str, str]]] = {}
    drop = Counter()
    for i, s, r, v in rows:
        if i is None or not 1 <= i <= len(passages):
            drop["index"] += 1
            continue
        by.setdefault(i - 1, []).append((s, r, v))
    kept_all: List[List[Row]] = []
    for k, p in enumerate(passages):
        kept, d = verify_rows(by.get(k, []), p, rn)
        drop.update(d)
        kept_all.append(kept)
    return kept_all, _counts(Counter(c), drop, kept_all)


def _counts(tot: Counter, drop: Counter, kept_all: Sequence[Sequence[Row]]) -> dict:
    out = {k: int(tot.get(k, 0)) for k in ("n_lines", "n_none", "n_rows", "n_bad")}
    out["n_kept"] = sum(len(x) for x in kept_all)
    out["dropped"] = {k: int(drop.get(k, 0)) for k in DROP_REASONS}
    out["kept_per_passage"] = [len(x) for x in kept_all]
    return out


# ================================================================ 连接（15.3 (d)）与确定性算子（(e)）
def subject_match(a_raw: str, a_norm: str, b_raw: str, b_norm: str) -> bool:
    """两边规范化后相同，或两边都去掉结尾的括号消歧（chains.entity_of）后再规范化，结果相同。"""
    if a_norm and a_norm == b_norm:
        return True
    ea, eb = entity_of(str(a_raw).strip()), entity_of(str(b_raw).strip())
    return bool(ea and eb) and normalize_answer(ea) == normalize_answer(eb) and bool(normalize_answer(ea))


MONTHS = {"january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4, "may": 5,
          "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
          "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12}
_MON = "(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?"
_D_M_Y = re.compile(r"(?<![\w])(\d{1,2})\s+" + _MON + r",?\s+(\d{3,4})(?![\w])", re.IGNORECASE)
_M_D_Y = re.compile(r"(?<![\w])" + _MON + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{3,4})(?![\w])", re.IGNORECASE)
_M_Y = re.compile(r"(?<![\w])" + _MON + r",?\s+(\d{3,4})(?![\w])", re.IGNORECASE)
_Y = re.compile(r"(?<![\w.,])(\d{3,4})(?![\w]|[.,]\d)")
_BC = re.compile(r"(?<![\w])(BC|BCE)(?![\w])", re.IGNORECASE)


def parse_date(value: str) -> Optional[Tuple[int, Optional[int], Optional[int]]]:
    """从值中取（年, 月, 日）。识别的写法依次为 "4 March 1945"、"March 4, 1945"、"March 1945"、"1945"
    （3–4 位年份）；取第一种能匹配的写法的第一处。含 BC / BCE 时不识别（返回 None）。"""
    v = str(value)
    if _BC.search(v):
        return None
    m = _D_M_Y.search(v)
    if m:
        d, mo, y = int(m.group(1)), MONTHS[m.group(2).lower()], int(m.group(3))
        return (y, mo, d) if 1 <= d <= 31 else (y, mo, None)
    m = _M_D_Y.search(v)
    if m:
        mo, d, y = MONTHS[m.group(1).lower()], int(m.group(2)), int(m.group(3))
        return (y, mo, d) if 1 <= d <= 31 else (y, mo, None)
    m = _M_Y.search(v)
    if m:
        return int(m.group(2)), MONTHS[m.group(1).lower()], None
    m = _Y.search(v)
    if m:
        return int(m.group(1)), None, None
    return None


def compare_dates(a, b) -> Optional[int]:
    """先比年；年相同时两边都有月才比月；月也相同时两边都有日才比日。比不出（含两边相同）返回 None。"""
    if a is None or b is None:
        return None
    if a[0] != b[0]:
        return -1 if a[0] < b[0] else 1
    if a[1] is None or b[1] is None:
        return None
    if a[1] != b[1]:
        return -1 if a[1] < b[1] else 1
    if a[2] is None or b[2] is None:
        return None
    if a[2] != b[2]:
        return -1 if a[2] < b[2] else 1
    return None


_NUM = re.compile(r"(?<![\w.])([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?:\s*(million|billion|thousand)(?![\w]))?",
                  re.IGNORECASE)
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}


def parse_number(value: str) -> Optional[float]:
    """值中的第一个数（允许千分位逗号与小数点；紧跟 thousand / million / billion 时乘上去）。取不到时为 None。"""
    m = _NUM.search(str(value))
    if not m:
        return None
    x = float(m.group(1).replace(",", ""))
    if m.group(2):
        x *= _SCALE[m.group(2).lower()]
    return x if math.isfinite(x) else None


def compare_numbers(a: Optional[float], b: Optional[float]) -> Optional[int]:
    if a is None or b is None or a == b:
        return None
    return -1 if a < b else 1


@dataclass
class Result:
    outcome: str                         # OUTCOMES 之一
    answer: Optional[str] = None         # 输出的答案（outcome 为 answer 时）
    step: Optional[int] = None           # no_row / ambiguous 出在哪一步
    values: Optional[Dict[int, str]] = None


def evaluate(plan: Optional[Plan], kept: Sequence[Sequence[Row]], question: str) -> Result:
    """按计划逐步求值（15.3 (d)–(f)）。kept：② 的各段（按 ② 的顺序）核验后留下的行。"""
    if plan is None:
        return Result(OUT_PLAN_INVALID)
    values: Dict[int, str] = {}
    for k in plan.needed():
        st = plan.steps[k - 1]
        s_raw = st.subject if st.ref is None else values[st.ref]
        s_norm = normalize_answer(s_raw)
        r_norm = normalize_answer(st.relation)
        cands = [row for rows in kept for row in rows
                 if row.rn == r_norm and subject_match(row.subject, row.sn, s_raw, s_norm)]
        if not cands:
            return Result(OUT_NO_ROW, step=k, values=values)
        if len({row.vn for row in cands}) > 1:
            return Result(OUT_AMBIGUOUS, step=k, values=values)
        values[k] = cands[0].value
    if plan.op is None:
        return Result(OUT_ANSWER, answer=values[plan.ret[0]], values=values)
    i, j = plan.ret
    if plan.op in OPS_DATE:
        c = compare_dates(parse_date(values[i]), parse_date(values[j]))
    else:
        c = compare_numbers(parse_number(values[i]), parse_number(values[j]))
    if c is None:
        return Result(OUT_UNDECIDABLE, values=values)
    first_wins = (c < 0) if plan.op in ("earlier", "less") else (c > 0)
    win = i if first_wins else j
    head = plan.steps[plan.steps[win - 1].head - 1]
    ans = question_span(head.subject, question)
    if ans is None:                      # parse_plan 已核对过，不会发生
        return Result(OUT_PLAN_INVALID, values=values)
    return Result(OUT_ANSWER, answer=ans, values=values)


def answer_text(answer: str) -> str:
    """k2 / k2cat 输出的写法：与读取器臂走同一个 score_all。"""
    return f"So the answer is {answer}."


def free_pieces(kept: Sequence[Sequence[Row]], passages: Sequence[str]) -> List[str]:
    """k2free 的“段”（15.3 (h)）：按来源页在 ② 中的顺序，每页一段，写成 "标题"\\n主语 | 关系 | 值（每条一行）。"""
    out = []
    for rows, p in zip(kept, passages):
        if not rows:
            continue
        t = title_of(p) or ""
        out.append(f'"{t}"\n' + "\n".join(ROW_SEP.join((r.subject, r.relation, r.value)) for r in rows))
    return out


def pieces_sha256(pieces: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(pieces), ensure_ascii=True).encode("ascii")).hexdigest()


# ================================================================ 提示（15.4 (b)）
def plan_block(question: str, plan_lines: Sequence[str]) -> str:
    return f"{PLAN_Q} {question}{PLAN_TAIL}" + "\n".join(plan_lines) + "\n\n"


def extract_block(passage: str, rels: Sequence[str], rows: Sequence[str]) -> str:
    return f"{EXT_P}{passage}{EXT_R}{REL_SEP.join(rels)}{EXT_TAIL}" + "\n".join(rows) + "\n\n"


def cat_docs(passages: Sequence[str]) -> str:
    """与 steprag.prompts.context_pieces 的写法相同：[i] 段落\\n。"""
    return "".join(f"[{i + 1}] {p}\n" for i, p in enumerate(passages))


def cat_block(passages: Sequence[str], rels: Sequence[str], rows: Sequence[str]) -> str:
    return f"{CAT_P}{cat_docs(passages)}{CAT_R}{REL_SEP.join(rels)}{EXT_TAIL}" + "\n".join(rows) + "\n\n"


def plan_pieces(demo: str, question: str) -> List[str]:
    return [demo, PLAN_Q, " " + str(question), PLAN_TAIL]


def extract_pieces(demo: str, passage: str, rels: Sequence[str]) -> List[str]:
    return [demo, EXT_P, str(passage), f"{EXT_R}{REL_SEP.join(rels)}{EXT_TAIL}"]


def cat_pieces(demo: str, passages: Sequence[str], rels: Sequence[str]) -> List[str]:
    return [demo, CAT_P, cat_docs(passages), f"{CAT_R}{REL_SEP.join(rels)}{EXT_TAIL}"]


# ================================================================ 示例文件（15.4 (a)）
class DemoError(ValueError):
    """示例文件不合规定（计划不合文法、抽取行通不过核验、字段缺失）。"""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, ValueError) as e:
        raise DemoError(f"读不到示例文件 {os.path.basename(path)}：{e}") from e
    if not isinstance(obj, dict):
        raise DemoError(f"示例文件 {os.path.basename(path)} 不是 JSON 对象")
    return obj


def load_plan_demo(path: str, dataset: str) -> str:
    """计划示例：{"datasets": {<数据集>: [{"question", "plan": [行]}]}}。每条都要合乎文法。返回 PLAN_HEAD + 示例块。"""
    obj = _load(path)
    cases = (obj.get("datasets") or {}).get(dataset)
    if not isinstance(cases, list) or not cases:
        raise DemoError(f"计划示例里没有 {dataset}")
    blocks = []
    for n, c in enumerate(cases):
        q, lines = c.get("question"), c.get("plan")
        if not isinstance(q, str) or not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
            raise DemoError(f"计划示例 {dataset}[{n}] 缺 question 或 plan")
        plan, why = parse_plan("\n".join(lines), q)
        if plan is None:
            raise DemoError(f"计划示例 {dataset}[{n}] 不合文法：{why}")
        blocks.append(plan_block(q, lines))
    return PLAN_HEAD + "".join(blocks)


def _check_rows(n_case: str, passages: Sequence[str], rels: Sequence[str], rows: Sequence[str], numbered: bool) -> None:
    text = "\n".join(rows)
    parsed, c = parse_rows(text, numbered=numbered)
    if c["n_bad"]:
        raise DemoError(f"抽取示例 {n_case} 有格式不合的行")
    if numbered:
        kept, cnt = verify_concatenated(text, passages, rels)
    else:
        kept, cnt = verify_isolated([text], passages, rels)
    if cnt["n_kept"] != c["n_rows"]:
        raise DemoError(f"抽取示例 {n_case} 有行通不过跨度核验：{cnt['dropped']}")


def load_extract_demo(path: str) -> Tuple[str, str]:
    """抽取示例：{"isolated": [{"passage", "relations", "rows"}], "concatenated": [{"passages", "relations", "rows"}]}。
    每条抽取行都要通过跨度核验。返回（逐页抽取的 EXTRACT_HEAD + 示例块, 拼接抽取的 CAT_HEAD + 示例块）。"""
    obj = _load(path)
    iso, cat = obj.get("isolated"), obj.get("concatenated")
    if not isinstance(iso, list) or not iso or not isinstance(cat, list) or not cat:
        raise DemoError("抽取示例要有 isolated 与 concatenated 两组")
    blocks = []
    for n, c in enumerate(iso):
        p, rels, rows = c.get("passage"), c.get("relations"), c.get("rows")
        if not isinstance(p, str) or not isinstance(rels, list) or not isinstance(rows, list) or not rows:
            raise DemoError(f"抽取示例 isolated[{n}] 缺字段")
        _check_rows(f"isolated[{n}]", [p], rels, rows, numbered=False)
        blocks.append(extract_block(p, rels, rows))
    cblocks = []
    for n, c in enumerate(cat):
        ps, rels, rows = c.get("passages"), c.get("relations"), c.get("rows")
        if not isinstance(ps, list) or not isinstance(rels, list) or not isinstance(rows, list) or not rows:
            raise DemoError(f"抽取示例 concatenated[{n}] 缺字段")
        _check_rows(f"concatenated[{n}]", ps, rels, rows, numbered=True)
        cblocks.append(cat_block(ps, rels, rows))
    return EXTRACT_HEAD + "".join(blocks), CAT_HEAD + "".join(cblocks)


REGISTRY = "k2_demos.sha256.json"
PLAN_FILE, EXTRACT_FILE = "k2_plan.json", "k2_extract.json"


def demo_hashes(demo_dir: str) -> Dict[str, str]:
    return {PLAN_FILE: sha256_file(os.path.join(demo_dir, PLAN_FILE)),
            EXTRACT_FILE: sha256_file(os.path.join(demo_dir, EXTRACT_FILE)), "templates": template_sha256()}


def registered_hashes(demo_dir: str) -> Dict[str, str]:
    obj = _load(os.path.join(demo_dir, REGISTRY))
    out = {k: obj.get(k) for k in (PLAN_FILE, EXTRACT_FILE, "templates")}
    if not all(isinstance(v, str) and len(v) == 64 for v in out.values()):
        raise DemoError(f"{REGISTRY} 缺登记的 SHA-256")
    return out
