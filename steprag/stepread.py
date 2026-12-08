# -*- coding: utf-8 -*-
"""StepRead：并行择证读取（方法规则 S1–S8）。

    S1 草稿：P0 = BM25 前 3(q)；d = Single(q, P0)。布尔题按冻结路由交给闭卷答案。
    S2 池子：C = P0 ∪ BM25 前 K(草稿查询)（不带问题；去重，保留名次，P0 在前）；N = |C| ≤ K + 3。
    S3 分支：b_0 = [示例, 问题]；b_i = [示例, c_i, 问题]，i = 1..N。
    S4 试写：每句开始时，每条分支在共同的已写前缀之后贪心写至多 L = 12 个 token（写到句末就提前停）。
    S5 择证：a_i = Σ_t [log P(t | b_i, 前缀) − log P(t | b_0, 前缀)]，t 取分支 i 自己的试写；
             i* = argmax a_i；平局取池中名次靠前者；若 max a_i ≤ 0，由 b_0 落笔。
    S6 落笔：分支 i* 接着自己的试写贪心写到句末（句号、换行或答案标记）；整句追加到所有分支的已写前缀；
             记下（这一句，段落 i*）。
    S7 终止：写出答案行（"So the answer is …"），或答案部分达到 192 个 token（另留 20 个 token 收尾）。
    S8 不训练；K、L、断句、平局、闭卷回退全部写死。

与对照臂相同的两条停止规则也照用：遇 EOS 结束；已写文字出现停止串 "\\nQuestion:" 时在其前截断并结束。
写到上限（或因上述原因结束）而仍没有答案标记时，接上 " So the answer is"，再按 S4–S6 写至多 20 个 token
收尾，遇换行或 "Question:" 截断。
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .config import (ANSWER_MARKER, ANSWER_MAX_TOKENS, FINAL_SUFFIX, FINAL_TOKENS, P0_TOP_K, STOP_STRING,
                     TRIAL_TOKENS)
from .lm import BranchSession
from .prompts import branch_pieces, closed_book_pieces, context_pieces
from .retrieval import Passage, Retriever, build_pool
from .text import END_BUDGET, END_EOS, SentenceCutter, draft_query, routes_to_closed_book

_CTX_TOKENS = 16      # 解码单个 token 的文字时向前带的已落笔 token 数
_TAIL_CHARS = 64      # 检测答案标记是否跨界时带上的已落笔文字字符数


# ================================================================ S5：支持度与择证
def support(own_logprobs: Sequence[float], base_logprobs: Sequence[float]) -> float:
    """a_i = Σ_t [log P(t | b_i, 前缀) − log P(t | b_0, 前缀)]，两列逐 token 对齐。"""
    if len(own_logprobs) != len(base_logprobs):
        raise ValueError("试写的两列对数概率长度不一致")
    return float(sum(o - b for o, b in zip(own_logprobs, base_logprobs)))


def select_branch(supports: Sequence[float]) -> int:
    """``supports[j]`` 是池中第 j + 1 段的支持度 a_{j+1}。返回落笔分支 i*（1..N）；
    平局取名次靠前者；若最大值 ≤ 0（或池子为空），返回 0，即由闭卷分支 b_0 落笔。"""
    if not supports:
        return 0
    best = max(supports)
    if best <= 0:
        return 0
    return list(supports).index(best) + 1


# ================================================================ 一句话的试写、择证与落笔
class _Writer:
    """一条分支在当前这一句里写下的 token 与断句状态。"""

    def __init__(self, tok, ctx_ids: Sequence[int], marker_in_prefix: bool, prefix_tail: str):
        self.tok = tok
        self.ctx = list(ctx_ids)
        self.ids: List[int] = []
        self.cur = tok.decode(self.ctx)
        self.base_len = len(self.cur)
        self.cutter = SentenceCutter(marker_in_prefix, prefix_tail)
        self.end: Optional[str] = None

    def offer(self, t: int, is_eos: bool) -> bool:
        """把 token t 交给断句规则；属于本句就收下并返回 True。"""
        if is_eos:
            piece, after = "", self.cur
        else:
            after = self.tok.decode(self.ctx + self.ids + [t])
            piece = after[len(self.cur):] if after.startswith(self.cur) else self.tok.decode([t])
        include, end = self.cutter.feed(piece, is_eos)
        if include:
            self.ids.append(int(t))
            self.cur = after
        self.end = end
        return include

    def text(self) -> str:
        return self.cur[self.base_len:]


@dataclass
class RoundRecord:
    winner: int                    # 0 = 闭卷分支；i = 池中第 i 段
    tokens: List[int]              # 落笔的 token（不含 EOS）
    text: str
    end: str                       # period / newline / marker / eos / budget
    trial_len: int                 # 胜者试写的长度
    supports: List[float]          # a_1..a_N
    phase: str = "body"            # body = 正文与答案行；final = 收尾
    trials: Optional[List[List[int]]] = None       # 调试：各分支的试写
    own: Optional[List[List[float]]] = None        # 调试：各分支自己的逐 token 对数概率
    base: Optional[List[List[float]]] = None       # 调试：b_0 下的逐 token 对数概率（第 1..N 行）
    committed_before: int = 0      # 本句之前已落笔的 token 数

    @property
    def eos(self) -> bool:
        return self.end == END_EOS


def _round(sess: BranchSession, tok, first: Tuple[List[int], List[float]], committed: Sequence[int], *,
           L: int, budget: int, phase: str, record: bool) -> RoundRecord:
    """一句话：S4 试写 → S5 择证 → S6 落笔（只决定 token，不改会话的已落笔状态）。"""
    first_t, first_lp = first
    R = len(first_t)
    text_before = tok.decode(list(committed))
    marker_in_prefix = ANSWER_MARKER in text_before
    tail = text_before[-_TAIL_CHARS:]
    ctx = list(committed)[-_CTX_TOKENS:]
    eos_ids = tok.eos_ids
    L = max(1, min(int(L), int(budget)))

    # ---- S4 试写：所有分支一起逐步贪心前进
    writers = [_Writer(tok, ctx, marker_in_prefix, tail) for _ in range(R)]
    own: List[List[float]] = [[] for _ in range(R)]
    active = [True] * R
    cur_t, cur_lp = list(first_t), list(first_lp)
    while True:
        for r in range(R):
            if not active[r]:
                continue
            t = int(cur_t[r])
            if writers[r].offer(t, t in eos_ids):
                own[r].append(float(cur_lp[r]))
            if writers[r].end is not None or len(writers[r].ids) >= L:
                active[r] = False
        if not any(active):
            break
        feed = [writers[r].ids[-1] if active[r] else 0 for r in range(R)]
        cur_t, cur_lp = sess.trial_step(feed, active)
    sess.rollback()
    trials = [list(w.ids) for w in writers]

    # ---- S5 择证
    base: List[List[float]] = []
    if R > 1:
        base = sess.score(0, trials[1:])
        supports = [support(own[i], base[i - 1]) for i in range(1, R)]
    else:
        supports = []
    w = select_branch(supports)

    # ---- S6 落笔：胜者接着自己的试写贪心写到句末
    wr = writers[w]
    if wr.end is None and len(wr.ids) < budget:
        t, _ = sess.fork(w, wr.ids)
        while True:
            wr.offer(int(t), int(t) in eos_ids)
            if wr.end is not None or len(wr.ids) >= budget:
                break
            t, _ = sess.fork_step(int(t))
    if wr.end is None:
        wr.end = END_BUDGET
    tokens = wr.ids[:-1] if wr.end == END_EOS else list(wr.ids)
    text = tok.decode(ctx + tokens)[len(tok.decode(ctx)):] if tokens else ""
    rec = RoundRecord(winner=w, tokens=tokens, text=text, end=wr.end, trial_len=len(trials[w]),
                      supports=supports, phase=phase, committed_before=len(committed))
    if record:
        rec.trials, rec.own, rec.base = trials, own, base
    return rec


# ================================================================ 截断
def trim_at(tok, ids: Sequence[int], marker: str) -> List[int]:
    """只保留文字在 ``marker`` 首次出现位置之前结束的 token（与对照臂的截断方式相同）。"""
    ids = list(ids)
    text = tok.decode(ids)
    cut = text.find(marker)
    if cut < 0:
        return ids
    keep = 0
    for i in range(1, len(ids) + 1):
        if len(tok.decode(ids[:i])) <= cut:
            keep = i
        else:
            break
    return ids[:keep]


# ================================================================ S4–S7：整段解码
@dataclass
class StepReadOutput:
    prediction: str
    answer_ids: List[int]
    rounds: List[RoundRecord]
    stop_reason: str
    finalized: bool
    sync_ok: bool
    sync_errors: List[str] = field(default_factory=list)


def _check_sync(sess: BranchSession, prompt_lens: Sequence[int], n_committed: int, where: str,
                errors: List[str]) -> None:
    got = sess.committed_lengths()
    want = [p + n_committed for p in prompt_lens]
    if list(got) != want:
        errors.append(f"{where}: 各行已落笔长度 {got[:4]}… 与期望 {want[:4]}… 不一致")


def generate_stepread(sess: BranchSession, tok, prompts: Sequence[Sequence[int]], *,
                      trial_tokens: int = TRIAL_TOKENS, max_tokens: int = ANSWER_MAX_TOKENS,
                      final_tokens: int = FINAL_TOKENS, record: bool = False) -> StepReadOutput:
    """对一道题的 N + 1 条分支（第 0 条为闭卷分支）按 S4–S7 解码。"""
    prompt_lens = [len(p) for p in prompts]
    first = sess.open(prompts)
    committed: List[int] = []
    rounds: List[RoundRecord] = []
    errors: List[str] = []
    stop = "max_tokens"
    while True:
        budget = max_tokens - len(committed)
        if budget <= 0:
            stop = "max_tokens"
            break
        marker_before = ANSWER_MARKER in tok.decode(committed)
        rd = _round(sess, tok, first, committed, L=trial_tokens, budget=budget, phase="body", record=record)
        rounds.append(rd)
        if rd.tokens:
            first = sess.commit(rd.tokens)
            committed.extend(rd.tokens)
            _check_sync(sess, prompt_lens, len(committed), f"第 {len(rounds)} 句", errors)
        text = tok.decode(committed)
        if STOP_STRING in text:
            committed = trim_at(tok, committed, STOP_STRING)
            first = sess.truncate(len(committed))
            stop = "stop_string"
            break
        if rd.eos:
            stop = "eos"
            break
        if marker_before:          # 答案标记之后的这一句（答案行）已写完
            stop = "answer"
            break
        if rd.end == END_BUDGET:
            stop = "max_tokens"
            break

    finalized = False
    if ANSWER_MARKER not in tok.decode(committed) and final_tokens > 0:
        finalized = True
        suf = list(tok.suffix_ids(FINAL_SUFFIX))
        first = sess.commit(suf)
        committed.extend(suf)
        rd = _round(sess, tok, first, committed, L=min(trial_tokens, final_tokens), budget=final_tokens,
                    phase="final", record=record)
        rounds.append(rd)
        tail = rd.tokens
        tail_text = tok.decode(tail)
        if "\n" in tail_text or "Question:" in tail_text:
            tail = trim_at(tok, tail, "\n" if "\n" in tail_text else "Question:")
        rd.tokens = list(tail)
        committed.extend(tail)
    prediction = tok.decode(committed).strip()
    return StepReadOutput(prediction=prediction, answer_ids=committed, rounds=rounds, stop_reason=stop,
                          finalized=finalized, sync_ok=not errors, sync_errors=errors)


# ================================================================ 普通贪心生成（草稿 Single 与闭卷答案）
@dataclass
class PlainOutput:
    prediction: str
    answer_ids: List[int]
    stop_reason: str
    finalized: bool


def generate_plain(sess: BranchSession, tok, prompt: Sequence[int], *, max_tokens: int = ANSWER_MAX_TOKENS,
                   final_tokens: int = FINAL_TOKENS) -> PlainOutput:
    """单条提示的贪心生成，停止与收尾规则与对照臂相同：至多 192 个 token；遇 EOS 停；出现停止串时在其前
    截断并停；没有答案标记时接上 " So the answer is" 再写至多 20 个 token，遇换行或 "Question:" 截断。"""
    nt, _ = sess.open([prompt])
    t = nt[0]
    ids: List[int] = []
    stop = "max_tokens"
    while True:
        if len(ids) >= max_tokens:
            stop = "max_tokens"
            break
        if t in tok.eos_ids:
            stop = "eos"
            break
        ids.append(int(t))
        if STOP_STRING in tok.decode(ids):
            ids = trim_at(tok, ids, STOP_STRING)
            sess.truncate(len(ids))
            stop = "stop_string"
            break
        nt, _ = sess.commit([t])
        t = nt[0]
    finalized = False
    if ANSWER_MARKER not in tok.decode(ids) and final_tokens > 0:
        finalized = True
        if stop == "eos":
            sess.truncate(len(ids))
        suf = list(tok.suffix_ids(FINAL_SUFFIX))
        nt, _ = sess.commit(suf)
        t = nt[0]
        extra: List[int] = []
        for _ in range(final_tokens):
            if t in tok.eos_ids:
                break
            extra.append(int(t))
            tail = tok.decode(extra)
            if "\n" in tail or "Question:" in tail:
                extra = trim_at(tok, extra, "\n" if "\n" in tail else "Question:")
                break
            nt, _ = sess.commit([t])
            t = nt[0]
        ids = ids + suf + extra
    return PlainOutput(prediction=tok.decode(ids).strip(), answer_ids=ids, stop_reason=stop, finalized=finalized)


# ================================================================ S1–S2 + 解码：一道题
@dataclass
class QuestionResult:
    qid: str
    routed: bool
    prediction: str
    draft: str = ""
    draft_query: str = ""
    K: int = 0
    pool_ids: List[str] = field(default_factory=list)
    p0_ids: List[str] = field(default_factory=list)
    sentences: List[Dict] = field(default_factory=list)
    stop_reason: str = ""
    finalized: bool = False
    sync_ok: bool = True
    seconds: Dict[str, float] = field(default_factory=dict)
    stats: Dict[str, float] = field(default_factory=dict)
    debug: Optional[Dict] = None

    def to_json(self) -> Dict:
        d = asdict(self)
        if d.get("debug") is None:
            d.pop("debug", None)
        return d


def _stats_delta(after: Dict[str, float], before: Dict[str, float]) -> Dict[str, float]:
    return {k: float(after.get(k, 0.0)) - float(before.get(k, 0.0)) for k in after}


def run_question(qid: str, question: str, *, demo: str, retriever: Retriever, sess: BranchSession, tok, K: int,
                 draft: Optional[str] = None, closed_book: Optional[str] = None, record: bool = False,
                 p0: Optional[List[Passage]] = None) -> QuestionResult:
    """S1–S7。``draft`` / ``closed_book`` 给出时直接复用（不再生成）；``p0`` 给出时不再检索 P0。
    ``seconds`` 里的生成时间已同步设备，不含检索时间。"""
    res = QuestionResult(qid=str(qid), routed=routes_to_closed_book(question), prediction="", K=int(K))
    stats0 = dict(getattr(sess, "stats", {}))
    if res.routed:
        if closed_book is None:
            sess.sync()
            t0 = time.perf_counter()
            out = generate_plain(sess, tok, tok.encode_pieces(closed_book_pieces(demo, question)))
            sess.sync()
            res.seconds["closed_book"] = time.perf_counter() - t0
            closed_book = out.prediction
            res.stop_reason = out.stop_reason
            res.finalized = out.finalized
        res.prediction = closed_book
        res.stats = _stats_delta(getattr(sess, "stats", {}), stats0)
        return res

    t0 = time.perf_counter()
    if p0 is None:
        p0 = retriever.search(question, P0_TOP_K)
    res.seconds["retrieval"] = time.perf_counter() - t0
    res.p0_ids = [p.pid for p in p0]
    if draft is None:
        sess.sync()
        t0 = time.perf_counter()
        out = generate_plain(sess, tok, tok.encode_pieces(context_pieces(demo, [p.text for p in p0], question)))
        sess.sync()
        res.seconds["draft"] = time.perf_counter() - t0
        draft = out.prediction
    res.draft = draft
    res.draft_query = draft_query(draft)
    t0 = time.perf_counter()
    hits = retriever.search(res.draft_query, int(K)) if res.draft_query else []
    res.seconds["retrieval"] += time.perf_counter() - t0
    pool = build_pool(p0, hits, int(K))
    res.pool_ids = [p.pid for p in pool]

    prompts = [tok.encode_pieces(pc) for pc in branch_pieces(demo, question, [p.text for p in pool])]
    sess.sync()
    t0 = time.perf_counter()
    out = generate_stepread(sess, tok, prompts, record=record)
    sess.sync()
    res.seconds["stepread"] = time.perf_counter() - t0
    res.prediction = out.prediction
    res.stop_reason = out.stop_reason
    res.finalized = out.finalized
    res.sync_ok = out.sync_ok
    for rd in out.rounds:
        res.sentences.append({
            "text": rd.text, "branch": rd.winner,
            "passage_id": pool[rd.winner - 1].pid if rd.winner > 0 else None,
            "support": rd.supports[rd.winner - 1] if rd.winner > 0 else 0.0,
            "max_support": max(rd.supports) if rd.supports else 0.0,
            "end": rd.end, "trial_len": rd.trial_len, "n_tokens": len(rd.tokens), "phase": rd.phase,
        })
    res.stats = _stats_delta(getattr(sess, "stats", {}), stats0)
    if record:
        res.debug = {"prompts": [list(p) for p in prompts], "sync_errors": out.sync_errors,
                     "rounds": [asdict(rd) for rd in out.rounds]}
    return res
