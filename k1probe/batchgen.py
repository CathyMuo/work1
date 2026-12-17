# -*- coding: utf-8 -*-
"""成批生成（J1 用）：多条互不相干的提示一起解码，每一行的停止与收尾规则与 steprag.stepread.generate_plain 相同。

  * 至多 192 个 token；遇 EOS 停；已写文字出现停止串 "\\nQuestion:" 时在其前截断并停；
  * 写完仍没有答案标记时，接上 " So the answer is"，再写至多 20 个 token，遇换行或 "Question:" 截断；
  * 结果文字 = 解码后去掉首尾空白（与 generate_plain 的 prediction 相同）。

实现只用 BranchSession 的 open / trial_step（各行一起前进，已停的行置为非活动）。参考实现 ReferenceSession 上逐行结果与
generate_plain 完全相同（单测核对）；GPU 上用 HFBranchSession，数值与逐题单行解码只差浮点误差。所有 J1 的臂都用本函数，
彼此可比。

温度采样（只用于“同调用数自洽”臂）：会话实现 ``set_sampling(temperatures, seeds, salt)`` 时，温度大于 0 的行按
Gumbel-max 从 softmax(logits / T) 抽样，每行用自己的随机数发生器（种子 = 该行的 seed，收尾阶段另加 salt），所以
抽样结果与同批的其他行、与分块方式无关。温度为 0 的行仍取原始 logits 的 argmax。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from steprag.config import ANSWER_MARKER, ANSWER_MAX_TOKENS, FINAL_SUFFIX, FINAL_TOKENS, STOP_STRING
from steprag.lm import HFBranchSession, ReferenceSession, _argmax
from steprag.stepread import trim_at

FINAL_SALT = 1_000_003       # 收尾阶段的种子偏移（与正文阶段错开）


@dataclass
class GenOut:
    text: str
    ids: List[int]
    stop_reason: str
    finalized: bool
    n_tokens: int


def _first_stop(text: str, stops: Sequence[str]) -> Optional[str]:
    """text 中最早出现的停止串（位置相同时取列表里靠前的）；都不出现时为 None。"""
    best, pos = None, -1
    for s in stops:
        i = text.find(s)
        if i >= 0 and (best is None or i < pos):
            best, pos = s, i
    return best


def _decode_rows(sess, tok, prompts: Sequence[Sequence[int]], *, max_new: int, final: bool,
                 temps: Sequence[float], seeds: Sequence[int], salt: int,
                 stop_strings: Optional[Sequence[str]] = None) -> Tuple[List[List[int]], List[str]]:
    """各行一起贪心（或抽样）写，返回（每行写下的 token（不含 EOS）, 每行的停止原因）。
    final = False：正文规则（停止串截断）；final = True：收尾规则（换行或 "Question:" 截断）。
    stop_strings（W1-1217-05，J1b 的计划与抽取用）：给出时，正文规则改为在这些停止串中最早出现的那一个之前截断；
    缺省（None）时只用 STOP_STRING，走原来的代码，逐位不变。"""
    R = len(prompts)
    if hasattr(sess, "set_sampling"):
        sess.set_sampling(list(temps), list(seeds), salt)
    elif any(float(t) > 0 for t in temps):
        raise ValueError("该会话不支持温度采样")
    cur, _ = sess.open([list(p) for p in prompts])
    ids: List[List[int]] = [[] for _ in range(R)]
    stop: List[Optional[str]] = [None] * R
    active = [True] * R
    while True:
        for r in range(R):
            if not active[r]:
                continue
            t = int(cur[r])
            if len(ids[r]) >= max_new:
                stop[r], active[r] = "max_tokens", False
                continue
            if t in tok.eos_ids:
                stop[r], active[r] = "eos", False
                continue
            ids[r].append(t)
            if not final and stop_strings is not None:
                hit = _first_stop(tok.decode(ids[r]), stop_strings)
                if hit is not None:
                    ids[r] = trim_at(tok, ids[r], hit)
                    stop[r], active[r] = "stop_string", False
            elif not final:
                if STOP_STRING in tok.decode(ids[r]):
                    ids[r] = trim_at(tok, ids[r], STOP_STRING)
                    stop[r], active[r] = "stop_string", False
            else:
                tail = tok.decode(ids[r])
                if "\n" in tail or "Question:" in tail:
                    ids[r] = trim_at(tok, ids[r], "\n" if "\n" in tail else "Question:")
                    stop[r], active[r] = "cut", False
        if not any(active):
            break
        feed = [ids[r][-1] if active[r] else 0 for r in range(R)]
        cur, _ = sess.trial_step(feed, active)
    sess.rollback()
    return ids, [str(x) for x in stop]


def batch_generate(sess, tok, prompts: Sequence[Sequence[int]], *, temperatures: Optional[Sequence[float]] = None,
                   seeds: Optional[Sequence[int]] = None, max_tokens: int = ANSWER_MAX_TOKENS,
                   final_tokens: int = FINAL_TOKENS, row_chunk: int = 24,
                   stop_strings: Optional[Sequence[str]] = None) -> List[GenOut]:
    """对每条提示生成一段回答（规则见文首）。按提示长度排序后每 row_chunk 行一批，结果按输入顺序返回。
    stop_strings 缺省时行为与 W1-1217-05 之前逐位相同（J1a 与第 11.4 节的臂都不传）；J1b 的计划与抽取行传入
    k1probe.k2 的停止串，并设 final_tokens = 0（不收尾）。收尾阶段的规则不受 stop_strings 影响。"""
    if stop_strings is not None:
        stop_strings = tuple(str(x) for x in stop_strings)
        if not stop_strings or any(not x for x in stop_strings):
            raise ValueError("停止串不能为空")
    n = len(prompts)
    temps = [0.0] * n if temperatures is None else [float(t) for t in temperatures]
    sds = [0] * n if seeds is None else [int(s) for s in seeds]
    if len(temps) != n or len(sds) != n:
        raise ValueError("温度、种子与提示的条数不同")
    order = sorted(range(n), key=lambda i: (len(prompts[i]), i))
    outs: List[Optional[GenOut]] = [None] * n
    step = max(1, int(row_chunk))
    for s in range(0, n, step):
        idx = order[s:s + step]
        body, stops = _decode_rows(sess, tok, [prompts[i] for i in idx], max_new=max_tokens, final=False,
                                   temps=[temps[i] for i in idx], seeds=[sds[i] for i in idx], salt=0,
                                   stop_strings=stop_strings)
        need = [j for j, ids in enumerate(body) if ANSWER_MARKER not in tok.decode(ids) and final_tokens > 0]
        tails = {}
        if need:
            suf = list(tok.suffix_ids(FINAL_SUFFIX))
            p2 = [list(prompts[idx[j]]) + body[j] + suf for j in need]
            got, _ = _decode_rows(sess, tok, p2, max_new=final_tokens, final=True,
                                  temps=[temps[idx[j]] for j in need], seeds=[sds[idx[j]] for j in need],
                                  salt=FINAL_SALT)
            for j, extra in zip(need, got):
                tails[j] = suf + extra
        for j, i in enumerate(idx):
            ids = body[j] + tails.get(j, [])
            outs[i] = GenOut(text=tok.decode(ids).strip(), ids=ids, stop_reason=stops[j], finalized=j in tails,
                             n_tokens=len(ids))
    return outs  # type: ignore[return-value]


# ================================================================ 支持温度采样的会话
class SamplingReferenceSession(ReferenceSession):
    """参考实现（CPU，单测用）：温度大于 0 的行用 random.Random(seed + salt) 做 Gumbel-max 抽样。"""

    def set_sampling(self, temps, seeds, salt):
        self._temps = [float(t) for t in temps]
        self._rngs = [random.Random(int(s) + int(salt)) if t > 0 else None for t, s in zip(self._temps, seeds)]

    def _pick(self, r: int, ctx):
        lps = self.f(tuple(ctx))
        self.stats["forward_tokens"] += 1
        temps = getattr(self, "_temps", None)
        if temps and r < len(temps) and temps[r] > 0:
            rng = self._rngs[r]
            best, best_v = 0, -math.inf
            for i, v in enumerate(lps):
                u = min(max(rng.random(), 1e-300), 1.0 - 1e-16)
                g = v / temps[r] - math.log(-math.log(u))
                if g > best_v:
                    best, best_v = i, g
            return best, float(lps[best])
        t = _argmax(lps)
        return t, float(lps[t])

    def _all(self):
        outs = [self._pick(r, self._ctx(r)) for r in range(len(self.prompts))]
        return [o[0] for o in outs], [o[1] for o in outs]


class SamplingHFSession(HFBranchSession):
    """HuggingFace 实现：温度大于 0 的行在设备上做 Gumbel-max 抽样（每行一个 torch.Generator）。只推理。"""

    def set_sampling(self, temps, seeds, salt):
        torch = self.torch
        self._temps = [float(t) for t in temps]
        self._gens = []
        for t, s in zip(self._temps, seeds):
            if t > 0:
                g = torch.Generator(device=self.device)
                g.manual_seed((int(s) + int(salt)) % (2 ** 63 - 1))
                self._gens.append(g)
            else:
                self._gens.append(None)

    def _greedy(self, logits_2d):
        torch = self.torch
        temps = getattr(self, "_temps", None)
        if not temps or not any(t > 0 for t in temps):
            return super()._greedy(logits_2d)
        with torch.inference_mode():
            lp = torch.log_softmax(logits_2d.float(), dim=-1)
            if lp.shape[0] != len(temps):
                raise RuntimeError("采样温度的行数与批的行数不同")
            tok = lp.argmax(dim=-1)
            for r, (T, g) in enumerate(zip(temps, self._gens)):
                if g is None:
                    continue
                u = torch.rand(lp.shape[-1], generator=g, device=lp.device).clamp_(1e-20, 1.0 - 1e-7)
                tok[r] = torch.argmax(lp[r] / T - torch.log(-torch.log(u)))
            val = lp.gather(-1, tok[:, None])[:, 0]
            return tok.tolist(), val.tolist()
