# -*- coding: utf-8 -*-
"""语言模型后端接口。

StepRead 的主循环（``stepread.py``）只通过 ``BranchSession`` 访问模型，不绑定具体推理框架。
一个会话对应一道题的全部分支：第 0 行是闭卷分支 b_0，第 i 行是带第 i 段证据的分支 b_i。
每行有一段“已落笔”的状态（提示 + 共同前缀）；试写产生的 token 是临时的，``rollback`` 之后丢弃。

这里给出两种实现：
  * ``ReferenceSession``：不用缓存、每次按完整上下文重算的参考实现（只用标准库，供单元测试）；
  * ``HFBranchSession``：HuggingFace transformers 的实现（PyTorch、KV 缓存、各分支成批并行，
    示例部分的编码各分支共用）。只做推理。
"""
from __future__ import annotations

import inspect
import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Greedy = Tuple[List[int], List[float]]    # 每行的贪心下一个 token 及其对数概率


class BranchSession:
    """一道题的分支会话。所有对数概率都是模型原始 logits 的 log-softmax（不加温度、不加重复惩罚）；
    贪心 = 原始 logits 的 argmax（并列取 id 最小者）。"""

    stats: Dict[str, float]

    def open(self, prompts: Sequence[Sequence[int]]) -> Greedy:
        """预填充各行的提示；返回各行的贪心下一个 token 与其对数概率。"""
        raise NotImplementedError

    def trial_step(self, tokens: Sequence[int], active: Sequence[bool]) -> Greedy:
        """给每个 active 行临时追加一个 token（非 active 行忽略），返回各行的贪心下一个 token。"""
        raise NotImplementedError

    def rollback(self) -> None:
        """丢弃全部临时 token，各行回到已落笔状态。"""
        raise NotImplementedError

    def score(self, row: int, conts: Sequence[Sequence[int]]) -> List[List[float]]:
        """在第 ``row`` 行的已落笔状态之后，逐 token 计算每段续写的对数概率（强制解码）。"""
        raise NotImplementedError

    def fork(self, row: int, tokens: Sequence[int]) -> Tuple[int, float]:
        """从第 ``row`` 行的已落笔状态复制出一条私有续写，先接上 ``tokens``，返回贪心下一个 token。"""
        raise NotImplementedError

    def fork_step(self, token: int) -> Tuple[int, float]:
        """私有续写再接一个 token，返回贪心下一个 token。"""
        raise NotImplementedError

    def commit(self, tokens: Sequence[int]) -> Greedy:
        """把 ``tokens`` 追加到每一行的已落笔状态（同时关闭私有续写）；返回各行的贪心下一个 token。"""
        raise NotImplementedError

    def truncate(self, n_keep: int) -> Greedy:
        """已落笔的共同前缀只保留前 ``n_keep`` 个 token；返回各行的贪心下一个 token。"""
        raise NotImplementedError

    def committed_lengths(self) -> List[int]:
        """各行已落笔的 token 总数（提示 + 共同前缀），供分支同步检查使用。"""
        raise NotImplementedError

    def sync(self) -> None:
        """计时前的同步（GPU 实现里等待设备完成）。"""

    def close(self) -> None:
        """释放资源。"""


# ================================================================ 参考实现（无缓存）
NextLogProbs = Callable[[Tuple[int, ...]], Sequence[float]]


def _argmax(lps: Sequence[float]) -> int:
    best, best_v = 0, -math.inf
    for i, v in enumerate(lps):
        if v > best_v:
            best, best_v = i, v
    return best


class ReferenceSession(BranchSession):
    """按完整上下文逐次重算的参考实现。``next_logprobs(context)`` 返回整个词表上的下一个 token 对数概率。"""

    def __init__(self, next_logprobs: NextLogProbs):
        self.f = next_logprobs
        self.stats = {"forward_tokens": 0.0}
        self.prompts: List[List[int]] = []
        self.committed: List[int] = []
        self.tmp: List[List[int]] = []
        self.fork_ctx: Optional[List[int]] = None

    def _next(self, ctx: Sequence[int]) -> Tuple[int, float]:
        lps = self.f(tuple(ctx))
        self.stats["forward_tokens"] += 1
        t = _argmax(lps)
        return t, float(lps[t])

    def _ctx(self, r: int) -> List[int]:
        return self.prompts[r] + self.committed + self.tmp[r]

    def _all(self) -> Greedy:
        outs = [self._next(self._ctx(r)) for r in range(len(self.prompts))]
        return [o[0] for o in outs], [o[1] for o in outs]

    def open(self, prompts):
        self.prompts = [list(p) for p in prompts]
        self.committed = []
        self.tmp = [[] for _ in self.prompts]
        self.fork_ctx = None
        return self._all()

    def trial_step(self, tokens, active):
        for r, (t, a) in enumerate(zip(tokens, active)):
            if a:
                self.tmp[r].append(int(t))
        return self._all()

    def rollback(self):
        self.tmp = [[] for _ in self.prompts]

    def score(self, row, conts):
        base = self.prompts[row] + self.committed
        out = []
        for c in conts:
            vals = []
            for k, t in enumerate(c):
                lps = self.f(tuple(base + list(c[:k])))
                self.stats["forward_tokens"] += 1
                vals.append(float(lps[t]))
            out.append(vals)
        return out

    def fork(self, row, tokens):
        self.fork_ctx = self.prompts[row] + self.committed + [int(t) for t in tokens]
        return self._next(self.fork_ctx)

    def fork_step(self, token):
        assert self.fork_ctx is not None
        self.fork_ctx.append(int(token))
        return self._next(self.fork_ctx)

    def commit(self, tokens):
        self.fork_ctx = None
        self.tmp = [[] for _ in self.prompts]
        self.committed.extend(int(t) for t in tokens)
        return self._all()

    def truncate(self, n_keep):
        self.fork_ctx = None
        self.tmp = [[] for _ in self.prompts]
        self.committed = self.committed[: int(n_keep)]
        return self._all()

    def committed_lengths(self):
        return [len(p) + len(self.committed) for p in self.prompts]


# ================================================================ 分词器适配
class HFTokenizer:
    """把 HuggingFace 分词器包装成主循环需要的最小接口：decode、eos_ids、编码提示与后缀。"""

    def __init__(self, tok, eos_ids: Sequence[int]):
        self.tok = tok
        self.eos_ids = frozenset(int(x) for x in eos_ids)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def encode_pieces(self, pieces: Sequence[str]) -> List[int]:
        from .prompts import encode_pieces
        return encode_pieces(self.tok, pieces)

    def suffix_ids(self, suffix: str) -> List[int]:
        from .prompts import suffix_ids
        return suffix_ids(self.tok, suffix)


def eos_ids_of(tok, generation_config=None) -> List[int]:
    """EOS 集合：generation_config 里的 eos_token_id（可为列表）加上分词器自己的 eos_token_id。"""
    ids: List[int] = []
    eos = getattr(generation_config, "eos_token_id", None) if generation_config is not None else None
    if isinstance(eos, (list, tuple)):
        ids.extend(int(x) for x in eos)
    elif eos is not None:
        ids.append(int(eos))
    if getattr(tok, "eos_token_id", None) is not None:
        ids.append(int(tok.eos_token_id))
    return sorted(set(ids))


def load_hf(model_dir: str, dtype: str = "bfloat16", device: str = "cuda", attn_implementation: Optional[str] = None):
    """只从本地目录加载模型与分词器（不联网）。返回 (model, HFTokenizer)。"""
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    kwargs = {"torch_dtype": getattr(torch, dtype), "local_files_only": True}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs).to(device).eval()
    try:
        gc = GenerationConfig.from_pretrained(model_dir, local_files_only=True)
    except Exception:  # noqa: BLE001
        gc = getattr(model, "generation_config", None)
    return model, HFTokenizer(tok, eos_ids_of(tok, gc))


# ================================================================ HuggingFace 实现
class HFBranchSession(BranchSession):
    """各分支成批并行的 KV 缓存实现。

    布局：所有行共享的最长公共前缀（通常是 BOS + 示例）只编码一次，再复制到各行；各行剩余的提示部分
    在公共前缀之后左侧补齐。补齐位置在注意力掩码里置 0，位置编码按各行的真实 token 数递增。
    试写时所有行一起前进一步；已结束试写的行喂入占位 token 并在掩码中置 0，回滚时连同试写一起裁掉。
    """

    def __init__(self, model, score_chunk: int = 8, pad_id: int = 0):
        import torch
        self.torch = torch
        self.model = model
        self.device = next(model.parameters()).device
        self.score_chunk = max(1, int(score_chunk))
        self.pad_id = int(pad_id)
        params = inspect.signature(model.forward).parameters
        self._keep_kw = "logits_to_keep" if "logits_to_keep" in params else (
            "num_logits_to_keep" if "num_logits_to_keep" in params else None)
        self.stats = {"forward_calls": 0.0, "prefill_tokens": 0.0, "trial_steps": 0.0, "score_tokens": 0.0,
                      "fork_tokens": 0.0, "commit_tokens": 0.0}
        self.cache = None

    # ---------------------------------------------------------- 底层
    def _forward(self, ids, mask, pos, cache, last_only: bool):
        torch = self.torch
        past = 0 if cache is None else cache.get_seq_length()
        kw = dict(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True,
                  cache_position=torch.arange(past, past + ids.shape[1], device=self.device))
        if cache is not None:
            kw["past_key_values"] = cache
        if last_only and self._keep_kw:
            kw[self._keep_kw] = 1
        out = self.model(**kw)
        self.stats["forward_calls"] += 1
        logits = out.logits[:, -1, :] if last_only else out.logits
        return logits, out.past_key_values

    def _greedy(self, logits_2d) -> Greedy:
        lp = self.torch.log_softmax(logits_2d.float(), dim=-1)
        tok = lp.argmax(dim=-1)
        val = lp.gather(-1, tok[:, None])[:, 0]
        return tok.tolist(), val.tolist()

    @staticmethod
    def _legacy(cache):
        return cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache

    @staticmethod
    def _from_legacy(layers):
        from transformers import DynamicCache
        return DynamicCache.from_legacy_cache(tuple(layers))

    def _rows_cache(self, row: int, n: int):
        """第 row 行已落笔缓存的视图，扩成 n 行（之后追加时才真正复制）。"""
        layers = []
        for k, v in self._legacy(self.cache):
            layers.append((k[row:row + 1].expand(n, -1, -1, -1), v[row:row + 1].expand(n, -1, -1, -1)))
        return self._from_legacy(layers)

    # ---------------------------------------------------------- 接口
    def open(self, prompts):
        torch = self.torch
        from .prompts import common_prefix_len
        prompts = [list(map(int, p)) for p in prompts]
        if not prompts or min(len(p) for p in prompts) == 0:
            raise ValueError("提示不能为空")
        B = len(prompts)
        c = min(common_prefix_len(prompts), min(len(p) for p in prompts) - 1)
        if c <= 0:
            raise ValueError("各分支提示没有公共前缀（需要非空的示例部分）")
        with torch.inference_mode():
            pre = torch.tensor([prompts[0][:c]], device=self.device)
            pre_mask = torch.ones((1, c), dtype=torch.long, device=self.device)
            pre_pos = torch.arange(c, device=self.device)[None]
            _, cache1 = self._forward(pre, pre_mask, pre_pos, None, last_only=True)
            self.cache = cache1
            if B > 1:
                self.cache = self._rows_cache(0, B)
            rest = [p[c:] for p in prompts]
            R = max(len(r) for r in rest)
            ids = torch.full((B, R), self.pad_id, dtype=torch.long, device=self.device)
            rmask = torch.zeros((B, R), dtype=torch.long, device=self.device)
            for i, r in enumerate(rest):
                ids[i, R - len(r):] = torch.tensor(r, device=self.device)
                rmask[i, R - len(r):] = 1
            mask = torch.cat([torch.ones((B, c), dtype=torch.long, device=self.device), rmask], dim=1)
            pos = (c + rmask.cumsum(-1) - 1).clamp(min=c)
            logits, self.cache = self._forward(ids, mask, pos, self.cache, last_only=True)
        self.stats["prefill_tokens"] += c + sum(len(r) for r in rest)
        self.mask = mask
        self.T = mask.shape[1]                       # 已落笔状态的缓存长度（含补齐）
        self.next_pos = torch.tensor([len(p) for p in prompts], device=self.device)
        self.prompt_lens = [len(p) for p in prompts]
        self.committed: List[int] = []
        self.logits = logits.float()
        self.logits_open = self.logits.clone()
        self._tmp_mask = self.mask
        self._tmp_pos = self.next_pos.clone()
        self._fork = None
        return self._greedy(self.logits)

    def trial_step(self, tokens, active):
        torch = self.torch
        with torch.inference_mode():
            x = torch.tensor([[int(t)] for t in tokens], device=self.device)
            a = torch.tensor([[1 if f else 0] for f in active], dtype=torch.long, device=self.device)
            self._tmp_mask = torch.cat([self._tmp_mask, a], dim=1)
            pos = self._tmp_pos[:, None]
            logits, self.cache = self._forward(x, self._tmp_mask, pos, self.cache, last_only=True)
            self._tmp_pos = self._tmp_pos + a[:, 0]
        self.stats["trial_steps"] += 1
        return self._greedy(logits)

    def rollback(self):
        if self.cache.get_seq_length() > self.T:
            self.cache.crop(self.T)
        self._tmp_mask = self.mask
        self._tmp_pos = self.next_pos.clone()

    def score(self, row, conts):
        torch = self.torch
        conts = [list(map(int, c)) for c in conts]
        out: List[List[float]] = [[] for _ in conts]
        lp0 = torch.log_softmax(self.logits[row], dim=-1)
        with torch.inference_mode():
            for s in range(0, len(conts), self.score_chunk):
                chunk = conts[s:s + self.score_chunk]
                n = len(chunk)
                m = max(len(c) for c in chunk)
                for j, c in enumerate(chunk):
                    out[s + j] = [float(lp0[c[0]])] if c else []
                if m <= 1:
                    continue
                feed = torch.full((n, m - 1), self.pad_id, dtype=torch.long, device=self.device)
                for j, c in enumerate(chunk):
                    if len(c) > 1:
                        feed[j, : len(c) - 1] = torch.tensor(c[:-1], device=self.device)
                mask = torch.cat([self.mask[row:row + 1].expand(n, -1),
                                  torch.ones((n, m - 1), dtype=torch.long, device=self.device)], dim=1)
                pos = (self.next_pos[row] + torch.arange(m - 1, device=self.device))[None].repeat(n, 1)
                logits, _ = self._forward(feed, mask, pos, self._rows_cache(row, n), last_only=False)
                lps = torch.log_softmax(logits.float(), dim=-1)
                self.stats["score_tokens"] += n * (m - 1)
                for j, c in enumerate(chunk):
                    if len(c) > 1:
                        tgt = torch.tensor(c[1:], device=self.device)
                        vals = lps[j, : len(c) - 1].gather(-1, tgt[:, None])[:, 0]
                        out[s + j].extend(float(v) for v in vals.tolist())
                del logits, lps
        return out

    def fork(self, row, tokens):
        torch = self.torch
        tokens = [int(t) for t in tokens]
        with torch.inference_mode():
            cache = self._rows_cache(row, 1)
            x = torch.tensor([tokens], device=self.device)
            mask = torch.cat([self.mask[row:row + 1], torch.ones((1, len(tokens)), dtype=torch.long,
                                                                  device=self.device)], dim=1)
            pos = (self.next_pos[row] + torch.arange(len(tokens), device=self.device))[None]
            logits, cache = self._forward(x, mask, pos, cache, last_only=True)
        self._fork = {"cache": cache, "mask": mask, "pos": int(self.next_pos[row]) + len(tokens)}
        self.stats["fork_tokens"] += len(tokens)
        t, v = self._greedy(logits)
        return t[0], v[0]

    def fork_step(self, token):
        torch = self.torch
        f = self._fork
        with torch.inference_mode():
            x = torch.tensor([[int(token)]], device=self.device)
            f["mask"] = torch.cat([f["mask"], torch.ones((1, 1), dtype=torch.long, device=self.device)], dim=1)
            pos = torch.tensor([[f["pos"]]], device=self.device)
            logits, f["cache"] = self._forward(x, f["mask"], pos, f["cache"], last_only=True)
            f["pos"] += 1
        self.stats["fork_tokens"] += 1
        t, v = self._greedy(logits)
        return t[0], v[0]

    def commit(self, tokens):
        torch = self.torch
        self._fork = None
        self.rollback()
        tokens = [int(t) for t in tokens]
        if not tokens:
            return self._greedy(self.logits)
        B = self.mask.shape[0]
        n = len(tokens)
        with torch.inference_mode():
            x = torch.tensor([tokens], device=self.device).repeat(B, 1)
            mask = torch.cat([self.mask, torch.ones((B, n), dtype=torch.long, device=self.device)], dim=1)
            pos = self.next_pos[:, None] + torch.arange(n, device=self.device)[None]
            logits, self.cache = self._forward(x, mask, pos, self.cache, last_only=True)
        self.stats["commit_tokens"] += B * n
        self.mask = mask
        self.T = mask.shape[1]
        self.next_pos = self.next_pos + n
        self.committed.extend(tokens)
        self.logits = logits.float()
        self._tmp_mask = self.mask
        self._tmp_pos = self.next_pos.clone()
        return self._greedy(self.logits)

    def truncate(self, n_keep):
        n_keep = int(n_keep)
        self._fork = None
        self.rollback()
        drop = len(self.committed) - n_keep
        if drop <= 0:
            return self._greedy(self.logits)
        if n_keep == 0:
            new_T = self.T - drop
            self.cache.crop(new_T)
            self.mask = self.mask[:, :new_T]
            self.T = new_T
            self.next_pos = self.next_pos - drop
            self.committed = []
            self.logits = self.logits_open.clone()
            self._tmp_mask = self.mask
            self._tmp_pos = self.next_pos.clone()
            return self._greedy(self.logits)
        last = self.committed[n_keep - 1]
        new_T = self.T - drop - 1                   # 连最后一个保留的 token 一起裁掉，再重新喂入以得到 logits
        self.cache.crop(new_T)
        self.mask = self.mask[:, :new_T]
        self.T = new_T
        self.next_pos = self.next_pos - drop - 1
        self.committed = self.committed[: n_keep - 1]
        return self.commit([last])

    def committed_lengths(self):
        return [int(x) for x in self.next_pos.tolist()]

    def sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def close(self):
        self.cache = None
        self._fork = None


def full_context_logprobs(model, context: Sequence[int], targets: Sequence[int]) -> Tuple[List[float], List[int]]:
    """不用缓存、一次完整前向：返回 ``targets`` 中每个 token 在 ``context + targets[:k]`` 之后的对数概率，
    以及每个位置上的贪心 token。供冒烟测试抽查缓存路径是否正确。"""
    import torch
    device = next(model.parameters()).device
    ids = list(map(int, context)) + list(map(int, targets))
    with torch.inference_mode():
        x = torch.tensor([ids], device=device)
        logits = model(input_ids=x, use_cache=False).logits[0].float()
        lps = torch.log_softmax(logits, dim=-1)
        start = len(context) - 1
        rows = lps[start: start + len(targets)]
        tgt = torch.tensor(list(map(int, targets)), device=device)
        vals = rows.gather(-1, tgt[:, None])[:, 0].tolist()
        greedy = rows.argmax(dim=-1).tolist()
    return [float(v) for v in vals], [int(g) for g in greedy]


def timed(fn, sess: BranchSession):
    """同步后计时（秒）。"""
    sess.sync()
    t0 = time.perf_counter()
    res = fn()
    sess.sync()
    return res, time.perf_counter() - t0
