# -*- coding: utf-8 -*-
"""多轮采样：把一批“局”跑完。生成函数从外面传进来，所以本机可以用假模型测试。

步数口径：Episode.steps 里只有模型自己走的步；替它走的那几步另记在 prefix_steps，不算步数、不进损失，
但会写进提示里的历史和步数，模型看到的就是“已经走了几步”。
"""
from collections import deque
from dataclasses import dataclass, field

from . import alf_text
from .common import log


class TooManyEnvErrors(RuntimeError):
    pass


@dataclass
class Spec:
    game: object              # games.Game
    group: int                # 同一组 8 条编号相同
    replica: int
    prefix: int = 0           # 替它走几步标准动作
    cap: int = 50             # 模型最多走几步
    attempt: int = 0


@dataclass
class Step:
    prompt_ids: list
    response_ids: list
    logprobs: object
    action: str
    text: str                 # 模型回答全文，建状态图时当动作标签
    valid: bool
    state: str                # 走之前的状态（观测 + 可选动作）
    next_state: str
    prompt_cut: bool          # 提示超长被截断
    response_cut: bool        # 回答写满上限没有收尾


@dataclass
class Episode:
    spec: Spec
    steps: list = field(default_factory=list)
    won: bool = False
    anomalies: int = 0

    @property
    def n_steps(self):
        return len(self.steps)


class Codec:
    """分词与解码，规则与官方采样循环一致：整段提示当一条用户消息，套聊天模板。"""

    def __init__(self, tokenizer, max_prompt_length, eos_ids):
        self.tok = tokenizer
        self.max_prompt = int(max_prompt_length)
        self.eos = set(eos_ids)

    def encode(self, text):
        chat = self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
        ids = list(self.tok.encode(chat, add_special_tokens=False))
        if len(ids) > self.max_prompt:
            return ids[-self.max_prompt:], True
        return ids, False

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def finished(self, ids):
        return bool(ids) and ids[-1] in self.eos


class _Live:
    """正在跑的一局。"""

    def __init__(self, spec):
        self.spec = spec
        self.ep = Episode(spec)
        self.tracker = alf_text.StateTracker()
        self.history = []
        self.task = None
        self.shown = self.state = None
        self.admissible = None
        self.ask = None           # 本轮的 (提示词元, 是否截断)

    def open(self, trace):
        obs, adm, won = trace[0]
        self.task = alf_text.extract_task(obs)
        self.shown, self.state = alf_text.compose(obs, self.tracker, adm)
        self.admissible = adm
        for action, (obs, adm, won) in zip(self.spec.game.walkthrough, trace[1:]):
            self.advance(action, obs, adm, won)
        if won:
            raise RuntimeError("替它走的几步已经把任务做完了")

    def advance(self, action, obs, adm, won):
        self.history.append((self.shown, action))
        self.tracker.update(action, obs, won)
        self.shown, self.state = alf_text.compose(obs, self.tracker, adm)
        self.admissible = adm

    def prompt(self, history_length):
        return alf_text.build_prompt(self.task, self.history, self.shown, self.admissible, history_length)


class Stats:
    """一次运行里累计的计数。"""

    def __init__(self, model_steps=0, prefix_steps=0, env_errors=0, tokens=0):
        self.model_steps = model_steps      # 模型自己走的步，扔掉的、出错重来的也算
        self.prefix_steps = prefix_steps    # 替它走的步，单独报
        self.env_errors = env_errors
        self.tokens = tokens                # 模型写的词元

    def to_json(self):
        return dict(self.__dict__)


def run_episodes(specs, generate, pool, codec, data_root, stats, history_length, max_env_errors, max_retry, slots=None):
    """跑完全部 specs，按原顺序返回 Episode 列表。

    generate(提示词元列表) -> [(回答词元, 对数概率), ...]。
    环境出错的局从头重来，最多 max_retry 次；一次运行累计出错超过 max_env_errors 就停下。
    """
    slots = min(pool.n, len(specs)) if slots is None else min(slots, pool.n)
    todo = deque(enumerate(specs))
    live, idx, results = {}, {}, [None] * len(specs)

    def retry(slot, why):
        spec = live.pop(slot).spec
        i = idx.pop(slot)
        stats.env_errors += 1
        log(f"环境出错（累计 {stats.env_errors}）：{spec.game.gid}：{why}")
        if stats.env_errors > max_env_errors:
            raise TooManyEnvErrors(f"环境累计出错 {stats.env_errors} 次，超过上限 {max_env_errors}；最近一次：{spec.game.gid}：{why}")
        if spec.attempt + 1 > max_retry:
            raise TooManyEnvErrors(f"同一局重试 {max_retry} 次仍出错：{spec.game.gid}：{why}")
        todo.append((i, Spec(spec.game, spec.group, spec.replica, spec.prefix, spec.cap, spec.attempt + 1)))

    while todo or live:
        # 一、空槽位开新局
        opening = [s for s in range(slots) if s not in live][:len(todo)]
        for slot in opening:
            i, spec = todo.popleft()
            live[slot], idx[slot] = _Live(spec), i
            pool.start(slot, spec.game.path(data_root), spec.game.walkthrough[:spec.prefix])
        if opening:
            got = pool.collect()
            for slot in opening:
                status, val = got[slot]
                if status == "ok":
                    try:
                        live[slot].open(val)
                        stats.prefix_steps += live[slot].spec.prefix
                        continue
                    except (RuntimeError, ValueError) as e:
                        val = str(e)
                retry(slot, val)
        if not live:
            continue
        # 二、给所有没结束的局生成一步
        order = sorted(live)
        for slot in order:
            live[slot].ask = codec.encode(live[slot].prompt(history_length))
        outs = generate([live[s].ask[0] for s in order])
        if len(outs) != len(order):
            raise RuntimeError(f"生成条数不对：{len(outs)}，应为 {len(order)}")
        # 三、交给环境
        parsed = {}
        for slot, (ids, lps) in zip(order, outs):
            ids = list(ids)
            text = codec.decode(ids)
            action, valid = alf_text.project_action(text)
            parsed[slot] = (ids, lps, text, action, valid)
            stats.tokens += len(ids)
            stats.model_steps += 1
            pool.step(slot, action)
        got = pool.collect()
        for slot in order:
            status, val = got[slot]
            if status != "ok":
                retry(slot, val)
                continue
            lv = live[slot]
            ids, lps, text, action, valid = parsed[slot]
            before = lv.state
            obs, adm, won = val
            lv.advance(action, obs, adm, won)
            lv.ep.steps.append(Step(lv.ask[0], ids, lps, action, text, valid, before, lv.state, lv.ask[1], not codec.finished(ids)))
            if won or lv.ep.n_steps >= lv.spec.cap:
                lv.ep.won = won
                lv.ep.anomalies = lv.tracker.anomalies
                results[idx.pop(slot)] = lv.ep
                del live[slot]
    return results


def group_episodes(episodes):
    """按组号收拢，返回 [[Episode × 8], ...]，保持组号顺序。"""
    out = {}
    for ep in episodes:
        out.setdefault(ep.spec.group, []).append(ep)
    return [sorted(v, key=lambda e: e.spec.replica) for _, v in sorted(out.items())]


def is_mixed(group):
    wins = sum(e.won for e in group)
    return 0 < wins < len(group)


def summarize(groups):
    """一批组的摘要：有效组比例、成功率、步数、格式。"""
    eps = [e for g in groups for e in g]
    steps = [s for e in eps for s in e.steps]
    n = max(1, len(groups))
    return {
        "groups": len(groups),
        "mixed": sum(is_mixed(g) for g in groups) / n,
        "all_fail": sum(not any(e.won for e in g) for g in groups) / n,
        "all_win": sum(all(e.won for e in g) for g in groups) / n,
        "success": sum(e.won for e in eps) / max(1, len(eps)),
        "steps": len(steps),
        "steps_per_episode": len(steps) / max(1, len(eps)),
        "valid_format": sum(s.valid for s in steps) / max(1, len(steps)),
        "prompt_cut": sum(s.prompt_cut for s in steps),
        "response_cut": sum(s.response_cut for s in steps),
        "response_tokens": sum(len(s.response_ids) for s in steps) / max(1, len(steps)),
        "anomalies": sum(e.anomalies for e in eps),
    }


def compact(ep, tokens=False):
    """存盘用的轻量记录；tokens=True 时带回答词元，供事后分析。"""
    d = {"gid": ep.spec.game.gid, "group": ep.spec.group, "rep": ep.spec.replica, "prefix": ep.spec.prefix, "cap": ep.spec.cap,
         "won": ep.won, "n": ep.n_steps, "actions": [s.action for s in ep.steps], "valid": [int(s.valid) for s in ep.steps]}
    if tokens:
        d["resp"] = [list(map(int, s.response_ids)) for s in ep.steps]
    return d
