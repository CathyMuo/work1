# -*- coding: utf-8 -*-
"""训练一种方法、一个种子。

用法：python -m agentrl.train --arm 4 --seed 1 [--resume]
      python -m agentrl.train --arm 5 --seed 1 --extend [--resume]   （⑤到总步数后，再补满 75 次更新）

步数口径：只算模型自己走的步，扔掉的组也算；替它走的步另记；评测走的步也另记。
④第一遍训练 75 次更新，每 5 次评测一次；评测那一刻的累计步数就是其余各次运行的评测点，最后一个是总步数。
其余各次运行每当累计步数越过一个评测点，就在那次更新做完后评测；越过最后一个就结束。
"""
import argparse
import os
import random
import re
import shutil
import time

from . import protocol
from .bench import evaluate, make_group, real_bench, run_info
from .common import (RunDir, RunExists, append_jsonl, check_stop, log, parse_set, read_json, read_jsonl, rewrite_jsonl, run_guarded,
                     study_root, write_json, write_jsonl_gz, StopRequested)
from .curve import SCRATCH, Curve, RetryBook, plan_update, start_of
from .games import TASK_TYPES, GameQueue
from .rollout import Stats, compact, group_episodes, is_mixed, summarize

SAVE_EVERY = 5
# 冒烟时还没有第一道检查的结果，用一条假曲线把“从半路起步”的各个分支都走到
SMOKE_COUNTS = {t: dict({str(r): [round(8 * max(0.05, 0.95 - 0.12 * r), 2), 8] for r in range(1, 10)}, **{SCRATCH: [0.8, 8]}) for t in TASK_TYPES}


class State:
    """一次训练的全部可续跑状态（模型与优化器另存）。"""

    def __init__(self, d=None):
        d = d or {}
        self.update = d.get("update", 0)
        self.stats = Stats(**d.get("stats", {}))
        self.queue_pos = d.get("queue_pos", 0)
        self.grid_done = d.get("grid_done", 0)
        self.finished = d.get("finished", False)
        self.curve = Curve(d["curve"]) if d.get("curve") else None
        self.book = RetryBook(d.get("book"))

    def to_json(self):
        return {"update": self.update, "stats": self.stats.to_json(), "queue_pos": self.queue_pos, "grid_done": self.grid_done,
                "finished": self.finished, "curve": self.curve.to_json() if self.curve else None, "book": self.book.to_json()}


# ---------------------------------------------------------------- 三种办法各自怎么凑 16 组
def collect_plain(bench, state, queue, cfg, seed_key):
    t = cfg["train"]
    games = queue.take(t["groups_per_update"])
    specs = [s for i, g in enumerate(games) for s in make_group(g, i, t["group_size"], 0, t["max_steps"])]
    groups = group_episodes(bench.play(specs, state.stats))
    return groups, groups, {"rounds": 1}


def collect_resample(bench, state, queue, cfg, seed_key):
    """缺几组补几组：只有全败或全对的组才扔，补采用后面的新题；最多 10 轮，仍不够就用最近扔掉的补齐。"""
    t = cfg["train"]
    want, kept, tossed, everything, rounds = t["groups_per_update"], [], [], [], 0
    while len(kept) < want and rounds < cfg["resample"]["max_rounds"]:
        games = queue.take(want - len(kept))
        base = len(everything)
        specs = [s for i, g in enumerate(games) for s in make_group(g, base + i, t["group_size"], 0, t["max_steps"])]
        got = group_episodes(bench.play(specs, state.stats))
        everything += got
        kept += [g for g in got if is_mixed(g)]
        tossed += [g for g in got if not is_mixed(g)]
        rounds += 1
    short = want - len(kept)
    train = kept + (tossed[-short:] if short else [])
    return train, everything, {"rounds": rounds, "sampled_groups": len(everything), "filled_with_unmixed": short}


def collect_midstart(bench, state, queue, cfg, seed_key):
    """跑之前先定起点；跑完不重采，无效组照原样留着。"""
    t, ms = cfg["train"], cfg["midstart"]
    games = queue.take(t["groups_per_update"])
    plans, info = plan_update(games, state.curve, state.book, bench.by_id, random.Random(seed_key), ms)
    specs = []
    for i, p in enumerate(plans):
        prefix, cap = start_of(p, t["max_steps"], ms)
        specs += make_group(p["game"], i, t["group_size"], prefix, cap)
    groups = group_episodes(bench.play(specs, state.stats))
    state.curve.decay(ms)
    gap = []
    for p, g in zip(plans, groups):
        wins = sum(e.won for e in g)
        state.curve.add(p["game"].task_type, SCRATCH if p["r"] is None else p["r"], wins, len(g))
        state.book.record(p["game"].gid, wins, len(g))
        if p["p"] is not None:
            gap.append(abs(wins / len(g) - p["p"]))
    info["starts"] = [p["r"] or 0 for p in plans]
    info["modes"] = "".join(p["mode"][0] for p in plans)          # m 半路，s 从头，r 错题，f 按四分之一规则改成从头
    info["wins"] = [sum(e.won for e in g) for g in groups]
    info["pred_gap"] = round(sum(gap) / len(gap), 3) if gap else None
    return groups, groups, info


COLLECT = {"none": collect_plain, "resample": collect_resample, "midstart": collect_midstart}


# ---------------------------------------------------------------- 训练循环
class Trainer:
    def __init__(self, run, bench, cfg, arm, seed, grid=None, max_updates=None, eval_limit=None, extend=False, counts=None, resume=False,
                 stop_after=None):
        self.run, self.bench, self.cfg, self.arm, self.seed = run, bench, cfg, arm, seed
        self.spec = protocol.ARMS[arm]
        self.grid = grid                     # None 表示这次运行负责定评测点
        self.max_updates = max_updates or cfg["train"]["budget_updates"]
        self.eval_limit, self.extend, self.stop_after = eval_limit, extend, stop_after
        self.state = self.load_state() if resume else None
        if self.state is None:
            self.state = State()
            if self.spec["waste"] == "midstart":
                self.state.curve = Curve.from_check(counts, cfg["midstart"])
        self.queue = GameQueue(bench.by_split["train"], seed, self.state.queue_pos)
        self.saved_at = self.state.update if resume else -1

    # -------------------------------------------------------- 断点
    def load_state(self):
        latest = read_json(self.run.file("ckpt", "latest.json"))
        if latest is None:
            log("还没有断点，从头开始")
            for name in ("metrics.jsonl", "evals.jsonl", "extend_evals.jsonl"):
                if os.path.exists(self.run.file(name)):
                    rewrite_jsonl(self.run.file(name), [])
            return None
        path = self.run.file("ckpt", latest["dir"])
        state = State(read_json(os.path.join(path, "state.json")))
        self.bench.engine.load(path)
        for name in ("metrics.jsonl", "evals.jsonl", "extend_evals.jsonl"):   # 断点之后写的记录会重新产生，先删掉
            if os.path.exists(self.run.file(name)):
                rewrite_jsonl(self.run.file(name), [r for r in read_jsonl(self.run.file(name)) if r["update"] <= state.update])
        log(f"从第 {state.update} 次更新接着跑，累计 {state.stats.model_steps} 步")
        return state

    def save(self):
        """先写新断点，再改 latest.json，最后删旧断点；中途断掉也总有一份完整的。"""
        if self.saved_at == self.state.update:
            path = self.run.file("ckpt", f"u{self.state.update:04d}")     # 模型没变，只更新状态
            write_json(os.path.join(path, "state.json"), self.state.to_json())
            return
        t0 = time.time()
        name = f"u{self.state.update:04d}"
        part, path = self.run.file("ckpt", name + ".part"), self.run.file("ckpt", name)
        for p in (part, path):
            if os.path.isdir(p):
                shutil.rmtree(p)
        self.bench.engine.save(part)
        write_json(os.path.join(part, "state.json"), self.state.to_json())
        os.replace(part, path)
        write_json(self.run.file("ckpt", "latest.json"), {"dir": name, "update": self.state.update})
        for d in os.listdir(self.run.file("ckpt")):
            if re.fullmatch(r"u\d{4}(\.part)?", d) and d != name:         # 只删本次运行自己写的旧断点
                shutil.rmtree(self.run.file("ckpt", d))
        self.saved_at = self.state.update
        log(f"断点已存：第 {self.state.update} 次更新，用时 {time.time() - t0:.0f} 秒")

    # -------------------------------------------------------- 一次更新
    def one_update(self):
        s, t0 = self.state, time.time()
        steps0, prefix0 = s.stats.model_steps, s.stats.prefix_steps
        self.queue.position = s.queue_pos
        key = f"plan-{self.arm}-{self.seed}-{s.update}"
        train, everything, info = COLLECT[self.spec["waste"]](self.bench, s, self.queue, self.cfg, key)
        t_roll = time.time() - t0
        m = self.bench.engine.update(train, self.spec["credit"], seed=self.seed * 100003 + s.update)
        s.update += 1
        s.queue_pos = self.queue.position
        by_type = {}
        for g in everything:
            if g[0].spec.prefix == 0:
                c = by_type.setdefault(g[0].spec.game.task_type, [0, 0])
                c[0] += sum(e.won for e in g)
                c[1] += len(g)
        rec = {"update": s.update, "steps": s.stats.model_steps, "steps_now": s.stats.model_steps - steps0,
               "prefix_steps_now": s.stats.prefix_steps - prefix0, "env_errors": s.stats.env_errors, "all": summarize(everything),
               "train": summarize(train), "scratch_by_type": by_type, "info": info, "model": m, "time_rollout": t_roll, "time_total": time.time() - t0}
        if s.curve is not None:
            rec["curve"] = s.curve.table()
        append_jsonl(self.run.file("metrics.jsonl"), rec)
        write_jsonl_gz(self.run.file("episodes", f"u{s.update:04d}.jsonl.gz"), [compact(e, tokens=True) for g in everything for e in g])
        a = rec["all"]
        log(f"更新 {s.update}：累计 {s.stats.model_steps} 步，本次 {rec['steps_now']} 步，成功 {a['success']:.2f}，有成有败 {a['mixed']:.2f}，"
            f"概率差 {m.get('check/prob_diff_mean', float('nan')):.4f}，用时 {rec['time_total']:.0f} 秒")

    # -------------------------------------------------------- 评测
    def evaluate(self, name, extra):
        t0 = time.time()
        got = evaluate(self.bench, self.eval_limit)
        rec = dict(got, update=self.state.update, train_steps=self.state.stats.model_steps, time=time.time() - t0, **extra)
        append_jsonl(self.run.file(name), rec)
        log(f"评测：第 {self.state.update} 次更新，{got['wins']}/{got['n']} = {100 * got['success']:.2f}，见过 {100 * got['valid_seen']:.2f}，"
            f"没见过 {100 * got['valid_unseen']:.2f}，用时 {rec['time']:.0f} 秒")
        return rec

    def maybe_eval(self):
        """返回 True 表示这次运行该结束了。"""
        s, every = self.state, self.cfg["train"]["eval_every"]
        if self.extend:
            if s.update % every == 0 or s.update >= self.max_updates:
                self.evaluate("extend_evals.jsonl", {})
            return s.update >= self.max_updates
        if self.grid is None:
            if s.update % every == 0 or s.update >= self.max_updates:
                s.grid_done += 1
                self.evaluate("evals.jsonl", {"grid": s.grid_done, "grid_steps": s.stats.model_steps})
            return s.update >= self.max_updates
        crossed = [k for k in range(s.grid_done, len(self.grid)) if s.stats.model_steps >= self.grid[k]]
        if crossed:
            rec = self.evaluate("evals.jsonl", {"grid": crossed[0] + 1, "grid_steps": self.grid[crossed[0]]})
            for k in crossed[1:]:                  # 一次更新越过好几个评测点：模型一样，结果照抄
                append_jsonl(self.run.file("evals.jsonl"), dict(rec, grid=k + 1, grid_steps=self.grid[k], copied=True))
            s.grid_done = crossed[-1] + 1
        return s.grid_done >= len(self.grid)

    # -------------------------------------------------------- 主循环
    def loop(self):
        s = self.state
        done = s.finished if not self.extend else s.update >= self.max_updates
        if self.extend and done:
            log(f"到总步数时已经有 {s.update} 次更新，不用再补")
        while not done:
            try:
                check_stop()
                if self.stop_after and s.update >= self.stop_after:
                    raise StopRequested(f"冒烟：第 {s.update} 次更新后停下")
            except StopRequested:
                if s.update > 0:
                    self.save()
                raise
            self.one_update()
            done = self.maybe_eval()
            s.finished = s.finished or done
            if done or s.update % SAVE_EVERY == 0 or read_jsonl_last_update(self.run, self.extend) == s.update:
                self.save()
        return s


def read_jsonl_last_update(run, extend):
    rows = read_jsonl(run.file("extend_evals.jsonl" if extend else "evals.jsonl"))
    return rows[-1]["update"] if rows else -1


def tail_score(evals, n):
    """最后 n 次评测的平均（百分数）。"""
    last = evals[-n:]
    return {k: 100 * sum(e[k] for e in last) / len(last) for k in ("success", "valid_seen", "valid_unseen")}


# ---------------------------------------------------------------- 入口
def run_path(arm, seed, tag=None):
    if tag:
        return os.path.join(study_root(), "smoke", tag)
    return os.path.join(study_root(), f"seed{seed}", f"arm{arm}")


def budget_path():
    return os.path.join(study_root(), "budget.json")


def load_grid(cfg, arm, seed):
    """评测点由④第一遍定，两遍所有运行共用。"""
    if arm == protocol.REFERENCE_ARM and seed == protocol.SEEDS[0]:
        return None
    b = read_json(budget_path())
    if b is None:
        raise SystemExit(f"还没有 budget.json：先跑完 --arm {protocol.REFERENCE_ARM} --seed {protocol.SEEDS[0]}")
    if b["config_hash"] != protocol.config_hash(cfg):
        raise SystemExit("budget.json 的冻结参数与现在不一致")
    return b["grid"]


def load_check1(cfg, override):
    """第一道检查没通过就不训练；硬要训练必须写明理由，理由会记进运行信息。返回 (难度曲线的计数, 理由或 None)。"""
    c = read_json(os.path.join(study_root(), "check1", "done.json"))
    if c is None:
        raise SystemExit("还没有第一道检查的结果：先跑 python -m agentrl.check_one")
    info = read_json(os.path.join(study_root(), "check1", "run.json"))
    if info["config_hash"] != protocol.config_hash(cfg):
        raise SystemExit("第一道检查的冻结参数与现在不一致")
    if not c["passed"] and not override:
        raise SystemExit("第一道检查没有通过，不训练。确实要继续请加 --accept-check1 \"理由\"")
    if "counts" not in c:
        raise SystemExit("第一道检查没有跑完，缺少难度曲线")
    return c["counts"], (override if not c["passed"] else None)


def finish_main(run, trainer, cfg, arm, seed, write_budget):
    s = trainer.state
    evals = read_jsonl(run.file("evals.jsonl"))
    n = cfg["train"]["score_evals"]
    out = {"arm": arm, "seed": seed, "updates": s.update, "steps": s.stats.model_steps, "prefix_steps": s.stats.prefix_steps,
           "env_errors": s.stats.env_errors, "tokens": s.stats.tokens, "score": tail_score(evals, n), "last_evals": [e["update"] for e in evals[-n:]],
           "budget": trainer.grid[-1] if trainer.grid else s.stats.model_steps}
    out["overshoot"] = out["steps"] - out["budget"]
    if write_budget:
        write_json(budget_path(), {"grid": [e["grid_steps"] for e in evals], "budget": s.stats.model_steps, "config_hash": protocol.config_hash(cfg),
                                   "from": f"arm{arm} seed{seed}"})
    run.finish(out)
    log(f"结束：{out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="训练一种方法、一个种子")
    ap.add_argument("--arm", type=int, required=True, choices=sorted(protocol.ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--extend", action="store_true", help="接着已经结束的运行，补满 75 次更新")
    ap.add_argument("--accept-check1", metavar="理由")
    ap.add_argument("--set", action="append", metavar="键=值")
    ap.add_argument("--smoke", metavar="名字", help="冒烟：写到 smoke/名字，不要求第一道检查，可以改任何参数")
    ap.add_argument("--max-updates", type=int, help="只给冒烟用")
    ap.add_argument("--eval-games", type=int, help="只给冒烟用")
    ap.add_argument("--stop-after", type=int, help="只给冒烟用：到这次更新就当作发现了 STOP")
    args = ap.parse_args(argv)
    overrides = parse_set(args.set)
    if not args.smoke:
        if args.max_updates or args.eval_games or args.stop_after or any(k.partition(".")[2] not in protocol.MEMORY_KEYS for k in overrides):
            raise SystemExit("正式运行只能改显存设置（微批量、vLLM 显存占比）")
        if args.seed not in protocol.SEEDS:
            raise SystemExit(f"正式运行的种子只有 {protocol.SEEDS}")
    cfg = protocol.frozen(overrides)
    path = run_path(args.arm, args.seed, args.smoke)
    if args.smoke:
        counts, grid, overridden = SMOKE_COUNTS, None, None
    else:
        counts, overridden = load_check1(cfg, args.accept_check1)
        grid = load_grid(cfg, args.arm, args.seed)
    if args.extend:
        if args.smoke is None and args.arm != protocol.EXTEND_ARM:
            raise SystemExit(f"只有 --arm {protocol.EXTEND_ARM} 需要补满 75 次更新")
        if read_json(os.path.join(path, "done.json")) is None:
            raise SystemExit("这次运行还没有到总步数，不能补")
        if os.path.exists(os.path.join(path, "extend_done.json")):
            raise SystemExit("已经补满过了")
    elif os.path.exists(os.path.join(path, "done.json")):
        raise SystemExit("这次运行已经结束，拒绝覆盖")
    info = run_info("train", cfg, arm=args.arm, seed=args.seed, name=protocol.ARMS[args.arm]["name"], accept_check1=overridden, smoke=args.smoke)
    resume = args.resume or args.extend
    try:
        run = RunDir(path, info, resume)
    except RunExists as e:
        raise SystemExit(str(e))

    def body():
        latest = read_json(run.file("ckpt", "latest.json")) if resume else None
        start = latest["update"] if latest else 0
        updates = args.max_updates or cfg["train"]["budget_updates"]
        bench = real_bench(cfg, "actor_rollout_ref", generation_seed=1000 + 100 * args.seed + 7919 * start, total_updates=10000)
        try:
            tr = Trainer(run, bench, cfg, args.arm, args.seed, grid, updates, args.eval_games, args.extend, counts, resume, args.stop_after)
            tr.loop()
            if args.extend:
                evals = read_jsonl(run.file("extend_evals.jsonl"))
                write_json(run.file("extend_done.json"), {
                    "updates": tr.state.update, "steps": tr.state.stats.model_steps, "last_evals": [e["update"] for e in evals[-3:]],
                    "score": tail_score(evals, cfg["train"]["score_evals"]) if evals else None})
            else:
                finish_main(run, tr, cfg, args.arm, args.seed, write_budget=grid is None and not args.smoke)
        finally:
            bench.close()

    run_guarded(run, "train", body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
