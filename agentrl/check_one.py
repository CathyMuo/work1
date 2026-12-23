# -*- coding: utf-8 -*-
"""第一道检查：不训练，只看这个办法有没有用武之地。

用法：python -m agentrl.check_one [--resume] [--part replay]

甲 replay ：200 道训练题按标准走法逐步执行，必须全部成功（只用 CPU）
乙 scratch：128 道训练题从头做，每题 8 次，看白跑的组多不多
丙 calib  ：另取一批题，在每个起点各跑若干组，画出难度曲线
丁 tuned  ：按丙的曲线给乙那 128 道题定起点，再跑一遍
戊 base   ：没训练过的模型在 274 道验证题上的分数，只当基线，不设门槛
"""
import argparse
import os
import random

from . import protocol
from .bench import Bench, env_workers, evaluate, make_group, real_bench, run_info
from .common import ENV_DATA, RunDir, RunExists, check_stop, log, need_env, parse_set, read_json, run_guarded, study_root, write_json, write_jsonl_gz
from .curve import SCRATCH, Curve, plan_group, start_of
from .games import TASK_TYPES, find_data_root, load_index, stratified
from .rollout import Stats, compact, group_episodes, is_mixed, summarize


def replay_check(pool, games, data_root, n, seed):
    """逐题执行标准走法。返回 {"n", "ok", "bad": [...]}。"""
    pick = sorted(games, key=lambda g: g.gid)
    random.Random(f"replay-{seed}").shuffle(pick)
    pick = pick[:n]
    bad = []
    for lo in range(0, len(pick), pool.n):
        part = pick[lo:lo + pool.n]
        for slot, g in enumerate(part):
            pool.start(slot, g.path(data_root), g.walkthrough)
        got = pool.collect()
        for slot, g in enumerate(part):
            status, val = got[slot]
            if status != "ok":
                bad.append([g.gid, val])
            elif not val[-1][2]:
                bad.append([g.gid, "走完没有成功"])
            elif any(won for _, _, won in val[:-1]):
                bad.append([g.gid, "没走完就成功了"])
    return {"n": len(pick), "ok": len(pick) - len(bad), "bad": bad[:20]}


def calib_plan(games, n_per_cell, group_size, exclude, rng):
    """丙要跑哪些格子：[(题型, 键, 题)]。同一题型各个起点尽量用同一批题，减少换题带来的波动。"""
    cells = []
    shuffled = stratified(games, 10 ** 9, rng, exclude)
    for t in TASK_TYPES:
        pool = shuffled[t]
        if not pool:
            continue
        cells += [(t, SCRATCH, g) for g in pool[:n_per_cell]]
        for r in range(1, max(g.length for g in pool)):
            fit = [g for g in pool if g.length > r][:n_per_cell]
            if len(fit) >= min(4, n_per_cell):
                cells += [(t, str(r), g) for g in fit]
    return cells


def cost_per_mixed(groups):
    """每个有成有败的组平均花多少步；一个都没有时返回 None。"""
    mixed = sum(is_mixed(g) for g in groups)
    return sum(e.n_steps for g in groups for e in g) / mixed if mixed else None


def gates(cfg, parts):
    """四道门槛。返回 {名字: {"value", "need", "pass"}}。"""
    c = cfg["check1"]
    lo, hi = c["band"]
    cur = Curve({t: {k: v for k, v in d.items()} for t, d in parts["calib"]["counts"].items()})
    in_band = {}
    for t in TASK_TYPES:
        fit = cur._fitted(t)
        in_band[t] = [k for k, p in fit.items() if lo <= p <= hi]
    base, tuned = parts["scratch"]["cost"], parts["tuned"]["cost"]
    ratio = None if tuned is None else (0.0 if base is None else tuned / base)
    wasted = 1.0 - parts["scratch"]["summary"]["mixed"]
    return {
        "replay": {"value": parts["replay"]["ok"], "need": parts["replay"]["n"], "pass": parts["replay"]["ok"] == parts["replay"]["n"]},
        "wasted": {"value": wasted, "need": c["min_wasted"], "pass": wasted >= c["min_wasted"]},
        "band": {"value": in_band, "need": [lo, hi], "pass": all(in_band.values())},
        "mixed": {"value": parts["tuned"]["summary"]["mixed"], "need": c["min_mixed"], "pass": parts["tuned"]["summary"]["mixed"] >= c["min_mixed"]},
        "cost": {"value": ratio, "need": c["max_cost_ratio"], "pass": ratio is not None and ratio < c["max_cost_ratio"]},
    }


def run_check(run, bench: Bench, cfg):
    c, size, full = cfg["check1"], cfg["check1"]["group_size"], cfg["train"]["max_steps"]
    train = bench.by_split["train"]
    rng = random.Random(f"check1-{c['seed']}")
    pick = list(train)
    rng.shuffle(pick)
    scratch_games = pick[:c["scratch_games"]]
    cells = calib_plan(train, c["calib_games"], size, {g.gid for g in scratch_games}, random.Random(f"calib-{c['seed']}"))
    parts = {}

    def part(name, body):
        path = run.file(f"part_{name}.json")
        parts[name] = read_json(path)
        if parts[name] is None:
            check_stop()
            log(f"第一道检查：{name} 开始")
            parts[name] = body()
            write_json(path, parts[name])
        log(f"第一道检查：{name} 完成 { {k: v for k, v in parts[name].items() if k in ('ok', 'n', 'summary', 'cost', 'success')} }")

    def sample(name, plan):
        """plan 是 [(题, 替走几步, 上限)]。"""
        stats = Stats()
        specs = [s for i, (g, prefix, cap) in enumerate(plan) for s in make_group(g, i, size, prefix, cap)]
        groups = group_episodes(bench.play(specs, stats))
        write_jsonl_gz(run.file("episodes", f"{name}.jsonl.gz"), [compact(e) for g in groups for e in g])
        return groups, stats

    def do_scratch():
        groups, stats = sample("scratch", [(g, 0, full) for g in scratch_games])
        return {"summary": summarize(groups), "cost": cost_per_mixed(groups), "stats": stats.to_json(),
                "wins": [sum(e.won for e in g) for g in groups]}

    def do_calib():
        plan = [(g, 0, full) if key == SCRATCH else (g, g.length - int(key), protocol.midstart_cap(int(key), cfg["midstart"])) for _, key, g in cells]
        groups, stats = sample("calib", plan)
        counts = {}
        for (t, key, _), g in zip(cells, groups):
            cell = counts.setdefault(t, {}).setdefault(key, [0, 0])
            cell[0] += sum(e.won for e in g)
            cell[1] += len(g)
        return {"counts": counts, "table": Curve(counts).table(), "stats": stats.to_json()}

    def do_tuned():
        cur = Curve(parts["calib"]["counts"])
        plans = [plan_group(g, cur, cfg["midstart"]) for g in scratch_games]
        groups, stats = sample("tuned", [(p["game"], *start_of(p, full, cfg["midstart"])) for p in plans])
        return {"summary": summarize(groups), "cost": cost_per_mixed(groups), "stats": stats.to_json(),
                "starts": [p["r"] for p in plans], "wins": [sum(e.won for e in g) for g in groups]}

    part("replay", lambda: replay_check(bench.pool, train, bench.data_root, c["replay_games"], c["seed"]))
    if parts["replay"]["ok"] != parts["replay"]["n"]:
        log("标准走法没有全部重放成功，后面的检查不做了，先查原因")
        run.finish({"passed": False, "gates": {"replay": {"value": parts["replay"]["ok"], "need": parts["replay"]["n"], "pass": False}}, "parts": parts})
        return False
    part("scratch", do_scratch)
    part("calib", do_calib)
    part("tuned", do_tuned)
    part("base", lambda: evaluate(bench))
    g = gates(cfg, parts)
    passed = all(x["pass"] for x in g.values())
    run.finish({"passed": passed, "gates": g, "counts": parts["calib"]["counts"], "base_success": parts["base"]["success"]})
    for name, x in g.items():
        log(f"  {'过' if x['pass'] else '没过'}  {name}: {x['value']}（门槛 {x['need']}）")
    log("第一道检查" + ("通过" if passed else "没有通过，不要开始训练"))
    return passed


def main(argv=None):
    ap = argparse.ArgumentParser(description="第一道检查（不训练）")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--part", choices=["all", "replay"], default="all", help="replay 只重放标准走法，不占卡，不写运行目录")
    ap.add_argument("--set", action="append", metavar="键=值", help="只用于显存设置，例如 train.gpu_memory_utilization=0.4")
    args = ap.parse_args(argv)
    cfg = protocol.frozen(parse_set(args.set))
    if args.part == "replay":
        from .envpool import EnvPool
        data_root = find_data_root(need_env(ENV_DATA))
        games = load_index(data_root, os.path.join(study_root(), "games.jsonl"))
        with EnvPool(env_workers()) as pool:
            got = replay_check(pool, [g for g in games if g.split == "train"], data_root, cfg["check1"]["replay_games"], cfg["check1"]["seed"])
        print(f"REPLAY ok={got['ok']}/{got['n']} {'PASS' if got['ok'] == got['n'] else 'FAIL'}")
        for gid, why in got["bad"]:
            print("  ", gid, why)
        return 0 if got["ok"] == got["n"] else 1
    try:
        run = RunDir(os.path.join(study_root(), "check1"), run_info("check1", cfg, arm=None, seed=cfg["check1"]["seed"]), args.resume)
    except RunExists as e:
        raise SystemExit(str(e))

    def body():
        bench = real_bench(cfg, "rollout", generation_seed=cfg["check1"]["seed"] % 100000, total_updates=1)
        try:
            return run_check(run, bench, cfg)
        finally:
            bench.close()

    return 0 if run_guarded(run, "check1", body) else 1


if __name__ == "__main__":
    raise SystemExit(main())
