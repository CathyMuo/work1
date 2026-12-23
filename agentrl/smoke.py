# -*- coding: utf-8 -*-
"""分级冒烟。用法：python -m agentrl.smoke --step sample|train|resume|full

sample：四卡只采样，看提示和回答长什么样、同题 8 条是不是各不相同
train ：六种训练法里最复杂的三种各做 2 次小更新，看权重同步、显存、补采与半路起步
resume：做 2 次更新后停下，再从断点接着做到 4 次
full  ：正式大小做 2 次更新并完整评测一次，量每次更新的时间和显存

前三步用较大的学习率，好看出权重确实在变；这些运行只用来查错，分数没有意义。
每一步都另起目录，不覆盖旧的；检查完自动删掉本步写的断点（每份约 37 GB）。
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

from . import protocol
from .common import REPO, check_stop, read_json, read_jsonl, study_root

SMALL = {"train.groups_per_update": 4, "train.max_steps": 12, "train.eval_every": 2, "train.lr": 5e-5, "midstart.min_scratch_groups": 1, "resample.max_rounds": 2}
MAX_PROB_DIFF = 0.03


class Checks:
    def __init__(self, step):
        self.step, self.bad = step, 0

    def ok(self, name, cond, text=""):
        self.bad += not cond
        print(f"SMOKE {self.step} {'PASS' if cond else 'FAIL'} {name} {text}".rstrip(), flush=True)

    def info(self, text):
        print(f"SMOKE {self.step} INFO {text}", flush=True)


def new_tag(step):
    i = 1
    while os.path.exists(os.path.join(study_root(), "smoke", f"{step}-{i}")):
        i += 1
    return f"{step}-{i}"


def call(arm, tag, sets, *extra):
    cmd = [sys.executable, "-m", "agentrl.train", "--arm", str(arm), "--seed", "1", "--smoke", tag, *extra]
    for k, v in sets.items():
        cmd += ["--set", f"{k}={v}"]
    t0 = time.time()
    code = subprocess.call(cmd, cwd=REPO)
    return code, os.path.join(study_root(), "smoke", tag), time.time() - t0


def drop_ckpt(path):
    d = os.path.join(path, "ckpt")
    if os.path.isdir(d):
        shutil.rmtree(d)


def check_updates(c, name, rows, n):
    c.ok(f"{name}.updates", len(rows) == n, f"{len(rows)}/{n}")
    if not rows:
        return
    pd = [r["model"]["check/prob_diff_mean"] for r in rows]
    gap = [r["model"]["check/ref_gap_mean"] for r in rows]
    c.ok(f"{name}.weight_sync", max(pd) < MAX_PROB_DIFF, "prob_diff=" + ",".join(f"{x:.4f}" for x in pd))
    stale = rows[-1]["model"]["check/rollout_ref_diff"]
    c.ok(f"{name}.sampler_follows_training", pd[-1] < stale, f"to_current={pd[-1]:.4f} to_original={stale:.4f}")
    c.ok(f"{name}.model_moves", gap[-1] > gap[0] and gap[-1] > 1e-4, "ref_gap=" + ",".join(f"{x:.5f}" for x in gap))
    c.ok(f"{name}.env_errors", rows[-1]["env_errors"] == 0, str(rows[-1]["env_errors"]))
    last = rows[-1]
    c.info(f"{name} mem={last['model']['perf/max_memory_allocated_gb']:.1f}GB steps={[r['steps_now'] for r in rows]} sec={[round(r['time_total']) for r in rows]} "
           f"ok={[round(r['all']['success'], 2) for r in rows]} fmt={[round(r['all']['valid_format'], 2) for r in rows]} info={last['info']}")


def step_sample(c):
    from .bench import make_group, real_bench
    from .rollout import Stats, group_episodes, summarize
    cfg = protocol.frozen()
    bench = real_bench(cfg, "rollout", generation_seed=7, total_updates=1)
    try:
        games = bench.by_split["train"][::500][:8]
        specs = [s for i, g in enumerate(games) for s in make_group(g, i, 8, 0 if i < 4 else g.length - 1, 12)]
        stats, t0 = Stats(), time.time()
        groups = group_episodes(bench.play(specs, stats))
        sec = time.time() - t0
        for i, g in enumerate(groups):
            first = {tuple(e.steps[0].response_ids) for e in g}
            c.ok(f"group{i}.diverse", len(first) > 1, f"distinct_first_answers={len(first)}/8 prefix={g[0].spec.prefix}")
        s = summarize(groups)
        c.ok("format", s["valid_format"] > 0.5, f"{s['valid_format']:.2f}")
        c.ok("env_errors", stats.env_errors == 0, str(stats.env_errors))
        near = sum(e.won for g in groups[4:] for e in g)
        c.ok("one_step_left_solvable", near > 0, f"{near}/32 (started one step before the end)")
        c.info(f"steps={stats.model_steps} sec={sec:.0f} answer_tokens={s['response_tokens']:.0f} unfinished={s['response_cut']} prompt_cut={s['prompt_cut']}")
        for g in (groups[0], groups[4]):
            x = g[0].steps[0]
            print("----- prompt -----\n" + bench.codec.tok.decode(x.prompt_ids) + "\n----- answer -----\n" + x.text + "\n------------------", flush=True)
    finally:
        bench.close()


def step_train(c):
    for arm in (6, 5, 3):
        check_stop()
        code, path, sec = call(arm, new_tag(f"train-arm{arm}"), SMALL, "--max-updates", "2", "--eval-games", "16")
        c.ok(f"arm{arm}.exit", code == 0, f"code={code} sec={sec:.0f}")
        check_updates(c, f"arm{arm}", read_jsonl(os.path.join(path, "metrics.jsonl")), 2)
        ev = read_jsonl(os.path.join(path, "evals.jsonl"))
        c.ok(f"arm{arm}.eval", len(ev) == 1 and ev[0]["n"] == 16, f"evals={len(ev)}")
        drop_ckpt(path)


def step_resume(c):
    tag = new_tag("resume")
    code, path, _ = call(6, tag, SMALL, "--max-updates", "4", "--eval-games", "16", "--stop-after", "2")
    c.ok("stop.exit", code == 3, f"code={code}")
    latest = read_json(os.path.join(path, "ckpt", "latest.json"))
    c.ok("stop.checkpoint", bool(latest) and latest["update"] == 2, str(latest))
    if code != 3:
        return
    code, path, _ = call(6, tag, SMALL, "--max-updates", "4", "--eval-games", "16", "--resume")
    c.ok("resume.exit", code == 0, f"code={code}")
    rows = read_jsonl(os.path.join(path, "metrics.jsonl"))
    c.ok("resume.sequence", [r["update"] for r in rows] == [1, 2, 3, 4], str([r["update"] for r in rows]))
    check_updates(c, "resume", rows, 4)
    if len(rows) == 4:
        gap = [r["model"]["check/ref_gap_mean"] for r in rows]
        c.ok("resume.weights_restored", gap[2] >= 0.5 * gap[1], f"ref_gap before_stop={gap[1]:.5f} after_resume={gap[2]:.5f}")
    drop_ckpt(path)


def step_full(c):
    code, path, sec = call(4, new_tag("full"), {"train.eval_every": 2}, "--max-updates", "2")
    c.ok("exit", code == 0, f"code={code} sec={sec:.0f}")
    rows, ev = read_jsonl(os.path.join(path, "metrics.jsonl")), read_jsonl(os.path.join(path, "evals.jsonl"))
    c.ok("updates", len(rows) == 2, str(len(rows)))
    if rows:
        x = rows[-1]
        c.ok("weight_sync", x["model"]["check/prob_diff_mean"] < MAX_PROB_DIFF, f"{x['model']['check/prob_diff_mean']:.4f}")
        c.ok("group_size", all(r["all"]["groups"] == 16 for r in rows))
        c.info(f"steps={[r['steps_now'] for r in rows]} rollout_sec={[round(r['time_rollout']) for r in rows]} total_sec={[round(r['time_total']) for r in rows]} "
               f"mem={x['model']['perf/max_memory_allocated_gb']:.1f}GB reserved={x['model']['perf/max_memory_reserved_gb']:.1f}GB")
        c.info(f"75 updates at this speed: {75 * x['time_total'] / 3600:.1f} h (upper bound, episodes get shorter while learning)")
    c.ok("eval", len(ev) == 1 and ev[0]["n"] == 274, f"n={ev[0]['n'] if ev else 0} success={100 * ev[0]['success'] if ev else 0:.2f} sec={ev[0]['time'] if ev else 0:.0f}")
    drop_ckpt(path)


STEPS = {"sample": step_sample, "train": step_train, "resume": step_resume, "full": step_full}


def main(argv=None):
    ap = argparse.ArgumentParser(description="分级冒烟")
    ap.add_argument("--step", choices=list(STEPS), required=True)
    args = ap.parse_args(argv)
    check_stop()
    c = Checks(args.step)
    STEPS[args.step](c)
    print(f"SMOKE {args.step} {'PASS' if not c.bad else 'FAIL'} failed_checks={c.bad}")
    return 1 if c.bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
