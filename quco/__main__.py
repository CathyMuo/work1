"""Validate, smoke, schedule, resume and seal the fixed eight-cell QuCo matrix."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .plan import MATRIX, atomic, build, digest, read, read_config
from .results import combine, locked, partition, work
from .runtime import offline
from .services import Services


def gpu_list(value):
    cards = value.split(",") if value else []
    if not cards or any(not c.isascii() or not c.isdecimal() or str(int(c)) != c for c in cards):
        raise ValueError("provide explicit unique numeric GPU slots")
    if len(set(cards)) != len(cards):
        raise ValueError("duplicate GPU slots")
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if allowed is not None and not set(cards) <= set(allowed.split(",")):
        raise ValueError("requested GPU outside inherited CUDA_VISIBLE_DEVICES")
    return cards


def slots_for(cards, requested, peak=None):
    # Parent is CPU-only. Concurrency is an upper bound, never a device discovery switch.
    if requested < 1 or (peak is None and requested != 1):
        raise ValueError("smoke must use one worker per assigned GPU")
    slots = []
    for card in cards:
        free = int(subprocess.check_output(
            ["nvidia-smi", "-i", card, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=15).strip())
        if peak is None:
            capacity = 1
        else:
            capacity = int(max(0, free - 2048) // (math.ceil(peak * 1.20) + 1024))
        print(f"GPU {card}: free MiB={free}, concurrent limit={min(requested, capacity)}",
              flush=True)
        slots.extend([card] * min(requested, capacity))
    if not slots:
        raise ValueError("insufficient free GPU memory for smoke-derived peak")
    return slots


def dispatch(cfg, source, phase, jobs, slots):
    running = {}
    failed = []
    try:
        while jobs or running:
            for slot, gpu in enumerate(slots):
                if slot in running or not jobs:
                    continue
                cell, part = jobs.pop(0)
                folder, _ = partition(cfg, cell, phase, part)
                folder.mkdir(parents=True, exist_ok=True)
                cmd = [sys.executable, "-B", "-m", "quco", "_worker", "--config", str(source),
                       "--job", phase, cell, str(part)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                           PYTHONHASHSEED=str(cfg["seed"]))
                with (folder / f"worker-{time.time_ns()}.log").open("xb") as log:
                    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                running[slot] = p, cell, part, folder
                print(f"start {cell}/{part} on GPU {gpu}", flush=True)
            for slot, (p, cell, part, folder) in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del running[slot]
                if rc or not (folder / "done.json").is_file():
                    failed.append(f"{cell}/{part}")
                    atomic(folder / f"exit-{time.time_ns()}.json", dict(exit_code=rc))
                    # Failures are isolated. Do not burn the rest of this cell on a bad config.
                    jobs[:] = [j for j in jobs if j[0] != cell]
                print(f"exit {cell}/{part}: {rc}", flush=True)
            if running:
                time.sleep(0.5)
    finally:
        for p, *_ in running.values():
            p.terminate()
        for p, *_ in running.values():
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    if failed:
        raise RuntimeError(f"failed shards: {failed}; inspect private logs, then resume")


def progress(cfg, phase):
    for cell in MATRIX:
        done = saved = failures = 0
        parts = 1 if phase == "smoke" else cfg["shards"]
        for i in range(parts):
            path, _ = partition(cfg, cell, phase, i)
            done += (path / "done.json").is_file()
            saved += sum(1 for _ in (path / "items").glob("*.json"))
            failures += sum(1 for _ in path.glob("exit-*.json"))
        print(f"{phase} {cell}: {done}/{parts} sealed, {saved} rows, {failures} past exits")


def summary(cfg, plan, cells, phase):
    return {cell: combine(cfg, plan, cell, phase) for cell in cells}


def schedule(args, cfg, plan):
    phase = "smoke" if args.action == "smoke" else "formal"
    cells = args.only or MATRIX
    jobs = []
    for part in range(1 if phase == "smoke" else cfg["shards"]):
        for cell in cells:
            folder, _ = partition(cfg, cell, phase, part)
            if not (folder / "done.json").exists():
                jobs.append((cell, part))
    cards = gpu_list(args.gpus)
    peak = None
    if phase == "formal":
        probe = summary(cfg, plan, cells, "smoke")
        peak = max(cell["totals"]["reserved_mib"] for cell in probe.values())
        if peak <= 0:
            raise ValueError("invalid smoke peak")
    if jobs:
        slots = slots_for(cards, args.per_gpu, peak)
        dispatch(cfg, args.config.resolve(), phase, jobs, slots)
    for cell, result in summary(cfg, plan, cells, phase).items():
        print(json.dumps({cell: result}, sort_keys=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "smoke", "run", "status", "merge", "_worker"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpus", help="allocated physical GPU numbers, comma separated")
    parser.add_argument("--per-gpu", type=int, default=1, help="maximum concurrent workers per GPU")
    parser.add_argument("--only", nargs="+", choices=MATRIX, help="select smoke/run cells")
    parser.add_argument("--job", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    offline()
    os.umask(0o077)
    cfg = read_config(args.config)
    root = Path(cfg["output"])
    manifest = root / "protocol.json"
    if args.action == "status":
        for phase in ("smoke", "formal"):
            progress(cfg, phase)
        return
    if args.action == "_worker":
        if not args.job or len(gpu_list(os.environ.get("CUDA_VISIBLE_DEVICES"))) != 1:
            parser.error("use the launcher")
        phase, cell, part = args.job
        plan = build(cfg, read(manifest))
        work(cfg, plan, cell, phase, int(part))
        return
    if args.only and (args.action not in ("smoke", "run") or len(args.only) != len(set(args.only))):
        parser.error("--only requires distinct smoke/run cells")
    with locked(root / "launcher.lock"):
        if args.action == "check":
            plan = build(cfg)
            if manifest.exists() and read(manifest) != plan:
                raise ValueError("use a new output directory for a changed protocol")
            svc = None
            try:
                svc = Services(cfg["services"], root / "probes")
                svc.check()
            except Exception as exc:
                atomic(root / "probe.json", {"id": plan["id"], "ok": False,
                                              "error": type(exc).__name__,
                                              "counters": svc.stats if svc else {}})
                raise
            atomic(root / "probe.json", {"id": plan["id"], "ok": True, "counters": svc.stats})
            atomic(manifest, plan)
            print(json.dumps(dict(protocol=plan, probes=svc.stats), sort_keys=True))
            return
        if not manifest.is_file():
            parser.error("run check first")
        plan = build(cfg)
        if read(manifest) != plan:
            raise ValueError("frozen assets changed, use a new run directory")
        if args.action == "merge":
            target = root / "summary.json"
            target.unlink(missing_ok=True)
            merged = summary(cfg, plan, MATRIX, "formal")
            report = dict(protocol=plan, cells=merged, summary_sha256=digest(merged))
            atomic(target, report)
            print(json.dumps(report, sort_keys=True))
            return
        probe = read(root / "probe.json")
        if probe["id"] != plan["id"] or not probe["ok"]:
            raise ValueError("last probe failed: repeat check before launching")
        schedule(args, cfg, plan)


if __name__ == "__main__":
    main()
