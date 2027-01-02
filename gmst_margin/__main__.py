"""HotpotQA 同机独立单卡进程入口。"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import time

from .accounting import accounting
from .jobs import Run
from .parallel import cancellation, ensure_running, requested
from .protocol import (FUSION_TAU, PINS, REPO, TARGET, TOLERANCE, WEIGHTS, atomic,
                       decision, digest, engine_identity, file_hash, inspect_engine, load, manifest_ids,
                       next_threshold, prepare, require, seal, slices, verify_files)
from .retrieval import settings
from .scoring import compare


def smoke(run):
    summary = {}
    arms = (("fusion", FUSION_TAU), ("margin", next_threshold([])))
    jobs = run.batch([(f"smoke-{arm}", arm, "train", 10, tau, True) for arm, tau in arms])
    for arm, _ in arms:
        predictions, info = jobs[f"smoke-{arm}"].result()
        if arm == "fusion":
            fingerprint = digest([[o["qid"], o["prediction"], o["retrieve_count"]]
                                  for o in predictions])
            info["matches_training_prefix"] = fingerprint == PINS["train_prefix"]
        summary[arm] = info
    seal(run.job / "smoke.json", summary)
    return summary


def candidate(number, tau):
    return (f"train-margin-{number}-t{round(tau * 10000):04d}", "margin", "train", 200, tau)


def wave(run, trials):
    number = len(trials) + 1
    tau = next_threshold(trials)
    root = candidate(number, tau)
    tasks = [root]
    # 已封存的父节点只做回放，不再派发两条可能的子路径。
    if (run.lookahead and number in (1, 3, 5) and len(run.devices) >= 3
            and not (run.job / root[0] / "infer" / "sealed.json").exists()):
        for count in (TARGET, TARGET + 1):
            child = next_threshold(trials + [dict(tau=tau, calls=count)])
            tasks.append(candidate(number + 1, child))
    return tasks


def calibrate(run):
    fusion = ("train-fusion", "fusion", "train", 200, FUSION_TAU)
    trials = []
    initial = [fusion]
    if len(run.devices) > 1 and not (run.job / fusion[0] / "infer" / "sealed.json").exists():
        initial += wave(run, trials)
    pending = run.batch(initial)
    _, reference = pending[fusion[0]].result()
    result = None
    if abs(reference["calls"] - TARGET) > TOLERANCE:
        result = dict(state="fusion_outside_target")
    # 只有串行二分实际访问的 Future 可被取值。未用预跑即使失败也不可改变路径。
    while result is None:
        tau = next_threshold(trials)
        key = candidate(len(trials) + 1, tau)[0]
        if key not in pending:
            pending = run.batch(wave(run, trials))
        _, info = pending[key].result()
        trials.append(dict(tau=tau, calls=info["calls"]))
        result = decision(trials)
    report = dict(protocol=run.identity, target=TARGET, fusion_calls=reference["calls"],
                  trials=trials, **result)
    seal(run.job / "selection.json", report)
    require(report["state"] == "selected", "训练调用失配，见 selection.json，停止正式运行")
    return report


def formal(run, selection):
    require(selection["state"] == "selected" and selection["protocol"] == run.identity
            and load(run.job / "selection.json") == selection, "校准未封存")
    reports, counts = {}, {}
    arms = (("fusion", FUSION_TAU), ("margin", selection["tau"]))
    jobs = run.batch([(f"dev-{arm}", arm, "dev", 1000, tau, True) for arm, tau in arms])
    for arm, tau in arms:
        predictions, info = jobs[f"dev-{arm}"].result()
        counts[arm] = [o["retrieve_count"] for o in predictions]
        reports[arm] = dict(tau=tau, **info)
    paired = compare(counts["fusion"], counts["margin"])
    for metric in ("em", "f1", "empty_em", "empty_f1"):
        paired["delta_" + metric] = (reports["fusion"]["scoring"][metric]
                                     - reports["margin"]["scoring"][metric])
    seal(run.job / "calls.json", counts)
    seal(run.job / "summary.json", dict(
        protocol=run.identity, code=run.protocol["code"], pins=digest(PINS),
        engine=run.protocol["engine"],
        index=digest(run.protocol["index"]), device=load(run.job / "device.json"),
        matches_historical_es=run.protocol["index"]["matches_historical_es"],
        train_order=PINS["train"]["order"], dev_order=PINS["dev"]["order"],
        seed=42, source="factory_paired", selection=selection, formal=reports, paired=paired,
        state="close_calls" if paired["close_calls"] else "different_call_points",
        per_item_sha256=file_hash(run.job / "calls.json")))
    return load(run.job / "summary.json")


def inspect(src, train_ids, dev_ids):
    inspect_engine(src)
    for name, path in (("train", train_ids), ("dev", dev_ids)):
        manifest_ids(path, name)
    identity = engine_identity(src)
    return dict(engine=identity["sha256"], engine_profile=identity["profile"], demos=PINS["demos"],
                train=PINS["train"]["order"], dev=PINS["dev"]["order"],
                initial_weights=WEIGHTS, fusion_tau=FUSION_TAU, margin_start=next_threshold([]),
                command_inputs=["main.py -c request.json", "evaluate_.py --dir results/0"])


def required(name):
    value = os.getenv(name, "").strip()
    require(value, f"请指定 {name}")
    return value


def directory(name):
    path = Path(required(name))
    require(path.is_absolute() and not path.resolve().is_relative_to(REPO),
            f"{name} 必须是仓库外的绝对路径")
    return path.resolve()


def launch(action):
    assets = directory("ASSETS")
    groups = slices(assets)
    if action == "dry-run":
        result = inspect(assets / "src", assets / "train-qids.json", assets / "dev-qids.json")
        result.update(input_sizes={key: len(rows) for key, rows in groups.items()})
        return result
    job = directory("JOB")
    model = directory("QWEN3_DIR")
    require(not job.is_relative_to(model) and not job.is_relative_to(assets),
            "JOB 需独立于模型和原始数据目录")
    service = settings(required("BM25_URL"), required("BM25_KIND"), os.getenv("WIKI_SNAPSHOT", ""))
    cards = [] if action == "check" else requested()
    job.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (job / "launcher.lock").open("a") as lock, cancellation() as stop:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (job / "protocol.json").exists():
            frozen = load(job / "protocol.json")
            require(frozen.get("schema") == 2 and
                    frozen.get("engine") == engine_identity(assets / "src"),
                    "旧封存版本或引擎不同，请另建 JOB")
        else:
            require(not (job / "device.json").exists() and not (job / "selection.json").exists()
                    and not any(job.glob("*/*/sealed.json")) and not any(job.glob("*/*/*/dispatch.json")),
                    "发现缺少协议的旧封存，请检查 JOB")
        started = time.monotonic()
        stamp = time.time_ns()
        state = dict(state="checking", action=action, started_ns=stamp)
        atomic(job / "state.json", state)
        try:
            verify_files(model, PINS["model"])
            prepare(job, groups)
            run = Run(job, assets, model, service, groups, cards, lock.fileno(), stop)
            run.preflight()
            state.update(protocol=run.identity)
            result = dict(state="checked", protocol=run.identity)
            if action != "check":
                state.update(state="running", cards=[d["index"] for d in run.devices],
                             lookahead=run.lookahead)
                atomic(job / "state.json", state)
                result = smoke(run)
            if action in ("calibrate", "run", "all"):
                result = calibrate(run)
            if action in ("run", "all"):
                result = formal(run, result)
            ensure_running(stop)
            state["state"] = "completed"
        except BaseException as error:
            state.update(state="stopped", error=type(error).__name__, reason=str(error)[:350])
            raise
        finally:
            state["wall_seconds"] = time.monotonic() - started
            atomic(job / "invocations" / f"{stamp}.json", state)
            try:
                atomic(job / "accounting.json", accounting(job))
            except (ValueError, KeyError, TypeError, OSError) as error:
                state["accounting_error"] = str(error)[:350]
                if state["state"] != "stopped":
                    state["state"] = "stopped"
                    raise
            finally:
                atomic(job / "state.json", state)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    audit = modes.add_parser("inspect", help="仅核验已登记引擎、示例和原题单")
    for arg in ("src", "train-ids", "dev-ids"):
        audit.add_argument("--" + arg, type=Path, required=True)
    for name in ("dry-run", "check", "smoke", "calibrate", "run", "all", "status"):
        modes.add_parser(name)
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.action == "inspect":
        result = inspect(args.src, args.train_ids, args.dev_ids)
    elif args.action == "status":
        job = directory("JOB")
        result = dict(last=load(job / "state.json"), **accounting(job))
        if (job / "selection.json").is_file():
            result["selection"] = load(job / "selection.json")
    else:
        result = launch(args.action)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
