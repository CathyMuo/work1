"""HotpotQA 单 GPU 顺序运行入口。"""

import argparse
import fcntl
import json
import os
from pathlib import Path

from .jobs import Run
from .protocol import (FUSION_TAU, PINS, REPO, TARGET, TOLERANCE, WEIGHTS, atomic,
                       decision, digest, file_hash, inspect_engine, load, manifest_ids,
                       next_threshold, prepare, require, seal, slices, verify_files)
from .retrieval import settings
from .scoring import compare


def smoke(run):
    summary = {}
    for arm, tau in (("fusion", FUSION_TAU), ("margin", next_threshold([]))):
        predictions, info = run.evaluate(f"smoke-{arm}", arm, "train", 10, tau, score=True)
        if arm == "fusion":
            fingerprint = digest([[o["qid"], o["prediction"], o["retrieve_count"]]
                                  for o in predictions])
            info["matches_training_prefix"] = fingerprint == PINS["train_prefix"]
        summary[arm] = info
    seal(run.job / "smoke.json", summary)
    return summary


def calibrate(run):
    # 同场重测固定融合点，绝不以新的观测值替换历史目标。
    _, reference = run.evaluate("train-fusion", "fusion", "train", 200, FUSION_TAU)
    trials = []
    result = None
    if abs(reference["calls"] - TARGET) > TOLERANCE:
        result = dict(state="fusion_outside_target")
    while result is None:
        tau = next_threshold(trials)
        _, info = run.evaluate(f"train-margin-{len(trials)+1}", "margin", "train", 200, tau)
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
    for arm, tau in (("fusion", FUSION_TAU), ("margin", selection["tau"])):
        predictions, info = run.evaluate(f"dev-{arm}", arm, "dev", 1000, tau, score=True)
        counts[arm] = [o["retrieve_count"] for o in predictions]
        reports[arm] = dict(tau=tau, **info)
    paired = compare(counts["fusion"], counts["margin"])
    for metric in ("em", "f1", "empty_em", "empty_f1"):
        paired["delta_" + metric] = (reports["fusion"]["scoring"][metric]
                                     - reports["margin"]["scoring"][metric])
    seal(run.job / "calls.json", counts)
    seal(run.job / "summary.json", dict(
        protocol=run.identity, code=run.protocol["code"], pins=digest(PINS),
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
    return dict(engine=digest(PINS["engine"]), demos=PINS["demos"],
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
    card = "" if action == "check" else required("GPU")
    job.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (job / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic(job / "state.json", {"state": "checking", "action": action})
        try:
            verify_files(model, PINS["model"])
            prepare(job, groups)
            run = Run(job, assets, model, service, groups, card, lock.fileno())
            run.preflight()
            result = dict(state="checked", protocol=run.identity)
            if action != "check":
                atomic(job / "state.json", dict(state="running", action=action, protocol=run.identity))
                result = smoke(run)
            if action in ("calibrate", "run", "all"):
                result = calibrate(run)
            if action in ("run", "all"):
                result = formal(run, result)
        except BaseException as error:
            atomic(job / "state.json", dict(state="stopped", action=action,
                                             error=type(error).__name__))
            raise
        atomic(job / "state.json", dict(state="completed", action=action, protocol=run.identity))
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    audit = modes.add_parser("inspect", help="仅核验私有源码、示例和原题单")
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
        result = dict(last=load(job / "state.json"),
                      sealed=sorted(str(p.parent.relative_to(job)) for p in job.glob("*/*/sealed.json")))
        if (job / "selection.json").is_file():
            result["selection"] = load(job / "selection.json")
    else:
        result = launch(args.action)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
