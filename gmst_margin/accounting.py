"""独立记录调度墙钟、共享检索负载和未被二分选点使用的工作。"""

from .protocol import load


def accounting(job):
    selected = job / "selection.json"
    report = load(selected) if selected.is_file() else None
    if not isinstance(report, dict) or "trials" not in report:
        report = None
    consumed = {t["tau"] for t in report["trials"]} if report else set()
    attempts = []
    for path in sorted(job.glob("*/*/*/dispatch.json")):
        info = load(path)
        spec, gpu = info["spec"], info["gpu"]
        attempt = path.parent
        sealed, failure = attempt.parent / "sealed.json", attempt / "failure.json"
        row = dict(label=spec["label"], phase=spec["phase"], tau=spec["tau"], card=gpu["index"],
                   id=gpu["id"], attempt=attempt.name, started_ns=info["started_ns"],
                   state="unsealed")
        if failure.exists():
            row.update(state="failed", failure=load(failure))
        elif sealed.exists():
            record = load(sealed)
            if record["attempt"] == attempt.name:
                stats = record["summary"]["stats"]
                row.update(state="sealed", n=spec["n"], seconds=record["summary"]["seconds"],
                           searches=stats.get("searches", 0), search_seconds=stats.get("search_seconds", 0),
                           model_calls=stats["model_calls"])
        if spec["label"].startswith("train-margin-"):
            row["selection_role"] = ("pending" if report is None else
                                     "used" if spec["tau"] in consumed else "unused")
        attempts.append(row)
    ok = [r for r in attempts if r["state"] == "sealed"]
    unused = [r for r in ok if r.get("selection_role") == "unused"]
    invocations = [load(p) for p in sorted((job / "invocations").glob("*.json"))]
    return dict(attempts=attempts, invocations=invocations,
                completed_wall_seconds=sum(v["wall_seconds"] for v in invocations),
                sealed_inference_items=sum(r["n"] for r in ok if r["phase"] == "infer"),
                sealed_worker_seconds=sum(r["seconds"] for r in ok),
                sealed_searches=sum(r["searches"] for r in ok),
                sealed_search_seconds=sum(r["search_seconds"] for r in ok),
                unused_items=sum(r["n"] for r in unused),
                unused_worker_seconds=sum(r["seconds"] for r in unused),
                unused_searches=sum(r["searches"] for r in unused),
                failed_attempt_seconds=sum(r["failure"]["seconds"] for r in attempts if "failure" in r))
