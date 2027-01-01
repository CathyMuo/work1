"""Shard journal and independent merge. Raw predictions never leave the private run."""
import fcntl
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

from .core import infer
from .data import SIZES, load_task, score
from .plan import MATRIX, atomic, digest, read
from .runtime import LocalModels
from .services import Services


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def partition(cfg, cell, phase, shard):
    if cell not in MATRIX or phase not in ("smoke", "formal"):
        raise ValueError("invalid job")
    task = cell.split(".")[1]
    count = 1 if phase == "smoke" else cfg["shards"]
    if not 0 <= shard < count:
        raise ValueError("bad shard index")
    n = cfg["smoke_n"] if phase == "smoke" else SIZES[task]
    return Path(cfg["output"]) / phase / cell / str(shard), range(shard, n, count)


def seed_for(cfg, task, row):
    return int(digest([cfg["seed"], task, row["qid"]])[:8], 16)


def journal(cfg, plan, cell, phase, shard, rows, complete=True):
    """Do not trust filenames, cached scores, counters, order or a mere 'done' marker."""
    folder, indices = partition(cfg, cell, phase, shard)
    result = {}
    task = cell.split(".")[1]
    for path in (folder / "items").glob("*.json"):
        record = read(path)
        i = record["position"]
        if (type(i) is not int or i not in indices or i in result or path.stem != str(i)
                or record["qid"] != rows[i]["qid"] or record["cell"] != cell
                or record["id"] != plan["id"] or record["phase"] != phase
                or record["seed"] != seed_for(cfg, task, rows[i])):
            raise ValueError(f"unexpected or duplicate row: {cell}/{shard}/{path.name}")
        if record["hash"] != digest({k: v for k, v in record.items() if k != "hash"}):
            raise ValueError("modified journal row")
        if record["score"] != score(task, rows[i], record["prediction"]):
            raise ValueError("inconsistent cached score")
        counters = record["stats"]
        if set(counters) != METRICS or any(type(v) not in (int, float) or not math.isfinite(v)
                                           or v < 0 for v in counters.values()):
            raise ValueError("invalid counters")
        if counters["count_errors"] or counters["bm25_errors"]:
            raise ValueError("invalid service result")
        result[i] = record
    if complete:
        marker = folder / "done.json"
        if set(result) != set(indices) or not marker.is_file():
            raise ValueError(f"incomplete {phase} {cell}/{shard}: {len(result)}/{len(indices)}")
        if read(marker) != seal(plan, result):
            raise ValueError("shard digest mismatch")
    return result


METRICS = set("""seconds initial_search repairs question_entities answer_calls answer_input
answer_output extract_calls extract_input extract_output allocated_mib reserved_mib
bm25_calls bm25_seconds bm25_errors count_hits count_misses count_requests count_seconds
count_errors""".split())


def seal(plan, records):
    return {"id": plan["id"], "n": len(records),
            "sha256": digest([records[i]["hash"] for i in sorted(records)])}


def work(cfg, plan, cell, phase, shard):
    model, task = cell.split(".")
    folder, indices = partition(cfg, cell, phase, shard)
    with locked(folder / "worker.lock"):
        rows, demos = load_task(Path(cfg["data"]), task)
        done = folder / "done.json"
        records = journal(cfg, plan, cell, phase, shard, rows, done.exists())
        if done.exists():
            return
        start = time.monotonic()
        attempt = folder / "attempts" / f"{time.time_ns()}.json"
        event = {"id": plan["id"], "start": time.time(), "pid": os.getpid(),
                 "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "resumed": len(records)}
        atomic(attempt, event)
        service = None
        try:
            if len(records) < len(indices):
                service = Services(cfg["services"], folder / "counts")
                lm = LocalModels(cfg, model)
                templates = read(cfg["templates"])
            for i in indices:
                if i in records:
                    continue
                event["position"] = i
                row = rows[i]
                seed = seed_for(cfg, task, row)
                lm.begin(seed)
                before = service.stats.copy()
                t0 = time.perf_counter()
                prediction, stats = infer(lm, service, templates, task, row, demos)
                stats.update(lm.stats)
                stats.update(lm.peaks())
                stats["seconds"] = time.perf_counter() - t0
                stats.update({k: v - before[k] for k, v in service.stats.items()})
                record = dict(id=plan["id"], cell=cell, phase=phase, position=i,
                              qid=row["qid"], seed=seed, prediction=prediction,
                              score=score(task, row, prediction), stats=stats)
                record["hash"] = digest(record)
                atomic(folder / "items" / f"{i}.json", record)
                records[i] = record
            verified = journal(cfg, plan, cell, phase, shard, rows, False)
            if set(verified) != set(indices):
                raise ValueError("incomplete shard")
            atomic(done, seal(plan, verified))
            event["ok"] = True
        except BaseException as error:
            event.update(ok=False, error=type(error).__name__, completed=len(records))
            if service:
                event["counters"] = service.stats
            raise
        finally:
            event["wall_seconds"] = time.monotonic() - start
            atomic(attempt, event)


def combine(cfg, plan, cell, phase):
    """Verify the whole cohort and export only allowlisted aggregates and hashes."""
    task = cell.split(".")[1]
    rows, _ = load_task(Path(cfg["data"]), task)
    n = cfg["smoke_n"] if phase == "smoke" else len(rows)
    records = {}
    for part in range(1 if phase == "smoke" else cfg["shards"]):
        group = journal(cfg, plan, cell, phase, part, rows)
        if records.keys() & group.keys():
            raise ValueError("overlapping shards")
        records.update(group)
    if set(records) != set(range(n)):
        raise ValueError("missing or extra rows")
    ordered = [records[i] for i in range(n)]
    totals = {}
    for key in sorted(METRICS):
        values = [r["stats"][key] for r in ordered]
        totals[key] = max(values) if key.endswith("_mib") else sum(values)
    metrics = ("em",) if task == "strategyqa" else ("em", "f1")
    result = {"n": n, "rows_sha256": seal(plan, records)["sha256"], "totals": totals,
              "missing": sum(r["score"]["missing"] for r in ordered),
              "seconds_per_item": totals["seconds"] / n,
              "retrievals_per_item": totals["bm25_calls"] / n}
    for key in metrics:
        result["accuracy" if task == "strategyqa" else key] = (
            100 * sum(r["score"][key] for r in ordered) / n)
    if not totals["extract_calls"] or not totals["answer_calls"]:
        raise ValueError("no generator/extractor activity")
    if not (totals["count_hits"] + totals["count_requests"]):
        raise ValueError("no Infini-gram evidence; check extractor and probe size")
    return result
