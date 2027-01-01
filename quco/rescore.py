"""Optional CPU-only comparison from a pre-existing ordered raw prediction file."""
import argparse
import json
from pathlib import Path

from .data import TASKS, load_task, score
from .plan import digest, file_hash


def rescore(data, task, source):
    rows, _ = load_task(data, task)
    totals = dict(em=0, f1=0, missing=0)
    n = 0
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            raw = json.loads(line)
            if (n >= len(rows) or str(raw["qid"]) != rows[n]["qid"]
                    or not isinstance(raw["prediction"], str)):
                raise ValueError(f"invalid raw prediction or qid order at row {n + 1}")
            for key, value in score(task, rows[n], raw["prediction"]).items():
                totals[key] += value
            n += 1
    if n != len(rows):
        raise ValueError("incomplete predictions")
    scores = {"accuracy": totals["em"] * 100 / n} if task == "strategyqa" else {
        "em": totals["em"] * 100 / n, "f1": totals["f1"] * 100 / n}
    return dict(task=task, n=n, missing=totals["missing"], data=digest(rows),
                raw_sha256=file_hash(source), **scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    print(json.dumps(rescore(**vars(parser.parse_args()))))
