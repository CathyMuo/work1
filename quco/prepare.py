"""Convert local original-format QA files into one validated, immutable task slice."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import SIZES, SPLITS, TASKS, load_task


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _qid(value):
    if type(value) not in (int, str):
        raise ValueError("qid must be an integer or string")
    return str(value)


def _alias_table(path, examples):
    """Only keep referenced 2Wiki entities. The source .json file is JSON Lines."""
    needed = {r["answer_id"] for r in examples if r["answer_id"]}
    by_id = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            entity = entry["Q_id"]
            if entity in needed:
                if entity in by_id:
                    raise ValueError("duplicate alias entry")
                by_id[entity] = entry["aliases"]
    if len(by_id) != len(needed):
        raise ValueError("missing alias entry for a linked entity")
    return by_id


def _iirc(documents):
    for document in documents:
        for row in document["questions"]:
            answer = row["answer"]
            kind = answer["type"]
            if kind == "none":
                continue
            if kind == "span":
                references = [s["text"].strip() for s in answer["answer_spans"]]
            elif kind in ("binary", "value"):
                references = [answer["answer_value"]]
            else:
                raise ValueError("unknown IIRC answer type")
            yield {"qid": _qid(row["qid"]), "question": row["question"],
                   "answer": references, "answerable": True}


def _convert(task, source, aliases):
    raw = _read(source)
    if not isinstance(raw, list):
        raise ValueError("expected original JSON array")
    if task == "iirc":
        # Filter the entire split before validating its answerable denominator.
        return list(_iirc(raw))
    selected = raw[:SIZES[task]]
    qid_key = "qid" if task == "strategyqa" else "_id"
    rows = [{"qid": _qid(r[qid_key]), "question": r["question"], "answer": r["answer"]}
            for r in selected]
    if task == "2wikimultihopqa":
        lookup = _alias_table(aliases, selected)
        for row, original in zip(rows, selected):
            entity = original["answer_id"]
            row["aliases"] = lookup[entity] if entity else []
    return rows


def _check_qids(path, task, expected):
    frozen = _read(path)
    if isinstance(frozen, dict):
        for key, expected_value in (("dataset", task), ("split", SPLITS[task]),
                                    ("count", len(expected))):
            if key in frozen and frozen[key] != expected_value:
                raise ValueError(f"imported qid metadata mismatch: {key}")
        frozen = frozen["qids"]
    if not isinstance(frozen, list) or [_qid(q) for q in frozen] != expected:
        raise ValueError("imported qids differ from the selected source order")


def prepare(task, source, demos, version, out, qids=None, aliases=None):
    if task not in TASKS:
        raise ValueError("unknown task")
    if (task == "2wikimultihopqa") != (aliases is not None):
        raise ValueError("--aliases is required exclusively for 2wikimultihopqa")
    destination = out / task
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("destination task already exists, choose a fresh output root")
    rows = _convert(task, source, aliases)
    ids = [row["qid"] for row in rows]
    if len(ids) != SIZES[task]:
        raise ValueError(f"{task} requires {SIZES[task]} eligible questions")
    if qids is not None:
        _check_qids(qids, task, ids)
    for row in rows:
        row.update(version=version, split=SPLITS[task])
    examples = _read(demos)
    if not isinstance(examples, list):
        raise ValueError("expected a JSON list of demonstrations")
    examples = [item["case"] if isinstance(item, dict) else item for item in examples]

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp) / task
        folder.mkdir(mode=0o700)
        for name, values in (("qids", ids), ("demos", examples)):
            (folder / (name + ".json")).write_text(
                json.dumps(values, ensure_ascii=False) + "\n", encoding="utf-8")
        with (folder / "questions.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        load_task(Path(tmp), task)
        folder.rename(destination)
    return {"task": task, "count": len(ids), "shots": len(examples),
            "qid_sha256": sha256(("\n".join(ids) + "\n").encode()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--source", type=Path, required=True, help="original split JSON array")
    parser.add_argument("--demos", type=Path, required=True, help="local rendered demonstrations")
    parser.add_argument("--version", required=True, help="frozen source release identifier")
    parser.add_argument("--out", type=Path, required=True, help="parent of the task directories")
    parser.add_argument("--qids", type=Path, help="require exact agreement with an existing list")
    parser.add_argument("--aliases", type=Path, help="2Wiki id_aliases.json, one object per line")
    args = parser.parse_args(argv)
    try:
        report = prepare(**vars(args))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
