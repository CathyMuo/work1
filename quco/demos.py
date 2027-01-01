"""Build the four frozen inputs from local sources, without importing dataset code."""

import argparse
import ast
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import SHOTS, SIZES, TASKS, question_key
from .plan import REPO, atomic, file_hash, inputs, read
from .prepare import _qid, prepare


CLASSES = {"2wikimultihopqa": "WikiMultiHopQA", "hotpotqa": "HotpotQA", "iirc": "IIRC"}
FILES = dict(zip(TASKS, ("dev.json", "hotpotqa-dev.json", "strategyqa_train.json", "dev.json")))
UPSTREAM_SHA = "e1983ff9b8f5fe124ac64030efda15b11eae3770d2dd34a17ab15826f0c1b990"
DEMO_SHA = dict(zip(TASKS, (
    "b3a88915409c21bab490de19cff64f8e6ebf386cb2324bfa42bab15bd3f254f8",
    "61b2e8c8fcc479a5328a019ca3e5fb3825f36ebb0fe6c4136b014ab9447c93c4",
    "d3dbfb4e62ec1ed18c8b8c8d9f6ac6f6bde9ffbd563732d7520f0bb8679efaa1",
    "b5323a4f48c5e4caa92fccb7443e59f7a40e94d6b381daf417e4bb272bdfffc8",
)))


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty demonstration text")
    return value


def render(question, cot, answer):
    if isinstance(cot, (list, tuple)):
        cot = "".join(_text(s) for s in cot)
    return f"Question: {_text(question)}\nAnswer: {_text(cot)} So the answer is {_text(answer)}."


def literal_demos(source, task):
    """Only the allowlisted class literal is read. Never import, eval or run templates."""
    name = CLASSES[task]
    classes = [c for c in ast.parse(source.read_text(encoding="utf-8")).body
               if isinstance(c, ast.ClassDef) and c.name == name]
    if len(classes) != 1:
        raise ValueError(f"expected one {name} class")
    matches = []
    for node in classes[0].body:
        if isinstance(node, (ast.AnnAssign, ast.Assign)):
            targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
            if any(isinstance(t, ast.Name) and t.id == "examplars" for t in targets):
                matches.append(node.value)
    if len(matches) != 1 or not isinstance(matches[0], (ast.List, ast.Tuple)):
        raise ValueError(f"expected a single literal {name}.examplars")
    items = matches[0].elts[:SHOTS[task]]
    if len(items) != SHOTS[task]:
        raise ValueError(f"insufficient {name} examples")
    cases = []
    for item in items:
        row = ast.literal_eval(item)
        cases.append(render(row["question"], row["cot"], row["answer"]))
    return cases


def strategy_demos(train):
    """First three of each class in the disjoint training tail, in source order."""
    start = SIZES["strategyqa"]
    if not isinstance(train, list) or len(train) != 2290:
        raise ValueError("expected the full 2290-row StrategyQA train split")
    used_ids = {_qid(r["qid"]) for r in train[:start]}
    used_text = {question_key(_text(r["question"])) for r in train[:start]}
    counts = Counter()
    cases, positions = [], []
    for i, row in enumerate(train[start:], start):
        qid = _text(_qid(row["qid"]))
        key = question_key(_text(row["question"]))
        if qid in used_ids or not key or key in used_text:
            continue
        label = row["answer"]
        if type(label) is not bool:
            raise ValueError("expected boolean StrategyQA answers")
        if counts[label] == SHOTS["strategyqa"] // 2:
            continue
        facts = row["facts"]
        if not isinstance(facts, list) or not facts:
            raise ValueError(f"missing facts at StrategyQA train offset {i}")
        cot = " ".join(_text(f).strip() for f in facts)
        cases.append(render(row["question"], cot, "yes" if label else "no"))
        positions.append(i)
        used_ids.add(qid)
        used_text.add(key)
        counts[label] += 1
        if len(cases) == SHOTS["strategyqa"]:
            return cases, positions
    raise ValueError("insufficient disjoint StrategyQA examples")


def build_data(raw, upstream, legacy, version, out, qids=None):
    if out.resolve().is_relative_to(REPO):
        raise ValueError("keep frozen data outside the source tree")
    if out.exists() or out.is_symlink():
        raise FileExistsError("use a new output directory")
    if file_hash(upstream) != UPSTREAM_SHA:
        raise ValueError("expected the pinned upstream src/data.py")
    out.parent.mkdir(parents=True, exist_ok=True)
    sources = {"upstream_sha256": UPSTREAM_SHA, "legacy_sha256": file_hash(legacy),
               "release": version, "tasks": {}}
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "data"
        rendered = Path(tmp) / "cases.json"
        for task in TASKS:
            source = raw / task / FILES[task]
            if task == "strategyqa":
                cases, positions = strategy_demos(read(source))
            else:
                cases = literal_demos(legacy if task == "iirc" else upstream, task)
                positions = list(range(SHOTS[task]))
            atomic(rendered, cases)
            aliases = source.with_name("id_aliases.json") if task == "2wikimultihopqa" else None
            ids = qids / (task + ".json") if qids is not None else None
            report = prepare(task, source, rendered, version, stage, qids=ids, aliases=aliases)
            record = dict(report, source_sha256=file_hash(source), demo_offsets=positions,
                          demo_source=CLASSES.get(task, "train"), demo_sha256=file_hash(rendered))
            if record["demo_sha256"] != DEMO_SHA[task]:
                raise ValueError(f"{task}: demonstrations differ from the frozen examples")
            if aliases is not None:
                record["aliases_sha256"] = file_hash(aliases)
            sources["tasks"][task] = record
        # Also verify the historical orders when there are no separate qid files.
        datasets = inputs({"data": stage, "cohort": "reference"})
        atomic(stage / "sources.json", sources)
        stage.rename(out)
    return datasets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "upstream", "legacy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--qids", type=Path, help="optional independent ordered qid directory")
    os.umask(0o077)
    try:
        print(json.dumps(build_data(**vars(parser.parse_args(argv))), sort_keys=True))
    except (KeyError, TypeError, ValueError, OSError, SyntaxError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
