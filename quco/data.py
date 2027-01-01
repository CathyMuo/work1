"""Read fixed local QA slices and score raw predictions without model completion."""

import json
from pathlib import Path
import unicodedata

from steprag.config import ANSWER_MARKER
from steprag.text import em_f1, legacy_cut, tail_after_marker

TASKS = ("2wikimultihopqa", "hotpotqa", "strategyqa", "iirc")
SIZES = dict(zip(TASKS, (1000, 1000, 1000, 954)))
SHOTS = dict(zip(TASKS, (6, 8, 6, 8)))
SPLITS = {task: "train" if task == "strategyqa" else "dev" for task in TASKS}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def question_key(text: str) -> str:
    """Comparison only. Keep the original text in both prompts and frozen rows."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _references(task, row):
    answer = row.get("answer")
    if task == "strategyqa":
        if isinstance(answer, bool):
            return ["yes" if answer else "no"]
        if answer not in ("yes", "no"):
            raise ValueError("strategyqa requires a boolean or yes/no label")
        return [answer]
    if task == "iirc" and row.get("answerable") is not True:
        raise ValueError("iirc requires answerable=true")
    answers = answer if isinstance(answer, list) else [answer]
    if not answers or not all(map(_text, answers)):
        raise ValueError("expected nonempty text references")
    if task == "2wikimultihopqa":
        aliases = row.get("aliases")
        if not isinstance(aliases, list) or not all(map(_text, aliases)):
            raise ValueError("2Wiki requires an explicit list of aliases")
        return answers + aliases
    return answers


def load_task(root: Path, task: str) -> tuple[list[dict], list[str]]:
    """The independent ordered qid list is authoritative. Never sample or repair it."""
    if task not in TASKS:
        raise ValueError("unknown task")
    folder = Path(root) / task
    qids = json.loads((folder / "qids.json").read_text(encoding="utf-8"))
    if not isinstance(qids, list) or len(qids) != SIZES[task]:
        raise ValueError(f"{task}: expected {SIZES[task]} frozen qids")
    if not all(_text(q) and q == q.strip() for q in qids) or len(set(qids)) != len(qids):
        raise ValueError(f"{task}: invalid or duplicate qid")

    rows = []
    with (folder / "questions.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if i >= len(qids) or not isinstance(row, dict) or row.get("qid") != qids[i]:
                raise ValueError(f"{task}: qid order mismatch at line {i + 1}")
            if row.get("split") != SPLITS[task] or row.get("task", task) != task:
                raise ValueError(f"{task}: wrong task or split at line {i + 1}")
            version = row.get("version")
            if not _text(version) or (rows and version != rows[0]["version"]):
                raise ValueError(f"{task}: missing or inconsistent version at line {i + 1}")
            if not _text(row.get("question")):
                raise ValueError(f"{task}: missing question at line {i + 1}")
            _references(task, row)
            rows.append(row)
    if len(rows) != len(qids):
        raise ValueError(f"{task}: incomplete questions file")

    demos = json.loads((folder / "demos.json").read_text(encoding="utf-8"))
    if not isinstance(demos, list) or len(demos) != SHOTS[task]:
        raise ValueError(f"{task}: expected {SHOTS[task]} demonstrations")
    evaluation = {question_key(row["question"]) for row in rows}
    seen = set()
    for i, demo in enumerate(demos, 1):
        if not _text(demo) or not demo.startswith("Question:"):
            raise ValueError(f"{task}: invalid demonstration")
        question, _, completion = demo[len("Question:"):].partition("\nAnswer:")
        key = question_key(question)
        if "\nQuestion:" in demo:
            raise ValueError(f"{task}: multiple questions in demonstration {i}")
        if key in evaluation:
            raise ValueError(f"{task}: demonstration {i} overlaps the evaluation split")
        if not key or key in seen or not completion.partition(ANSWER_MARKER)[2].strip(" .\n"):
            raise ValueError(f"{task}: duplicate or incomplete demonstration")
        seen.add(key)
    return rows, demos


def case_text(task: str, row: dict) -> str:
    """Only the question enters the model prompt. Never include reference labels."""
    prefix = {
        "2wikimultihopqa": "",
        "hotpotqa": "Answer the following question following the format of the example above.\n",
        "strategyqa": "Reason step by step and finish with 'So the answer is yes.' or 'So the answer is no.'\n",
        "iirc": "",
    }[task]
    return f"{prefix}Question: {row['question']}\nAnswer:"


def score(task: str, row: dict, prediction: str) -> dict:
    """Scores in [0, 1]. Missing marker means empty span, or default no on StrategyQA."""
    if task not in TASKS:
        raise ValueError("unknown task")
    references = _references(task, row)
    text = legacy_cut(prediction)
    missing = ANSWER_MARKER not in text
    answer = "" if missing else tail_after_marker(text, task)
    if task == "strategyqa":
        em = int((answer or "no") == references[0])
        f1 = float(em)  # common row schema, only accuracy is reported for this task
    elif not answer.strip():
        em, f1 = 0, 0.0
    else:
        em, f1 = em_f1(answer, references)
    return {"em": em, "f1": f1, "missing": int(missing)}
