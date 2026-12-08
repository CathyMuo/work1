# -*- coding: utf-8 -*-
"""输入输出：题集（JSON Lines）、示例文件、逐题结果的追加写入与断点续跑。"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional, Set

from .config import ENV_DATA_DIR, require_env


def read_jsonl(path: str) -> List[dict]:
    """读 JSON Lines；文件若是一个 JSON 数组（原始数据集常见的格式）也可以。"""
    out = []
    with open(path, encoding="utf-8") as f:
        head = f.read(1)
        while head and head.isspace():
            head = f.read(1)
        f.seek(0)
        if head == "[":
            return list(json.load(f))
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def append_jsonl(path: str, obj: dict) -> None:
    """逐题追加写入并立即刷盘，中断后已写的题不丢。"""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def done_ids(path: str, key: str = "qid") -> Set[str]:
    """已经写入结果文件的题号（续跑时跳过）。"""
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.add(str(json.loads(line)[key]))
            except (ValueError, KeyError):
                continue          # 最后一行可能因中断而不完整
    return out


def _answers(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    return [str(value)]


def load_questions(path: str, id_field: str = "id", question_field: str = "question",
                   answers_field: str = "golden_answers", limit: Optional[int] = None) -> List[Dict]:
    """读题集：每行至少有题号、问题与金标答案（字符串或列表，第一个为主答案）。
    可选字段 ``draft``（复用现成草稿）与 ``closed_book``（复用现成闭卷答案）。"""
    rows = []
    for r in read_jsonl(path):
        rows.append({"qid": str(r[id_field]), "question": str(r[question_field]),
                     "answers": _answers(r.get(answers_field)),
                     "draft": r.get("draft"), "closed_book": r.get("closed_book")})
        if limit is not None and len(rows) >= limit:
            break
    return rows


def default_questions_path(dataset: str) -> str:
    return os.path.join(require_env(ENV_DATA_DIR), dataset, "questions.jsonl")


def default_demo_path(dataset: str) -> str:
    return os.path.join(require_env(ENV_DATA_DIR), "demos", f"{dataset}.json")


def mean(xs: Iterable[float]) -> Optional[float]:
    xs = [float(x) for x in xs]
    return sum(xs) / len(xs) if xs else None
