# -*- coding: utf-8 -*-
"""输入输出：题集（JSON Lines）、题号清单、示例文件、逐题结果的追加写入与断点续跑。"""
from __future__ import annotations

import json
import os
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Set

from .config import ENV_DATA_DIR, require_env

QID_SHOW = 5                 # 题号清单报错时最多列出的题号个数


class QidListError(ValueError):
    """题号清单（--ids）不能用：读不到、格式不对、为空、有重复，或有题号在题集里找不到。"""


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


def _show(xs: Sequence) -> str:
    return json.dumps(list(xs)[:QID_SHOW], ensure_ascii=False, default=str)


def check_qid_list(qids, source: str = "题号清单") -> List[str]:
    """题号清单必须是非空的字符串列表，且没有重复题号；不合规时报错（QidListError）。
    不做任何修补：不去空格、不去重、不转类型。"""
    if not isinstance(qids, (list, tuple)):
        raise QidListError(f"{source} 格式不对：应为字符串数组，或含 \"qids\" 数组的对象")
    bad = [x for x in qids if not isinstance(x, str)]
    if bad:
        raise QidListError(f"{source} 中有 {len(bad)} 个题号不是字符串，前 {QID_SHOW} 个：{_show(bad)}")
    if not qids:
        raise QidListError(f"{source} 为空")
    dup = [q for q, c in Counter(qids).items() if c > 1]
    if dup:
        raise QidListError(f"{source} 中有 {len(dup)} 个题号重复出现，前 {QID_SHOW} 个：{_show(dup)}")
    return list(qids)


def read_qid_list(path: str) -> List[str]:
    """读题号清单（--ids）：JSON 文件，内容为字符串数组，或 {"qids": [...]} 对象（对象的其他字段不用）。
    读不到、格式不对、为空、有重复题号或有非字符串元素时报错（QidListError）。"""
    try:
        with open(path, encoding="utf-8-sig") as f:
            obj = json.load(f)
    except OSError as e:
        raise QidListError(f"读不到题号清单 {path}：{e}") from e
    except ValueError as e:
        raise QidListError(f"题号清单 {path} 不是合法的 JSON：{e}") from e
    if isinstance(obj, dict):
        if "qids" not in obj:
            raise QidListError(f"题号清单 {path} 是对象，但没有 \"qids\" 字段（现有字段：{_show(sorted(obj))}）")
        obj = obj["qids"]
    return check_qid_list(obj, f"题号清单 {path}")


def select_by_qids(rows: Sequence[Dict], qids: Sequence[str], source: str = "题集") -> List[Dict]:
    """按题号清单的顺序取题（不按题集文件顺序）：清单中的题号与每行的 ``qid`` 精确匹配。
    有题号在题集里找不到，或在题集里出现不止一次时报错，列出前 5 个；不静默跳过。"""
    qids = check_qid_list(qids)
    index: Dict[str, Dict] = {}
    repeated: Set[str] = set()
    for r in rows:
        if r["qid"] in index:
            repeated.add(r["qid"])
        index[r["qid"]] = r
    missing = [q for q in qids if q not in index]
    if missing:
        raise QidListError(f"清单中有 {len(missing)} 个题号在{source}里找不到，前 {QID_SHOW} 个：{_show(missing)}")
    ambiguous = [q for q in qids if q in repeated]
    if ambiguous:
        raise QidListError(f"清单中有 {len(ambiguous)} 个题号在{source}里出现不止一次，无法确定是哪一题，"
                           f"前 {QID_SHOW} 个：{_show(ambiguous)}")
    return [index[q] for q in qids]


def load_questions(path: str, id_field: str = "id", question_field: str = "question",
                   answers_field: str = "golden_answers", limit: Optional[int] = None,
                   qids: Optional[Sequence[str]] = None) -> List[Dict]:
    """读题集：每行至少有题号、问题与金标答案（字符串或列表，第一个为主答案）。
    可选字段 ``draft``（复用现成草稿）与 ``closed_book``（复用现成闭卷答案）。
    ``limit``：只取文件顺序的前 n 题。``qids``：只取清单中的题，按清单顺序，题号按 ``id_field`` 匹配
    （见 select_by_qids）。两者含义冲突，不能同时给出。"""
    if limit is not None and qids is not None:
        raise QidListError("题号清单与 limit 不能同时使用（两者含义冲突）")
    rows = []
    for r in read_jsonl(path):
        rows.append({"qid": str(r[id_field]), "question": str(r[question_field]),
                     "answers": _answers(r.get(answers_field)),
                     "draft": r.get("draft"), "closed_book": r.get("closed_book")})
        if limit is not None and len(rows) >= limit:
            break
    if qids is not None:
        return select_by_qids(rows, qids, f"题集 {path}（按 {id_field} 字段匹配）")
    return rows


def default_questions_path(dataset: str) -> str:
    return os.path.join(require_env(ENV_DATA_DIR), dataset, "questions.jsonl")


def default_demo_path(dataset: str) -> str:
    return os.path.join(require_env(ENV_DATA_DIR), "demos", f"{dataset}.json")


def mean(xs: Iterable[float]) -> Optional[float]:
    xs = [float(x) for x in xs]
    return sum(xs) / len(xs) if xs else None
