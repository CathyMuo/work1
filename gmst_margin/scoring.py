"""按冻结顺序复核原评分，另在同一批预测上把缺标行记零。"""

import csv
import json
from math import isclose

from steprag.config import ANSWER_MARKER
from steprag.text import em_f1, legacy_cut, tail_after_marker

from .protocol import require

COUNTERS = ("retrieve_count", "generate_count", "hallucinated_count", "token_count", "sentence_count")
DISABLED = ("bundle_query_count", "evidence_select_count", "margin_refine_count")


def records(path, rows):
    with path.open(encoding="utf-8") as stream:
        results = [json.loads(line) for line in stream]
    ids = [r["qid"] for r in results]
    require(ids == [r["_id"] for r in rows] and len(ids) == len(set(ids)) and ids,
            f"{path.name} 缺题、重复或乱序")
    return results


def outputs(directory, rows):
    results = records(directory / "output.txt", rows)
    for r in results:
        require(isinstance(r["prediction"], str), "预测字段无效")
        require(all(type(r[k]) is int and r[k] >= 0 for k in COUNTERS), "计数无效")
        require(r["retrieve_count"] == r["hallucinated_count"] and
                all(r[k] == 0 for k in DISABLED), "触发、回退或额外功能不符")
    return results


def scored(directory, rows, predictions, scorer_calls):
    details = records(directory / "details.txt", rows)
    totals = dict(em=0, f1=0.0, empty_em=0, empty_f1=0.0)
    missing = 0
    for row, output, detail in zip(rows, predictions, details):
        text = legacy_cut(output["prediction"])
        absent = ANSWER_MARKER not in text
        missing += int(absent)
        answer = detail["final_pred"]
        require(isinstance(answer, str), "评分答案错误")
        if not absent:
            require(answer == tail_after_marker(text, "hotpotqa"), "计分抽取与原始预测不符")
        em, f1 = em_f1(answer, [row["answer"]])
        require(em == float(detail["EM"]) and isclose(f1, float(detail["F1"]), abs_tol=1e-10),
                "逐题原评分不符")
        totals["em"] += em
        totals["f1"] += f1
        if not absent:
            totals["empty_em"] += em
            totals["empty_f1"] += f1
    require(missing == scorer_calls, "缺标数与历史评分续写调用不符")
    n = len(rows)
    with (directory / "result.tsv").open(encoding="utf-8") as stream:
        pairs = list(csv.reader(stream))
        metrics = {k: float(v) for k, v in pairs}
    expected = {k: sum(r[k] for r in predictions) for k in COUNTERS}
    expected.update(EM=totals["em"], F1=totals["f1"], Accuracy=totals["em"])
    require(len(metrics) == len(pairs) and all(isclose(metrics[k], v / n, abs_tol=1e-10)
                                              for k, v in expected.items()), "汇总复核失败")
    return {**{key: 100 * value / n for key, value in totals.items()}, "missing": missing}


def compare(fusion, margin):
    require(len(fusion) == len(margin) and fusion, "缺配对结果")
    n = len(fusion)
    delta = [a - b for a, b in zip(fusion, margin)]
    return dict(abs_mean_gap=abs(sum(delta)) / n, mean_item_gap=sum(map(abs, delta)) / n,
                fusion_more=sum(d > 0 for d in delta), fusion_less=sum(d < 0 for d in delta),
                equal=delta.count(0), close_calls=abs(sum(delta)) * 10 <= n)
