# -*- coding: utf-8 -*-
"""题集读取、金标段落、题号清单的构造与哈希（指南第 11.2 节，运行前写死）。只用标准库。

题号清单（每个数据集各一组，互不重叠；写成 $STEPRAG_DATA_DIR/qids/<数据集>_<名称>.json，内容为字符串数组）：
  k1probe300   J1 税探针：train 划分里“合格”的题（见 probe_eligibility），按 hkey(SALT_TRAIN) 升序取前 300。
  k1tune100    第 1 阶段调参：train 划分里有金标答案的题，扣除 k1probe300，按同一顺序取前 100。
  k1screen500  第 1 阶段筛选：同上，再扣除 k1tune100，取接下来的 500。
  k1confirm    第 2 阶段确认（dev 新题）：2Wiki、HotpotQA 为 dev 扣除 eval1000（前 1,000 题）与第 10.2 节的
               probe300 后，按 hkey(SALT_CONFIRM) 升序取前 1,000；MuSiQue 为 dev 扣除 eval1000、eval50、eval150
               与第 10.2 节的 probe300 后剩下的全部（应为 1,002 题），再扣除仓库 data/musique_qid_splits.json 中
               出现在本文件里的题号（若有）。第 2 阶段之前不得用于任何运行。
hkey(salt, 数据集, 题号) = int(SHA-256("<salt>\\t<数据集>\\t<题号>"), 16)。
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from steprag.text import normalize_answer, routes_to_closed_book

SALT_TRAIN = "W1-1215-03-train"
SALT_CONFIRM = "W1-1215-03-confirm"
PROBE_N, TUNE_N, SCREEN_N, CONFIRM_N = 300, 100, 500, 1000
MUSIQUE_CONFIRM_EXPECTED = 1002      # 1,302（第 10.2 节 (b)）− 300
MIN_GOLD, MAX_GOLD = 2, 4
TEXT_KEYS = ("sentences", "content", "paragraph_text", "paragraphs", "text", "contents")
LIST_NAMES = ("k1probe300", "k1tune100", "k1screen500", "k1confirm")


class StructureError(ValueError):
    """题集字段的结构不认识（整份文件多半都不对）：停止并报告，不猜。"""


def hkey(salt: str, dataset: str, qid: str) -> int:
    return int(hashlib.sha256(f"{salt}\t{dataset}\t{qid}".encode("utf-8")).hexdigest(), 16)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_bytes(qids: Sequence[str]) -> bytes:
    """清单文件的内容（与 bka_probe 的 probe300 清单同一写法：json.dumps 默认分隔符）。"""
    return json.dumps(list(qids)).encode("utf-8")


def iter_jsonl(path: str) -> Iterator[dict]:
    """逐行读 JSON Lines（文件很大时不整份载入）；文件是一个 JSON 数组时整份读。"""
    with open(path, encoding="utf-8") as f:
        head = f.read(1)
        while head and head.isspace():
            head = f.read(1)
        f.seek(0)
        if head == "[":
            for r in json.load(f):
                yield r
            return
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError as e:
                raise StructureError(f"{path} 第 {n} 行不是合法的 JSON：{e}") from e


def answers_of(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    return [str(value)]


def has_answer(row: dict, field: str = "golden_answers") -> bool:
    return any(normalize_answer(a) for a in answers_of(row.get(field)))


def _keys(d) -> str:
    return json.dumps(sorted(str(k) for k in d)[:20], ensure_ascii=False) if isinstance(d, dict) else type(d).__name__


def _join(x) -> str:
    if isinstance(x, str):
        return " ".join(x.split())
    if isinstance(x, (list, tuple)) and all(isinstance(s, str) for s in x):
        return " ".join(s.strip() for s in x if s.strip())
    raise StructureError(f"段落正文既不是字符串也不是字符串列表（{type(x).__name__}）")


def support_titles(md: dict, qid: str) -> List[str]:
    """2Wiki、HotpotQA 的金标支撑标题（metadata.supporting_facts；与 bka_probe.gold_titles_of 同样两种形状）。"""
    sf = md.get("supporting_facts")
    if isinstance(sf, dict) and isinstance(sf.get("title"), list):
        out = [str(t) for t in sf["title"]]
    elif isinstance(sf, list) and all(isinstance(x, (list, tuple)) and x and isinstance(x[0], str) for x in sf):
        out = [x[0] for x in sf]
    else:
        raise StructureError(f"题 {qid} 的 metadata.supporting_facts 读不到标题（metadata 的键：{_keys(md)}）")
    return list(dict.fromkeys(out))


def context_paragraphs(md: dict, qid: str) -> List[Tuple[str, str]]:
    """2Wiki、HotpotQA 的上下文段落 [(标题, 正文)]。接受三种形状：
    {"title": [...], <正文键>: [...]}（列式）、[[标题, 句子列表或字符串], ...]、[{"title": ..., <正文键>: ...}, ...]；
    正文键取 TEXT_KEYS 中第一个存在的。句子列表以单个空格连接（各句先去掉首尾空白）。"""
    ctx = md.get("context")
    if ctx is None:
        raise StructureError(f"题 {qid} 的 metadata 没有 context（现有的键：{_keys(md)}）：读不到金标段落")
    if isinstance(ctx, dict) and isinstance(ctx.get("title"), list):
        key = next((k for k in TEXT_KEYS if isinstance(ctx.get(k), list)), None)
        if key is None or len(ctx[key]) != len(ctx["title"]):
            raise StructureError(f"题 {qid} 的 metadata.context 是对象，但正文列表读不到或与标题不等长（键：{_keys(ctx)}）")
        return [(str(t), _join(x)) for t, x in zip(ctx["title"], ctx[key])]
    if isinstance(ctx, list):
        out = []
        for item in ctx:
            if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str):
                out.append((item[0], _join(item[1])))
            elif isinstance(item, dict) and isinstance(item.get("title"), str):
                key = next((k for k in TEXT_KEYS if k in item), None)
                if key is None:
                    raise StructureError(f"题 {qid} 的 metadata.context 的条目没有正文键（键：{_keys(item)}）")
                out.append((item["title"], _join(item[key])))
            else:
                raise StructureError(f"题 {qid} 的 metadata.context 的条目形状不认识（{type(item).__name__}）")
        return out
    raise StructureError(f"题 {qid} 的 metadata.context 形状不认识（{type(ctx).__name__}）")


def musique_support(md: dict, qid: str) -> List[Tuple[str, str]]:
    """MuSiQue（FlashRAG 版）：按子问题顺序取 question_decomposition[*].support_paragraph 中 is_supporting 为真的
    (title, paragraph_text)，按（标题, 正文）去重。标题与 is_supporting 的读法与 bka_probe.musique_support_titles
    相同；support_paragraph 没有 paragraph_text 时，到 metadata.paragraphs 里找同一 idx（没有 idx 时找同一标题且
    is_supporting 为真）的段落取正文。结构读不到时报错。"""
    steps = md.get("question_decomposition")
    if not isinstance(steps, list) or not steps:
        raise StructureError(f"题 {qid} 的 metadata.question_decomposition 读不到（metadata 的键：{_keys(md)}）")
    paras = md.get("paragraphs") if isinstance(md.get("paragraphs"), list) else []
    out: List[Tuple[str, str]] = []
    for i, st in enumerate(steps):
        sp = st.get("support_paragraph") if isinstance(st, dict) else None
        if not isinstance(sp, dict) or "title" not in sp or "is_supporting" not in sp:
            raise StructureError(f"题 {qid} 的 question_decomposition[{i}].support_paragraph 读不到 title / is_supporting")
        if sp["is_supporting"] not in (True, 1):
            continue
        if "paragraph_text" in sp:
            text = sp["paragraph_text"]
        else:
            if "idx" in sp:
                hit = [p for p in paras if isinstance(p, dict) and p.get("idx") == sp["idx"]]
            else:
                hit = [p for p in paras if isinstance(p, dict) and p.get("title") == sp["title"]
                       and p.get("is_supporting") in (True, 1)]
            if len(hit) != 1 or "paragraph_text" not in hit[0]:
                raise StructureError(f"题 {qid} 的 question_decomposition[{i}].support_paragraph 没有 paragraph_text，"
                                     f"metadata.paragraphs 里也找不到唯一对应的段落（support_paragraph 的键：{_keys(sp)}）")
            text = hit[0]["paragraph_text"]
        item = (str(sp["title"]), _join(text))
        if item not in out:
            out.append(item)
    return out


def gold_paragraphs(row: dict, dataset: str, qid: str) -> Optional[List[Tuple[str, str]]]:
    """金标段落 [(标题, 正文)]（按支撑标题的顺序）。结构不认识时抛 StructureError；某个支撑标题在上下文里找不到、
    或正文为空时返回 None（该题不合格，只计数）。"""
    md = row.get("metadata")
    if not isinstance(md, dict):
        raise StructureError(f"题 {qid} 没有 metadata 字段，读不到金标段落")
    if dataset == "musique":
        paras = musique_support(md, qid)
    else:
        titles = support_titles(md, qid)
        ctx = context_paragraphs(md, qid)
        exact = {}
        for t, x in ctx:
            exact.setdefault(t, x)
        norm = {}
        for t, x in ctx:
            norm.setdefault(normalize_answer(t), (t, x))
        paras = []
        for t in titles:
            if t in exact:
                paras.append((t, exact[t]))
            elif normalize_answer(t) in norm:
                paras.append((t, norm[normalize_answer(t)][1]))
            else:
                return None
    if any(not x.strip() for _, x in paras):
        return None
    return paras


def probe_eligibility(row: dict, dataset: str, qid: str, question_field: str = "question",
                      answers_field: str = "golden_answers") -> str:
    """J1 探针的合格条件。返回 "ok" 或不合格的原因：routed（冻结路由判为布尔题）、no_answer、unanswerable
    （MuSiQue 的 answerable 为假）、missing_paragraph、n_gold（金标段落不在 2–4 段之间）。"""
    q = row.get(question_field)
    if not isinstance(q, str) or not q.strip():
        return "no_question"
    if routes_to_closed_book(q):
        return "routed"
    if not has_answer(row, answers_field):
        return "no_answer"
    md = row.get("metadata")
    if dataset == "musique" and isinstance(md, dict) and md.get("answerable") is False:
        return "unanswerable"
    paras = gold_paragraphs(row, dataset, qid)
    if paras is None:
        return "missing_paragraph"
    if not MIN_GOLD <= len(paras) <= MAX_GOLD:
        return "n_gold"
    return "ok"


def train_sets(order: Sequence[Tuple[int, str]], eligible: Dict[str, bool], answered: Dict[str, bool]
               ) -> Dict[str, List[str]]:
    """order：按 hkey 升序排好的（键, 题号）。返回 k1probe300、k1tune100、k1screen500。"""
    probe = [q for _, q in order if eligible.get(q)][:PROBE_N]
    ps = set(probe)
    rest = [q for _, q in order if answered.get(q) and q not in ps]
    return {"k1probe300": probe, "k1tune100": rest[:TUNE_N], "k1screen500": rest[TUNE_N:TUNE_N + SCREEN_N]}
