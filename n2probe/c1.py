# -*- coding: utf-8 -*-
"""C1（指南第 13 节，W1-1217-01）：各数据集自带段落建成的语料（N1-语料）。只用标准库。

本模块是新增的，不改 ``steprag/`` 的冻结规则，也不改第 10–12 节已有的代码与判定。规则运行前写定（13.5），
不得事后修改：

建库（scripts/c1_corpus.py build）
  - 每个数据集一个库，取该数据集 train 与 dev 每题自带的全部段落（含干扰段）。
  - 段落的读法：2Wiki、HotpotQA 读 context（先 metadata.context，没有再读顶层 context；形状与
    k1probe.data.context_paragraphs 相同：列式对象、[标题, 句子] 列表或对象列表，句子以单个空格连接）；
    MuSiQue 读 paragraphs（先 metadata.paragraphs，没有再读顶层 paragraphs；每段要有 title 与 paragraph_text）。
    FlashRAG 版 MuSiQue 只有 question_decomposition 里的支撑段，没有干扰段，不能用来建库。
  - 标题与正文各自把连续空白并成一个空格、去掉首尾空白；任一为空的段落跳过（计数）。
  - 按（标题, 正文）逐字去重：先 train 后 dev，各按文件顺序与题内段落顺序，第一次出现的保留。
  - 段号 c1-<数据集>-<7 位序号>，序号从 0 起、按保留顺序；与 wiki-18 的纯数字段号不会相同。
  - 每行 {"id": 段号, "contents": "\\"标题\\"\\n正文"}，ASCII 编码的 JSON Lines（与 wiki-18 同格式：首行是带双引号的
    标题，第 10.2 节 (d) 0b 第 1 条的标题规则原样适用）。
  - 建库记录 <根>/<数据集>.build.json：源文件与语料的 SHA-256、字节数、行数，各项计数与核对；不含正文与路径。
D0 的 C1 用法（scripts/n2_probe.py diag --corpus-by-dataset <根>）
  - 按数据集扫各自的库；行数与 SHA-256 必须与建库记录相同；probe300 的金标标题必须全在库里（L0 = 0）；
    0a 池中的段号必须都在本数据集的库里，且正文与库里逐字相同（防止 0a 接错索引）；给了 --probe300-ref 时，
    probe300 清单的 SHA-256 必须与旧设定的汇总相同（以便逐题配对）。
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from k1probe import data as kd
from k1probe.chains import title_of
from n2probe import corpus as cp
from steprag.text import normalize_answer

# ================================================================ 预先登记的数值（指南第 13 节，不得事后修改）
TASK = "W1-1217-01"
FORMAT_VERSION = 1
ENV_C1_DIR = "STEPRAG_C1_DIR"
CORPUS_FILE = "corpus.jsonl"
ID_WIDTH = 7
DATASETS = ("2wikimultihopqa", "hotpotqa", "musique")
SPLITS = ("train", "dev")
# 源文件的题数（行数），不符即停（13.1）。HotpotQA 为 FlashRAG 的 train 与 dev（与官方 distractor 版题数相同）；
# 2Wiki 为官方发布包的 train.json 与 dev.json（FlashRAG 的 train 只有 15,000 题，不用）；MuSiQue 为官方 MuSiQue-Ans v1.0。
EXPECTED_ROWS = {"2wikimultihopqa": {"train": 167454, "dev": 12576},
                 "hotpotqa": {"train": 90447, "dev": 7405},
                 "musique": {"train": 19938, "dev": 2417}}
MIN_MEDIAN_PARAGRAPHS = 5    # 每题自带段数的中位数不到 5：源文件多半只有支撑段（金标 2–4 段），停下
P1_MIN = 0.50                # 预测 P1：池 C 取全率 ≥ 0.50（决策报告第 5 节；只用于解读，不作门槛）
STRUCT_ROWS = 1000           # 字段结构只看每个文件的前 1000 行
DEEP_KEYS = ("context", "paragraphs", "question_decomposition", "supporting_facts")
SHOW = 5


class C1Error(ValueError):
    """建库记录或语料与登记的不符：停止并报告。"""


class SourceError(C1Error):
    """源文件的结构读不到：带上已读到的字段结构（只有键名与类型），供回传。"""

    def __init__(self, msg: str, sources: dict):
        super().__init__(msg)
        self.sources = sources


# ================================================================ 段号、格式与摘要
def pid_of(dataset: str, i: int) -> str:
    return f"c1-{dataset}-{int(i):0{ID_WIDTH}d}"


def clean(s) -> str:
    """连续空白（含换行）并成一个空格，去掉首尾空白。"""
    return " ".join(str(s).split())


def contents_of(title: str, text: str) -> str:
    return '"' + title + '"\n' + text


def digest(s: str) -> str:
    """正文摘要（SHA-1 十六进制）：只用于逐字比对，不回传正文。"""
    return hashlib.sha1(str(s).encode("utf-8")).hexdigest()


def corpus_dir(root: str, ds: str) -> str:
    return os.path.join(root, ds)


def corpus_path(root: str, ds: str) -> str:
    return os.path.join(root, ds, CORPUS_FILE)


def record_path(root: str, ds: str) -> str:
    return os.path.join(root, f"{ds}.build.json")


# ================================================================ 字段结构（只有键名、类型与计数）
def shape(x, depth: int = 1) -> str:
    """值的形状（不含任何值）：dict{键:形状,...}、list[元素形状|...]、str、int 等。"""
    if isinstance(x, dict):
        if depth <= 0:
            return "dict"
        items = sorted((str(k), v) for k, v in x.items())
        more = ",..." if len(items) > 16 else ""
        return "dict{" + ",".join(f"{k}:{shape(v, depth - 1)}" for k, v in items[:16]) + more + "}"
    if isinstance(x, (list, tuple)):
        if not x:
            return "list[]"
        if depth <= 0:
            return "list"
        return "list[" + "|".join(sorted({shape(e, depth - 1) for e in list(x)[:3]})) + "]"
    if isinstance(x, bool):
        return "bool"
    if isinstance(x, int):
        return "int"
    if isinstance(x, float):
        return "float"
    if isinstance(x, str):
        return "str"
    if x is None:
        return "null"
    return type(x).__name__


class FieldStats:
    """一个源文件前 limit 行的字段结构：顶层与 metadata 的键名、值的形状及出现次数。"""

    def __init__(self, limit: int = STRUCT_ROWS):
        self.limit = int(limit)
        self.n = 0
        self.top: Dict[str, Dict[str, int]] = {}
        self.meta: Dict[str, Dict[str, int]] = {}

    @staticmethod
    def _add(table: Dict[str, Dict[str, int]], obj: dict) -> None:
        for k, v in obj.items():
            s = shape(v, 3 if str(k) in DEEP_KEYS else 1)
            d = table.setdefault(str(k), {})
            d[s] = d.get(s, 0) + 1

    def add(self, row) -> None:
        if self.n >= self.limit:
            return
        self.n += 1
        if not isinstance(row, dict):
            d = self.top.setdefault("<not an object>", {})
            s = shape(row, 0)
            d[s] = d.get(s, 0) + 1
            return
        self._add(self.top, row)
        md = row.get("metadata")
        if isinstance(md, dict):
            self._add(self.meta, md)

    def out(self) -> dict:
        return {"n_rows_sampled": self.n, "top": self.top, "metadata": self.meta}


# ================================================================ 段落的读法
def _musique_paragraphs(paras: list, qid: str, where: str) -> List[Tuple[str, str]]:
    out = []
    for i, p in enumerate(paras):
        if not isinstance(p, dict) or not isinstance(p.get("title"), str) or "paragraph_text" not in p:
            keys = kd._keys(p) if isinstance(p, dict) else type(p).__name__
            raise kd.StructureError(f"题 {qid} 的 {where}[{i}] 缺 title 或 paragraph_text（{keys}）")
        out.append((p["title"], kd._join(p["paragraph_text"])))
    return out


def paragraphs_of(row: dict, ds: str, qid: str) -> Tuple[str, List[Tuple[str, str]]]:
    """一题自带的全部段落 [(标题, 正文)]（正文的句子已连接）与所用的字段名。读不到时抛 kd.StructureError。"""
    md = row.get("metadata") if isinstance(row.get("metadata"), dict) else None
    if ds == "musique":
        for where, src in (("metadata.paragraphs", md), ("paragraphs", row)):
            if src is not None and isinstance(src.get("paragraphs"), list):
                return where, _musique_paragraphs(src["paragraphs"], qid, where)
        raise kd.StructureError(f"题 {qid} 没有 paragraphs（metadata 与顶层都没有；顶层的键：{kd._keys(row)}）："
                                "FlashRAG 版 MuSiQue 只有 question_decomposition 里的支撑段，不能建库，要用官方发布包（13.1）")
    for where, src in (("metadata.context", md), ("context", row)):
        if src is not None and "context" in src:
            return where, kd.context_paragraphs(src, qid)
    raise kd.StructureError(f"题 {qid} 没有 context（metadata 与顶层都没有；顶层的键：{kd._keys(row)}）")


def _row_id(row: dict, n: int) -> str:
    for k in ("id", "_id"):
        if k in row:
            return str(row[k])
    return f"#{n}"


def _dist(xs: Sequence[int]) -> dict:
    if not xs:
        return {"n": 0, "min": None, "median": None, "max": None, "mean": None}
    s = sorted(xs)
    m = len(s) // 2
    med = s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])
    return {"n": len(s), "min": s[0], "median": med, "max": s[-1], "mean": round(sum(s) / len(s), 3)}


# ================================================================ 建库
def build_corpus(ds: str, sources: Dict[str, str], wanted: Set[str], sink: Optional[Callable[[bytes], None]] = None,
                 struct_rows: int = STRUCT_ROWS, log=None) -> dict:
    """读 train、dev 两个源文件建库（规则见文首）。sink 接收每一行的字节（None 时只计数，--dry-run 用）。
    wanted：probe300 的金标标题（规范化后），用来记哪些出现在库里。返回字段结构、计数、找到的金标标题、
    金标正文键（规范化标题, 正文摘要）与语料的 SHA-256。源文件结构读不到时抛 SourceError。"""
    seen: Set[bytes] = set()
    titles: Dict[str, int] = {}
    found: Set[str] = set()
    gold_text_keys: Set[Tuple[str, str]] = set()
    counts = {"n_paragraphs_raw": 0, "n_empty_title": 0, "n_empty_text": 0, "n_duplicates": 0, "n_passages": 0,
              "n_title_roundtrip_bad": 0}
    h = hashlib.sha256()
    n_bytes = 0
    last_title, last_norm = None, ""
    out_sources: Dict[str, dict] = {}
    for split in SPLITS:
        path = sources[split]
        fs = FieldStats(struct_rows)
        n_rows, used, per_q, err = 0, {}, [], None
        try:
            for row in kd.iter_jsonl(path):
                fs.add(row)
                if err is not None:
                    if fs.n >= fs.limit:
                        break
                    continue
                n_rows += 1
                if not isinstance(row, dict):
                    err = f"{split} 第 {n_rows} 条不是 JSON 对象"
                    continue
                qid = _row_id(row, n_rows)
                try:
                    where, paras = paragraphs_of(row, ds, qid)
                except kd.StructureError as e:
                    err = f"{split}：{e}"
                    continue
                used[where] = used.get(where, 0) + 1
                per_q.append(len(paras))
                for t, x in paras:
                    counts["n_paragraphs_raw"] += 1
                    title, text = clean(t), clean(x)
                    if not title:
                        counts["n_empty_title"] += 1
                        continue
                    if not text:
                        counts["n_empty_text"] += 1
                        continue
                    key = hashlib.sha1((title + "\x00" + text).encode("utf-8")).digest()
                    if key in seen:
                        counts["n_duplicates"] += 1
                        continue
                    seen.add(key)
                    pid = pid_of(ds, counts["n_passages"])
                    counts["n_passages"] += 1
                    contents = contents_of(title, text)
                    if title_of(contents) != title:
                        counts["n_title_roundtrip_bad"] += 1
                    titles[title] = titles.get(title, 0) + 1
                    if title != last_title:
                        last_title, last_norm = title, normalize_answer(title)
                    if last_norm in wanted:
                        found.add(last_norm)
                        gold_text_keys.add((last_norm, digest(text)))
                    line = (json.dumps({"id": pid, "contents": contents}, ensure_ascii=True) + "\n").encode("ascii")
                    h.update(line)
                    n_bytes += len(line)
                    if sink is not None:
                        sink(line)
                if log is not None and n_rows % 20000 == 0:
                    log(f"{ds} {split}：{n_rows:,} 题，{counts['n_passages']:,} 段")
        except ValueError as e:                 # 不是合法的 JSON Lines / JSON 数组（含 StructureError、编码错误）
            name = os.path.basename(path)
            err = f"{split}（{name}）不是合法的 JSON Lines 或 JSON 数组：{str(e).replace(path, name)}"   # 报错里不留路径
        out_sources[split] = {"name": os.path.basename(path), "rows": n_rows, "fields_used": used,
                              "paragraphs_per_question": _dist(per_q), "fields": fs.out()}
        if err is not None:
            out_sources[split]["rows"] = None
            raise SourceError(err, out_sources)
    counts["n_titles"] = len(titles)
    counts["n_titles_multi_passage"] = sum(1 for v in titles.values() if v > 1)
    return {"sources": out_sources, "counts": counts, "found": found, "gold_text_keys": gold_text_keys,
            "corpus": {"file": CORPUS_FILE, "sha256": h.hexdigest(), "bytes": n_bytes, "lines": counts["n_passages"]}}


def build_checks(ds: str, res: dict, wanted: Set[str]) -> Dict[str, bool]:
    """建库时的核对（13.2 (b)）：任一不通过就不写语料，以退出码 3 停下。"""
    src = res["sources"]
    exp = EXPECTED_ROWS[ds]
    return {"rows_ok": all(src[s]["rows"] == exp[s] for s in SPLITS),
            "single_field_ok": all(len(src[s]["fields_used"]) == 1 for s in SPLITS),
            "distractors_ok": all((src[s]["paragraphs_per_question"]["median"] or 0) >= MIN_MEDIAN_PARAGRAPHS
                                  for s in SPLITS),
            "probe300_gold_titles_ok": wanted <= res["found"],
            "title_roundtrip_ok": res["counts"]["n_title_roundtrip_bad"] == 0}


# ================================================================ 建库记录与语料文件（D0、check-index 用）
def read_record(root: str, ds: str) -> dict:
    """读并核对建库记录：数据集相符、格式版本相同、建库时的核对全部通过、语料文件名与计数齐全。"""
    path = record_path(root, ds)
    name = os.path.basename(path)
    try:
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError) as e:
        raise C1Error(f"读不到 C1 的建库记录 {name}：{e}（先跑 c1_corpus.py build，第 13.2 节）") from e
    if not isinstance(rec, dict) or rec.get("dataset") != ds or rec.get("status") != "ok":
        raise C1Error(f"{name} 不是 {ds} 的有效建库记录")
    if rec.get("format_version") != FORMAT_VERSION:
        raise C1Error(f"{name} 的格式版本是 {rec.get('format_version')!r}，应为 {FORMAT_VERSION}")
    checks = rec.get("checks") or {}
    if not checks or not all(v is True for v in checks.values()):
        raise C1Error(f"{name} 的建库核对没有全部通过：{json.dumps(checks)}")
    corpus = rec.get("corpus") or {}
    if (corpus.get("file") != CORPUS_FILE or not isinstance(corpus.get("lines"), int)
            or not isinstance(corpus.get("sha256"), str) or len(corpus["sha256"]) != 64):
        raise C1Error(f"{name} 缺语料的文件名、行数或 SHA-256")
    return rec


def corpus_files_checked(root: str, ds: str) -> List[str]:
    """该数据集的语料目录里必须只有一个 corpus.jsonl（pyserini 与 D0 都会读目录里的全部 *.json / *.jsonl）。"""
    try:
        files = cp.corpus_files(corpus_dir(root, ds))
    except cp.CorpusError as e:
        raise C1Error(f"{ds} 的 C1 语料目录：{e}") from e
    names = [os.path.basename(f) for f in files]
    if names != [CORPUS_FILE]:
        raise C1Error(f"{ds} 的 C1 语料目录里只能有 {CORPUS_FILE}（现有 {len(names)} 个 *.json / *.jsonl 文件）")
    return files


def scan(files: Sequence[str], wanted_titles: Set[str], wanted_ids: Set[str], log=None
         ) -> Tuple[Set[str], int, Dict[str, str], int]:
    """扫描一个数据集的库：返回（库中出现的 wanted 标题（规范化后）, 总段数, wanted 段号 → 正文摘要,
    wanted 段号重复出现的次数）。标题按第 10.2 节 (d) 0b 第 1 条取（title_of），规范化用 normalize_answer。"""
    found: Set[str] = set()
    digests: Dict[str, str] = {}
    n, dup = 0, 0
    last_raw: Optional[str] = None
    last_norm = ""
    for _, _, line in cp.iter_lines(files):
        try:
            pid, contents = cp.parse_line(line, n)
        except cp.CorpusError as e:
            raise C1Error(str(e)) from e
        n += 1
        if pid in wanted_ids:
            if pid in digests:
                dup += 1
            digests[pid] = digest(contents)
        t = title_of(contents)
        if t is None:
            continue
        if t != last_raw:
            last_raw, last_norm = t, normalize_answer(t)
        if last_norm in wanted_titles:
            found.add(last_norm)
        if log is not None and n % 500_000 == 0:
            log(f"C1 语料扫描：{n:,} 段")
    return found, n, digests, dup


def pool_consistency(recs: Iterable[dict], digests: Dict[str, str]) -> dict:
    """0a 池中的每个（段号, 正文）都要在本数据集的库里、且正文逐字相同（摘要相同）。"""
    n_ids, foreign, mismatch, examples = 0, 0, 0, []
    for r in recs:
        if r.get("routed"):
            continue
        ids, texts = list(r.get("pool_ids") or []), list(r.get("pool_texts") or [])
        if len(ids) != len(texts):
            raise C1Error(f"0a 题 {r.get('qid')} 的 pool_ids 与 pool_texts 长度不同")
        for pid, text in zip(ids, texts):
            n_ids += 1
            d = digests.get(str(pid))
            if d is None:
                foreign += 1
                if len(examples) < SHOW:
                    examples.append(str(pid))
            elif d != digest(text):
                mismatch += 1
    return {"n_pool_ids": n_ids, "n_not_in_corpus": foreign, "n_text_mismatch": mismatch,
            "first_ids_not_in_corpus": examples}
