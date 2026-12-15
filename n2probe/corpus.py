# -*- coding: utf-8 -*-
"""wiki-18 语料（JsonCollection：每行一个 JSON 对象，字段 id、contents）的逐行读取。只用标准库。

行号从 0 起，跨文件连续，空行不计；文件顺序与 scripts/tax_probe.py 的 corpus_files 相同（目录下的 *.jsonl 与
*.json 合在一起按路径排序；给的是文件时只读该文件）。D0 的标题扫描、E5 建索引的行号与检索服务读正文都用这里的
函数，所以 E5 索引的第 r 行就是语料扫描的第 r 段。
"""
from __future__ import annotations

import glob
import json
import os
from typing import Iterator, List, Optional, Sequence, Set, Tuple

from k1probe.chains import title_of
from steprag.text import normalize_answer

CORPUS_LINES = 21_015_324    # wiki-18 的段数（与 scripts/tax_probe.py 的 CORPUS_LINES 相同；扫描时核对）
ENV_CORPUS_DIR = "STEPRAG_CORPUS_DIR"
POS_SHIFT = 40               # 位置编码：(文件下标 << 40) | 文件内字节偏移（单个文件小于 1 TiB）
READ_BLOCK = 1 << 16


class CorpusError(ValueError):
    """语料读不了或与登记的不符：停止并报告。"""


def corpus_files(path: str) -> List[str]:
    if os.path.isfile(path):
        return [path]
    files = sorted(glob.glob(os.path.join(path, "*.jsonl")) + glob.glob(os.path.join(path, "*.json")))
    if not files:
        raise CorpusError(f"语料目录里没有 *.jsonl 文件：{os.path.basename(os.path.normpath(path))}")
    return files


def file_table(files: Sequence[str]) -> List[dict]:
    """每个语料文件的文件名与字节数（记入索引元数据；检索服务启动时核对，防止语料被换掉）。"""
    return [{"name": os.path.basename(p), "size": os.path.getsize(p)} for p in files]


def pack_pos(file_index: int, offset: int) -> int:
    if not (0 <= offset < (1 << POS_SHIFT)) or file_index < 0:
        raise CorpusError(f"位置超出编码范围：文件 {file_index}，偏移 {offset}")
    return (int(file_index) << POS_SHIFT) | int(offset)


def unpack_pos(pos: int) -> Tuple[int, int]:
    return int(pos) >> POS_SHIFT, int(pos) & ((1 << POS_SHIFT) - 1)


def iter_lines(files: Sequence[str], start_file: int = 0, start_offset: int = 0
               ) -> Iterator[Tuple[int, int, bytes]]:
    """逐行给出（文件下标, 行首字节偏移, 该行字节），跳过空行（只有空白的行）。从 (start_file, start_offset)
    开始读（续跑用；偏移必须是某行的行首）。二进制读取，换行只认 \\n，与文本方式的行数相同（JSON 行里没有裸的 \\r）。"""
    for fi in range(int(start_file), len(files)):
        with open(files[fi], "rb") as f:
            off = int(start_offset) if fi == start_file else 0
            if off:
                f.seek(off)
            for line in f:
                if line.strip():
                    yield fi, off, line
                off += len(line)


def parse_line(line: bytes, row: int) -> Tuple[str, str]:
    """一行语料 → (段号 id, 正文 contents)。段号与 BM25 接口返回的 _id 相同（pyserini 的 docid 即 id 字段）。"""
    try:
        obj = json.loads(line)
    except ValueError as e:
        raise CorpusError(f"语料第 {row} 行不是合法的 JSON：{e}") from e
    if not isinstance(obj, dict) or "id" not in obj:
        raise CorpusError(f"语料第 {row} 行没有 id 字段")
    return str(obj["id"]), str(obj.get("contents", ""))


def scan_titles(files: Sequence[str], wanted: Set[str], log=None) -> Tuple[Set[str], int]:
    """扫描一遍语料：返回（在语料中出现的 wanted 标题（规范化后）, 总段数）。标题按第 10.2 节 (d) 0b 第 1 条取
    （k1probe.chains.title_of），规范化用 normalize_answer；相邻同标题的段只规范化一次。"""
    found: Set[str] = set()
    n = 0
    last_raw: Optional[str] = None
    last_norm = ""
    for _, _, line in iter_lines(files):
        try:
            contents = json.loads(line).get("contents", "")
        except (ValueError, AttributeError) as e:
            raise CorpusError(f"语料第 {n} 行不是合法的 JSON 对象：{e}") from e
        n += 1
        t = title_of(str(contents))
        if t is None:
            continue
        if t != last_raw:
            last_raw, last_norm = t, normalize_answer(t)
        if last_norm in wanted:
            found.add(last_norm)
        if log is not None and n % 2_000_000 == 0:
            log(f"语料扫描：{n:,} 段")
    return found, n


def read_line_at(fd: int, offset: int) -> bytes:
    """按字节偏移读一整行（不含换行符）。用 os.pread，多线程下不共享文件位置。"""
    buf = b""
    pos = int(offset)
    while True:
        chunk = os.pread(fd, READ_BLOCK, pos)
        if not chunk:
            return buf
        k = chunk.find(b"\n")
        if k >= 0:
            return buf + chunk[:k]
        buf += chunk
        pos += len(chunk)
