# -*- coding: utf-8 -*-
"""C1 库的扫描与页面之间的提及（指南第 16.3 节 (b)，运行前写死）。只用标准库。

页面：规范化标题（normalize_answer(title_of(段落))）相同的各段算同一页，与 D0、T0 的金标页判定相同。
提及：一段的正文（第一行标题之后）里出现另一页的完整标题。
  - 标题与正文都切成词与标点（\\w+ 或单个标点），逐项相同才算出现：区分大小写，保留括号，忽略空白差别；
  - 词典是本数据集 C1 库的全部标题；从左到右取最长匹配，匹配过的词不再参与别的匹配（"New York City" 不算提及 "New York"）；
  - 提及自己这一页的不算。
索引只由段落原文得出：不使用题号、同题共现、来源划分或段号相邻关系。段号只用来核对 0a 池子与检索结果确实来自本库。
"""
from __future__ import annotations

import hashlib
import re
from array import array
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from k1probe import data as kd
from k1probe.chains import body_of, title_of
from n2probe import c1, corpus as cp
from steprag.text import normalize_answer

_TOKEN = re.compile(r"\w+|[^\w\s]")


def tokens(s: str) -> List[str]:
    return _TOKEN.findall(s)


def digest64(contents: str) -> int:
    """正文摘要（SHA-1 的前 8 字节）：只用于逐段比对。"""
    return int.from_bytes(hashlib.sha1(contents.encode("utf-8")).digest()[:8], "big")


class TitleMatcher:
    """标题词典：从左到右、最长匹配、互不重叠。"""

    def __init__(self):
        self._page: Dict[Tuple[str, ...], int] = {}
        self._lens: Dict[str, Set[int]] = {}
        self._order: Dict[str, Tuple[int, ...]] = {}

    def add(self, title: str, page: int) -> None:
        t = tuple(tokens(title))
        if t and t not in self._page:
            self._page[t] = page
            self._lens.setdefault(t[0], set()).add(len(t))

    def finish(self) -> "TitleMatcher":
        self._order = {k: tuple(sorted(v, reverse=True)) for k, v in self._lens.items()}
        return self

    def find(self, toks: Sequence[str]) -> Set[int]:
        out: Set[int] = set()
        order, page = self._order, self._page
        i, n = 0, len(toks)
        while i < n:
            step = 1
            for ln in order.get(toks[i], ()):
                if i + ln <= n:
                    p = page.get(tuple(toks[i:i + ln]))
                    if p is not None:
                        out.add(p)
                        step = ln
                        break
            i += step
        return out


class Scan:
    """一个数据集的 C1 库扫描一遍（need_mentions 时两遍）的结果。"""

    def __init__(self, ds: str):
        self.ds = ds
        self.n_lines = 0
        self.sha256 = ""
        self.ids_sequential = True              # 第 i 行的段号就是 c1-<数据集>-<i>
        self.digests = array("Q")
        self.pages: Set[str] = set()            # 库中全部页面（规范化标题）
        self.passages: Dict[str, List[Tuple[int, str, str]]] = {}      # wanted 页 → [(行号, 原标题, 正文)]
        self.mentions: Dict[str, List[Tuple[int, Set[str]]]] = {}      # wanted 页 → [(行号, 提及的页)]
        self.n_inlinks: Dict[str, int] = {}     # 种子页 → 提及它的不同外页数 N_s

    def row_of(self, pid: str) -> Optional[int]:
        """段号 → 行号；不是本库的段号时返回 None。"""
        prefix = c1.pid_of(self.ds, 0)[:-c1.ID_WIDTH]
        tail = pid[len(prefix):]
        if not pid.startswith(prefix) or not tail.isdigit():
            return None
        i = int(tail)
        return i if i < self.n_lines and c1.pid_of(self.ds, i) == pid else None

    def same_text(self, pid: str, contents: str) -> bool:
        i = self.row_of(str(pid))
        return i is not None and self.digests[i] == digest64(str(contents))

    def mentioned(self, page: str, rows: Optional[Set[int]] = None) -> Set[str]:
        """一页（或只看其中 rows 这些行）提及的页面。"""
        return {m for i, ms in self.mentions.get(page, ()) if rows is None or i in rows for m in ms}


def scan(ds: str, path: str, wanted: Iterable[str] = (), seeds: Iterable[str] = (), need_mentions: bool = True) -> Scan:
    """wanted：要留下正文与提及的页（缺页与种子页）；seeds：要数 N_s 的种子页。"""
    want, seed_names = set(wanted), set(seeds)
    s = Scan(ds)
    s.sha256 = kd.sha256_file(path)
    page_id: Dict[str, int] = {}
    names: List[str] = []
    line_page = array("l")
    matcher = TitleMatcher()
    for n, (_, _, line) in enumerate(cp.iter_lines([path])):
        pid, contents = cp.parse_line(line, n)
        s.ids_sequential = s.ids_sequential and pid == c1.pid_of(ds, n)
        s.digests.append(digest64(contents))
        s.n_lines += 1
        title = title_of(contents)
        norm = normalize_answer(title) if title is not None else ""
        if not norm:
            line_page.append(-1)
            continue
        if norm not in page_id:
            page_id[norm] = len(names)
            names.append(norm)
        line_page.append(page_id[norm])
        matcher.add(title, page_id[norm])
        if norm in want:
            s.passages.setdefault(norm, []).append((n, title, body_of(contents)))
    s.pages = set(names)
    if not need_mentions:
        return s
    matcher.finish()
    inlinks: Dict[int, Set[int]] = {page_id[x]: set() for x in seed_names if x in page_id}
    for n, (_, _, line) in enumerate(cp.iter_lines([path])):
        me = line_page[n]
        if me < 0:
            continue
        found = matcher.find(tokens(body_of(cp.parse_line(line, n)[1])))
        found.discard(me)
        for p in found:
            if p in inlinks:
                inlinks[p].add(me)
        if names[me] in want:
            s.mentions.setdefault(names[me], []).append((n, {names[p] for p in found}))
    s.n_inlinks = {names[p]: len(v) for p, v in inlinks.items()}
    return s
