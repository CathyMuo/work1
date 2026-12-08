# -*- coding: utf-8 -*-
"""检索接口与池子构造（S1、S2）。

检索后端只需实现 ``search(query, k) -> List[Passage]``（按名次排序）。这里给出一个只用标准库的
BM25 客户端，对接与 Elasticsearch 兼容的 ``_search`` 接口；换成其他 BM25 实现时保持同样的
返回格式即可。客户端不经过任何代理，只访问 ``STEPRAG_INDEX_URL`` 指向的地址。
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from .config import BASELINE_MAX_PASSAGES, ENV_INDEX_URL, require_env


@dataclass(frozen=True)
class Passage:
    pid: str
    text: str
    title: str = ""


class Retriever:
    """检索后端的最小接口。"""

    def search(self, query: str, k: int) -> List[Passage]:  # pragma: no cover - 接口
        raise NotImplementedError


class HttpBM25Retriever(Retriever):
    """与 Elasticsearch 兼容的 BM25 检索（multi_match、best_fields、正文 + 标题两个字段、tie_breaker 0.5、
    dfs_query_then_fetch）。返回的段落正文取 ``text_field``，标题取 ``title_field``。"""

    def __init__(self, index_url: Optional[str] = None, text_field: str = "txt", title_field: str = "title",
                 timeout: float = 120.0, retries: int = 2):
        self.index_url = (index_url or require_env(ENV_INDEX_URL)).rstrip("/")
        self.text_field = text_field
        self.title_field = title_field
        self.timeout = float(timeout)
        self.retries = int(retries)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 不走任何代理
        self.calls = 0
        self.seconds = 0.0

    def request_body(self, query: str) -> dict:
        return {"query": {"multi_match": {
            "query": query,
            "type": "best_fields",
            "fields": [self.text_field, self.title_field],
            "tie_breaker": 0.5,
        }}}

    def search(self, query: str, k: int) -> List[Passage]:
        if not query.strip() or k <= 0:
            return []
        url = self.index_url + "/_search?" + urllib.parse.urlencode(
            {"search_type": "dfs_query_then_fetch", "size": int(k)})
        data = json.dumps(self.request_body(query)).encode("utf-8")
        t0 = time.perf_counter()
        last_err = None
        for _ in range(self.retries + 1):
            try:
                req = urllib.request.Request(url, data=data, method="POST",
                                             headers={"Content-Type": "application/json"})
                with self._opener.open(req, timeout=self.timeout) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                hits = res["hits"]["hits"][: int(k)]
                out = [Passage(pid=str(h.get("_id")), text=str(h["_source"].get(self.text_field, "")),
                               title=str(h["_source"].get(self.title_field, ""))) for h in hits]
                self.calls += 1
                self.seconds += time.perf_counter() - t0
                return out
            except Exception as e:  # noqa: BLE001 - 重试后仍失败则抛出
                last_err = e
                time.sleep(1.0)
        raise RuntimeError(f"检索失败：{last_err!r}")


def dedup_by_text(passages: Iterable[Passage]) -> List[Passage]:
    """按正文去重：空正文丢弃，相同正文只留第一次出现的那段（保留名次）。"""
    seen, out = set(), []
    for p in passages:
        if p.text and p.text not in seen:
            seen.add(p.text)
            out.append(p)
    return out


def merge_pool(first: Sequence[Passage], *hit_lists: Sequence[Passage]) -> List[Passage]:
    """``first`` 在前、保持原顺序，然后按给定顺序、按名次接上各个命中列表；段落 id 已在池中的跳过；
    最后按正文去重。"""
    pool: List[Passage] = []
    have = set()
    for p in list(first) + [p for hits in hit_lists for p in hits]:
        if p.pid in have:
            continue
        have.add(p.pid)
        pool.append(p)
    return dedup_by_text(pool)


def build_pool(p0: Sequence[Passage], draft_hits: Sequence[Passage], k: int) -> List[Passage]:
    """S2：C = P0 ∪ 草稿查询前 K（去重，保留名次，P0 在前）；N = |C| ≤ K + 3。"""
    return merge_pool(p0, list(draft_hits)[: int(k)])


def baseline_context(p0: Sequence[Passage], draft_hits: Sequence[Passage], k: int = 5) -> List[Passage]:
    """两遍流程基线（浅池）的上下文：P0 ∪ 草稿查询前 5，按同样规则去重，至多 8 段。"""
    return merge_pool(p0, list(draft_hits)[: int(k)])[:BASELINE_MAX_PASSAGES]
