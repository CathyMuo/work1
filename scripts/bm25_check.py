#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指南第 4 节 (d) 的核对：接口一致性（shim vs 直接 pyserini）+ top-5 含金标比例。

接口一致性：对每题，shim 返回的 top-3 段落 ID 必须与在同一索引上、用同一分析器
（StandardAnalyzer + QueryParser，与 shim 相同）直接检索得到的 top-3 逐条相同。
描述性：top-5 里含规范化金标答案（子串，与 steprag.text.answer_in_passages 同口径）的题比例。

用法（需 pyserini 环境）：
  STEPRAG_INDEX_URL=... STEPRAG_DATA_DIR=... STEPRAG_BM25_INDEX=... python scripts/bm25_check.py [--n 50]
"""
import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from steprag.text import answer_in_passages, normalize_answer  # noqa: E402

K1, B = 1.2, 0.75


def shim_search(url, query, k):
    body = {"query": {"multi_match": {"query": query, "type": "best_fields",
                                      "fields": ["txt", "title"], "tie_breaker": 0.5}}}
    req = urllib.request.Request(url + f"?search_type=dfs_query_then_fetch&size={k}",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["hits"]["hits"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--datasets", default="musique,hotpotqa,2wikimultihopqa")
    args = ap.parse_args()

    from pyserini.pyclass import autoclass
    from pyserini.search.lucene import LuceneSearcher
    idx = os.environ.get("STEPRAG_BM25_INDEX", "")
    if not idx:
        raise SystemExit("需要 STEPRAG_BM25_INDEX")
    t0 = time.time()
    searcher = LuceneSearcher(idx)
    searcher.set_bm25(K1, B)
    StandardAnalyzer = autoclass('org.apache.lucene.analysis.standard.StandardAnalyzer')
    QueryParser = autoclass('org.apache.lucene.queryparser.classic.QueryParser')
    parser = QueryParser('contents', StandardAnalyzer())
    print(f"[check] 直接打开索引耗时 {time.time() - t0:.1f} 秒")

    url = os.environ.get("STEPRAG_INDEX_URL", "http://localhost:9200/wiki").rstrip("/") + "/_search"
    data_dir = os.environ["STEPRAG_DATA_DIR"]
    out = {}
    for ds in [d for d in args.datasets.split(",") if d]:
        rows = [json.loads(l) for l in open(os.path.join(data_dir, ds, "questions.jsonl"))][: args.n]
        mismatch, lat, gold5 = [], [], 0
        for r in rows:
            q = r["question"]
            t = time.perf_counter()
            hits = shim_search(url, q, 3)
            lat.append(time.perf_counter() - t)
            direct = [h.docid for h in searcher.object.search(parser.parse(QueryParser.escape(q)), 3)]
            if [h["_id"] for h in hits] != direct:
                mismatch.append({"qid": r["id"], "question": q[:60],
                                 "shim": [h["_id"] for h in hits], "direct": direct})
            top5 = shim_search(url, q, 5)
            texts = [h["_source"]["txt"] for h in top5]
            golds = [g for g in (r.get("golden_answers") or []) if g]
            if golds and any(answer_in_passages(normalize_answer(g), texts) for g in golds):
                gold5 += 1
        n = len(rows)
        out[ds] = {"n": n, "n_mismatch": len(mismatch), "mismatch_samples": mismatch[:3],
                   "gold_in_top5_rate": round(gold5 / n, 4) if n else None,
                   "shim_latency_ms_mean": round(1000 * sum(lat) / len(lat), 1) if lat else None,
                   "shim_latency_ms_max": round(1000 * max(lat), 1) if lat else None}
        print(f"[check] {ds}: n={n} 不一致={len(mismatch)} "
              f"top5含金标={out[ds]['gold_in_top5_rate']} "
              f"延迟 均值{out[ds]['shim_latency_ms_mean']}ms 最大{out[ds]['shim_latency_ms_max']}ms")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
