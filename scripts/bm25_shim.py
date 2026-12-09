#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ES 兼容的 BM25 检索接口（只实现 POST /<index>/_search）。

后端：pyserini LuceneSearcher（BM25）。冻结配方：k1 = 1.2，b = 0.75，索引分析器不词干。
用法：STEPRAG_BM25_INDEX=<索引目录> python scripts/bm25_shim.py --port 9200
请求体只需 multi_match（fields 取 txt；title 不单独拆分字段，见指南第 4 节）。
返回 ES 形状：hits.hits[]._id、_source.txt、_source.title。
注意：本文件未在真实语料上运行过；厂内首次使用前按指南第 4 节做检索重合率核对。
"""
import argparse
import json
import os

from fastapi import FastAPI, Request
import uvicorn
from pyserini.pyclass import autoclass
from pyserini.search.lucene import LuceneSearcher

K1, B = 1.2, 0.75


def build_app(index_dir: str) -> FastAPI:
    searcher = LuceneSearcher(index_dir)
    searcher.set_bm25(K1, B)
    # 索引按冻结配方用 --stemmer none 建；pyserini 的 searcher.search(str) 内部用英文
    # Porter 分析器解析查询（"Paris" -> "pari"），与不词干的索引对不上，任何查询都 0 命中。
    # 这里用 StandardAnalyzer 解析查询，使查询分析与索引分析一致（仍然不词干）。
    StandardAnalyzer = autoclass('org.apache.lucene.analysis.standard.StandardAnalyzer')
    QueryParser = autoclass('org.apache.lucene.queryparser.classic.QueryParser')
    parser = QueryParser('contents', StandardAnalyzer())
    app = FastAPI()

    @app.post("/{index_name}/_search")
    async def search(index_name: str, request: Request):
        body = await request.json()
        size = int(request.query_params.get("size", 10))
        q = str(body["query"]["multi_match"]["query"])
        if not q.strip():
            return {"hits": {"total": {"value": 0}, "hits": []}}
        hits = searcher.object.search(parser.parse(QueryParser.escape(q)), size)
        out = []
        for h in hits:
            doc = searcher.doc(h.docid)
            raw = doc.raw() if doc is not None else ""
            txt = json.loads(raw).get("contents", "") if raw else ""
            out.append({"_id": h.docid, "_score": h.score, "_source": {"txt": txt, "title": ""}})
        return {"hits": {"total": {"value": len(out)}, "hits": out}}

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9200)
    ap.add_argument("--index", default=os.environ.get("STEPRAG_BM25_INDEX", ""))
    a = ap.parse_args()
    if not a.index:
        raise SystemExit("缺少索引目录：设置 STEPRAG_BM25_INDEX 或 --index")
    uvicorn.run(build_app(a.index), host="localhost", port=a.port)
