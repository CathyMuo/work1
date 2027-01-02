# Modified for GMST HotpotQA only. ETC (MIT, Copyright (c) 2025 pkuserc)
# and DRAGIN (Apache-2.0). See factory_assets/GMST_NOTICE.md for changes.
"""Single-query text retrieval through the worker's verified BM25 binding."""


def BM25Search(**kwargs):
    raise RuntimeError("Start via gmst_margin.worker with an authorized BM25 service")


class BM25:
    def __init__(self, index_name):
        self.index_name = index_name
        self.es = BM25Search(index_name=index_name, hostname="localhost",
                             initialize=False, number_of_shards=1).es

    def lexical_search(self, text, top_hits, skip=0):
        if top_hits != 3 or skip:
            raise ValueError("Expected exactly the first three hits")
        clause = dict(query=text, type="best_fields",
                      fields=[self.es.text_key, self.es.title_key], tie_breaker=0.5)
        response = self.es.es.search(index=self.index_name,
                                     search_type="dfs_query_then_fetch",
                                     body={"query": {"multi_match": clause}}, size=top_hits)
        return [item["_source"]["txt"] for item in response["hits"]["hits"]]

    def __call__(self, qry, topk):
        return self.lexical_search(qry, topk)
