"""仅连接显式指定的内网 BM25。保留引擎生成的 multi_match 请求和响应解读。"""

from hashlib import sha256
import http.client
import ipaddress
import json
import re
import socket
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

from .protocol import digest, require

NETWORKS = (ipaddress.ip_network((0x0A000000, 8)), ipaddress.ip_network((0xAC100000, 12)),
            ipaddress.ip_network((0xC0A80000, 16)), ipaddress.ip_network(("fc00::", 7)))
REFERENCE = {
    "count": 21015324,
    "uuid": "7b502cf674c791c221b83e70e0b84e9fe2e326a152da3a2ba2431916409ed307",
    "mapping": "61774235c506dc98fe0e226670f937478ae08461245938309b4229b301b4ee23",
    "segments": "548b5f29224a89c99c3c4b00274114fe4ca93945a7b2ddd2274e4dab485e2216",
}


def permitted(address):
    ip = ipaddress.ip_address(address)
    require(ip.is_loopback or any(ip in network for network in NETWORKS), "只接受授权内网地址")
    return ip


def settings(url, kind, snapshot):
    parsed = urlsplit(url)
    require(parsed.scheme in ("http", "https") and parsed.hostname and parsed.username is None
            and not parsed.query and not parsed.fragment and parsed.port != 0
            and not any(c.isspace() for c in url), "BM25 地址格式错误")
    require(re.fullmatch(r"/[a-z0-9][a-z0-9._-]*/?", parsed.path), "地址须含单层索引名")
    require(kind in ("es", "shim"), "指定 es 或 shim")
    if kind == "shim":
        require(re.fullmatch("[a-f0-9]{64}", snapshot), "提供现场索引清单的 SHA-256")
    return dict(url=url, kind=kind, index=parsed.path.strip("/"), snapshot=snapshot)


def _dial(address, timeout, source_address=None):
    host, port = address
    records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips = [permitted(info[4][0]) for info in records]
    for ip in dict.fromkeys(ips):
        sock = socket.socket(socket.AF_INET6 if ip.version == 6 else socket.AF_INET,
                             socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            sock.connect((str(ip), port))
            return sock
        except OSError:
            sock.close()
    raise ConnectionError("BM25 服务不可用")


def _legacy_hash(obj):
    return sha256((json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()).hexdigest()


class Search:
    text_key = "txt"
    title_key = "title"

    def __init__(self, options):
        self.options = options
        self.index = options["index"]
        self.es = self
        self.calls = 0
        self.seconds = 0.0

    def binding(self, index_name, hostname, initialize, number_of_shards):
        require(index_name == self.index and not initialize, "引擎检索索引不符")
        return SimpleNamespace(es=self)

    def request(self, suffix, body=None):
        url = urlsplit(self.options["url"])
        client = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = client(url.hostname, url.port, timeout=100)
        conn._create_connection = _dial
        payload = None if body is None else json.dumps(body).encode()
        try:
            conn.request("GET" if body is None else "POST", url.path.rstrip("/") + suffix,
                         payload, {"Content-Type": "application/json"})
            response = conn.getresponse()
            require(response.status == 200, f"BM25 HTTP {response.status}")
            data = json.loads(response.read())
            require(isinstance(data, dict) and "error" not in data and not data.get("timed_out")
                    and not data.get("_shards", {}).get("failed"), "检索失败或结果不完整")
            return data
        finally:
            conn.close()

    def search(self, search_type, index, body, size):
        clause = body["query"]["multi_match"]
        require(index == self.index and size == 3 and search_type == "dfs_query_then_fetch"
                and clause["fields"] == ["txt", "title"] and clause["type"] == "best_fields"
                and clause["tie_breaker"] == 0.5, "BM25 查询协议变化")
        started = time.monotonic()
        result = self.request("/_search?search_type=dfs_query_then_fetch&size=3", body)
        self.seconds += time.monotonic() - started
        hits = result["hits"]["hits"]
        require(isinstance(hits, list) and len(hits) <= 3 and
                all(isinstance(h["_source"]["txt"], str) and h["_source"]["txt"].strip()
                    for h in hits), "BM25 返回字段不完整")
        self.calls += 1
        return result

    def probe(self):
        meta = {"kind": self.options["kind"], "snapshot": self.options["snapshot"]}
        if meta["kind"] == "es":
            settings = self.request("/_settings")[self.index]["settings"]["index"]
            meta.update(count=self.request("/_count")["count"],
                        uuid=sha256(settings["uuid"].encode()).hexdigest(),
                        mapping=_legacy_hash(self.request("/_mapping")),
                        segments=_legacy_hash(self.request("/_segments")))
            require(meta["count"] == REFERENCE["count"], "Wikipedia18 索引文档数不符")
        hits = []
        for query in ("Pacific Ocean", "Apollo program"):
            payload = {"query": {"multi_match": {"query": query, "type": "best_fields",
                                                 "fields": ["txt", "title"], "tie_breaker": 0.5}}}
            result = self.search("dfs_query_then_fetch", self.index, payload, 3)
            docs = [h["_source"]["txt"] for h in result["hits"]["hits"]]
            require(len(docs) == 3, "探针没有返回三段文本")
            hits.append(digest(docs))
        meta["probes"] = hits
        meta["matches_historical_es"] = all(meta.get(k) == v for k, v in REFERENCE.items())
        return meta
