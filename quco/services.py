"""Explicit BM25 and Infini-gram transports. No public fallback, proxies or redirects."""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import socket
import tempfile
from time import perf_counter
from urllib.parse import urlsplit

from steprag.retrieval import HttpBM25Retriever


class ServiceError(RuntimeError):
    """Stop this shard on an invalid or unavailable measurement."""


_PRIVATE = tuple(ipaddress.ip_network(pair) for pair in (
    (0x0A000000, 8), (0xAC100000, 12), (0xC0A80000, 16), ("fc00::", 7),
))


def _private_address(host):
    ip = ipaddress.ip_address(host)
    if not (ip.is_loopback or any(ip in network for network in _PRIVATE)):
        raise ValueError("expected an authorized private or loopback address")
    return ip


def _endpoint(url):
    if not isinstance(url, str) or any(c.isspace() or ord(c) < 32 for c in url):
        raise ValueError("expected an explicit service URL")
    u = urlsplit(url)
    if (u.scheme not in ("http", "https") or not u.hostname or u.username is not None
            or u.query or u.fragment or u.port == 0 or "%" in u.hostname):
        raise ValueError("expected an HTTP(S) endpoint without credentials, query or fragment")
    try:
        ipaddress.ip_address(u.hostname)
    except ValueError:
        label = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
        if len(u.hostname) > 253 or not all(re.fullmatch(label, x) for x in u.hostname.split(".")):
            raise ValueError("invalid service hostname") from None
    else:
        _private_address(u.hostname)
    return u


def _connect_private(address, timeout, source_address=None):
    """Connect to a validated numeric address without a second hostname lookup."""
    host, port = address
    if host == "localhost":
        candidates = [ipaddress.ip_address(0x7F000001)]
    else:
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            # Reject mixed public/private DNS before attempting any connection.
            candidates = [_private_address(record[4][0]) for record in records]
        else:
            candidates = [_private_address(literal)]
    last_error = None
    for ip in dict.fromkeys(candidates):
        sock = socket.socket(socket.AF_INET6 if ip.version == 6 else socket.AF_INET,
                             socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect((str(ip), port))
            return sock
        except OSError as error:
            last_error = error
            sock.close()
    raise ServiceError("no reachable private service address") from last_error


def validate_config(config: dict) -> None:
    for key in ("bm25_index", "bm25_snapshot", "count_index"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"missing {key}")
    u = _endpoint(config.get("bm25_url"))
    index = config["bm25_index"]
    if (not re.fullmatch(r"[a-zA-Z0-9._-]+", index) or index in (".", "..")
            or u.path.rstrip("/").split("/")[-1] != index):
        raise ValueError("bm25_url must end with the configured bm25_index")
    mode = config.get("count_mode")
    if mode == "service":
        _endpoint(config.get("count_url"))
    elif mode != "cache_only" or config.get("count_url"):
        raise ValueError("set count_mode to service or cache_only without a count_url")
    cache = config.get("count_cache")
    if cache:
        if not Path(cache).is_absolute() or not Path(cache).is_file():
            raise ValueError("count_cache must be an absolute path to an existing file")
    elif mode == "cache_only":
        raise ValueError("cache_only requires count_cache")
    timeout = config.get("timeout", 30)
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("invalid service timeout")


def _post(url, suffix, payload, timeout):
    endpoint = _endpoint(url)
    cls = http.client.HTTPSConnection if endpoint.scheme == "https" else http.client.HTTPConnection
    port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    connection = cls(endpoint.hostname, port, timeout=timeout)
    # Keep the HTTP Host header and the standard verified TLS hostname/SNI.
    # Override only the TCP dialer on this connection, never global DNS.
    connection._create_connection = _connect_private
    path = endpoint.path.rstrip("/") + suffix if suffix else endpoint.path or "/"
    try:
        connection.request("POST", path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ServiceError(f"service returned HTTP {response.status}")
        value = json.loads(response.read())
        if isinstance(value, dict) and "error" in value:
            raise ServiceError("service reported an error")
        return value
    finally:
        connection.close()


def cache_key(query, index):
    """Upstream _make_infini_cache_key(query, index=index)."""
    return json.dumps({"args": [query], "kwargs": {"index": index}}, ensure_ascii=False, sort_keys=True)


def _integer(value):
    if type(value) is not int or value < 0:
        raise ServiceError("expected a nonnegative integer count")
    return value


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ServiceError("duplicate count cache keys")
    return obj


def _load_cache(path, index):
    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(data, dict) or not data:
        raise ServiceError("invalid or empty Infini-gram cache")
    for position, (key, value) in enumerate(data.items(), 1):
        try:
            parsed = json.loads(key)
        except ValueError as error:
            raise ServiceError(f"malformed Infini-gram key at entry {position}") from error
        args = parsed.get("args") if isinstance(parsed, dict) else None
        if (not isinstance(args, list) or len(args) != 1 or not isinstance(args[0], str)
                or not args[0].strip() or key != cache_key(args[0], index)):
            raise ServiceError(f"wrong count cache format or index at entry {position}")
        if type(value) is not int or value < 0:
            raise ServiceError(f"invalid cached count at entry {position}; exclude failed lookups")
    return data


def _save_count(path, value):
    """An interrupted process cannot publish a partial entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(str(value).encode())
    try:
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


class Services:
    def __init__(self, config: dict, cache_dir: Path):
        validate_config(config)
        self.config = config.copy()
        self.timeout = config.get("timeout", 30)
        self.cache_dir = Path(cache_dir)
        self.index = config["count_index"]
        cache = config.get("count_cache")
        self.counts = _load_cache(cache, self.index) if cache else {}
        self.bm25 = HttpBM25Retriever(index_url=config["bm25_url"])
        self.stats = dict(bm25_calls=0, bm25_seconds=0.0, bm25_errors=0,
                          count_hits=0, count_misses=0, count_requests=0,
                          count_seconds=0.0, count_errors=0)

    def search(self, query: str) -> list[str]:
        start = perf_counter()
        self.stats["bm25_calls"] += 1
        try:
            if not isinstance(query, str) or not query.strip():
                raise ServiceError("empty BM25 query")
            response = _post(self.config["bm25_url"], "/_search?search_type=dfs_query_then_fetch&size=3",
                             self.bm25.request_body(query), self.timeout)
            if response.get("timed_out") or response.get("_shards", {}).get("failed"):
                raise ServiceError("incomplete BM25 search")
            hits = response["hits"]["hits"]
            if not isinstance(hits, list):
                raise ServiceError("invalid BM25 hits")
            docs = [h["_source"]["txt"] for h in hits[:3]]
            if any(not isinstance(d, str) or not d.strip() for d in docs):
                raise ServiceError("invalid BM25 document")
            return docs
        except Exception as error:
            self.stats["bm25_errors"] += 1
            if isinstance(error, ServiceError):
                raise
            raise ServiceError(f"BM25 request failed ({type(error).__name__})") from error
        finally:
            self.stats["bm25_seconds"] += perf_counter() - start

    def _request_count(self, query):
        payload = dict(index=self.index, query_type="count", query=query)
        if "AND" in query or "OR" in query:
            payload.update(max_diff_tokens=1000, max_clause_freq=500000)
        self.stats["count_requests"] += 1
        result = _post(self.config["count_url"], "", payload, self.timeout)
        if isinstance(result, dict):
            if "error" in result or result.get("index", self.index) != self.index:
                raise ServiceError("Infini-gram error or index mismatch")
            result = result.get("count")
        return _integer(result)

    def count(self, query: str, *, index=None) -> int:
        start = perf_counter()
        try:
            if not isinstance(query, str) or not query.strip() or index not in (None, self.index):
                raise ServiceError("invalid Infini-gram query or index")
            key = cache_key(query, self.index)
            if key in self.counts:
                self.stats["count_hits"] += 1
                return self.counts[key]
            digest = hashlib.sha256(key.encode()).hexdigest()
            # A strict replay may only read the declared, fingerprinted source cache.
            path = self.cache_dir / digest[:2] / digest
            strict = self.config["count_mode"] == "cache_only"
            if not strict and path.is_file():
                result = _integer(json.loads(path.read_bytes()))
                self.stats["count_hits"] += 1
            else:
                self.stats["count_misses"] += 1
                if strict:
                    raise ServiceError(f"Infini-gram cache miss ({digest})")
                result = self._request_count(query)
                _save_count(path, result)
            self.counts[key] = result
            return result
        except Exception as error:
            self.stats["count_errors"] += 1
            if isinstance(error, ServiceError):
                raise
            raise ServiceError(f"Infini-gram request failed ({type(error).__name__})") from error
        finally:
            self.stats["count_seconds"] += perf_counter() - start

    def check(self):
        """Probe real endpoints or validate the declared snapshot in cache-only mode."""
        if len(self.search("ocean")) != 3:
            raise ServiceError("BM25 preflight requires three passages")
        if self.config["count_mode"] == "service":
            start = perf_counter()
            try:
                if not self._request_count("lighthouse"):
                    raise ServiceError("unexpected empty Infini-gram probe")
                self._request_count("lighthouse AND harbor")
            except Exception as error:
                self.stats["count_errors"] += 1
                raise ServiceError(f"Infini-gram preflight failed ({type(error).__name__})") from error
            finally:
                self.stats["count_seconds"] += perf_counter() - start
