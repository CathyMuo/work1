"""Synthetic transport checks. No network, model or dataset required."""

from io import BytesIO
import ipaddress
import json
from pathlib import Path
import socket
import ssl
import tempfile
import unittest
from unittest.mock import patch

from quco.services import ServiceError, Services, cache_key, validate_config


def hits(n=3):
    return {"hits": {"hits": [{"_source": {"txt": f"synthetic {i}"}} for i in range(n)]}}


class TestServices(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.file = self.root / "input.json"
        self.config = dict(bm25_url="http://localhost:9200/wiki", bm25_index="wiki",
                           bm25_snapshot="test-snapshot",
                           count_url="http://localhost:9201/", count_mode="service", count_index="test")
        self.s = Services(self.config, self.root / "worker")
        for api in ("socket.create_connection", "socket.socket", "socket.getaddrinfo"):
            guard = patch(api, side_effect=AssertionError("network disabled"))
            guard.start()
            self.addCleanup(guard.stop)

    def offline(self, entries):
        self.file.write_text(json.dumps(entries), encoding="utf-8")
        cfg = dict(self.config, count_mode="cache_only", count_cache=str(self.file))
        del cfg["count_url"]
        return Services(cfg, self.root / "worker")

    def test_validate_url(self):
        for endpoint in ("https://bad..name", "http://user:password@localhost/",
                         "ftp://localhost/", "https://localhost/?key=x", "http://[2001:db8::1]/"):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                validate_config(dict(self.config, count_url=endpoint))
        with self.assertRaises(ValueError):
            validate_config(dict(self.config, count_mode="cache_only"))
        with self.assertRaises(ValueError):
            validate_config(dict(self.config, bm25_url="http://localhost"))
        with self.assertRaises(ValueError):
            validate_config(dict(self.config, bm25_index=""))
        with self.assertRaises(ValueError):
            validate_config(dict(self.config, bm25_index="mismatch"))
        with self.assertRaises(ValueError):
            validate_config(dict(self.config, bm25_snapshot=" "))
        validate_config(dict(self.config, bm25_url="https://search.invalid/a/wiki/"))
        validate_config(dict(self.config, count_url="http://" + str(ipaddress.ip_address(0x0A000001))))

    @patch("socket.socket")
    @patch("socket.getaddrinfo")
    def test_mixed_resolution_rejected_before_connect(self, resolve, create):
        service = Services(dict(self.config, count_url="https://counts.invalid"), self.root)
        resolve.assert_not_called()
        resolve.return_value = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ip, 443, 0, 0))
                                for ip in ("fd00::7", "2001:db8::1")]
        with self.assertRaises(ServiceError):
            service.count("alpha")
        resolve.assert_called_once()
        create.assert_not_called()

    @patch("ssl.SSLContext.wrap_socket", autospec=True)
    @patch("socket.socket")
    @patch("socket.getaddrinfo")
    def test_pin_private_dns_keep_verified_tls_hostname(self, resolve, create, wrap):
        service = Services(dict(self.config, count_url="https://counts.invalid/lookup"), self.root)
        resolve.return_value = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00::7", 443, 0, 0))]
        wrap.return_value.makefile.return_value = BytesIO(
            b'HTTP/1.1 200 OK\r\nContent-Length: 12\r\n\r\n{"count": 8}')
        self.assertEqual(service.count("alpha"), 8)
        resolve.assert_called_once_with("counts.invalid", 443, type=socket.SOCK_STREAM)
        create.return_value.connect.assert_called_once_with(("fd00::7", 443))
        self.assertEqual(wrap.call_args.kwargs["server_hostname"], "counts.invalid")
        self.assertTrue(wrap.call_args.args[0].check_hostname)
        self.assertEqual(wrap.call_args.args[0].verify_mode, ssl.CERT_REQUIRED)
        self.assertIn(b"Host: counts.invalid", wrap.return_value.sendall.call_args_list[0].args[0])

    @patch("quco.services.http.client.HTTPConnection")
    def test_reject_redirect(self, connection):
        client = connection.return_value
        client.getresponse.return_value.status = 307
        with self.assertRaisesRegex(ServiceError, "307"):
            self.s.count("token")
        client.request.assert_called_once()
        client.close.assert_called_once()
        self.assertEqual(self.s.stats["count_errors"], 1)

    @patch("quco.services._post")
    def test_cache_only_strict(self, post):
        key = '{"args": ["alpha"], "kwargs": {"index": "test"}}'
        service = self.offline({key: 0})
        self.assertEqual(service.count("alpha"), 0)
        with self.assertRaisesRegex(ServiceError, "cache miss"):
            service.count("beta")
        post.assert_not_called()
        self.assertEqual(service.stats["count_hits"], 1)
        self.assertEqual(service.stats["count_misses"], 1)
        self.assertEqual(service.stats["count_errors"], 1)
        for entries in ({}, {key: None}, {key: True}, {cache_key("alpha", "other"): 1}):
            with self.assertRaises(ServiceError):
                self.offline(entries)

    @patch("quco.services._post")
    def test_incomplete_cache_and_failed_probe(self, post):
        for key, value in ((cache_key("beta", "test"), None),
                           (cache_key("beta", "other"), 3), ("bad", 3)):
            with self.assertRaisesRegex(ServiceError, "entry 2"):
                self.offline({cache_key("alpha", "test"): 1, key: value})
        post.assert_not_called()
        post.side_effect = [hits(), {"count": 9}, TimeoutError()]
        with self.assertRaisesRegex(ServiceError, "preflight failed"):
            self.s.check()
        self.assertEqual(self.s.stats["count_errors"], 1)

    @patch("quco.services._post")
    def test_count_and_cooccurrence(self, post):
        post.side_effect = [{"count": 0}, {"count": 8}]
        self.assertEqual(self.s.count("alpha", index="test"), 0)
        self.assertEqual(self.s.count("alpha"), 0)
        self.assertEqual(self.s.count("alpha AND beta"), 8)
        self.assertEqual(post.call_args_list[0].args[2],
                         {"query": "alpha", "index": "test", "query_type": "count"})
        self.assertEqual(post.call_args_list[1].args[2], {
            "query": "alpha AND beta", "index": "test", "query_type": "count",
            "max_diff_tokens": 1000, "max_clause_freq": 500000})
        resumed = Services(self.config, self.root / "worker")
        self.assertEqual(resumed.count("alpha AND beta"), 8)
        self.assertEqual(resumed.stats["count_hits"], 1)
        self.assertEqual(resumed.stats["count_requests"], 0)
        with self.assertRaisesRegex(ServiceError, "cache miss"):
            self.offline({cache_key("alpha", "test"): 0}).count("alpha AND beta")
        self.assertEqual(post.call_count, 2)

    @patch("quco.services._post")
    def test_count_errors_do_not_poison_cache(self, post):
        post.side_effect = [TimeoutError(), {}, {"count": 0, "error": "failed"},
                            {"count": 4, "index": "other"}, -1, False, {"count": 2}]
        for _ in range(6):
            with self.assertRaises(ServiceError):
                self.s.count("beta")
        self.assertEqual(self.s.stats["count_errors"], 6)
        self.assertEqual(self.s.count("beta"), 2)
        self.assertEqual(self.s.stats["count_hits"], 0)

    @patch("quco.services._post")
    def test_search_and_preflight(self, post):
        post.side_effect = [hits(), {"count": 100}, {"count": 1}, hits(5), {"timed_out": True},
                            {"_shards": {"failed": 1}}, hits(0)]
        self.s.check()
        self.assertEqual(post.call_count, 3)
        self.assertEqual(self.s.search("term"), ["synthetic 0", "synthetic 1", "synthetic 2"])
        _, suffix, payload, _ = post.call_args.args
        self.assertIn("size=3", suffix)
        self.assertEqual(payload["query"]["multi_match"]["query"], "term")
        for _ in range(2):
            with self.assertRaises(ServiceError):
                self.s.search("term")
        self.assertEqual(self.s.stats["bm25_errors"], 2)
        with self.assertRaisesRegex(ServiceError, "three passages"):
            self.s.check()


if __name__ == "__main__":
    unittest.main()
