# -*- coding: utf-8 -*-
"""n2probe/dense.py 与 scripts/e5_dense.py（指南第 12.3 节）：分片、fp16 打包、精确内积检索（分片分块的前 k 合并与
全量精确检索逐条相同，即 IndexFlatIP 的语义；含重复向量的并列）、前 k 的比较、检索接口的格式（与 HttpBM25Retriever
对接）、建索引主循环（续跑、停止文件、语料多或少）、合并、核对与命令行（门控、不覆盖、--dry-run）。

torch 与 faiss 不在时，对应的两项对照跳过（执行环境里的 `e5_dense.py selftest` 在 CPU 上做同样的对照）；本机的
单测只用标准库。编码器与 torch 索引用假的代替（结构与真实的相同）。"""
import contextlib
import hashlib
import importlib.util
import io
import ipaddress
import json
import os
import random
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
_spec = importlib.util.spec_from_file_location("e5_dense_under_test", os.path.join(_HERE, "..", "scripts", "e5_dense.py"))
e5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e5)

from n2probe import corpus as cp, dense as dn  # noqa: E402
from steprag.retrieval import HttpBM25Retriever  # noqa: E402

DIM = 16


def have(mod):
    return importlib.util.find_spec(mod) is not None


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rand_vecs(n, dim, seed, dups=()):
    rng = random.Random(seed)
    vs = [dn.l2_normalize([rng.gauss(0, 1) for _ in range(dim)]) for _ in range(n)]
    for a, b in dups:
        vs[b] = list(vs[a])
    return dn.unpack_f16(dn.pack_f16(vs), dim)


def fake_vec(text):
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return dn.l2_normalize([float(b) + 1.0 for b in h[:DIM]])


class FakeMat:
    def __init__(self, rows):
        self.rows = rows

    def float(self):
        return self

    def tolist(self):
        return [list(r) for r in self.rows]


class FakeEncoder:
    """与 E5Encoder 同一接口：输入已带前缀；输出按 fp16 取整。"""
    dim = DIM

    def __init__(self, model_dir, device="cpu", batch_tokens=0, max_batch=0):
        self.model_dir = model_dir

    def encode(self, texts):
        return FakeMat(dn.unpack_f16(dn.pack_f16([fake_vec(t) for t in texts]), DIM))

    def encode_bytes(self, texts):
        return dn.pack_f16([fake_vec(t) for t in texts])

    def encode_query(self, query):
        return self.encode([dn.QUERY_PREFIX + query]).tolist()[0]


class FakeIndex:
    """与 TorchIndex 同一接口，内部用 PyIndex（同样的分片分块合并）。"""

    def __init__(self, shards, dim, devices, chunk_rows=1 << 18, log=None):
        self.vectors = []
        for sh in shards:
            with open(sh["path"], "rb") as f:
                self.vectors += dn.unpack_f16(f.read(), dim)
        self.py = dn.PyIndex(self.vectors, n_shards=len(shards), chunk_rows=5)

    def search_many(self, queries, k):
        return self.py.search_many(queries, k)

    def row_vector(self, row):
        return list(self.vectors[row])


def fake_cpu_reference(shards, dim, queries, k, block_rows=0):
    vs = []
    for sh in shards:
        with open(sh["path"], "rb") as f:
            vs += dn.unpack_f16(f.read(), dim)
    return [dn.brute_force(vs, q, k) for q in queries]


class TestBasics(unittest.TestCase):
    def test_recipe_frozen(self):
        self.assertEqual(dn.E5_MODEL_TAG, "e5-base-v2")
        self.assertEqual((dn.E5_DIM, dn.MAX_TOKENS, dn.TOPK_SLACK), (768, 512, 16))
        self.assertEqual((dn.PASSAGE_PREFIX, dn.QUERY_PREFIX), ("passage: ", "query: "))
        self.assertEqual(dn.RECIPE["search"], "exact_inner_product")
        self.assertEqual((dn.RECIPE["compute_dtype"], dn.RECIPE["store_dtype"]), ("float16", "float16"))
        self.assertEqual((dn.ENV_E5_DIR, dn.ENV_E5_INDEX, dn.ENV_E5_URL),
                         ("STEPRAG_E5_DIR", "STEPRAG_E5_INDEX", "STEPRAG_E5_URL"))

    def test_row_range_covers(self):
        for total in (0, 1, 7, 21_015_324):
            for n in (1, 2, 3, 4, 7):
                rs = [dn.row_range(k, n, total) for k in range(1, n + 1)]
                self.assertEqual(rs[0][0], 0)
                self.assertEqual(rs[-1][1], total)
                self.assertTrue(all(a[1] == b[0] for a, b in zip(rs, rs[1:])))
        self.assertEqual(dn.row_range(1, 4), (0, 5_253_831))
        with self.assertRaises(dn.DenseError):
            dn.row_range(5, 4, 10)

    def test_fp16_roundtrip(self):
        v = [[0.1, -0.5, 1.0, 0.0], [65504.0, -2.0 ** -14, 3.140625, 1e-8]]
        b = dn.pack_f16(v)
        self.assertEqual(len(b), 16)
        u = dn.unpack_f16(b, 4)
        self.assertEqual(u[0][1:3], [-0.5, 1.0])
        self.assertAlmostEqual(u[0][0], 0.1, places=3)
        self.assertEqual(dn.pack_f16(u), b)
        self.assertEqual(dn.l2_normalize([3.0, 4.0]), [0.6, 0.8])
        self.assertEqual(dn.l2_normalize([0.0, 0.0]), [0.0, 0.0])

    def test_model_dir(self):
        with tempfile.TemporaryDirectory() as d:
            good, bad = os.path.join(d, "e5-base-v2"), os.path.join(d, "e5-large-v2")
            for p in (good, bad):
                os.makedirs(p)
                with open(os.path.join(p, "config.json"), "w") as f:
                    f.write("{}")
            self.assertEqual(dn.check_model_dir(good + os.sep), "e5-base-v2")
            with self.assertRaises(dn.DenseError):
                dn.check_model_dir(bad)
            os.makedirs(os.path.join(d, "x", "e5-base-v2"))
            with self.assertRaises(dn.DenseError):
                dn.check_model_dir(os.path.join(d, "x", "e5-base-v2"))
            with self.assertRaises(dn.DenseError):
                dn.check_model_dir("")


class TestExactSearch(unittest.TestCase):
    """分片分块的精确内积检索 = 全量精确检索（IndexFlatIP 的语义），并列按行号。"""

    def setUp(self):
        self.vecs = rand_vecs(500, 12, 3, dups=((5, 400), (6, 401), (7, 499), (100, 101)))
        rng = random.Random(9)
        self.queries = [dn.l2_normalize([rng.gauss(0, 1) for _ in range(12)]) for _ in range(5)]
        self.queries += [self.vecs[5], self.vecs[100]]

    def test_pyindex_equals_brute_force(self):
        for n_shards in (1, 3, 4):
            for chunk in (1, 7, 64, 1000):
                idx = dn.PyIndex(self.vecs, n_shards=n_shards, chunk_rows=chunk)
                for k in (1, 3, 20, 100):
                    for q in self.queries:
                        self.assertEqual(idx.search(q, k), dn.brute_force(self.vecs, q, k))

    def test_ties_by_row_and_prefix(self):
        top = dn.brute_force(self.vecs, self.vecs[5], 3)
        self.assertEqual([r for _, r in top[:2]], [5, 400])            # 重复向量并列：行号小的在前
        self.assertEqual(top[0][0], top[1][0])
        full = dn.brute_force(self.vecs, self.queries[0], 100)
        for k in (1, 5, 50):
            self.assertEqual(dn.brute_force(self.vecs, self.queries[0], k), full[:k])
        self.assertEqual(dn.merge_topk([(1.0, 3), (1.0, 1), (2.0, 9)], 2), [(2.0, 9), (1.0, 1)])
        self.assertEqual(dn.merge_topk([(1.0, 3)], 0), [])

    def test_compare_topk(self):
        ref = [(0.9, 1), (0.8, 2), (0.7, 3)]
        self.assertTrue(dn.compare_topk(ref, list(ref))["same"])
        self.assertTrue(dn.compare_topk([(0.9, 1), (0.8, 2), (0.7, 4)], ref)["same"])     # 第 k 名并列：哪段都对
        self.assertFalse(dn.compare_topk([(0.9, 1), (0.8, 2), (0.75, 4)], ref)["same"])
        tie = [(0.9, 1), (0.8, 2), (0.70001, 4)]
        self.assertTrue(dn.compare_topk(tie, ref)["same"])               # 边界并列（差 ≤ 1e-4）换了一段：等价
        swap = [(0.9, 1), (0.80001, 3), (0.8, 2)]
        c = dn.compare_topk(swap, [(0.9, 1), (0.80001, 2), (0.8, 3)])
        self.assertTrue(c["same"])
        self.assertEqual(c["n_order_swaps"], 2)
        self.assertFalse(dn.compare_topk(ref[:2], ref)["same"])
        self.assertFalse(dn.compare_topk([(0.9, 1), (0.85, 2), (0.7, 3)], ref)["same"])

    @unittest.skipUnless(have("torch"), "本机没有 torch：由执行环境的 selftest 对照")
    def test_torch_index_equals_brute_force(self):
        with tempfile.TemporaryDirectory() as d:
            cuts, shards = [0, 120, 333, 500], []
            for j in range(3):
                path = os.path.join(d, f"v{j}.vec")
                with open(path, "wb") as f:
                    f.write(dn.pack_f16(self.vecs[cuts[j]:cuts[j + 1]]))
                shards.append({"path": path, "lo": cuts[j], "n_rows": cuts[j + 1] - cuts[j]})
            for chunk in (7, 1 << 18):
                idx = dn.TorchIndex(shards, 12, ["cpu"], chunk_rows=chunk)
                got = idx.search_many(self.queries, 20)
                ref = dn.cpu_reference_topk(shards, 12, self.queries, 20, block_rows=50)
                for g, r, q in zip(got, ref, self.queries):
                    bf = dn.brute_force(self.vecs, q, 20)
                    self.assertTrue(dn.compare_topk(g, bf, 1e-5)["same"])
                    self.assertTrue(dn.compare_topk(r, bf, 1e-5)["same"])
                self.assertEqual(idx.row_vector(400), self.vecs[400])

    @unittest.skipUnless(have("faiss") and have("numpy"), "本机没有 faiss：执行环境里有时对照 IndexFlatIP")
    def test_faiss_index_flat_ip(self):
        import faiss
        import numpy as np
        x = np.asarray(self.vecs, dtype="float32")
        index = faiss.IndexFlatIP(x.shape[1])
        index.add(x)
        D, I = index.search(np.asarray(self.queries, dtype="float32"), 20)
        py = dn.PyIndex(self.vecs, n_shards=4, chunk_rows=37)
        for qi, q in enumerate(self.queries):
            got = [(float(s), int(r)) for s, r in zip(D[qi], I[qi])]
            self.assertTrue(dn.compare_topk(py.search(q, 20), got, 1e-5)["same"])


class TestService(unittest.TestCase):
    def test_parse_search_and_response(self):
        body = json.dumps({"query": {"multi_match": {"query": "who", "fields": ["txt"]}}}).encode()
        self.assertEqual(dn.parse_search("/wiki18_e5/_search?search_type=dfs_query_then_fetch&size=7", body),
                         ("wiki18_e5", "who", 7))
        for path, b in (("/x/_count?size=3", body), ("/_search?size=3", body), ("/x/_search?size=abc", body),
                        ("/x/_search?size=3", b"{}"), ("/x/_search?size=1001", body), ("/x/_search?size=3", b"[")):
            with self.assertRaises(dn.DenseError):
                dn.parse_search(path, b)
        r = dn.es_response([("12", 0.5, '"T"\nbody')])
        self.assertEqual(r["hits"]["hits"][0], {"_id": "12", "_score": 0.5, "_source": {"txt": '"T"\nbody', "title": ""}})

    def test_service_meta(self):
        meta = {"format": dn.FORMAT, "model": "e5-base-v2", "recipe": dict(dn.RECIPE), "n_rows": 9, "verified": True}
        dn.check_service_meta(meta, 9)
        for bad in ({"hits": {}}, dict(meta, model="bge-base"), dict(meta, recipe=dict(dn.RECIPE, max_tokens=256)),
                    dict(meta, n_rows=8), dict(meta, verified=False)):
            with self.assertRaises(dn.DenseError):
                dn.check_service_meta(bad, 9)

    def test_make_server_binds_loopback_only(self):
        srv = e5.make_server(None, {"format": dn.FORMAT}, 0)
        try:
            self.assertTrue(ipaddress.ip_address(srv.server_address[0]).is_loopback)
        finally:
            srv.server_close()


def write_corpus(d, n=60, dup=((7, 40),)):
    texts = [f'"Title {i % 9}"\nPassage body number {i}.' for i in range(n)]
    for a, b in dup:
        texts[b] = texts[a]
    lines = [json.dumps({"id": str(5000 + i), "contents": t}) for i, t in enumerate(texts)]
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "part-00.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines[:23]) + "\n\n")
    with open(os.path.join(d, "part-01.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines[23:]) + "\n")
    return texts


class TestBuildShard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cdir = os.path.join(self.tmp.name, "corpus")
        self.texts = write_corpus(self.cdir)
        self.files = cp.corpus_files(self.cdir)
        self.enc = FakeEncoder("x").encode_bytes

    def build(self, out, k, n, **kw):
        return dn.build_shard(self.files, out, k, n, self.enc, DIM, model="e5-base-v2", total=60, chunk_rows=4,
                              corpus_table=cp.file_table(self.files), **kw)

    def read(self, out, k, n):
        p = dn.shard_paths(out, k, n)
        return tuple(read_bytes(p[x]) for x in ("vec", "pos", "ids"))

    def test_rows_positions_ids(self):
        out = os.path.join(self.tmp.name, "a")
        for k in (1, 2, 3):
            r = self.build(out, k, 3)
            self.assertEqual((r["status"], r["n_rows"]), ("ok", 20))
        vec, pos, ids = b"", b"", b""
        for k in (1, 2, 3):
            v, p, i = self.read(out, k, 3)
            vec, pos, ids = vec + v, pos + p, ids + i
        self.assertEqual(ids.decode().split("\n")[:-1], [str(5000 + i) for i in range(60)])
        self.assertEqual(dn.unpack_f16(vec, DIM)[41], dn.unpack_f16(dn.pack_f16([fake_vec("passage: " + self.texts[41])]),
                                                                    DIM)[0])
        import struct
        fds = [os.open(f, os.O_RDONLY) for f in self.files]
        try:
            for row, val in enumerate(struct.unpack("<60q", pos)):
                fi, off = cp.unpack_pos(val)
                self.assertEqual(cp.parse_line(cp.read_line_at(fds[fi], off), row), (str(5000 + row), self.texts[row]))
        finally:
            for fd in fds:
                os.close(fd)
        done = read_json(dn.shard_paths(out, 2, 3)["done"])
        self.assertEqual((done["first_id"], done["last_id"], done["lo"], done["hi"]), ("5020", "5039", 20, 40))
        self.assertEqual(done["vec_sha256"], dn.sha256_file(dn.shard_paths(out, 2, 3)["vec"]))
        with self.assertRaises(dn.DenseError):
            self.build(out, 2, 3)                                          # 已完成：不重做

    def test_stop_and_resume_identical(self):
        a, b = os.path.join(self.tmp.name, "a"), os.path.join(self.tmp.name, "b")
        self.build(a, 2, 2)
        stop = os.path.join(self.tmp.name, "STOP")
        calls = {"n": 0}

        def enc(texts):
            calls["n"] += 1
            if calls["n"] == 3:
                open(stop, "w").close()
            return self.enc(texts)
        r = dn.build_shard(self.files, b, 2, 2, enc, DIM, model="e5-base-v2", total=60, chunk_rows=4, stop_file=stop,
                           corpus_table=cp.file_table(self.files))
        self.assertEqual((r["status"], r["rows_done"]), ("stopped", 12))
        os.remove(stop)
        with self.assertRaises(dn.DenseError):
            self.build(b, 2, 2)                                            # 已有部分结果：要 --resume
        with open(dn.shard_paths(b, 2, 2)["vec"], "ab") as f:
            f.write(b"\x00" * 7)                                           # 中断时多写了半块：续跑截掉
        r = self.build(b, 2, 2, resume=True)
        self.assertEqual(r["status"], "ok")
        self.assertEqual(self.read(a, 2, 2), self.read(b, 2, 2))

    def test_corpus_size_mismatch(self):
        with self.assertRaises(cp.CorpusError):
            dn.build_shard(self.files, os.path.join(self.tmp.name, "c"), 2, 2, self.enc, DIM, model="m", total=59,
                           chunk_rows=4)                                   # 语料多于登记的段数
        with self.assertRaises(cp.CorpusError):
            dn.build_shard(self.files, os.path.join(self.tmp.name, "d"), 2, 2, self.enc, DIM, model="m", total=61,
                           chunk_rows=4)                                   # 语料少于登记的段数
        with self.assertRaises(dn.DenseError):
            dn.build_shard(self.files, os.path.join(self.tmp.name, "e"), 1, 2, lambda t: b"\x00", DIM, model="m",
                           total=60, chunk_rows=4)                         # 编码器返回的字节数不对


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.cdir, self.idir = os.path.join(root, "corpus"), os.path.join(root, "index")
        self.texts = write_corpus(self.cdir)
        self.model = os.path.join(root, "models", "e5-base-v2")
        os.makedirs(self.model)
        with open(os.path.join(self.model, "config.json"), "w") as f:
            f.write("{}")
        self.d0 = os.path.join(root, "runs", "n2", "d0.summary.json")
        self.write_d0("pass", True)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, {"STEPRAG_E5_DIR": self.model, "STEPRAG_E5_INDEX": self.idir,
                                                         "STEPRAG_CORPUS_DIR": self.cdir}))
        stack.enter_context(mock.patch.object(e5.dn, "E5Encoder", FakeEncoder))
        stack.enter_context(mock.patch.object(e5.dn, "TorchIndex", FakeIndex))
        stack.enter_context(mock.patch.object(e5.dn, "cpu_reference_topk", fake_cpu_reference))

    def write_d0(self, verdict, full):
        os.makedirs(os.path.dirname(self.d0), exist_ok=True)
        with open(self.d0, "w") as f:
            json.dump({"verdict": {"D0": verdict}, "full_run": full}, f)

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            rc = e5.main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def build_all(self, n=2):
        for k in range(1, n + 1):
            rc, out, err = self.cli("build", "--shard", f"{k}/{n}", "--total-rows", "60", "--chunk-rows", "6",
                                    "--device", "cpu", "--d0-summary", self.d0)
            self.assertEqual(rc, 0, err + out)
        rc, out, err = self.cli("merge", "--shards", str(n), "--total-rows", "60")
        self.assertEqual(rc, 0, err + out)
        return json.loads(out)

    def test_build_merge_verify(self):
        meta = self.build_all()
        self.assertEqual((meta["n_rows"], meta["dim"], len(meta["shards"]), meta["model"]), (60, DIM, 2, "e5-base-v2"))
        self.assertEqual(meta["recipe"], dn.RECIPE)
        self.assertEqual(self.cli("merge", "--shards", "2", "--total-rows", "60")[0], 2)      # 不覆盖
        self.assertEqual(self.cli("build", "--shard", "1/2", "--total-rows", "60", "--d0-summary", self.d0)[0], 2)
        rc, out, err = self.cli("verify", "--devices", "cpu", "--device", "cpu")
        self.assertEqual(rc, 0, err + out)
        v = json.loads(out)
        self.assertTrue(v["pass"])
        self.assertEqual((v["reencode"]["n"], v["reencode"]["n_id_mismatch"], v["reencode"]["n_below"]), (60, 0, 0))
        self.assertEqual(v["self_retrieval"]["n"], 60)
        self.assertEqual(v["self_retrieval"]["self"] + v["self_retrieval"]["duplicate_vector"], 60)
        self.assertEqual(v["self_retrieval"]["duplicate_vector"], 1)                       # 第 40 段与第 7 段相同
        self.assertEqual(v["sharded_vs_cpu_reference"]["n_same"], 20)
        self.assertTrue(os.path.isfile(os.path.join(self.idir, "e5.verify.json")))
        self.assertEqual(self.cli("verify", "--devices", "cpu", "--device", "cpu")[0], 2)   # 不覆盖
        rc, out, _ = self.cli("serve", "--dry-run", "--devices", "cpu")
        self.assertEqual((rc, json.loads(out)["verify"]), (0, "pass"))

    def test_verify_catches_id_misalignment(self):
        self.build_all()
        p = os.path.join(self.idir, dn.IDS_NAME)
        lines = read_bytes(p).decode("utf-8").split("\n")
        lines[3], lines[4] = lines[4], lines[3]
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        rc, out, err = self.cli("verify", "--devices", "cpu", "--device", "cpu")
        self.assertEqual(rc, 3, err + out)
        v = json.loads(out)
        self.assertFalse(v["pass"])
        self.assertEqual(v["reencode"]["n_id_mismatch"], 2)
        with mock.patch.object(e5, "make_server") as ms:
            self.assertEqual(self.cli("serve", "--devices", "cpu", "--query-device", "cpu")[0], 2)   # verify 没过：不启动
        ms.assert_not_called()

    def test_gates_and_dry_run(self):
        self.write_d0("fail", True)
        rc, out, _ = self.cli("build", "--shard", "1/2", "--total-rows", "60", "--d0-summary", self.d0)
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(out)["status"], "error")
        rc, out, _ = self.cli("build", "--shard", "1/2", "--total-rows", "60", "--d0-summary", self.d0, "--dry-run")
        self.assertEqual(rc, 0)
        s = json.loads(out)
        self.assertEqual((s["status"], s["lo"], s["hi"]), ("dry_run", 0, 30))
        self.assertIn("fail", s["gate_d0"])
        self.assertFalse(os.path.exists(self.idir))                                      # dry-run 不写文件
        self.assertEqual(self.cli("build", "--shard", "3/2", "--d0-summary", self.d0, "--dry-run")[0], 2)
        with mock.patch.dict(os.environ, {"STEPRAG_E5_DIR": os.path.join(self.tmp.name, "models")}):
            self.assertEqual(self.cli("build", "--shard", "1/2", "--d0-summary", self.d0, "--dry-run")[0], 2)
        self.assertEqual(self.cli("serve", "--dry-run")[0], 2)                           # 还没有索引
        self.write_d0("pass", True)
        self.build_all()
        rc, out, _ = self.cli("serve", "--dry-run", "--devices", "cpu")
        self.assertEqual((rc, json.loads(out)["n_rows"]), (0, 60))
        self.assertIn("verify", json.loads(out)["verify"])                                # 还没跑 verify：只报告
        self.assertEqual(self.cli("serve", "--devices", "cpu", "--query-device", "cpu")[0], 2)
        with open(os.path.join(self.cdir, "part-01.jsonl"), "a") as f:
            f.write("\n")                                                                 # 语料文件变了
        self.assertEqual(self.cli("serve", "--dry-run")[0], 2)

    def test_service_route_with_http_retriever(self):
        """HttpBM25Retriever → 检索服务的请求处理 → 段号与正文与语料逐段一致，名次按内积降序。"""
        meta = self.build_all()
        files = cp.corpus_files(self.cdir)
        pos = e5.PosTable(os.path.join(self.idir, dn.POS_NAME))
        backend = e5.DenseBackend(FakeEncoder("x"), FakeIndex(e5.shard_specs(self.idir, meta), DIM, ["cpu"]),
                                  e5.CorpusReader(files, pos))
        meta_body = json.dumps({"format": dn.FORMAT}).encode()

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class Opener:
            def open(self, req, timeout=None):
                path = req.full_url.split("localhost:9201", 1)[1]
                code, body = e5.route(req.get_method(), path, req.data, backend, meta_body)
                if code != 200:
                    raise RuntimeError(body)
                return Resp(body)

        r = HttpBM25Retriever("http://localhost:9201/wiki18_e5", retries=0)
        r._opener = Opener()
        hits = r.search("Passage body number 12", 8)
        self.assertEqual(len(hits), 8)
        ids = [str(5000 + i) for i in range(60)]
        for h in hits:
            self.assertEqual(h.text, self.texts[ids.index(h.pid)])
        q = FakeEncoder("x").encode_query("Passage body number 12")
        ref = dn.brute_force(FakeIndex(e5.shard_specs(self.idir, meta), DIM, ["cpu"]).vectors, q, 8)
        self.assertEqual([h.pid for h in hits], [ids[row] for _, row in ref])
        self.assertEqual(r.search("", 5), [])
        self.assertEqual(e5.route("GET", "/wiki18_e5/_n2meta", b"", backend, meta_body), (200, meta_body))
        self.assertEqual(e5.route("GET", "/wiki18_e5/_search", b"", backend, meta_body)[0], 404)
        self.assertEqual(e5.route("POST", "/wiki18_e5/_search?size=5", b"{}", backend, meta_body)[0], 400)


@unittest.skipUnless(have("torch"), "本机没有 torch：执行环境（steprag 环境有 torch）里运行")
class TestSelftest(unittest.TestCase):
    """真实的 torch 实现（不打补丁）：selftest 的对照全部通过。"""

    def test_selftest(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            rc = e5.main(["selftest"])
        self.assertEqual(rc, 0, err.getvalue() + out.getvalue())
        s = json.loads(out.getvalue())
        self.assertTrue(s["pass"])
        self.assertEqual(s["n_failed"], 0)


if __name__ == "__main__":
    unittest.main()
