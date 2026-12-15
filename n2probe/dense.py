# -*- coding: utf-8 -*-
"""E5 稠密检索（指南第 12.3 节，运行前写死）：常量与配方、行区间分片、向量文件格式、精确内积检索的分块前 k 与合并、
检索接口的请求与返回格式。

只用标准库的部分（单测覆盖）：配方常量、分片、fp16 打包、前 k 合并、纯 Python 参考检索（PyIndex 与 brute_force）、
接口格式、建索引的主循环（编码器以参数传入）。torch 的部分（E5Encoder、TorchIndex、cpu_reference_topk）只在执行环境
运行，用到时才 import torch；它们与纯 Python 参考实现走同一个合并函数，由 `e5_dense.py selftest` 在 CPU 上逐条对照。

检索是精确内积（向量已 L2 归一化，即余弦），与 FAISS 的 IndexFlatIP 在数学上相同（都不做近似）。名次按
（内积降序, 行号升序）排；每块先取前 k + TOPK_SLACK 个候选再合并，所以并列时取行号小的（并列超过 16 个的极端情形除外）。
唯一的差别是向量按 fp16 存储，内积几乎相同的段落名次可能互换（登记在指南第 12.3 节）。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .corpus import CORPUS_LINES, CorpusError, iter_lines, pack_pos, parse_line

# ================================================================ 预先登记的配方（指南第 12.3 节，不得事后修改）
E5_MODEL_TAG = "e5-base-v2"      # 模型目录名必须含此串（不自行换型号）
E5_DIM = 768
PASSAGE_PREFIX = "passage: "     # 段落输入：前缀 + contents（含第一行标题）
QUERY_PREFIX = "query: "
MAX_TOKENS = 512                 # 超长截断
RECIPE = {"model_tag": E5_MODEL_TAG, "dim": E5_DIM, "passage_prefix": PASSAGE_PREFIX, "query_prefix": QUERY_PREFIX,
          "max_tokens": MAX_TOKENS, "pooling": "attention_mask_mean_last_hidden", "normalize": "l2",
          "compute_dtype": "float16", "store_dtype": "float16", "search": "exact_inner_product"}
TOPK_SLACK = 16
MAX_K = 1000
ENV_E5_DIR = "STEPRAG_E5_DIR"        # E5 模型目录（含 config.json）
ENV_E5_INDEX = "STEPRAG_E5_INDEX"    # 向量目录（建索引的输出、检索服务的输入）
ENV_E5_URL = "STEPRAG_E5_URL"        # E5 检索服务的索引地址（与 STEPRAG_INDEX_URL 同一形式）
META_NAME = "e5.meta.json"
POS_NAME, IDS_NAME = "e5.pos.i64", "e5.ids.txt"
META_PATH_SUFFIX = "/_n2meta"        # 检索服务的元数据接口：GET <索引地址>/_n2meta
FORMAT = "n2-e5-flat-v1"


class DenseError(ValueError):
    """参数、输入或索引文件不能用：停止并报告。"""


# ================================================================ 分片与文件名
def row_range(k: int, n: int, total: int = CORPUS_LINES) -> Tuple[int, int]:
    """第 k 片（1 ≤ k ≤ n）的连续行区间 [lo, hi)。各片互不重叠，合起来正好是 [0, total)。"""
    if not 1 <= k <= n:
        raise DenseError(f"分片应满足 1 ≤ k ≤ n，收到 {k}/{n}")
    return (k - 1) * total // n, k * total // n


def shard_stem(k: int, n: int) -> str:
    return f"e5.s{k}of{n}"


def shard_paths(index_dir: str, k: int, n: int) -> Dict[str, str]:
    stem = os.path.join(index_dir, shard_stem(k, n))
    return {"vec": stem + ".vec", "pos": stem + ".pos", "ids": stem + ".ids", "progress": stem + ".progress.json",
            "done": stem + ".done.json", "failed": stem + ".failed.json"}


def check_model_dir(model_dir: str) -> str:
    """模型目录名必须含 e5-base-v2，且含 config.json；返回目录名（记入元数据）。"""
    name = os.path.basename(os.path.normpath(model_dir or ""))
    if not model_dir:
        raise DenseError(f"缺少环境变量 {ENV_E5_DIR}（E5 模型目录）")
    if E5_MODEL_TAG not in name:
        raise DenseError(f"E5 模型目录名 {name!r} 不含 {E5_MODEL_TAG}：停止并报告 A，不自行换型号")
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        raise DenseError(f"E5 模型目录 {name} 里没有 config.json")
    return name


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ================================================================ fp16 打包（纯 Python；与 numpy 的 '<f2' 逐字节相同）
def pack_f16(rows: Iterable[Sequence[float]]) -> bytes:
    out = bytearray()
    for r in rows:
        out += struct.pack(f"<{len(r)}e", *r)
    return bytes(out)


def unpack_f16(buf: bytes, dim: int) -> List[List[float]]:
    n = len(buf) // (2 * dim)
    vals = struct.unpack(f"<{n * dim}e", buf[: n * dim * 2])
    return [list(vals[i * dim:(i + 1) * dim]) for i in range(n)]


def l2_normalize(v: Sequence[float]) -> List[float]:
    s = math.sqrt(sum(x * x for x in v))
    return [x / s for x in v] if s > 0 else [0.0 for _ in v]


# ================================================================ 前 k 与合并（纯 Python；torch 实现也用它做最后的合并）
def merge_topk(cands: Iterable[Tuple[float, int]], k: int) -> List[Tuple[float, int]]:
    """候选 (内积, 行号) → 按（内积降序, 行号升序）取前 k。"""
    return sorted(cands, key=lambda x: (-x[0], x[1]))[: max(0, int(k))]


def brute_force(vectors: Sequence[Sequence[float]], q: Sequence[float], k: int) -> List[Tuple[float, int]]:
    """参考实现：对全部行算精确内积，按（内积降序, 行号升序）取前 k（即 IndexFlatIP 的语义，并列按行号）。"""
    return merge_topk(((sum(a * b for a, b in zip(v, q)), r) for r, v in enumerate(vectors)), k)


class PyIndex:
    """纯 Python 的分片精确内积检索（单测与 selftest 的参考）：行按连续区间分成 n_shards 片，每片按 chunk_rows 分块，
    每块取前 k + TOPK_SLACK 个候选，最后统一合并。结构与 TorchIndex 相同。"""

    def __init__(self, vectors: Sequence[Sequence[float]], n_shards: int = 1, chunk_rows: int = 1 << 16):
        self.vectors = [list(v) for v in vectors]
        n = len(self.vectors)
        self.parts = [row_range(j + 1, n_shards, n) for j in range(n_shards)]
        self.chunk_rows = max(1, int(chunk_rows))

    def search(self, q: Sequence[float], k: int) -> List[Tuple[float, int]]:
        kk = int(k) + TOPK_SLACK
        cands: List[Tuple[float, int]] = []
        for lo, hi in self.parts:
            for s in range(lo, hi, self.chunk_rows):
                e = min(hi, s + self.chunk_rows)
                block = [(sum(a * b for a, b in zip(self.vectors[r], q)), r) for r in range(s, e)]
                cands.extend(merge_topk(block, kk))
        return merge_topk(cands, k)

    def search_many(self, queries: Sequence[Sequence[float]], k: int) -> List[List[Tuple[float, int]]]:
        return [self.search(q, k) for q in queries]


def compare_topk(got: Sequence[Tuple[float, int]], ref: Sequence[Tuple[float, int]], tol: float = 1e-4) -> dict:
    """两份前 k 是否“精确检索意义下相同”：按位置的内积差都 ≤ tol；行号集合的差别只出现在与第 k 名内积相差 ≤ tol 的
    边界段落上；同一行在两边的内积差 ≤ tol。返回 {same, max_score_diff, n_set_diff, n_order_swaps}。"""
    k = min(len(got), len(ref))
    if len(got) != len(ref):
        return {"same": False, "reason": "length", "max_score_diff": None, "n_set_diff": None, "n_order_swaps": None}
    if k == 0:
        return {"same": True, "max_score_diff": 0.0, "n_set_diff": 0, "n_order_swaps": 0}
    diffs = [abs(a[0] - b[0]) for a, b in zip(got, ref)]
    gs, rs = {r for _, r in got}, {r for _, r in ref}
    edge = min(got[-1][0], ref[-1][0])
    gmap, rmap = {r: s for s, r in got}, {r: s for s, r in ref}
    score_of = dict(rmap)
    score_of.update(gmap)
    bad_set = [r for r in gs ^ rs if abs(score_of[r] - edge) > tol]
    bad_row = [r for r in gs & rs if abs(gmap[r] - rmap[r]) > tol]
    swaps = sum(1 for a, b in zip(got, ref) if a[1] != b[1])
    same = max(diffs) <= tol and not bad_set and not bad_row
    return {"same": same, "max_score_diff": max(diffs), "n_set_diff": len(gs ^ rs), "n_order_swaps": swaps}


# ================================================================ 检索接口的格式（与 scripts/bm25_shim.py 相同）
def parse_search(path: str, body: bytes) -> Tuple[str, str, int]:
    """POST /<index>/_search?size=k，请求体 {"query": {"multi_match": {"query": ...}}}。返回（索引名, 查询, k）。"""
    from urllib.parse import parse_qs, urlparse
    u = urlparse(path)
    parts = [p for p in u.path.split("/") if p]
    if len(parts) != 2 or parts[1] != "_search":
        raise DenseError(f"只支持 POST /<index>/_search，收到 {u.path!r}")
    size = parse_qs(u.query).get("size", ["10"])[0]
    try:
        k = int(size)
        obj = json.loads(body.decode("utf-8") if body else "{}")
        q = str(obj["query"]["multi_match"]["query"])
    except (ValueError, KeyError, TypeError) as e:
        raise DenseError(f"请求格式不对：{e!r}") from e
    if not 0 <= k <= MAX_K:
        raise DenseError(f"size 应在 0..{MAX_K} 之间，收到 {k}")
    return parts[0], q, k


def es_response(hits: Sequence[Tuple[str, float, str]]) -> dict:
    """[(段号, 内积, 正文)] → ES 形状：hits.hits[]._id、_score、_source.txt、_source.title（title 为空，同 BM25 接口）。"""
    return {"hits": {"total": {"value": len(hits)},
                     "hits": [{"_id": pid, "_score": float(s), "_source": {"txt": txt, "title": ""}}
                              for pid, s, txt in hits]}}


def fetch_meta(index_url: str, timeout: float = 30.0) -> dict:
    """向 E5 检索服务要元数据（GET <索引地址>/_n2meta），不走代理。"""
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(index_url.rstrip("/") + META_PATH_SUFFIX, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_service_meta(meta: dict, expected_rows: int = CORPUS_LINES) -> None:
    """D1、D2 运行前核对：E5 服务的模型目录名含 e5-base-v2，配方与登记的相同，行数是语料全集，索引已通过 verify。"""
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise DenseError("E5 检索服务的元数据格式不对（STEPRAG_E5_URL 是否指向了 BM25 接口？）")
    if E5_MODEL_TAG not in str(meta.get("model", "")):
        raise DenseError(f"E5 检索服务的模型 {meta.get('model')!r} 不含 {E5_MODEL_TAG}")
    if meta.get("recipe") != RECIPE:
        raise DenseError("E5 检索服务的配方与第 12.3 节登记的不同")
    if int(meta.get("n_rows", -1)) != expected_rows:
        raise DenseError(f"E5 检索服务的行数 {meta.get('n_rows')} 不是 {expected_rows}")
    if meta.get("verified") is not True:
        raise DenseError("E5 检索服务的索引没有通过 verify（第 12.3 节）")


# ================================================================ 建索引的主循环（编码器以参数传入；单测用假编码器）
def _write_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=True, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _truncate(path: str, size: int) -> None:
    with open(path, "ab") as f:
        f.truncate(int(size))


def build_shard(files: Sequence[str], index_dir: str, k: int, n: int,
                encode: Callable[[List[str]], bytes], dim: int, *, model: str, total: int = CORPUS_LINES,
                chunk_rows: int = 16384, resume: bool = False, stop_file: str = "", log=None,
                corpus_table: Optional[List[dict]] = None) -> dict:
    """编码第 k/n 片的行 [lo, hi)：encode(段落输入的列表) 返回 fp16 行优先的字节（每行 dim 个值）。
    逐块追加写 .vec（向量）、.pos（每行在语料里的位置，int64 小端）、.ids（每行的段号，一行一个），每块写完后更新
    .progress.json；完成后写 .done.json（含三个文件的 SHA-256）。续跑（resume）时把三个文件截到进度记录的长度，
    从记录的语料位置接着读。停止文件出现时在块之间停下（返回 status = stopped）。"""
    lo, hi = row_range(k, n, total)
    p = shard_paths(index_dir, k, n)
    if os.path.exists(p["done"]):
        raise DenseError(f"{os.path.basename(p['done'])} 已存在：该片已完成，不重做（换 STEPRAG_E5_INDEX）")
    have = [x for x in ("vec", "pos", "ids", "progress") if os.path.exists(p[x])]
    if have and not resume:
        raise DenseError(f"该片已有部分结果（{', '.join(have)}）：续跑加 --resume")
    os.makedirs(index_dir, exist_ok=True)
    rows_done, start_file, start_off = 0, 0, 0
    if resume and os.path.exists(p["progress"]):
        with open(p["progress"], encoding="utf-8") as f:
            prog = json.load(f)
        if (prog.get("lo"), prog.get("hi"), prog.get("dim")) != (lo, hi, dim):
            raise DenseError("进度记录的行区间或维数与本次不同：停止并报告")
        rows_done = int(prog["rows_done"])
        for x, key in (("vec", "vec_bytes"), ("pos", "pos_bytes"), ("ids", "ids_bytes")):
            _truncate(p[x], int(prog[key]))
        start_file, start_off = int(prog["next_file"]), int(prog["next_offset"])
    else:
        for x in ("vec", "pos", "ids"):
            _truncate(p[x], 0)
    t0 = time.time()
    row = lo + rows_done if rows_done else 0
    sizes = {x: os.path.getsize(p[x]) for x in ("vec", "pos", "ids")}
    batch_texts: List[str] = []
    batch_pos: List[int] = []
    batch_ids: List[str] = []
    first_id = last_id = None
    status = "ok"
    it = iter_lines(files, start_file, start_off)

    def flush(next_fi: int, next_off: int) -> None:
        nonlocal rows_done
        vec = encode(batch_texts)
        if len(vec) != len(batch_texts) * dim * 2:
            raise DenseError(f"编码器返回 {len(vec)} 字节，应为 {len(batch_texts) * dim * 2}")
        with open(p["vec"], "ab") as f:
            f.write(vec)
            f.flush()
            os.fsync(f.fileno())
        with open(p["pos"], "ab") as f:
            f.write(struct.pack(f"<{len(batch_pos)}q", *batch_pos))
            f.flush()
            os.fsync(f.fileno())
        with open(p["ids"], "ab") as f:
            f.write("".join(x + "\n" for x in batch_ids).encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        rows_done += len(batch_texts)
        for x in ("vec", "pos", "ids"):
            sizes[x] = os.path.getsize(p[x])
        _write_json(p["progress"], {"lo": lo, "hi": hi, "dim": dim, "rows_done": rows_done,
                                    "vec_bytes": sizes["vec"], "pos_bytes": sizes["pos"], "ids_bytes": sizes["ids"],
                                    "next_file": next_fi, "next_offset": next_off})
        batch_texts.clear()
        batch_pos.clear()
        batch_ids.clear()
        if log is not None:
            log(f"{shard_stem(k, n)}：{rows_done:,}/{hi - lo:,} 行，{time.time() - t0:.0f} 秒")

    for fi, off, line in it:
        if row < lo:
            row += 1
            continue
        if row >= hi:
            if k == n:
                raise CorpusError(f"语料多于登记的 {total} 段：停止并报告")
            if batch_texts:
                flush(fi, off)
            break
        if stop_file and os.path.exists(stop_file) and not batch_texts:
            status = "stopped"
            break
        pid, contents = parse_line(line, row)
        if row == lo:
            first_id = pid
        last_id = pid
        batch_texts.append(PASSAGE_PREFIX + contents)
        batch_pos.append(pack_pos(fi, off))
        batch_ids.append(pid)
        row += 1
        if len(batch_texts) >= chunk_rows:
            nxt = off + len(line)
            flush(fi, nxt)
    else:
        if batch_texts:
            flush(len(files), 0)
    if status == "stopped":
        return {"status": "stopped", "rows_done": rows_done, "lo": lo, "hi": hi}
    if rows_done != hi - lo:
        raise CorpusError(f"{shard_stem(k, n)} 只读到 {rows_done} 行，应为 {hi - lo}（语料少于登记的 {total} 段？）")
    with open(p["ids"], "rb") as f:
        ids_lines = f.read().split(b"\n")
    done = {"format": FORMAT, "name": shard_stem(k, n), "k": k, "n": n, "lo": lo, "hi": hi, "n_rows": hi - lo,
            "dim": dim, "model": model, "recipe": RECIPE, "corpus_files": corpus_table or [],
            "first_id": first_id if first_id is not None else ids_lines[0].decode("utf-8"),
            "last_id": ids_lines[-2].decode("utf-8") if len(ids_lines) >= 2 else last_id,
            "seconds_this_run": round(time.time() - t0, 1),
            "vec_sha256": sha256_file(p["vec"]), "pos_sha256": sha256_file(p["pos"]),
            "ids_sha256": sha256_file(p["ids"])}
    _write_json(p["done"], done)
    return dict(done, status="ok")


# ================================================================ torch 实现（只在执行环境运行）
class E5Encoder:
    """e5-base-v2：输入 = 前缀 + 文字，最长 512 个 token（截断）；最后一层隐状态按注意力掩码取均值，L2 归一化；
    fp16 前向，池化在 fp32 里做，结果转回 fp16。同一块里按 token 数排序成批，减少补齐（掩码使补齐不影响结果）。"""

    def __init__(self, model_dir: str, device: str = "cuda", batch_tokens: int = 131072, max_batch: int = 1024):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True,
                                               torch_dtype=torch.float16).to(device).eval()
        self.device = device
        self.dim = int(self.model.config.hidden_size)
        if self.dim != E5_DIM:
            raise DenseError(f"E5 模型的隐层维数 {self.dim} 不是 {E5_DIM}")
        self.batch_tokens = int(batch_tokens)
        self.max_batch = int(max_batch)
        self.pad_id = int(self.tok.pad_token_id or 0)

    def encode(self, texts: Sequence[str]):
        """texts 已带前缀。返回 (n, dim) 的 fp16 CPU 张量（已归一化）。"""
        torch = self.torch
        enc = self.tok(list(texts), max_length=MAX_TOKENS, truncation=True, padding=False)
        ids = enc["input_ids"]
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        out = torch.empty((len(ids), self.dim), dtype=torch.float16)
        i = 0
        with torch.inference_mode():
            while i < len(order):
                L = len(ids[order[i]])
                b = max(1, min(self.max_batch, self.batch_tokens // max(1, L), len(order) - i))
                idx = order[i:i + b]
                x = torch.full((b, L), self.pad_id, dtype=torch.long)
                m = torch.zeros((b, L), dtype=torch.long)
                for j, r in enumerate(idx):
                    x[j, : len(ids[r])] = torch.tensor(ids[r], dtype=torch.long)
                    m[j, : len(ids[r])] = 1
                x, m = x.to(self.device), m.to(self.device)
                h = self.model(input_ids=x, attention_mask=m).last_hidden_state.float()
                mf = m.unsqueeze(-1).float()
                e = (h * mf).sum(1) / mf.sum(1).clamp(min=1.0)
                e = torch.nn.functional.normalize(e, p=2, dim=-1)
                out[torch.tensor(idx, dtype=torch.long)] = e.to(torch.float16).cpu()
                i += b
        return out

    def encode_bytes(self, texts: Sequence[str]) -> bytes:
        return self.encode(texts).numpy().astype("<f2").tobytes()

    def encode_query(self, query: str) -> List[float]:
        """一条查询（不带前缀）→ fp16 归一化向量的 fp32 值（检索服务用）。"""
        return self.encode([QUERY_PREFIX + query]).float()[0].tolist()


class TorchIndex:
    """分片精确内积检索：每个建索引的片整片放在一张卡上（或留在 CPU，按文件映射读）。查询向量转 fp32；每块
    （chunk_rows 行）的 fp16 向量转 fp32 后与查询相乘，取前 k + TOPK_SLACK 个候选；各片的候选再按
    （内积降序, 行号升序）合并（merge_topk）。各卡的计算先全部发出、再取回，所以多卡并行。"""

    def __init__(self, shards: Sequence[dict], dim: int, devices: Sequence[str], chunk_rows: int = 1 << 18, log=None):
        import torch
        self.torch = torch
        self.dim = int(dim)
        self.chunk_rows = int(chunk_rows)
        self.parts = []
        for j, sh in enumerate(shards):
            dev = devices[j * len(devices) // len(shards)]
            t = torch.from_file(sh["path"], shared=False, size=int(sh["n_rows"]) * self.dim, dtype=torch.float16)
            t = t.view(int(sh["n_rows"]), self.dim)
            if dev != "cpu":
                t = t.to(dev)
            self.parts.append((int(sh["lo"]), t))
            if log is not None:
                log(f"载入 {os.path.basename(sh['path'])}（{sh['n_rows']:,} 行）到 {dev}")
        self.n_rows = sum(t.shape[0] for _, t in self.parts)

    def search_many(self, queries, k: int) -> List[List[Tuple[float, int]]]:
        """queries：(b, dim) 的张量或嵌套列表。返回每个查询的前 k：[(内积, 行号)]。"""
        torch = self.torch
        q = torch.as_tensor(queries, dtype=torch.float32)
        if q.dim() == 1:
            q = q.unsqueeze(0)
        b = q.shape[0]
        kk = int(k) + TOPK_SLACK
        pending = []
        for lo, mat in self.parts:
            qd = q.to(mat.device)
            vals, rows = [], []
            for s in range(0, mat.shape[0], self.chunk_rows):
                sc = mat[s:s + self.chunk_rows].float() @ qd.T              # (块行数, b)
                kc = min(kk, sc.shape[0])
                v, i = torch.topk(sc, kc, dim=0)
                vals.append(v)
                rows.append(i + (lo + s))
            V, R = torch.cat(vals, 0), torch.cat(rows, 0)
            kc = min(kk, V.shape[0])
            v2, j = torch.topk(V, kc, dim=0)
            pending.append((v2, torch.gather(R, 0, j)))
        cands: List[List[Tuple[float, int]]] = [[] for _ in range(b)]
        for v2, r2 in pending:
            vl, rl = v2.cpu().tolist(), r2.cpu().tolist()
            for a in range(len(vl)):
                for c in range(b):
                    cands[c].append((float(vl[a][c]), int(rl[a][c])))
        return [merge_topk(cs, k) for cs in cands]

    def row_vector(self, row: int) -> List[float]:
        for lo, mat in self.parts:
            if lo <= row < lo + mat.shape[0]:
                return mat[row - lo].float().cpu().tolist()
        raise DenseError(f"行号 {row} 超出索引范围")


def cpu_reference_topk(shards: Sequence[dict], dim: int, queries, k: int, block_rows: int = 1 << 20
                       ) -> List[List[Tuple[float, int]]]:
    """与 TorchIndex 独立的参考：逐片按文件映射读到 CPU，每块整块算 fp32 内积、对每个查询整体排序（不用 topk），
    取前 k + TOPK_SLACK 个候选再合并。只用于 verify 的抽查。"""
    import torch
    q = torch.as_tensor(queries, dtype=torch.float32)
    if q.dim() == 1:
        q = q.unsqueeze(0)
    b = q.shape[0]
    kk = int(k) + TOPK_SLACK
    cands: List[List[Tuple[float, int]]] = [[] for _ in range(b)]
    for sh in shards:
        n_rows = int(sh["n_rows"])
        mat = torch.from_file(sh["path"], shared=False, size=n_rows * int(dim), dtype=torch.float16).view(n_rows, dim)
        for s in range(0, n_rows, block_rows):
            sc = mat[s:s + block_rows].float() @ q.T
            order = torch.argsort(sc, dim=0, descending=True)[:kk]
            top = torch.gather(sc, 0, order)
            ol, tl = order.tolist(), top.tolist()
            for a in range(len(ol)):
                for c in range(b):
                    cands[c].append((float(tl[a][c]), int(sh["lo"]) + s + int(ol[a][c])))
    return [merge_topk(cs, k) for cs in cands]
