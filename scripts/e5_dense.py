#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指南第 12.3 节：wiki-18 的 E5（e5-base-v2）精确内积索引与检索服务。只推理，不训练；不用 FAISS 进程。

五个子命令（完整命令见指南第 12.3 节；配方写死在 n2probe/dense.py 的 RECIPE）：
  selftest （CPU，不要模型、不要语料）用随机小索引（含重复向量）把 torch 实现（TorchIndex、cpu_reference_topk、fp16
           文件读写）与纯 Python 的精确检索逐条对照，并核对建索引主循环的续跑。执行环境在建索引前先跑一次。
  build    （GPU，每卡 1 个进程）第 k/n 片：语料的连续行区间 [lo, hi)，输入 "passage: " + contents，最长 512 个 token，
           均值池化后 L2 归一化，fp16 存储。可续跑（--resume）、可用停止文件在块之间停下。完整运行要求 D0 已通过。
  merge    （CPU）核对各片齐全、连续、配方相同，写行号表（每行的段号，e5.ids.txt）、位置表（每行在语料里的位置，
           e5.pos.i64）与带 SHA-256 的元数据（e5.meta.json）。
  verify   （GPU）抽 1,000 行重新编码，与存储向量的余弦都要 ≥ 0.99，且按位置表读到的段号与行号表相同；抽 200 行用存储向量
           自查，第 1 名须是它自己或与它向量相同 / 正文相同的重复段；另抽 20 行做多卡分片检索与 CPU 单遍参考的前 100 对照。
  serve    接口与 scripts/bm25_shim.py 相同：POST /<index>/_search?size=k，请求体 {"query": {"multi_match": {"query": ...}}}，
           返回 hits.hits[]._id（语料的 id 字段，与 BM25 相同）、_score（内积）、_source.txt（正文）、_source.title（空）。
           另有 GET /<index>/_n2meta 返回元数据（D1、D2 运行前核对模型与配方）。向量放在各卡上（--devices），或留在 CPU。
环境变量：STEPRAG_E5_DIR（模型目录，目录名须含 e5-base-v2）、STEPRAG_E5_INDEX（向量目录）、STEPRAG_CORPUS_DIR（语料）。
退出码：0 正常（含遇到停止文件后停下）；1 运行中出错（build 写 *.failed.json）；2 参数或输入有误（标准输出为
{"status": "error", ...}）；3 核对不通过（selftest、verify；结果照写）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import struct
import sys
import time
import traceback
from typing import List, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from n2probe import corpus as cp, dense as dn  # noqa: E402

EXIT_OK, EXIT_RUNTIME, EXIT_INPUT, EXIT_CHECK = 0, 1, 2, 3
N_REENCODE, N_SELF, N_REF = 1000, 200, 20
MIN_COSINE = 0.99
VERIFY_NAME = "e5.verify.json"
SELF_TIE_TOL = 1e-3          # 自查：第 1 名的内积与自己的内积相差不超过此值时算“内积相同”（fp16 存储下的近重复段）
REF_K = 100
VERIFY_SEED = 20261216


class InputError(ValueError):
    pass


def log(msg: str) -> None:
    print(f"[e5_dense] {msg}", file=sys.stderr, flush=True)


def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=True, indent=1)


def env_or(arg: Optional[str], name: str, what: str) -> str:
    v = arg or os.environ.get(name, "").strip()
    if not v:
        raise InputError(f"缺少{what}：设 {name} 或用对应参数")
    return v


def parse_shard(s: str):
    try:
        k, n = (int(x) for x in str(s).split("/"))
    except ValueError:
        raise InputError(f"--shard 应写成 k/n，收到 {s!r}")
    if not 1 <= k <= n:
        raise InputError(f"--shard 应满足 1 ≤ k ≤ n，收到 {s!r}")
    return k, n


def d0_gate(path: str) -> Optional[str]:
    """建 E5 索引要求 D0 已通过：通过时返回 None，否则返回原因。"""
    try:
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
    except (OSError, ValueError) as e:
        return f"读不到 D0 的汇总 {os.path.basename(path)}：{e}"
    v = (s.get("verdict") or {}).get("D0")
    if v != "pass" or not s.get("full_run"):
        return f"D0 的判定为 {v!r}（full_run = {s.get('full_run')}）"
    return None


def read_meta(index_dir: str) -> dict:
    path = os.path.join(index_dir, dn.META_NAME)
    try:
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError) as e:
        raise InputError(f"读不到索引元数据 {dn.META_NAME}（先 merge）：{e}") from e
    if meta.get("format") != dn.FORMAT or meta.get("recipe") != dn.RECIPE:
        raise InputError("索引元数据的格式或配方与第 12.3 节登记的不同")
    return meta


def verify_status(index_dir: str) -> Optional[str]:
    """检索服务要求 verify 已通过：通过时返回 None，否则返回原因。"""
    try:
        with open(os.path.join(index_dir, VERIFY_NAME), encoding="utf-8") as f:
            v = json.load(f)
    except (OSError, ValueError) as e:
        return f"读不到 {VERIFY_NAME}（先运行 verify）：{e}"
    return None if v.get("pass") is True else f"{VERIFY_NAME} 的 pass 为 {v.get('pass')!r}"


def shard_specs(index_dir: str, meta: dict) -> List[dict]:
    return [{"path": os.path.join(index_dir, s["vec"]), "lo": s["lo"], "n_rows": s["hi"] - s["lo"]}
            for s in meta["shards"]]


def check_corpus_files(files: Sequence[str], meta: dict) -> None:
    if cp.file_table(files) != meta.get("corpus_files"):
        raise InputError("语料文件（文件名或字节数）与建索引时记录的不同：语料被换过？停止并报告")


class PosTable:
    """位置表（每行一个 int64）。"""

    def __init__(self, path: str):
        from array import array
        self.a = array("q")
        with open(path, "rb") as f:
            self.a.frombytes(f.read())
        if sys.byteorder != "little":
            self.a.byteswap()

    def __len__(self) -> int:
        return len(self.a)

    def __getitem__(self, i: int) -> int:
        return self.a[i]


class CorpusReader:
    """按行号读语料的一行（段号, 正文）：位置表给出（文件下标, 字节偏移），用 os.pread 读。"""

    def __init__(self, files: Sequence[str], pos: PosTable):
        self.fds = [os.open(p, os.O_RDONLY) for p in files]
        self.pos = pos

    def read(self, row: int):
        fi, off = cp.unpack_pos(self.pos[row])
        return cp.parse_line(cp.read_line_at(self.fds[fi], off), row)


def read_ids_at(path: str, rows: Sequence[int]) -> dict:
    """行号表（每行一个段号）里指定行的段号：顺序读一遍，只留需要的行。"""
    want, out = set(int(r) for r in rows), {}
    with open(path, "rb") as f:
        for i, line in enumerate(f):
            if i in want:
                out[i] = line.rstrip(b"\n").decode("utf-8")
    return out


# ================================================================ selftest（CPU）
def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def stage_selftest(args) -> int:
    import tempfile
    rng = random.Random(7)
    dim, n = 16, 3000
    base = [dn.l2_normalize([rng.gauss(0, 1) for _ in range(dim)]) for _ in range(n)]
    for a, b in ((10, 2500), (11, 2501), (1200, 1201)):          # 重复向量（并列）
        base[b] = list(base[a])
    vecs = dn.unpack_f16(dn.pack_f16(base), dim)                 # 先过一遍 fp16，两边用同样的值
    queries = [dn.l2_normalize([rng.gauss(0, 1) for _ in range(dim)]) for _ in range(6)] + [vecs[10], vecs[1200]]
    report = {"status": "ok", "stage": "selftest", "cases": []}
    ok = True
    with tempfile.TemporaryDirectory() as d:
        cuts = [0, 700, 1900, n]
        shards = []
        for j in range(3):
            path = os.path.join(d, f"v{j}.vec")
            with open(path, "wb") as f:
                f.write(dn.pack_f16(vecs[cuts[j]:cuts[j + 1]]))
            shards.append({"path": path, "lo": cuts[j], "n_rows": cuts[j + 1] - cuts[j]})
        for chunk in (64, 1000, 1 << 18):
            idx = dn.TorchIndex(shards, dim, ["cpu"], chunk_rows=chunk)
            for k in (1, 3, 100):
                got = idx.search_many(queries, k)
                ref_cpu = dn.cpu_reference_topk(shards, dim, queries, k, block_rows=500)
                for qi, q in enumerate(queries):
                    ref = dn.brute_force(vecs, q, k)
                    c1, c2 = dn.compare_topk(got[qi], ref, 1e-5), dn.compare_topk(ref_cpu[qi], ref, 1e-5)
                    same_rows = [r for _, r in got[qi]] == [r for _, r in ref]
                    case = {"chunk": chunk, "k": k, "query": qi, "torch_vs_python": c1["same"],
                            "cpu_ref_vs_python": c2["same"], "identical_rows": same_rows}
                    report["cases"].append(case)
                    ok = ok and c1["same"] and c2["same"]
        # 建索引主循环：中途停下后续跑，结果与一次跑完逐字节相同
        cdir = os.path.join(d, "corpus")
        os.makedirs(cdir)
        lines = [json.dumps({"id": str(1000 + i), "contents": f'"T{i % 7}"\nbody {i}'}) for i in range(53)]
        with open(os.path.join(cdir, "a.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines[:30]) + "\n\n")
        with open(os.path.join(cdir, "b.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines[30:]) + "\n")
        files = cp.corpus_files(cdir)

        def enc(texts):
            out = []
            for t in texts:
                h = hashlib.sha256(t.encode("utf-8")).digest()
                out.append(dn.l2_normalize([float(h[i]) + 1.0 for i in range(4)]))
            return dn.pack_f16(out)
        one, two = os.path.join(d, "one"), os.path.join(d, "two")
        for k in (1, 2):
            dn.build_shard(files, one, k, 2, enc, 4, model="selftest", total=53, chunk_rows=5)
        stop = os.path.join(d, "STOP")
        calls = {"n": 0}

        def enc_stop(texts):
            calls["n"] += 1
            if calls["n"] == 2:
                open(stop, "w").close()
            return enc(texts)
        r = dn.build_shard(files, two, 2, 2, enc_stop, 4, model="selftest", total=53, chunk_rows=5, stop_file=stop)
        os.remove(stop)
        r2 = dn.build_shard(files, two, 2, 2, enc, 4, model="selftest", total=53, chunk_rows=5, resume=True)
        same = all(_read_bytes(os.path.join(one, f"e5.s2of2.{x}")) == _read_bytes(os.path.join(two, f"e5.s2of2.{x}"))
                   for x in ("vec", "pos", "ids"))
        report["build_resume"] = {"stopped": r["status"] == "stopped", "resumed": r2["status"] == "ok",
                                  "identical": same}
        ok = ok and report["build_resume"]["stopped"] and same
    report["n_cases"] = len(report["cases"])
    report["n_failed"] = sum(1 for c in report["cases"] if not (c["torch_vs_python"] and c["cpu_ref_vs_python"]))
    report["n_cases_identical_rows"] = sum(1 for c in report["cases"] if c["identical_rows"])
    report["pass"] = bool(ok)
    print(dump(report))
    return EXIT_OK if ok else EXIT_CHECK


# ================================================================ build（GPU）
def stage_build(args) -> int:
    k, n = parse_shard(args.shard)
    gate = d0_gate(args.d0_summary)
    if gate and not args.dry_run:
        raise InputError(f"{gate}：建 E5 索引要求 D0 已通过（第 12.6 节）")
    model_dir = env_or(args.model_dir, dn.ENV_E5_DIR, " E5 模型目录")
    index_dir = env_or(args.index_dir, dn.ENV_E5_INDEX, " E5 向量目录")
    corpus = env_or(args.corpus, cp.ENV_CORPUS_DIR, "语料目录")
    try:
        name = dn.check_model_dir(model_dir)
        files = cp.corpus_files(corpus)
    except (dn.DenseError, cp.CorpusError) as e:
        raise InputError(str(e)) from e
    total = args.total_rows or cp.CORPUS_LINES
    lo, hi = dn.row_range(k, n, total)
    p = dn.shard_paths(index_dir, k, n)
    info = {"stage": "build", "shard": f"{k}/{n}", "lo": lo, "hi": hi, "n_rows": hi - lo, "model": name,
            "n_corpus_files": len(files), "recipe": dn.RECIPE, "out": os.path.basename(p["vec"]),
            "resume": bool(args.resume), "gate_d0": gate or "pass"}
    if os.path.exists(p["done"]):
        raise InputError(f"{os.path.basename(p['done'])} 已存在：该片已完成")
    if args.dry_run:
        print(dump(dict(status="dry_run", **info)))
        return EXIT_OK
    t0 = time.time()
    try:
        enc = dn.E5Encoder(model_dir, device=args.device, batch_tokens=args.batch_tokens, max_batch=args.max_batch)
        res = dn.build_shard(files, index_dir, k, n, enc.encode_bytes, enc.dim, model=name, total=total,
                             chunk_rows=args.chunk_rows, resume=args.resume, stop_file=args.stop_file, log=log,
                             corpus_table=cp.file_table(files))
    except (dn.DenseError, cp.CorpusError) as e:
        raise InputError(str(e)) from e
    except Exception as e:  # noqa: BLE001 - 运行中出错：写 failed.json 后停下
        os.makedirs(index_dir, exist_ok=True)
        with open(p["failed"], "w", encoding="utf-8") as f:
            f.write(dump({"shard": f"{k}/{n}", "error": repr(e), "traceback": traceback.format_exc()}))
        log(f"build {k}/{n} 出错，已停止：{e!r}")
        return EXIT_RUNTIME
    print(dump(dict(info, status=res["status"], rows_done=res.get("rows_done", res.get("n_rows")),
                    elapsed_s=round(time.time() - t0, 1))))
    return EXIT_OK


# ================================================================ merge（CPU）
def stage_merge(args) -> int:
    index_dir = env_or(args.index_dir, dn.ENV_E5_INDEX, " E5 向量目录")
    n = int(args.shards)
    total = args.total_rows or cp.CORPUS_LINES
    mpath = os.path.join(index_dir, dn.META_NAME)
    if os.path.exists(mpath):
        raise InputError(f"{dn.META_NAME} 已存在：不覆盖")
    dones = []
    for k in range(1, n + 1):
        p = dn.shard_paths(index_dir, k, n)
        try:
            with open(p["done"], encoding="utf-8") as f:
                dones.append(json.load(f))
        except (OSError, ValueError) as e:
            raise InputError(f"第 {k}/{n} 片没有完成记录（{os.path.basename(p['done'])}）：{e}") from e
    prob = []
    if dones[0]["lo"] != 0 or dones[-1]["hi"] != total:
        prob.append("首片不从 0 开始或末片不到总行数")
    for a, b in zip(dones, dones[1:]):
        if a["hi"] != b["lo"]:
            prob.append(f"{a['name']} 与 {b['name']} 不连续")
    for d in dones:
        for key in ("dim", "model", "recipe", "corpus_files"):
            if d.get(key) != dones[0].get(key):
                prob.append(f"{d['name']} 的 {key} 与第 1 片不同")
        if d.get("recipe") != dn.RECIPE:
            prob.append(f"{d['name']} 的配方与登记的不同")
        p = dn.shard_paths(index_dir, d["k"], d["n"])
        if os.path.getsize(p["vec"]) != d["n_rows"] * d["dim"] * 2 or os.path.getsize(p["pos"]) != d["n_rows"] * 8:
            prob.append(f"{d['name']} 的文件长度与行数不符")
    if prob:
        raise InputError("；".join(prob))
    if args.dry_run:
        print(dump({"status": "dry_run", "stage": "merge", "n_shards": n, "n_rows": total}))
        return EXIT_OK
    pos_path, ids_path = os.path.join(index_dir, dn.POS_NAME), os.path.join(index_dir, dn.IDS_NAME)
    n_ids = 0
    with open(pos_path, "wb") as fp, open(ids_path, "wb") as fi:
        for d in dones:
            p = dn.shard_paths(index_dir, d["k"], d["n"])
            with open(p["pos"], "rb") as f:
                fp.write(f.read())
            with open(p["ids"], "rb") as f:
                b = f.read()
                n_ids += b.count(b"\n")
                fi.write(b)
    if n_ids != total or os.path.getsize(pos_path) != total * 8:
        raise InputError(f"合并后行号表 {n_ids} 行、位置表 {os.path.getsize(pos_path) // 8} 行，应为 {total}")
    meta = {"format": dn.FORMAT, "recipe": dn.RECIPE, "model": dones[0]["model"], "dim": dones[0]["dim"],
            "n_rows": total, "corpus_files": dones[0]["corpus_files"],
            "shards": [{"name": d["name"], "lo": d["lo"], "hi": d["hi"], "vec": d["name"] + ".vec",
                        "vec_sha256": d["vec_sha256"]} for d in dones],
            "pos": dn.POS_NAME, "pos_sha256": dn.sha256_file(pos_path), "ids": dn.IDS_NAME,
            "ids_sha256": dn.sha256_file(ids_path)}
    with open(mpath, "w", encoding="utf-8") as f:
        f.write(dump(meta))
    out = dict(meta, status="ok", stage="merge", meta_sha256=dn.sha256_file(mpath))
    print(dump(out))
    return EXIT_OK


# ================================================================ verify（GPU）
def _stored_vector(index_dir: str, meta: dict, row: int) -> List[float]:
    for s in meta["shards"]:
        if s["lo"] <= row < s["hi"]:
            with open(os.path.join(index_dir, s["vec"]), "rb") as f:
                f.seek((row - s["lo"]) * meta["dim"] * 2)
                return list(struct.unpack(f"<{meta['dim']}e", f.read(meta["dim"] * 2)))
    raise InputError(f"行号 {row} 超出索引范围")


def stage_verify(args) -> int:
    index_dir = env_or(args.index_dir, dn.ENV_E5_INDEX, " E5 向量目录")
    model_dir = env_or(args.model_dir, dn.ENV_E5_DIR, " E5 模型目录")
    corpus = env_or(args.corpus, cp.ENV_CORPUS_DIR, "语料目录")
    meta = read_meta(index_dir)
    try:
        name = dn.check_model_dir(model_dir)
        files = cp.corpus_files(corpus)
    except (dn.DenseError, cp.CorpusError) as e:
        raise InputError(str(e)) from e
    if name != meta["model"]:
        raise InputError(f"模型目录名 {name} 与建索引时的 {meta['model']} 不同")
    check_corpus_files(files, meta)
    out_path = os.path.join(index_dir, VERIFY_NAME)
    if os.path.exists(out_path) and not args.dry_run:
        raise InputError(f"{VERIFY_NAME} 已存在：不覆盖")
    if args.dry_run:
        print(dump({"status": "dry_run", "stage": "verify", "model": name, "n_rows": meta["n_rows"]}))
        return EXIT_OK
    t0 = time.time()
    N = int(meta["n_rows"])
    rng = random.Random(VERIFY_SEED)
    rows_enc = sorted(rng.sample(range(N), min(N_REENCODE, N)))
    rows_self = sorted(rng.sample(range(N), min(N_SELF, N)))
    rows_ref = sorted(rng.sample(range(N), min(N_REF, N)))
    pos = PosTable(os.path.join(index_dir, meta["pos"]))
    ids = read_ids_at(os.path.join(index_dir, meta["ids"]), rows_enc)
    reader = CorpusReader(files, pos)
    enc = dn.E5Encoder(model_dir, device=args.device)
    # 1) 重编码与行号对齐
    texts, id_bad = [], []
    for r in rows_enc:
        pid, contents = reader.read(r)
        if pid != ids.get(r):
            id_bad.append(r)
        texts.append(dn.PASSAGE_PREFIX + contents)
    fresh = enc.encode(texts).float().tolist()
    cos = []
    for r, v in zip(rows_enc, fresh):
        s = _stored_vector(index_dir, meta, r)
        cos.append(sum(a * b for a, b in zip(s, v)) / max(1e-12, (sum(a * a for a in s) ** 0.5)
                                                          * (sum(b * b for b in v) ** 0.5)))
    part1 = {"n": len(rows_enc), "n_id_mismatch": len(id_bad), "first_id_mismatch_rows": id_bad[:5],
             "min_cosine": min(cos) if cos else None, "n_below": sum(1 for c in cos if c < MIN_COSINE)}
    part1["pass"] = part1["n_id_mismatch"] == 0 and part1["n_below"] == 0
    # 2) 自查
    devices = [d for d in args.devices.split(",") if d]
    index = dn.TorchIndex(shard_specs(index_dir, meta), meta["dim"], devices, log=log)
    qv = [index.row_vector(r) for r in rows_self]
    res = index.search_many(qv, 10)
    fails, reasons = [], {"self": 0, "duplicate_vector": 0, "duplicate_text": 0, "near_tie": 0}
    for r, q, hits in zip(rows_self, qv, res):
        top_score, top = hits[0]
        self_score = sum(a * a for a in q)
        if top == r:
            reasons["self"] += 1
        elif index.row_vector(top) == q:
            reasons["duplicate_vector"] += 1
        elif reader.read(top)[1] == reader.read(r)[1]:
            reasons["duplicate_text"] += 1
        elif abs(top_score - self_score) <= SELF_TIE_TOL:
            reasons["near_tie"] += 1
        else:
            fails.append({"row": r, "top1": top, "top1_score": top_score, "self_score": self_score,
                          "rank_of_self": next((i + 1 for i, (_, x) in enumerate(hits) if x == r), None)})
    part2 = {"n": len(rows_self), **reasons, "n_fail": len(fails), "fails": fails[:5], "pass": not fails}
    # 3) 多卡分片检索与 CPU 单遍参考的前 100 对照
    qr = [index.row_vector(r) for r in rows_ref]
    got = index.search_many(qr, REF_K)
    ref = dn.cpu_reference_topk(shard_specs(index_dir, meta), meta["dim"], qr, REF_K)
    cmp = [dn.compare_topk(a, b, 1e-4) for a, b in zip(got, ref)]
    part3 = {"n": len(rows_ref), "k": REF_K, "n_same": sum(1 for c in cmp if c["same"]),
             "n_identical_rows": sum(1 for a, b in zip(got, ref) if [x for _, x in a] == [x for _, x in b]),
             "max_score_diff": max((c["max_score_diff"] or 0.0) for c in cmp) if cmp else None}
    part3["pass"] = part3["n_same"] == part3["n"]
    ok = part1["pass"] and part2["pass"] and part3["pass"]
    report = {"status": "ok", "stage": "verify", "guide": "12.3", "model": name, "n_rows": N,
              "reencode": part1, "self_retrieval": part2, "sharded_vs_cpu_reference": part3, "pass": ok,
              "thresholds": {"min_cosine": MIN_COSINE, "self_tie_tol": SELF_TIE_TOL, "ref_tol": 1e-4},
              "elapsed_s": round(time.time() - t0, 1)}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(dump(report))
    print(dump(report))
    return EXIT_OK if ok else EXIT_CHECK


# ================================================================ serve
class DenseBackend:
    def __init__(self, encoder, index, reader):
        self.encoder, self.index, self.reader = encoder, index, reader

    def search(self, query: str, k: int):
        if not query.strip() or k <= 0:
            return []
        hits = self.index.search_many([self.encoder.encode_query(query)], k)[0]
        out = []
        for score, row in hits:
            pid, text = self.reader.read(row)
            out.append((pid, score, text))
        return out


def route(method: str, path: str, body: bytes, backend, meta_body: bytes):
    """一个请求 → (状态码, 响应体)。与套接字无关（单测直接调用）。"""
    if method == "GET":
        parts = [p for p in path.split("?")[0].split("/") if p]
        if len(parts) == 2 and "/" + parts[1] == dn.META_PATH_SUFFIX:
            return 200, meta_body
        return 404, b'{"error": "not found"}'
    if method != "POST":
        return 405, b'{"error": "method not allowed"}'
    try:
        _, q, k = dn.parse_search(path, body)
    except dn.DenseError as e:
        return 400, json.dumps({"error": str(e)}, ensure_ascii=True).encode("utf-8")
    try:
        hits = backend.search(q, k)
    except Exception as e:  # noqa: BLE001 - 报给客户端（HttpBM25Retriever 会重试后报错停下）
        return 500, json.dumps({"error": repr(e)}, ensure_ascii=True).encode("utf-8")
    return 200, json.dumps(dn.es_response(hits), ensure_ascii=False).encode("utf-8")


def make_server(backend, meta: dict, port: int, host: str = "localhost"):
    """单线程 HTTP 服务（标准库）：请求依次处理，GPU 上不会并发。只绑本机。"""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    meta_body = json.dumps(meta, ensure_ascii=True).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, method: str):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) if method == "POST" else b""
            code, out = route(method, self.path, body, backend, meta_body)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):  # noqa: N802
            self._reply("GET")

        def do_POST(self):  # noqa: N802
            self._reply("POST")

        def log_message(self, fmt, *a):  # 不逐条打印请求
            return

    class Server(HTTPServer):
        request_queue_size = 64          # D2 的 8 个读取进程可能同时连

    return Server((host, int(port)), Handler)


def stage_serve(args) -> int:
    index_dir = env_or(args.index_dir, dn.ENV_E5_INDEX, " E5 向量目录")
    model_dir = env_or(args.model_dir, dn.ENV_E5_DIR, " E5 模型目录")
    corpus = env_or(args.corpus, cp.ENV_CORPUS_DIR, "语料目录")
    meta = read_meta(index_dir)
    try:
        name = dn.check_model_dir(model_dir)
        files = cp.corpus_files(corpus)
    except (dn.DenseError, cp.CorpusError) as e:
        raise InputError(str(e)) from e
    if name != meta["model"]:
        raise InputError(f"模型目录名 {name} 与建索引时的 {meta['model']} 不同")
    check_corpus_files(files, meta)
    devices = [d for d in args.devices.split(",") if d]
    why = verify_status(index_dir)
    if why and not args.dry_run:
        raise InputError(f"{why}：verify 三项都通过才能启动检索服务（第 12.3 节）")
    if args.dry_run:
        print(dump({"status": "dry_run", "stage": "serve", "model": name, "n_rows": meta["n_rows"], "devices": devices,
                    "verify": why or "pass"}))
        return EXIT_OK
    pos = PosTable(os.path.join(index_dir, meta["pos"]))
    if len(pos) != meta["n_rows"]:
        raise InputError("位置表的行数与元数据不符")
    index = dn.TorchIndex(shard_specs(index_dir, meta), meta["dim"], devices, chunk_rows=args.chunk_rows, log=log)
    enc = dn.E5Encoder(model_dir, device=args.query_device)
    backend = DenseBackend(enc, index, CorpusReader(files, pos))
    srv = make_server(backend, {"format": dn.FORMAT, "model": meta["model"], "recipe": meta["recipe"],
                                "n_rows": meta["n_rows"], "dim": meta["dim"], "ids_sha256": meta["ids_sha256"],
                                "verified": True, "devices": devices}, args.port)
    log(f"E5 检索服务就绪：端口 {args.port}，{meta['n_rows']:,} 行，设备 {devices}")
    srv.serve_forever()
    return EXIT_OK


# ================================================================ 命令行
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="指南第 12.3 节：E5 精确内积索引与检索服务")
    sub = ap.add_subparsers(dest="stage", required=True)

    def paths(p, corpus=True, model=True):
        p.add_argument("--index-dir", default=None, help=f"向量目录；默认 ${dn.ENV_E5_INDEX}")
        if model:
            p.add_argument("--model-dir", default=None, help=f"E5 模型目录；默认 ${dn.ENV_E5_DIR}")
        if corpus:
            p.add_argument("--corpus", default=None, help=f"语料目录；默认 ${cp.ENV_CORPUS_DIR}")
        p.add_argument("--total-rows", type=int, default=None, help=argparse.SUPPRESS)   # 只供单测
        p.add_argument("--dry-run", action="store_true", help="只检查输入并打印摘要")

    sub.add_parser("selftest", help="CPU 自检：torch 实现与纯 Python 精确检索逐条对照")
    p = sub.add_parser("build", help="第 k/n 片的向量（GPU）")
    paths(p)
    p.add_argument("--shard", required=True, help="k/n：语料的第 k 个连续行区间（共 n 片）")
    p.add_argument("--device", default="cuda")
    p.add_argument("--chunk-rows", type=int, default=16384, help="每块的行数（每块写完更新一次进度）")
    p.add_argument("--batch-tokens", type=int, default=131072, help="每批至多的 token 数（补齐后）")
    p.add_argument("--max-batch", type=int, default=1024)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-file", default="")
    p.add_argument("--d0-summary", default=os.path.join("runs", "n2", "d0.summary.json"),
                   help="D0 的汇总（建索引要求 D0 已通过；默认 runs/n2/d0.summary.json）")
    p = sub.add_parser("merge", help="合并各片：行号表、位置表与元数据（CPU）")
    paths(p, corpus=False, model=False)
    p.add_argument("--shards", type=int, required=True, help="建索引时的片数 n")
    p = sub.add_parser("verify", help="重编码比对、自查与分片对照（GPU）")
    paths(p)
    p.add_argument("--device", default="cuda:0", help="重编码用的设备")
    p.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3", help="放向量的设备（逗号分隔；cpu 表示留在 CPU）")
    p = sub.add_parser("serve", help="检索服务（与 bm25_shim.py 同一接口）")
    paths(p)
    p.add_argument("--port", type=int, default=9201)
    p.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3", help="放向量的设备（逗号分隔；cpu 表示留在 CPU）")
    p.add_argument("--query-device", default="cuda:0", help="查询编码用的设备")
    p.add_argument("--chunk-rows", type=int, default=1 << 18)
    return ap


STAGES = {"selftest": stage_selftest, "build": stage_build, "merge": stage_merge, "verify": stage_verify,
          "serve": stage_serve}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return STAGES[args.stage](args)
    except InputError as e:
        print(json.dumps({"status": "error", "stage": args.stage, "error": str(e)}, ensure_ascii=True))
        log(f"输入有误：{e}")
        return EXIT_INPUT


if __name__ == "__main__":
    sys.exit(main())
