#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V0：池子覆盖模拟（零 GPU，只读检索）。

对每个骨干现成的 Single 草稿，按 S2 构造池子 C = P0 ∪ 草稿查询前 K（K = 5、10、20、30），
在实体答案题上统计池子覆盖（金标答案规范化后是池中某段正文的子串）与平均段落数，
与两遍流程基线（P0 ∪ 草稿查询前 5，至多 8 段）的上下文覆盖比较，并按写死的规则决定 K：

    K 取 {10, 20, 30} 中满足下列条件的最小值：规则指定的每个骨干（预注册为 Llama-3.1-8B-Instruct 与
    Qwen3-8B）在全部题集合并后，池子覆盖都比基线上下文覆盖高至少 8.0 个百分点，且池子平均段落数 ≤ 30。
    三个值都做不到：停止（不进入后续实验）。

约束：只用 Python 标准库、单文件（可经标准输入传入执行）；只向检索服务发送只读的 _search 请求，
不走任何代理；不写任何文件，结果写到标准输出（JSON Lines，最后一行是汇总），进度写到标准错误。

输入由清单（manifest，JSON）给出，格式见 EXPERIMENT_GUIDE.md 的 V0 一节。
用法：
    python scripts/v0_coverage.py --manifest manifest.json > v0_out.jsonl
    python - --manifest-json "$(cat manifest.json)" < scripts/v0_coverage.py > v0_out.jsonl
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
import re
import string
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# ---------------------------------------------------------------- 冻结常量（与 steprag/config.py 一致）
ANSWER_MARKER = "the answer is"
P0_TOP_K = 3
K_CHOICES = (10, 20, 30)
SIM_KS = (5, 10, 20, 30)
SHALLOW_K = 5
BASELINE_MAX_PASSAGES = 8
QUESTION_TOP = 20          # 问题检索深度（P0 取其前 3；另作参考变体）
DRAFT_TOP = 30             # 草稿检索深度
SEED_POOL_TOP = 10         # 参考变体：多份草稿并池，每份取前 10
QPOOL_DRAFT_TOP = 10       # 参考变体：P0 ∪ 问题前 20 ∪ 草稿前 10
V0_MIN_GAIN_PP = 8.0
V0_MAX_MEAN_POOL = 30.0

DEFAULT_FIELDS = {"question_id": "id", "question": "question", "answers": "golden_answers",
                  "record_id": "id", "draft": "draft", "context": "context"}

# ---------------------------------------------------------------- 冻结文本规则（与 steprag/text.py 逐字一致）
_PUNCT = frozenset(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_TRAILING_CONNECTIVE = re.compile(r"\b(So|Thus|Therefore),?\s*$")
AUX_VERBS = ("is", "are", "was", "were", "do", "does", "did", "can", "could", "would", "should", "has", "have",
             "had", "will", "might", "may", "must", "shall")
_WH = re.compile(r"\b(what|which|who|whom|whose|when|where|why|how)\b", re.I)


def normalize_answer(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def draft_query(draft):
    body = draft[: draft.find(ANSWER_MARKER)] if ANSWER_MARKER in draft else draft
    body = _TRAILING_CONNECTIVE.sub("", body.strip())
    sents = [s for s in _SENT_SPLIT.split(body.strip()) if s]
    return " ".join([s.strip() for s in sents if len(s.strip()) >= 12][:4])


def routes_to_closed_book(question):
    words = question.strip().split()
    first_aux = bool(words) and words[0].lower().strip("\"'(") in AUX_VERBS
    return first_aux or not _WH.search(question)


def entity_answer(answer, question):
    a = normalize_answer(answer)
    if a in ("yes", "no", ""):
        return None
    if a in normalize_answer(question):
        return None
    return a


def text_hash(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12] if text else ""


# ---------------------------------------------------------------- 池子（按 id 去重后按正文去重）
def merge_pool(first, *hit_lists):
    """元素为 (pid, hash, flag)。first 在前，再按顺序、按名次接上各命中列表；id 已在池中的跳过；
    最后按正文（哈希）去重，空正文丢弃。"""
    pool, have = [], set()
    for h in list(first) + [h for hits in hit_lists for h in hits]:
        if h[0] in have:
            continue
        have.add(h[0])
        pool.append(h)
    seen, out = set(), []
    for h in pool:
        if h[1] and h[1] not in seen:
            seen.add(h[1])
            out.append(h)
    return out


def covered(pool):
    return int(any(h[2] == 1 for h in pool))


# ---------------------------------------------------------------- 规则判定
def decide_k(summary_by_backbone, rule_backbones, min_gain=V0_MIN_GAIN_PP, max_pool=V0_MAX_MEAN_POOL):
    """summary_by_backbone[b] = {"gain_pp": {K: float}, "mean_pool": {K: float}}（K 为字符串或整数均可）。
    返回 {"K": int 或 None, "stop": bool, "checks": {...}}。"""
    checks = {}
    if not rule_backbones:
        return {"K": None, "stop": True, "reason": "清单没有给出规则骨干", "checks": checks}
    for k in K_CHOICES:
        row = {}
        for b in rule_backbones:
            s = summary_by_backbone.get(b)
            if s is None:
                row[b] = {"ok": False, "why": "缺少该骨干的数据"}
                continue
            g = s["gain_pp"].get(str(k), s["gain_pp"].get(k))
            m = s["mean_pool"].get(str(k), s["mean_pool"].get(k))
            ok = g is not None and m is not None and g >= min_gain and m <= max_pool
            row[b] = {"ok": bool(ok), "gain_pp": g, "mean_pool": m}
        checks[str(k)] = row
        if all(v["ok"] for v in row.values()):
            return {"K": k, "stop": False, "reason": f"K = {k} 是满足规则的最小值", "checks": checks}
    return {"K": None, "stop": True, "reason": "K = 10、20、30 都不满足规则：停止", "checks": checks}


# ---------------------------------------------------------------- 读输入
def read_jsonl(path):
    """读 JSON Lines；文件若是一个 JSON 数组（原始数据集常见的格式）也可以。"""
    with open(path, encoding="utf-8") as f:
        head = f.read(1)
        while head and head.isspace():
            head = f.read(1)
        f.seek(0)
        if head == "[":
            return list(json.load(f))
        out = []
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def read_qids(path):
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    try:
        obj = json.loads(raw)
    except ValueError:
        return [x.strip() for x in raw.splitlines() if x.strip()]
    if isinstance(obj, list):
        return [str(x) for x in obj]
    if isinstance(obj, dict):
        for key in ("qids", "qid_list", "ids", "train", "val", "test"):
            if isinstance(obj.get(key), list):
                return [str(x) for x in obj[key]]
        lists = [v for v in obj.values() if isinstance(v, list)]
        if len(lists) == 1:
            return [str(x) for x in lists[0]]
    raise ValueError(f"题号文件格式不对：{path}")


def primary_answer(value):
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else ""
    return "" if value is None else str(value)


def load_manifest(args):
    if args.manifest:
        with open(args.manifest, encoding="utf-8") as f:
            return json.load(f)
    raw = args.manifest_json
    if raw.startswith("b64:"):
        raw = base64.b64decode(raw[4:]).decode("utf-8")
    return json.loads(raw)


# ---------------------------------------------------------------- 检索
class Searcher:
    def __init__(self, index_url, text_field, title_field, timeout=120.0, retries=2):
        self.url = index_url.rstrip("/") + "/_search?"
        self.text_field, self.title_field = text_field, title_field
        self.timeout, self.retries = timeout, retries
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def search(self, query, k):
        body = {"query": {"multi_match": {"query": query, "type": "best_fields",
                                          "fields": [self.text_field, self.title_field], "tie_breaker": 0.5}}}
        url = self.url + urllib.parse.urlencode({"search_type": "dfs_query_then_fetch", "size": int(k)})
        data = json.dumps(body).encode("utf-8")
        err = None
        for _ in range(self.retries + 1):
            try:
                req = urllib.request.Request(url, data=data, method="POST",
                                             headers={"Content-Type": "application/json"})
                with self.opener.open(req, timeout=self.timeout) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                return [(str(h.get("_id")), str(h["_source"].get(self.text_field, "")))
                        for h in res["hits"]["hits"][: int(k)]]
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(1.0)
        raise RuntimeError(repr(err)[:300])


# ---------------------------------------------------------------- 主流程
def run(manifest, index_url, threads, text_field, title_field, search_fn=None, log=None):
    """返回 (逐题记录列表, 汇总)。``search_fn(query, k) -> [(pid, text)]`` 供测试注入。"""
    t_start = time.time()
    log = log or sys.stderr
    fields = dict(DEFAULT_FIELDS)
    fields.update(manifest.get("fields") or {})
    rule_backbones = list(manifest.get("rule_backbones") or [])
    if search_fn is None:
        search_fn = Searcher(index_url, text_field, title_field).search

    # ---- 题目与草稿
    items = []          # (ds_name, qid, question, ans_norm or None, routed)
    drafts = {}         # (ds_name, backbone) -> [ {qid: draft_text} per seed ]
    baselines = {}      # (ds_name, backbone) -> {qid: [texts]}
    backbones = []
    for ds in manifest["datasets"]:
        name = ds["name"]
        qrows = {str(r[fields["question_id"]]): r for r in read_jsonl(ds["questions"])}
        order = read_qids(ds["qids"]) if ds.get("qids") else list(qrows)
        for qid in order:
            if qid not in qrows:
                raise ValueError(f"题号 {qid} 不在题集文件 {ds['questions']} 里")
            r = qrows[qid]
            q = str(r[fields["question"]])
            items.append((name, qid, q, entity_answer(primary_answer(r.get(fields["answers"])), q),
                          routes_to_closed_book(q)))
        for b, spec in (ds.get("backbones") or {}).items():
            if b not in backbones:
                backbones.append(b)
            seeds = []
            for path in spec.get("drafts") or []:
                recs = {str(x[fields["record_id"]]): str(x.get(fields["draft"]) or "") for x in read_jsonl(path)}
                seeds.append(recs)
            drafts[(name, b)] = seeds
            if spec.get("baseline"):
                baselines[(name, b)] = {str(x[fields["record_id"]]): list(x.get(fields["context"]) or [])
                                        for x in read_jsonl(spec["baseline"])}

    # ---- 检索任务
    jobs = []           # (key, query, k, ans_norm)
    for name, qid, q, a, routed in items:
        jobs.append((("q", name, qid), q, QUESTION_TOP, a))
        for (dn, b), seeds in drafts.items():
            if dn != name:
                continue
            for si, recs in enumerate(seeds):
                dq = draft_query(recs.get(qid, ""))
                if dq:
                    jobs.append((("d", name, qid, b, si), dq, DRAFT_TOP, a))
    print(f"[v0] 题目 {len(items)}，检索 {len(jobs)} 条，线程 {threads}", file=log, flush=True)

    hits, errors = {}, []

    def work(job):
        key, query, k, a = job
        try:
            res = search_fn(query, k)
        except Exception as e:  # noqa: BLE001
            return key, None, repr(e)[:300]
        out = []
        for pid, text in res:
            flag = (1 if a in normalize_answer(text) else 0) if a else -1
            out.append((pid, text_hash(text), flag))
        return key, out, None

    with ThreadPoolExecutor(max(1, int(threads))) as ex:
        for i, (key, out, err) in enumerate(ex.map(work, jobs)):
            if err is not None:
                errors.append({"key": list(key), "error": err})
            else:
                hits[key] = out
            if (i + 1) % 2000 == 0:
                print(f"[v0] {i + 1} / {len(jobs)}，{time.time() - t_start:.0f} 秒，出错 {len(errors)}",
                      file=log, flush=True)

    # ---- 逐题计算
    records = []
    acc = {}            # backbone -> 累加器
    for name, qid, q, a, routed in items:
        qh = hits.get(("q", name, qid), [])
        records.append({"type": "question", "dataset": name, "qid": qid, "routed": routed, "entity": a is not None,
                        "q_hits": [list(h) for h in qh]})
        p0 = qh[:P0_TOP_K]
        for (dn, b), seeds in drafts.items():
            if dn != name or not seeds:
                continue
            dh = [hits.get(("d", name, qid, b, si), []) for si in range(len(seeds))]
            prim = dh[0]
            pools = {k: merge_pool(p0, prim[:k]) for k in SIM_KS}
            sim_base = pools[SHALLOW_K][:BASELINE_MAX_PASSAGES]
            rec = {"type": "draft", "dataset": name, "qid": qid, "backbone": b,
                   "d_hits": [[list(h) for h in x] for x in dh],
                   "n_pool": {str(k): len(v) for k, v in pools.items()},
                   "cov": {str(k): (covered(v) if (a and not routed) else 0) for k, v in pools.items()}}
            meas = baselines.get((name, b))
            base_cov, selfcheck = None, None
            if meas is not None:
                ctx = meas.get(qid, [])
                base_cov = int(bool(a) and not routed and any(a in normalize_answer(t) for t in ctx if t))
                if not routed:
                    selfcheck = [h[1] for h in sim_base] == [text_hash(t) for t in ctx if t]
                rec["baseline"] = {"n": len(ctx), "cov": base_cov, "hashes": [text_hash(t) for t in ctx]}
            rec["selfcheck"] = selfcheck
            sim_cov = covered(sim_base) if (a and not routed) else 0
            ref = {}
            if len(dh) > 1:
                pool_s = merge_pool(p0, *[x[:SEED_POOL_TOP] for x in dh])
                ref["seeds_pool"] = {"n": len(pool_s), "cov": covered(pool_s) if (a and not routed) else 0}
            pool_q = merge_pool(p0, qh[:QUESTION_TOP], prim[:QPOOL_DRAFT_TOP])
            ref["question_pool"] = {"n": len(pool_q), "cov": covered(pool_q) if (a and not routed) else 0}
            rec["reference"] = ref
            records.append(rec)

            s = acc.setdefault(b, {"n_entity": 0, "n_entity_routed": 0, "cov": {k: 0 for k in SIM_KS},
                                   "pool_sum": {k: 0 for k in SIM_KS}, "n_pool": 0, "base_meas": 0,
                                   "n_meas": 0, "base_sim": 0, "self_ok": 0, "self_n": 0,
                                   "n_missing_draft": 0, "ref": {}, "by_dataset": {}})
            if qid not in seeds[0]:
                s["n_missing_draft"] += 1
            if selfcheck is not None:
                s["self_n"] += 1
                s["self_ok"] += int(selfcheck)
            if not a:
                continue
            s["n_entity"] += 1
            d = s["by_dataset"].setdefault(name, {"n_entity": 0, "cov": {k: 0 for k in SIM_KS}, "base_sim": 0,
                                                  "base_meas": 0, "n_meas": 0})
            d["n_entity"] += 1
            if routed:
                s["n_entity_routed"] += 1
            else:
                s["n_pool"] += 1
                for k in SIM_KS:
                    s["pool_sum"][k] += len(pools[k])
            for k in SIM_KS:
                s["cov"][k] += rec["cov"][str(k)]
                d["cov"][k] += rec["cov"][str(k)]
            s["base_sim"] += sim_cov
            d["base_sim"] += sim_cov
            if base_cov is not None:
                s["base_meas"] += base_cov
                s["n_meas"] += 1
                d["base_meas"] += base_cov
                d["n_meas"] += 1
            for rk, rv in ref.items():
                r = s["ref"].setdefault(rk, {"cov": 0, "pool_sum": 0, "n": 0})
                r["cov"] += rv["cov"]
                if not routed:
                    r["pool_sum"] += rv["n"]
                    r["n"] += 1

    # ---- 汇总
    def pct(x, n):
        return round(100.0 * x / n, 4) if n else None

    summary_b = {}
    for b, s in acc.items():
        n = s["n_entity"]
        use_meas = s["n_meas"] == n and n > 0
        base = pct(s["base_meas"] if use_meas else s["base_sim"], n)
        cov = {str(k): pct(s["cov"][k], n) for k in SIM_KS}
        summary_b[b] = {
            "n_entity": n, "n_entity_routed": s["n_entity_routed"], "n_missing_draft": s["n_missing_draft"],
            "baseline_source": "measured" if use_meas else "simulated",
            "baseline_cov": base,
            "baseline_cov_simulated": pct(s["base_sim"], n),
            "baseline_cov_measured": pct(s["base_meas"], s["n_meas"]) if s["n_meas"] else None,
            "selfcheck_match": (round(s["self_ok"] / s["self_n"], 6) if s["self_n"] else None),
            "cov": cov,
            "gain_pp": {k: (round(v - base, 4) if (v is not None and base is not None) else None)
                        for k, v in cov.items()},
            "mean_pool": {str(k): (round(s["pool_sum"][k] / s["n_pool"], 4) if s["n_pool"] else None)
                          for k in SIM_KS},
            "reference": {rk: {"cov": pct(rv["cov"], n),
                               "mean_pool": round(rv["pool_sum"] / rv["n"], 4) if rv["n"] else None}
                          for rk, rv in s["ref"].items()},
            "by_dataset": {dn: {"n_entity": dv["n_entity"],
                                "cov": {str(k): pct(dv["cov"][k], dv["n_entity"]) for k in SIM_KS},
                                "baseline_cov_simulated": pct(dv["base_sim"], dv["n_entity"]),
                                "baseline_cov_measured": pct(dv["base_meas"], dv["n_meas"]) if dv["n_meas"]
                                else None}
                           for dn, dv in s["by_dataset"].items()},
        }

    decision = decide_k(summary_b, rule_backbones)
    selfcheck_ok = all((summary_b[b]["selfcheck_match"] in (None, 1.0)) for b in summary_b)
    missing = sum(summary_b[b]["n_missing_draft"] for b in summary_b if b in rule_backbones)
    decision["valid"] = (not errors) and selfcheck_ok and missing == 0
    if errors:
        decision["note"] = "有检索出错，结论无效，须重跑"
    elif missing:
        decision["note"] = f"规则骨干缺少 {missing} 份草稿，结论无效，须补齐输入"
    elif not selfcheck_ok:
        decision["note"] = "浅池模拟与给定的基线上下文不完全一致，须先核查再采用"
    summary = {
        "type": "summary",
        "rule": {"k_choices": list(K_CHOICES), "min_gain_pp": V0_MIN_GAIN_PP, "max_mean_pool": V0_MAX_MEAN_POOL,
                 "rule_backbones": rule_backbones},
        "settings": {"p0_top_k": P0_TOP_K, "question_top": QUESTION_TOP, "draft_top": DRAFT_TOP,
                     "shallow_k": SHALLOW_K, "baseline_max_passages": BASELINE_MAX_PASSAGES,
                     "text_field": text_field, "title_field": title_field},
        "n_questions": len(items), "n_queries": len(jobs), "n_errors": len(errors), "errors": errors[:20],
        "backbones": summary_b,
        "decision": decision,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    return records, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="V0 池子覆盖模拟（只读检索，零 GPU）")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--manifest", help="清单 JSON 文件路径")
    g.add_argument("--manifest-json", help="清单 JSON 文本（也可写成 b64:<base64>）")
    ap.add_argument("--index-url", default="", help="检索服务的索引地址；默认取环境变量 STEPRAG_INDEX_URL")
    ap.add_argument("--text-field", default="txt", help="索引里的段落正文字段")
    ap.add_argument("--title-field", default="title", help="索引里的标题字段")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--summary-only", action="store_true", help="只输出汇总一行")
    ap.add_argument("--gzip", action="store_true", help="标准输出用 gzip 压缩")
    args = ap.parse_args(argv)

    manifest = load_manifest(args)
    index_url = args.index_url or manifest.get("index_url") or os.environ.get("STEPRAG_INDEX_URL", "").strip()
    if not index_url:
        print("缺少检索地址：请设置环境变量 STEPRAG_INDEX_URL 或传 --index-url。", file=sys.stderr)
        return 2
    records, summary = run(manifest, index_url, args.threads, args.text_field, args.title_field)

    raw = sys.stdout.buffer
    out = gzip.GzipFile(fileobj=raw, mode="wb") if args.gzip else raw
    w = io.TextIOWrapper(out, encoding="utf-8", write_through=True)
    if not args.summary_only:
        for r in records:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    w.write(json.dumps(summary, ensure_ascii=False) + "\n")
    w.flush()
    w.detach()                      # 不让包装层关闭标准输出
    if args.gzip:
        out.close()                 # 只写入 gzip 尾部，不关闭标准输出
    raw.flush()
    d = summary["decision"]
    print(f"[v0] 完成：K = {d['K']}，停止 = {d['stop']}，有效 = {d['valid']}，{d['reason']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
