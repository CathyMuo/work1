#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1 步：环境检查。只读、不联网、不占用显卡算力（只查询显卡信息）。

检查 Python 与依赖版本、显卡（单卡、显存 ≥ 32 GB）、三个环境变量、模型目录、数据目录与示例文件，
以及检索服务能否返回结果（发一条只读查询；可用 --no-index-check 跳过）。任何必需项不满足时退出码为 1。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steprag.config import ENV_DATA_DIR, ENV_INDEX_URL, ENV_MODEL_DIR, get_env  # noqa: E402

MIN_GPU_GB = 32.0


def main() -> int:
    ap = argparse.ArgumentParser(description="环境检查")
    ap.add_argument("--datasets", default="2wikimultihopqa,hotpotqa,musique", help="要检查的数据集（逗号分隔）")
    ap.add_argument("--no-index-check", action="store_true", help="不向检索服务发测试查询")
    ap.add_argument("--text-field", default="txt")
    ap.add_argument("--title-field", default="title")
    args = ap.parse_args()

    rep, fails = {}, []

    def need(ok: bool, key: str, msg: str):
        rep[key] = msg
        if not ok:
            fails.append(key)

    need(sys.version_info >= (3, 8), "python", platform.python_version())
    try:
        import torch
        need(True, "torch", torch.__version__)
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            props = torch.cuda.get_device_properties(0)
            gb = props.total_memory / 2 ** 30
            need(gb >= MIN_GPU_GB, "gpu", f"可见 {n} 张；第 0 张 {props.name}，{gb:.1f} GiB（本项目只用一张）")
        else:
            need(False, "gpu", "CUDA 不可用")
    except ImportError:
        need(False, "torch", "未安装")
    try:
        import transformers
        v = transformers.__version__
        need(True, "transformers", v + ("" if v.startswith("4.51.") else "（已验证的是 4.51.x，其他版本未验证）"))
    except ImportError:
        need(False, "transformers", "未安装")

    model_dir = get_env(ENV_MODEL_DIR)
    if not model_dir:
        need(False, ENV_MODEL_DIR, "未设置")
    else:
        files = set(os.listdir(model_dir)) if os.path.isdir(model_dir) else set()
        ok = "config.json" in files and any(f.startswith("tokenizer") for f in files)
        need(ok, ENV_MODEL_DIR, "目录存在，含 config.json 与分词器文件" if ok else "目录不存在或缺 config.json / 分词器文件")

    data_dir = get_env(ENV_DATA_DIR)
    if not data_dir:
        need(False, ENV_DATA_DIR, "未设置")
    else:
        found = {}
        for ds in [x for x in args.datasets.split(",") if x]:
            q = os.path.join(data_dir, ds, "questions.jsonl")
            d = os.path.join(data_dir, "demos", f"{ds}.json")
            found[ds] = {"questions": os.path.exists(q), "demo": os.path.exists(d)}
        ok = all(v["questions"] and v["demo"] for v in found.values())
        need(ok, ENV_DATA_DIR, json.dumps(found, ensure_ascii=False))

    index_url = get_env(ENV_INDEX_URL)
    if not index_url:
        need(False, ENV_INDEX_URL, "未设置")
    elif args.no_index_check:
        need(True, ENV_INDEX_URL, "已设置（未测试）")
    else:
        try:
            from steprag.retrieval import HttpBM25Retriever
            hits = HttpBM25Retriever(index_url, args.text_field, args.title_field).search("history of science", 3)
            need(len(hits) == 3 and all(h.text for h in hits), ENV_INDEX_URL, f"测试查询返回 {len(hits)} 段")
        except Exception as e:  # noqa: BLE001
            need(False, ENV_INDEX_URL, f"测试查询失败：{e!r}"[:300])

    rep["status"] = "通过" if not fails else "不通过：" + "、".join(fails)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
