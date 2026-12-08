# -*- coding: utf-8 -*-
"""StepRead 的冻结常量（方法规则 S1–S8）与环境变量读取。

本文件中的数值在看到任何测试结果之前写定（S8），不得按测试题调整。
"""
from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------- S1 草稿
P0_TOP_K = 3                 # P0 = 以问题为查询的 BM25 前 3 段

# ---------------------------------------------------------------- S2 池子
K_CHOICES = (10, 20, 30)     # K 只能取这三个值之一，由 V0 规则决定（只看检索覆盖，不看任何答题分数）
SHALLOW_K = 5                # 两遍流程基线（浅池）的草稿检索深度
BASELINE_MAX_PASSAGES = 8    # 两遍流程基线的上下文段落上限（P0 加草稿前 5）

# ---------------------------------------------------------------- S4 试写
TRIAL_TOKENS = 12            # L：每句开始时每条分支贪心试写的最多 token 数

# ---------------------------------------------------------------- S7 终止与收尾
ANSWER_MAX_TOKENS = 192      # 答案部分的 token 上限
FINAL_TOKENS = 20            # 收尾：到上限仍无答案行时，接上 FINAL_SUFFIX 后最多再写的 token 数
ANSWER_MARKER = "the answer is"   # 答案标记（抽取与断句共用，区分大小写）
FINAL_SUFFIX = " So the answer is"
STOP_STRING = "\nQuestion:"  # 与对照臂相同的停止串：模型开始续写新问题时截断

# ---------------------------------------------------------------- V0 规则（写死）
V0_MIN_GAIN_PP = 8.0         # 池子覆盖至少比两遍流程基线的上下文覆盖高 8.0 个百分点
V0_MAX_MEAN_POOL = 30.0      # 池子平均段落数不超过 30

# ---------------------------------------------------------------- 冒烟门
SMOKE_MAX_COST_RATIO = 8.0   # StepRead（深池，含草稿）每题 GPU 秒不超过同骨干 Single 的 8 倍

# ---------------------------------------------------------------- 环境变量（默认值一律为空）
ENV_MODEL_DIR = "STEPRAG_MODEL_DIR"    # 本地模型目录（HuggingFace 格式）
ENV_DATA_DIR = "STEPRAG_DATA_DIR"      # 题集与示例文件所在目录
ENV_INDEX_URL = "STEPRAG_INDEX_URL"    # BM25 检索服务的 _search 端点所在的索引地址


def get_env(name: str) -> str:
    """读取环境变量；未设置时返回空串。"""
    return os.environ.get(name, "").strip()


def require_env(name: str) -> str:
    """读取必需的环境变量；缺失时报错退出（退出码 2）。"""
    value = get_env(name)
    if not value:
        sys.stderr.write(f"缺少环境变量 {name}：请按 EXPERIMENT_GUIDE.md 设置后重试。\n")
        raise SystemExit(2)
    return value
