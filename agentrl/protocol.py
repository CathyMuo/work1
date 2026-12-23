# -*- coding: utf-8 -*-
"""预实验的全部冻结参数：训练设置、起点规则、检查门槛、判定规则。

开跑以后这里的数字不再改。每次运行都把 frozen() 的散列写进运行目录，判定脚本要求各次运行的散列一致。
指南 AGENTRL_GUIDE_FACTORY.md 里写的数字与这里一致，由单测核对。
"""
import copy
import hashlib
import json

STUDY = "agentrl-pilot-3b"
MODEL_NAME = "Qwen2.5-3B-Instruct"
N_GPUS = 4

# ---------------------------------------------------------------- 六种训练法
# credit：功劳怎么记；waste：对付“全败或全对的组”的办法
ARMS = {
    1: {"name": "grpo-plain", "credit": "grpo", "waste": "none"},
    2: {"name": "grpo-resample", "credit": "grpo", "waste": "resample"},
    3: {"name": "grpo-midstart", "credit": "grpo", "waste": "midstart"},
    4: {"name": "graph-plain", "credit": "graph", "waste": "none"},
    5: {"name": "graph-resample", "credit": "graph", "waste": "resample"},
    6: {"name": "graph-midstart", "credit": "graph", "waste": "midstart"},
}
REFERENCE_ARM = 4          # 由它定总步数
EXTEND_ARM = 5             # 到达总步数后，再单独补满 75 次更新
FIRST_PASS_ORDER = (4, 5, 6, 2, 3, 1)
SEEDS = (1, 2)

# ---------------------------------------------------------------- 训练设置（除另有说明外照搬 GraphGPO 官方 ALFWorld 脚本）
TRAIN = {
    "groups_per_update": 16,       # 每次更新 16 道题
    "group_size": 8,               # 每题 8 条
    "max_steps": 50,               # 从头做的步数上限
    "history_length": 2,
    "max_prompt_length": 2048,     # 超长时从左边截断并计数（官方是报错）
    "max_response_length": 512,
    "lr": 1e-6,
    "ppo_mini_batch_size": 256,    # 四卡合计
    "micro_batch_per_gpu": 16,     # 官方 1.5B 是 32；3B 减半
    "clip_ratio": 0.2,
    "clip_ratio_c": 3.0,
    "entropy_coeff": 0.001,
    "kl_loss_coef": 0.01,
    "kl_loss_type": "low_var_kl",
    "grad_clip": 1.0,
    "invalid_action_penalty": 0.1,
    "success_reward": 10.0,
    "graph_gamma": 0.10,
    "graph_step_w": 1.0,
    "graph_episode_w": 1.0,
    "train_temperature": 1.0,
    "gpu_memory_utilization": 0.5,
    "budget_updates": 75,          # ④ 训练这么多次更新，用掉的步数就是总步数
    "eval_every": 5,               # ④ 每 5 次更新评测一次，评测时的累计步数就是各臂的评测点
    "score_evals": 3,              # 取最后三次评测的平均
}

# 扔掉重跑：缺几组补几组
RESAMPLE = {"max_rounds": 10}

# 从半路起步
MIDSTART = {
    "scratch_low": 0.20,           # 从头做预计低于两成：从标准走法半路开始
    "scratch_high": 0.80,          # 高于八成：换成错题本里的题
    "target": 0.50,                # 半路开始时，选预计成功率最接近一半的位置
    "min_scratch_groups": 4,       # 16 组里至少 4 组从头做
    "cap_base": 4,                 # 半路开始的步数上限 = min(25, 4 + 3 × 剩余标准步数)
    "cap_per_step": 3,
    "cap_max": 25,
    "curve_decay": 0.8,            # 每次更新，旧记录乘 0.8
    "curve_prior_trials": 16.0,    # 第一道检查给的初值最多当 16 条记录
    "curve_floor": 0.25,           # 记录再旧也留这么多分量，免得除以零
}

# 评测：274 道验证题全部从头做，温度 0.4（官方设置）
EVAL = {
    "splits": ("valid_seen", "valid_unseen"),
    "n_games": {"valid_seen": 140, "valid_unseen": 134},
    "temperature": 0.4,
    "top_p": 1.0,
    "top_k": -1,
}

# ---------------------------------------------------------------- 第一道检查（不训练）
CHECK1 = {
    "seed": 20261223,
    "replay_games": 200,           # 甲：标准走法逐步执行
    "scratch_games": 128,          # 乙：从头做，每题 8 次
    "calib_games": 12,             # 丙：每种题型、每个起点 12 道题，每题 8 次
    "group_size": 8,
    "min_wasted": 0.50,            # 乙的门槛：至少一半的组全败或全对
    "band": (0.20, 0.80),          # 丙的门槛：每种题型都有成功率在这中间的起点
    "min_mixed": 0.80,             # 丁的门槛：调完起点至少八成的组有成有败
    "max_cost_ratio": 0.50,        # 丁的门槛：每个有效组花的步数不到从头做的一半
}

# ---------------------------------------------------------------- 判定（单位：百分点）
JUDGE = {
    "stop_after_first": 3.0,       # 第一遍：半路起步比扔掉重跑高不到 3 点就停
    "pass_gain": 8.0,              # 两遍平均：至少高 8 点
    "resample_useless": 3.0,       # 且扔掉重跑比不管高不到 3 点，才算过线
}

# 环境出错的局不进训练；一次运行里超过这个数就停下查原因
MAX_ENV_ERRORS = 20
MAX_START_RETRY = 3


def midstart_cap(remaining, m=MIDSTART):
    """半路开始的步数上限。remaining 是离完成还剩几步标准动作。"""
    return min(m["cap_max"], m["cap_base"] + m["cap_per_step"] * int(remaining))


def frozen(overrides=None):
    """全部冻结参数的一份拷贝；overrides 只给冒烟和改显存设置用。除显存那两项外，改任何一项散列都会变。"""
    cfg = {
        "study": STUDY, "model": MODEL_NAME, "n_gpus": N_GPUS,
        "arms": {str(k): dict(v) for k, v in ARMS.items()},
        "train": copy.deepcopy(TRAIN), "resample": dict(RESAMPLE), "midstart": dict(MIDSTART),
        "eval": json.loads(json.dumps(EVAL)), "check1": json.loads(json.dumps(CHECK1)), "judge": dict(JUDGE),
    }
    for key, val in (overrides or {}).items():
        sec, _, name = key.partition(".")
        if sec not in cfg or name not in cfg[sec]:
            raise KeyError(f"没有这个参数：{key}")
        cfg[sec][name] = val
    return cfg


# 只影响显存、不影响算法的两项：爆显存时可以改，改了散列不变，但六种训练法要用同样的值（判定脚本会核对）
MEMORY_KEYS = ("micro_batch_per_gpu", "gpu_memory_utilization")


def memory_settings(cfg):
    return {k: cfg["train"][k] for k in MEMORY_KEYS}


def config_hash(cfg):
    cfg = dict(cfg, train={k: v for k, v in cfg["train"].items() if k not in MEMORY_KEYS})
    raw = json.dumps(cfg, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("ascii")).hexdigest()[:16]
