# -*- coding: utf-8 -*-
"""四卡引擎：一组 Ray 工作进程，既采样（vLLM）又训练（FSDP）。

torch、ray、verl 都在用到时才导入，所以没有这些包的机器也能导入本模块。
只用本机新开的 Ray（address="local"），不连、也不停别人的 Ray。
"""
import json
import os
import sys
import time

import numpy as np

from .common import ENV_ATTN, REPO, THIRD_PARTY, log

WORKER_ENV = {
    # 离线与不上报
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "RAY_USAGE_STATS_ENABLED": "0",
    "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "WANDB_MODE": "disabled",
    # 与 verl 官方入口相同
    "TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_LOGGING_LEVEL": "WARN",
    # vLLM 0.8.5 配 verl 权重同步要用的几项
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "NCCL_CUMEM_ENABLE": "0", "VLLM_ALLREDUCE_USE_SYMM_MEM": "0", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
}


def use_third_party():
    """把收入的 verl 放到最前面，并确认导入的就是它。"""
    if THIRD_PARTY not in sys.path:
        sys.path.insert(0, THIRD_PARTY)
    import verl
    got = os.path.dirname(os.path.abspath(verl.__file__))
    if got != os.path.join(THIRD_PARTY, "verl"):
        raise RuntimeError("导入到了别处安装的 verl，请换一个没有装 verl 的环境")


def attn_impl():
    return os.environ.get(ENV_ATTN, "").strip() or "flash_attention_2"


def worker_config(cfg, model_dir, generation_seed, total_updates, attn=None):
    """收入的 verl 工作进程要读的全部配置。数值来自冻结参数，其余为官方默认。"""
    t, e = cfg["train"], cfg["eval"]
    attn = attn or attn_impl()
    packed = attn == "flash_attention_2"        # 只有 flash-attn 能去掉填充后拼接计算
    wrap = {"min_num_params": 0}
    return {
        "model": {"path": model_dir, "override_config": {}, "enable_gradient_checkpointing": True, "use_remove_padding": packed,
                  "trust_remote_code": False, "attn_implementation": attn},
        "actor": {
            "strategy": "fsdp", "ppo_mini_batch_size": t["ppo_mini_batch_size"], "ppo_micro_batch_size": None,
            "ppo_micro_batch_size_per_gpu": t["micro_batch_per_gpu"], "use_dynamic_bsz": False, "ppo_max_token_len_per_gpu": 16384,
            "grad_clip": t["grad_clip"], "clip_ratio": t["clip_ratio"], "clip_ratio_low": None, "clip_ratio_high": None,
            "clip_ratio_c": t["clip_ratio_c"], "loss_agg_mode": "token-mean", "entropy_coeff": t["entropy_coeff"], "use_kl_loss": True,
            "kl_loss_coef": t["kl_loss_coef"], "kl_loss_type": t["kl_loss_type"], "use_torch_compile": False, "ppo_epochs": 1, "shuffle": False,
            "checkpoint": {"contents": ["model", "optimizer", "extra"]},
            "optim": {"lr": t["lr"], "lr_warmup_steps": -1, "lr_warmup_steps_ratio": 0.0, "warmup_style": "constant",
                      "total_training_steps": int(total_updates), "weight_decay": 0.01},
            "fsdp_config": {"wrap_policy": wrap, "param_offload": False, "optimizer_offload": False, "fsdp_size": -1},
        },
        "ref": {"strategy": "fsdp", "fsdp_config": {"param_offload": True, "wrap_policy": wrap}, "use_torch_compile": False,
                "log_prob_micro_batch_size": None, "log_prob_micro_batch_size_per_gpu": t["micro_batch_per_gpu"],
                "log_prob_use_dynamic_bsz": False, "log_prob_max_token_len_per_gpu": 16384},
        "rollout": {
            "name": "vllm", "mode": "sync", "temperature": t["train_temperature"], "top_k": -1, "top_p": 1.0,
            "prompt_length": t["max_prompt_length"], "response_length": t["max_response_length"], "dtype": "bfloat16",
            "gpu_memory_utilization": t["gpu_memory_utilization"], "ignore_eos": False, "enforce_eager": False, "free_cache_engine": False,
            "load_format": "dummy_dtensor", "tensor_model_parallel_size": 1, "max_num_batched_tokens": 8192, "max_model_len": None,
            "max_num_seqs": 1024, "log_prob_micro_batch_size": None, "log_prob_micro_batch_size_per_gpu": t["micro_batch_per_gpu"],
            "log_prob_use_dynamic_bsz": False, "log_prob_max_token_len_per_gpu": 16384, "disable_log_stats": True,
            "enable_chunked_prefill": False, "do_sample": True, "n": 1, "seed": 0, "engine_kwargs": {"vllm": {}},
            "val_kwargs": {"top_k": e["top_k"], "top_p": e["top_p"], "temperature": e["temperature"], "n": 1, "do_sample": True},
            "keep_engine_awake_during_multiturn": True, "generation_seed": int(generation_seed),
        },
    }


def eos_ids(model_dir):
    """收尾词元：以 generation_config.json 为准（Qwen2.5-Instruct 有两个）。"""
    with open(os.path.join(model_dir, "generation_config.json"), encoding="utf-8") as f:
        val = json.load(f)["eos_token_id"]
    return [int(x) for x in val] if isinstance(val, list) else [int(val)]


def load_codec(cfg, model_dir):
    from transformers import AutoTokenizer

    from .rollout import Codec
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    if tok.pad_token_id is None:
        raise RuntimeError("分词器没有填充词元，请核对模型目录")
    return Codec(tok, cfg["train"]["max_prompt_length"], eos_ids(model_dir))


# ---------------------------------------------------------------- 组训练批
def padded_order(lengths, divisor, rng):
    """补到 divisor 的整数倍：随机抽几行复制（官方 adjust_batch 的 copy 做法）。返回行号列表。"""
    n = len(lengths)
    add = -n % divisor
    extra = rng.choice(n, add, replace=add > n).tolist() if add else []
    return list(range(n)) + [int(i) for i in extra]


def build_tensors(steps, pad_id):
    """提示左补齐、回答右补齐，补到本批最长。位置编号与官方采样函数的输出一致。"""
    import torch
    n = len(steps)
    p_len = max(len(s.prompt_ids) for s in steps)
    r_len = max(len(s.response_ids) for s in steps)
    ids = np.full((n, p_len + r_len), pad_id, dtype=np.int64)
    mask = np.zeros((n, p_len + r_len), dtype=np.int64)
    pos = np.zeros((n, p_len + r_len), dtype=np.int64)
    lps = np.full((n, r_len), -1.0, dtype=np.float32)
    for i, s in enumerate(steps):
        p, r = len(s.prompt_ids), len(s.response_ids)
        ids[i, p_len - p:p_len] = s.prompt_ids
        ids[i, p_len:p_len + r] = s.response_ids
        mask[i, p_len - p:p_len + r] = 1
        pos[i, p_len - p:] = np.arange(p + r_len)
        if s.logprobs is not None:
            lps[i, :r] = s.logprobs
    t = {"input_ids": torch.from_numpy(ids), "attention_mask": torch.from_numpy(mask), "position_ids": torch.from_numpy(pos)}
    t["prompts"] = t["input_ids"][:, :p_len].clone()
    t["responses"] = t["input_ids"][:, p_len:].clone()
    t["response_mask"] = t["attention_mask"][:, p_len:].clone()
    t["rollout_log_probs"] = torch.from_numpy(lps)
    return t


def _mean_metrics(raw):
    out = {}
    for k, v in raw.items():
        try:
            out[k] = float(np.mean(v))
        except (TypeError, ValueError):
            continue
    return out


class Engine:
    def __init__(self, cfg, model_dir, role="actor_rollout_ref", generation_seed=1000, total_updates=1000):
        os.environ.update(WORKER_ENV)
        use_third_party()
        import ray
        from omegaconf import OmegaConf
        from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
        from verl.workers.fsdp_workers import ActorRolloutRefWorker

        self.cfg, self.role, self.ray = cfg, role, ray
        self.n_gpus = cfg["n_gpus"]
        self.awake = False
        t0 = time.time()
        py_path = os.pathsep.join([THIRD_PARTY, REPO] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
        ray.init(address="local", include_dashboard=False, num_cpus=16, log_to_driver=True, object_store_memory=32 * 1024 ** 3,
                 runtime_env={"env_vars": dict(WORKER_ENV, PYTHONPATH=py_path)})
        have = int(ray.cluster_resources().get("GPU", 0))
        if have < self.n_gpus:
            ray.shutdown()
            raise RuntimeError(f"只看到 {have} 张卡，需要 {self.n_gpus} 张")
        conf = OmegaConf.create(worker_config(cfg, model_dir, generation_seed, total_updates))
        worker = RayClassWithInitArgs(cls=ray.remote(ActorRolloutRefWorker), config=conf, role=role)
        pool = RayResourcePool(process_on_nodes=[self.n_gpus], use_gpu=True, max_colocate_count=1, name_prefix="agentrl_")
        self.wg = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=worker)
        self.wg.init_model()
        self.pad_id = None
        with open(os.path.join(model_dir, "generation_config.json"), encoding="utf-8") as f:
            self.pad_id = json.load(f).get("pad_token_id")
        if self.pad_id is None:
            raise RuntimeError("generation_config.json 里没有 pad_token_id")
        log(f"引擎就绪（{role}，{attn_impl()}），用时 {time.time() - t0:.0f} 秒")

    # ------------------------------------------------------------ 采样
    def begin(self):
        """把当前权重同步进 vLLM 并保持常驻，直到 end()。"""
        if not self.awake:
            got = self.wg.begin_rollout_generation()
            if not all(g["enabled"] for g in got):
                raise RuntimeError("常驻采样没有打开")
            self.awake = True

    def end(self):
        if self.awake:
            self.wg.end_rollout_generation()
            self.awake = False

    def generate(self, prompts, validate=False):
        """prompts 是提示词元列表。返回 [(回答词元, 对数概率)]，顺序不变。"""
        import torch
        from verl import DataProto
        from verl.protocol import pad_dataproto_to_divisor
        if not self.awake:
            raise RuntimeError("先调用 begin()")
        n, width = len(prompts), max(len(p) for p in prompts)
        ids = torch.full((n, width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((n, width), dtype=torch.long)
        raw = np.empty(n, dtype=object)
        for i, p in enumerate(prompts):
            ids[i, width - len(p):] = torch.tensor(p, dtype=torch.long)
            mask[i, width - len(p):] = 1
            raw[i] = list(p)
        pos = torch.clamp(mask.cumsum(-1) - 1, min=0)
        data = DataProto.from_dict(tensors={"input_ids": ids, "attention_mask": mask, "position_ids": pos}, non_tensors={"raw_prompt_ids": raw},
                                   meta_info={"do_sample": True, "validate": bool(validate)})
        data, _ = pad_dataproto_to_divisor(data, self.n_gpus)
        out = self.wg.generate_sequences(data)
        resp = out.batch["responses"].numpy()
        lps = out.batch["rollout_log_probs"].numpy()
        used = out.batch["attention_mask"][:, width:].sum(-1).tolist()
        return [(resp[i, :used[i]].tolist(), lps[i, :used[i]].copy()) for i in range(n)]

    # ------------------------------------------------------------ 训练
    def update(self, groups, credit, seed):
        """用一批组做一次更新，返回指标。先后顺序与官方训练循环相同。"""
        import torch
        from verl import DataProto
        from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions

        from . import credit as credit_mod
        self.end()
        t = self.cfg["train"]
        t0 = time.time()
        rows = credit_mod.rows_from_groups(groups, t["success_reward"])
        tensors = build_tensors(rows.steps, self.pad_id)
        tensors["advantages"] = credit_mod.advantages(rows, tensors["response_mask"], credit, t)
        lengths = tensors["attention_mask"].sum(-1).tolist()
        order = padded_order(lengths, t["micro_batch_per_gpu"] * self.n_gpus, np.random.default_rng(seed))
        parts = get_seqlen_balanced_partitions([lengths[i] for i in order], k_partitions=self.n_gpus, equal_size=True)
        order = torch.tensor([order[j] for part in parts for j in part])
        data = DataProto.from_dict(tensors={k: v[order] for k, v in tensors.items()}, meta_info={"temperature": t["train_temperature"], "multi_turn": False})
        m = {"train/rows": len(rows.steps), "train/rows_padded": len(order), "train/tokens": int(sum(lengths)),
             "train/adv_nonzero": float((data.batch["advantages"].abs().sum(-1) > 1e-8).float().mean()), "time/prepare": time.time() - t0}
        t0 = time.time()
        old = self.wg.compute_log_prob(data)
        resp_mask = data.batch["response_mask"].bool()
        diff = (old.batch["old_log_probs"].exp() - data.batch["rollout_log_probs"].exp()).abs()[resp_mask]
        m["check/prob_diff_mean"], m["check/prob_diff_max"] = float(diff.mean()), float(diff.max())
        m["train/entropy"] = float(old.batch["entropys"][resp_mask].mean())
        data.batch["old_log_probs"] = old.batch["old_log_probs"]
        m["time/old_log_prob"] = time.time() - t0
        t0 = time.time()
        data.batch["ref_log_prob"] = self.wg.compute_ref_log_prob(data).batch["ref_log_prob"]
        # 训练中的模型离原模型有多远；第一次更新前应接近 0，续跑后不应回到 0
        ref_prob = data.batch["ref_log_prob"].exp()
        m["check/rollout_ref_diff"] = float((ref_prob - data.batch["rollout_log_probs"].exp()).abs()[resp_mask].mean())
        m["check/ref_gap_mean"] = float((data.batch["old_log_probs"] - data.batch["ref_log_prob"]).abs()[resp_mask].mean())
        m["time/ref_log_prob"] = time.time() - t0
        t0 = time.time()
        out = self.wg.update_actor(data)
        m["time/update"] = time.time() - t0
        m.update(_mean_metrics(out.meta_info["metrics"]))
        for key in ("actor/pg_loss", "actor/grad_norm", "check/prob_diff_mean"):
            if not np.isfinite(m[key]):
                raise FloatingPointError(f"{key} 不是有限数，停下查原因")
        return m

    def save(self, path):
        self.end()
        self.wg.save_checkpoint(path)

    def load(self, path):
        self.end()
        self.wg.load_checkpoint(path)

    def close(self):
        self.ray.shutdown()
