# -*- coding: utf-8 -*-
"""把引擎、环境进程池、分词器和题目凑在一起，供第一道检查、训练和评测共用。"""
import os

from . import protocol
from .common import ENV_DATA, ENV_ENVS, ENV_MODEL, code_sha256, log, model_id, need_env, study_root
from .games import SPLITS, TASK_TYPES, find_data_root, load_index
from .rollout import Spec, Stats, run_episodes


class Bench:
    def __init__(self, cfg, engine, pool, codec, games, data_root):
        self.cfg, self.engine, self.pool, self.codec, self.data_root = cfg, engine, pool, codec, data_root
        self.games = games
        self.by_split = {s: sorted((g for g in games if g.split == s), key=lambda g: g.gid) for s in SPLITS}
        self.by_id = {g.gid: g for g in games}

    def play(self, specs, stats, validate=False):
        """采样一批局。validate=True 用评测温度。"""
        self.engine.begin()
        return run_episodes(specs, lambda p: self.engine.generate(p, validate=validate), self.pool, self.codec, self.data_root, stats,
                            self.cfg["train"]["history_length"], protocol.MAX_ENV_ERRORS, protocol.MAX_START_RETRY)

    def close(self):
        self.pool.close()
        self.engine.close()


def env_workers():
    return int(os.environ.get(ENV_ENVS, "").strip() or 128)


def real_bench(cfg, role, generation_seed, total_updates):
    """厂内用的真实组件。先开环境进程池，再开引擎。"""
    from .engine import Engine, load_codec
    from .envpool import EnvPool
    model_dir = need_env(ENV_MODEL)
    data_root = find_data_root(need_env(ENV_DATA))
    games = load_index(data_root, os.path.join(study_root(), "games.jsonl"))
    log(f"题目 {len(games)} 道")
    pool = EnvPool(env_workers())
    try:
        codec = load_codec(cfg, model_dir)
        engine = Engine(cfg, model_dir, role, generation_seed, total_updates)
    except BaseException:
        pool.close()
        raise
    return Bench(cfg, engine, pool, codec, games, data_root)


def run_info(kind, cfg, **extra):
    return dict(extra, kind=kind, config=cfg, config_hash=protocol.config_hash(cfg), memory=protocol.memory_settings(cfg),
                model_id=model_id(need_env(ENV_MODEL)), code=code_sha256())


def make_group(game, group, size, prefix, cap):
    return [Spec(game, group, k, prefix, cap) for k in range(size)]


# ---------------------------------------------------------------- 评测
def eval_games(bench, limit=None):
    """全部 274 道；limit 只给冒烟用，两个划分各取一半。"""
    e = bench.cfg["eval"]
    out = []
    for split in e["splits"]:
        games = bench.by_split[split]
        if len(games) != e["n_games"][split]:
            raise RuntimeError(f"{split} 有 {len(games)} 道题，应为 {e['n_games'][split]} 道")
        out += games if limit is None else games[: max(1, limit // len(e["splits"]))]
    return out


def evaluate(bench, limit=None):
    """每道题从头做一次。评测走的步不算进训练步数，单独报。"""
    games = eval_games(bench, limit)
    stats = Stats()
    eps = bench.play([Spec(g, i, 0, 0, bench.cfg["train"]["max_steps"]) for i, g in enumerate(games)], stats, validate=True)
    out = {"n": len(eps), "wins": sum(e.won for e in eps), "steps": stats.model_steps, "env_errors": stats.env_errors,
           "valid_format": sum(s.valid for e in eps for s in e.steps) / max(1, stats.model_steps)}
    out["success"] = out["wins"] / out["n"]
    for split in bench.cfg["eval"]["splits"]:
        part = [e for e in eps if e.spec.game.split == split]
        out[split] = sum(e.won for e in part) / max(1, len(part))
    out["by_type"] = {}
    for t in TASK_TYPES:
        part = [e for e in eps if e.spec.game.task_type == t]
        out["by_type"][t] = [sum(e.won for e in part), len(part)]
    out["won"] = "".join("1" if e.won else "0" for e in eps)
    return out
