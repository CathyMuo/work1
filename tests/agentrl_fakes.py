# -*- coding: utf-8 -*-
"""agentrl 单测用的假对象：假游戏、假环境池、假分词器、假引擎。都不需要 torch、verl、textworld。"""
import json
import os
import random
import re
import time

from agentrl import protocol
from agentrl.bench import Bench
from agentrl.common import read_json, write_json
from agentrl.games import GAME_FILE, TASK_TYPES, scan
from agentrl.rollout import Codec

EOS = 3


def walkthrough(task_type, k):
    obj, place = f"mug {k % 3 + 1}", f"desk {k % 4 + 1}"
    base = [f"go to cabinet {k % 5 + 1}", f"take {obj} from cabinet {k % 5 + 1}"]
    if "clean" in task_type:
        base += ["go to sinkbasin 1", f"clean {obj} with sinkbasin 1"]
    elif "heat" in task_type:
        base += ["go to microwave 1", f"heat {obj} with microwave 1"]
    elif "cool" in task_type:
        base += ["go to fridge 1", f"cool {obj} with fridge 1"]
    elif "light" in task_type:
        return base + ["go to desk 9", "use desklamp 1"]
    return base + [f"go to {place}", f"move {obj} to {place}"]


def make_data(root, per_type=4, valid=3):
    """写一份小数据，目录结构与字段同官方。返回题目列表。"""
    for split, n in (("train", per_type), ("valid_seen", valid), ("valid_unseen", valid)):
        for t in TASK_TYPES:
            for k in range(n):
                d = os.path.join(root, "json_2.1.1", split, f"{t}-Mug-None-Desk-{k}", f"trial_{k:03d}")
                os.makedirs(d)
                with open(os.path.join(d, GAME_FILE), "w", encoding="utf-8") as f:
                    json.dump({"walkthrough": walkthrough(t, k), "solvable": True, "grammar": "", "pddl_problem": "", "pddl_domain": ""}, f)
    return scan(os.path.join(root, "json_2.1.1"))[0]


class FakeGame:
    """按标准走法走才会前进；其余动作一律 “Nothing happens.”。可选动作里第一个是正确动作。"""

    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            self.plan = json.load(f)["walkthrough"]
        self.at = 0

    def _pack(self, obs):
        won = self.at >= len(self.plan)
        first = [] if won else [self.plan[self.at]]
        return obs, first + ["inventory", "look", "help"], won

    def reset(self):
        self.at = 0
        return self._pack("-= Welcome to TextWorld, ALFRED! =-\n\nYou are in the middle of a room.\n\nYour task is to: put a mug in desk.")

    def step(self, action):
        if action == "crash":
            raise ValueError("坏了")
        if action == "hang":
            time.sleep(60)
        if action == "die":
            os._exit(1)
        if self.at < len(self.plan) and action == self.plan[self.at]:
            self.at += 1
            verb, _, rest = action.partition(" ")
            obs = {"go": f"You arrive at {rest[3:]}. On it, you see nothing.", "take": f"You pick up the {rest.replace(' from ', ' from the ')}.",
                   "move": f"You move the {rest.replace(' to ', ' to the ')}."}.get(verb, f"You {verb} the {rest}.")
            return self._pack(obs)
        return self._pack("Nothing happens.")

    def close(self):
        pass


def open_game(path):
    return FakeGame(path)


class InlinePool:
    """与 EnvPool 接口相同，但在本进程里跑，单测更快。fail 是 {第几次 step: 说明}，用来模拟环境出错。"""

    def __init__(self, n=16, fail=None):
        self.n, self.games, self.out, self.n_step, self.fail = n, {}, {}, 0, fail or {}
        self.starts = []

    def start(self, slot, path, prefix=()):
        g = self.games[slot] = FakeGame(path)
        self.starts.append((path, tuple(prefix)))
        self.out[slot] = ("ok", [g.reset()] + [g.step(a) for a in prefix])

    def step(self, slot, action):
        self.n_step += 1
        if self.n_step in self.fail:
            self.out[slot] = ("err", self.fail[self.n_step])
        else:
            self.out[slot] = ("ok", self.games[slot].step(action))

    def collect(self):
        out, self.out = self.out, {}
        return out

    def close(self):
        pass


class CharTokenizer:
    """一个字符一个词元。"""

    def apply_chat_template(self, chat, add_generation_prompt, tokenize):
        assert add_generation_prompt and not tokenize and len(chat) == 1
        return "[user]" + chat[0]["content"] + "[assistant]"

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids if i != EOS)


ADMISSIBLE = re.compile(r"situation are: \[(.*?)\]\.", re.S)


def answer(action):
    return [ord(c) for c in f"<think>x</think><action>{action}</action>"] + [EOS]


class FakeEngine:
    """假模型：每一步以 skill 的概率走对。每次更新 skill 涨一点；随机数只由更新次数决定，评测与采样各用一条，续跑能逐步重现。"""

    def __init__(self, seed=0, skill=0.6, gain=0.03):
        self.seed, self.skill, self.gain = seed, skill, gain
        self.updates, self.awake, self.log = 0, False, []
        self.tok = CharTokenizer()
        self._reset()

    def _reset(self):
        self.rng = {v: random.Random(f"{self.seed}-{self.updates}-{v}") for v in (False, True)}

    def begin(self):
        self.awake = True

    def end(self):
        self.awake = False

    def generate(self, prompts, validate=False):
        assert self.awake
        out = []
        for ids in prompts:
            text = self.tok.decode(ids)
            first = ADMISSIBLE.search(text).group(1).split("\n")[0].strip().rstrip(",").strip("'")
            ids = answer(first if self.rng[validate].random() < self.skill else "dance")
            out.append((ids, [0.0] * len(ids)))
        return out

    def update(self, groups, credit, seed):
        self.end()
        self.log.append((credit, [[e.won for e in g] for g in groups]))
        self.updates += 1
        self.skill = min(0.99, self.skill + self.gain)
        self._reset()
        return {"check/prob_diff_mean": 0.001, "check/ref_gap_mean": 0.01 * self.updates, "actor/kl_loss": 0.0, "actor/grad_norm": 1.0,
                "train/entropy": 0.5, "perf/max_memory_allocated_gb": 1.0}

    def save(self, path):
        write_json(os.path.join(path, "fake.json"), {"skill": self.skill, "updates": self.updates})

    def load(self, path):
        d = read_json(os.path.join(path, "fake.json"))
        self.skill, self.updates = d["skill"], d["updates"]
        self._reset()

    def close(self):
        self.awake = False


SMALL = {"train.groups_per_update": 6, "train.group_size": 4, "train.max_steps": 12, "train.budget_updates": 6, "train.eval_every": 1,
         "train.max_prompt_length": 100000, "midstart.min_scratch_groups": 2}


def small_cfg(per_split, **extra):
    cfg = protocol.frozen(dict(SMALL, **extra))
    cfg["eval"]["n_games"] = {"valid_seen": per_split, "valid_unseen": per_split}
    return cfg


def fake_bench(cfg, games, data_root, engine=None, pool=None):
    engine = engine or FakeEngine()
    return Bench(cfg, engine, pool or InlinePool(24), Codec(engine.tok, cfg["train"]["max_prompt_length"], [EOS]), games, data_root)
