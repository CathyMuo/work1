# -*- coding: utf-8 -*-
"""ALFWorld 题目清单：按文件名收集，读出标准走法，核对数据指纹，按种子排训练顺序。

数据包里没有 traj_data.json，alfworld 自带的目录扫描用不了，所以这里直接按文件名载入。
"""
import hashlib
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

TASK_TYPES = (
    "pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_two_obj_and_place",
)
SPLITS = ("train", "valid_seen", "valid_unseen")
GAME_FILE = "game.tw-pddl"
FINGERPRINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "alfworld_fingerprint.json")


@dataclass(frozen=True)
class Game:
    gid: str            # 例：train/pick_and_place_simple-Mug-None-Desk-308/trial_T2019...
    split: str
    task_type: str
    walkthrough: tuple  # 标准走法

    @property
    def length(self):
        return len(self.walkthrough)

    def path(self, data_root):
        return os.path.join(data_root, *self.gid.split("/"), GAME_FILE)

    def to_json(self):
        return {"gid": self.gid, "split": self.split, "task_type": self.task_type, "walkthrough": list(self.walkthrough)}

    @classmethod
    def from_json(cls, d):
        return cls(d["gid"], d["split"], d["task_type"], tuple(d["walkthrough"]))


def find_data_root(root):
    """root 可以是 json_2.1.1 本身，也可以是它的上一级。"""
    for cand in (root, os.path.join(root, "json_2.1.1")):
        if os.path.isdir(os.path.join(cand, "train")):
            return cand
    raise FileNotFoundError("数据目录里没有 train/，请检查 AGENTRL_ALFWORLD_DATA")


def list_ids(data_root, split):
    out = []
    base = os.path.join(data_root, split)
    for task_dir in sorted(os.listdir(base)):
        if task_dir.split("-")[0] not in TASK_TYPES:
            continue
        full = os.path.join(base, task_dir)
        for trial in sorted(os.listdir(full)):
            if os.path.isfile(os.path.join(full, trial, GAME_FILE)):
                out.append(f"{split}/{task_dir}/{trial}")
    return sorted(out)


def _read(data_root, gid):
    with open(os.path.join(data_root, *gid.split("/"), GAME_FILE), "rb") as f:
        raw = f.read()
    d = json.loads(raw)
    split, task_dir, _ = gid.split("/")
    game = Game(gid, split, task_dir.split("-")[0], tuple(d.get("walkthrough") or ()))
    return game, hashlib.sha256(raw).hexdigest(), bool(d.get("solvable"))


def scan(data_root, splits=SPLITS, workers=16):
    """逐个读游戏文件。返回 (题目列表, {gid: 文件散列}, 有问题的 gid)。"""
    ids = [g for s in splits for g in list_ids(data_root, s)]
    games, shas, bad = [], {}, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for game, sha, solvable in ex.map(lambda g: _read(data_root, g), ids):
            shas[game.gid] = sha
            if not solvable or not game.walkthrough:
                bad.append(game.gid)
                continue
            games.append(game)
    return games, shas, bad


def fingerprint(games, shas):
    """按“划分 × 题型”汇总：题数、标准走法总步数、（题号, 文件散列）清单的散列。"""
    groups = {}
    for g in games:
        groups.setdefault((g.split, g.task_type), []).append(g)
    out = {}
    for (split, task), items in groups.items():
        items.sort(key=lambda g: g.gid)
        body = "".join(f"{g.gid}\t{shas[g.gid]}\n" for g in items)
        out.setdefault(split, {})[task] = {
            "n": len(items), "steps": sum(g.length for g in items), "sha256": hashlib.sha256(body.encode()).hexdigest()}
    return out


def compare_fingerprint(got, want=None):
    """与官方数据包比对，返回不一致的说明列表（空列表表示完全一致）。"""
    if want is None:
        with open(FINGERPRINT, encoding="utf-8") as f:
            want = json.load(f)
    diff = []
    for split in SPLITS:
        for task in TASK_TYPES:
            a, b = got.get(split, {}).get(task), want.get(split, {}).get(task)
            if a == b:
                continue
            if a is None or b is None or a["n"] != b["n"]:
                diff.append(f"{split}/{task}: 题数 {a and a['n']}，应为 {b and b['n']}")
            elif a["steps"] != b["steps"]:
                diff.append(f"{split}/{task}: 标准走法总步数 {a['steps']}，应为 {b['steps']}")
            else:
                diff.append(f"{split}/{task}: 题数和步数一致，但文件内容不同")
    return diff


def load_index(data_root, cache_path):
    """读题目清单；第一次扫描后缓存到运行目录，之后直接读缓存。"""
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return [Game.from_json(json.loads(line)) for line in f]
    games, shas, bad = scan(data_root)
    if bad:
        raise RuntimeError(f"{len(bad)} 个游戏没有标准走法或标着不可解，例如 {bad[:3]}")
    diff = compare_fingerprint(fingerprint(games, shas))
    if diff:
        raise RuntimeError("ALFWorld 数据与官方 json_2.1.3_tw-pddl.zip 不一致：\n" + "\n".join(diff))
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = cache_path + f".{os.getpid()}.part"
    with open(tmp, "w", encoding="utf-8") as f:
        for g in games:
            f.write(json.dumps(g.to_json(), ensure_ascii=True) + "\n")
    os.replace(tmp, cache_path)
    return games


class GameQueue:
    """训练题的出场顺序：每轮把全部训练题按种子洗一遍，不放回地取。

    同一个种子的六种训练法拿到同一条顺序，比较时是成对的。
    """

    def __init__(self, games, seed, position=0):
        self.games = sorted(games, key=lambda g: g.gid)
        self.seed = int(seed)
        self.position = int(position)
        self._epoch = None
        self._order = None

    def _at(self, i):
        epoch, k = divmod(i, len(self.games))
        if epoch != self._epoch:
            order = list(range(len(self.games)))
            random.Random(f"queue-{self.seed}-{epoch}").shuffle(order)
            self._epoch, self._order = epoch, order
        return self.games[self._order[k]]

    def take(self, n):
        out = [self._at(self.position + i) for i in range(n)]
        self.position += n
        return out


def stratified(games, n_per_type, rng, exclude=()):
    """每种题型抽 n 道，返回 {题型: [题]}。"""
    ex = set(exclude)
    out = {}
    for t in TASK_TYPES:
        pool = sorted((g for g in games if g.task_type == t and g.gid not in ex), key=lambda g: g.gid)
        rng.shuffle(pool)
        out[t] = pool[:n_per_type]
    return out
