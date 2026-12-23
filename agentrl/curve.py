# -*- coding: utf-8 -*-
"""难度曲线与选起点（从半路起步的两种训练法用）。只用标准库。

参数一律从传进来的 ms（本次配置的 midstart 一节）读，默认是冻结值。

曲线：每种题型一条，记“离完成还剩几步标准动作时，模型几成能做对”。从头做单独记一格，排在最难的一头。
"""
import random

from .games import TASK_TYPES
from .protocol import MIDSTART, midstart_cap

SCRATCH = "scratch"


def pav_nonincreasing(values, weights):
    """加权保序回归：离完成越远越难，所以结果只降不升。"""
    blocks = []
    for v, w in zip(values, weights):
        blocks.append([v, w, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    out = []
    for v, _, n in blocks:
        out += [v] * n
    return out


class Curve:
    def __init__(self, cells=None):
        # {题型: {"1": [成功数, 次数], ..., "scratch": [...]}}，键用字符串，方便存成 JSON
        self.cells = {t: {} for t in TASK_TYPES}
        for t, d in (cells or {}).items():
            self.cells[t] = {str(k): [float(v[0]), float(v[1])] for k, v in d.items()}

    @classmethod
    def from_check(cls, counts, ms=MIDSTART):
        """用第一道检查的计数做初值；每格最多当 curve_prior_trials 条记录。"""
        cap = ms["curve_prior_trials"]
        cur = cls()
        for t, d in counts.items():
            for k, (s, n) in d.items():
                if n > 0:
                    f = min(1.0, cap / n)
                    cur.cells[t][str(k)] = [s * f, n * f]
        return cur

    def to_json(self):
        return {t: {k: list(v) for k, v in d.items()} for t, d in self.cells.items()}

    def add(self, task_type, key, wins, trials):
        c = self.cells[task_type].setdefault(str(key), [0.0, 0.0])
        c[0] += wins
        c[1] += trials

    def decay(self, ms=MIDSTART):
        """每次更新前把旧记录打折；次数降到 floor 就不再降，比例保持不变。"""
        factor, floor = ms["curve_decay"], ms["curve_floor"]
        for d in self.cells.values():
            for c in d.values():
                if c[1] <= floor:
                    continue
                f = max(factor, floor / c[1])
                c[0] *= f
                c[1] *= f

    def _fitted(self, task_type):
        d = self.cells[task_type]
        rs = sorted(int(k) for k in d if k != SCRATCH and d[k][1] > 0)
        keys = [str(r) for r in rs]
        if SCRATCH in d and d[SCRATCH][1] > 0:
            keys.append(SCRATCH)
        if not keys:
            return {}
        fit = pav_nonincreasing([d[k][0] / d[k][1] for k in keys], [d[k][1] for k in keys])
        return dict(zip(keys, fit))

    def scratch(self, task_type):
        """从头做的预计成功率；没有记录时返回 None。"""
        return self._fitted(task_type).get(SCRATCH)

    def at(self, task_type, r):
        """还剩 r 步时的预计成功率；没测过的位置按两边线性插值，两头取最近的一格。"""
        fit = self._fitted(task_type)
        pts = sorted((int(k), v) for k, v in fit.items() if k != SCRATCH)
        if not pts:
            return None
        if r <= pts[0][0]:
            return pts[0][1]
        for (r0, p0), (r1, p1) in zip(pts, pts[1:]):
            if r <= r1:
                return p0 + (p1 - p0) * (r - r0) / (r1 - r0)
        return pts[-1][1]

    def table(self):
        """每种题型一行，给日志和报告用。"""
        out = {}
        for t in TASK_TYPES:
            d = self.cells[t]
            fit = self._fitted(t)
            out[t] = {k: {"raw": round(d[k][0] / d[k][1], 3), "n": round(d[k][1], 1), "fit": round(fit[k], 3)}
                      for k in sorted(fit, key=lambda k: 99 if k == SCRATCH else int(k))}
        return out


class RetryBook:
    """错题本：最近一次没有全对的题。值是最近一次 8 条里做对几条。"""

    def __init__(self, items=None):
        self.items = {k: int(v) for k, v in (items or {}).items()}

    def record(self, gid, wins, size):
        if wins >= size:
            self.items.pop(gid, None)
        else:
            self.items[gid] = int(wins)

    def to_json(self):
        return dict(self.items)


def best_start(curve, game, ms=MIDSTART):
    """选预计成功率最接近一半的剩余步数；一样近时取离完成更远的。没有曲线时返回 None。"""
    best = None
    for r in range(1, game.length):
        p = curve.at(game.task_type, r)
        if p is None:
            return None
        key = (round(abs(p - ms["target"]), 6), -r)
        if best is None or key < best[0]:
            best = (key, r, p)
    return (best[1], best[2]) if best else None


def plan_group(game, curve, ms=MIDSTART):
    """单道题的安排（不含换题与至少四分之一从头的规则）。返回 dict(game, r, p, mode)。"""
    p = curve.scratch(game.task_type)
    if p is not None and p < ms["scratch_low"]:
        pick = best_start(curve, game, ms)
        if pick is not None:
            return {"game": game, "r": pick[0], "p": pick[1], "mode": "mid"}
    return {"game": game, "r": None, "p": p, "mode": "scratch"}


def plan_update(games, curve, book, by_id, rng: random.Random, ms=MIDSTART):
    """给一次更新的 16 道题定起点。返回安排列表和计数。"""
    plans, used = [], {g.gid for g in games}
    n_swap = 0
    for game in games:
        plan = plan_group(game, curve, ms)
        if plan["mode"] == "scratch" and plan["p"] is not None and plan["p"] > ms["scratch_high"]:
            pool = [gid for gid in sorted(book.items) if gid in by_id and gid not in used
                    and (curve.scratch(by_id[gid].task_type) or 0.0) >= ms["scratch_low"]]
            if pool:
                gid = rng.choice(pool)
                used.add(gid)
                plan = {"game": by_id[gid], "r": None, "p": curve.scratch(by_id[gid].task_type), "mode": "retry"}
                n_swap += 1
        plans.append(plan)
    short = ms["min_scratch_groups"] - sum(1 for p in plans if p["r"] is None)
    n_forced = 0
    if short > 0:
        mids = [i for i, p in enumerate(plans) if p["r"] is not None]
        for i in rng.sample(mids, min(short, len(mids))):
            g = plans[i]["game"]
            plans[i] = {"game": g, "r": None, "p": curve.scratch(g.task_type), "mode": "forced"}
            n_forced += 1
    return plans, {"swapped": n_swap, "forced_scratch": n_forced, "mid": sum(1 for p in plans if p["r"] is not None)}


def start_of(plan, max_steps, ms=MIDSTART):
    """把安排换成 (替它走几步, 步数上限)。"""
    if plan["r"] is None:
        return 0, max_steps
    return plan["game"].length - plan["r"], midstart_cap(plan["r"], ms)
