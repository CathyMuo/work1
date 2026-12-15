# -*- coding: utf-8 -*-
"""按题聚类、按数据集分层的自助法，D1 与 D2 的判据（指南第 12.4、12.5 节，运行前写死，不得事后修改）。只用标准库。

自助法：在每个数据集内按题有放回地抽（同一题的两个骨干一起抽），B = 2000 次，种子 20261216；百分位区间取排序后
第 ceil(0.025·B) 与 ceil(0.975·B) 个值（与第 11.4 节同一写法）。某次重抽统计量无定义时记为 −∞（只会压低下界）。
所有差值以百分点计，分母为非路由题次。

D1（同一份 0a 草稿，只换检索器）：Δ_C = P(C_E5 取全) − P(C_BM25 取全)
  通过 ⇔ Δ_C ≥ +5.0，95% 区间下界 > 0，且至少 2 个数据集的 Δ_C > 0。
  实现检查（不过只停下，不算否定）：BM25 重查的 P0 或池与 0a 记录不符的题次 ≤ 1%；
  E5 问题检索前 100 里至少一个金标页的比例 ≥ BM25 的一半。
D2（各检索器用自己的草稿）：
  B_r = Single_r、Iter1_r、Pool_r 中合并 EM 最高的一个（并列按 Iter1、Pool、Single 的顺序取）；
  Sel_r = (1/N) Σ 1[C_r 取全] × (EM(PG_r) − EM(B_r))；SelNet_r 同上，把 B_r 换成 RS_r；ΔSel = Sel_E5 − Sel_BM25。
  D2-1 Δ_C ≥ +5.0 且下界 > 0；D2-2 Sel_E5 ≥ +5.0；D2-3 ΔSel ≥ +2.0、下界 > 0、至少 2 个数据集 > 0；
  D2-4 SelNet_E5 ≥ 0.5 × Sel_E5；同向：包含式下 Sel_E5 > 0 且 ΔSel > 0（B_r 沿用 EM 选出的同一个臂）。
  全部满足才算 H-N2 成立。
门槛比较留 1e-9 的浮点容差（只消除浮点误差，不改变门槛）。
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# ================================================================ 预先登记的数值（指南第 12 节，不得事后修改）
BOOT_B = 2000
BOOT_SEED = 20261216
EPS = 1e-9

D1_MIN_DELTA_PP = 5.0          # D1：Δ_C ≥ +5.0 个百分点
MIN_POSITIVE_DATASETS = 2      # D1、D2-3：至少 2 个数据集为正
MAX_REPLAY_MISMATCH = 0.01     # D1 实现检查：BM25 重查与 0a 不符的题次 ≤ 1%
E5_FLOOR_RATIO = 0.5           # D1 实现检查：E5 问题前 100 至少一个金标页的比例 ≥ BM25 的一半

D2_MIN_DELTA_C_PP = 5.0        # D2-1
D2_MIN_SEL_PP = 5.0            # D2-2
D2_MIN_DELTA_SEL_PP = 2.0      # D2-3
D2_MIN_NET_RATIO = 0.5         # D2-4：SelNet_E5 ≥ 0.5 × Sel_E5

BASE_ARMS = ("iter1", "pool", "single")     # B_r 的候选，也是并列时的取用顺序


# ================================================================ 比较
def ge(x: Optional[float], t: float) -> bool:
    return x is not None and math.isfinite(x) and x >= t - EPS


def le(x: Optional[float], t: float) -> bool:
    return x is not None and math.isfinite(x) and x <= t + EPS


def pos(x: Optional[float]) -> bool:
    return x is not None and math.isfinite(x) and x > EPS


# ================================================================ 自助法
def _pct(vals: List[float], q: float) -> float:
    k = max(1, int(math.ceil(q * len(vals))))
    return vals[k - 1]


def cluster_sums(rows: Sequence[Mapping[str, float]], key: Callable[[Mapping], Tuple[str, str]]
                 ) -> Dict[str, List[Dict[str, float]]]:
    """把逐行的值按题聚类：key(行) = (数据集, 题号)。返回 数据集 → [每题的各值之和]（按题号首次出现的顺序）。"""
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for r in rows:
        ds, q = key(r)
        d = out.setdefault(ds, {}).setdefault(q, {})
        for k, v in r.items():
            if isinstance(v, (int, float)):            # 布尔值按 0 / 1 计；字符串（题号等）不计
                d[k] = d.get(k, 0.0) + float(v)
    return {ds: list(qs.values()) for ds, qs in out.items()}


def total(strata: Mapping[str, Sequence[Mapping[str, float]]], names: Optional[Sequence[str]] = None
          ) -> Dict[str, float]:
    s: Dict[str, float] = {}
    for ds in (names if names is not None else sorted(strata)):
        for u in strata.get(ds, []):
            for k, v in u.items():
                s[k] = s.get(k, 0.0) + v
    return s


def bootstrap(strata: Mapping[str, Sequence[Mapping[str, float]]],
              stats: Mapping[str, Callable[[Mapping[str, float]], Optional[float]]],
              B: int = BOOT_B, seed: int = BOOT_SEED) -> Dict[str, dict]:
    """strata：数据集 → 各题的值之和。stats：名字 → 由（重抽后的）总和算统计量的函数。
    返回每个统计量的 {lo, hi, n_undefined, B}。数据集按名字排序依次抽，每个数据集抽与原来同样多的题。"""
    names = sorted(strata)
    keys = sorted({k for ds in names for u in strata[ds] for k in u})
    vecs = {ds: [tuple(float(u.get(k, 0.0)) for k in keys) for u in strata[ds]] for ds in names}
    rng = random.Random(seed)
    draws: Dict[str, List[float]] = {s: [] for s in stats}
    undefined = {s: 0 for s in stats}
    K = len(keys)
    for _ in range(int(B)):
        acc = [0.0] * K
        for ds in names:
            u = vecs[ds]
            L = len(u)
            for _ in range(L):
                v = u[rng.randrange(L)]
                for j in range(K):
                    acc[j] += v[j]
        tot = dict(zip(keys, acc))
        for s, fn in stats.items():
            x = fn(tot)
            if x is None or not math.isfinite(x):
                undefined[s] += 1
                draws[s].append(-math.inf)
            else:
                draws[s].append(float(x))
    out = {}
    for s in stats:
        vals = sorted(draws[s])
        out[s] = {"lo": _pct(vals, 0.025), "hi": _pct(vals, 0.975), "n_undefined": undefined[s], "B": int(B)}
    return out


def diff_pp(a: str, b: str, n: str = "n") -> Callable[[Mapping[str, float]], Optional[float]]:
    """统计量 100 × (Σa − Σb) / Σn（分母为 0 时无定义）。"""
    def fn(t: Mapping[str, float]) -> Optional[float]:
        d = t.get(n, 0.0)
        return 100.0 * (t.get(a, 0.0) - t.get(b, 0.0)) / d if d else None
    return fn


def mean_pp(a: str, n: str = "n") -> Callable[[Mapping[str, float]], Optional[float]]:
    def fn(t: Mapping[str, float]) -> Optional[float]:
        d = t.get(n, 0.0)
        return 100.0 * t.get(a, 0.0) / d if d else None
    return fn


def per_dataset(strata: Mapping[str, Sequence[Mapping[str, float]]],
                fn: Callable[[Mapping[str, float]], Optional[float]]) -> Dict[str, Optional[float]]:
    return {ds: fn(total(strata, [ds])) for ds in sorted(strata)}


def n_positive(per_ds: Mapping[str, Optional[float]]) -> int:
    return sum(1 for v in per_ds.values() if pos(v))


# ================================================================ D1
def d1_checks(delta_pp: Optional[float], lower: Optional[float], per_ds: Mapping[str, Optional[float]]) -> dict:
    return {"D1_delta_ge_5": ge(delta_pp, D1_MIN_DELTA_PP), "D1_lower_gt_0": pos(lower),
            "D1_datasets_positive_ge_2": n_positive(per_ds) >= MIN_POSITIVE_DATASETS}


def d1_implementation(replay_mismatch_share: Optional[float], p_any_e5_q100: Optional[float],
                      p_any_bm25_q100: Optional[float]) -> dict:
    floor_ok = (p_any_e5_q100 is not None and p_any_bm25_q100 is not None
                and p_any_e5_q100 >= E5_FLOOR_RATIO * p_any_bm25_q100 - EPS)
    return {"bm25_replay_ok": le(replay_mismatch_share, MAX_REPLAY_MISMATCH), "e5_floor_ok": bool(floor_ok)}


# ================================================================ D2
def best_base(em_counts: Mapping[str, float]) -> str:
    """B_r：三个基线臂中合并 EM（计数）最高的一个；并列时按 Iter1、Pool、Single 的顺序取。"""
    best = BASE_ARMS[0]
    for a in BASE_ARMS[1:]:
        if em_counts[a] > em_counts[best] + EPS:
            best = a
    return best


def d2_checks(delta_c: Optional[float], delta_c_lower: Optional[float], sel_e5: Optional[float],
              dsel: Optional[float], dsel_lower: Optional[float], dsel_per_ds: Mapping[str, Optional[float]],
              selnet_e5: Optional[float], sel_e5_contain: Optional[float], dsel_contain: Optional[float]) -> dict:
    net_ok = (selnet_e5 is not None and sel_e5 is not None and math.isfinite(selnet_e5) and math.isfinite(sel_e5)
              and selnet_e5 >= D2_MIN_NET_RATIO * sel_e5 - EPS)
    return {
        "D2_1_delta_c_ge_5": ge(delta_c, D2_MIN_DELTA_C_PP), "D2_1_lower_gt_0": pos(delta_c_lower),
        "D2_2_sel_e5_ge_5": ge(sel_e5, D2_MIN_SEL_PP),
        "D2_3_delta_sel_ge_2": ge(dsel, D2_MIN_DELTA_SEL_PP), "D2_3_lower_gt_0": pos(dsel_lower),
        "D2_3_datasets_positive_ge_2": n_positive(dsel_per_ds) >= MIN_POSITIVE_DATASETS,
        "D2_4_net_ge_half": bool(net_ok),
        "same_direction_contain": pos(sel_e5_contain) and pos(dsel_contain),
    }


def all_pass(checks: Mapping[str, bool]) -> str:
    return "pass" if all(checks.values()) else "fail"
