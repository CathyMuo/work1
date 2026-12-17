# -*- coding: utf-8 -*-
"""J1b 的税、收回比例、自助法与 T2 判据（指南第 15.6 节；W1-1217-05 实现；运行前写死，不得事后修改）。只用标准库。

记号与 k1probe/stats.py 相同（合并口径；主口径 strict_line EM，副口径 strict_line 包含式）：
  τ = acc(①) − acc(②)，ρ(X) = (acc(X) − acc(②)) / τ；①–④ 与 rbm25 的读取取自 J1a，所以 τ 与 J1a 相同。
  margin(X) = ρ(k2) − ρ(X)，X ∈ {sc, rbm25, iso, k2cat, k2free}。
自助法与第 11.4 节 (g) 逐位同一做法（同一种子、同一抽法：按数据集分层、同一题的两个骨干一起抽，B = 2000），
只是统计量多了 J1b 的臂与 margin；共有的统计量（τ、ρ(④)、随机税占比……）与 stats.bootstrap 的结果逐位相同（单测核对）。

判据（门槛只留 stats.EPS = 1e-9 的浮点容差）：
  T2-1 K2 收回        ρ(k2) ≥ 0.50，自助区间下界 ≥ 0.30，包含式 ρ(k2) > 0              （T1-4 的门槛，K1 换成 k2）
  T2-2 不是算力等     margin(X) ≥ 0.20 且包含式 margin(X) > 0，X 为 sc、rbm25、iso      （T1-5 的门槛；rs 换成 iso）
  T2-3 隔离起作用     margin(k2cat) ≥ 0.20 且包含式 > 0
  T2-4 符号连接起作用 margin(k2free) ≥ 0.20 且包含式 > 0
  T2-5 覆盖面（标记） k2 的覆盖率 ≥ 0.30（T0-K2 的门槛）；不满足只记 narrow，不改判定
判定：T2-1 或 T2-2 不满足 → k2_fail；否则 T2-3 不满足 → k2_not_isolation；否则 T2-4 不满足 → k2_join_not_needed；
否则 k2_pass。
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from k1probe import stats as st

J1A_ARMS = st.H1_ARMS                                   # c1 c2 c3 c4 rbm25：读取取自 J1a，不重跑
J1B_ARMS = ("k2", "k2cat", "k2free", "sc", "iso")
ARMS = J1A_ARMS + J1B_ARMS
K2_MIN_RHO = st.K1_MIN_RHO                              # 0.50
K2_MIN_RHO_LOWER = st.K1_MIN_RHO_LOWER                  # 0.30
K2_MIN_MARGIN = st.K1_MIN_MARGIN                        # 0.20
COVERAGE_MIN = 0.30                                     # 与 T0-K2 的 K2_JOIN_MIN 相同
T2_2_ARMS = ("sc", "rbm25", "iso")
MARGIN_ARMS = T2_2_ARMS + ("k2cat", "k2free")
BOOT_KEYS = (("tau", "random_share", "rho_c4", "rho_rbm25", "rho_k2", "rho_k2cat", "rho_k2free", "rho_sc", "rho_iso")
             + tuple(f"k2_minus_{x}" for x in MARGIN_ARMS))
CHECKS = ("T2_1_k2_recovers",) + tuple(f"T2_2_k2_minus_{x}" for x in T2_2_ARMS) + (
    "T2_3_k2_minus_k2cat", "T2_4_k2_minus_k2free", "T2_5_coverage")
VERDICTS = ("k2_pass", "k2_fail", "k2_not_isolation", "k2_join_not_needed")


def block(n: int, sums: Dict[str, float], metric: str) -> Dict[str, Optional[float]]:
    """st.block（十个臂）再加 margin(X) = ρ(k2) − ρ(X)。τ ≤ 0 时 ρ 与 margin 都是 None。"""
    out = st.block(n, sums, metric, ARMS)
    for x in MARGIN_ARMS:
        r, rx = out.get("rho_k2"), out.get(f"rho_{x}")
        out[f"k2_minus_{x}"] = (r - rx) if (r is not None and rx is not None) else None
    return out


def bootstrap(strata: Dict[str, List[Tuple[int, Dict[str, float]]]], metric: str = "em",
              keys: Sequence[str] = BOOT_KEYS, B: int = st.BOOT_B, seed: int = st.BOOT_SEED) -> Dict[str, dict]:
    """与 st.bootstrap 同一抽法（同一随机数序列），统计量用本模块的 block。未定义的一次记为 −∞。"""
    rng = random.Random(seed)
    names = sorted(strata)
    draws: Dict[str, List[float]] = {k: [] for k in keys}
    undefined = {k: 0 for k in keys}
    for _ in range(int(B)):
        n = 0
        acc: Dict[str, float] = {}
        for s in names:
            u = strata[s]
            L = len(u)
            for _ in range(L):
                k, d = u[rng.randrange(L)]
                n += k
                for key, v in d.items():
                    acc[key] = acc.get(key, 0.0) + v
        b = block(n, acc, metric)
        for k in keys:
            v = b.get(k)
            if v is None or not math.isfinite(v):
                undefined[k] += 1
                draws[k].append(-math.inf)
            else:
                draws[k].append(float(v))
    out = {}
    for k in keys:
        vals = sorted(draws[k])
        out[k] = {"lo": st._pct(vals, 0.025), "hi": st._pct(vals, 0.975), "n_undefined": undefined[k], "B": int(B)}
    return out


def t2_checks(em: Dict[str, Optional[float]], ct: Dict[str, Optional[float]], rho_k2_lower: Optional[float],
              coverage: Optional[float]) -> Dict[str, bool]:
    c = {"T2_1_k2_recovers": st._ge(em.get("rho_k2"), K2_MIN_RHO) and st._ge(rho_k2_lower, K2_MIN_RHO_LOWER)
         and st._pos(ct.get("rho_k2"))}
    for x in T2_2_ARMS:
        c[f"T2_2_k2_minus_{x}"] = st._ge(em.get(f"k2_minus_{x}"), K2_MIN_MARGIN) and st._pos(ct.get(f"k2_minus_{x}"))
    c["T2_3_k2_minus_k2cat"] = st._ge(em.get("k2_minus_k2cat"), K2_MIN_MARGIN) and st._pos(ct.get("k2_minus_k2cat"))
    c["T2_4_k2_minus_k2free"] = st._ge(em.get("k2_minus_k2free"), K2_MIN_MARGIN) and st._pos(ct.get("k2_minus_k2free"))
    c["T2_5_coverage"] = coverage is not None and math.isfinite(coverage) and coverage >= COVERAGE_MIN - st.EPS
    return c


def t2_verdict(c: Dict[str, bool]) -> Dict[str, object]:
    t21 = c["T2_1_k2_recovers"]
    t22 = all(c[f"T2_2_k2_minus_{x}"] for x in T2_2_ARMS)
    if not (t21 and t22):
        v = "k2_fail"                    # K2 出局；K1 已出局，方法线收尾（15.8）
    elif not c["T2_3_k2_minus_k2cat"]:
        v = "k2_not_isolation"           # 隔离不是机理；按 k2_fail 处理（15.8）
    elif not c["T2_4_k2_minus_k2free"]:
        v = "k2_join_not_needed"         # 读取器自由组合与程序连接相当（15.8）
    else:
        v = "k2_pass"
    return {"verdict": v, "narrow": not c["T2_5_coverage"], "T2_1": t21, "T2_2": t22}


def sc_k_rule(cost_k2: Optional[float], cost_sc5: Optional[float], k0: int = 5, k_max: int = 20) -> Optional[int]:
    """15.5 (b)：k2 的计划与抽取每题的平均代价不超过 sc 的 5 行时 k = 5，否则 k = min(20, ⌈5 × cost_k2 / cost_sc5⌉)。
    代价取 GPU 秒或 token 数（W1-1217-05：两种各算一次，取较大的 k）。缺数时返回 None。"""
    if cost_k2 is None or cost_sc5 is None or not cost_sc5 > 0 or not math.isfinite(cost_k2):
        return None
    if cost_k2 <= cost_sc5:
        return k0
    return int(min(k_max, math.ceil(k0 * cost_k2 / cost_sc5 - 1e-12)))
