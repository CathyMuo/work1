# -*- coding: utf-8 -*-
"""税、收回比例、按题配对的分层自助法与 T1 判据（指南第 11.4 节 (g)，运行前写死，不得事后修改）。

记号（合并口径：三个数据集、两个骨干的全部（题, 骨干）放在一起）：
  acc(X)  臂 X 的准确率（百分数；主口径 strict_line EM，副口径 strict_line 包含式）
  τ       = acc(①) − acc(②)，① 只有金标段，② 金标 + 17 段难负例
  ρ(X)    = (acc(X) − acc(②)) / τ，臂 X 收回的税所占的比例（τ ≤ 0 时无定义）
  随机税占比 = (acc(①) − acc(③)) / τ，③ 金标 + 17 段随机段
自助法：在每个数据集内按题有放回地抽（同一题的两个骨干一起抽，保持配对），B = 2000 次，种子固定；
百分位区间取排序后第 ceil(0.025·B) 与 ceil(0.975·B) 个值。某次重抽 τ ≤ 0 时 ρ 记为 −∞（只会压低下界）。

J1a（指南第 14 节，W1-1217-02）只跑 H1_ARMS 五个单读臂，只判 T1-1 至 T1-3（h1_checks、h1_verdict）。
unit_sums、block、bootstrap 的 arms 参数默认是全部九个臂，此时结果与第 11.4 节逐位相同；门槛一个不改。
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

BOOT_B = 2000
BOOT_SEED = 20261215
EPS = 1e-9                    # 门槛比较的浮点容差（只消除浮点误差，不改变门槛）

TAX_MIN_PP = 5.0              # T1-1：τ ≥ 5 个百分点（且包含式 τ > 0）
POS_MAX_RECOVERY = 0.70       # T1-2：ρ(④ 金标置前) < 0.70（两种口径）
LEN_MAX_SHARE = 0.70          # T1-3：随机税占比 < 0.70（两种口径）
K1_MIN_RHO = 0.50             # T1-4：ρ(K1) ≥ 0.50，95% 区间下界 ≥ 0.30，包含式 ρ(K1) > 0
K1_MIN_RHO_LOWER = 0.30
K1_MIN_MARGIN = 0.20          # T1-5：ρ(K1) − ρ(X) ≥ 0.20（包含式 > 0），X ∈ {随机子集, 同调用数自洽, BM25 重排拼接}
MARGIN_ARMS = ("rs", "sc", "rbm25")

ARMS = ("c1", "c2", "c3", "c4", "rbm25", "k1", "rs", "iso", "sc")
H1_ARMS = ("c1", "c2", "c3", "c4", "rbm25")      # J1a（第 14 节）：只有单读臂；K1 的四个臂不跑
METRICS = ("em", "contain")
DIRECTION_METRICS = ("em", "contain", "em_strict", "em_legacy")   # 实现检查：τ 在各计分口径下同号


def unit_sums(rows: Sequence[dict], metrics: Sequence[str] = DIRECTION_METRICS,
              arms: Sequence[str] = ARMS) -> Tuple[int, Dict[str, float]]:
    """一题（各骨干的行）的计数与各（臂, 口径）的对数之和。行的形状：{臂: {口径: 0/1}}。"""
    s: Dict[str, float] = {}
    for r in rows:
        for a in arms:
            for m in metrics:
                k = f"{a}.{m}"
                s[k] = s.get(k, 0.0) + float(r[a][m])
    return len(rows), s


def block(n: int, sums: Dict[str, float], metric: str, arms: Sequence[str] = ARMS) -> Dict[str, Optional[float]]:
    """由计数与和算出某口径的各臂准确率、τ、各臂 ρ、随机税占比与 ρ(K1) − ρ(X)。
    arms 不含 k1 时（J1a）不输出 k1_minus_*；arms 必须含 c1、c2、c3。"""
    margins = [x for x in MARGIN_ARMS if "k1" in arms and x in arms]
    out: Dict[str, Optional[float]] = {}
    if n <= 0:
        for a in arms:
            out[f"acc_{a}"] = None
            out[f"rho_{a}"] = None
        out.update(tau=None, random_share=None, **{f"k1_minus_{x}": None for x in margins})
        return out
    acc = {a: 100.0 * sums.get(f"{a}.{metric}", 0.0) / n for a in arms}
    for a in arms:
        out[f"acc_{a}"] = acc[a]
    tau = acc["c1"] - acc["c2"]
    out["tau"] = tau
    ok = tau > EPS
    for a in arms:
        out[f"rho_{a}"] = (acc[a] - acc["c2"]) / tau if ok else None
    out["random_share"] = (acc["c1"] - acc["c3"]) / tau if ok else None
    for x in margins:
        out[f"k1_minus_{x}"] = (out["rho_k1"] - out[f"rho_{x}"]) if ok else None
    return out


def aggregate(units: Sequence[Tuple[int, Dict[str, float]]]) -> Tuple[int, Dict[str, float]]:
    n, s = 0, {}
    for k, d in units:
        n += k
        for key, v in d.items():
            s[key] = s.get(key, 0.0) + v
    return n, s


def _pct(vals: List[float], q: float) -> float:
    k = max(1, int(math.ceil(q * len(vals))))
    return vals[k - 1]


BOOT_KEYS = ("tau", "rho_k1", "rho_c4", "random_share", "rho_iso", "k1_minus_rs", "k1_minus_sc", "k1_minus_rbm25")
H1_BOOT_KEYS = ("tau", "rho_c4", "random_share", "rho_rbm25")   # J1a：只报告区间，判定只看点估计（同第 11.4 节）


def bootstrap(strata: Dict[str, List[Tuple[int, Dict[str, float]]]], metric: str = "em",
              keys: Sequence[str] = BOOT_KEYS, B: int = BOOT_B, seed: int = BOOT_SEED,
              arms: Sequence[str] = ARMS) -> Dict[str, dict]:
    """strata：数据集 → 各题的 (计数, 和)。返回每个统计量的 {lo, hi, n_undefined, B}（未定义的一次记为 −∞）。"""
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
        st = block(n, acc, metric, arms)
        for k in keys:
            v = st.get(k)
            if v is None or not math.isfinite(v):
                undefined[k] += 1
                draws[k].append(-math.inf)
            else:
                draws[k].append(float(v))
    out = {}
    for k in keys:
        vals = sorted(draws[k])
        out[k] = {"lo": _pct(vals, 0.025), "hi": _pct(vals, 0.975), "n_undefined": undefined[k], "B": int(B)}
    return out


def _ge(x: Optional[float], t: float) -> bool:
    return x is not None and math.isfinite(x) and x >= t - EPS


def _lt(x: Optional[float], t: float) -> bool:
    return x is not None and math.isfinite(x) and x < t - EPS


def _pos(x: Optional[float]) -> bool:
    return x is not None and math.isfinite(x) and x > EPS


def direction_consistent(blocks: Dict[str, Dict[str, Optional[float]]]) -> bool:
    """实现检查：τ 在各计分口径下不得一正一负（任一对严格异号即为不一致）。"""
    signs = set()
    for m in DIRECTION_METRICS:
        t = blocks[m].get("tau")
        if t is None:
            continue
        if t > EPS:
            signs.add(1)
        elif t < -EPS:
            signs.add(-1)
    return len(signs) <= 1


def t1_checks(em: Dict[str, Optional[float]], ct: Dict[str, Optional[float]],
              k1_rho_lower: Optional[float]) -> Dict[str, bool]:
    """T1 的各条（主口径 strict_line EM 达到门槛；副口径包含式同向；“<” 类门槛两种口径都要满足）。"""
    checks = {
        "T1_1_tax": _ge(em.get("tau"), TAX_MIN_PP) and _pos(ct.get("tau")),
        "T1_2_not_position": _lt(em.get("rho_c4"), POS_MAX_RECOVERY) and _lt(ct.get("rho_c4"), POS_MAX_RECOVERY),
        "T1_3_not_length": _lt(em.get("random_share"), LEN_MAX_SHARE) and _lt(ct.get("random_share"), LEN_MAX_SHARE),
        "T1_4_k1_recovers": _ge(em.get("rho_k1"), K1_MIN_RHO) and _ge(k1_rho_lower, K1_MIN_RHO_LOWER)
        and _pos(ct.get("rho_k1")),
    }
    for x in MARGIN_ARMS:
        checks[f"T1_5_k1_minus_{x}"] = _ge(em.get(f"k1_minus_{x}"), K1_MIN_MARGIN) and _pos(ct.get(f"k1_minus_{x}"))
    return checks


def t1_verdict(checks: Dict[str, bool]) -> Dict[str, object]:
    h1 = checks["T1_1_tax"] and checks["T1_2_not_position"] and checks["T1_3_not_length"]
    k1 = h1 and checks["T1_4_k1_recovers"] and all(checks[f"T1_5_k1_minus_{x}"] for x in MARGIN_ARMS)
    if not h1:
        v = "h1_fail"            # K1、K2 同时出局；停止在本设定下找推理期方法（第 11.6 节）
    elif not k1:
        v = "k1_fail"            # K1 出局；K2 是否做 J1b 看 T0-K2（第 11.6 节）
    else:
        v = "k1_pass"            # K1 通过 T1；进入第 1 阶段还要 T0-K1 通过
    return {"H1": h1, "K1_structure": k1, "verdict": v}


# ================================================================ J1a（指南第 14 节，W1-1217-02）：只判 H1
H1_CHECKS = ("T1_1_tax", "T1_2_not_position", "T1_3_not_length")


def h1_checks(em: Dict[str, Optional[float]], ct: Dict[str, Optional[float]]) -> Dict[str, bool]:
    """T1-1 至 T1-3，条件与 t1_checks 的前三条逐字相同（门槛不改）；单测核对两者在同一输入上一致。"""
    return {
        "T1_1_tax": _ge(em.get("tau"), TAX_MIN_PP) and _pos(ct.get("tau")),
        "T1_2_not_position": _lt(em.get("rho_c4"), POS_MAX_RECOVERY) and _lt(ct.get("rho_c4"), POS_MAX_RECOVERY),
        "T1_3_not_length": _lt(em.get("random_share"), LEN_MAX_SHARE) and _lt(ct.get("random_share"), LEN_MAX_SHARE),
    }


def h1_verdict(checks: Dict[str, bool]) -> Dict[str, object]:
    h1 = all(checks[k] for k in H1_CHECKS)
    # h1_fail：K1、K2 同时出局（共享前提 H1），方法线收尾（第 14.6 节）；
    # h1_pass：只说明 H1 在 S1 下成立；K2 还要过查新与 J1b（另开任务，报用户批准）。K1 已由 T0-K1 出局，不随此改变
    return {"H1": h1, "verdict": "h1_pass" if h1 else "h1_fail", "not_run": ["T1_4", "T1_5"]}
