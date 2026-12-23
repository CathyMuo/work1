# -*- coding: utf-8 -*-
"""判定：读各次运行的结果，按事先写死的规则给结论。只读运行目录，只写 verdict.json。

用法：python -m agentrl.judge

分数：最后三次评测（274 道题）的平均成功率，单位百分点。
H = 从半路起步 − 扔掉重跑，D = 扔掉重跑 − 不管；两种记功劳办法各算一个，再取平均。
"""
import json
import math
import os

from . import protocol
from .common import read_json, read_jsonl, study_root, write_json
from .train import run_path

PAIRS = {"grpo": (1, 2, 3), "graph": (4, 5, 6)}          # 不管、扔掉重跑、从半路起步


def load_seed(seed):
    out = {}
    for arm in protocol.ARMS:
        path = run_path(arm, seed)
        done, info = read_json(os.path.join(path, "done.json")), read_json(os.path.join(path, "run.json"))
        if done is None:
            continue
        evals = read_jsonl(os.path.join(path, "evals.jsonl"))[-protocol.TRAIN["score_evals"]:]
        out[arm] = {"done": done, "hash": info["config_hash"], "memory": info["memory"], "model": info["model_id"], "evals": evals,
                    "accept": info.get("accept_check1"), "extend": read_json(os.path.join(path, "extend_done.json"))}
    return out


def diffs(scores):
    """scores: {训练法: 分数}。返回 H、D 以及分开两种记功劳办法的值。"""
    h = {k: scores[c] - scores[b] for k, (a, b, c) in PAIRS.items()}
    d = {k: scores[b] - scores[a] for k, (a, b, c) in PAIRS.items()}
    return {"H": sum(h.values()) / 2, "D": sum(d.values()) / 2, "H_by": h, "D_by": d}


def item_se(runs):
    """只算“换一批验证题”带来的标准误（按题配对），不含换训练种子的波动。"""
    def per_item(arm):
        rows = [e["won"] for e in runs[arm]["evals"]]
        return [sum(int(r[i]) for r in rows) / len(rows) for i in range(len(rows[0]))]
    v = {a: per_item(a) for a in runs}
    n = len(v[1])
    diff = [((v[3][i] - v[2][i]) + (v[6][i] - v[5][i])) / 2 for i in range(n)]
    m = sum(diff) / n
    return 100 * math.sqrt(sum((x - m) ** 2 for x in diff) / (n - 1) / n)


def first_pass(H, rule=protocol.JUDGE):
    return "STOP" if H < rule["stop_after_first"] else "RUN_SECOND_PASS"


def final(H, D, rule=protocol.JUDGE):
    if H >= rule["pass_gain"]:
        return "PASS" if D < rule["resample_useless"] else "USER_DECIDES"
    return "STOP"


MEANING = {
    "STOP": "停：从半路起步没有明显好过扔掉重跑",
    "RUN_SECOND_PASS": "继续：换种子跑第二遍",
    "PASS": "过线：同样步数下重跑没用、换起点有用",
    "USER_DECIDES": "由用户定：换起点有用，但扔掉重跑也有用，卖点只剩最高分",
}


def check_same(all_runs):
    """各次运行必须用同一套冻结参数、同一个模型、同一个总步数，否则判定作废。显存设置不同只提醒。返回 (问题, 提醒)。"""
    bad, notes = [], []
    flat = [(s, a, r) for s, runs in all_runs.items() for a, r in runs.items()]
    for key, get in (("冻结参数", lambda r: r["hash"]), ("模型", lambda r: r["model"]), ("总步数", lambda r: r["done"]["budget"]),
                     ("显存设置", lambda r: json.dumps(r["memory"], sort_keys=True))):
        seen = {}
        for s, a, r in flat:
            seen.setdefault(get(r), []).append(f"seed{s}/arm{a}")
        if len(seen) > 1:
            (notes if key == "显存设置" else bad).append(f"{key}不一致：{seen}")
    return bad, notes


def judge():
    all_runs = {s: load_seed(s) for s in protocol.SEEDS}
    bad, notes = check_same(all_runs)
    out = {"seeds": {}, "problems": bad, "notes": notes}
    for s, runs in all_runs.items():
        info = {"arms": {a: dict(r["done"]["score"], updates=r["done"]["updates"], steps=r["done"]["steps"], overshoot=r["done"]["overshoot"],
                                 prefix_steps=r["done"]["prefix_steps"], accept=r["accept"]) for a, r in runs.items()}}
        if set(runs) == set(protocol.ARMS):
            info.update(diffs({a: r["done"]["score"]["success"] for a, r in runs.items()}))
            info["H_unseen"] = diffs({a: r["done"]["score"]["valid_unseen"] for a, r in runs.items()})["H"]
            info["se_items"] = item_se(runs)
        ext = runs.get(protocol.EXTEND_ARM, {}).get("extend")
        if ext and ext["score"] and protocol.REFERENCE_ARM in runs:
            info["resample_full_updates"] = {"score": ext["score"]["success"], "steps": ext["steps"],
                                             "gain": ext["score"]["success"] - runs[protocol.REFERENCE_ARM]["done"]["score"]["success"]}
        out["seeds"][s] = info
    a, b = (out["seeds"][s] for s in protocol.SEEDS)
    if "H" not in a:
        out["verdict"], out["stage"] = "INCOMPLETE", "first"
    elif "H" not in b:
        out["verdict"], out["stage"] = first_pass(a["H"]), "first"
    else:
        out["H"], out["D"] = (a["H"] + b["H"]) / 2, (a["D"] + b["D"]) / 2
        out["verdict"], out["stage"] = final(out["H"], out["D"]), "final"
    if out["problems"]:
        out["verdict_if_ok"], out["verdict"] = out["verdict"], "INVALID"
    return out


def lines(v):
    """紧凑摘要，纯 ASCII。"""
    out = [f"JUDGE stage={v['stage']} verdict={v['verdict']}" + (f" (would be {v['verdict_if_ok']})" if "verdict_if_ok" in v else "")]
    for s, info in v["seeds"].items():
        for a, r in sorted(info["arms"].items()):
            out.append(f"  seed{s} arm{a} {protocol.ARMS[a]['name']:<14} all={r['success']:.2f} seen={r['valid_seen']:.2f} unseen={r['valid_unseen']:.2f} "
                       f"updates={r['updates']} steps={r['steps']} over={r['overshoot']} prefix={r['prefix_steps']}" + (" CHECK1_OVERRIDDEN" if r["accept"] else ""))
        if "H" in info:
            out.append(f"  seed{s} H={info['H']:+.2f} (grpo {info['H_by']['grpo']:+.2f}, graph {info['H_by']['graph']:+.2f}) D={info['D']:+.2f} "
                       f"(grpo {info['D_by']['grpo']:+.2f}, graph {info['D_by']['graph']:+.2f}) H_unseen={info['H_unseen']:+.2f} se_items={info['se_items']:.2f}")
        if "resample_full_updates" in info:
            x = info["resample_full_updates"]
            out.append(f"  seed{s} arm{protocol.EXTEND_ARM} at 75 updates: all={x['score']:.2f} steps={x['steps']} gain_over_arm{protocol.REFERENCE_ARM}={x['gain']:+.2f}")
    if "H" in v:
        out.append(f"  mean H={v['H']:+.2f} D={v['D']:+.2f}")
    j = protocol.JUDGE
    out.append(f"  rule: first pass stop if H<{j['stop_after_first']}; final PASS if H>={j['pass_gain']} and D<{j['resample_useless']}")
    return out


def main():
    v = judge()
    write_json(os.path.join(study_root(), "verdict.json"), v)
    print("\n".join(lines(v)))
    for name, key in (("问题", "problems"), ("提醒", "notes")):
        for p in v[key]:
            print(f"{name}：", p)
    if v["verdict"] in MEANING:
        print("结论：", MEANING[v["verdict"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
