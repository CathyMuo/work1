# -*- coding: utf-8 -*-
"""把一批组整理成训练样本，并按两种办法记功劳。

记功劳直接调用收入的官方函数；这里只负责按官方的先后顺序把输入摆好：
整局回报放在每步最后一个词元上 → 无效动作扣 0.1（整局分和每步分都扣）→ 组内归一化。
scalar_advantages 是一份不依赖 torch 的对照实现，只用于自检和单测。
"""
import math
from types import SimpleNamespace

SUCCESS = "success"


def _objects(items):
    import numpy as np

    out = np.empty(len(items), dtype=object)
    for i, x in enumerate(items):
        out[i] = x
    return out


def rows_from_groups(groups, success_reward):
    """一步一行。返回 SimpleNamespace(non_tensor_batch=…, steps=[Step])，字段名与官方一致。"""
    import numpy as np

    steps, cols = [], {k: [] for k in ("uid", "traj_uid", "anchor_obs", "next_obs", "text_actions", "is_action_valid", "rewards", "episode_rewards")}
    for gi, group in enumerate(groups):
        for ei, ep in enumerate(group):
            total = success_reward if ep.won else 0.0
            for k, s in enumerate(ep.steps):
                last = ep.won and k == len(ep.steps) - 1
                steps.append(s)
                cols["uid"].append(f"g{gi:04d}")
                cols["traj_uid"].append(f"g{gi:04d}-t{ei:02d}")
                cols["anchor_obs"].append(s.state)
                cols["next_obs"].append(SUCCESS if last else s.next_state)
                cols["text_actions"].append(s.text)
                cols["is_action_valid"].append(bool(s.valid))
                cols["rewards"].append(success_reward if last else 0.0)
                cols["episode_rewards"].append(total)
    nt = {k: _objects(v) for k, v in cols.items()}
    nt["is_action_valid"] = np.array(cols["is_action_valid"], dtype=bool)
    nt["rewards"] = np.array(cols["rewards"], dtype=np.float32)
    nt["episode_rewards"] = np.array(cols["episode_rewards"], dtype=np.float32)
    nt["active_masks"] = np.ones(len(steps), dtype=bool)
    return SimpleNamespace(non_tensor_batch=nt, steps=steps)


def graph_step_returns(rows, gamma):
    """状态图上的每步回报 10 × γ^d，不含无效动作扣分。"""
    from .third_party.graphgpo import core_graph
    graphs = core_graph.ComplexGraph.from_data(rows)
    core_graph.ComplexGraph.Calculate_all_shortest_path(graphs)
    return core_graph.compute_graph_path_returns(rows, graphs, gamma, False)


def advantages(rows, response_mask, credit, train):
    """返回与 response_mask 同形状的优势（torch 张量）。credit 取 grpo 或 graph。"""
    import torch
    nt = rows.non_tensor_batch
    n, width = response_mask.shape
    last = response_mask.long().sum(-1) - 1
    token_rewards = torch.zeros((n, width), dtype=torch.float32)
    invalid = torch.tensor(1.0 - nt["is_action_valid"].astype(np.float32))
    pick = torch.arange(n)
    token_rewards[pick, last] = torch.tensor(nt["episode_rewards"]) - train["invalid_action_penalty"] * invalid
    if credit == "grpo":
        from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
        adv, _ = compute_grpo_outcome_advantage(token_level_rewards=token_rewards, response_mask=response_mask, index=nt["uid"], traj_index=nt["traj_uid"])
        return adv
    if credit != "graph":
        raise ValueError(credit)
    from .third_party.graphgpo import core_graph
    step_rewards = torch.tensor(graph_step_returns(rows, train["graph_gamma"]), dtype=torch.float32)
    step_rewards -= train["invalid_action_penalty"] * invalid
    adv, _ = core_graph.compute_graphgpo_outcome_advantage(
        token_level_rewards=token_rewards, step_rewards=step_rewards, response_mask=response_mask, anchor_obs=nt["anchor_obs"],
        index=nt["uid"], traj_index=nt["traj_uid"], step_advantage_w=train["graph_step_w"], episode_advantage_w=train["graph_episode_w"], mode="mean_std_norm")
    return adv


def _normalize(scores, keys, single_mean_zero, eps=1e-6):
    pools = {}
    for s, k in zip(scores, keys):
        pools.setdefault(k, []).append(s)
    stat = {}
    for k, v in pools.items():
        if len(v) == 1:
            stat[k] = (0.0 if single_mean_zero else v[0], 1.0)
        else:
            m = v[0] if all(x == v[0] for x in v) else math.fsum(v) / len(v)
            stat[k] = (m, math.sqrt(math.fsum((x - m) ** 2 for x in v) / (len(v) - 1)))
    return [(s - stat[k][0]) / (stat[k][1] + eps) for s, k in zip(scores, keys)]


def scalar_advantages(rows, credit, train):
    """每步一个数的优势，纯 Python 重写。最短路用广度优先（每条边都是 1 步），与官方的写法互相独立。"""
    nt = rows.non_tensor_batch
    pen = [0.0 if v else train["invalid_action_penalty"] for v in nt["is_action_valid"]]
    whole = _normalize([float(r) - p for r, p in zip(nt["episode_rewards"], pen)], list(nt["uid"]), True)
    if credit == "grpo":
        return whole
    dist = {}
    for uid in set(nt["uid"]):
        idx = [i for i in range(len(pen)) if nt["uid"][i] == uid]
        back, nodes = {}, {SUCCESS}
        for i in idx:
            a, b = nt["anchor_obs"][i], nt["next_obs"][i]
            back.setdefault(b, set()).add(a)
            nodes |= {a, b}
        d, frontier = {SUCCESS: 0}, [SUCCESS]
        while frontier:
            nxt = []
            for v in frontier:
                for u in back.get(v, ()):
                    if u not in d:
                        d[u] = d[v] + 1
                        nxt.append(u)
            frontier = nxt
        far = max(d.values()) + 1
        dist[uid] = {v: d.get(v, far) for v in nodes}
    ret = [10 * train["graph_gamma"] ** dist[nt["uid"][i]][nt["next_obs"][i]] - pen[i] for i in range(len(pen))]
    local = _normalize(ret, [(nt["uid"][i], nt["anchor_obs"][i]) for i in range(len(pen))], False)
    return [train["graph_step_w"] * a + train["graph_episode_w"] * b for a, b in zip(local, whole)]
