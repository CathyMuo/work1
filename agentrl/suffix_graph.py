"""案二的纯 CPU 图、候选及付费查询。输入的状态和动作只留在内存。"""
from collections import defaultdict, deque
from dataclasses import dataclass
from heapq import heappop, heappush
import random

from .credit import _normalize
from .protocol import TRAIN

# 专门的终点，避免与环境观测字符串混用。
GOAL = None
GAMMA = TRAIN["graph_gamma"]
REWARD = TRAIN["success_reward"]
PENALTY = TRAIN["invalid_action_penalty"]
CANDIDATES = 3
EXTRA_LENGTH = 2
# GraphGPO 的原图保留其原始哨兵。限时的各臂共享一个超过步限的哨兵，
# 避免图合并后的短距离让不可达行反而比已证的较长路径得分高。
UNREACHABLE = TRAIN["max_steps"] + 1


@dataclass(frozen=True)
class Row:
    replica: int
    after: int
    before: tuple
    following: tuple
    action: str
    valid: bool
    remaining: int

    @property
    def anchor(self):
        return self.before[0]


@dataclass(frozen=True)
class Suffix:
    actions: tuple
    destinations: tuple
    sources: tuple

    @property
    def length(self):
        return len(self.actions)


@dataclass(frozen=True)
class Replay:
    status: str
    steps: int
    first_divergence: int | None = None
    actual_length: int | None = None
    reason: str | None = None


def graph_keys(row, level):
    before, after = row.before[level], row.following[level]
    return (before, row.following[0]) if row.following[0] is GOAL else (before, after)


class Graph:
    def __init__(self, rows, level=0):
        edges = defaultdict(dict)
        reverse = defaultdict(set)
        for row in rows:
            a, b = graph_keys(row, level)
            source = (row.replica, row.after)
            edge = (row.action, b)
            edges[a][edge] = min(edges[a].get(edge, source), source)
            reverse[b].add(a)
        self.edges = edges
        self.dist = {GOAL: 0}
        queue = deque([GOAL])
        while queue:
            v = queue.popleft()
            for u in reverse[v]:
                if u not in self.dist:
                    self.dist[u] = self.dist[v] + 1
                    queue.append(u)
        self.far = max(self.dist.values()) + 1

    def shortest(self, start, remaining, limit=None):
        """精确取步限内不同动作串的前几条无环路径，保留一条确定的来源。"""
        if start is GOAL or self.dist.get(start, remaining + 1) > remaining:
            return ()
        if limit is None:
            limit = CANDIDATES
        end_bound = min(remaining, self.dist[start] + EXTRA_LENGTH)
        paths, seen_actions, pending = [], set(), []
        counter = 0
        heappush(pending, (self.dist[start], (), (), counter, start, frozenset((start,)), ()))
        while pending and len(paths) < limit:
            _, actions, sources, _, node, visited, destinations = heappop(pending)
            if node is GOAL:
                if actions not in seen_actions:
                    seen_actions.add(actions)
                    paths.append(Suffix(actions, destinations, sources))
                continue
            next_length = len(actions) + 1
            for (action, neighbor), source in self.edges.get(node, {}).items():
                estimate = next_length + self.dist.get(neighbor, end_bound + 1)
                if neighbor in visited or estimate > end_bound:
                    continue
                counter += 1
                heappush(pending, (estimate, actions + (action,), sources + (source,), counter,
                                  neighbor, visited | {neighbor}, destinations + (neighbor,)))
        return tuple(paths)

    def supports(self, start, actions, remaining):
        """这个拆键图能在同一动作串下到达成功节点。"""
        if len(actions) > remaining:
            return False
        nodes = {start}
        for action in actions:
            nodes = {dest for node in nodes for a, dest in self.edges.get(node, {}) if a == action}
            if not nodes:
                return False
        return GOAL in nodes


def score(distance, valid):
    return REWARD * GAMMA ** distance - (0 if valid else PENALTY)


@dataclass
class Pool:
    rows: tuple
    own: tuple
    candidates: tuple
    keys_to_rows: dict
    graph: Graph
    history_graphs: tuple
    base_distances: dict


def candidate_pool(rows, traces):
    graph = Graph(rows)
    history_graphs = (Graph(rows, 1), Graph(rows, 2))
    keys_to_rows = defaultdict(list)
    cache = {}
    own, candidates = [], []
    distances = {k: [] for k in ("original_graph", "time_only", "history_two", "history_full", "own_only")}
    for i, row in enumerate(rows):
        keys_to_rows[row.anchor].append(i)
        episode = traces[row.replica]
        own_actions = episode.actions[row.after:] if episode.won else None
        own.append(len(own_actions) if own_actions is not None else None)
        after = row.following[0]
        if after not in cache:
            cache[after] = graph.shortest(after, TRAIN["max_steps"])
        candidates.append(tuple(path for path in cache[after]
                                if path.length <= row.remaining and path.actions != own_actions))
        d = graph.dist.get(after)
        distances["original_graph"].append(graph.far if d is None else d)
        distances["time_only"].append(UNREACHABLE if d is None or d > row.remaining else d)
        distances["own_only"].append(UNREACHABLE if own[-1] is None else own[-1])
        for level, (name, variant) in enumerate(zip(("history_two", "history_full"), history_graphs), 1):
            d = variant.dist.get(graph_keys(row, level)[1])
            distances[name].append(UNREACHABLE if d is None or d > row.remaining else d)
    return Pool(tuple(rows), tuple(own), tuple(candidates), dict(keys_to_rows), graph, history_graphs, distances)


def current_distance(pool, row_index, known, dropped=(), verified_only=False):
    options = []
    if pool.own[row_index] is not None:
        options.append(pool.own[row_index])
    for j, candidate in enumerate(pool.candidates[row_index]):
        if j in dropped:
            continue
        result = known.get((row_index, j))
        if result is not None and result.status == "success":
            options.append(result.actual_length)
        elif not verified_only and (result is None or result.status == "unknown"):
            options.append(candidate.length)
    return min(options, default=UNREACHABLE)


def advantages(pool, distances):
    return _normalize([score(d, r.valid) for d, r in zip(distances, pool.rows)],
                      [r.anchor for r in pool.rows], False)


class PriorityQueue:
    """同出发键内的变化只会影响该键的竞争行。"""
    def __init__(self, pools, known):
        self.pools = pools
        self.known = known
        self.heap = []
        self.version = defaultdict(int)
        for group, pool in enumerate(pools):
            for anchor in pool.keys_to_rows:
                self.refresh(group, anchor)

    def refresh(self, group, anchor):
        pool = self.pools[group]
        indices = pool.keys_to_rows[anchor]
        known = self.known[group]
        self.version[(group, anchor)] += 1
        version = self.version[(group, anchor)]
        distances = [current_distance(pool, i, known) for i in indices]
        raw = [score(d, pool.rows[i].valid) for i, d in zip(indices, distances)]
        same_key = [None] * len(indices)
        original = _normalize(raw, same_key, False)
        for pos, i in enumerate(indices):
            proofs = ([pool.own[i]] if pool.own[i] is not None else []) + [
                r.actual_length for j in range(len(pool.candidates[i]))
                if (r := known.get((i, j))) is not None and r.status == "success"]
            if proofs and min(proofs) <= distances[pos]:
                continue
            layer = [j for j, c in enumerate(pool.candidates[i])
                     if c.length == distances[pos] and ((i, j) not in known or known[i, j].status == "unknown")]
            pending = [j for j in layer if (i, j) not in known]
            if not pending:
                continue
            j = min(pending, key=lambda j: (pool.candidates[i][j].length, j))
            without = current_distance(pool, i, known, dropped=pending)
            modified = raw.copy()
            modified[pos] = score(without, pool.rows[i].valid)
            changed = sum(abs(a - b) for a, b in zip(original, _normalize(modified, same_key, False)))
            cost = pool.rows[i].after + pool.candidates[i][j].length
            heappush(self.heap, (-changed/cost, cost, group, i, j, version))

    def pop(self, remaining):
        while self.heap:
            _, cost, group, i, j, version = heappop(self.heap)
            row = self.pools[group].rows[i]
            if cost <= remaining and self.version[(group, row.anchor)] == version:
                return group, i, j
        return None


def paid_queries(pools, answers, budget, method, seed):
    """统一参考库只在付费查询时给出结果，包含提前成功和异常的实付步数。"""
    known = [{} for _ in pools]
    counts = defaultdict(int)
    if method == "impact":
        queue = PriorityQueue(pools, known)
    else:
        order = [(group, i, j) for group, pool in enumerate(pools)
                 for i, paths in enumerate(pool.candidates) for j in range(len(paths))]
        if method == "random":
            random.Random(seed).shuffle(order)
        elif method == "shortest":
            order.sort(key=lambda x: pools[x[0]].candidates[x[1]][x[2]].length)
        elif method == "reward":
            order.sort(key=lambda x: -score(pools[x[0]].base_distances["original_graph"][x[1]],
                                             pools[x[0]].rows[x[1]].valid))
        else:
            raise ValueError("未知查询规则")
        queue = iter(order)
    total = 0
    while True:
        key = queue.pop(budget - total) if method == "impact" else next(queue, None)
        if key is None:
            break
        group, i, j = key
        pool = pools[group]
        row, path = pool.rows[i], pool.candidates[i][j]
        if row.after + path.length > budget - total:
            continue
        result = answers[group][i, j]
        if not 0 <= result.steps <= row.after + path.length:
            raise ValueError("查询结果计费超出上限")
        known[group][i, j] = result
        total += result.steps
        counts[result.status] += 1
        if method == "impact":
            queue.refresh(group, row.anchor)
    return known, dict(extra_env_steps=total, resets=sum(counts.values()),
                       queries=sum(counts.values()), success=counts["success"],
                       failure=counts["failure"], unknown=counts["unknown"])


def count_retention(pool, answers, distances, method, queried=None):
    """以到达行为单位，要求用于最短距离的候选有同长的实证真捷径。"""
    eligible = retained = 0
    for i, paths in enumerate(pool.candidates):
        proofs = [(j, cert) for j in range(len(paths))
                  if (cert := answers[i, j]).status == "success"
                  and (pool.own[i] is None or cert.actual_length < pool.own[i])]
        if not proofs:
            continue
        eligible += 1
        for j, cert in proofs:
            if distances[i] != cert.actual_length:
                continue
            if method == "own_only":
                continue
            if method in ("history_two", "history_full"):
                level = 1 if method == "history_two" else 2
                graph = pool.history_graphs[level - 1]
                row = pool.rows[i]
                if not graph.supports(graph_keys(row, level)[1],
                                      paths[j].actions[:cert.actual_length], row.remaining):
                    continue
            if queried is None and method in ("original_graph", "time_only") and cert.actual_length != paths[j].length:
                continue
            if queried is not None and (i, j) not in queried and (
                    method == "verified_only" or cert.actual_length != paths[j].length):
                continue
            retained += 1
            break
    return eligible, retained
