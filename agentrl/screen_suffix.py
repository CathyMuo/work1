"""从 #31 的既有 scratch 做案二首筛。只输出匿名聚合 JSON。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from importlib.metadata import PackageNotFoundError, version
from ipaddress import ip_address
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import socket
import sys
import time
import zlib

from . import games, protocol
from .common import ENV_DATA, study_root
from .envpool import EnvPool
from .rollout import Spec, _Live
from .suffix_graph import (CANDIDATES, EXTRA_LENGTH, GOAL, UNREACHABLE, Replay, Row, advantages, candidate_pool,
                           count_retention, current_distance, paid_queries)

SEED = 122605
SAMPLE = 16
QUERY_METHODS = ("impact", "random", "reward", "shortest")
CHEAP = ("time_only", "history_two", "history_full", "own_only")
CONTROLS = ("original_graph", *CHEAP, *QUERY_METHODS[1:], "verified_only")
RESAMPLES = 2000


class ScreenError(Exception):
    """只能放固定阶段和原因代码。"""
    def __init__(self, code):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Recorded:
    game: games.Game
    rep: int
    cap: int
    actions: tuple
    valid: tuple
    won: bool


@dataclass(frozen=True)
class Trace:
    actions: tuple
    won: bool
    snapshots: tuple


def read_object(path, label):
    try:
        with path.open(encoding="utf-8") as stream:
            obj = json.load(stream)
    except FileNotFoundError:
        raise ScreenError(f"missing_{label}") from None
    except (OSError, UnicodeError, ValueError):
        raise ScreenError(f"unreadable_{label}") from None
    if not isinstance(obj, dict):
        raise ScreenError(f"invalid_{label}")
    return obj


def read_scratch(check, expected_local=None):
    run = read_object(check / "run.json", "run")
    done = read_object(check / "done.json", "done")
    scratch = read_object(check / "part_scratch.json", "part_scratch")
    try:
        fingerprint = {k: run[k] for k in ("config_hash", "code", "model_id")}
        gates = done["gates"]
        mixed = gates["mixed"]
        cfg = run["config"]
        check_cfg = cfg["check1"]
        if (run["kind"] != "check1" or any(not re.fullmatch("[0-9a-f]{16}", f) for f in fingerprint.values())
                or protocol.config_hash(cfg) != fingerprint["config_hash"] or done["passed"] is not False
                or not all(type(v["pass"]) is bool for v in gates.values())
                or mixed["pass"] is not False or mixed["need"] != check_cfg["min_mixed"]
                or not 0 <= mixed["value"] < mixed["need"]
                or check_cfg["scratch_games"] != 128 or check_cfg["group_size"] != 8):
            raise ScreenError("wrong_check1_run")
        fields = ("max_steps", "history_length", "success_reward", "graph_gamma", "invalid_action_penalty")
        if any(cfg["train"][k] != protocol.TRAIN[k] for k in fields):
            raise ScreenError("wrong_graph_protocol")
    except (KeyError, TypeError, ValueError, AttributeError):
        raise ScreenError("invalid_check1_metadata") from None

    by_group = defaultdict(dict)
    path = check / "episodes" / "scratch.jsonl.gz"
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                gid, group, rep = row["gid"], row["group"], row["rep"]
                prefix, cap, won, n = (row[k] for k in ("prefix", "cap", "won", "n"))
                actions, valid = row["actions"], row["valid"]
                if not isinstance(gid, str):
                    raise ScreenError("invalid_scratch_row")
                parts = gid.split("/")
                if (len(parts) != 3 or parts[0] != "train" or
                        any(not p or p in (".", "..") or "\\" in p or "\x00" in p for p in parts) or
                        not parts[2].startswith("trial_")):
                    raise ScreenError("invalid_scratch_game_id")
                kind = parts[1].split("-", 1)[0]
                if (kind not in games.TASK_TYPES or any(type(i) is not int for i in (group, rep, prefix, cap, n))
                        or not 0 <= group < 128 or not 0 <= rep < 8 or rep in by_group[group]
                        or prefix != 0 or cap != 50 or type(won) is not bool or not 1 <= n <= cap
                        or (not won and n != cap)
                        or not isinstance(actions, list) or len(actions) != n
                        or any(not isinstance(a, str) for a in actions)
                        or not isinstance(valid, list) or len(valid) != n
                        or any(type(v) is not int or v not in (0, 1) for v in valid)):
                    raise ScreenError("invalid_scratch_row")
                game = games.Game(gid, "train", kind, ())
                by_group[group][rep] = Recorded(game, rep, cap, tuple(actions), tuple(valid), won)
    except FileNotFoundError:
        raise ScreenError("missing_scratch_actions") from None
    except (OSError, EOFError, UnicodeError, ValueError, KeyError, TypeError, zlib.error):
        raise ScreenError("unreadable_scratch_actions") from None

    if set(by_group) != set(range(128)) or any(set(reps) != set(range(8)) for reps in by_group.values()):
        raise ScreenError("incomplete_scratch_groups")
    groups = [tuple(by_group[g][r] for r in range(8)) for g in range(128)]
    game_ids = {g[0].game.gid for g in groups}
    wins = [sum(ep.won for ep in g) for g in groups]
    counts = Counter(wins)
    steps = sum(len(ep.actions) for g in groups for ep in g)
    invalid = sum(ep.valid.count(0) for g in groups for ep in g)
    n_mixed = 128 - counts[0] - counts[8]
    expected_summary = dict(groups=128, steps=steps, success=sum(wins)/1024, mixed=n_mixed/128,
                            all_fail=counts[0]/128, all_win=counts[8]/128, valid_format=1-invalid/steps)
    try:
        batch_stats = {k: scratch["stats"][k] for k in ("model_steps", "prefix_steps", "env_errors", "tokens")}
        shape_ok = len(game_ids) == 128 and all(len({ep.game.gid for ep in g}) == 1 for g in groups)
        verified = (shape_ok and n_mixed == 57 and wins == scratch["wins"]
                    and all(type(v) is int and v >= 0 for v in batch_stats.values())
                    and batch_stats["model_steps"] >= steps and batch_stats["prefix_steps"] == 0
                    and (batch_stats["env_errors"] > 0 or batch_stats["model_steps"] == steps)
                    and all(math.isclose(scratch["summary"][k], v, abs_tol=1e-12)
                            for k, v in expected_summary.items()))
    except (KeyError, TypeError, AttributeError):
        raise ScreenError("invalid_scratch_summary") from None
    if not verified:
        raise ScreenError("scratch_recount_mismatch")
    if expected_local is not None:
        expected = read_object(expected_local, "expected_local")
        actual = dict(run=fingerprint, batch_stats=batch_stats, mixed_gate={
            k: mixed[k] for k in ("value", "need", "pass")}, group_wins=wins,
            recount=expected_summary, win_histogram={str(i): counts[i] for i in range(9) if counts[i]})
        if expected.get("run") != fingerprint or any(
                name in expected and expected[name] != actual[name] for name in actual if name != "run"):
            raise ScreenError("expected_local_mismatch")
    # Q001 等匿名编号按旧 scratch 组序建立。校验按此顺序重建，与 #32 一致。
    mixed_groups = [g for g, won in zip(groups, wins) if 0 < won < 8]
    picked = random.Random(SEED).sample(mixed_groups, SAMPLE)
    return picked, dict(original_groups=128, available_mixed_groups=n_mixed,
                        excluded_all_win_groups=counts[8], excluded_all_fail_groups=counts[0],
                        source_self_consistent=True, source_expected_local_verified=expected_local is not None)


def verify_environment(data):
    if not data:
        raise ScreenError("missing_data_directory")
    try:
        if version("alfworld") != "0.4.2" or version("textworld") != "1.6.2":
            raise ScreenError("environment_version_mismatch")
    except PackageNotFoundError:
        raise ScreenError("missing_environment_package") from None
    try:
        root = games.find_data_root(data)
        entries, hashes, bad = games.scan(root, splits=("train",), workers=4)
        with open(games.FINGERPRINT, encoding="utf-8") as f:
            expected = json.load(f)["train"]
        matched = not bad and games.fingerprint(entries, hashes).get("train") == expected
    except (FileNotFoundError, NotADirectoryError):
        raise ScreenError("missing_data_directory") from None
    except (OSError, ValueError, KeyError, TypeError):
        raise ScreenError("unreadable_environment_data") from None
    if not matched:
        raise ScreenError("environment_data_fingerprint_mismatch")
    return root


def quiet_offline_game(path):
    """仅由 EnvPool 子进程调用，封住依赖日志并复用旧适配器。"""
    if not getattr(quiet_offline_game, "configured", False):
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

        def loopback(host):
            if host in ("localhost", b"localhost"):
                return True
            try:
                return ip_address(host.decode() if isinstance(host, bytes) else host).is_loopback
            except (ValueError, UnicodeError):
                return False

        def offline(event, args):
            if event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
                if args[0] is not None and not loopback(args[0]):
                    raise PermissionError("Offline screen")
            if event in ("socket.connect", "socket.sendto") and args[0].family in (socket.AF_INET, socket.AF_INET6):
                if not loopback(args[1][0]):
                    raise PermissionError("Offline screen")

        sys.addaudithook(offline)
        quiet_offline_game.configured = True
    from .alf_env import open_game
    return open_game(path)


class EnvironmentFailure(Exception):
    pass


class Session:
    def __init__(self, pool, root, ep):
        self.pool = pool
        self.steps = 0
        self.live = _Live(Spec(ep.game, 0, ep.rep, 0, ep.cap))
        self.pool.start(0, ep.game.path(root))
        self.latest = self._receive()[0]
        self.live.open([self.latest])

    def _receive(self):
        status, result = self.pool.collect()[0]
        if status != "ok":
            raise EnvironmentFailure
        return result

    def step(self, action):
        # 已提交给环境的一步即计费，包括报错的尝试。
        self.steps += 1
        self.pool.step(0, action)
        self.latest = self._receive()
        self.live.advance(action, *self.latest)
        return self.latest[2]

    def snapshot(self):
        obs, adm, won = self.latest
        return obs, tuple(sorted(adm)), won, self.live.state

    def keys(self, won=False):
        if won:
            return GOAL, GOAL, GOAL
        history = self.live.history
        key = self.live.state
        return key, (key, len(history), tuple(history[-2:])), (key, tuple(history))


def rebuild(pool, root, ep):
    session = None
    try:
        session = Session(pool, root, ep)
        snapshots, rows = [session.snapshot()], []
        won = False
        for i, action in enumerate(ep.actions, 1):
            before = session.keys()
            won = session.step(action)
            snapshots.append(session.snapshot())
            rows.append(Row(ep.rep, i, before, session.keys(won), action, bool(ep.valid[i-1]), ep.cap-i))
            if won and i != len(ep.actions):
                return "early_success", i, None, None
        if won != ep.won:
            return "changed_outcome", session.steps, None, None
        return "ok", session.steps, Trace(ep.actions, won, tuple(snapshots)), rows
    except (EnvironmentFailure, OSError, RuntimeError, ValueError, KeyError, AssertionError, TypeError):
        return "environment_error", session.steps if session else 0, None, None


def replay(pool, root, ep, trace, row, path):
    session = None
    first = None
    try:
        session = Session(pool, root, ep)
        if session.snapshot() != trace.snapshots[0]:
            return Replay("unknown", 0, reason="prefix_mismatch")
        for i, action in enumerate(trace.actions[:row.after], 1):
            session.step(action)
            if session.snapshot() != trace.snapshots[i]:
                return Replay("unknown", session.steps, reason="prefix_mismatch")
        for i, (action, expected) in enumerate(zip(path.actions, path.destinations), 1):
            won = session.step(action)
            actual = GOAL if won else session.live.state
            if actual != expected and first is None:
                first = i
            if won:
                return Replay("success", session.steps, first, i)
        return Replay("failure", session.steps, first)
    except (EnvironmentFailure, OSError, RuntimeError, ValueError, KeyError, AssertionError, TypeError):
        return Replay("unknown", session.steps if session else 0, first, reason="environment_error")


def compare_prefixes(traces):
    """同题的相同动作前缀应复现相同观测、合法动作及图键。"""
    mapping = {}
    for trace in traces:
        for i, snapshot in enumerate(trace.snapshots):
            prefix = trace.actions[:i]
            if prefix in mapping and mapping[prefix] != snapshot:
                return False
            mapping[prefix] = snapshot
    return True


def original_replays(pool, root, selected):
    out, counts = [], Counter()
    env_steps = 0
    for group in selected:
        traces, rows = [], []
        for ep in group:
            status, steps, trace, episode_rows = rebuild(pool, root, ep)
            counts[status] += 1
            env_steps += steps
            if status != "ok":
                return [], dict(counts), env_steps
            traces.append(trace)
            rows.extend(episode_rows)
        if not compare_prefixes(traces):
            counts["nondeterministic_original_prefix"] += 1
            return [], dict(counts), env_steps
        out.append((candidate_pool(rows, traces), traces))
    return out, dict(counts), env_steps


def reference_replays(pool, root, selected, rebuilt):
    answers = []
    costs, reasons, differences = Counter(), Counter(), Counter()
    lengths = Counter()
    for group, (paths, traces) in zip(selected, rebuilt):
        results = {}
        for i, candidates in enumerate(paths.candidates):
            row = paths.rows[i]
            for j, path in enumerate(candidates):
                result = replay(pool, root, group[row.replica], traces[row.replica], row, path)
                results[i, j] = result
                costs[result.status] += 1
                costs["env_steps"] += result.steps
                costs["resets"] += 1
                if result.reason is not None:
                    reasons[result.reason] += 1
                if result.status == "success":
                    lengths[result.actual_length] += 1
                    if result.first_divergence is not None:
                        costs["success_with_state_divergence"] += 1
                if result.first_divergence is not None and result.status == "failure":
                    differences[result.first_divergence] += 1
        answers.append(results)
    report = dict(success=costs["success"], true_failure=costs["failure"], unknown=costs["unknown"],
                  unknown_reasons=dict(reasons), env_steps=costs["env_steps"], resets=costs["resets"],
                  failed_first_divergence_suffix_step_histogram=dict(sorted(differences.items())),
                  success_with_state_divergence=costs["success_with_state_divergence"],
                  success_actual_suffix_length_histogram=dict(sorted(lengths.items())),
                  scope="within_remaining_steps_candidate_pool")
    return answers, report


def question_bootstrap(records, best, seed):
    rng = random.Random(seed)
    values = defaultdict(list)
    for _ in range(RESAMPLES):
        draw = rng.choices(records, k=len(records))
        denom = sum(a["denom"] for a in draw)
        exp = sum(a["errors"]["impact"] for a in draw)
        base = sum(a["errors"][best] for a in draw)
        total_eligible = sum(a["eligible"] for a in draw)
        if denom:
            values["impact_error"].append(exp/denom)
            values["time_only_error"].append(sum(a["errors"]["time_only"] for a in draw)/denom)
        if base:
            values["relative_error_reduction"].append(1-exp/base)
        if total_eligible:
            values["retention"].append(sum(a["retained"] for a in draw)/total_eligible)
    out = {}
    for key in ("impact_error", "time_only_error", "relative_error_reduction", "retention"):
        points = sorted(values[key])
        qs = []
        if points:
            for p in (.025, .975):
                i = p*(len(points)-1)
                lo = math.floor(i)
                frac = i-lo
                qs.append(points[lo] + frac*(points[math.ceil(i)]-points[lo]))
        out[key] = dict(valid=len(points), percentile_95=qs or None)
    return dict(draws=RESAMPLES, pairs="question", intervals=out)


def evaluate(pools, answers, budget, reference):
    comparisons = {}
    known = {}
    for name in QUERY_METHODS:
        known[name], comparisons[name] = paid_queries(pools, answers, budget, name, SEED)
    records = []
    for group, (pool, answer) in enumerate(zip(pools, answers)):
        gold = [current_distance(pool, i, answer, verified_only=True) for i in range(len(pool.rows))]
        truth = advantages(pool, gold)
        limited = advantages(pool, pool.base_distances["time_only"])
        denom = sum(abs(x)+abs(y) for x, y in zip(limited, truth))
        methods = dict(pool.base_distances)
        for name, results in known.items():
            methods[name] = [current_distance(pool, i, results[group]) for i in range(len(pool.rows))]
        methods["verified_only"] = [current_distance(pool, i, known["impact"][group], verified_only=True)
                                    for i in range(len(pool.rows))]
        methods["unlimited_reference"] = gold
        stats = {}
        for name, d in methods.items():
            adv = advantages(pool, d)
            error = sum(abs(x-y) for x, y in zip(adv, truth))
            flips = sum((x > 0) - (x < 0) != (y > 0) - (y < 0) for x, y in zip(adv, truth))
            method_known = known.get("impact" if name == "verified_only" else name)
            evidence = (answer if name == "unlimited_reference" else
                        method_known[group] if method_known is not None else None)
            eligible, retained = count_retention(pool, answer, d, name, evidence)
            stats[name] = dict(error=error, flips=flips, eligible=eligible, retained=retained)
        records.append(dict(denom=denom, errors={k: v["error"] for k, v in stats.items()},
                            eligible=stats["impact"]["eligible"], retained=stats["impact"]["retained"],
                            stats=stats))
    denom = sum(a["denom"] for a in records)
    metrics = {}
    for name in records[0]["stats"]:
        agg = {k: sum(a["stats"][name][k] for a in records) for k in ("error", "flips", "eligible", "retained")}
        metrics[name] = dict(**agg, normalized_error=agg["error"]/denom if denom else None,
                             retention=agg["retained"]/agg["eligible"] if agg["eligible"] else None)
        if name in comparisons or name == "verified_only":
            actual_name = "impact" if name == "verified_only" else name
            counts = comparisons[actual_name]
            total_candidates = reference["resets"]
            metrics[name].update(counts, unqueried=total_candidates-counts["queries"])
        else:
            metrics[name].update(extra_env_steps=reference["env_steps"] if name == "unlimited_reference" else 0)
    best = min(CONTROLS, key=lambda name: metrics[name]["error"])
    best_error = metrics[best]["error"]
    gain = 1 - metrics["impact"]["error"]/best_error if best_error else None
    retention = metrics["impact"]["retention"]
    reasons = []
    if reference["true_failure"] == 0:
        reasons.append("no_confirmed_non_timeout_failure")
    if denom == 0:
        reasons.append("zero_error_denominator")
    elif metrics["time_only"]["normalized_error"] < .05:
        reasons.append("time_only_error_below_5pct")
    if gain is None or gain < .25:
        reasons.append("relative_error_reduction_below_25pct_or_undefined")
    if retention is None or retention < .90:
        reasons.append("retention_below_90pct_or_undefined")
    return dict(status="stop" if reasons else "passes_cpu_screen", stop_reasons=reasons, methods=metrics,
                normalization_denominator=denom, strongest_baseline=best, relative_error_reduction=gain,
                bootstrap=question_bootstrap(records, best, SEED))


def audit(pool, root, selected, source):
    t = time.monotonic()
    cpu = time.process_time()
    summary = dict(schema="CHECK1_SUFFIX_SCREEN_V1", **source, sampled_groups=len(selected),
                   sample_seed=SEED, candidates_per_arrival=CANDIDATES,
                   max_above_shortest=EXTRA_LENGTH, time_limited_unreachable_distance=UNREACHABLE,
                   original_episode_count=sum(map(len, selected)))
    rebuilt, counts, steps = original_replays(pool, root, selected)
    summary.update(original=dict(replay_counts=counts, env_steps=steps))
    if not rebuilt:
        return dict(summary, status="original_replay_unverified")
    pools = [paths for paths, _ in rebuilt]
    orig_steps = sum(len(p.rows) for p in pools)
    summary.update(budget_env_steps=orig_steps//5, original_format_invalid_steps=sum(
        not row.valid for p in pools for row in p.rows), time_limit_removed_arrivals=sum(
        row.following[0] in p.graph.dist and p.graph.dist[row.following[0]] > row.remaining
        for p in pools for row in p.rows))
    original_done = time.monotonic()
    answers, reference = reference_replays(pool, root, selected, rebuilt)
    reference_done = time.monotonic()
    reference["certified_shortcut_arrivals"] = sum(
        len({i for (i, _), cert in results.items() if cert.status == "success"
             and (p.own[i] is None or cert.actual_length < p.own[i])})
        for p, results in zip(pools, answers))
    summary["reference"] = reference
    if reference["unknown"]:
        # 未知结果可能改变参考最短距离、归一化优势或真捷径分母。
        query_costs = {name: paid_queries(pools, answers, summary["budget_env_steps"], name, SEED)[1]
                       for name in QUERY_METHODS}
        summary.update(status="incomplete_reference", stop_reasons=["unknown_candidate_replay"],
                       unscored_queries=query_costs, normalization_denominator=None)
    else:
        summary.update(evaluate(pools, answers, summary["budget_env_steps"], reference))
    summary.update(timing_s=dict(original_wall=original_done-t, reference_wall=reference_done-original_done,
                                 evaluation_wall=time.monotonic()-reference_done,
                                 controller_cpu=time.process_time()-cpu))
    return summary


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "参数有误，请用 --help 查看用法。\n")


def worker_cpu():
    stats = resource.getrusage(resource.RUSAGE_CHILDREN)
    return stats.ru_utime + stats.ru_stime


def main(argv=None):
    parser = SafeParser(description="用 #31 旧 scratch 做案二离线 CPU 首筛并输出聚合 JSON",
                        allow_abbrev=False)
    parser.add_argument("--check1-dir", type=Path, default=Path(study_root()) / "check1",
                        help="既有 check1 目录，默认跟随 AGENTRL_RUNS")
    parser.add_argument("--data-dir", default=os.environ.get(ENV_DATA),
                        help="同版 ALFWorld 根目录，默认跟随 AGENTRL_ALFWORLD_DATA")
    parser.add_argument("--expected-local", type=Path, help="可选的厂内本地对账 JSON")
    args = parser.parse_args(argv)
    try:
        groups, source = read_scratch(args.check1_dir, args.expected_local)
        root = verify_environment(args.data_dir)
        start_cpu = worker_cpu()
        with EnvPool(1, factory="agentrl.screen_suffix:quiet_offline_game", method="spawn",
                     graceful_close=True) as pool:
            report = audit(pool, root, groups, source)
        report.setdefault("timing_s", {})["reaped_worker_cpu"] = worker_cpu() - start_cpu
    except ScreenError as exc:
        report = dict(schema="CHECK1_SUFFIX_SCREEN_V1", status="input_unavailable_or_invalid",
                      reason=exc.code)
    except KeyboardInterrupt:
        report = dict(schema="CHECK1_SUFFIX_SCREEN_V1", status="screen_error", reason="interrupted")
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, AssertionError):
        report = dict(schema="CHECK1_SUFFIX_SCREEN_V1", status="screen_error",
                      reason="unexpected_local_error")
    print(json.dumps(report, ensure_ascii=True, sort_keys=True, allow_nan=False))
    return 0 if report["status"] in ("stop", "passes_cpu_screen") else 2


if __name__ == "__main__":
    raise SystemExit(main())
