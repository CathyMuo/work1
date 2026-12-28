"""案二 CPU 首筛集成与回归，用确定性环境和合成的旧产物。"""
import contextlib
import gzip
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agentrl import credit, games, protocol, screen_suffix as cli
from agentrl.suffix_graph import (GOAL, Graph, Replay, Row, Suffix, advantages, candidate_pool,
                                  count_retention, paid_queries)


class AliasPool:
    """同一个可见状态，quick 仅在历史 a 可行。safe 在两条历史上都可行。"""
    def __init__(self, *, unknown=False, change_original=False, reset_shift=False):
        self.unknown = unknown
        self.change_original = change_original
        self.reset_shift = reset_shift
        self.starts = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def start(self, slot, path):
        self.starts += 1
        self.branch = ""
        self.node = "start"
        self.n = 0
        obs = "PRIVATE_OBS Your task is to: PRIVATE_TASK"
        if self.reset_shift and self.starts > 4:
            obs += " shifted"
        self.out = ("ok", [(obs, ["choose a", "choose b"], False)])

    def step(self, slot, action):
        self.n += 1
        if self.node == "start":
            self.branch = action[-1]
            self.node = "alias"
        elif self.node == "alias" and action == "PRIVATE_QUICK":
            if self.branch == "a" and not self.change_original:
                self.node = "win"
            elif self.branch == "b" and self.unknown:
                self.out = ("err", "PRIVATE_FAILURE /a/private/path")
                return
            else:
                self.node = "dead"
        elif self.node == "alias" and action == "safe one":
            self.node = "safe"
        elif self.node == "alias" and action == "long one":
            self.node = "long1"
        elif self.node == "long1" and action == "long two":
            self.node = "long2"
        elif self.node in ("safe", "long2") and action == "finish":
            self.node = "win"
        observation = "PRIVATE_" + self.node + ("_b" if self.node == "safe" and self.branch == "b" else "")
        self.out = ("ok", (observation, ["PRIVATE_QUICK", "safe one", "wait"],
                           self.node == "win"))

    def collect(self):
        return {0: self.out}


def demo():
    game = games.Game("train/PRIVATE_KIND/trial_PRIVATE", "train", "pick_and_place_simple", ())
    paths = (
        ("choose a", "PRIVATE_QUICK"),
        ("choose b", "long one", "long two", "finish"),
        ("choose a", "safe one", "finish"),
        ("choose b", "wait", "wait", "wait", "wait", "wait"),
    )
    return [tuple(cli.Recorded(game, i, 6, actions, (0,)+(1,)*(len(actions)-1), i != 3)
                  for i, actions in enumerate(paths))]


class TestSuffixIntegration(unittest.TestCase):
    def result(self, fake):
        out = io.StringIO()
        with patch.object(cli, "read_scratch", return_value=(demo(), {"source_self_consistent": True})), \
                patch.object(cli, "verify_environment", return_value="/private/absolute"), \
                patch.object(cli, "EnvPool", return_value=fake), contextlib.redirect_stdout(out):
            code = cli.main(["--check1-dir", "/not/to/be/printed"])
        body = out.getvalue()
        self.assertNotIn("PRIVATE", body)
        self.assertNotIn("/private", body)
        self.assertNotIn("/not/to/be/printed", body)
        return code, json.loads(body)

    def test_full_pipeline_true_failure_shortcut_and_retention(self):
        code, res = self.result(AliasPool())
        self.assertEqual(code, 0)
        self.assertEqual(res["original"]["replay_counts"], {"ok": 4})
        self.assertEqual(res["original"]["env_steps"], 15)
        self.assertEqual(res["original_format_invalid_steps"], 4)
        self.assertEqual(res["budget_env_steps"], 3)
        self.assertGreater(res["reference"]["true_failure"], 0)
        self.assertGreater(res["reference"]["certified_shortcut_arrivals"], 0)
        self.assertGreater(res["reference"]["success_with_state_divergence"], 0)
        self.assertGreater(res["time_limit_removed_arrivals"], 0)
        self.assertGreater(res["normalization_denominator"], 0)
        self.assertEqual(res["reference"]["unknown"], 0)
        self.assertEqual(res["methods"]["unlimited_reference"]["retention"], 1)
        self.assertEqual(res["methods"]["own_only"]["retention"], 0)
        for name in cli.QUERY_METHODS:
            self.assertGreater(res["methods"][name]["extra_env_steps"], 0)
            self.assertLessEqual(res["methods"][name]["extra_env_steps"], res["budget_env_steps"])

    def test_unknown_prefix_and_environment_error(self):
        for fake, reason in ((AliasPool(unknown=True), "environment_error"),
                             (AliasPool(reset_shift=True), "prefix_mismatch")):
            with self.subTest(reason=reason):
                code, res = self.result(fake)
                self.assertEqual(code, 2)
                self.assertEqual(res["status"], "incomplete_reference")
                self.assertGreater(res["reference"]["unknown_reasons"].get(reason, 0), 0)
                self.assertIsNone(res["normalization_denominator"])
                self.assertNotIn("methods", res)
                self.assertLessEqual(res["unscored_queries"]["impact"]["extra_env_steps"], 3)

    def test_original_changed_outcome_stops_before_candidate_replay(self):
        _, res = self.result(AliasPool(change_original=True))
        self.assertEqual(res["status"], "original_replay_unverified")
        self.assertEqual(res["original"]["replay_counts"], {"changed_outcome": 1})
        self.assertNotIn("reference", res)

    def test_no_failure_and_zero_denominator_stop(self):
        fake = AliasPool()
        game = demo()[0][0].game
        selected = [(cli.Recorded(game, 0, 1, ("choose a",), (1,), False),)]
        res = cli.audit(fake, ".", selected, {})
        self.assertEqual(res["status"], "stop")
        self.assertIn("no_confirmed_non_timeout_failure", res["stop_reasons"])
        self.assertIn("zero_error_denominator", res["stop_reasons"])
        self.assertIsNone(res["methods"]["impact"]["normalized_error"])
        self.assertIsNone(res["methods"]["impact"]["retention"])

    def test_original_graph_matches_scalar_graphgpo_step_component(self):
        selected = demo()
        [(pool, traces)], _, _ = cli.original_replays(AliasPool(), ".", selected)
        data = dict(uid=["g"]*len(pool.rows), is_action_valid=[r.valid for r in pool.rows],
                    episode_rewards=[10. if traces[r.replica].won else 0. for r in pool.rows],
                    anchor_obs=[r.anchor for r in pool.rows],
                    next_obs=[credit.SUCCESS if r.following[0] is GOAL else r.following[0]
                              for r in pool.rows])
        batch = SimpleNamespace(non_tensor_batch=data)
        added = credit.scalar_advantages(batch, "graph", protocol.TRAIN)
        outcome = credit.scalar_advantages(batch, "grpo", protocol.TRAIN)
        step = advantages(pool, pool.base_distances["original_graph"])
        for a, b, c in zip(added, outcome, step):
            self.assertAlmostEqual(a - b, c, places=12)


def row(after, src, dst, action, rep=0, remaining=40):
    return Row(rep, after, (src, src, src), (dst, dst, dst), action, True, remaining)


class TestSuffixGraph(unittest.TestCase):
    def test_candidate_dedup_acyclic_length_and_ties(self):
        graph = Graph([row(1, "a", "a", "loop"), row(2, "a", "b", "x", rep=1),
                       row(2, "a", "b", "x", rep=0), row(1, "a", "c", "x"),
                       row(3, "c", GOAL, "y"), row(3, "b", GOAL, "y"),
                       row(1, "a", GOAL, "z"), row(1, "c", "d", "extra"),
                       row(2, "d", "e", "extra"), row(3, "e", GOAL, "extra")])
        got = graph.shortest("a", 40)
        self.assertEqual([p.actions for p in got], [("z",), ("x", "y")])
        self.assertEqual(got[1].sources[0], (0, 1))
        self.assertEqual(graph.shortest("a", 0), ())
        self.assertEqual([p.actions for p in graph.shortest("a", 1)], [("z",)])

    def test_budget_reserves_prefix_and_suffix_then_charges_actual_steps(self):
        rows = (row(3, "source", "a", "start", remaining=4), row(4, "a", GOAL, "go"))
        data = (cli.Trace(("start", "wait", "wait", "go"), False, ()),)
        pool = candidate_pool(rows, data)
        # 两条候选每次都要重放 3 步前缀，随后最多 2 步或 1 步。
        pool.candidates = ((Suffix(("a", "b"), ("c", GOAL), ((1, 1), (1, 2))),
                            Suffix(("z",), (GOAL,), ((2, 1),))), ())
        answers = {(0, 0): Replay("success", 4, actual_length=1), (0, 1): Replay("failure", 4, 1)}
        for name in cli.QUERY_METHODS:
            with self.subTest(name=name):
                _, reported = paid_queries([pool], [answers], 3, name, 0)
                self.assertEqual(reported["queries"], 0)
                _, reported = paid_queries([pool], [answers], 4, name, 0)
                self.assertEqual((reported["queries"], reported["failure"], reported["extra_env_steps"]), (1, 1, 4))
        # 预计 5 步、实际 4 步的第一条允许为第二条留出 4 步。
        _, reported = paid_queries([pool], [answers], 8, "reward", 0)
        self.assertEqual((reported["queries"], reported["extra_env_steps"]), (2, 8))

    def test_faster_than_predicted_path_only_retained_after_affordable_query(self):
        rows = (row(1, "source", "a", "start"),)
        pool = candidate_pool(rows, (cli.Trace(("start",), False, ()),))
        pool.candidates = ((Suffix(("a", "b"), ("b", GOAL), ((1, 1), (1, 2))),),)
        proof = {(0, 0): Replay("success", 2, actual_length=1)}
        self.assertEqual(count_retention(pool, proof, [1], "impact", {}), (1, 0))
        self.assertEqual(count_retention(pool, proof, [1], "impact", proof), (1, 1))

    def test_equal_scores_do_not_create_spurious_reference_error(self):
        self.assertEqual(credit._normalize([0.1]*21, ["same"]*21, False), [0.]*21)


class TestScratch(unittest.TestCase):
    def write_fixtures(self, root):
        cfg = protocol.frozen()
        run = dict(kind="check1", config=cfg, config_hash=protocol.config_hash(cfg),
                   code="a"*16, model_id="b"*16)
        by_group = ([1]*57 + [0]*60 + [8]*11)
        steps = 0
        wins = sum(by_group)
        path = root / "episodes"
        path.mkdir()
        with gzip.open(path / "scratch.jsonl.gz", "wt", encoding="utf-8") as raw:
            for g, win in enumerate(by_group):
                for r in range(8):
                    won = r < win
                    n = 2 if won else 50
                    steps += n
                    row = dict(gid=f"train/pick_and_place_simple-fake-{g}/trial_secret",
                               group=g, rep=r, prefix=0, cap=50, won=won, n=n,
                               actions=["synthetic"]*n, valid=[1]*n)
                    raw.write(json.dumps(row) + "\n")
        part = dict(summary=dict(groups=128, steps=steps, mixed=57/128, success=wins/1024,
                                 all_fail=60/128, all_win=11/128, valid_format=1),
                    stats=dict(model_steps=steps, prefix_steps=0, env_errors=0, tokens=steps+7),
                    wins=by_group)
        done = dict(passed=False, gates={"mixed": {"pass": False, "value": .5, "need": .8}})
        for name, data in (("run", run), ("done", done), ("part_scratch", part)):
            (root / (name + ".json")).write_text(json.dumps(data), encoding="utf-8")
        expected = dict(run={k: run[k] for k in ("config_hash", "code", "model_id")},
                        group_wins=by_group)
        (root / "expected.json").write_text(json.dumps(expected), encoding="utf-8")

    def test_old_local_artifacts_and_optional_expected_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.write_fixtures(root)
            picked, summary = cli.read_scratch(root, root / "expected.json")
            self.assertEqual(len(picked), 16)
            self.assertEqual(len({g[0].game.gid for g in picked}), 16)
            self.assertTrue(summary["source_expected_local_verified"])
            self.assertEqual(summary["excluded_all_win_groups"], 11)
            bad = root / "bad.json"
            bad.write_text('{"run":{}}', encoding="utf-8")
            with self.assertRaisesRegex(cli.ScreenError, "expected_local_mismatch"):
                cli.read_scratch(root, bad)
            (root / "episodes" / "scratch.jsonl.gz").unlink()
            with self.assertRaisesRegex(cli.ScreenError, "missing_scratch_actions"):
                cli.read_scratch(root)


class TestNoModelImport(unittest.TestCase):
    def test_cli_import_without_torch_or_numpy(self):
        code = ("import sys\n"
                "def refuse(event, args):\n"
                " if event == 'import' and args[0].split('.')[0] in ('torch','vllm','numpy'):\n"
                "  raise ImportError(args[0])\n"
                "sys.addaudithook(refuse)\n"
                "from agentrl.screen_suffix import main\n"
                "main(['--help'])\n")
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--check1-dir", result.stdout)

    @unittest.skipUnless(importlib.util.find_spec("alfworld") and importlib.util.find_spec("textworld"),
                         "本机缺少真实 ALFWorld/TextWorld 包")
    def test_observe_alfworld_import_chain_without_torch(self):
        code = ("import sys\n"
                "def refuse(event, args):\n"
                " if event == 'import' and args[0].split('.')[0] in ('torch','vllm'):\n"
                "  raise ImportError('MODEL_IMPORT_REQUESTED')\n"
                "sys.addaudithook(refuse)\n"
                "from agentrl.alf_env import open_game\n")
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        # 传递依赖是否可避开另作诊断，生产命令不拦截 ALFWorld 的 CPU 导入链。
        if "MODEL_IMPORT_REQUESTED" in result.stderr:
            self.skipTest("当前 ALFWorld 安装含模型库传递导入")
        self.assertEqual(result.returncode, 0, "ALFWorld 适配器的导入链有其他依赖错误")
