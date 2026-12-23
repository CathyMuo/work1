# -*- coding: utf-8 -*-
"""agentrl：第一道检查、训练循环、续跑、判定、回传、整套队列、自检里的纯函数。"""
import contextlib
import io
import json
import os
import re
import struct
import tempfile
import unittest
from unittest import mock

from agentrl import check_one, common, games, judge, preflight, protocol, report, run_all, train
from agentrl.curve import SCRATCH
from tests import agentrl_fakes as fk

COUNTS = {t: {"1": [90, 100], "2": [70, 100], "3": [50, 100], "4": [30, 100], SCRATCH: [10, 100]} for t in games.TASK_TYPES}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {common.ENV_RUNS: os.path.join(self.tmp.name, "runs")})
        self.env.start()
        self.games = fk.make_data(self.tmp.name)
        self.root = games.find_data_root(self.tmp.name)
        self.cfg = fk.small_cfg(18)
        self.quiet = contextlib.redirect_stdout(io.StringIO())
        self.quiet.__enter__()

    def tearDown(self):
        self.quiet.__exit__(None, None, None)
        self.env.stop()
        self.tmp.cleanup()

    def info(self, kind, **kw):
        return dict(kw, kind=kind, config=self.cfg, config_hash=protocol.config_hash(self.cfg), memory=protocol.memory_settings(self.cfg), model_id="m", code="c")

    def train(self, arm, seed=1, grid=None, resume=False, stop_after=None, extend=False, engine=None, max_updates=None):
        path = train.run_path(arm, seed)
        run = common.RunDir(path, self.info("train", arm=arm, seed=seed, name=protocol.ARMS[arm]["name"], accept_check1=None), resume or extend)
        bench = fk.fake_bench(self.cfg, self.games, self.root, engine=engine or fk.FakeEngine(seed=seed, skill=0.7))
        tr = train.Trainer(run, bench, self.cfg, arm, seed, grid, max_updates, None, extend, COUNTS, resume or extend, stop_after)
        tr.loop()
        return run, tr, bench

    def finish(self, run, tr, arm, seed, first):
        train.finish_main(run, tr, self.cfg, arm, seed, write_budget=first)


class TestArms(Base):
    def test_reference_arm_defines_the_budget(self):
        run, tr, b = self.train(4)
        self.finish(run, tr, 4, 1, True)
        evals = common.read_jsonl(run.file("evals.jsonl"))
        self.assertEqual([e["update"] for e in evals], [1, 2, 3, 4, 5, 6])
        self.assertEqual({e["n"] for e in evals}, {36})
        budget = common.read_json(train.budget_path())
        self.assertEqual(budget["grid"], [e["train_steps"] for e in evals])
        self.assertEqual(budget["budget"], tr.state.stats.model_steps)
        self.assertEqual({c for c, _ in b.engine.log}, {"graph"})
        m = common.read_jsonl(run.file("metrics.jsonl"))
        self.assertEqual(sum(x["steps_now"] for x in m), m[-1]["steps"])
        self.assertEqual(m[0]["all"]["groups"], 6)

    def test_other_arms_stop_at_the_same_steps(self):
        run, tr, _ = self.train(4)
        self.finish(run, tr, 4, 1, True)
        grid = common.read_json(train.budget_path())["grid"]
        for arm in (2, 3):
            run, tr, b = self.train(arm, grid=grid)
            self.finish(run, tr, arm, 1, False)
            evals = common.read_jsonl(run.file("evals.jsonl"))
            self.assertEqual([e["grid"] for e in evals], [1, 2, 3, 4, 5, 6])
            for e in evals:
                self.assertGreaterEqual(e["train_steps"], e["grid_steps"])
            done = common.read_json(run.file("done.json"))
            self.assertEqual(done["budget"], grid[-1])
            self.assertGreaterEqual(done["overshoot"], 0)
            self.assertEqual({c for c, _ in b.engine.log}, {"grpo"})

    def test_same_seed_same_first_games(self):
        firsts = []
        for arm in (1, 4):
            run, _, b = self.train(arm, max_updates=1)
            firsts.append([p for p, _ in b.pool.starts][:24])
        self.assertEqual(*firsts)

    def test_resample_trains_on_mixed_groups_and_counts_everything(self):
        run, tr, b = self.train(5, max_updates=3)
        m = common.read_jsonl(run.file("metrics.jsonl"))
        for x, (_, wins) in zip(m, b.engine.log):
            self.assertEqual(len(wins), 6)
            mixed = sum(0 < sum(w) < 4 for w in wins)
            self.assertEqual(mixed, 6 - x["info"]["filled_with_unmixed"])
            self.assertGreaterEqual(x["all"]["groups"], 6)
            self.assertEqual(x["steps_now"], x["all"]["steps"])

    def test_resample_gives_up_after_ten_rounds(self):
        run, tr, b = self.train(2, max_updates=1, engine=fk.FakeEngine(skill=0.0, gain=0.0))
        x = common.read_jsonl(run.file("metrics.jsonl"))[0]
        self.assertEqual((x["info"]["rounds"], x["info"]["sampled_groups"], x["info"]["filled_with_unmixed"]), (10, 60, 6))
        self.assertEqual(x["train"]["groups"], 6)

    def test_midstart_uses_prefix_and_updates_curve(self):
        run, tr, b = self.train(6, max_updates=3, engine=fk.FakeEngine(skill=0.35))
        m = common.read_jsonl(run.file("metrics.jsonl"))
        self.assertGreater(m[0]["prefix_steps_now"], 0)
        self.assertEqual(sum(s == 0 for s in m[0]["info"]["starts"]), 2)
        self.assertEqual({s for s in m[0]["info"]["starts"] if s}, {3})
        self.assertIn("curve", m[0])
        self.assertTrue(tr.state.book.items)
        self.assertEqual(len(b.engine.log[0][1]), 6)


class TestResume(Base):
    def strip(self, rows):
        return [{k: v for k, v in r.items() if not k.startswith("time")} for r in rows]

    def test_resume_is_exact(self):
        """同一个种子：一口气跑完，与中途停下再接着跑，逐条相同。"""
        for arm in (5, 6):
            run, tr, _ = self.train(arm)
            want = [self.strip(common.read_jsonl(run.file(n))) for n in ("metrics.jsonl", "evals.jsonl")]
            os.rename(run.path, run.path + "-full")
            with self.assertRaises(common.StopRequested):
                self.train(arm, stop_after=2)
            common.append_jsonl(run.file("metrics.jsonl"), {"update": 3, "junk": "断点之后写的，续跑时应删掉"})
            run, tr2, _ = self.train(arm, resume=True, engine=fk.FakeEngine(seed=1, skill=0.0))
            got = [self.strip(common.read_jsonl(run.file(n))) for n in ("metrics.jsonl", "evals.jsonl")]
            self.assertEqual(got, want)
            self.assertEqual(tr2.state.to_json(), tr.state.to_json())

    def test_only_latest_checkpoint_kept(self):
        run, _, _ = self.train(4)
        self.assertEqual(sorted(os.listdir(run.file("ckpt"))), ["latest.json", "u0006"])

    def test_stop_file(self):
        os.makedirs(common.runs_root())
        open(common.stop_file(), "w").close()
        with self.assertRaises(common.StopRequested):
            self.train(4)

    def test_existing_run_is_never_overwritten(self):
        self.train(4, max_updates=1)
        with self.assertRaises(common.RunExists):
            self.train(4)

    def test_resume_refuses_changed_settings(self):
        self.train(4, max_updates=1)
        self.cfg["train"]["lr"] = 1.0
        with self.assertRaises(SystemExit):
            self.train(4, resume=True)

    def test_failure_leaves_a_record_and_can_be_resumed(self):
        run = common.RunDir(train.run_path(1, 1), self.info("train", arm=1, seed=1), False)

        def boom():
            raise ValueError("坏在这里")
        with self.assertRaises(ValueError):
            common.run_guarded(run, "train", boom)
        self.assertEqual(common.read_json(run.file("failed.json"))["error"], "ValueError")
        self.train(1, resume=True, max_updates=1)
        self.assertFalse(os.path.exists(run.file("failed.json")))

    def test_stop_exits_with_code_three(self):
        run = common.RunDir(train.run_path(1, 1), self.info("train", arm=1, seed=1), False)

        def stop():
            raise common.StopRequested("x")
        with self.assertRaises(SystemExit) as e:
            common.run_guarded(run, "train", stop)
        self.assertEqual(e.exception.code, 3)

    def test_extend_to_full_updates(self):
        run, tr, _ = self.train(4)
        self.finish(run, tr, 4, 1, True)
        grid = [g // 2 for g in common.read_json(train.budget_path())["grid"]]
        run, tr, _ = self.train(5, grid=grid)
        self.finish(run, tr, 5, 1, False)
        before = tr.state.update
        self.assertLess(before, 6)
        run, tr, _ = self.train(5, grid=grid, extend=True)
        self.assertEqual(tr.state.update, 6)
        ext = common.read_jsonl(run.file("extend_evals.jsonl"))
        self.assertEqual([e["update"] for e in ext], list(range(before + 1, 7)))
        self.assertEqual(len(common.read_jsonl(run.file("evals.jsonl"))), 6)


class TestCheckOne(Base):
    def setUp(self):
        super().setUp()
        big = os.path.join(self.tmp.name, "big")
        self.games = fk.make_data(big, per_type=8)
        self.root = games.find_data_root(big)
        self.cfg["check1"].update(replay_games=20, scratch_games=8, calib_games=2, group_size=4)

    def run_check(self, engine, resume=False, pool=None):
        run = common.RunDir(os.path.join(common.study_root(), "check1"), self.info("check1", arm=None, seed=0), resume)
        return run, check_one.run_check(run, fk.fake_bench(self.cfg, self.games, self.root, engine=engine, pool=pool), self.cfg)

    def test_parts_and_gates(self):
        run, passed = self.run_check(fk.FakeEngine(skill=0.55, gain=0))
        done = common.read_json(run.file("done.json"))
        self.assertEqual(done["passed"], passed)
        self.assertEqual(set(done["gates"]), {"replay", "wasted", "band", "mixed", "cost"})
        self.assertTrue(done["gates"]["replay"]["pass"])
        self.assertEqual(set(done["counts"]), set(games.TASK_TYPES))
        for d in done["counts"].values():
            self.assertIn(SCRATCH, d)
            self.assertIn("1", d)
        self.assertEqual(common.read_json(run.file("part_base.json"))["n"], 36)

    def test_gate_logic(self):
        def parts(mixed0, cost0, mixed1, cost1, ok=200):
            return {"replay": {"ok": ok, "n": 200}, "calib": {"counts": COUNTS}, "scratch": {"summary": {"mixed": mixed0}, "cost": cost0},
                    "tuned": {"summary": {"mixed": mixed1}, "cost": cost1}}
        cfg = protocol.frozen()
        g = check_one.gates(cfg, parts(0.3, 1000, 0.85, 400))
        self.assertTrue(all(x["pass"] for x in g.values()))
        self.assertFalse(check_one.gates(cfg, parts(0.6, 1000, 0.85, 400))["wasted"]["pass"])
        self.assertFalse(check_one.gates(cfg, parts(0.3, 1000, 0.7, 400))["mixed"]["pass"])
        self.assertFalse(check_one.gates(cfg, parts(0.3, 1000, 0.85, 600))["cost"]["pass"])
        self.assertTrue(check_one.gates(cfg, parts(0.0, None, 0.85, 600))["cost"]["pass"])
        self.assertFalse(check_one.gates(cfg, parts(0.0, None, 0.0, None))["cost"]["pass"])
        p = parts(0.3, 1000, 0.85, 400)
        p["calib"]["counts"] = dict(COUNTS, look_at_obj_in_light={"1": [99, 100], SCRATCH: [1, 100]})
        self.assertFalse(check_one.gates(cfg, p)["band"]["pass"])

    def test_bad_replay_stops_early(self):
        path = next(g for g in self.games if g.split == "train").path(self.root)
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        for g in self.games:
            with open(g.path(self.root), "w", encoding="utf-8") as f:
                json.dump(dict(d, walkthrough=["go to desk 1", "look"]), f)
        run, passed = self.run_check(fk.FakeEngine())
        self.assertFalse(passed)
        self.assertFalse(os.path.exists(run.file("part_scratch.json")))

    def test_finished_parts_are_not_repeated(self):
        run, _ = self.run_check(fk.FakeEngine(skill=0.55, gain=0))
        os.remove(run.file("done.json"))
        pool = fk.InlinePool(24)
        self.run_check(fk.FakeEngine(), resume=True, pool=pool)
        self.assertEqual(pool.starts, [])


class TestTrainEntry(Base):
    def test_formal_runs_only_accept_memory_settings(self):
        for extra in (["--set", "train.lr=0.1"], ["--max-updates", "2"], ["--stop-after", "1"], ["--seed", "7"]):
            argv = ["--arm", "4", "--seed", "1"] + extra
            with self.assertRaises(SystemExit):
                train.main(argv)

    def test_needs_check1(self):
        cfg = protocol.frozen()
        with self.assertRaises(SystemExit):
            train.load_check1(cfg, None)
        base = os.path.join(common.study_root(), "check1")
        common.write_json(os.path.join(base, "run.json"), {"config_hash": protocol.config_hash(cfg)})
        common.write_json(os.path.join(base, "done.json"), {"passed": False, "counts": COUNTS})
        with self.assertRaises(SystemExit):
            train.load_check1(cfg, None)
        self.assertEqual(train.load_check1(cfg, "理由")[1], "理由")
        common.write_json(os.path.join(base, "done.json"), {"passed": True, "counts": COUNTS})
        self.assertEqual(train.load_check1(cfg, "理由"), (COUNTS, None))

    def test_grid_comes_from_reference_run(self):
        cfg = protocol.frozen()
        self.assertIsNone(train.load_grid(cfg, 4, 1))
        for arm, seed in ((5, 1), (4, 2)):
            with self.assertRaises(SystemExit):
                train.load_grid(cfg, arm, seed)
        common.write_json(train.budget_path(), {"grid": [1, 2], "config_hash": protocol.config_hash(cfg)})
        self.assertEqual(train.load_grid(cfg, 4, 2), [1, 2])
        with self.assertRaises(SystemExit):
            train.load_grid(protocol.frozen({"train.lr": 1.0}), 5, 1)


def fake_run(arm, seed, score, cfg_hash="h", budget=1000, memory=None):
    path = train.run_path(arm, seed)
    won = "1" * round(274 * score / 100) + "0" * (274 - round(274 * score / 100))
    common.write_json(os.path.join(path, "run.json"), {"config_hash": cfg_hash, "memory": memory or {"a": 1}, "model_id": "m", "code": "c", "name": "x"})
    common.write_json(os.path.join(path, "done.json"), {
        "score": {"success": score, "valid_seen": score, "valid_unseen": score}, "updates": 75, "steps": budget + 5, "budget": budget, "overshoot": 5,
        "prefix_steps": 0, "env_errors": 0})
    for u in (65, 70, 75):
        common.append_jsonl(os.path.join(path, "evals.jsonl"), {
            "update": u, "train_steps": u, "won": won, "wins": won.count("1"), "n": 274, "success": score / 100, "valid_seen": score / 100,
            "valid_unseen": score / 100, "steps": 1, "valid_format": 1.0, "by_type": {t: [1, 2] for t in games.TASK_TYPES}})


class TestJudge(Base):
    def seed(self, seed, scores, **kw):
        for arm, s in zip(range(1, 7), scores):
            fake_run(arm, seed, s, **kw)

    def test_rules(self):
        self.assertEqual([judge.first_pass(x) for x in (2.99, 3.0)], ["STOP", "RUN_SECOND_PASS"])
        self.assertEqual([judge.final(*x) for x in ((8, 2.9), (8, 3), (7.9, 0), (20, 20))], ["PASS", "USER_DECIDES", "STOP", "USER_DECIDES"])

    def test_diffs(self):
        d = judge.diffs({1: 10, 2: 12, 3: 30, 4: 20, 5: 26, 6: 30})
        self.assertEqual((d["H"], d["D"]), (11, 4))
        self.assertEqual(d["H_by"], {"grpo": 18, "graph": 4})

    def test_two_passes(self):
        self.assertEqual(judge.judge()["verdict"], "INCOMPLETE")
        self.seed(1, [60, 61, 72, 70, 71, 82])
        self.assertEqual(judge.judge()["verdict"], "RUN_SECOND_PASS")
        self.seed(2, [60, 61, 71, 70, 71, 81])
        v = judge.judge()
        self.assertEqual((v["verdict"], v["stage"]), ("PASS", "final"))
        self.assertAlmostEqual(v["H"], 10.5)
        text = "\n".join(judge.lines(v))
        text.encode("ascii")
        self.assertIn("verdict=PASS", text)

    def test_mismatch_invalidates_but_memory_only_warns(self):
        self.seed(1, [60, 61, 72, 70, 71, 82])
        fake_run(2, 1, 61, memory={"a": 2})
        v = judge.judge()
        self.assertEqual((v["verdict"], len(v["notes"])), ("RUN_SECOND_PASS", 1))
        fake_run(2, 1, 61, budget=999)
        self.assertEqual(judge.judge()["verdict"], "INVALID")


class TestRunAll(Base):
    def runner(self, scores, passed=True, fail_at=None, stop_at=None):
        calls = []

        def call(cmd, cwd):
            mod, args = cmd[2], cmd[3:]
            calls.append(" ".join(args) if mod.endswith("train") else "check1")
            if len(calls) == fail_at:
                return 1
            if len(calls) == stop_at:
                return 3
            if mod.endswith("check_one"):
                common.write_json(os.path.join(common.study_root(), "check1", "done.json"), {"passed": passed})
                return 0 if passed else 1
            arm, seed = int(args[1]), int(args[3])
            if "--extend" in args:
                common.write_json(os.path.join(train.run_path(arm, seed), "extend_done.json"), {"score": {"success": 90.0}, "steps": 5})
            else:
                fake_run(arm, seed, scores[arm - 1])
            return 0
        return calls, run_all.Runner(None, None, False, call)

    def test_full_order(self):
        calls, r = self.runner([60, 61, 72, 70, 71, 82])
        self.assertEqual(run_all.run(r), "PASS")
        arms = [f"--arm {a} --seed {s}" for s in (1, 2) for a in protocol.FIRST_PASS_ORDER]
        self.assertEqual(calls, ["check1"] + arms[:6] + ["--arm 5 --seed 1 --extend"] + arms[6:])
        self.assertEqual(run_all.run(r), "PASS")
        self.assertEqual(len(calls), 14)

    def test_stops_after_first_pass(self):
        calls, r = self.runner([60, 71, 72, 70, 81, 82])
        self.assertEqual(run_all.run(r), "STOP")
        self.assertEqual(len(calls), 8)

    def test_stops_after_check1(self):
        calls, r = self.runner([0] * 6, passed=False)
        self.assertEqual(run_all.run(r), "CHECK1_FAILED")
        self.assertEqual(calls, ["check1"])

    def test_failure_and_stop(self):
        calls, r = self.runner([60, 61, 72, 70, 71, 82], fail_at=3)
        with self.assertRaises(SystemExit):
            run_all.run(r)
        self.assertEqual(len(calls), 3)
        calls, r = self.runner([60, 61, 72, 70, 71, 82], stop_at=1)
        with self.assertRaises(common.StopRequested):
            run_all.run(r)

    def test_unfinished_is_resumed_and_failed_needs_a_flag(self):
        calls, r = self.runner([60, 71, 72, 70, 81, 82])
        path = train.run_path(4, 1)
        os.makedirs(path)
        run_all.run(r)
        self.assertEqual(calls[1], "--arm 4 --seed 1 --resume")
        os.remove(os.path.join(path, "done.json"))
        common.write_json(os.path.join(path, "failed.json"), {})
        with self.assertRaises(SystemExit):
            run_all.run(r)


class TestReport(Base):
    def test_report_is_ascii_and_small(self):
        for arm, s in zip(range(1, 7), [60, 61, 72, 70, 71, 82]):
            fake_run(arm, 1, s)
        run, tr, _ = self.train(6, seed=2)
        common.write_json(os.path.join(run.path, "failed.json"), {
            "where": "train", "error": "X", "message": "坏了", "traceback": "File \"" + "/".join(["", "srv", "secret", "a.py"]) + "\" at " + ".".join(["10", "1", "2", "3"])})
        report.main([])
        where = os.path.join(common.study_root(), "report")
        parts = sorted(os.listdir(where))
        self.assertTrue(parts)
        text = ""
        for p in parts:
            with open(os.path.join(where, p), "rb") as f:
                raw = f.read()
            self.assertLess(len(raw), 90_000)
            body = raw.decode("ascii").strip().split("\n")
            sha = re.search(r"sha=(\w+)", body[-1]).group(1)
            self.assertEqual(report.block_sha([x + "  " for x in body[1:-1]]), sha)
            text += raw.decode("ascii")
        self.assertNotIn("secret", text)
        self.assertNotIn(".".join(["10", "1", "2", "3"]), text)
        for word in ("seed1/arm6", "seed2/arm6", "modes=", "eval u"):
            self.assertIn(word, text)

    def test_blocks(self):
        b = report.split_blocks(["x" * 100] * 100, 1000)
        self.assertTrue(all(sum(len(x) + 1 for x in y) <= 1000 for y in b))
        self.assertEqual(sum(len(y) for y in b), 100)
        self.assertEqual(sum(len(x) for y in report.split_blocks(["y" * 9000], 5000) for x in y), 9000)


class TestPreflight(Base):
    def test_versions(self):
        f = preflight.package_level
        self.assertEqual(f("2.6.0+cu124", "==2.6.0", True)[0], "PASS")
        self.assertEqual(f("0.8.5.post1", "==0.8.5", True)[0], "PASS")
        self.assertEqual(f("0.9.0", "==0.8.5", True)[0], "WARN")
        self.assertEqual(f(None, "", True)[0], "FAIL")
        self.assertEqual(f(None, "", False)[0], "WARN")
        self.assertEqual(f("2.60.0", ">=2.41", True)[0], "PASS")
        self.assertEqual(f("2.9.3", ">=2.41", True)[0], "FAIL")

    def test_parameter_count(self):
        self.assertEqual(preflight.expected_params(preflight.MODEL_CONFIG), 3_085_938_688)
        head = json.dumps({"__metadata__": {}, "a": {"dtype": "F16", "shape": [3, 4], "data_offsets": [0, 24]}, "b": {"dtype": "F16", "shape": [5], "data_offsets": [24, 34]}}).encode()
        path = os.path.join(self.tmp.name, "x.safetensors")
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(head)) + head + b"\0" * 34)
        self.assertEqual(preflight.tensor_count(path), 17)

    def test_data_check_reports_wrong_package(self):
        with mock.patch.dict(os.environ, {common.ENV_DATA: self.tmp.name}):
            r = preflight.Report()
            preflight.check_data(r)
        self.assertEqual(r.count["FAIL"], 1)
        self.assertTrue(any(x.startswith("FAIL data.fingerprint") for x in r.lines))
        "\n".join(r.lines).encode("ascii")

    def test_missing_things_do_not_crash(self):
        with mock.patch.dict(os.environ, {common.ENV_DATA: "", common.ENV_MODEL: ""}):
            self.assertEqual(preflight.main(["--no-env", "--no-hash"]), 1)


if __name__ == "__main__":
    unittest.main()
