# -*- coding: utf-8 -*-
"""agentrl：文本处理、题目清单、难度曲线与选起点。"""
import json
import os
import random
import tempfile
import unittest

from agentrl import alf_text, curve, games, protocol
from tests import agentrl_fakes as fk


class TestActions(unittest.TestCase):
    def test_valid_and_invalid(self):
        self.assertEqual(alf_text.project_action("<think>a</think><action> Go To desk 1 </action>"), ("go to desk 1", True))
        self.assertEqual(alf_text.project_action("<action>look</action>"), ("look", False))
        text = "I will just open the drawer number 1 now please"
        self.assertEqual(alf_text.project_action(text), (text.lower()[-30:], False))
        self.assertEqual(alf_text.project_action("<think>看</think><action>look</action>"), ("look", False))


class TestTracker(unittest.TestCase):
    def play(self, pairs):
        t = alf_text.StateTracker()
        for action, obs in pairs:
            t.update(action, obs, False)
        return t

    def test_take_heat_and_place(self):
        t = self.play([("go to cabinet 1", "You arrive at cabinet 1."), ("take mug 1 from cabinet 1", "You pick up the mug 1 from the cabinet 1.")])
        self.assertEqual(t.describe(), ("Location: cabinet 1. Items in hand (status): mug 1(unprocessed).", ""))
        t.update("go to microwave 1", "You arrive at microwave 1.", False)
        t.update("heat mug 1 with microwave 1", "You heat the mug 1 using the microwave 1.", False)
        self.assertIn("mug 1(heated)", t.describe()[0])
        t.update("go to desk 2", "You arrive at desk 2.", False)
        t.update("move mug 1 to desk 2", "You move the mug 1 to the desk 2.", False)
        self.assertEqual(t.describe(), ("Location: desk 2. Items in hand (status): nothing.", "History moving list by you: mug 1(heated) from cabinet 1 move to desk 2;"))
        self.assertEqual(t.anomalies, 0)

    def test_nothing_happens_and_done_do_not_change_state(self):
        t = self.play([("go to desk 1", "Nothing happens.")])
        self.assertEqual(t.location, "middle of a room")
        t.update("go to desk 1", "You arrive at desk 1.", True)
        t.update("go to desk 2", "You arrive at desk 2.", True)
        self.assertEqual(t.location, "desk 1")

    def test_mismatch_is_counted_not_fatal(self):
        t = self.play([("move mug 1 to desk 1", "You move the mug 1 to the desk 1.")])
        self.assertGreaterEqual(t.anomalies, 1)


class TestPrompt(unittest.TestCase):
    def test_first_step_has_no_history(self):
        p = alf_text.build_prompt("t", [], "OBS", ["go to desk 1", "help", "look"], 2)
        self.assertIn("Your current observation is: OBS", p)
        self.assertIn("['go to desk 1'\n 'look']", p)
        self.assertNotIn("help", p)
        self.assertNotIn("Prior to this step", p)

    def test_history_counts_prefix(self):
        hist = [(f"o{i}", f"a{i}") for i in range(1, 6)]
        p = alf_text.build_prompt("put it", hist, "OBS", ["look"], 2)
        self.assertIn("Your task is to: put it\n", p)
        self.assertIn("already taken 5 step(s)", p)
        self.assertIn("[Observation 4: 'o4', Action 4: 'a4']\n[Observation 5: 'o5', Action 5: 'a5']", p)
        self.assertIn("You are now at step 6", p)

    def test_task_and_state(self):
        self.assertEqual(alf_text.extract_task("x\n\nYour task is to: heat a mug. "), "heat a mug.")
        with self.assertRaises(ValueError):
            alf_text.extract_task("no task")
        shown, state = alf_text.compose("O", alf_text.StateTracker(), ["b", "a"])
        self.assertEqual(state, shown + " a,b")


class TestGames(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.games = fk.make_data(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_scan_and_fingerprint(self):
        root = games.find_data_root(self.tmp.name)
        got, shas, bad = games.scan(root)
        self.assertEqual((len(got), bad), (6 * 10, []))
        fp = games.fingerprint(got, shas)
        self.assertEqual(games.compare_fingerprint(fp, fp), [])
        path = got[0].path(root)
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        d["grammar"] = "changed"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f)
        got2, shas2, _ = games.scan(root)
        diff = games.compare_fingerprint(games.fingerprint(got2, shas2), fp)
        self.assertEqual(len(diff), 1)
        self.assertIn("内容不同", diff[0])

    def test_official_fingerprint_file(self):
        with open(games.FINGERPRINT, encoding="utf-8") as f:
            want = json.load(f)
        n = {s: sum(v["n"] for v in want[s].values()) for s in games.SPLITS}
        self.assertEqual(n, {"train": 3553, "valid_seen": 140, "valid_unseen": 134})
        self.assertEqual({s: n[s] for s in protocol.EVAL["splits"]}, protocol.EVAL["n_games"])

    def test_missing_walkthrough_is_reported(self):
        root = games.find_data_root(self.tmp.name)
        with open(self.games[0].path(root), "w", encoding="utf-8") as f:
            json.dump({"solvable": True}, f)
        self.assertEqual(games.scan(root)[2], [self.games[0].gid])

    def test_queue_same_seed_same_order_and_resumes(self):
        train = [g for g in self.games if g.split == "train"]
        a, b = games.GameQueue(train, 1), games.GameQueue(list(reversed(train)), 1)
        first = a.take(10)
        self.assertEqual(first, b.take(10))
        self.assertEqual(a.take(20), games.GameQueue(train, 1, position=10).take(20))
        self.assertEqual(len({g.gid for g in games.GameQueue(train, 2).take(len(train))}), len(train))
        self.assertNotEqual(first, games.GameQueue(train, 2).take(10))


def counts(p_by_r, scratch, n=100):
    d = {str(r): [p * n, n] for r, p in p_by_r.items()}
    d[curve.SCRATCH] = [scratch * n, n]
    return {t: dict(d) for t in games.TASK_TYPES}


class TestCurve(unittest.TestCase):
    def test_pav(self):
        self.assertEqual(curve.pav_nonincreasing([0.9, 0.5, 0.7, 0.1], [1, 1, 1, 1]), [0.9, 0.6, 0.6, 0.1])
        self.assertEqual(curve.pav_nonincreasing([0.0, 1.0], [3, 1]), [0.25, 0.25])

    def test_interpolation(self):
        c = curve.Curve(counts({1: 0.9, 3: 0.5}, 0.1))
        t = games.TASK_TYPES[0]
        self.assertAlmostEqual(c.at(t, 2), 0.7)
        self.assertAlmostEqual(c.at(t, 9), 0.5)
        self.assertAlmostEqual(c.scratch(t), 0.1)
        self.assertIsNone(curve.Curve().scratch(t))

    def test_prior_cap_decay_and_floor(self):
        t = games.TASK_TYPES[0]
        c = curve.Curve.from_check(counts({1: 0.5}, 0.25))
        self.assertEqual(c.cells[t]["1"], [8.0, 16.0])
        for _ in range(100):
            c.decay()
        self.assertAlmostEqual(c.cells[t]["1"][1], protocol.MIDSTART["curve_floor"])
        self.assertAlmostEqual(c.at(t, 1), 0.5)
        c.add(t, 1, 8, 8)
        self.assertGreater(c.at(t, 1), 0.95)
        self.assertEqual(curve.Curve(c.to_json()).to_json(), c.to_json())


class TestPlan(unittest.TestCase):
    def setUp(self):
        w = tuple(f"a{i}" for i in range(8))
        self.games = [games.Game(f"train/{t}-x-{i}/trial", "train", t, w) for i in range(4) for t in games.TASK_TYPES][:16]
        self.by_id = {g.gid: g for g in self.games}
        self.more = [games.Game(f"train/{games.TASK_TYPES[0]}-y-{i}/trial", "train", games.TASK_TYPES[0], w) for i in range(4)]
        self.by_id.update({g.gid: g for g in self.more})

    def plan(self, c, book=None):
        return curve.plan_update(self.games, c, book or curve.RetryBook(), self.by_id, random.Random(0))

    def test_hard_games_start_midway_but_four_from_scratch(self):
        c = curve.Curve(counts({1: 0.95, 2: 0.8, 3: 0.55, 4: 0.3, 7: 0.1}, 0.05))
        plans, info = self.plan(c)
        self.assertEqual(sum(p["r"] is None for p in plans), protocol.MIDSTART["min_scratch_groups"])
        self.assertEqual({p["r"] for p in plans if p["r"]}, {3})
        self.assertEqual(info["forced_scratch"], 4)
        self.assertEqual(curve.start_of(plans[[p["r"] for p in plans].index(3)], 50), (5, 13))

    def test_middle_games_start_from_scratch(self):
        plans, info = self.plan(curve.Curve(counts({1: 0.95}, 0.5)))
        self.assertTrue(all(p["mode"] == "scratch" for p in plans))
        self.assertEqual(curve.start_of(plans[0], 50), (0, 50))

    def test_easy_games_replaced_by_failed_ones(self):
        c = curve.Curve(counts({1: 0.99}, 0.9))
        book = curve.RetryBook({g.gid: 3 for g in self.more})
        plans, info = self.plan(c, book)
        self.assertEqual(info["swapped"], 4)
        self.assertEqual({p["game"].gid for p in plans if p["mode"] == "retry"}, {g.gid for g in self.more})
        self.assertEqual(self.plan(c)[1]["swapped"], 0)

    def test_tie_prefers_longer(self):
        self.assertEqual(curve.best_start(curve.Curve(counts({1: 0.6, 2: 0.6, 3: 0.4}, 0.0)), self.games[0])[0], 7)

    def test_retry_book(self):
        b = curve.RetryBook()
        b.record("g", 3, 8)
        self.assertEqual(b.to_json(), {"g": 3})
        b.record("g", 8, 8)
        self.assertEqual(b.to_json(), {})

    def test_cap(self):
        self.assertEqual([protocol.midstart_cap(r) for r in (1, 3, 7, 9)], [7, 13, 25, 25])


if __name__ == "__main__":
    unittest.main()
