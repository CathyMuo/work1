# -*- coding: utf-8 -*-
"""agentrl：采样循环、环境进程池、记功劳。"""
import tempfile
import unittest

from agentrl import games, protocol, rollout
from agentrl.envpool import EnvPool
from tests import agentrl_fakes as fk

try:
    import numpy as np

    from agentrl import credit, engine
except ImportError:
    np = credit = engine = None
try:
    import torch
except ImportError:
    torch = None


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.games = fk.make_data(self.tmp.name)
        self.root = games.find_data_root(self.tmp.name)
        self.cfg = fk.small_cfg(18)

    def tearDown(self):
        self.tmp.cleanup()

    def bench(self, **kw):
        return fk.fake_bench(self.cfg, self.games, self.root, **kw)


class TestRunEpisodes(Base):
    def specs(self, prefix=0, cap=12, n=30):
        return [rollout.Spec(g, i // 3, i % 3, prefix, cap) for i, g in enumerate((self.games * 2)[:n])]

    def test_perfect_model_wins_and_steps_are_counted(self):
        b, st = self.bench(engine=fk.FakeEngine(skill=1.0)), rollout.Stats()
        specs = self.specs()
        eps = b.play(specs, st)
        self.assertEqual([e.spec for e in eps], specs)
        self.assertTrue(all(e.won for e in eps))
        self.assertEqual(st.model_steps, sum(s.game.length for s in specs))
        self.assertEqual(st.prefix_steps, 0)
        self.assertEqual(sum(e.anomalies for e in eps), 0)

    def test_prefix_is_context_only(self):
        b, st = self.bench(engine=fk.FakeEngine(skill=1.0)), rollout.Stats()
        eps = b.play(self.specs(prefix=2), st)
        for e in eps:
            self.assertEqual([s.action for s in e.steps], list(e.spec.game.walkthrough[2:]))
            text = fk.CharTokenizer().decode(e.steps[0].prompt_ids)
            self.assertIn("already taken 2 step(s)", text)
            self.assertIn(f"Action 1: '{e.spec.game.walkthrough[0]}'", text)
        self.assertEqual(st.prefix_steps, 2 * len(eps))
        self.assertEqual(st.model_steps, sum(e.n_steps for e in eps))

    def test_cap_and_bad_format(self):
        b, st = self.bench(engine=fk.FakeEngine(skill=0.0)), rollout.Stats()
        eps = b.play(self.specs(cap=5), st)
        self.assertTrue(all(not e.won and e.n_steps == 5 for e in eps))
        s = rollout.summarize(rollout.group_episodes(eps))
        self.assertEqual((s["mixed"], s["all_fail"], s["success"], s["valid_format"]), (0, 1, 0, 1))

    def test_env_error_is_retried_and_still_counted(self):
        b, st = self.bench(engine=fk.FakeEngine(skill=1.0), pool=fk.InlinePool(8, fail={3: "坏了", 40: "坏了"})), rollout.Stats()
        eps = b.play(self.specs(), st)
        self.assertTrue(all(e.won for e in eps))
        self.assertEqual(st.env_errors, 2)
        self.assertGreater(st.model_steps, sum(e.n_steps for e in eps))
        self.assertEqual(sorted(e.spec.attempt for e in eps)[-2:], [1, 1])

    def test_too_many_env_errors_stop_the_run(self):
        b = self.bench(pool=fk.InlinePool(8, fail={i: "坏了" for i in range(10000)}))
        with self.assertRaises(rollout.TooManyEnvErrors):
            b.play(self.specs(), rollout.Stats())

    def test_prompt_truncated_from_left(self):
        c = rollout.Codec(fk.CharTokenizer(), 20, [fk.EOS])
        ids, cut = c.encode("x" * 100)
        self.assertEqual((len(ids), cut), (20, True))
        self.assertTrue(fk.CharTokenizer().decode(ids).endswith("[assistant]"))
        self.assertEqual((c.finished([1, fk.EOS]), c.finished([1])), (True, False))


class TestEnvPool(Base):
    def test_real_processes_recover_from_crash_exit_and_hang(self):
        g = self.games[0]
        with EnvPool(4, "tests.agentrl_fakes:open_game", start_timeout=60, step_timeout=3) as pool:
            for s in range(4):
                pool.start(s, g.path(self.root), g.walkthrough[:1])
            got = pool.collect()
            self.assertTrue(all(v[0] == "ok" and len(v[1]) == 2 for v in got.values()))
            pool.step(0, g.walkthrough[1])
            pool.step(1, "crash")
            pool.step(2, "die")
            pool.step(3, "hang")
            got = pool.collect()
            self.assertEqual([got[s][0] for s in range(4)], ["ok", "err", "err", "err"])
            self.assertIn("坏了", got[1][1])
            self.assertIn("超时", got[3][1])
            self.assertEqual(pool.replaced, 2)
            for s in range(4):
                pool.start(s, g.path(self.root), g.walkthrough)
            self.assertTrue(all(v[1][-1][2] for v in pool.collect().values()))
            with self.assertRaises(RuntimeError):
                pool.step(0, "look")
                pool.step(0, "look")
            pool.collect()


def episode(states, won, valid=None, group=0, rep=0):
    """states 是走过的状态名；n 个状态对应 n-1 步。"""
    steps = [rollout.Step([1], [2, 3], None, "a", "a", True if valid is None else valid[i], a, b, False, False) for i, (a, b) in enumerate(zip(states, states[1:]))]
    return rollout.Episode(rollout.Spec(None, group, rep), steps, won)


@unittest.skipIf(np is None, "没有 numpy")
class TestCredit(unittest.TestCase):
    def rows(self, groups):
        return credit.rows_from_groups(groups, 10.0)

    def test_rows_follow_official_fields(self):
        r = self.rows([[episode("ABC", True), episode("ABB", False)]])
        nt = r.non_tensor_batch
        self.assertEqual(list(nt["next_obs"]), ["B", credit.SUCCESS, "B", "B"])
        self.assertEqual(list(nt["rewards"]), [0, 10, 0, 0])
        self.assertEqual(list(nt["episode_rewards"]), [10, 10, 0, 0])
        self.assertEqual(len(set(nt["traj_uid"])), 2)

    def test_graph_returns_by_hand(self):
        """A→B→成功；另一条 A→C→A。B 离成功 1 步，A 离 2 步，C 离 3 步。"""
        r = self.rows([[episode("ABX", True), episode("ACA", False)]])
        got = credit.graph_step_returns(r, 0.1)
        np.testing.assert_allclose(got, [1.0, 10.0, 0.01, 0.1], rtol=1e-5)

    def test_all_failed_group_has_no_graph_signal(self):
        r = self.rows([[episode("ABC", False), episode("ACB", False)]])
        self.assertEqual(len(set(credit.graph_step_returns(r, 0.1).tolist())), 1)
        for how in ("grpo", "graph"):
            np.testing.assert_allclose(credit.scalar_advantages(r, how, protocol.TRAIN), 0.0, atol=1e-6)

    def test_invalid_actions_still_give_signal_in_failed_group(self):
        r = self.rows([[episode("ABC", False, [True, False]), episode("ACB", False)]])
        adv = credit.scalar_advantages(r, "grpo", protocol.TRAIN)
        self.assertLess(adv[1], -1.0)

    def test_grpo_scalar(self):
        r = self.rows([[episode("ABX", True), episode("AB", False)]])
        want = np.array([10, 10, 0.0])
        want = (want - want.mean()) / (want.std(ddof=1) + 1e-6)
        np.testing.assert_allclose(credit.scalar_advantages(r, "grpo", protocol.TRAIN), want, rtol=1e-6)

    @unittest.skipIf(torch is None or np is None, "没有 torch")
    def test_official_functions_agree_with_plain_rewrite(self):
        engine.use_third_party()
        rng = np.random.default_rng(0)
        groups = []
        for g in range(6):
            eps = []
            for k in range(8):
                walk = "".join(rng.choice(list("ABCDE"), size=int(rng.integers(2, 9))))
                eps.append(episode(walk, bool(rng.random() < 0.4), list(rng.random(len(walk)) < 0.8), g, k))
            groups.append(eps)
        r = self.rows(groups)
        mask = torch.ones((len(r.steps), 2), dtype=torch.long)
        for how in ("grpo", "graph"):
            adv = credit.advantages(r, mask, how, protocol.TRAIN)
            np.testing.assert_allclose(adv[:, 0].numpy(), credit.scalar_advantages(r, how, protocol.TRAIN), rtol=2e-3, atol=2e-3)


@unittest.skipIf(np is None, "没有 numpy")
class TestEngineParts(unittest.TestCase):
    def test_padded_order(self):
        order = engine.padded_order([1] * 70, 64, np.random.default_rng(0))
        self.assertEqual(len(order), 128)
        self.assertEqual(order[:70], list(range(70)))
        self.assertEqual(len(engine.padded_order([1] * 64, 64, np.random.default_rng(0))), 64)
        self.assertEqual(len(engine.padded_order([1] * 3, 64, np.random.default_rng(0))), 64)

    def test_worker_config_matches_frozen_values(self):
        c = engine.worker_config(protocol.frozen(), "m", 5, 10, attn="flash_attention_2")
        a, r = c["actor"], c["rollout"]
        self.assertEqual((a["ppo_mini_batch_size"], a["ppo_micro_batch_size_per_gpu"], a["clip_ratio"], a["optim"]["lr"], a["kl_loss_coef"]), (256, 16, 0.2, 1e-6, 0.01))
        self.assertEqual((r["temperature"], r["val_kwargs"]["temperature"], r["prompt_length"], r["response_length"]), (1.0, 0.4, 2048, 512))
        self.assertTrue(c["model"]["use_remove_padding"])
        self.assertFalse(engine.worker_config(protocol.frozen(), "m", 5, 10, attn="sdpa")["model"]["use_remove_padding"])
        self.assertEqual(a["ppo_mini_batch_size"] // 4 % a["ppo_micro_batch_size_per_gpu"], 0)

    @unittest.skipIf(torch is None or np is None, "没有 torch")
    def test_build_tensors(self):
        s = [rollout.Step([5, 6, 7], [8, 2], [-0.1, -0.2], "", "", True, "", "", False, False), rollout.Step([5], [9, 9, 2], [-1, -2, -3], "", "", True, "", "", False, False)]
        t = engine.build_tensors(s, 0)
        self.assertEqual(t["input_ids"].tolist(), [[5, 6, 7, 8, 2, 0], [0, 0, 5, 9, 9, 2]])
        self.assertEqual(t["attention_mask"].tolist(), [[1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 1]])
        self.assertEqual(t["position_ids"].tolist(), [[0, 1, 2, 3, 4, 5], [0, 0, 0, 1, 2, 3]])
        self.assertEqual(t["response_mask"].tolist(), [[1, 1, 0], [1, 1, 1]])


if __name__ == "__main__":
    unittest.main()
