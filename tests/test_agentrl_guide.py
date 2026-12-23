# -*- coding: utf-8 -*-
"""指南里写的数字、命令和名字与代码一致。"""
import json
import os
import re
import unittest

from agentrl import preflight, protocol, smoke
from agentrl.common import ENV_DATA, ENV_MODEL, ENV_RUNS
from agentrl.judge import MEANING

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


class TestGuide(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = read("AGENTRL_GUIDE_FACTORY.md")

    def has(self, *texts):
        for t in texts:
            self.assertIn(t, self.g)

    def test_arm_table(self):
        for num, a in protocol.ARMS.items():
            self.has(f"{num} `{a['name']}`")
        self.has("顺序是 " + "、".join(str(x) for x in protocol.FIRST_PASS_ORDER))
        self.has(f"方法 {protocol.REFERENCE_ARM} 的第一遍决定", f"方法 {protocol.EXTEND_ARM} 接着补满 {protocol.TRAIN['budget_updates']} 次更新")

    def test_training_numbers(self):
        t = protocol.TRAIN
        self.has(f"每次更新 {t['groups_per_update']} 道题，每题 {t['group_size']} 次", f"训练 {t['budget_updates']} 次更新", f"每 {t['eval_every']} 次更新评测一次，共 {t['budget_updates'] // t['eval_every']} 次",
                 f"最多 {t['max_steps']} 步，温度 {protocol.EVAL['temperature']}", f"微批量 {t['micro_batch_per_gpu']}", f"每次梯度更新仍是 {t['ppo_mini_batch_size']} 条",
                 f"KL 系数 {t['kl_loss_coef']}", f"训练温度 {t['train_temperature']}", f"历史保留 {t['history_length']} 步", f"最多 {t['max_response_length']} 个词元",
                 f"图上折扣 {t['graph_gamma']:.2f}", f"超过 {t['max_prompt_length']} 个词元", f"裁剪上限 {t['clip_ratio']}", f"扣 {t['invalid_action_penalty']} 分", "学习率 1e-6")
        self.assertEqual((t["lr"], t["score_evals"]), (1e-6, 3))
        self.has("最后三次评测的平均成功率")
        n = protocol.EVAL["n_games"]
        self.has(f"全部 {sum(n.values())} 道验证题：见过的房间 {n['valid_seen']} 道，没见过的 {n['valid_unseen']} 道")

    def test_start_rules(self):
        m, r = protocol.MIDSTART, protocol.RESAMPLE
        self.has(f"最多 {r['max_rounds']} 轮", f"{m['scratch_low']:.0%}–{m['scratch_high']:.0%}：从头做", f"最接近 {m['target']:.0%} 的位置", f"至少 {m['min_scratch_groups']} 组从头做",
                 f"min({m['cap_max']}, {m['cap_base']} + {m['cap_per_step']} × 剩余步数)", f"旧记录乘 {m['curve_decay']}")

    def test_check_one_gates(self):
        c = protocol.CHECK1
        rows = {m.group(1): m.group(2) for m in re.finditer(r"^\| `(replay|wasted|band|mixed|cost)` \| (.+) \|$", self.g, re.M)}
        self.assertEqual(set(rows), {"replay", "wasted", "band", "mixed", "cost"})
        self.assertIn(f"{c['replay_games']} 道全部成功", rows["replay"])
        self.assertIn(f"{c['scratch_games']} 道训练题从头做，每题 {c['group_size']} 次 | 至少 {c['min_wasted']:.0%}", rows["wasted"])
        self.assertIn(f"每个起点跑 {c['calib_games']} 道", rows["band"])
        self.assertIn(f"{c['band'][0]:.0%}–{c['band'][1]:.0%}", rows["band"])
        self.assertIn(f"至少 {c['min_mixed']:.0%}", rows["mixed"])
        self.assertIn(f"不到从头做的 {c['max_cost_ratio']:.0%}", rows["cost"])

    def test_threshold_reasons_arithmetic(self):
        lose = lambda p: p ** 8 + (1 - p) ** 8  # noqa: E731
        self.assertEqual([round(100 * x) for x in (lose(0.1), lose(0.05), 1 - lose(0.2), 1 - lose(0.5), 1 - 2 / 9)], [43, 66, 83, 99, 78])

    def test_judge_table(self):
        j = protocol.JUDGE
        a, b, d = (f"{j[k]:g}" for k in ("stop_after_first", "pass_gain", "resample_useless"))
        self.has(f"| 第一遍后 | H < {a} | `STOP` |", f"| 第一遍后 | H ≥ {a} | `RUN_SECOND_PASS` |", f"| H ≥ {b} 且 D < {d} | `PASS` |", f"| H ≥ {b} 且 D ≥ {d} | `USER_DECIDES` |", f"| 两遍平均 | H < {b} | `STOP` |")
        for name in re.findall(r"`(STOP|RUN_SECOND_PASS|PASS|USER_DECIDES|INVALID)`", self.g):
            self.assertIn(name, set(MEANING) | {"INVALID"})

    def test_data_and_model_numbers(self):
        fp = json.loads(read("agentrl", "data", "alfworld_fingerprint.json"))
        n = {split: sum(x["n"] for x in kinds.values()) for split, kinds in fp.items()}
        self.assertEqual(n, {"train": 3553, "valid_seen": 140, "valid_unseen": 134, "valid_train": 200})
        self.has("3,553", f"{sum(n.values()):,}", "36,507,267", "5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf")
        self.has(f"{preflight.expected_params(preflight.MODEL_CONFIG):,}")

    def test_commands_exist(self):
        mods = set(re.findall(r"python -m agentrl\.(\w+)", self.g))
        for m in mods:
            self.assertTrue(os.path.isfile(os.path.join(ROOT, "agentrl", m + ".py")), m)
        for m, flags in re.findall(r"python -m agentrl\.(\w+)([^\n`|]*)", self.g):
            src = read("agentrl", m + ".py")
            for flag in re.findall(r"--[a-z0-9-]+", flags):
                self.assertIn(f'"{flag}"', src, (m, flag))
        self.assertEqual(set(re.findall(r"--step (\w+)", self.g)), set(smoke.STEPS))
        for key in re.findall(r"--set ([\w.]+)=", self.g):
            self.assertIn(key.split(".")[1], protocol.MEMORY_KEYS)

    def test_env_vars_and_check_names(self):
        self.has(ENV_MODEL, ENV_DATA, ENV_RUNS, "AGENTRL_ENV_WORKERS", "AGENTRL_ATTN")
        used = set(re.findall(r"AGENTRL_[A-Z_]+[A-Z]", "".join(read("agentrl", f) for f in os.listdir(os.path.join(ROOT, "agentrl")) if f.endswith(".py"))))
        for name in used:
            self.assertIn(name, self.g + "AGENTRL_GUIDE_FACTORY")
        src = read("agentrl", "smoke.py")
        for name in ("weight_sync", "sampler_follows_training", "model_moves", "resume.weights_restored"):
            self.has(f"`{name}`")
            self.assertIn(name, src)
        self.has(f"平均只差 {smoke.MAX_PROB_DIFF} 以内")
        src = read("agentrl", "preflight.py")
        for name in ("data.walkthrough", "data.fingerprint", "model.config"):
            self.has(name)
            self.assertIn(f'"{name}"', src)

    def test_requirements_match_preflight(self):
        req = dict(re.findall(r"^([a-z-]+)==([\w.]+)", read("agentrl", "requirements.txt"), re.M))
        for name, (rule, _) in preflight.PACKAGES.items():
            if rule:
                self.assertEqual(preflight.package_level(req[name], rule, True)[0], "PASS", name)
        for name in ("torch", "vllm", "transformers", "tensordict", "alfworld", "textworld", "flash-attn"):
            self.assertIn(req[name], self.g, name)

    def test_readme_points_here(self):
        self.assertIn("AGENTRL_GUIDE_FACTORY.md", read("README.md"))


if __name__ == "__main__":
    unittest.main()
