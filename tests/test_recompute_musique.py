# -*- coding: utf-8 -*-
"""第 10.1 节的重新计分脚本：空输入、缺字段、两臂对齐、包含式与截断口径、分组与判定、输出格式（假数据，只用 CPU）。"""
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from steprag.text import contains_answer, score_all

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPT = os.path.join(_HERE, "..", "scripts", "recompute_musique.py")
_SPEC = importlib.util.spec_from_file_location("recompute_musique", _SCRIPT)
rm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rm)

ONE = "Ann was born in Paris. So the answer is Paris."
DUP = "Ann was born in Paris. So the answer is Paris. So the answer is Paris."
WRONG = "Ann was born in Rome. So the answer is Rome."
NAME = "musique.Qwen3-8B.k20.eval1000.jsonl"
_NO_ENV = {k: v for k, v in os.environ.items() if k not in ("STEPRAG_RUNS_DIR", "STEPRAG_DATA_DIR")}


def row(qid, pred, draft=None, routed=False, **extra):
    r = {"qid": qid, "dataset": "musique", "routed": routed, "prediction": pred}
    if draft is not None:
        r["draft"] = draft
    r.update(extra)
    return r


class Case(unittest.TestCase):
    """每个测试一个临时目录：questions.jsonl 与 runs/。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.runs = os.path.join(self.dir, "runs")
        os.makedirs(self.runs)
        self.qpath = os.path.join(self.dir, "questions.jsonl")
        self.questions({f"q{i}": ["Paris"] for i in range(6)})

    def tearDown(self):
        self._tmp.cleanup()

    def questions(self, golds):
        with open(self.qpath, "w", encoding="utf-8") as f:
            for qid, g in golds.items():
                f.write(json.dumps({"id": qid, "question": f"Where was {qid} born?", "golden_answers": g}) + "\n")

    def write(self, name, rows, tail=""):
        with open(os.path.join(self.runs, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.write(tail)

    def main(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, _NO_ENV, clear=True), redirect_stdout(out), redirect_stderr(err):
            code = rm.main(["--runs-dir", self.runs, "--questions", self.qpath, "--ids-dir", ""] + list(extra))
        return code, json.loads(out.getvalue())


class TestCut(unittest.TestCase):
    def test_duplicated_marker_scores(self):
        s = score_all(DUP, ["Paris"], "musique")
        for conv in ("strict", "strict_line"):
            self.assertEqual((s[conv]["em"], s[conv]["contain"]), (0, 1))
        self.assertEqual(rm.cut_repeated_marker(DUP), ONE)
        self.assertEqual(score_all(rm.cut_repeated_marker(DUP), ["Paris"], "musique")["strict"]["em"], 1)

    def test_newline_between_markers(self):
        self.assertEqual(rm.cut_repeated_marker(ONE + "\nSo the answer is Paris."), ONE)

    def test_zero_or_one_marker_unchanged(self):
        for t in ("", "Ann was born in Paris.", ONE, WRONG + "\n"):
            self.assertEqual(rm.cut_repeated_marker(t), t)

    def test_lead_word_must_match_exactly(self):
        # 小写的 so 不去掉：截断后仍不是精确匹配（规则写死，宁可少算）
        t = "So the answer is Paris. so the answer is Paris."
        self.assertEqual(rm.cut_repeated_marker(t), "So the answer is Paris. so")
        self.assertEqual(score_all(rm.cut_repeated_marker(t), ["Paris"], "musique")["strict"]["em"], 0)

    def test_lead_word_comes_from_frozen_suffix(self):
        self.assertEqual(rm.CUT_LEAD, "So ")


class TestEmptyInput(Case):
    def test_empty_dir(self):
        code, out = self.main()
        self.assertEqual(code, 2)
        self.assertEqual(out["status"], "error")

    def test_only_blank_or_broken_lines(self):
        self.write(NAME, [], tail="\n\n{\"qid\": \"q0\", \"predi")
        code, out = self.main()
        self.assertEqual(code, 2)
        self.assertIn("没有可用", out["error"])

    def test_missing_dir_and_questions(self):
        code, out = self.main("--runs-dir", os.path.join(self.dir, "nope"))
        self.assertEqual((code, out["status"]), (2, "error"))
        self.write(NAME, [row("q0", ONE, ONE)])
        code, out = self.main("--questions", os.path.join(self.dir, "nope.jsonl"))
        self.assertEqual((code, out["status"]), (2, "error"))

    def test_no_runs_dir_given(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, _NO_ENV, clear=True), redirect_stdout(out), redirect_stderr(io.StringIO()):
            code = rm.main(["--questions", self.qpath])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out.getvalue())["status"], "error")

    def test_non_matching_names_ignored(self):
        for name in ("hotpotqa.Qwen3-8B.k20.eval1000.jsonl", NAME + ".bak", "summary.json", "musique.Qwen3-8B.jsonl"):
            self.write(name, [row("q0", ONE, ONE)])
        code, out = self.main()
        self.assertEqual(code, 2)


class TestMissingFields(Case):
    def test_rows_with_missing_arm_are_dropped_for_both_arms(self):
        self.write(NAME, [
            row("q0", ONE, WRONG),                                  # 完整
            {"qid": "q1", "dataset": "musique", "routed": False, "prediction": ONE},   # 缺 draft
            {"qid": "q2", "dataset": "musique", "routed": False, "draft": ONE},        # 缺 prediction
            {"qid": "q3", "dataset": "musique", "prediction": ONE, "draft": ONE},      # 缺 routed
            row("q4", WRONG, routed=True),                          # 路由到闭卷：不需要 draft
            {"dataset": "musique", "routed": False, "prediction": ONE, "draft": ONE},  # 缺题号
            row("q5", ONE, 42),                                     # draft 类型不对
            row("zz", ONE, ONE),                                    # 题集里没有
            row("q0x", ONE, ONE, dataset="hotpotqa"),               # 别的数据集
        ], tail="{\"qid\": \"q9\", \"pred")
        code, out = self.main()
        self.assertEqual(code, 0)
        r = out["runs"][0]
        self.assertEqual(r["counts"], {"rows": 9, "bad_lines": 1, "no_qid": 1, "other_dataset": 1,
                                       "missing_fields": 4, "no_gold": 1, "duplicate_rows": 0})
        self.assertEqual(r["n_paired"], 2)
        st = r["scores"]["strict"]
        self.assertEqual(st["stepread"]["em"], 50.0)     # q0 对，q4 错
        self.assertEqual(st["single"]["em"], 0.0)        # q0 错，q4 错（路由：两臂相同）
        self.assertEqual(st["discordant"]["em"], {"stepread_only": 1, "single_only": 0, "p_exact": 1.0})

    def test_empty_gold_list_counts_as_no_gold(self):
        self.questions({"q0": ["Paris"], "q1": []})
        self.write(NAME, [row("q0", ONE, ONE), row("q1", ONE, ONE)])
        code, out = self.main()
        self.assertEqual(out["runs"][0]["counts"]["no_gold"], 1)
        self.assertEqual(out["runs"][0]["n_paired"], 1)


class TestAlignment(Case):
    ROWS = [row("q0", ONE, WRONG), row("q1", WRONG, ONE), row("q2", ONE, DUP), row("q3", WRONG, WRONG),
            row("q4", ONE, ONE, routed=True)]

    def test_shards_merge_in_any_order(self):
        self.write(NAME, self.ROWS)
        _, whole = self.main()
        os.remove(os.path.join(self.runs, NAME))
        self.write("musique.Qwen3-8B.k20.eval1000.part2.jsonl", self.ROWS[:2])
        self.write("musique.Qwen3-8B.k20.eval1000.part1.jsonl", list(reversed(self.ROWS[2:])))
        code, parts = self.main()
        self.assertEqual(code, 0)
        self.assertEqual(len(parts["runs"]), 1)
        self.assertEqual(len(parts["runs"][0]["files"]), 2)
        for key in ("n_paired", "scores", "gap", "markers", "contain_anywhere", "verdict"):
            self.assertEqual(parts["runs"][0][key], whole["runs"][0][key], key)

    def test_pairs_are_per_question(self):
        self.write(NAME, self.ROWS)
        _, out = self.main()
        st = out["runs"][0]["scores"]["strict"]
        # EM：StepRead 答对 q0、q2、q4，Single 答对 q1、q4（q2 是重复标记）；按题配对：只有 StepRead 对的 2 题，只有 Single 对的 1 题
        self.assertEqual(st["discordant"]["em"], {"stepread_only": 2, "single_only": 1, "p_exact": 1.0})
        self.assertEqual(st["stepread"]["em"], 60.0)
        self.assertEqual(st["single"]["em"], 40.0)
        self.assertAlmostEqual(st["diff"]["em"], 20.0)

    def test_routed_rows_use_prediction_for_both_arms(self):
        self.write(NAME, [row("q0", ONE, WRONG, routed=True)])
        _, out = self.main()
        st = out["runs"][0]["scores"]["strict"]
        self.assertEqual(st["stepread"], st["single"])

    def test_identical_duplicates_counted_once(self):
        self.write(NAME, self.ROWS)
        self.write("musique.Qwen3-8B.k20.eval1000.copy.jsonl", self.ROWS[:2])
        _, out = self.main()
        self.assertEqual(out["runs"][0]["counts"]["duplicate_rows"], 2)
        self.assertEqual(out["runs"][0]["n_paired"], 5)

    def test_conflicting_duplicates_are_an_error(self):
        self.write(NAME, self.ROWS)
        self.write("musique.Qwen3-8B.k20.eval1000.r2.jsonl", [row("q0", WRONG, WRONG)])
        code, out = self.main()
        self.assertEqual(code, 2)
        self.assertIn("q0", out["error"])

    def test_backbones_and_subsets_kept_apart_then_pooled(self):
        self.write(NAME, self.ROWS)
        self.write("musique.Mistral-7B-Instruct-v0.3.k20.eval1000.jsonl", self.ROWS[:3])
        self.write("musique.Mistral-7B-Instruct-v0.3.k20.eval150.jsonl", self.ROWS[:1])
        _, out = self.main()
        keys = [(r["backbone"], r["k"], r["subset"], r["n_paired"]) for r in out["runs"]]
        self.assertEqual(keys, [("Mistral-7B-Instruct-v0.3", 20, "eval1000", 3),
                                ("Mistral-7B-Instruct-v0.3", 20, "eval150", 1), ("Qwen3-8B", 20, "eval1000", 5)])
        pooled = {(p["k"], p["subset"]): p for p in out["pooled"]}
        self.assertEqual(pooled[(20, "eval1000")]["n_paired"], 8)
        self.assertEqual(pooled[(20, "eval1000")]["backbones"], ["Mistral-7B-Instruct-v0.3", "Qwen3-8B"])
        self.assertEqual(sorted(out["verdict"]["per_backbone_eval1000"]), ["Mistral-7B-Instruct-v0.3", "Qwen3-8B"])

    def test_manifest_groups_arbitrary_names(self):
        self.write("a.jsonl", self.ROWS[:2])
        self.write("b.jsonl", self.ROWS[2:])
        man = os.path.join(self.dir, "manifest_test.json")
        with open(man, "w", encoding="utf-8") as f:
            json.dump({"runs": [{"backbone": "Qwen3-8B", "k": 20, "subset": "eval1000", "files": ["a.jsonl", "b.jsonl"]}]}, f)
        code, out = self.main("--manifest", man)
        self.assertEqual(code, 0)
        self.assertEqual(out["runs"][0]["n_paired"], 5)
        self.assertEqual([f["file"] for f in out["runs"][0]["files"]], ["a.jsonl", "b.jsonl"])
        with open(man, "w", encoding="utf-8") as f:
            json.dump({"runs": [{"backbone": "Qwen3-8B", "subset": "eval1000", "files": []}]}, f)
        self.assertEqual(self.main("--manifest", man)[0], 2)


class TestContain(Case):
    def test_contain_matches_frozen_functions(self):
        rows = [row("q0", ONE, DUP), row("q1", WRONG, "Paris is big. So the answer is Paris, France."),
                row("q2", "Paris. So the answer is Lyon.", WRONG)]
        self.write(NAME, rows)
        _, out = self.main()
        r = out["runs"][0]
        for conv in ("strict", "strict_line", "legacy"):
            for arm, key in (("stepread", "prediction"), ("single", "draft")):
                want = sum(score_all(x[key], ["Paris"], "musique")[conv]["contain"] for x in rows) / 3 * 100
                self.assertAlmostEqual(r["scores"][conv][arm]["contain"], round(want, 4))
        anywhere = sum(contains_answer(x["prediction"], ["Paris"]) for x in rows) / 3 * 100
        self.assertAlmostEqual(r["contain_anywhere"]["stepread"], round(anywhere, 4))   # q2 的推理里出现了金标
        self.assertEqual(r["scores"]["strict"]["stepread"]["contain"], 33.3333)

    def test_gap_decomposition(self):
        self.write(NAME, [row("q0", ONE, DUP), row("q1", ONE, "So the answer is Paris, France."), row("q2", ONE, ONE)])
        _, out = self.main()
        g = out["runs"][0]["gap"]["strict"]
        self.assertEqual(g["single"]["n_contain_not_em"], 2)
        self.assertEqual(g["single"]["repeated_marker"], 1)
        self.assertEqual(g["single"]["repeated_marker_fixed_by_cut"], 1)
        self.assertEqual(g["single"]["other"], 1)
        self.assertEqual(g["single"]["em_up_by_cut"], 1)
        self.assertEqual(g["stepread"]["n_contain_not_em"], 0)
        for arm in ("stepread", "single"):     # 恒等式
            x = g[arm]
            self.assertAlmostEqual(x["contain_minus_em_pp"],
                                   x["repeated_marker_pp"] + x["other_pp"] - x["em_not_contain_pp"], places=3)
        self.assertAlmostEqual(g["diff_pp"]["repeated_marker"], -33.3333, places=3)
        self.assertEqual(out["runs"][0]["markers"]["single"], {"0": 0, "1": 2, "2+": 1, "share_2plus_pct": 33.3333})

    def test_verdict_format_artifact(self):
        # StepRead 原口径 EM 领先（Single 重复标记），包含式落后，截断后 EM 也不领先
        self.write(NAME, [row("q0", ONE, DUP), row("q1", ONE, DUP), row("q2", WRONG, DUP), row("q3", WRONG, WRONG)])
        _, out = self.main()
        v = out["verdict"]
        self.assertEqual((v["contain"], v["em_original"], v["em_after_cut"]), ("not_leading", "leading", "not_leading"))
        self.assertIn("不领先", v["statements"][0])
        self.assertIn("格式假差", v["statements"][1])
        by = out["runs"][0]["verdict"]["by_convention"]["strict"]
        self.assertEqual((by["em_diff_pp"], by["em_diff_pp_cut"], by["contain_diff_pp"]), (50.0, -25.0, -25.0))

    def test_verdict_real_lead_and_tie(self):
        self.write(NAME, [row("q0", ONE, WRONG), row("q1", ONE, WRONG), row("q2", ONE, ONE)])
        _, out = self.main()
        self.assertEqual((out["verdict"]["contain"], out["verdict"]["em_after_cut"]), ("leading", "leading"))
        self.assertIn("EM 差仍在", out["verdict"]["statements"][1])
        self.write(NAME, [row("q0", ONE, ONE)])
        _, out = self.main()
        self.assertEqual((out["verdict"]["contain"], out["verdict"]["em_after_cut"]), ("not_leading", "not_leading"))

    def test_verdict_inconsistent_between_conventions(self):
        # strict 把下一行也算进答案（含金标），strict_line 只取第一行（不含金标）
        self.write(NAME, [row("q0", "So the answer is Lyon.\nParis.", WRONG)])
        _, out = self.main()
        by = out["runs"][0]["verdict"]["by_convention"]
        self.assertTrue(by["strict"]["stepread_leads_on_contain"])
        self.assertFalse(by["strict_line"]["stepread_leads_on_contain"])
        self.assertEqual(out["verdict"]["contain"], "inconsistent")


class TestChecks(Case):
    def test_stored_scores_check(self):
        good = row("q0", ONE, DUP, scores=score_all(ONE, ["Paris"], "musique"),
                   single_scores=score_all(DUP, ["Paris"], "musique"))
        bad = row("q1", ONE, DUP, scores=score_all(WRONG, ["Paris"], "musique"))
        self.write(NAME, [good, bad])
        _, out = self.main()
        self.assertEqual(out["runs"][0]["stored_check"], {"stepread": {"checked": 2, "absent": 0, "mismatch": 1},
                                                          "single": {"checked": 1, "absent": 1, "mismatch": 0}})

    def test_stored_check_compares_pred_text(self):
        stored = score_all(ONE, ["Paris"], "musique")
        stored["strict"]["pred"] = "Paris!"            # 分数相同、抽出的文字不同，也算不一致
        self.write(NAME, [row("q0", ONE, ONE, scores=stored)])
        _, out = self.main()
        self.assertEqual(out["runs"][0]["stored_check"]["stepread"]["mismatch"], 1)

    def test_expected_question_lists(self):
        self.write(NAME, [row("q0", ONE, ONE), row("q1", ONE, ONE)])
        self.write("musique.Qwen3-8B.k20.eval50.jsonl", [row("q2", ONE, ONE), row("q4", ONE, ONE)])
        ids_dir = os.path.join(self.dir, "qids")
        os.makedirs(ids_dir)
        with open(os.path.join(ids_dir, "musique_eval50.json"), "w", encoding="utf-8") as f:
            json.dump({"qids": ["q2", "q3"]}, f)
        _, out = self.main("--ids-dir", ids_dir)
        exp = {r["subset"]: r["expected"] for r in out["runs"]}
        self.assertEqual(exp["eval1000"], {"n_expected": 6, "n_missing": 4, "n_extra": 0})   # 题集只有 6 题
        self.assertEqual(exp["eval50"], {"n_expected": 2, "n_missing": 1, "n_extra": 1})

    def test_sign_test(self):
        self.assertEqual(rm.sign_test_p(0, 0), 1.0)
        self.assertEqual(rm.sign_test_p(5, 5), 1.0)
        self.assertAlmostEqual(rm.sign_test_p(0, 10), 2 / 1024, places=6)
        self.assertLess(rm.sign_test_p(0, 3000), 1e-300)            # 题数多时不溢出

    def test_run_name_pattern(self):
        m = rm.RUN_NAME.match("musique.Mistral-7B-Instruct-v0.3.k20.eval150.part3.jsonl")
        self.assertEqual((m.group("backbone"), m.group("k"), m.group("subset")),
                         ("Mistral-7B-Instruct-v0.3", "20", "eval150"))
        self.assertEqual(rm.RUN_NAME.match("musique.Llama-3.1-8B-Instruct.k20.eval1000.jsonl").group("subset"), "eval1000")
        for bad in ("musique.Qwen3-8B.k20.eval1000.jsonl.bak", "musique.Qwen3-8B.eval1000.jsonl",
                    "musique.Qwen3-8B.k20.eval7.jsonl"):
            self.assertIsNone(rm.RUN_NAME.match(bad), bad)


class TestCommandLine(Case):
    def test_env_defaults_ascii_output_and_no_torch(self):
        data = os.path.join(self.dir, "data")
        os.makedirs(os.path.join(data, "musique"))
        os.replace(self.qpath, os.path.join(data, "musique", "questions.jsonl"))
        self.write(NAME, [row("q0", ONE, DUP)])
        code = "\n".join([
            "import runpy, sys",
            "sys.argv = ['recompute_musique.py']",
            "rc = 0",
            "try:",
            "    runpy.run_path(%r, run_name='__main__')" % os.path.abspath(_SCRIPT),
            "except SystemExit as exc:",
            "    rc = exc.code",
            "sys.stderr.write('torch=%s rc=%s' % ('torch' in sys.modules, rc))",
        ])
        env = dict(_NO_ENV, STEPRAG_RUNS_DIR=self.runs, STEPRAG_DATA_DIR=data)
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, env=env, timeout=120)
        self.assertIn(b"torch=False rc=0", res.stderr)
        self.assertTrue(all(b < 128 for b in res.stdout))          # 纯 ASCII
        out = json.loads(res.stdout.decode("ascii"))
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["inputs"]["runs_dir"], "runs")
        self.assertTrue(out["inputs"]["ids_dir_used"] is False)
        self.assertNotIn(self.dir, res.stdout.decode("ascii"))     # 不写本机绝对路径


if __name__ == "__main__":
    unittest.main()
