# -*- coding: utf-8 -*-
"""--ids（按题号清单运行）：清单的两种 JSON 格式、按清单顺序（不按题集文件顺序）、缺失题号报错并列出前 5 个、
空清单、重复题号、与 --limit（冒烟为 --n）冲突、按题集的 id 字段匹配，以及不给 --ids 时 --limit / --n 行为不变。
run_steprag.py 与 smoke.py 两个脚本都测：假题集、假模型、假检索，只用 CPU，不需要 torch。"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from fakes import FakeTok
from steprag.io_utils import QidListError, load_questions, read_qid_list
from steprag.retrieval import Passage
from steprag.stepread import QuestionResult
from steprag.text import routes_to_closed_book

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test",
                                                  os.path.join(_HERE, "..", "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run_steprag = load_script("run_steprag")
smoke = load_script("smoke")

# 题集的文件顺序：a1, b2（布尔题）, c3, d4, e5, f6。_id 放另一套题号（模仿原始版本的 id），不得用来匹配。
QUESTIONS = [
    ("a1", "Where was Ann born?", ["Paris"]),
    ("b2", "Is Paris big?", ["yes"]),
    ("c3", "Who directed Film Zed?", ["Quentin Rome"]),
    ("d4", "When did Bob die?", ["1990"]),
    ("e5", "Which city is older, Rome or Paris?", ["Rome"]),
    ("f6", "What is the capital of Wu?", ["Quo"]),
]
FILE_ORDER = [q for q, _, _ in QUESTIONS]
NON_BOOL = [q for q, t, _ in QUESTIONS if not routes_to_closed_book(t)]
LIST_ORDER = ["f6", "b2", "a1", "d4"]          # 与文件顺序不同，且含一道布尔题


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def write_questions(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for qid, text, ans in rows:
            f.write(json.dumps({"id": qid, "_id": "orig_" + qid, "question": text, "golden_answers": ans}) + "\n")


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- 清单读取与取题（函数层）
class TestReadQidList(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.n = 0

    def write(self, content, raw=False):
        self.n += 1
        path = os.path.join(self.tmp.name, f"ids{self.n}.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content if raw else json.dumps(content))
        return path

    def test_two_formats_keep_list_order(self):
        order = ["f6", "a1", "c3"]
        self.assertEqual(read_qid_list(self.write(order)), order)
        self.assertEqual(read_qid_list(self.write({"qids": order, "rule": "spread_sample"})), order)

    def test_empty_list(self):
        for content in ([], {"qids": []}):
            with self.subTest(content=content), self.assertRaisesRegex(QidListError, "为空"):
                read_qid_list(self.write(content))

    def test_duplicates_listed(self):
        with self.assertRaises(QidListError) as cm:
            read_qid_list(self.write(["a1", "c3", "a1", "d4", "d4"]))
        msg = str(cm.exception)
        self.assertIn("2 个题号重复", msg)
        self.assertIn('"a1"', msg)
        self.assertIn('"d4"', msg)
        self.assertNotIn('"c3"', msg)

    def test_bad_content(self):
        cases = [
            (self.write({"ids": ["a1"]}), "qids"),                  # 对象只认 qids 字段
            (self.write({"eval50": ["a1"], "eval150": ["a1"]}), "qids"),
            (self.write({"qids": "a1"}), "格式不对"),
            (self.write("a1"), "格式不对"),                         # JSON 字符串，不是数组
            (self.write([1, 2]), "不是字符串"),                     # 不自动转类型
            (self.write(["a1", None]), "不是字符串"),
            (self.write("a1\nc3\n", raw=True), "不是合法的 JSON"),  # 一行一个的纯文本不接受
            (os.path.join(self.tmp.name, "nope.json"), "读不到"),
        ]
        for path, expected in cases:
            with self.subTest(expected=expected, path=os.path.basename(path)), \
                    self.assertRaisesRegex(QidListError, expected):
                read_qid_list(path)


class TestLoadQuestionsWithQids(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "questions.jsonl")
        write_questions(self.path, QUESTIONS)

    def test_list_order_not_file_order(self):
        qs = load_questions(self.path, qids=["f6", "a1", "c3"])
        self.assertEqual([q["qid"] for q in qs], ["f6", "a1", "c3"])
        self.assertEqual(qs[0], {"qid": "f6", "question": "What is the capital of Wu?", "answers": ["Quo"],
                                 "draft": None, "closed_book": None})

    def test_missing_ids_first_five_listed(self):
        with self.assertRaises(QidListError) as cm:
            load_questions(self.path, qids=["c3", "x1", "a1", "x2", "x3", "x4", "x5", "x6"])
        msg = str(cm.exception)
        self.assertIn("6 个题号", msg)
        for x in ("x1", "x2", "x3", "x4", "x5"):
            self.assertIn(f'"{x}"', msg)
        self.assertNotIn('"x6"', msg)            # 只列前 5 个
        self.assertNotIn('"c3"', msg)

    def test_matches_id_field(self):
        with self.assertRaisesRegex(QidListError, "orig_a1"):
            load_questions(self.path, qids=["orig_a1"])        # 默认按 id 字段匹配：其他字段里的题号找不到
        qs = load_questions(self.path, id_field="_id", qids=["orig_c3"])
        self.assertEqual(qs[0]["question"], "Who directed Film Zed?")

    def test_conflict_with_limit(self):
        with self.assertRaisesRegex(QidListError, "limit"):
            load_questions(self.path, limit=2, qids=["a1"])

    def test_empty_and_duplicate_lists(self):
        for qids, expected in (([], "为空"), (["a1", "c3", "a1"], "重复")):
            with self.subTest(qids=qids), self.assertRaisesRegex(QidListError, expected):
                load_questions(self.path, qids=qids)

    def test_id_repeated_in_question_file(self):
        path = os.path.join(self.tmp.name, "repeated.jsonl")
        write_questions(path, QUESTIONS + [("a1", "Where did Ann live?", ["Rome"])])
        with self.assertRaisesRegex(QidListError, "不止一次"):
            load_questions(path, qids=["c3", "a1"])
        self.assertEqual([q["qid"] for q in load_questions(path, qids=["c3"])], ["c3"])

    def test_limit_behaviour_unchanged(self):
        self.assertEqual([q["qid"] for q in load_questions(self.path, limit=2)], ["a1", "b2"])
        self.assertEqual([q["qid"] for q in load_questions(self.path)], FILE_ORDER)


# ---------------------------------------------------------------- 两个脚本（假模型、假检索、假 torch）
class PieceTok(FakeTok):
    def encode_pieces(self, pieces):
        return [1]


class FakeRetriever:
    def __init__(self, *args, **kwargs):
        pass

    def search(self, query, k):
        return [Passage("p1", "Ann was born in Paris.")][:k]


class FakeSession:
    def __init__(self, model, score_chunk=8):
        pass

    def sync(self):
        pass


FAKE_TORCH = types.SimpleNamespace(
    inference_mode=contextlib.nullcontext,
    cuda=types.SimpleNamespace(reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0))


class Recorder:
    """替换脚本里的 load_hf、run_question、generate_plain，记下调用顺序。"""

    def __init__(self):
        self.calls = []          # [(qid, K)]，按调用顺序
        self.n_load = 0          # load_hf 的调用次数：报错退出的情形必须为 0（在加载模型之前就退出）

    def load_hf(self, model_dir):
        self.n_load += 1
        return object(), PieceTok()

    def run_question(self, qid, question, *, K, record=False, **kwargs):
        self.calls.append((qid, K))
        return QuestionResult(qid=qid, routed=routes_to_closed_book(question), prediction="So the answer is Paris.",
                              draft="Ann was born in Paris. So the answer is Paris.", K=K, pool_ids=["p1"],
                              sentences=[{"branch": 1, "passage_id": "p1"}], stop_reason="answer",
                              seconds={"draft": 0.0, "stepread": 0.0, "retrieval": 0.0},
                              debug={"prompts": [], "rounds": []} if record else None)

    @staticmethod
    def generate_plain(sess, tok, prompt, **kwargs):
        return types.SimpleNamespace(prediction="Ann was born in Paris. So the answer is Paris.", stop_reason="answer")


class ScriptCase(unittest.TestCase):
    script = None                # 子类给出被测脚本
    out_name = ""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.n_ids = 0
        write_questions(self.p("questions.jsonl"), QUESTIONS)
        write_json(self.p("demo.json"), {"demo": "DEMO"})
        self.rec = Recorder()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(sys.modules, {"torch": FAKE_TORCH}))
        stack.enter_context(mock.patch.dict(os.environ, {"STEPRAG_MODEL_DIR": "models/Fake-8B",
                                                         "STEPRAG_INDEX_URL": "http://localhost:1/idx"}))
        fakes = {"load_hf": self.rec.load_hf, "run_question": self.rec.run_question,
                 "generate_plain": self.rec.generate_plain, "HFBranchSession": FakeSession,
                 "HttpBM25Retriever": FakeRetriever}
        fakes.update(self.more_fakes())
        for name, value in fakes.items():
            stack.enter_context(mock.patch.object(self.script, name, value))

    def more_fakes(self):
        return {}

    def p(self, name):
        return os.path.join(self.tmp.name, name)

    def ids_file(self, content):
        self.n_ids += 1
        path = self.p(f"ids{self.n_ids}.json")
        write_json(path, content)
        return path

    def main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["prog"] + list(argv)), mock.patch("sys.stdout", out), \
                mock.patch("sys.stderr", err):
            try:
                rc = self.script.main()
            except SystemExit as e:          # argparse 的参数错误
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def assert_refused(self, rc, err, *expected):
        """报错退出（退出码 2），且在加载模型之前：没有加载模型、没有跑题、没有写结果文件。"""
        self.assertEqual(rc, 2, err)
        for s in expected:
            self.assertIn(s, err)
        self.assertEqual(self.rec.n_load, 0)
        self.assertEqual(self.rec.calls, [])
        self.assertFalse(os.path.exists(self.p(self.out_name)))


class SharedIdRules:
    """两个脚本共用的报错规则（混入类，本身不是 TestCase，不单独运行）。"""

    def test_missing_ids_first_five_listed(self):
        ids = self.ids_file(["c3", "x1", "a1", "x2", "x3", "x4", "x5", "x6"])
        rc, _, err = self.main(*self.base_args(), "--ids", ids)
        self.assert_refused(rc, err, "6 个题号", '"x1"', '"x5"')
        self.assertNotIn('"x6"', err)

    def test_empty_list(self):
        for content in ([], {"qids": []}):
            with self.subTest(content=content):
                rc, _, err = self.main(*self.base_args(), "--ids", self.ids_file(content))
                self.assert_refused(rc, err, "为空")

    def test_duplicate_ids(self):
        rc, _, err = self.main(*self.base_args(), "--ids", self.ids_file(["a1", "c3", "a1"]))
        self.assert_refused(rc, err, "重复", '"a1"')

    def test_matches_id_field(self):
        rc, _, err = self.main(*self.base_args(), "--ids", self.ids_file(["orig_a1"]))
        self.assert_refused(rc, err, '"orig_a1"', "按 id 字段匹配")


class TestRunStepragIds(SharedIdRules, ScriptCase):
    script = run_steprag
    out_name = "run.jsonl"

    def base_args(self, out="run.jsonl"):
        return ["--dataset", "musique", "--k", "20", "--out", self.p(out),
                "--questions", self.p("questions.jsonl"), "--demo", self.p("demo.json")]

    def test_runs_in_list_order_both_formats(self):
        for i, content in enumerate((LIST_ORDER, {"qids": LIST_ORDER})):
            with self.subTest(content=content):
                self.rec.calls.clear()
                out = f"run{i}.jsonl"
                rc, stdout, err = self.main(*self.base_args(out), "--ids", self.ids_file(content))
                self.assertEqual(rc, 0, err)
                self.assertEqual([q for q, _ in self.rec.calls], LIST_ORDER)       # 布尔题照常运行（走闭卷）
                self.assertEqual([r["qid"] for r in read_rows(self.p(out))], LIST_ORDER)
                summ = json.loads(stdout)
                self.assertEqual((summ["n"], summ["n_ids"], summ["n_rows_not_in_ids"]), (4, 4, 0))
                self.assertEqual(summ["n_routed"], 1)
                self.assertEqual(summ["ids_file"], f"ids{self.n_ids}.json")

    def test_conflict_with_limit(self):
        rc, _, err = self.main(*self.base_args(), "--ids", self.ids_file(["a1"]), "--limit", "2")
        self.assert_refused(rc, err, "--ids 与 --limit 不能同时给出")

    def test_resume_follows_list_and_summary_covers_list_only(self):
        rc, _, err = self.main(*self.base_args(), "--ids", self.ids_file(["a1"]))
        self.assertEqual(rc, 0, err)
        self.rec.calls.clear()
        rc, stdout, err = self.main(*self.base_args(), "--ids", self.ids_file(LIST_ORDER), "--resume")
        self.assertEqual(rc, 0, err)
        self.assertEqual([q for q, _ in self.rec.calls], ["f6", "b2", "d4"])     # a1 已做过；其余按清单顺序
        self.assertEqual(json.loads(stdout)["n"], 4)
        rc, stdout, err = self.main(*self.base_args(), "--ids", self.ids_file(["d4", "f6"]), "--resume")
        self.assertEqual(rc, 0, err)
        summ = json.loads(stdout)
        self.assertEqual((summ["n"], summ["n_ids"], summ["n_rows_not_in_ids"]), (2, 2, 2))   # 只汇总清单中的题

    def test_drafts_only_in_list_order(self):
        rc, stdout, err = self.main("--dataset", "musique", "--drafts-only", "--out", self.p("drafts.jsonl"),
                                    "--questions", self.p("questions.jsonl"), "--demo", self.p("demo.json"),
                                    "--ids", self.ids_file(["d4", "a1"]))
        self.assertEqual(rc, 0, err)
        self.assertEqual([r["id"] for r in read_rows(self.p("drafts.jsonl"))], ["d4", "a1"])
        self.assertEqual(json.loads(stdout)["n_ids"], 2)

    def test_limit_unchanged_without_ids(self):
        rc, stdout, err = self.main(*self.base_args(), "--limit", "2")
        self.assertEqual(rc, 0, err)
        self.assertEqual([q for q, _ in self.rec.calls], ["a1", "b2"])          # 文件顺序的前 2 题
        summ = json.loads(stdout)
        self.assertEqual(summ["n"], 2)
        self.assertNotIn("n_ids", summ)


class TestSmokeIds(SharedIdRules, ScriptCase):
    script = smoke
    out_name = "smoke.jsonl"

    def more_fakes(self):
        return {"structural_errors": lambda res, eos_ids: [],
                "spot_check": lambda model, res, rows: {"n_values": 1, "median_abs": 0.0, "max_abs": 0.0,
                                                        "greedy_agree": 1.0}}

    def base_args(self, out="smoke.jsonl"):
        return ["--dataset", "musique", "--deep-k", "20", "--out", self.p(out),
                "--questions", self.p("questions.jsonl"), "--demo", self.p("demo.json")]

    def order(self, k):
        return [q for q, kk in self.rec.calls if kk == k]

    def test_runs_in_list_order_and_reports_boolean(self):
        for i, content in enumerate((LIST_ORDER, {"qids": LIST_ORDER})):
            with self.subTest(content=content):
                self.rec.calls.clear()
                out = f"smoke{i}.jsonl"
                rc, stdout, err = self.main(*self.base_args(out), "--ids", self.ids_file(content))
                self.assertIn(rc, (0, 1), err)
                expected = ["f6", "a1", "d4"]                    # 布尔题 b2 按冒烟规则不测；其余按清单顺序
                self.assertEqual(self.order(20), expected)
                self.assertEqual(self.order(5), expected)
                self.assertEqual([r["qid"] for r in read_rows(self.p(out))], expected)
                summ = json.loads(stdout)
                self.assertEqual((summ["n_questions"], summ["n_ids"], summ["ids_skipped_boolean"]), (3, 4, ["b2"]))
                self.assertIn('"b2"', err)                       # 排除的布尔题在标准错误里列出，不静默

    def test_conflict_with_n(self):
        rc, _, err = self.main(*self.base_args(), "--ids", self.ids_file(["a1"]), "--n", "5")
        self.assert_refused(rc, err, "--ids 与 --n 不能同时给出")

    def test_only_boolean_questions(self):
        rc, _, err = self.main(*self.base_args(), "--ids", self.ids_file(["b2"]))
        self.assert_refused(rc, err, "没有非布尔题")

    def test_n_unchanged_without_ids(self):
        self.assertEqual(NON_BOOL, ["a1", "c3", "d4", "e5", "f6"])
        rc, stdout, err = self.main(*self.base_args())                  # 默认 20 题：这里只有 5 道非布尔题
        self.assertIn(rc, (0, 1), err)
        self.assertEqual(self.order(20), NON_BOOL)
        self.assertNotIn("n_ids", json.loads(stdout))
        self.rec.calls.clear()
        rc, _, err = self.main(*self.base_args("smoke_n2.jsonl"), "--n", "2")
        self.assertIn(rc, (0, 1), err)
        self.assertEqual(self.order(20), ["a1", "c3"])                  # 文件顺序的前 2 道非布尔题


if __name__ == "__main__":
    unittest.main()
