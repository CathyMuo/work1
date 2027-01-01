"""Synthetic fixtures only. The loader must fail before any generation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from quco.data import SHOTS, SIZES, TASKS, case_text, load_task, score


class FrozenInputs(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def fixture(self, task):
        folder = self.root / task
        folder.mkdir()
        qids = [f"id{i}" for i in range(SIZES[task])]
        demos = [
            f"Question: Synthetic demo {i}?\nAnswer: So the answer is yes."
            for i in range(SHOTS[task])
        ]
        row = dict(question="Synthetic question?", answer="reference", version="v1", split="dev")
        if task == "strategyqa":
            row.update(split="train", answer=False)
        if task == "2wikimultihopqa":
            row.update(aliases=[])
        if task == "iirc":
            row.update(answerable=True, answer=["reference", "other"])
        rows = [dict(row, qid=qid) for qid in qids]
        return folder, qids, rows, demos

    def write(self, folder, qids, rows, demos):
        (folder / "qids.json").write_text(json.dumps(qids), encoding="utf-8")
        (folder / "questions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        (folder / "demos.json").write_text(json.dumps(demos), encoding="utf-8")

    def test_four_task_contracts(self):
        counts = []
        for task in TASKS:
            folder, qids, rows, demos = self.fixture(task)
            self.write(folder, qids, rows, demos)
            loaded, examples = load_task(self.root, task)
            counts.append((len(loaded), len(examples)))
            self.assertEqual([r["qid"] for r in loaded], qids)
            self.assertEqual(examples, demos)
            case = case_text(task, loaded[0])
            self.assertTrue(case.endswith("Question: Synthetic question?\nAnswer:"))
            self.assertNotIn("reference", case)
        self.assertEqual(counts, [(1000, 6), (1000, 8), (1000, 6), (954, 8)])

    def test_last_demo_cannot_match_last_held_out_question_in_any_task(self):
        for task in TASKS:
            folder, qids, rows, demos = self.fixture(task)
            rows[-1]["question"] = "Straße １００１ — OK?"
            demos[-1] = "Question: STRASSE: 1001,ok！\nAnswer: So the answer is no."
            self.write(folder, qids, rows, demos)
            with self.subTest(task), self.assertRaisesRegex(ValueError, "overlaps"):
                load_task(self.root, task)

    def test_duplicate_normalized_or_multi_question_demo(self):
        task = "strategyqa"
        folder, qids, rows, demos = self.fixture(task)
        for last in ["Question: SYNTHETIC–demo０!\nAnswer: So the answer is no.",
                     demos[-1] + "\nQuestion: Synthetic question?\nAnswer: So the answer is yes."]:
            self.write(folder, qids, rows, demos[:-1] + [last])
            with self.assertRaises(ValueError):
                load_task(self.root, task)

    def test_hotpot_instruction_is_only_for_the_test_input(self):
        row = {"question": "Synthetic?"}
        base = "Question: Synthetic?\nAnswer:"
        self.assertEqual(case_text("hotpotqa", row),
                         "Answer the following question following the format of the example above.\n"
                         + base)
        self.assertEqual(case_text("2wikimultihopqa", row), base)

    def test_bad_inputs(self):
        task = "2wikimultihopqa"
        folder, ids, rows, demos = self.fixture(task)
        for label, bad_ids, bad_rows, bad_demos in [
            ("wrong denominator", ids[:-1], rows[:-1], demos),
            ("duplicate ID", ids[1:] + ids[1:2], rows, demos),
            ("non-string ID", [1] + ids[1:], rows, demos),
            ("wrong order", ids, rows[::-1], demos),
            ("short", ids, rows[:-1], demos),
            ("extra", ids, rows + [rows[0]], demos),
            ("mixed version", ids, rows[:-1] + [dict(rows[-1], version="v2")], demos),
            ("wrong split", ids, [dict(rows[0], split="train")] + rows[1:], demos),
            ("empty question", ids, [dict(rows[0], question="")] + rows[1:], demos),
            ("missing aliases", ids, [dict(rows[0], aliases=None)] + rows[1:], demos),
            ("empty gold", ids, [dict(rows[0], answer=[])] + rows[1:], demos),
            ("missing demo", ids, rows, demos[:-1]),
            ("duplicate demo", ids, rows, demos[:-1] + demos[:1]),
            ("incomplete demo", ids, rows, ["Question: x\nAnswer: "] + demos[1:]),
        ]:
            with self.subTest(label), self.assertRaises(ValueError):
                self.write(folder, bad_ids, bad_rows, bad_demos)
                load_task(self.root, task)

    def test_iirc_unanswerable_and_invalid_boolean(self):
        for task, bad in [("iirc", {"answerable": False}), ("strategyqa", {"answer": 0})]:
            folder, qids, rows, demos = self.fixture(task)
            rows[-1].update(bad)
            self.write(folder, qids, rows, demos)
            with self.subTest(task), self.assertRaises(ValueError):
                load_task(self.root, task)


class NoCompletion(unittest.TestCase):
    def test_2wiki_alias_and_case_sensitive_missing(self):
        row = {"answer": "green", "aliases": ["Blue Sky"]}
        self.assertEqual(score("2wikimultihopqa", row, "So the answer is the blue SKY.</s>"),
                         {"em": 1, "f1": 1.0, "missing": 0})
        for pred in ("green", "The answer is green.", "x\nNote: the answer is green"):
            self.assertEqual(score("2wikimultihopqa", row, pred),
                             {"em": 0, "f1": 0.0, "missing": 1})

    def test_hotpot_repeated_tokens_and_cutoffs(self):
        row = {"answer": "blue blue sky"}
        self.assertAlmostEqual(score("hotpotqa", row, "the answer is blue sky.")["f1"], 4 / 5)
        for suffix in ("Question:", "#10000000", "Note:"):
            pred = "the answer is blue blue sky." + suffix + " the answer is green."
            self.assertEqual(score("hotpotqa", row, pred)["em"], 1)

    def test_iirc_multiple_spans_and_special_labels(self):
        row = {"answer": ["gold", "red"], "answerable": True}
        self.assertEqual(score("iirc", row, "the answer is Red.\n<|endoftext|>")["f1"], 1)
        row["answer"] = ["yes"]
        self.assertEqual(score("iirc", row, "the answer is yes indeed.")["f1"], 0)

    def test_strategy_default_and_first_marker(self):
        self.assertEqual(score("strategyqa", {"answer": False}, "unmarked yes"),
                         {"em": 1, "f1": 1.0, "missing": 1})
        self.assertEqual(score("strategyqa", {"answer": True}, "unmarked yes")["em"], 0)
        self.assertEqual(score("strategyqa", {"answer": "no"}, "the answer is maybe")["em"], 1)
        self.assertEqual(score("strategyqa", {"answer": "yes"},
                               "the answer is YES. the answer is no.")["em"], 1)


if __name__ == "__main__":
    unittest.main()
