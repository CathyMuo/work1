"""No real QA text, model files, services or GPU are required by these tests."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from quco import demos, factory, plan
from quco.data import SHOTS, SIZES, TASKS, load_task


def synthetic_train():
    return [dict(qid=str(i), question=f"Train {i}?", answer=bool(i % 2),
                 facts=[f" Fact {i}. ", "Second."]) for i in range(2290)]


def sha(data):
    return hashlib.sha256(data).hexdigest()


class DemoTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.umask, os.umask(0o077))
        self.root = Path(tmp.name)
        self.job = self.root / "private"
        self.src = self.root / "QuCo-RAG" / "src" / "data.py"
        self.legacy = self.root / "legacy.py"
        self.src.parent.mkdir(parents=True)

    def test_only_selected_class_literals_and_original_rendering(self):
        row = dict(question="Demo?", cot=("First. ", "Second."), answer="blue")
        self.src.write_text("raise RuntimeError('never run')\nclass Unrelated:\n"
                            "    examplars = arbitrary()\nclass HotpotQA:\n"
                            f"    examplars: list = {[row] * 8!r} + dynamic()\n")
        with self.assertRaises(ValueError):
            demos.literal_demos(self.src, "hotpotqa")
        self.src.write_text(self.src.read_text().replace(" + dynamic()", ""))
        self.assertEqual(demos.literal_demos(self.src, "hotpotqa"),
                         ["Question: Demo?\nAnswer: First. Second. So the answer is blue."] * 8)
        with self.assertRaises(KeyError):
            demos.literal_demos(self.src, "strategyqa")
        self.src.write_text("class IIRC:\n    examplars = [dynamic()]")
        with self.assertRaises(ValueError):
            demos.literal_demos(self.src, "iirc")

    def test_strategy_tail_order_balance_and_disjointness(self):
        train = synthetic_train()
        train[1000]["question"] = "train—９９９!"
        train[1001]["qid"] = train[0]["qid"]
        train[1003]["question"] = train[1002]["question"]
        train[1006]["qid"] = train[1004]["qid"]
        train[1007]["answer"] = False
        cases, offsets = demos.strategy_demos(train)
        self.assertEqual(offsets, [1002, 1004, 1005, 1007, 1009, 1011])
        self.assertEqual(sum("answer is yes." in s for s in cases), 3)
        self.assertEqual(cases[0], "Question: Train 1002?\nAnswer: Fact 1002. Second. So the answer is no.")
        self.assertEqual(demos.strategy_demos(train), (cases, offsets))
        train[1002]["facts"] = []
        with self.assertRaisesRegex(ValueError, "facts"):
            demos.strategy_demos(train)
        with self.assertRaisesRegex(ValueError, "2290"):
            demos.strategy_demos(train[:1000])

    def assets(self):
        expected, orders = {}, {}
        for task in TASKS:
            raw = self.root / "raw" / task / demos.FILES[task]
            ids = [str(i) for i in range(SIZES[task])]
            orders[task] = sha("".join(i + "\n" for i in ids).encode())
            plan.atomic(self.root / "qids" / (task + ".json"), ids)
            if task == "strategyqa":
                rows = synthetic_train()
                cases = [f"Question: Train {i}?\nAnswer: Fact {i}. Second. So the answer is "
                         + ("yes." if i % 2 else "no.") for i in range(1000, 1006)]
            else:
                rows = [dict(qid=i, _id=i, question=f"Test {i}?", answer_id="", answer="blue")
                        for i in ids]
                if task == "iirc":
                    for row in rows:
                        row["answer"] = dict(type="value", answer_value="blue")
                    rows = [dict(questions=rows)]
                legacy = task == "iirc"
                ex = [dict(question=f"Demo {i}?", cot="Step.", answer="blue")
                      for i in range(SHOTS[task] + 1)]
                with (self.legacy if legacy else self.src).open("a") as stream:
                    stream.write(f"class {demos.CLASSES[task]}:\n    examplars = {ex!r}\n")
                cases = [f"Question: Demo {i}?\nAnswer: Step. So the answer is blue."
                         for i in range(SHOTS[task])]
            plan.atomic(raw, rows)
            if task == "2wikimultihopqa":
                raw.with_name("id_aliases.json").write_text("")
            expected[task] = sha(plan.encoded(cases) + b"\n")
        env = dict(ASSETS=str(self.root), JOB=str(self.job), LEGACY_DATA_PY=str(self.legacy),
                   RELEASE="fixture", BM25_URL="http://localhost/wiki", BM25_INDEX="wiki",
                   WIKI_SNAPSHOT="test", COUNT_MODE="service", COUNT_URL="http://localhost/count",
                   GPUS="0", P="2", CUDA_VISIBLE_DEVICES="0")
        for mock in (patch.dict(os.environ, env, clear=True),
                     patch.object(demos, "UPSTREAM_SHA", plan.file_hash(self.src)),
                     patch.dict(demos.DEMO_SHA, expected), patch.dict(plan.REFERENCE, orders)):
            mock.start()
            self.addCleanup(mock.stop)

    def test_noninteractive_preparation_all_four_original_formats(self):
        self.assets()
        os.environ["FROZEN"] = str(self.root / "qids")
        with patch("socket.socket", side_effect=AssertionError("network forbidden")):
            factory.main(["prepare"])
        config = plan.read_config(self.job / "config.json")
        self.assertEqual(config["cohort"], "reference")
        data = self.job / "data"
        frozen = plan.read(data / "sources.json")
        for task in TASKS:
            rows, cases = load_task(data, task)
            self.assertEqual((len(rows), len(cases)), (SIZES[task], SHOTS[task]))
            self.assertEqual(plan.file_hash(data / task / "demos.json"), demos.DEMO_SHA[task])
        self.assertEqual(frozen["tasks"]["strategyqa"]["demo_offsets"], list(range(1000, 1006)))
        with self.assertRaises(FileExistsError):
            factory.main(["prepare"])
        (data / "iirc" / "demos.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "changed"):
            factory.main(["smoke"])

    def test_no_partial_job_or_gpu_when_inputs_drift(self):
        self.assets()
        with patch.object(factory.runner, "main") as launch:
            with patch.dict(demos.DEMO_SHA, {"strategyqa": "wrong"}):
                with self.assertRaisesRegex(ValueError, "demonstrations differ"):
                    factory.main(["all"])
            with patch.dict(plan.REFERENCE, {"iirc": "wrong"}):
                with self.assertRaisesRegex(ValueError, "qid sequence"):
                    factory.main(["all"])
            self.assertFalse(self.job.exists())
            launch.assert_not_called()

    def test_agent_order_and_smoke_gate(self):
        self.assets()
        totals = dict(reserved_mib=100, bm25_calls=2, bm25_seconds=1)
        cells = {k: dict(totals=totals) for k in plan.MATRIX}
        with patch.object(factory.runner, "main") as launch, \
                patch.object(factory, "read", return_value={}), \
                patch.object(factory.runner, "summary", return_value=cells):
            factory.main(["all"])
            calls = [c.args[0] for c in launch.call_args_list]
            self.assertEqual([c[0] for c in calls], ["check", "smoke", "run", "status", "merge"])
            self.assertEqual((calls[1][-1], calls[2][-1]), ("1", "2"))
            launch.reset_mock()
            totals.update(bm25_calls=0)
            with self.assertRaisesRegex(ValueError, "BM25"):
                factory.main(["run"])
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
