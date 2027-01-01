"""Exercise the offline conversion entry point on generated local splits."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from quco.data import SHOTS, load_task
from quco.prepare import main, prepare


class PrepareTask(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.out = self.root / "converted"

    def write(self, name, data):
        file = self.root / name
        file.write_text(json.dumps(data), encoding="utf-8")
        return file

    def args(self, task):
        demos = [{"case": f"Question: Demo {i}?\nAnswer: So the answer is yes."}
                 for i in range(SHOTS[task])]
        return dict(out=self.out, version="v1", task=task, demos=self.write("demos", demos))

    def test_two_wiki_alias_linking(self):
        task = "2wikimultihopqa"
        raw = [{"_id": i, "question": "Synthetic?", "answer": "green",
                "answer_id": "entity" if i % 2 else None} for i in range(1001)]
        args = dict(source=self.write("source", raw), **self.args(task))
        with self.assertRaises(ValueError):
            prepare(**args)
        alias = self.write("aliases", {"Q_id": "irrelevant", "aliases": ["blue"]})
        with self.assertRaisesRegex(ValueError, "missing alias"):
            prepare(**args, aliases=alias)
        with alias.open("a", encoding="utf-8") as stream:
            stream.write('\n{"Q_id":"entity","aliases":["lime"]}\n')
        prepare(**args, aliases=alias)
        rows, _ = load_task(self.out, task)
        self.assertEqual(rows[-1]["qid"], "999")
        self.assertEqual(rows[0]["aliases"], [])
        self.assertEqual(rows[1]["aliases"], ["lime"])
        self.assertNotIn("answer_id", rows[0])

    def test_hotpot_frozen_ids_without_reordering_or_overwriting(self):
        task = "hotpotqa"
        raw = [{"_id": i, "question": "Synthetic?", "answer": "green"} for i in range(1001)]
        args = dict(source=self.write("source", raw), **self.args(task))
        ids = list(range(1000))
        for value in (ids[::-1], {"count": 954, "qids": ids}, {"split": "test", "qids": ids}):
            with self.assertRaises(ValueError):
                prepare(**args, qids=self.write("ids", value))
            self.assertFalse((self.out / task).exists())
        prepare(**args, qids=self.write("ids", ids))
        with self.assertRaises(FileExistsError):
            prepare(**args)

    def test_strategy_split_and_staging_cleanup(self):
        task = "strategyqa"
        raw = [{"qid": i, "question": "Synthetic?", "answer": bool(i % 2)} for i in range(1001)]
        args = self.args(task)
        raw[1]["qid"] = 0
        with self.assertRaises(ValueError):
            prepare(**args, source=self.write("source", raw))
        self.assertEqual(list(self.out.iterdir()), [])
        raw[1]["qid"] = 1
        prepare(**args, source=self.write("source", raw))
        rows, _ = load_task(self.out, task)
        self.assertEqual(rows[-1]["split"], "train")
        self.assertIs(rows[0]["answer"], False)

    def test_iirc_filter_entire_dev_and_import_manifest(self):
        task = "iirc"
        forms = [{"type": "none"}, {"type": "value", "answer_value": "51"},
                 {"type": "binary", "answer_value": "no"},
                 {"type": "span", "answer_spans": [{"text": " red "}, {"text": "blue"}]}]
        questions = [{"qid": i, "question": "Synthetic?", "answer": forms[i % 4]}
                     for i in range(1272)]
        raw = [{"questions": questions[:950]}, {"questions": questions[950:]}]
        ids = [str(i) for i in range(1272) if i % 4]
        manifest = {"qids": ids, "dataset": task, "sample": 1000, "split": "dev", "count": 954}
        args = dict(source=self.write("source", raw), qids=self.write("ids", manifest),
                    **self.args(task))
        log = io.StringIO()
        with redirect_stdout(log):
            main([s for key, value in args.items() for s in ("--" + key, str(value))])
        report = json.loads(log.getvalue())
        self.assertEqual(report["count"], 954)
        expected = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
        self.assertEqual(report["qid_sha256"], expected)
        rows, _ = load_task(self.out, task)
        self.assertEqual(rows[-1]["qid"], "1271")
        self.assertEqual([r["answer"] for r in rows[:3]], [["51"], ["no"], ["red", "blue"]])
        self.assertTrue(all(r["answerable"] for r in rows))

    def test_iirc_bad_type_and_wrong_count(self):
        args = self.args("iirc")
        for rows in ([], [{"answer": {"type": "unexpected"}}]):
            with self.assertRaises(ValueError):
                prepare(**args, source=self.write("source", [{"questions": rows}]))


if __name__ == "__main__":
    unittest.main()
