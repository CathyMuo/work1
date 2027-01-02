"""No model, network, package downloads or private inputs required."""

from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from gmst_margin import worker
from gmst_margin.__main__ import launch
from gmst_margin.protocol import (PINS, atomic, demo_hash, digest, engine_identity,
                                  file_hash, inspect_engine)
from gmst_margin.retrieval import Search
from scripts import gmst_offline as offline
from steprag.text import em_f1, tail_after_marker


class PortableTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "src"
        pins = {}
        for split in ("train", "dev"):
            row = dict(_id=split, question=split + " question", answer="yes", context=[])
            atomic(self.root / (split + "-qids.json"), [split])
            atomic(self.root / (split + ".json"), [row])
            pins[split] = dict(n=1, order=sha256((split + "\n").encode()).hexdigest(),
                               content=digest([[split, row["question"], "yes"]]))
        files = {p.name: file_hash(p) for p in self.root.glob("*.json")}
        self.assertEqual(set(files), set(PINS["assets"]))
        for ctx in (patch.dict(PINS, **pins, assets=files),
                    patch.object(offline, "DATA", files),
                    patch.dict(os.environ, ASSETS=str(self.root), JOB=str(self.root.parent / "unused"),
                               BM25_URL="http://localhost/wiki", BM25_KIND="es")):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_whole_set_and_repeat(self):
        self.assertEqual(offline.engine(self.root), 1)
        with self.assertRaisesRegex(ValueError, "缺少 data.py"):
            launch("dry-run")
        adapter = self.src / offline.ADAPTER
        before = adapter.stat()
        self.assertEqual(offline.engine(self.root, portable=True), 5)
        self.assertEqual(set(PINS["portable_v1"]), set(PINS["engine"]))
        self.assertEqual({name for name, h in PINS["portable_v1"].items()
                          if h == PINS["engine"][name]}, {offline.ADAPTER})
        self.assertEqual(launch("dry-run")["engine"], digest(PINS["portable_v1"]))
        self.assertEqual(launch("dry-run")["engine_profile"], "portable_v1")
        self.assertEqual(offline.engine(self.root, portable=True), 0)
        self.assertEqual(adapter.stat().st_ino, before.st_ino)
        self.assertEqual(adapter.stat().st_mtime_ns, before.st_mtime_ns)
        self.assertEqual(len(inspect_engine(self.src)), 8)

    def test_conflict_before_copy(self):
        self.src.mkdir()
        conflict = self.src / "retriever.py"
        conflict.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "指纹"):
            offline.engine(self.root, portable=True)
        self.assertEqual(list(self.src.iterdir()), [conflict])
        self.assertEqual(conflict.read_bytes(), b"different")
        conflict.unlink()
        conflict.symlink_to(offline.PUBLIC / conflict.name)
        with self.assertRaisesRegex(ValueError, "链接"):
            offline.engine(self.root, portable=True)
        with self.assertRaisesRegex(ValueError, "混装"):
            offline.engine(self.root, self.src, portable=True)

    def test_context_bytes_required(self):
        source = self.root / "dev.json"
        original = source.read_bytes()
        source.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "指纹"):
            offline.engine(self.root, portable=True)
        self.assertFalse(self.src.exists())
        source.write_bytes(original)
        self.assertEqual(offline.engine(self.root, portable=True), 6)
        value = json.loads(source.read_text())
        value[0]["context"] = [["other", ["changed"]]]
        atomic(source, value)
        with self.assertRaisesRegex(ValueError, "指纹"):
            launch("dry-run")

    def test_mix_corruption_extra_and_wrong_worker_version(self):
        offline.engine(self.root, portable=True)
        extra = self.src / "helper.py"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "额外"):
            engine_identity(self.src)
        extra.unlink()
        opts = self.root / "worker.json"
        atomic(opts, dict(src=str(self.src), engine=dict(profile="historical",
                                                         sha256=digest(PINS["engine"]))))
        for phase in ("probe", "infer", "score"):
            with patch.object(sys, "argv", ["worker", phase, str(opts)]):
                with self.assertRaisesRegex(ValueError, "封存"):
                    worker.main()
        for name in PINS["portable_v1"]:
            path = self.src / name
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            with self.assertRaisesRegex(ValueError, "指纹"):
                launch("dry-run")
            # This one changed file could be valid in another set. Still reject the mix.
            with patch.dict(PINS["engine"], {name: file_hash(path)}):
                with self.assertRaisesRegex(ValueError, "混装"):
                    engine_identity(self.src)
            path.write_bytes(data)

    def test_switch_stops_before_job_mutation(self):
        offline.engine(self.root, portable=True)
        with TemporaryDirectory() as temp:
            job = Path(temp) / "job"
            atomic(job / "protocol.json", dict(schema=2, engine=dict(profile="historical",
                                                                      sha256=digest(PINS["engine"]))))
            before = file_hash(job / "protocol.json")
            with patch.dict(os.environ, JOB=str(job), QWEN3_DIR=str(Path(temp) / "model")):
                with self.assertRaisesRegex(ValueError, "封存"):
                    launch("check")
            self.assertFalse((job / "state.json").exists())
            self.assertFalse((job / "accounting.json").exists())
            self.assertEqual(file_hash(job / "protocol.json"), before)

    def test_hotpot_examples_and_metric_edge_cases(self):
        offline.engine(self.root, portable=True)
        qa = runpy.run_path(str(self.src / "data.py"))["HotpotQA"]
        atomic(self.root / "hotpotqa-dev.json", [dict(_id="q", question="Where?", answer="X")])
        data = qa(self.root)
        data.format(8)
        case = data.dataset[0]
        self.assertEqual(demo_hash([ex["case"] for ex in case["demo"]]), PINS["demos"])
        self.assertEqual(case["case"], "Answer the following question by reasoning step-by-step, "
                         "following the example above.\nQuestion: Where?\nAnswer:")
        for text, gold in (("the answer is The Big City.</s>", "Big"),
                           ("the answer is no.", "no noise"),
                           ("the answer is A.<|endoftext|>", ""),
                           ("missing", "Paris"), ("the answer is YES.", "yes")):
            pred = data.get_real_prediction(text)
            self.assertEqual(pred, tail_after_marker(text, "hotpotqa"))
            self.assertEqual((data.exact_match_score(pred, gold)["correct"],
                              data.f1_score(pred, gold)["f1"]), em_f1(pred, [gold]))

    def test_bm25_requires_binding_and_preserves_order(self):
        offline.engine(self.root, portable=True)
        cls = runpy.run_path(str(self.src / "retriever.py"))["BM25"]
        with self.assertRaises(RuntimeError):
            cls("wiki")
        backend = Search(dict(index="wiki"))
        values = ["second", "first", "second"]
        response = {"hits": {"hits": [{"_source": {"txt": t}} for t in values]}}
        with patch.dict(cls.__init__.__globals__, BM25Search=backend.binding), \
                patch.object(backend, "request", return_value=response) as send:
            engine = cls("wiki")
            self.assertEqual(engine("some terms", topk=3), values)
            send.assert_called_once_with("/_search?search_type=dfs_query_then_fetch&size=3", {
                "query": {"multi_match": dict(query="some terms", type="best_fields",
                                              fields=["txt", "title"], tie_breaker=0.5)}})
            self.assertEqual(backend.calls, 1)
