"""Network-free exercise of the actual matrix, both triggers, and fail-closed resumes."""
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from quco import __main__ as cli
from quco import factory, plan
from quco.core import infer, inspect_sentences
from quco.rescore import rescore
from quco.data import SHOTS, SIZES, TASKS
from quco.plan import MATRIX, atomic, file_hash, read
from quco.results import combine, partition, work
from quco.services import ServiceError

SECTION = dict(context_header="Context:\n", doc_format="{index}: {doc}\n",
               post_doc="", instruction="Solve\n")
PROMPTS = dict(new_prompt_v1=dict(initial=SECTION, hallucination=SECTION),
               entity_extraction_prompt="tuple {}", entity_extraction_prompt_for_question="ask {}")


class Synthetic:
    eos = "<stop>"

    def __init__(self, cfg, model):
        self.seeds = []

    def begin(self, seed):
        self.seeds.append(seed)
        self.stats = {f"{kind}_{field}": 0 for kind in ("answer", "extract")
                      for field in ("calls", "input", "output")}

    def generate(self, text, extractor):
        kind = "extract" if extractor else "answer"
        self.stats[kind + "_calls"] += 1
        self.stats[kind + "_input"] += len(text)
        if extractor:
            result = '[["node"]]' if text.startswith("ask ") else (
                '[["node","edge","target"],["node","link"]]')
        elif "passage node edge" in text:
            result = "Verified. So the answer is yes."
        else:
            result = "Candidate."
        self.stats[kind + "_output"] += len(result)
        return result

    def sentences(self, text):
        return [x + "." for s in text.split(".") if (x := s.strip())]

    def peaks(self):
        return dict(reserved_mib=20, allocated_mib=10)

    length = staticmethod(len)
    query = staticmethod(str)


def transport(url, suffix, payload, timeout):
    if suffix:
        q = payload["query"]["multi_match"]["query"]
        return {"hits": {"hits": [{"_source": {"txt": f"passage {q} {n}"}} for n in range(3)]}}
    return {"count": 0 if "AND" in payload["query"] else 1}


class MatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / "settings.json"
        self.out = root / "run"
        self.cfg = {"seed": 42, "shards": 2, "smoke_n": 1, "cohort": "alternate",
                    "output": str(self.out), "data": str(root / "qa"),
                    "templates": str(root / "prompts.json"), "spacy": str(root / "spacy"),
                    "extractor": str(root / "extractor"),
                    "models": {m: str(root / m) for m in plan.MODELS},
                    "services": {"bm25_url": "http://localhost/wiki", "bm25_index": "wiki",
                                 "count_url": "http://localhost/count", "count_mode": "service",
                                 "bm25_snapshot": "test", "count_index": "test"}}
        atomic(self.source, self.cfg)
        atomic(root / "prompts.json", PROMPTS)
        atomic(root / "spacy" / "meta.json", {"lang": "en"})
        atomic(root / "spacy" / "config.cfg", {})
        for name in ("qwen25", "qwen3", "extractor"):
            model = root / name
            atomic(model / "config.json", {"model_type": "qwen3" if name == "qwen3" else "qwen2",
                                           "hidden_size": 4096 if name == "qwen3" else 3584,
                                           "num_hidden_layers": 36 if name == "qwen3" else 28})
            for f in ("tokenizer_config.json", "tokenizer.json", "generation_config.json",
                      "model.safetensors"):
                atomic(model / f, {})
        for task in TASKS:
            folder = root / "qa" / task
            ids = [f"private-id-{i}" for i in range(5)]
            atomic(folder / "qids.json", ids)
            atomic(folder / "demos.json", [
                f"Question: Demo {j}?\nAnswer: So the answer is yes." for j in range(SHOTS[task])])
            with (folder / "questions.jsonl").open("w") as fh:
                for qid in ids:
                    fh.write(json.dumps(dict(qid=qid, question="Synthetic?", version="synth",
                                             answer="yes", answerable=True, aliases=[],
                                             split="train" if task == "strategyqa" else "dev")) + "\n")
        self.addCleanup(os.umask, os.umask(0o077))
        for mock in (patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}),
                     patch.dict(SIZES, {t: 5 for t in TASKS}),
                     patch.object(plan, "PROMPT_SHA", file_hash(root / "prompts.json")),
                     patch.object(plan.metadata, "version", return_value="test"),
                     patch("quco.results.LocalModels", Synthetic),
                     patch("quco.services._post", side_effect=transport),
                     patch("socket.socket", side_effect=AssertionError("network forbidden"))):
            mock.start()
            self.addCleanup(mock.stop)
        self.call("check")
        self.plan = read(self.out / "protocol.json")

    def call(self, *args):
        with redirect_stdout(io.StringIO()):
            cli.main([*args, "--config", str(self.source)])

    def test_factory_smoke_and_run_with_offline_workers(self):
        root = self.source.parent
        shutil.copyfile(self.source, root / "config.json")
        hashes = {t: file_hash(root / "qa" / t / "demos.json") for t in TASKS}

        def local(cfg, source, phase, jobs, slots):
            for cell, part in jobs:
                work(cfg, self.plan, cell, phase, part)

        with patch.dict(factory.DEMO_SHA, hashes), \
                patch.dict(os.environ, JOB=str(root), GPUS="0", P="2"), \
                patch.object(cli, "dispatch", side_effect=local) as dispatch, \
                patch.object(cli.subprocess, "check_output", return_value="40000"), \
                redirect_stdout(io.StringIO()):
            factory.main(["smoke"])
            factory.main(["run"])
            factory.main(["run"])
        self.assertEqual(dispatch.call_count, 2)
        self.assertEqual(set(read(self.out / "summary.json")["cells"]), set(MATRIX))

    def test_smoke_and_matrix(self):
        def local(cfg, source, phase, jobs, slots):
            for cell, part in jobs:
                work(cfg, self.plan, cell, phase, part)
        with patch.object(cli, "dispatch", side_effect=local) as launch, \
                patch.object(cli.subprocess, "check_output", return_value="40000"):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                self.call("run", "--gpus", "0,1")
            self.call("smoke", "--gpus", "0,1")
            self.call("run", "--gpus", "0,1", "--per-gpu", "3")
            self.assertEqual(len(launch.call_args.args[-1]), 6)
            self.call("run", "--gpus", "0")
            self.assertEqual(launch.call_count, 2)
            self.call("merge")
        result = read(self.out / "summary.json")
        self.assertEqual(set(result["cells"]), set(MATRIX))
        self.assertNotIn("private-id", json.dumps(result))
        self.assertNotIn("Synthetic?", json.dumps(result))
        for cell, record in result["cells"].items():
            self.assertEqual(record["n"], 5)
            self.assertEqual(record["accuracy" if "strategyqa" in cell else "f1"], 100)
            self.assertEqual(record["totals"]["extract_calls"], 10)
            self.assertEqual(record["totals"]["repairs"], 5)
            self.assertEqual(record["totals"]["bm25_calls"], 15)
            self.assertEqual(record["totals"]["count_misses"], 4)
        folder, _ = partition(self.cfg, MATRIX[0], "formal", 0)
        item = folder / "items/0.json"
        duplicate = folder / "items/6.json"
        shutil.copyfile(item, duplicate)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.call("merge")
        self.assertFalse((self.out / "summary.json").exists())
        duplicate.unlink()
        item.unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.call("merge")

    def test_failed_part_restarts_at_first_missing_item(self):
        cell = MATRIX[-1]
        folder, _ = partition(self.cfg, cell, "formal", 0)
        seen = []

        def fail_second(*args):
            if seen:
                raise ServiceError("synthetic service failure")
            seen.append(1)
            return infer(*args)

        with patch("quco.results.infer", side_effect=fail_second), self.assertRaises(ServiceError):
            work(self.cfg, self.plan, cell, "formal", 0)
        saved = folder / "items/0.json"
        original = saved.read_bytes()
        self.assertFalse((folder / "done.json").exists())
        with patch("quco.results.infer", wraps=infer) as calls:
            work(self.cfg, self.plan, cell, "formal", 0)
            self.assertEqual(calls.call_count, 2)
        self.assertEqual(saved.read_bytes(), original)
        self.assertEqual(len(list((folder / "attempts").glob("*.json"))), 2)
        work(self.cfg, self.plan, cell, "formal", 1)
        self.assertEqual(combine(self.cfg, self.plan, cell, "formal")["n"], 5)
        saved.write_text(saved.read_text().replace("Verified", "tampered"))
        with self.assertRaisesRegex(ValueError, "modified"):
            combine(self.cfg, self.plan, cell, "formal")

    def test_common_rescore(self):
        root = Path(self.cfg["data"])
        path = self.out / "raw"
        lines = [json.dumps(dict(qid=f"private-id-{i}",
                                 prediction="the answer is yes." if i else "yes")) for i in range(5)]
        path.write_text(chr(10).join(lines))
        result = rescore(root, "hotpotqa", path)
        self.assertEqual((result["f1"], result["missing"]), (80, 1))
        path.write_text(chr(10).join(reversed(lines)))
        with self.assertRaisesRegex(ValueError, "order"):
            rescore(root, "hotpotqa", path)

    def test_strict_count_boundaries_and_repair(self):
        from quco.services import Services
        lm = Synthetic(self.cfg, "qwen25")
        svc = Services(self.cfg["services"], self.out / "counts")
        lm.begin(42)
        with patch.object(svc, "count", side_effect=[1, 20]):
            self.assertEqual(inspect_sentences(lm, svc, PROMPTS, "One."), ("One.", []))
        with patch.object(svc, "count", side_effect=[0, 20]):
            self.assertEqual(inspect_sentences(lm, svc, PROMPTS, "One."), ("", ["node edge"]))
        with patch.object(lm, "generate", return_value="bad extraction"):
            with self.assertRaisesRegex(ValueError, "extractor"):
                inspect_sentences(lm, svc, PROMPTS, "One.")
        for task, limit in (("2wikimultihopqa", 1000), ("hotpotqa", 100000)):
            with patch.object(svc, "count", side_effect=[limit, 0, 20]):
                text, stats = infer(lm, svc, PROMPTS, task, {"question": "Example?"}, [])
            self.assertIn("Verified. So the answer is yes.", text)
            self.assertEqual((stats["initial_search"], stats["repairs"]), (0, 1))

    def test_failed_recheck_blocks_launch(self):
        with patch("quco.services._post", side_effect=ServiceError("blocked")):
            with self.assertRaises(ServiceError):
                self.call("check")
        probe = read(self.out / "probe.json")
        self.assertFalse(probe["ok"])
        self.assertEqual(probe["counters"]["bm25_errors"], 1)
        with self.assertRaisesRegex(ValueError, "last probe failed"):
            self.call("smoke", "--gpus", "0")
        self.call("check")
        self.assertTrue(read(self.out / "probe.json")["ok"])

    def test_incompatible_resume(self):
        with self.assertRaisesRegex(ValueError, "reference"):
            plan.inputs(dict(self.cfg, cohort="reference"))
        atomic(self.source, dict(self.cfg, seed=99))
        with self.assertRaisesRegex(ValueError, "changed"):
            self.call("run", "--gpus", "0")
        with self.assertRaisesRegex(ValueError, "drift"):
            plan.build(dict(self.cfg, seed=99), self.plan)

    def test_separate_worker_processes(self):
        # Keep the CLI, environment handoff, locks, readers and journals real.
        # Replace only external resources inside a fresh Python interpreter.
        bootstrap = """
import os, sys
sys.path.insert(0, 'tests')
from unittest.mock import patch
from test_quco_matrix import Synthetic, transport
from quco import __main__, results, plan, services
from quco.data import SIZES
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0', '1')
assert os.environ['HF_HUB_OFFLINE'] == '1'
for task in SIZES:
    SIZES[task] = 5
plan.metadata.version = lambda package: 'test'
plan.PROMPT_SHA = plan.file_hash(Path(sys.argv[sys.argv.index('--config') + 1]).parent / 'prompts.json')
results.LocalModels = Synthetic
services._post = transport
with patch('socket.socket', side_effect=AssertionError('network forbidden')):
    __main__.main()
"""
        launch = cli.subprocess.Popen

        def child(cmd, **kwargs):
            self.assertEqual(cmd[1:4], ["-B", "-m", "quco"])
            return launch([cmd[0], "-B", "-c", bootstrap, *cmd[4:]], **kwargs)

        with patch.object(cli.subprocess, "check_output", return_value="50000"), \
                patch.object(cli.subprocess, "Popen", side_effect=child):
            for phase in ("smoke", "run"):
                self.call(phase, "--gpus", "0,1", "--only", MATRIX[0])
        attempts = list((self.out / "formal").glob("*/*/attempts/*.json"))
        self.assertEqual({read(p)["gpu"] for p in attempts}, {"0", "1"})
        self.assertEqual(len({read(p)["pid"] for p in attempts}), 2)

    def test_scheduler_isolation(self):
        for value in ("", "0,0", "-1", "0,2"):
            with self.assertRaises(ValueError):
                cli.gpu_list(value)
        with patch.object(cli.subprocess, "check_output", return_value="50000"):
            self.assertEqual(cli.slots_for(["0"], 3, 20000), ["0"])
        with patch.object(cli.subprocess, "Popen") as popen:
            popen.return_value.poll.return_value = 1
            with self.assertRaises(RuntimeError):
                cli.dispatch(self.cfg, self.source, "formal", [(MATRIX[0], 0)], ["1"])
            self.assertEqual(popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "1")

    def test_miss_during_question_analysis_is_not_zero(self):
        from quco.services import Services
        lm = Synthetic(self.cfg, "qwen3")
        lm.begin(42)
        svc = Services(self.cfg["services"], self.out / "counts")
        with patch.object(svc, "count", side_effect=ServiceError("miss")), self.assertRaises(ServiceError):
            infer(lm, svc, PROMPTS, "iirc", {"question": "Synthetic?"}, [])
        self.assertEqual(svc.stats["bm25_calls"], 0)


if __name__ == "__main__":
    unittest.main()
