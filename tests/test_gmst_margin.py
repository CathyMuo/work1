"""无网络、无模型的合成协议测试。"""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gmst_margin.__main__ import launch
from gmst_margin.jobs import check_gpu, environment
from gmst_margin.protocol import (GENERATION, PINS, TERMS, atomic, configuration, decision,
                                  demo_hash, digest, file_hash, load, next_threshold)
from gmst_margin.retrieval import Search, _dial, settings
from gmst_margin.scoring import COUNTERS, DISABLED, compare, outputs, scored
from gmst_margin.worker import observe_loaders, validate_trigger


def lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class TestProtocol(unittest.TestCase):
    def test_trigger(self):
        args = (Path("."), "model", "wiki", "results")
        g, m = [configuration(*args, arm, .3047, "train", 200) for arm in ("fusion", "margin")]
        self.assertEqual({k for k in g if g[k] != m[k]}, {f"trigger_{k}_weight" for k in TERMS})
        self.assertEqual((m["seed"], m["trigger_policy"], m["trigger_ablation"]),
                         (42, "js_kl_margin", "none"))
        weights = dict(margin=1., shift=0., grounding=0.)
        engine = SimpleNamespace(**m, trigger_component_weights=weights, trigger_use_ewma=True,
                                 trigger_use_content_word_gate=True, retriever_type="BM25")
        self.assertEqual(validate_trigger(engine, m), weights)
        for key, value in (("trigger_policy", "margin"), ("trigger_margin_weight", .45),
                           ("trigger_use_ewma", False), ("trigger_use_content_word_gate", False),
                           ("trigger_ablation", "drop_grounding"), ("hallucination_threshold", .25)):
            with self.subTest(key=key), patch.object(engine, key, value), self.assertRaises(ValueError):
                validate_trigger(engine, m)

    def test_threshold_and_boundaries(self):
        trials = []
        for calls, tau in zip([500, 390, 415, 400], [.325, .4875, .4063, .4469]):
            self.assertIsNone(decision(trials))
            self.assertEqual(next_threshold(trials), tau)
            trials.append(dict(calls=calls, tau=tau))
        self.assertEqual(decision(trials)["tau"], .4875)
        for value in (375, 415):
            self.assertEqual(decision([dict(calls=value, tau=.1)] * 4)["state"], "selected")
        self.assertIsNone(decision([dict(calls=374)] * 5))
        self.assertEqual(decision([dict(calls=416)] * 6)["state"], "calibration_failed")
        paired = compare([2, 0] * 5, [0, 2] * 4 + [0, 1])
        self.assertTrue(paired["close_calls"])
        self.assertEqual(paired["mean_item_gap"], 1.9)
        self.assertFalse(compare([1] * 10, [0] * 10)["close_calls"])

    def test_private_search(self):
        for url in ("https://u:p@local/wiki", "http://local/wiki/b", "http://local", "http://local/w?q=1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                settings(url, "es", "")
        with self.assertRaises(ValueError):
            settings("http://local/wiki", "shim", "")
        with patch("socket.getaddrinfo", return_value=[(0, 0, 0, "", ("::1", 1)),
                                                       (0, 0, 0, "", ("2001:db8::1", 1))]), \
                patch("socket.socket") as conn, self.assertRaises(ValueError):
            _dial(("local", 1), 1)
        conn.assert_not_called()
        service = Search(settings("http://local/wiki", "shim", "0"*64))
        with patch.object(service, "request", return_value={"hits": {"hits": [
                {"_source": {"txt": "mock"}}] * 3}}) as call:
            self.assertFalse(service.probe()["matches_historical_es"])
            self.assertEqual(call.call_count, 2)
            self.assertIn("size=3", call.call_args.args[0])
        with self.assertRaises(ValueError):
            service.binding("other", None, False, 1)

    def test_offline_and_allocation(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2", "https_proxy": "proxy"}):
            with self.assertRaises(ValueError):
                check_gpu("1")
            env = environment("")
            self.assertNotIn("https_proxy", env)
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")

    def test_observation(self):
        net = SimpleNamespace(config=SimpleNamespace(model_type="qwen3"), dtype="torch.bfloat16",
                              parameters=lambda: [SimpleNamespace(device=SimpleNamespace(type="cuda"))],
                              generate=lambda **kw: SimpleNamespace(sequences=SimpleNamespace(shape=(1, 10))),
                              register_forward_pre_hook=lambda *a, **kw: None)
        def loader(path, local_files_only):
            self.assertTrue(local_files_only)
            return net
        module = SimpleNamespace(AutoTokenizer=type("T", (), dict(from_pretrained=staticmethod(loader))),
                                 AutoModelForCausalLM=type("M", (), dict(from_pretrained=staticmethod(loader))))
        stats = Counter()
        observe_loaders(module, "frozen", stats, "score")
        model = module.AutoModelForCausalLM.from_pretrained("frozen")
        model.generate(input_ids=SimpleNamespace(shape=(1, 6)), max_new_tokens=20)
        self.assertEqual((stats["model_calls"], stats["input_tokens"], stats["output_tokens"]), (1, 6, 4))
        with self.assertRaises(ValueError):
            model.generate(max_new_tokens=128)
        with self.assertRaises(ValueError):
            module.AutoTokenizer.from_pretrained("elsewhere")


class TestSyntheticRun(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.job, self.assets = root / "job", root / "assets"
        (root / "model").mkdir()
        src = self.assets / "src"
        src.mkdir(parents=True)
        ex = [dict(question=f"example {i}", cot="x", answer="blue") for i in range(8)]
        (src / "data.py").write_text(f"class HotpotQA:\n    examplars: list = {ex!r}\n")
        pins = dict(engine={"data.py": file_hash(src / "data.py")}, model={},
                    demos=demo_hash([f"Question: example {i}\nAnswer: x So the answer is blue."
                                      for i in range(8)]))
        for split, n in (("train", 200), ("dev", 1000)):
            ids = [f"{split}{i}" for i in range(n)]
            rows = [dict(_id=q, question=q+" question", answer="blue", context=[]) for q in ids]
            atomic(self.assets / (split+"-qids.json"), ids)
            atomic(self.assets / (split+".json"), rows)
            pins[split] = dict(n=n, order=sha256("".join(q+"\n" for q in ids).encode()).hexdigest(),
                               content=digest([[r["_id"], r["question"], "blue"] for r in rows]))
        self.calls = {"train-fusion": 395, "dev-fusion": 1800, "dev-margin": 1901}
        self.calls.update({f"train-margin-{i}": c for i, c in enumerate([560, 330, 410, 380], 1)})
        self.seen = Counter()
        self.interrupt = None
        for ctx in (patch.dict(PINS, pins),
                    patch.dict(os.environ, ASSETS=str(self.assets), JOB=str(self.job), GPU="0",
                               QWEN3_DIR=str(root / "model"), BM25_KIND="es", BM25_URL="http://local/wiki"),
                    patch("gmst_margin.jobs.packages", return_value={"mock": True}),
                    patch.object(Search, "probe", return_value={"matches_historical_es": False}),
                    patch("gmst_margin.jobs.check_gpu", return_value="cpu-test"),
                    patch("gmst_margin.jobs.execute", side_effect=self.worker)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def worker(self, phase, attempt, options, card, fd):
        if phase == "probe":
            self.assertEqual(card, "")
            return
        label = attempt.parent.parent.name
        self.seen[label, phase] += 1
        if self.interrupt == (label, phase):
            raise InterruptedError
        cfg = load(options["config"])
        result = Path(options["result"])
        n = cfg["sample"]
        stats = dict(model_calls=n, input_tokens=n, output_tokens=n, attention_forwards=0,
                     peak_allocated=0, peak_reserved=0)
        if phase == "infer":
            result.mkdir(parents=True)
            atomic(result / "config.json", dict(cfg, config_path=options["config"], output_dir=str(result)))
            total = self.calls.get(label, 10)
            stats.update(searches=total, risk_checks=n,
                         weights={k: cfg[f"trigger_{k}_weight"] for k in TERMS})
            predictions = []
            for i, qid in enumerate(load(cfg["qid_list_path"])[:n]):
                count = total // n + int(i < total % n)
                answer = "red" if i == 1 and label == "dev-fusion" else "blue"
                text = "x Note: the answer is red" if i == 0 else "So the answer is " + answer + "."
                predictions.append(dict(dict.fromkeys(COUNTERS+DISABLED, 0), qid=qid, prediction=text,
                                        retrieve_count=count, hallucinated_count=count))
            lines(result / "output.txt", predictions)
        else:
            stats["model_calls"] = 1
            preds = [json.loads(s) for s in (result / "output.txt").read_text().splitlines()]
            details = []
            for i, row in enumerate(preds):
                ok = int(i != 1 or label != "dev-fusion")
                details.append(dict(qid=row["qid"], final_pred="blue" if ok else "red",
                                    EM=str(ok), F1=str(float(ok))))
            lines(result / "details.txt", details)
            mean = sum(float(r["F1"]) for r in details) / n
            metrics = dict(EM=mean, F1=mean, Accuracy=mean)
            metrics.update({k: sum(r[k] for r in preds) / n for k in COUNTERS})
            (result / "result.tsv").write_text("".join(f"{k},{v}\n" for k, v in metrics.items()))
        atomic(attempt / "generation.json", GENERATION)
        atomic(attempt / "observation.json", stats)

    def test_resume_and_reverse(self):
        self.assertEqual(launch("dry-run")["input_sizes"], dict(train=200, dev=1000))
        self.assertFalse(self.job.exists())
        launch("check")
        self.assertFalse(self.seen)
        self.interrupt = ("dev-margin", "score")
        with self.assertRaises(InterruptedError):
            launch("all")
        self.assertFalse((self.job / "summary.json").exists())
        self.assertEqual(load(self.job / "state.json")["state"], "stopped")
        self.interrupt = None
        report = launch("run")
        self.assertEqual(self.seen["dev-margin", "score"], 2)
        self.assertEqual(self.seen["dev-margin", "infer"], 1)
        self.assertEqual(report["selection"]["calls"], 410)
        self.assertEqual(report["state"], "different_call_points")
        self.assertLess(report["paired"]["delta_f1"], 0)
        score = report["formal"]["fusion"]["scoring"]
        self.assertEqual((score["missing"], score["f1"], score["empty_f1"]), (1, 99.9, 99.8))
        self.assertEqual(report, launch("all"))
        self.assertEqual(self.seen["dev-fusion", "infer"], 1)
        atomic(self.job / "selection.json", {"tau": 0})
        with self.assertRaisesRegex(ValueError, "封存"):
            launch("run")

    def test_failed_calibration(self):
        self.calls.update({f"train-margin-{i}": 500 for i in range(1, 7)})
        with self.assertRaisesRegex(ValueError, "训练调用失配"):
            launch("all")
        self.assertFalse((self.job / "dev-fusion").exists())
        self.assertEqual(len(load(self.job / "selection.json")["trials"]), 6)

    def test_restart_whole_inference_and_guard(self):
        self.interrupt = ("smoke-fusion", "infer")
        with self.assertRaises(InterruptedError):
            launch("smoke")
        self.interrupt = None
        launch("smoke")
        self.assertEqual(self.seen["smoke-fusion", "infer"], 2)
        root = self.job / "smoke-fusion" / "infer"
        self.assertEqual(len(list(root.glob("*/request.json"))), 2)
        path = root / load(root / "sealed.json")["attempt"] / "results" / "0" / "output.txt"
        path.write_text(path.read_text().replace("is red", "is bad"))
        with self.assertRaisesRegex(ValueError, "封存"):
            launch("smoke")

    def test_invalid_order_and_scoring(self):
        path = self.assets / "train.json"
        rows = load(path)
        atomic(path, rows[::-1])
        with self.assertRaisesRegex(ValueError, "顺序"):
            launch("dry-run")
        atomic(path, rows)
        launch("smoke")
        root = self.job / "smoke-fusion" / "score"
        directory = root / load(root / "sealed.json")["attempt"] / "results" / "0"
        preds = outputs(directory, rows[:10])
        with self.assertRaisesRegex(ValueError, "缺标"):
            scored(directory, rows[:10], preds, 2)
        for bad in (preds[:-1], preds[::-1], [preds[0]]*10):
            lines(directory / "output.txt", bad)
            with self.assertRaisesRegex(ValueError, "缺题"):
                outputs(directory, rows[:10])

    def test_fusion_drift(self):
        self.calls["train-fusion"] = 416
        with self.assertRaisesRegex(ValueError, "训练调用失配"):
            launch("all")
        self.assertEqual(load(self.job / "selection.json")["state"], "fusion_outside_target")
        self.assertNotIn(("train-margin-1", "infer"), self.seen)


if __name__ == "__main__":
    unittest.main()
