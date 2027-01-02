"""无网络、无模型的合成协议测试。"""
from collections import Counter
from hashlib import sha256
import fcntl
import json
import signal
import subprocess
import sys
import threading
from concurrent.futures import Future
from itertools import product
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gmst_margin.__main__ import calibrate, candidate, launch
from gmst_margin.jobs import environment, execute
from gmst_margin.parallel import allocation, cancellation, check_gpu, requested, run_child, verify_visible
from gmst_margin.protocol import (GENERATION, PINS, TERMS, atomic, configuration, decision,
                                  demo_hash, digest, file_hash, load, next_threshold)
from gmst_margin.retrieval import Search, _dial, settings
from gmst_margin.scoring import COUNTERS, DISABLED, compare, outputs, scored
from gmst_margin.worker import observe_loaders, validate_trigger


def gpu(card):
    return dict(index=card, uuid="GPU-00000000-0000-0000-0000-" + card.zfill(12),
                driver="mock-driver", name="NVIDIA H800", memory_mib=81000)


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
        self.path = self.route([560, 330, 410, 380])
        self.barriers = {}
        self.by_card = {}
        self.mutex = threading.Lock()
        self.active = set()
        self.seen = Counter()
        self.interrupt = None
        for ctx in (patch.dict(PINS, pins),
                    patch.dict(os.environ, ASSETS=str(self.assets), JOB=str(self.job), GPU="0",
                               GPUS="", GMST_LOOKAHEAD="0",
                               QWEN3_DIR=str(root / "model"), BM25_KIND="es", BM25_URL="http://local/wiki"),
                    patch("gmst_margin.jobs.packages", return_value={"mock": True}),
                    patch.object(Search, "probe", return_value={"matches_historical_es": False}),
                    patch("gmst_margin.jobs.check_gpu", side_effect=gpu),
                    patch("gmst_margin.parallel.check_gpu", side_effect=gpu),
                    patch("gmst_margin.jobs.run_child", side_effect=self.worker)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def route(self, totals):
        trials = []
        for i, count in enumerate(totals, 1):
            tau = next_threshold(trials)
            self.calls[candidate(i, tau)[0]] = count
            trials.append(dict(tau=tau, calls=count))
        return trials

    def worker(self, command, stop, *, env, cwd, pass_fds, stdout, stderr):
        self.assertEqual(command[:4], [sys.executable, "-B", "-m", "gmst_margin.worker"])
        self.assertEqual(stderr, subprocess.STDOUT)
        phase, path = command[4:]
        attempt = Path(path).parent
        options = load(path)
        card = env["CUDA_VISIBLE_DEVICES"]
        if phase == "probe":
            self.assertEqual(card, "")
            return
        label = attempt.parent.parent.name
        key = label, phase
        with self.mutex:
            self.assertNotIn(card, self.active)
            self.active.add(card)
            self.seen[key] += 1
            self.by_card[key] = card
        try:
            self.assertEqual(options["gpu"]["id"], digest(card))
            if key in self.barriers:
                self.barriers[key].wait(timeout=15)
            if self.interrupt == key:
                raise InterruptedError("mock stop")
            self.frozen_outputs(phase, attempt, options, label)
        finally:
            with self.mutex:
                self.active.remove(card)

    def frozen_outputs(self, phase, attempt, options, label):
        cfg = load(options["config"])
        result = Path(options["result"])
        n = cfg["sample"]
        stats = dict(model_calls=n, input_tokens=n, output_tokens=n, attention_forwards=0,
                     peak_allocated=0, peak_reserved=0)
        if phase == "infer":
            result.mkdir(parents=True)
            atomic(result / "config.json", dict(cfg, config_path=options["config"], output_dir=str(result)))
            total = self.calls.get(label, 395 if label.startswith('train-margin-') else 10)
            stats.update(searches=total, search_seconds=1.0, risk_checks=n,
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
        self.route([500] * 6)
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
        self.assertNotIn((candidate(1, .325)[0], "infer"), self.seen)

    def four_cards(self):
        os.environ.update(GPU="", GPUS="3,1,0,2", GMST_LOOKAHEAD="1")

    def test_four_cards_agree_with_serial(self):
        serial = launch("all")
        self.assertEqual(load(self.job / "accounting.json")["sealed_inference_items"], 3020)
        self.job = self.job.parent / "parallel"
        os.environ["JOB"] = str(self.job)
        self.four_cards()
        root = candidate(1, .325)[0]
        low, high = candidate(2, .1625)[0], candidate(2, .4875)[0]
        for labels, phase in ((["smoke-fusion", "smoke-margin"], "infer"),
                              (["train-fusion", root, low, high], "infer"),
                              (["dev-fusion", "dev-margin"], "infer"),
                              (["dev-fusion", "dev-margin"], "score")):
            barrier = threading.Barrier(len(labels))
            self.barriers.update({(label, phase): barrier for label in labels})
        report = launch("all")
        self.assertFalse(self.active)
        self.assertEqual([self.by_card[k, "infer"] for k in ("train-fusion", root, low, high)],
                         [gpu(i)["uuid"] for i in "3102"])
        self.assertEqual(report["selection"], serial["selection"])
        self.assertEqual(report["selection"]["trials"], self.path)
        self.assertEqual(report["paired"], serial["paired"])
        self.assertEqual(report["per_item_sha256"], serial["per_item_sha256"])
        cost = load(self.job / "accounting.json")
        self.assertEqual((cost["sealed_inference_items"], cost["unused_items"]), (3420, 400))
        self.assertEqual(cost["unused_searches"], 790)
        self.assertEqual(cost["sealed_search_seconds"], 11)
        self.assertEqual(len({a["label"] for a in cost["attempts"] if a["phase"] == "infer"}), 11)
        self.assertEqual(len(list(self.job.glob("dev-*/infer/*/results/0/output.txt"))), 2)
        for arm in ("fusion", "margin"):
            self.assertEqual(len(load(self.job / "calls.json")[arm]), 1000)

    def test_ignored_failed_branch_and_fallback(self):
        self.four_cards()
        low = candidate(2, .1625)[0]
        self.interrupt = (low, "infer")
        chosen = launch("calibrate")
        self.assertEqual(chosen["trials"], self.path)
        row, = [a for a in load(self.job / "accounting.json")["attempts"] if a["label"] == low]
        self.assertEqual((row["state"], row["selection_role"]), ("failed", "unused"))
        self.interrupt = ("dev-fusion", "score")
        with self.assertRaises(InterruptedError):
            launch("run")
        self.assertTrue((self.job / "dev-margin" / "score" / "sealed.json").is_file())
        self.assertFalse((self.job / "summary.json").exists())
        self.interrupt = None
        os.environ.update(GPUS="", GPU="2")
        result = launch("all")
        self.assertEqual(self.seen["dev-fusion", "score"], 2)
        self.assertEqual(self.seen["dev-fusion", "infer"], 1)
        self.assertEqual(self.seen["dev-margin", "score"], 1)
        self.assertEqual(self.by_card["dev-fusion", "score"], gpu("2")["uuid"])
        self.assertEqual(self.seen[low, "infer"], 1)
        self.assertEqual(result["selection"], chosen)
        for changes in ({"GPU": "9"}, {"GMST_LOOKAHEAD": "0"}):
            with patch.dict(os.environ, changes), self.assertRaises(ValueError):
                launch("all")
        with patch("gmst_margin.parallel.socket.gethostname", return_value="new-host"), \
                self.assertRaisesRegex(ValueError, "封存"):
            launch("run")

    def test_required_failed_branch_retried(self):
        self.four_cards()
        high = candidate(2, .4875)[0]
        self.interrupt = (high, "infer")
        with self.assertRaises(InterruptedError):
            launch("run")
        self.assertFalse((self.job / "selection.json").exists())
        self.assertFalse(list(self.job.glob("dev-*")))
        self.interrupt = None
        self.assertEqual(launch("calibrate")["trials"], self.path)
        self.assertEqual(self.seen[candidate(1, .325)[0], "infer"], 1)
        self.assertEqual(self.seen[candidate(2, .1625)[0], "infer"], 1)
        self.assertEqual(self.seen[high, "infer"], 2)

    def test_parallel_failure_gates(self):
        self.four_cards()
        self.route([500] * 6)
        with self.assertRaisesRegex(ValueError, "训练调用失配"):
            launch("all")
        self.assertFalse(list(self.job.glob("dev-*")))
        self.assertEqual(load(self.job / "accounting.json")["unused_items"], 600)
        self.job = self.job.parent / "drift"
        os.environ["JOB"] = str(self.job)
        self.calls["train-fusion"] = 374
        with self.assertRaisesRegex(ValueError, "训练调用失配"):
            launch("all")
        self.assertEqual(load(self.job / "selection.json")["trials"], [])
        self.assertFalse(list(self.job.glob("dev-*")))
        self.assertEqual(load(self.job / "accounting.json")["unused_items"], 600)

    def test_on_demand_lock_and_version(self):
        os.environ.update(GPU="", GPUS="3,1", GMST_LOOKAHEAD="0")
        self.assertEqual(launch("calibrate")["trials"], self.path)
        self.assertEqual(load(self.job / "accounting.json")["unused_items"], 0)
        self.assertEqual(self.by_card[candidate(1, .325)[0], "infer"], gpu("1")["uuid"])
        with (self.job / "launcher.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                launch("run")
        atomic(self.job / "protocol.json", {"code": "old"})
        with self.assertRaisesRegex(ValueError, "封存"):
            launch("run")
        self.assertFalse(list(self.job.glob("dev-*")))


class TestDevices(unittest.TestCase):
    def test_execute_cpu_probe(self):
        # 只更换工作目录中的 worker。真实 execute 和 run_child 负责启动、传锁和合并日志。
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            package = root / "gmst_margin"
            package.mkdir()
            (package / "__init__.py").touch()
            (package / "worker.py").write_text(
                "import json, os, pathlib, sys\n"
                "phase, path = sys.argv[1:]\n"
                "options = json.loads(pathlib.Path(path).read_text())\n"
                "os.fstat(options['lock_fd'])\n"
                "print(phase, repr(os.environ['CUDA_VISIBLE_DEVICES']))\n"
                "print('probe stderr', file=sys.stderr)\n")
            with (root / "launcher.lock").open("a") as lock, patch("gmst_margin.jobs.REPO", root):
                fd = lock.fileno()
                execute("probe", root, {"lock_fd": fd}, "", fd, threading.Event())
            self.assertEqual((root / "worker.log").read_text().splitlines(),
                             ["probe ''", "probe stderr"])

    def test_masks_and_identity(self):
        def query(args, **kwargs):
            index = args[2]
            if index.startswith("GPU-"):
                index = str(int(index[-4:]))
            row = gpu(index)
            return ", ".join(str(row[field]) for field in
                             ("index", "uuid", "name", "driver", "memory_mib"))
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,0", "NVIDIA_VISIBLE_DEVICES": "all",
                                     "GMST_LOOKAHEAD": "0"}), \
                patch("subprocess.check_output", side_effect=query), TemporaryDirectory() as td:
            self.assertEqual(check_gpu(gpu("2")["uuid"]), gpu("2"))
            with self.assertRaises(ValueError):
                check_gpu(gpu("1")["uuid"])
            with self.assertRaisesRegex(ValueError, "重复"):
                allocation(Path(td), ["2", gpu("2")["uuid"]])
            plan, _ = allocation(Path(td), ["2", "0"])
            self.assertEqual(len(plan["devices"]), 2)
            _, devices = allocation(Path(td), ["0", "2"])
            self.assertEqual([d["index"] for d in devices], ["2", "0"])
            with patch.dict(os.environ, {"NVIDIA_VISIBLE_DEVICES": "0"}), self.assertRaises(ValueError):
                check_gpu("2")
        with TemporaryDirectory() as td, patch.dict(os.environ, GMST_LOOKAHEAD="0"):
            for key, value in (("name", "A100"), ("driver", "other"), ("memory_mib", 41000)):
                with patch("gmst_margin.parallel.check_gpu", side_effect=[gpu("0"), dict(gpu("1"), **{key:value})]), \
                        self.assertRaisesRegex(ValueError, "不一致"):
                    allocation(Path(td), ["0", "1"])
        for single, multi in (("", ""), ("0", "0,1"), ("", "1,1"), ("0,1", ""),
                              ("", "0,1,2,3,4"), ("", "1,,2"), ("", "01,2")):
            with patch.dict(os.environ, GPU=single, GPUS=multi), self.assertRaises(ValueError):
                requested()

    def test_child_visibility(self):
        device = gpu("0")
        props = SimpleNamespace(name=device["name"], uuid=device["uuid"][4:])
        torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1, is_bf16_supported=lambda: True,
                                                      get_device_properties=lambda _: props))
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=device["uuid"]):
            expected = dict(name=device["name"], id=digest(device["uuid"]))
            verify_visible(torch, expected)
            props.uuid = gpu("1")["uuid"]
            with self.assertRaises(ValueError):
                verify_visible(torch, expected)

    def test_child_reaped_on_stop(self):
        with TemporaryDirectory() as td, cancellation() as stop:
            pid = Path(td) / "child"
            code = ("import pathlib,os,time,sys; pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));"
                    "time.sleep(30)")
            def cancel():
                for _ in range(300):
                    if pid.exists():
                        break
                    stop.wait(.01)
                stop.set()
            thread = threading.Thread(target=cancel)
            thread.start()
            with self.assertRaises(InterruptedError):
                run_child([sys.executable, "-B", "-c", code, str(pid)], stop)
            thread.join()
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid.read_text()), 0)
        with cancellation() as stop:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            self.assertTrue(stop.is_set())
        with self.assertRaises(subprocess.CalledProcessError):
            run_child([sys.executable, "-B", "-c", "raise SystemExit(7)"], threading.Event())


class TestBisection(unittest.TestCase):
    def test_each_direction_and_stopping_depth(self):
        # 无关路径故意都给最优的 395；只允许串行算法实际走过的节点进入判决。
        for depth in (4, 5, 6):
            for sides in product((320, 450), repeat=depth-1):
                expected = []
                for calls in sides + (395,):
                    expected.append(dict(tau=next_threshold(expected), calls=calls))
                counts = {t["tau"]:t["calls"] for t in expected}
                def batch(tasks):
                    answers = {}
                    for label, arm, _, _, tau in reversed(tasks):
                        f = Future()
                        f.set_result((None, {"calls": counts.get(tau, 395) if arm == "margin" else 395}))
                        answers[label] = f
                    return answers
                with TemporaryDirectory() as td:
                    run = SimpleNamespace(devices=range(4), lookahead=True, identity="mock",
                                          job=Path(td), batch=batch)
                    result = calibrate(run)
                    self.assertEqual(result["trials"], expected)
                    self.assertEqual(result["tau"], expected[-1]["tau"])

if __name__ == "__main__":
    unittest.main()
