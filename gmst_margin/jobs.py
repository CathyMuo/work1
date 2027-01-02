"""保留每次尝试，按整次推理或整次评分恢复。"""

from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .parallel import allocation, check_gpu, ensure_running, run_child
from .protocol import (GENERATION, HERE, PINS, REPO, TERMS, atomic, configuration,
                       digest, engine_identity, file_hash, load, model_stats, prepared_files,
                       require, seal)
from .retrieval import Search
from .scoring import COUNTERS, outputs, scored


def environment(card):
    env = dict(os.environ)
    for key in list(env):
        if key.lower() in ("http_proxy", "https_proxy", "all_proxy", "pythonpath"):
            del env[key]
    env.update(CUDA_VISIBLE_DEVICES=card, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONHASHSEED="42", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", NO_PROXY="localhost", no_proxy="localhost")
    return env


def software():
    files = [*HERE.glob("*.py"), HERE / "pins.json", REPO / "steprag" / "config.py",
             REPO / "steprag" / "text.py"]
    return digest({str(p.relative_to(REPO)): file_hash(p) for p in files})


def packages():
    names = ("torch", "transformers", "tokenizers", "accelerate", "spacy", "en-core-web-sm",
             "datasets", "pyarrow", "pandas", "numpy", "tqdm", "beir", "elasticsearch",
             "sentence-transformers", "faiss-cpu", "safetensors")
    versions = {name: metadata.version(name) for name in names}
    versions["python"] = sys.version
    return versions


def freeze(job, src, model, service):
    # 初次启动及每次重启按全部模型字节核验，进程间快速检查文件状态。
    refs = [*prepared_files(job), *(src / name for name in PINS["engine"])]
    return dict(schema=2, code=software(), engine=engine_identity(src),
                inputs=[file_hash(p) for p in refs],
                weights=model_stats(model), packages=packages(), settings=digest(service),
                index=Search(service).probe())


def execute(phase, attempt, options, card, fd, stop):
    path = attempt / "worker.json"
    atomic(path, options)
    env = environment(card)
    env["GMST_REPRO_GENERATION_RECORD"] = str(attempt / "generation.json")
    with (attempt / "worker.log").open("xb") as log:
        command = [sys.executable, "-B", "-m", "gmst_margin.worker", phase, str(path)]
        run_child(command, stop, env=env, cwd=REPO, pass_fds=(fd,),
                  stdout=log, stderr=subprocess.STDOUT)


def observation(folder, phase, cfg, rows):
    stats = load(folder / "observation.json")
    settings = load(folder / "generation.json")
    require(all(settings[k] == v for k, v in GENERATION.items()), "生成记录不符")
    for key in ("model_calls", "input_tokens", "output_tokens", "attention_forwards",
                "peak_allocated", "peak_reserved"):
        require(type(stats[key]) is int and stats[key] >= 0, "模型计数错误")
    if phase == "infer":
        expected = {k: cfg[f"trigger_{k}_weight"] for k in TERMS}
        require(stats["risk_checks"] > 0 and stats["weights"] == expected,
                "缺少已核权重的实际触发检查")
        require(stats["search_seconds"] >= 0 and stats["searches"] == sum(r["retrieve_count"] for r in rows),
                "BM25 实际调用与引擎计数不同")
        require(stats["model_calls"] >= len(rows), "生成调用不足")
    return stats


def fingerprints(attempt, phase):
    names = ["config.json", "output.txt"]
    if phase == "score":
        names.extend(["details.txt", "result.tsv"])
    files = [attempt / "results" / "0" / name for name in names]
    files.extend(attempt / name for name in ("request.json", "dispatch.json", "generation.json",
                                              "observation.json", "elapsed.json"))
    return {str(p.relative_to(attempt)): file_hash(p) for p in files}


class Run:
    def __init__(self, job, assets, model, service, groups, cards, fd, stop):
        self.job = job
        self.src = assets / "src"
        self.model = model
        self.service = service
        self.groups = groups
        self.cards = cards
        self.stop = stop
        self.fd = fd
        self.protocol = freeze(job, self.src, model, service)
        self.identity = digest(self.protocol)
        seal(job / "protocol.json", self.protocol)

    def preflight(self):
        path = self.job / "probes" / str(time.time_ns())
        path.mkdir(parents=True)
        execute("probe", path, dict(src=str(self.src), engine=self.protocol["engine"]),
                "", self.fd, self.stop)
        if self.cards:
            self.plan, self.devices = allocation(self.job, self.cards)
            self.lookahead = self.plan["lookahead"]
        atomic(self.job / "check.json", dict(protocol=self.identity, ok=True))

    def guard(self, device):
        require(freeze(self.job, self.src, self.model, self.service) == self.protocol,
                "配置、数据、引擎、模型或检索探针发生变化")
        require(check_gpu(device["index"]) == device, "GPU 环境变化")

    def batch(self, tasks):
        # 调度线程只做 I/O。每个推理或评分均在有独立环境的 Python 进程中执行。
        labels = [t[0] for t in tasks]
        require(len(labels) == len(set(labels)), "同一批任务目录冲突")
        futures = {}
        width = len(self.devices)
        for start in range(0, len(tasks), width):
            ensure_running(self.stop)
            with ThreadPoolExecutor(max_workers=width) as pool:
                for task, device in zip(tasks[start:start + width], self.devices):
                    futures[task[0]] = pool.submit(self.evaluate, *task, device=device)
        ensure_running(self.stop)
        return futures

    def stage(self, *, device, label, arm, split, n, tau, previous=None):
        phase = "score" if previous else "infer"
        root = self.job / label / phase
        done = root / "sealed.json"
        spec = dict(label=label, arm=arm, split=split, n=n, tau=tau, phase=phase,
                    protocol=self.identity, allocation=digest(self.plan))
        if previous:
            spec["prediction_hash"] = file_hash(previous / "output.txt")
        existing = done.exists()
        if existing:
            record = load(done)
            require(record["spec"] == spec, "任务封存协议不符")
            stamp = record["attempt"]
            require(stamp.isdecimal(), "尝试编号错误")
        else:
            ensure_running(self.stop)
            stamp = str(time.time_ns())
        attempt = root / stamp
        output = attempt / "results"
        result = output / "0"
        request = attempt / "request.json"
        cfg = configuration(self.job, self.model, self.service["index"], output, arm, tau, split, n)
        actual = dict(cfg, config_path=str(request), output_dir=str(result))
        if previous:
            actual = load(previous / "config.json")
        dispatch = attempt / "dispatch.json"
        if existing:
            bind = load(dispatch)
            require(bind["gpu"]["id"] in self.plan["devices"] and bind["spec"] == spec,
                    "已封存尝试的分配或配置不符")
        else:
            attempt.mkdir(parents=True)
            gpu = dict(index=device["index"], name=device["name"], id=digest(device["uuid"]))
            atomic(dispatch, dict(gpu=gpu, spec=spec, started_ns=time.time_ns()))
        started = time.monotonic()
        try:
            if not existing:
                self.guard(device)
                atomic(request, cfg)
                if previous:
                    result.mkdir(parents=True)
                    for name in ("config.json", "output.txt"):
                        shutil.copyfile(previous / name, result / name)
                options = dict(config=str(request), result=str(result), src=str(self.src),
                               engine=self.protocol["engine"], service=self.service,
                               observation=str(attempt / "observation.json"), gpu=gpu)
                started = time.monotonic()
                execute(phase, attempt, options, device["uuid"], self.fd, self.stop)
                atomic(attempt / "elapsed.json", time.monotonic() - started)
                self.guard(device)
            return self.validate(attempt, result, spec, cfg, actual, request, done, previous)
        except BaseException as error:
            if not existing:
                atomic(attempt / "failure.json", dict(error=type(error).__name__, phase=phase,
                       reason=str(error)[:350], exit_code=getattr(error, "returncode", None),
                       seconds=time.monotonic() - started))
            raise

    def validate(self, attempt, result, spec, cfg, actual, request, done, previous):
        split, n, phase = spec["split"], spec["n"], spec["phase"]
        require(load(request) == cfg and load(result / "config.json") == actual, "运行配置漂移")
        rows = self.groups[split][:n]
        predictions = outputs(result, rows)
        stats = observation(attempt, phase, cfg, predictions)
        summary = dict(n=n, seconds=load(attempt / "elapsed.json"), stats=stats)
        if previous:
            require(file_hash(result / "output.txt") == spec["prediction_hash"], "评分输入变化")
            summary.update(scored(result, rows, predictions, stats["model_calls"]))
        else:
            counts = [row["retrieve_count"] for row in predictions]
            summary.update(calls=sum(counts), mean_calls=sum(counts) / n,
                           totals={k: sum(r[k] for r in predictions) for k in COUNTERS})
        seal(done, dict(spec=spec, attempt=attempt.name, hashes=fingerprints(attempt, phase), summary=summary))
        return result, predictions, summary

    def evaluate(self, label, arm, split, n, tau, score=False, *, device):
        args = dict(label=label, arm=arm, split=split, n=n, tau=tau, device=device)
        result, predictions, summary = self.stage(**args)
        if score:
            _, _, metrics = self.stage(previous=result, **args)
            summary["scoring"] = metrics
        return predictions, summary
