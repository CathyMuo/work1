"""Unattended factory entry point. Every private location comes from the local job."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import __main__ as runner
from .demos import DEMO_SHA, build_data
from .plan import MATRIX, REPO, atomic, file_hash, read, read_config
from .runtime import offline


def required(env, name):
    if not env.get(name, "").strip():
        raise ValueError(f"set {name} explicitly")
    return env[name]


def prepare_job(job, env):
    """Only publish the private job directory after all four conversions succeed."""
    if job.exists() or job.is_symlink():
        raise FileExistsError("use a fresh JOB for prepare/all, or smoke/run to resume")
    base = Path(required(env, "ASSETS"))
    legacy = Path(required(env, "LEGACY_DATA_PY"))
    if not base.is_absolute() or not legacy.is_absolute():
        raise ValueError("ASSETS and LEGACY_DATA_PY must be absolute paths")
    src = base / "QuCo-RAG" / "src"
    mode = required(env, "COUNT_MODE")
    service = dict(bm25_url=required(env, "BM25_URL"), bm25_index=required(env, "BM25_INDEX"),
                   bm25_snapshot=required(env, "WIKI_SNAPSHOT"), count_mode=mode, timeout=30,
                   count_index=env.get("COUNT_INDEX", "v4_olmo-2-0325-32b-instruct_llama"))
    if mode == "service":
        service["count_url"] = required(env, "COUNT_URL")
    elif env.get("COUNT_URL"):
        raise ValueError("unset COUNT_URL in cache_only mode")
    if mode == "cache_only" or env.get("COUNT_CACHE"):
        service["count_cache"] = required(env, "COUNT_CACHE")
    cfg = dict(data=str(job / "data"), output=str(job / "run"), cohort="reference", seed=42,
               shards=4, smoke_n=int(env.get("SMOKE_N", "5")), services=service,
               spacy=str(base / "en_core_web_sm"), templates=str(src / "prompt_templates.json"),
               extractor=str(base / "QuCo-extractor-0.5B"),
               models=dict(qwen25=str(base / "Qwen2.5-7B-Instruct"), qwen3=str(base / "Qwen3-8B")))
    job.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=job.parent) as tmp:
        stage = Path(tmp) / "job"
        stage.mkdir(mode=0o700)
        config = stage / "config.json"
        atomic(config, cfg)
        read_config(config)
        build_data(base / "raw", src / "data.py", legacy, required(env, "RELEASE"),
                   stage / "data", Path(env["FROZEN"]) if env.get("FROZEN") else None)
        stage.rename(job)


def smoke_gate(cfg):
    plan = read(Path(cfg["output"]) / "protocol.json")
    cells = runner.summary(cfg, plan, MATRIX, "smoke")
    totals = [cell["totals"] for cell in cells.values()]
    if not all(t["reserved_mib"] > 0 for t in totals):
        raise ValueError("missing smoke GPU measurement")
    if not any(t["bm25_calls"] and t["bm25_seconds"] > 0 for t in totals):
        raise ValueError("no measured BM25 calls in smoke; increase SMOKE_N in a fresh job")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "smoke", "run", "all"))
    stage = parser.parse_args(argv).stage
    os.umask(0o077)
    offline()
    job = Path(required(os.environ, "JOB"))
    if not job.is_absolute() or job.resolve().is_relative_to(REPO):
        parser.error("JOB must be an absolute path outside the source tree")
    if stage != "prepare":
        cards = required(os.environ, "GPUS")
        runner.gpu_list(cards)
        limit = int(os.environ.get("P", "1"))
        if limit < 1:
            parser.error("P must be positive")
    if stage in ("prepare", "all"):
        prepare_job(job, os.environ)
    if stage == "prepare":
        return
    args = ["--config", str(job / "config.json")]
    cfg = read_config(job / "config.json")
    for task, expected in DEMO_SHA.items():
        if file_hash(Path(cfg["data"]) / task / "demos.json") != expected:
            raise ValueError(f"{task}: frozen demonstrations changed")
    if stage in ("smoke", "all"):
        runner.main(["check", *args])
        runner.main(["smoke", *args, "--gpus", cards, "--per-gpu", "1"])
    smoke_gate(cfg)
    if stage in ("run", "all"):
        runner.main(["run", *args, "--gpus", cards, "--per-gpu", str(limit)])
        runner.main(["status", *args])
        runner.main(["merge", *args])


if __name__ == "__main__":
    main()
