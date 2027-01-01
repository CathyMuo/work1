"""Freeze the protocol once per run. No prompts, qids or machine paths in the manifest."""
import hashlib
import json
import os
import tempfile
from importlib import metadata
from pathlib import Path

from .core import QUESTION_LIMIT
from .data import SHOTS, SIZES, TASKS, load_task
from .services import validate_config

MODELS = ("qwen25", "qwen3")
MATRIX = tuple(f"{m}.{t}" for m in MODELS for t in TASKS)
REFERENCE = dict(zip(TASKS, (
    "e3d5c82961af4eb8766b2c5726aeecf24e8f080ddcf700fb14c7e4da1671a1af",
    "4b6a5cc919a90225b4054fa141d5d344e2913ad9ceb240389ff7ec8fdf3f083a",
    "c26f19456b6bca75711a0b7bce83b90030c3b5e2cb6ff0bedf271eef85207bb2",
    "a17c7c9687688d2bd74cc6e60e4bab395b9fa563056251e46fb06a99becdde59",
)))
PROMPT_SHA = "ce9ae02fe8f55de7f96071eead494538d8a959cf6736392b59cc8c9e2fb602ce"
REPO = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(encoded(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def read_config(path):
    cfg = read(path)
    if set(cfg["models"]) != set(MODELS):
        raise ValueError("configure qwen25 and qwen3")
    for key, low, high in (("seed", 0, 2**32 - 1), ("shards", 1, min(SIZES.values())),
                           ("smoke_n", 1, min(SIZES.values()))):
        if type(cfg[key]) is not int or not low <= cfg[key] <= high:
            raise ValueError(f"bad {key}")
    for item in [cfg["output"], cfg["data"], cfg["templates"], cfg["extractor"],
                 cfg["spacy"], *cfg["models"].values()]:
        if not Path(item).is_absolute():
            raise ValueError("use absolute local asset and output paths")
    out = Path(cfg["output"]).resolve()
    if out.is_relative_to(REPO):
        raise ValueError("keep runs outside the source tree")
    if cfg.get("cohort") not in ("reference", "alternate"):
        raise ValueError("cohort must be reference or alternate")
    validate_config(cfg["services"])
    return cfg


def _model_files(path, alias):
    cfg = read(path / "config.json")
    kind = cfg.get("model_type")
    if alias in MODELS:
        expected = {"qwen25": ("qwen2", 3584, 28), "qwen3": ("qwen3", 4096, 36)}
        if (kind, cfg.get("hidden_size"), cfg.get("num_hidden_layers")) != expected[alias]:
            raise ValueError(f"wrong {alias} model family or dimensions")
    for filename in ("tokenizer_config.json", "generation_config.json"):
        if not (path / filename).is_file():
            raise ValueError(f"{alias}: missing {filename}")
    if not (path / "tokenizer.json").is_file() and not all(
            (path / f).is_file() for f in ("vocab.json", "merges.txt")):
        raise ValueError(f"{alias}: missing local tokenizer")
    index = path / "model.safetensors.index.json"
    shards = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not shards or any(Path(s).name != s or not (path / s).is_file() for s in shards):
        raise ValueError(f"{alias}: missing safetensors shards")
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix in
                  (".json", ".safetensors", ".model", ".txt", ".jinja"))


def assets(cfg, full):
    # Stream the weights once in the parent. Child checks size, mtime and metadata.
    manifest = {}
    for alias, directory in {**cfg["models"], "extractor": cfg["extractor"]}.items():
        path = Path(directory)
        entries = {}
        for p in _model_files(path, alias):
            st = p.stat()
            entries[p.name] = (st.st_size, st.st_mtime_ns)
            if full or p.suffix != ".safetensors":
                entries[p.name] += (file_hash(p),)
        manifest[alias] = digest(entries)
    path = Path(cfg["spacy"])
    if not (path / "config.cfg").is_file() or read(path / "meta.json").get("lang") != "en":
        raise ValueError("supply the local English spaCy pipeline directory")
    manifest["spacy"] = digest({str(p.relative_to(path)): file_hash(p)
                                 for p in path.rglob("*") if p.is_file()})
    if file_hash(cfg["templates"]) != PROMPT_SHA:
        raise ValueError("wrong upstream prompt_templates.json")
    manifest["templates"] = PROMPT_SHA
    cache = cfg["services"].get("count_cache")
    if cache:
        manifest["counts"] = file_hash(cache)
    return manifest


def software():
    files = list((REPO / "quco").glob("*.py"))
    files.extend(REPO / "steprag" / f for f in ("config.py", "text.py", "retrieval.py"))
    return digest({str(p.relative_to(REPO)): file_hash(p) for p in files})


def inputs(cfg):
    datasets = {}
    for task in TASKS:
        rows, demos = load_task(Path(cfg["data"]), task)
        order = hashlib.sha256("".join(row["qid"] + "\n" for row in rows).encode()).hexdigest()
        same = order == REFERENCE[task]
        if not same and cfg["cohort"] == "reference":
            raise ValueError(f"{task}: qid sequence differs from reference ({order})")
        datasets[task] = dict(order=order, matches_reference=int(same), n=len(rows),
                              data=digest(rows), demos=digest(demos), shots=SHOTS[task],
                              question_threshold=QUESTION_LIMIT[task])
    return datasets


def build(cfg, frozen=None):
    packages = {key: metadata.version(key) for key in
                ("torch", "transformers", "spacy", "accelerate", "safetensors", "numpy")}
    plan = dict(config=digest(cfg), datasets=inputs(cfg), code=software(),
                environment=digest(packages), fast=assets(cfg, False),
                seed=cfg["seed"], shards=cfg["shards"], smoke_n=cfg["smoke_n"],
                bm25=digest([cfg["services"]["bm25_index"], cfg["services"]["bm25_snapshot"]]),
                count_index=digest(cfg["services"]["count_index"]))
    plan["assets"] = assets(cfg, True) if frozen is None else frozen["assets"]
    plan["id"] = digest(plan)
    if frozen is not None and plan != frozen:
        raise ValueError("protocol drift: inputs, runtime, services or code changed")
    return plan
