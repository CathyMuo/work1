"""离线核验、冻结输入和生成配对引擎配置。"""

import ast
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import unicodedata

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PINS = json.loads((HERE / "pins.json").read_text())
DATA_FILE = "hotpotqa-dev.json"
WEIGHTS = {"fusion": (0.45, 0.35, 0.20), "margin": (1.0, 0.0, 0.0)}
TERMS = ("margin", "shift", "grounding")
FUSION_TAU = 0.3047
TARGET = 395
TOLERANCE = 20
GENERATION = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                  repetition_penalty=1.05, num_beams=1, bos_token_id=151643,
                  pad_token_id=151643, eos_token_id=[151645, 151643])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return sha256(encode(value)).hexdigest()


def file_hash(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(encode(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def seal(path, value):
    if path.exists():
        require(encode(load(path)) == encode(value), f"封存内容不符: {path.name}")
    else:
        atomic(path, value)


def verify_files(directory, expected):
    for name, expected_hash in expected.items():
        path = directory / name
        require(path.is_file(), f"缺少 {name}")
        require(file_hash(path) == expected_hash, f"文件指纹不符: {name}")


def model_stats(directory):
    require("falcon" not in str(directory), "模型路径会触发评分器的远程代码分支")
    files = PINS["model"]
    # 不让额外词表、模板或单文件权重覆盖已核文件。
    for path in directory.iterdir():
        if path.suffix in {".safetensors", ".bin", ".model", ".jinja", ".py", ".json"}:
            require(path.name in files or path.name == "configuration.json",
                    f"模型目录存在未核加载项: {path.name}")
    return {name: [p.stat().st_size, p.stat().st_mtime_ns]
            for name in files for p in [directory / name]}


def question_key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def demo_hash(cases):
    data = json.dumps(cases, ensure_ascii=False, sort_keys=True) + "\n"
    return sha256(data.encode()).hexdigest()


def engine_identity(src):
    """Match one complete set. Individual files never select their own profile."""
    hashes = {}
    for name in PINS["engine"]:
        path = src / name
        require(path.is_file(), f"缺少 {name}")
        hashes[name] = file_hash(path)
    if hashes == PINS["engine"]:
        profile = "historical"
        allowed = set(hashes) | {"__pycache__"}
    else:
        require(hashes == PINS["portable_v1"], "引擎指纹不符或两版混装")
        profile = "portable_v1"
        allowed = set(hashes)
        require(not src.is_symlink() and not any((src / n).is_symlink() for n in hashes),
                "便携引擎须使用独立目录和普通文件")
    require(all(p.name in allowed for p in src.iterdir()), "引擎目录存在额外文件")
    return dict(profile=profile, sha256=digest(hashes))


def inspect_engine(src):
    engine_identity(src)
    module = ast.parse(read(src / "data.py"))
    cls = next(c for c in module.body if isinstance(c, ast.ClassDef) and c.name == "HotpotQA")
    examples = next(ast.literal_eval(n.value) for n in cls.body
                    if isinstance(n, ast.AnnAssign) and n.target.id == "examplars")[:8]
    cases = ["Question: {question}\nAnswer: {cot} So the answer is {answer}.".format(**ex)
             for ex in examples]
    require(len(cases) == 8 and demo_hash(cases) == PINS["demos"], "八条示例不符")
    questions = {question_key(ex["question"]) for ex in examples}
    require(len(questions) == 8, "示例重复")
    return questions


def manifest_ids(path, split):
    doc = load(path)
    if isinstance(doc, dict):
        require(doc["dataset"] == "hotpotqa", "题单任务不符")
        expected = "official_train" if split == "train" else "dev"
        require(doc["split"] == expected, "题单划分不符")
        if split == "train":
            require(doc["selection_seed"] == 20261015, "训练题单选择种子不符")
        doc = doc["qids"]
    require(isinstance(doc, list) and len(doc) == PINS[split]["n"], "题数不符")
    require(len(set(doc)) == len(doc), "题号重复")
    order = sha256("".join(q + "\n" for q in doc).encode()).hexdigest()
    require(order == PINS[split]["order"], f"{split} 题序不符")
    return doc


def selected(path, ids, split):
    raw = load(path)
    require(isinstance(raw, list), "需要 HotpotQA 原始 JSON 数组")
    wanted = set(ids)
    found = {}
    for row in raw:
        qid = row["_id"]
        if qid in wanted:
            require(qid not in found, "原料中目标题号重复")
            found[qid] = {k: row[k] for k in ("_id", "question", "answer", "context")}
    require(len(found) == len(ids), "原料缺题")
    if split == "dev" or len(raw) == len(ids):
        require([r["_id"] for r in raw[:len(ids)]] == ids, "开发集前千或预切片顺序不符")
    rows = [found[q] for q in ids]
    values = [[r["_id"], r["question"], r["answer"]] for r in rows]
    require(digest(values) == PINS[split]["content"], f"{split} 题面、答案或顺序变化")
    return rows


def slices(assets):
    src = assets / "src"
    used_text = inspect_engine(src)
    if engine_identity(src)["profile"] == "portable_v1":
        # Historical inputs may also be whole original splits. The portable
        # profile requires the four exact files, including context and support.
        verify_files(assets, PINS["assets"])
    used_ids = set()
    result = {}
    for split in ("train", "dev"):
        ids = manifest_ids(assets / f"{split}-qids.json", split)
        rows = selected(assets / f"{split}.json", ids, split)
        keys = {question_key(row["question"]) for row in rows}
        require(len(keys) == len(ids) and not keys & used_text and not used_ids.intersection(ids),
                "示例、训练或开发题重合")
        result[split] = rows
        used_ids.update(ids)
        used_text.update(keys)
    return result


def prepared_files(job):
    return [job / "input" / split / name
            for split in ("train", "dev") for name in (DATA_FILE, "ids.json")]


def prepare(job, groups):
    target = job / "input"
    if not target.exists():
        with TemporaryDirectory(dir=job) as tmp:
            stage = Path(tmp) / "input"
            for split, rows in groups.items():
                atomic(stage / split / DATA_FILE, rows)
                atomic(stage / split / "ids.json", [r["_id"] for r in rows])
            stage.rename(target)
    for split, rows in groups.items():
        require(load(target / split / DATA_FILE) == rows, "冻结输入已变化")
        require(load(target / split / "ids.json") == [r["_id"] for r in rows], "冻结题序已变化")


def configuration(job, model, index, output, arm, tau, split, n):
    data = job / "input" / split
    cfg = dict(model_name_or_path=str(model), llm_dtype="bf16", dtype="bf16",
               dataset="hotpotqa", data_path=str(data), qid_list_path=str(data / "ids.json"),
               fewshot=8, sample=n, shuffle=False, generate_max_length=128,
               query_formulation="real_words", query_policy="real_words",
               retrieve_keep_top_k=35, output_dir=str(output), retriever="BM25",
               es_index_name=index, retrieve_topk=3, hallucination_threshold=tau,
               check_real_words=True, use_counter=True, thres_abs=False,
               decode_mode="sampled", run_label="seed_42", seed=42, trace_enabled=False,
               model="qwen3-8b", trigger_policy="js_kl_margin", trigger_ablation="none",
               use_query_bundle=False, use_evidence_selection=False, use_margin_finalizer=False,
               grid_search_threshold=False, runtime_profile=False, runtime_warmup_questions=0,
               threshold_dir_label=f"threshold_{tau}", trigger_ewma_beta=0.65)
    for key, weight in zip(TERMS, WEIGHTS[arm]):
        cfg[f"trigger_{key}_weight"] = weight
    return cfg


def next_threshold(trials):
    """以万分之一为单位二分，中点逢半向上取整。"""
    low, high = 0, 6500
    for trial in trials:
        middle = int(round(trial["tau"] * 10000))
        if trial["calls"] > TARGET:
            low = middle
        else:
            high = middle
    return ((low + high + 1) // 2) / 10000


def decision(trials):
    if len(trials) < 4:
        return None
    best = min(trials, key=lambda t: abs(t["calls"] - TARGET))
    if abs(best["calls"] - TARGET) <= TOLERANCE:
        return dict(state="selected", tau=best["tau"], calls=best["calls"])
    if len(trials) >= 6:
        return dict(state="calibration_failed", closest_calls=best["calls"])
    return None
