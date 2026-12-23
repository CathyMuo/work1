# -*- coding: utf-8 -*-
"""只读自检：逐项打印 PASS / WARN / FAIL，纯 ASCII，可整段粘贴回传。

用法：python -m agentrl.preflight [--no-env] [--no-hash]

不联网、不占显存、不写任何运行目录。只有一处会写盘：打开 ALFWorld 游戏时，textworld 会在系统临时目录里放一份规划库的副本。
"""
import argparse
import hashlib
import importlib
import importlib.metadata as md
import importlib.util
import json
import os
import shutil
import subprocess
import sys

from . import protocol
from .common import ENV_DATA, ENV_MODEL, THIRD_PARTY, code_sha256, file_sha256, runs_root, stop_file
from .games import SPLITS, TASK_TYPES, compare_fingerprint, find_data_root, fingerprint, scan
from .report import block_sha, scrub

# 包名 -> (要求, 是否必须)。要求写成 “==x” 表示按这个版本验证过接口，不同只给 WARN
PACKAGES = {
    "torch": ("==2.6.0", True), "vllm": ("==0.8.5", True), "transformers": ("==4.51.1", True), "tensordict": ("==0.9.1", True),
    "ray": (">=2.41", True), "omegaconf": ("", True), "codetiming": ("", True), "accelerate": ("", True), "psutil": ("", True), "pandas": ("", True),
    "packaging": ("", True), "numpy": ("", True), "flash-attn": ("", False), "alfworld": ("", True), "textworld": ("", True),
}
MODEL_CONFIG = {"model_type": "qwen2", "hidden_size": 2048, "num_hidden_layers": 36, "num_attention_heads": 16, "num_key_value_heads": 2,
                "intermediate_size": 11008, "vocab_size": 151936, "tie_word_embeddings": True}
WANT_EOS, WANT_PAD = [151645, 151643], 151643


class Report:
    def __init__(self):
        self.lines, self.count = [], {"PASS": 0, "WARN": 0, "FAIL": 0}

    def add(self, level, name, text=""):
        self.count[level] = self.count.get(level, 0) + 1
        line = scrub(f"{level} {name} {text}".rstrip().replace("\n", " | "))[:600]
        self.lines.append(line)
        print(line, flush=True)

    def info(self, text):
        line = scrub(f"INFO {text}")[:1200]
        self.lines.append(line)
        print(line, flush=True)

    def guard(self, name, fn):
        try:
            fn()
        except Exception as e:
            self.add("FAIL", name, f"{type(e).__name__}: {e}")


def ver(text):
    out = []
    for part in text.split("+")[0].split("."):
        digits = "".join(c for c in part if c.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def package_level(got, rule, required):
    """返回 (级别, 说明)。"""
    if got is None:
        return ("FAIL" if required else "WARN"), "missing"
    if rule.startswith("=="):
        want = ver(rule[2:])
        return ("PASS" if ver(got)[:len(want)] == want else "WARN"), f"{got} (tested {rule[2:]})"
    if rule.startswith(">="):
        return ("PASS" if ver(got) >= ver(rule[2:]) else "FAIL"), f"{got} (need {rule})"
    return "PASS", got


def check_packages(r):
    v = sys.version_info
    r.add("PASS" if (3, 10) <= v[:2] <= (3, 12) else "WARN", "python", f"{v[0]}.{v[1]}.{v[2]}")
    for name, (rule, required) in PACKAGES.items():
        try:
            got = md.version(name)
        except md.PackageNotFoundError:
            got = None
        level, text = package_level(got, rule, required)
        r.add(level, f"package.{name}", text)
    try:
        r.add("WARN", "package.verl", f"environment also has verl {md.version('verl')}; vendored copy is put first")
    except md.PackageNotFoundError:
        r.add("PASS", "package.verl", "no other verl installed")


def check_imports(r):
    """真正导入一遍训练要用的模块，并核对几处容易随版本变的接口。"""
    if THIRD_PARTY not in sys.path:
        sys.path.insert(0, THIRD_PARTY)

    def verl_import():
        for m in ("verl", "verl.workers.fsdp_workers", "verl.workers.actor", "verl.single_controller.ray", "verl.utils.seqlen_balancing", "verl.trainer.ppo.core_algos"):
            importlib.import_module(m)
        where = os.path.dirname(os.path.abspath(sys.modules["verl"].__file__))
        ok = where == os.path.join(THIRD_PARTY, "verl")
        r.add("PASS" if ok else "FAIL", "import.verl", "vendored" if ok else "imported from elsewhere")

    def vllm_import():
        import inspect

        from vllm import LLM, SamplingParams  # noqa: F401
        importlib.import_module("verl.workers.rollout.vllm_rollout")
        importlib.import_module("verl.workers.sharding_manager.fsdp_vllm")
        has = all(hasattr(LLM, k) for k in ("sleep", "wake_up"))
        tags = has and "tags" in inspect.signature(LLM.wake_up).parameters
        r.add("PASS" if has else "FAIL", "import.vllm", f"sleep/wake_up={has} tags={tags}")

    def ray_import():
        import ray
        from ray.util import list_named_actors, placement_group  # noqa: F401
        r.add("PASS" if hasattr(ray.util, "get_node_ip_address") else "WARN", "import.ray", "public node ip api" if hasattr(ray.util, "get_node_ip_address") else "falls back to private api")

    def torch_import():
        import torch
        r.add("PASS" if torch.cuda.is_available() else "FAIL", "import.torch", f"cuda={torch.version.cuda} built={torch.cuda.is_available()}")

    def flash():
        found = importlib.util.find_spec("flash_attn") is not None
        if found:
            importlib.import_module("flash_attn")
        r.add("PASS" if found else "WARN", "import.flash_attn", "ok" if found else "missing: set AGENTRL_ATTN=sdpa")

    for name, fn in (("import.torch", torch_import), ("import.flash_attn", flash), ("import.ray", ray_import), ("import.verl", verl_import), ("import.vllm", vllm_import)):
        r.guard(name, fn)


def check_machine(r):
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    rows = [[x.strip() for x in line.split(",")] for line in out.split("\n") if line.strip()]
    r.add("PASS" if len(rows) >= protocol.N_GPUS else "FAIL", "gpu.count", str(len(rows)))
    for row in rows:
        free = int(row[2]) - int(row[3])
        r.add("PASS" if int(row[2]) >= 78000 and free >= 76000 else "WARN", f"gpu.{row[0]}", f"{row[1]} total={row[2]}MiB free={free}MiB driver={row[4]}")
    cpus = float(os.cpu_count() or 0)
    if os.path.isfile("/sys/fs/cgroup/cpu.max"):
        with open("/sys/fs/cgroup/cpu.max", encoding="ascii") as f:
            quota, period = f.read().split()
        if quota != "max":
            cpus = min(cpus, int(quota) / int(period))
    r.add("PASS" if cpus >= 32 else "WARN", "cpu", f"{cpus:.0f} usable")
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
    r.add("PASS" if mem >= 256 else "WARN", "memory", f"{mem:.0f}GiB")
    if os.path.isdir("/dev/shm"):
        shm = shutil.disk_usage("/dev/shm").free / 1024 ** 3
        r.add("PASS" if shm >= 48 else "FAIL", "shm.free", f"{shm:.0f}GiB")
    d = runs_root()
    while not os.path.isdir(d):
        d = os.path.dirname(d)
    free = shutil.disk_usage(d).free / 1024 ** 3
    r.add("PASS" if free >= 700 else "WARN", "disk.runs", f"free={free:.0f}GiB writable={os.access(d, os.W_OK)} (12 runs keep one checkpoint each, about 37GiB)")
    if not os.access(d, os.W_OK):
        r.add("FAIL", "disk.writable", "runs directory is not writable")
    r.add("WARN" if os.path.exists(stop_file()) else "PASS", "stop_file", "runs/STOP exists" if os.path.exists(stop_file()) else "absent")


def tensor_count(path):
    """从 safetensors 文件头数参数个数，不读权重。"""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
    total = 0
    for k, v in head.items():
        if k != "__metadata__":
            size = 1
            for d in v["shape"]:
                size *= d
            total += size
    return total


def expected_params(c):
    """按配置算 Qwen2 的参数个数（词表与输出层共用）。"""
    h, i, n, v = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"], c["vocab_size"]
    kv = h // c["num_attention_heads"] * c["num_key_value_heads"]
    layer = (h * h + h) + 2 * (h * kv + kv) + h * h + 3 * h * i + 2 * h
    return v * h + n * layer + h


def check_model(r, with_hash):
    d = os.environ.get(ENV_MODEL, "")
    if not os.path.isfile(os.path.join(d, "config.json")):
        r.add("FAIL", "model", f"{ENV_MODEL} must point to the model directory (with config.json)")
        return
    with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
        c = json.load(f)
    diff = {k: c.get(k) for k, v in MODEL_CONFIG.items() if c.get(k) != v}
    r.add("FAIL" if diff else "PASS", "model.config", f"mismatch {diff}" if diff else "Qwen2.5-3B shape")
    with open(os.path.join(d, "generation_config.json"), encoding="utf-8") as f:
        g = json.load(f)
    eos = g.get("eos_token_id")
    r.add("PASS" if eos == WANT_EOS and g.get("pad_token_id") == WANT_PAD else "FAIL", "model.generation_config", f"eos={eos} pad={g.get('pad_token_id')}")
    files = sorted(x for x in os.listdir(d) if x.endswith(".safetensors"))
    if not files:
        r.add("FAIL", "model.weights", "no safetensors")
        return
    got, want = sum(tensor_count(os.path.join(d, x)) for x in files), expected_params(c)
    r.add("PASS" if got == want else "FAIL", "model.params", f"{got} (config implies {want})")
    with open(os.path.join(d, "tokenizer_config.json"), encoding="utf-8") as f:
        tpl = json.load(f).get("chat_template") or ""
    r.add("PASS" if "<|im_start|>" in tpl else "FAIL", "model.chat_template", hashlib.sha256(tpl.encode()).hexdigest()[:16])
    for x in ["config.json", "tokenizer.json"] + (files if with_hash else []):
        p = os.path.join(d, x)
        if os.path.isfile(p):
            r.info(f"model file {x} size={os.path.getsize(p)} sha256={file_sha256(p)}")


def check_data(r):
    root = find_data_root(os.environ.get(ENV_DATA, ""))
    games, shas, bad = scan(root)
    n = {s: sum(g.split == s for g in games) for s in SPLITS}
    r.add("PASS" if not bad else "FAIL", "data.walkthrough", f"games={n} without_walkthrough_or_unsolvable={len(bad)} {bad[:3] if bad else ''}")
    got = fingerprint(games, shas)
    diff = compare_fingerprint(got)
    r.add("FAIL" if diff else "PASS", "data.fingerprint", "; ".join(diff) if diff else "identical to json_2.1.3_tw-pddl.zip")
    if diff:
        r.info("data fingerprint " + json.dumps(got, sort_keys=True, separators=(",", ":")))
    return root, games


def check_env(r, root, games):
    """每种题型开一局，按标准走法走到底。"""
    from .envpool import EnvPool
    pick = [next(g for g in sorted(games, key=lambda g: g.gid) if g.split == "train" and g.task_type == t) for t in TASK_TYPES]
    with EnvPool(len(pick)) as pool:
        for i, g in enumerate(pick):
            pool.start(i, g.path(root), g.walkthrough)
        got = pool.collect()
    for i, g in enumerate(pick):
        status, val = got[i]
        ok = status == "ok" and val[-1][2] and "Your task is to: " in val[0][0]
        r.add("PASS" if ok else "FAIL", f"env.{g.task_type}", f"steps={g.length} won={val[-1][2]}" if status == "ok" else val)


def main(argv=None):
    ap = argparse.ArgumentParser(description="只读自检")
    ap.add_argument("--no-env", action="store_true", help="不开游戏")
    ap.add_argument("--no-hash", action="store_true", help="不算权重文件的 SHA-256（约一分钟）")
    args = ap.parse_args(argv)
    r = Report()
    r.info(f"agentrl preflight code={code_sha256()} config={protocol.config_hash(protocol.frozen())}")
    r.guard("packages", lambda: check_packages(r))
    check_imports(r)
    r.guard("machine", lambda: check_machine(r))
    r.guard("model", lambda: check_model(r, not args.no_hash))
    found = []
    r.guard("data", lambda: found.append(check_data(r)))
    if found and not args.no_env:
        r.guard("env", lambda: check_env(r, *found[0]))
    c = r.count
    print(f"SUMMARY pass={c['PASS']} warn={c['WARN']} fail={c['FAIL']} sha={block_sha(r.lines)}")
    return 1 if c["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
