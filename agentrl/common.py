# -*- coding: utf-8 -*-
"""运行目录、环境变量、停止文件、失败记录、断点文件。只用标准库。"""
import gzip
import hashlib
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
THIRD_PARTY = os.path.join(HERE, "third_party")

ENV_MODEL = "AGENTRL_MODEL"            # 模型目录本身（里面有 config.json）
ENV_DATA = "AGENTRL_ALFWORLD_DATA"     # json_2.1.1 或它的上一级
ENV_RUNS = "AGENTRL_RUNS"              # 运行目录，默认是仓库里的 runs/
ENV_ENVS = "AGENTRL_ENV_WORKERS"       # 环境进程数，默认 128
ENV_ATTN = "AGENTRL_ATTN"              # 注意力实现，默认 flash_attention_2；没有 flash-attn 时设 sdpa


class StopRequested(Exception):
    """发现 STOP 文件，存好断点后正常退出。"""


class RunExists(Exception):
    """运行目录已存在，拒绝覆盖。"""


def need_env(name):
    val = os.environ.get(name, "").strip()
    if not val:
        raise SystemExit(f"请先设置环境变量 {name}")
    if not os.path.isdir(val):
        raise SystemExit(f"环境变量 {name} 指向的目录不存在")
    return os.path.abspath(val)


def runs_root():
    return os.path.abspath(os.environ.get(ENV_RUNS, "").strip() or os.path.join(REPO, "runs"))


def study_root():
    return os.path.join(runs_root(), "agentrl")


def stop_file():
    return os.path.join(runs_root(), "STOP")


def check_stop():
    if os.path.exists(stop_file()):
        raise StopRequested("发现 runs/STOP")


# ---------------------------------------------------------------- 文件读写
def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path, default=None):
    if not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    """读 jsonl；最后一行没写完（被中断）就丢掉那一行。"""
    out = []
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i >= len(lines) - 2:
                break
            raise
    return out


def rewrite_jsonl(path, rows):
    tmp = f"{path}.{os.getpid()}.part"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_jsonl_gz(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.part"
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def file_sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def code_sha256():
    """agentrl 目录全部 .py 的散列，写进每次运行，便于对账。"""
    h = hashlib.sha256()
    for d, dirs, files in os.walk(HERE):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for name in sorted(files):
            if name.endswith(".py"):
                p = os.path.join(d, name)
                h.update(os.path.relpath(p, HERE).replace(os.sep, "/").encode())
                h.update(file_sha256(p).encode())
    return h.hexdigest()[:16]


def model_id(model_dir):
    """模型的轻量标识：config.json 的散列加权重文件名与大小。完整散列由自检脚本打印。"""
    h = hashlib.sha256()
    h.update(file_sha256(os.path.join(model_dir, "config.json")).encode())
    for name in sorted(os.listdir(model_dir)):
        if name.endswith((".safetensors", ".bin")):
            h.update(f"{name}\t{os.path.getsize(os.path.join(model_dir, name))}\n".encode())
    return h.hexdigest()[:16]


def log(*args):
    print(time.strftime("[%m-%d %H:%M:%S]"), *args, flush=True)


# ---------------------------------------------------------------- 运行目录
class RunDir:
    """一次运行的目录。

    新开：目录已存在就拒绝。续跑：目录必须存在，且冻结参数、模型、题目与上次一致。
    结束后留下 done.json、stopped.json 或 failed.json 三者之一。
    """

    def __init__(self, path, info, resume=False):
        self.path = path
        self.info_path = self.file("run.json")
        if resume:
            old = read_json(self.info_path)
            if old is None:
                raise SystemExit(f"没有可续跑的运行：{os.path.relpath(path, runs_root())}")
            for key in ("config_hash", "model_id", "kind", "arm", "seed"):
                if old.get(key) != info.get(key):
                    raise SystemExit(f"续跑的 {key} 与上次不一致：{old.get(key)} → {info.get(key)}")
            for name in ("failed.json", "stopped.json"):
                if os.path.exists(self.file(name)):
                    os.replace(self.file(name), self.file(f"{name}.{int(time.time())}"))
            append_jsonl(self.file("resumes.jsonl"), {"time": time.time(), "code": info.get("code"), "old_code": old.get("code")})
            self.info = old
        else:
            if os.path.exists(path):
                raise RunExists(f"运行目录已存在，拒绝覆盖：{os.path.relpath(path, runs_root())}（要接着跑请加 --resume）")
            os.makedirs(path)
            self.info = dict(info, started=time.time())
            write_json(self.info_path, self.info)

    def file(self, *names):
        return os.path.join(self.path, *names)

    def finish(self, summary):
        write_json(self.file("done.json"), dict(summary, finished=time.time()))

    def stopped(self, where):
        write_json(self.file("stopped.json"), {"where": where, "time": time.time()})

    def failed(self, exc, where):
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        write_json(self.file("failed.json"), {
            "where": where, "error": type(exc).__name__, "message": str(exc)[:4000], "traceback": tb[-12000:], "time": time.time()})


def run_guarded(run, where, body):
    """执行 body()；STOP 正常退出（返回码 3），异常写 failed.json 后抛出。"""
    try:
        return body()
    except StopRequested as e:
        run.stopped(str(e))
        log("已按 runs/STOP 停下，断点已存好；删掉 STOP 文件后加 --resume 接着跑")
        sys.exit(3)
    except BaseException as e:
        run.failed(e, where)
        raise


def parse_set(pairs):
    """--set train.micro_batch_per_gpu=8 这类参数；值按 JSON 解析。"""
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        out[k.strip()] = json.loads(v)
    return out
