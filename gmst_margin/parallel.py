"""调度器分配、固定设备身份和子进程退出。父进程不导入 CUDA。"""

from contextlib import contextmanager
import os
import re
import signal
import socket
import subprocess
import threading

from .protocol import digest, load, require, seal


def ordinal_or_uuid(value):
    return bool(re.fullmatch(r"0|[1-9][0-9]*|GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",
                             value))


def requested():
    single = os.getenv("GPU", "").strip()
    multi = os.getenv("GPUS", "").strip()
    require(bool(single) != bool(multi), "只设置 GPU 或 GPUS 中的一项")
    cards = [value.strip() for value in multi.split(",")] if multi else [single]
    require(1 <= len(cards) <= 4 and len(set(cards)) == len(cards)
            and all(ordinal_or_uuid(v) for v in cards), "提交一至四个不同的设备序号或完整 UUID")
    return cards


def check_gpu(card):
    require(ordinal_or_uuid(card), "GPU 序号或 UUID 格式不符")
    masks = []
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        mask = os.getenv(key)
        if mask is None or (key == "NVIDIA_VISIBLE_DEVICES" and mask == "all"):
            continue
        ids = [s.strip() for s in mask.split(",")]
        require(all(ordinal_or_uuid(i) for i in ids) and len(ids) == len(set(ids)),
                f"{key} 分配缺失或有歧义")
        if card.isdecimal() and all(v.isdecimal() for v in ids):
            require(card in ids, "超出已有 GPU 分配")
        masks.append(ids)
    result = subprocess.check_output(
        ["nvidia-smi", "-i", card, "--query-gpu=index,uuid,name,driver_version,memory.total",
         "--format=csv,noheader,nounits"], timeout=20, text=True)
    require(len(result.strip().splitlines()) == 1, "GPU 标识异常")
    index, uuid, name, driver, memory = [k.strip() for k in result.strip().split(",")]
    require(index.isdecimal() and uuid.startswith("GPU-") and ordinal_or_uuid(uuid)
            and card in (index, uuid) and name and driver and int(memory) > 0, "GPU 查询不符")
    require(all(index in mask or uuid in mask for mask in masks), "超出已有 GPU 分配")
    return dict(index=index, uuid=uuid, name=name, driver=driver, memory_mib=int(memory))


def allocation(job, cards):
    devices = [check_gpu(c) for c in cards]
    ids = [digest(d["uuid"]) for d in devices]
    require(len(set(ids)) == len(ids) and len({d["index"] for d in devices}) == len(ids),
            "重复分配同一物理 GPU")
    profile = {k: devices[0][k] for k in ("name", "driver", "memory_mib")}
    require(all(all(d[k] == v for k, v in profile.items()) for d in devices), "卡型、显存或驱动不一致")
    if len(ids) > 1:
        require("H800" in profile["name"].upper() and 76000 <= profile["memory_mib"] <= 84000,
                "多卡运行要求同型 H800 80 GB")
    mode = os.getenv("GMST_LOOKAHEAD", "0")
    require(mode in ("0", "1"), "GMST_LOOKAHEAD 取 0 或 1")
    path = job / "device.json"
    original = load(path)["devices"] if path.exists() else ids
    require(set(ids) <= set(original), "恢复只能使用本作业最初获准的卡")
    require(mode == "0" or len(original) == 4, "首次启用预跑需要四张卡")
    plan = dict(node=digest(socket.gethostname()), devices=original, profile=profile,
                lookahead=mode == "1")
    seal(path, plan)
    # 保留初次分配顺序；允许调度器重排或减少原卡集合，不允许换机、增卡或换策略。
    return plan, sorted(devices, key=lambda d: original.index(digest(d["uuid"])))


def verify_visible(torch, device):
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "需要单张 BF16 GPU")
    props = torch.cuda.get_device_properties(0)
    require(props.name == device["name"], "CUDA 实际卡型不符")
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    require(digest(visible) == device["id"], "子进程设备分配不符")
    value = getattr(props, "uuid", None)
    if value is not None:
        actual = value.hex() if isinstance(value, bytes) else str(value).lower()
        require(actual.removeprefix("gpu-").replace("-", "") == visible[4:].lower().replace("-", ""),
                "CUDA 实际 UUID 不符")


@contextmanager
def cancellation():
    stop = threading.Event()
    saved = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            saved[sig] = signal.signal(sig, lambda *_: stop.set())
    try:
        yield stop
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)


def ensure_running(stop):
    if stop.is_set():
        raise InterruptedError("已请求停止，未封存的整轮将在恢复时重新执行")


def run_child(command, stop, **kwargs):
    ensure_running(stop)
    with subprocess.Popen(command, start_new_session=True, **kwargs) as child:
        try:
            while True:
                ensure_running(stop)
                try:
                    code = child.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if code:
                raise subprocess.CalledProcessError(code, command)
        except BaseException:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                except ProcessLookupError:
                    pass
                child.wait()
            raise
