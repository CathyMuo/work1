"""离线准备冻结输入并核验现场文件。仅从本地文件读取，不启动模型或服务。"""

import argparse
from hashlib import sha256
import heapq
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from gmst_margin.protocol import (PINS, REPO, file_hash, load, manifest_ids, model_stats,
                                  require, selected, slices, verify_files)

DATA = PINS["assets"]
FIELDS = {
    "train": ("supporting_facts", "level", "question", "context", "answer", "_id", "type"),
    "dev": ("_id", "answer", "question", "supporting_facts", "context", "type", "level"),
}


def external(path):
    require(path.is_absolute() and not path.resolve().is_relative_to(REPO),
            "请使用仓库外绝对路径")
    return path


def rank(qid):
    return sha256(("20261015:hotpotqa:" + qid).encode("utf-8")).digest()


def pairs(value, right):
    if isinstance(value, dict):
        left, other = value["title"], value[right]
        require(len(left) == len(other), "标题和内容数组长度不符")
        return [[k, v] for k, v in zip(left, other)]
    require(isinstance(value, list), "需要配对数组")
    return [[x["title"], x[right]] if isinstance(x, dict) else x for x in value]


def convert(row, split):
    data = dict(row)
    if "_id" not in data:
        data["_id"] = data["id"]
    data["context"] = pairs(data["context"], "sentences")
    data["supporting_facts"] = pairs(data["supporting_facts"], "sent_id")
    return {k: data[k] for k in FIELDS[split]}


def parquet_rows(files):
    # 逐批读取本地 Parquet。不使用 datasets 下载器，也不从外部元数据取路径。
    import pyarrow.parquet as pq
    for f in files:
        with f.open("rb") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=512):
                yield from batch.to_pylist()


def training(files):
    if len(files) == 1 and files[0].suffix == ".json":
        data = load(files[0])
        require(isinstance(data, list), "训练 JSON 须为数组")
        source = iter(data)
    else:
        require(files and all(f.suffix == ".parquet" for f in files), "提供原训练 JSON 或全部训练分片")
        source = parquet_rows(files)
    seen = set()

    def keyed():
        for row in source:
            q = row.get("_id", row.get("id"))
            require(isinstance(q, str) and q and q not in seen, "训练题号缺失或重复")
            seen.add(q)
            yield row

    # 本版排除与去重不改变原训练池排名前 200 的集合。写出前还须比对完整指纹。
    # 仅保留排序最靠前的 200 行，避免把整个 Parquet 数据集转为 JSON。
    rows = heapq.nsmallest(200, keyed(), key=lambda r: rank(r.get("_id", r.get("id"))))
    require(len(seen) in (200, 90447), "需完整训练集或冻结的 200 条原始样本")
    return [convert(r, "train") for r in rows]


def development(path):
    rows = load(path)
    require(isinstance(rows, list) and len(rows) in (1000, 7405), "开发集数量不符")
    return [convert(r, "dev") for r in rows[:1000]]


def write_split(root, split, rows):
    ids = [r["_id"] for r in rows]
    if split == "train":
        manifest = dict(dataset="hotpotqa", split="official_train", selection_seed=20261015, qids=ids)
    else:
        manifest = dict(dataset="hotpotqa", split="dev", sample=1000, seed=13,
                        selection_mode="ordered", excluded_count=0, count=1000, qids=ids)
    for suffix, value in (("-qids", manifest), ("", rows)):
        path = root / (split + suffix + ".json")
        path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    checked = manifest_ids(root / (split + "-qids.json"), split)
    selected(root / (split + ".json"), checked, split)
    for name, sha in DATA.items():
        if name.startswith(split):
            require(file_hash(root / name) == sha, f"{name} 完整字节不符，停止并索取原切片")


ADAPTER = "legacy_generation.py"
PUBLIC = REPO / "factory_assets" / "gmst"


def engine(assets, src=None, *, portable=False):
    """Opt into a complete portable set, or retain the legacy import modes."""
    require(not (portable and src is not None), "两版引擎不可混装")
    target = external(assets) / "src"
    external(target)
    require(assets.is_dir(), "先准备 ASSETS")
    pins = PINS["portable_v1" if portable else "engine"]
    verify_files(PUBLIC, {ADAPTER: pins[ADAPTER]})
    sources = {ADAPTER: PUBLIC / ADAPTER}
    if portable:
        require(not target.is_symlink(), "不向 src 链接补文件")
        verify_files(assets, DATA)
        verify_files(PUBLIC, pins)
        if target.exists():
            require(target.is_dir() and all(f.name in pins and not f.is_symlink()
                                            for f in target.iterdir()), "src 有额外文件或链接")
        sources = {name: PUBLIC / name for name in pins}
    if src is not None:
        external(src)
        verify_files(src, {name: h for name, h in pins.items() if name != ADAPTER})
        sources.update({name: src / name for name in pins if name != ADAPTER})
        if (src / ADAPTER).exists() or (src / ADAPTER).is_symlink():
            verify_files(src, {ADAPTER: pins[ADAPTER]})
    missing = []
    for name in sources:
        f = target / name
        if f.exists() or f.is_symlink():
            verify_files(target, {name: pins[name]})
        else:
            missing.append(name)
    require(not (missing and target.is_symlink()), "不向外部 src 链接补文件，请用本地新目录")
    target.mkdir(exist_ok=True, mode=0o700)
    for name in missing:
        with sources[name].open("rb") as source, (target / name).open("xb") as dest:
            shutil.copyfileobj(source, dest)
    verify_files(target, {name: pins[name] for name in sources})
    if portable:
        slices(assets)
    return len(missing)


def build(out, train, dev, src):
    external(out)
    require(not out.exists() and not out.is_symlink(), "输出目录须为新路径")
    with TemporaryDirectory(dir=out.parent) as folder:
        stage = Path(folder) / "assets"
        stage.mkdir(mode=0o700)
        write_split(stage, "dev", development(external(dev)))
        write_split(stage, "train", training([external(f) for f in train]))
        if src:
            engine(stage, src)
            slices(stage)
        stage.rename(out)
    print("train=200 dev=1000", "六个引擎文件已核验" if src else "仅生成数据，可用 engine --portable 补齐引擎")


def inventory(directory):
    require(directory.is_dir(), "目录不存在")

    def all_files(root):
        for p in sorted(root.iterdir()):
            require(not p.is_symlink(), "请使用没有符号链接的固定快照")
            if p.is_dir():
                yield from all_files(p)
            else:
                yield p

    lines = []
    for f in all_files(directory):
        name = f.relative_to(directory).as_posix()
        require(f.is_file() and not any(c in name for c in "\n\r\\"), "文件类型或名称不适用")
        before = f.stat()
        sha = file_hash(f)
        after = f.stat()
        require((before.st_size, before.st_mtime_ns, before.st_ino) ==
                (after.st_size, after.st_mtime_ns, after.st_ino), "核验时文件发生变化")
        lines.append(f"{sha}  ./{name}\n")
    require(lines, "目录中无文件")
    return "".join(lines).encode("utf-8")


def snapshot(directory, manifest, create):
    external(directory)
    external(manifest)
    require(not manifest.resolve().is_relative_to(directory.resolve()), "清单必须放在快照之外")
    raw = inventory(directory)
    if create:
        with manifest.open("xb") as stream:
            stream.write(raw)
    else:
        require(manifest.read_bytes() == raw, "文件清单不符，检查新增、缺失或内容变化")
    print(sha256(raw).hexdigest())


def check_release(path):
    """核预先取得的具名发行文件，不联网。"""
    targets = (REPO / "gmst-margin-sources.tsv").read_text().splitlines()[1:]
    for line in targets:
        name, size, fingerprint, _ = line.split("\t")
        if path.name == name:
            require(path.stat().st_size == int(size) and file_hash(path) == fingerprint,
                    f"{name} 大小或 SHA-256 不符")
            print("已核", name)
            return
    raise ValueError("文件名不在固定来源清单中")


def check_env():
    errors = []
    for line in (REPO / "gmst-margin-requirements.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==")
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = "缺少"
        if name == "torch" and actual in (version, version + "+cu128"):
            continue
        if actual != version:
            errors.append(f"{line}，当前 {actual}")
    require(not errors, "依赖待处理\n" + "\n".join(errors))
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "请在屏蔽 GPU 的环境中检查依赖")
    import torch
    require(torch.version.cuda == "12.8", "需要 PyTorch CUDA 12.8 构建")
    print("指定依赖版本与 CUDA 构建相符，仍须 pip check 和运行器 check")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    data = actions.add_parser("build")
    data.add_argument("--dev", type=Path, required=True)
    data.add_argument("--train", nargs="+", type=Path, required=True)
    data.add_argument("--src", type=Path)
    data.add_argument("--out", type=Path, required=True)
    copy = actions.add_parser("engine")
    copy.add_argument("--assets", type=Path, required=True)
    source = copy.add_mutually_exclusive_group()
    source.add_argument("--src", type=Path)
    source.add_argument("--portable", action="store_true", help="从当前分支补齐便携引擎")
    snap = actions.add_parser("snapshot")
    snap.add_argument("directory", type=Path)
    snap.add_argument("manifest", type=Path)
    snap.add_argument("--create", action="store_true")
    actions.add_parser("verify").add_argument("files", type=Path, nargs="+")
    actions.add_parser("env")
    actions.add_parser("model").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(args.out, args.train, args.dev, args.src)
    elif args.action == "engine":
        print("新增文件数", engine(args.assets, args.src, portable=args.portable))
    elif args.action == "verify":
        for f in args.files:
            check_release(external(f))
    elif args.action == "model":
        verify_files(external(args.directory), PINS["model"])
        print("已核模型文件数", len(model_stats(args.directory)))
    elif args.action == "snapshot":
        snapshot(args.directory, args.manifest, args.create)
    else:
        check_env()


if __name__ == "__main__":
    main()
