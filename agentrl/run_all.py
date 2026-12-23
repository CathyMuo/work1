# -*- coding: utf-8 -*-
"""按顺序把整个预实验跑完：第一道检查 → 第一遍六种 → 判定 → ⑤补满 75 次更新 → 该不该跑第二遍 → 判定。

用法：python -m agentrl.run_all [--accept-check1 "理由"] [--set train.micro_batch_per_gpu=8]

每次运行一个独立进程，跑完即释放显存。重复执行同一条命令就是接着跑：
已结束的跳过，停下或被杀掉的自动续跑；有 failed.json 的停在那里，查明原因后加 --retry-failed 再继续。
"""
import argparse
import os
import subprocess
import sys

from . import judge, protocol
from .common import REPO, StopRequested, check_stop, log, read_json, study_root, write_json


def status(path, done="done.json"):
    """none / done / failed / partial"""
    if not os.path.exists(path):
        return "none"
    if os.path.exists(os.path.join(path, done)):
        return "done"
    if os.path.exists(os.path.join(path, "failed.json")):
        return "failed"
    return "partial"


class Runner:
    def __init__(self, sets, accept, retry_failed, call=subprocess.call):
        self.sets, self.accept, self.retry, self.call = [x for s in sets or [] for x in ("--set", s)], accept, retry_failed, call

    def go(self, module, args, path, done="done.json", fresh_ok=True):
        """跑一项；返回 True 表示已完成。"""
        check_stop()
        st = status(path, done)
        name = os.path.relpath(path, study_root()) + (" 补满" if done != "done.json" else "")
        if st == "done":
            log(f"已完成，跳过：{name}")
            return
        if st == "failed" and not self.retry:
            raise SystemExit(f"{name} 有 failed.json，先查原因；确认可以继续后加 --retry-failed")
        cmd = [sys.executable, "-m", module, *args, *self.sets]
        if st != "none" and fresh_ok:
            cmd.append("--resume")
        log(f"开始：{name}（{'续跑' if st != 'none' else '新开'}）")
        code = self.call(cmd, cwd=REPO)
        if code == 3:
            raise StopRequested(f"{name} 按 runs/STOP 停下")
        if module.endswith("train") and code != 0:
            raise SystemExit(f"{name} 退出码 {code}，停在这里")
        if status(path, done) != "done":
            raise SystemExit(f"{name} 没有正常结束（退出码 {code}），停在这里")

    def train(self, arm, seed, extend=False):
        path = os.path.join(study_root(), f"seed{seed}", f"arm{arm}")
        args = ["--arm", str(arm), "--seed", str(seed)]
        if extend:
            args.append("--extend")
        if self.accept:
            args += ["--accept-check1", self.accept]
        self.go("agentrl.train", args, path, "extend_done.json" if extend else "done.json", fresh_ok=not extend)


def verdict():
    v = judge.judge()
    write_json(os.path.join(study_root(), "verdict.json"), v)
    print("\n".join(judge.lines(v)), flush=True)
    return v


def run(runner):
    runner.go("agentrl.check_one", [], os.path.join(study_root(), "check1"))
    c = read_json(os.path.join(study_root(), "check1", "done.json"))
    if not c["passed"] and not runner.accept:
        log("第一道检查没有通过，到此为止。请运行 python -m agentrl.report 回传结果")
        return "CHECK1_FAILED"
    first, second = protocol.SEEDS
    if c["passed"]:
        runner.accept = None
    for arm in protocol.FIRST_PASS_ORDER:
        runner.train(arm, first)
    v = verdict()
    if v["problems"]:
        raise SystemExit(f"各次运行的设置不一致，判定作废，停在这里：{v['problems']}")
    runner.train(protocol.EXTEND_ARM, first, extend=True)
    if v["verdict"] != "RUN_SECOND_PASS" and v["stage"] == "first":
        log("按第一遍的规则停下，不跑第二遍")
        return verdict()["verdict"]
    for arm in protocol.FIRST_PASS_ORDER:
        runner.train(arm, second)
    return verdict()["verdict"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="整个预实验")
    ap.add_argument("--accept-check1", metavar="理由")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--set", action="append", metavar="键=值", help="只能改显存设置，所有运行一起改")
    args = ap.parse_args(argv)
    try:
        got = run(Runner(args.set, args.accept_check1, args.retry_failed))
    except StopRequested as e:
        log(f"{e}；删掉 runs/STOP 后重复同一条命令就能接着跑")
        return 3
    log(f"结束：{got}。请运行 python -m agentrl.report 整理回传")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
