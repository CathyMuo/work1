# -*- coding: utf-8 -*-
"""环境进程池：一局一个子进程，互不影响；卡死或崩掉的进程会被换掉。

这里的等待时限只用来发现卡死的环境，不限制实验时长。
"""
import importlib
import multiprocessing as mp
import os
import time
from multiprocessing.connection import wait

START_TIMEOUT = 600.0
STEP_TIMEOUT = 300.0
RECYCLE = 200                 # 每个进程开过这么多局就换新的，免得内存越积越多


def load_factory(spec):
    mod, _, name = spec.partition(":")
    return getattr(importlib.import_module(mod), name)


def _serve(conn, factory):
    os.environ["OMP_NUM_THREADS"] = "1"
    make = game = None
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg[0] == "quit":
            if game is not None:
                try:
                    game.close()
                except Exception:
                    pass
            return
        try:
            if msg[0] == "start":
                if game is not None:
                    old, game = game, None
                    old.close()
                if make is None:
                    make = load_factory(factory)
                game = make(msg[1])
                trace = [game.reset()]
                for action in msg[2]:
                    trace.append(game.step(action))
                conn.send(("ok", trace))
            else:
                conn.send(("ok", game.step(msg[1])))
        except Exception as e:  # 环境里的任何异常都交给主进程处理
            conn.send(("err", f"{type(e).__name__}: {e}"[:500]))


class EnvPool:
    """start/step 只负责发出去，collect 一次收齐。返回 {槽位: ("ok", 内容) 或 ("err", 说明)}。"""

    def __init__(self, n, factory="agentrl.alf_env:open_game", start_timeout=START_TIMEOUT, step_timeout=STEP_TIMEOUT,
                 method="forkserver", graceful_close=False):
        self.n = int(n)
        self.factory = factory
        self.timeouts = {"start": start_timeout, "step": step_timeout}
        self.ctx = mp.get_context(method)
        if method == "forkserver":
            self.ctx.set_forkserver_preload([factory.partition(":")[0]])
        self.procs = [None] * self.n
        self.conns = [None] * self.n
        self.opened = [0] * self.n
        self.pending = {}            # 槽位 -> 截止时间
        self.replaced = 0
        self.graceful_close = graceful_close

    def _spawn(self, slot):
        a, b = self.ctx.Pipe()
        p = self.ctx.Process(target=_serve, args=(b, self.factory), daemon=True)
        p.start()
        b.close()
        self.procs[slot], self.conns[slot], self.opened[slot] = p, a, 0

    def _drop(self, slot, polite=False):
        p, c = self.procs[slot], self.conns[slot]
        if p is None:
            return
        if polite:
            try:
                c.send(("quit",))
                p.join(5)
            except (BrokenPipeError, OSError):
                pass
        if p.is_alive():
            p.kill()
            p.join(10)
        c.close()
        self.procs[slot] = self.conns[slot] = None

    def _send(self, slot, msg):
        if slot in self.pending:
            raise RuntimeError(f"槽位 {slot} 上一条还没收")
        self.pending[slot] = time.monotonic() + self.timeouts[msg[0]]
        try:
            self.conns[slot].send(msg)
        except (BrokenPipeError, OSError):
            pass                     # 进程已死，collect 时会发现

    def start(self, slot, path, prefix=()):
        if self.procs[slot] is not None and (self.opened[slot] >= RECYCLE or not self.procs[slot].is_alive()):
            self._drop(slot, polite=True)
        if self.procs[slot] is None:
            self._spawn(slot)
        self.opened[slot] += 1
        self._send(slot, ("start", path, list(prefix)))

    def step(self, slot, action):
        self._send(slot, ("step", action))

    def collect(self):
        out = {}
        while self.pending:
            by_conn = {self.conns[s]: s for s in self.pending}
            left = max(0.0, min(self.pending.values()) - time.monotonic())
            for c in wait(list(by_conn), timeout=left):
                slot = by_conn[c]
                try:
                    out[slot] = c.recv()
                except (EOFError, OSError):
                    out[slot] = ("err", "环境进程退出")
                    self._drop(slot)
                    self.replaced += 1
                del self.pending[slot]
            now = time.monotonic()
            for slot in [s for s, t in self.pending.items() if t <= now]:
                out[slot] = ("err", "环境进程超时没有回应")
                del self.pending[slot]
                self._drop(slot)
                self.replaced += 1
        return out

    def close(self):
        for slot in range(self.n):
            self._drop(slot, polite=self.graceful_close)
        self.pending.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
