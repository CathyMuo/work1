# -*- coding: utf-8 -*-
"""单局 ALFWorld。只在环境子进程里导入，主进程不需要 textworld。"""
import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler


class AlfGame:
    """与官方包装的差别只有一处：直接用 textworld.start，不经过 gym 注册；观测文字相同。

    每局步数上限由采样循环管，不在这里管。
    """

    def __init__(self, path):
        infos = textworld.EnvInfos(won=True, admissible_commands=True)
        self.env = textworld.start(path, request_infos=infos, wrappers=[AlfredDemangler(shuffle=False)])

    @staticmethod
    def _unpack(state):
        return str(state["feedback"]), [str(c) for c in state["admissible_commands"]], bool(state["won"])

    def reset(self):
        return self._unpack(self.env.reset())

    def step(self, action):
        return self._unpack(self.env.step(action)[0])

    def close(self):
        self.env.close()


def open_game(path):
    return AlfGame(path)
