# -*- coding: utf-8 -*-
"""收入的第三方代码：许可证、文件头、改动标注、不联网。"""
import ast
import os
import re
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TP = os.path.join(ROOT, "agentrl", "third_party")
BANNED = ("requests", "urllib", "http", "httpx", "wandb", "swanlab", "mlflow", "huggingface_hub", "modelscope", "subprocess", "hdfs")


def py_files(base):
    for d, dirs, files in os.walk(base):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(d, f)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class TestVendored(unittest.TestCase):
    def test_license_and_notice(self):
        self.assertIn("Apache License", read(os.path.join(TP, "LICENSE")))
        self.assertIn("Bytedance", read(os.path.join(TP, "Notice.txt")))
        self.assertIn("verl-agent (GiGPO) team", read(os.path.join(TP, "Notice.txt")))

    def test_every_file_is_listed_and_modified_files_are_marked(self):
        table = {m.group(1): m.group(2) for m in re.finditer(r"^\| `([^`]+)` \| `[^`]+` \| `[0-9a-f]{16}` \| \d+ → \d+ \| (.+) \|$", read(os.path.join(TP, "SOURCES.md")), re.M)}
        files = {os.path.relpath(p, TP).replace(os.sep, "/"): read(p) for p in py_files(TP)}
        ours = {"__init__.py", "graphgpo/__init__.py"}
        self.assertEqual(set(files) - ours, set(table))
        for name, change in table.items():
            self.assertEqual("[agentrl] 本文件由 agentrl 改过" in files[name], change != "原样", name)
            if change != "原样":
                self.assertIn("Licensed under the Apache License", files[name], name)

    def test_no_network_or_shell_modules(self):
        for path in py_files(TP):
            for node in ast.walk(ast.parse(read(path))):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else []
                for n in names:
                    self.assertNotIn(n.split(".")[0], BANNED, path)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, ("system", "popen"), path)

    def test_own_code_only_starts_known_programs(self):
        used = [os.path.basename(p) for p in py_files(os.path.join(ROOT, "agentrl")) if not p.startswith(TP) and "subprocess" in read(p)]
        self.assertEqual(sorted(used), ["preflight.py", "run_all.py", "smoke.py"])

    def test_own_modules_import_without_heavy_packages(self):
        """主要模块不在顶层导入 torch、ray、verl、textworld，自检和判定在任何机器上都能跑。"""
        for path in py_files(os.path.join(ROOT, "agentrl")):
            if path.startswith(TP) or path.endswith("alf_env.py"):
                continue
            for node in ast.parse(read(path)).body:
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                for n in names:
                    self.assertNotIn(n.split(".")[0], ("torch", "ray", "verl", "vllm", "textworld", "transformers", "omegaconf"), path)


if __name__ == "__main__":
    unittest.main()
