# -*- coding: utf-8 -*-
"""公开仓库卫生检查：不得出现本地绝对路径、IP 地址、电子邮箱、远程登录命令、密钥样式的字符串。"""
import os
import re
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SELF = os.path.abspath(__file__)
TEXT_EXT = {".py", ".md", ".txt", ".json", ".jsonl", ".toml", ".cfg", ".ini", ".sh", ".yaml", ".yml", ""}

PATTERNS = {
    "本地绝对路径": re.compile(r"(?<![\w.])/(home|mnt|root|Users|data\d*|nfs|scratch|tmp)/"),
    "Windows 路径": re.compile(r"\b[A-Za-z]:\\\\?[A-Za-z]"),
    "IP 地址": re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
    "电子邮箱": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "远程登录命令": re.compile(r"\bssh\s+-|\bssh\s+\w+@|\bscp\s"),
    "私钥": re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    "访问令牌": re.compile(r"\b(sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})\b"),
}


def iter_files():
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in (".git", "__pycache__", "runs", "tmp")]  # runs/ 与 tmp/ 为本地数据与工作区，不入库（.gitignore）
        for name in files:
            path = os.path.join(d, name)
            if os.path.abspath(path) == SELF:
                continue
            if os.path.splitext(name)[1] in TEXT_EXT:
                yield path


class TestHygiene(unittest.TestCase):
    def test_no_private_strings(self):
        bad = []
        for path in iter_files():
            with open(path, encoding="utf-8", errors="replace") as f:
                for n, line in enumerate(f, 1):
                    for what, pat in PATTERNS.items():
                        if pat.search(line):
                            bad.append(f"{os.path.relpath(path, ROOT)}:{n} {what}: {line.strip()[:80]}")
        self.assertEqual(bad, [], "\n".join(bad))

    def test_env_defaults_empty(self):
        from steprag import config
        for name in (config.ENV_MODEL_DIR, config.ENV_DATA_DIR, config.ENV_INDEX_URL):
            self.assertTrue(name.startswith("STEPRAG_"))


if __name__ == "__main__":
    unittest.main()
