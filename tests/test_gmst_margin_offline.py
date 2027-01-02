"""离线准备工具回归。仅使用合成内容与临时目录。"""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from gmst_margin.protocol import PINS, digest
from scripts import gmst_offline as offline


def row(i):
    return dict(id=f"q{i}", question=f"Q {i}", answer="A", level="x", type="t",
                supporting_facts={"title": ["T"], "sent_id": [0]},
                context={"title": ["T"], "sentences": [["Sentence"]]})


class TestOffline(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_json_and_two_parquet_batches(self):
        rows = [row(i) for i in range(200)]
        path = self.root / "train.json"
        path.write_text(json.dumps(rows))
        expected = sorted(rows, key=lambda r: sha256(("20261015:hotpotqa:" + r["id"]).encode()).digest())
        a = offline.training([path])
        with patch.object(offline, "parquet_rows", return_value=iter(rows[::-1])):
            b = offline.training([Path("b.parquet"), Path("a.parquet")])
        self.assertEqual(a, b)
        self.assertEqual([r["_id"] for r in a], [r["id"] for r in expected])
        self.assertEqual(a[0]["context"], [["T", ["Sentence"]]])
        self.assertEqual(a[0]["supporting_facts"], [["T", 0]])
        self.assertEqual(offline.pairs([{"title": "T", "sent_id": 3}], "sent_id"), [["T", 3]])

    def test_invalid_input_fails_closed(self):
        path = self.root / "train.json"
        path.write_text(json.dumps([row(1)] * 200))
        with self.assertRaisesRegex(ValueError, "重复"):
            offline.training([path])
        with self.assertRaisesRegex(ValueError, "长度"):
            offline.pairs({"title": ["T"], "sentences": []}, "sentences")
        path.write_text(json.dumps([row(1)]))
        with self.assertRaisesRegex(ValueError, "完整训练集"):
            offline.training([path])
        with self.assertRaisesRegex(ValueError, "开发集"):
            offline.build(self.root / "assets", [path], path, None)
        self.assertFalse((self.root / "assets").exists())
        with self.assertRaisesRegex(ValueError, "新路径"):
            offline.build(self.root, [path], path, None)
        with self.assertRaisesRegex(ValueError, "仓库外"):
            offline.external(offline.REPO / "bad")

    def test_context_not_covered_by_question_digest(self):
        r = offline.convert(row(1), "dev")
        pins = dict(n=1, order=sha256(b"q1\n").hexdigest(), content=digest([["q1", "Q 1", "A"]]))
        with patch.dict(PINS, dev=pins), patch.object(offline, "DATA", {}):
            offline.write_split(self.root, "dev", [r])
        target = self.root / "dev.json"
        expected = sha256(target.read_bytes()).hexdigest()
        r["context"][0][1][0] = "changed"
        with patch.dict(PINS, dev=pins), patch.object(offline, "DATA", {"dev.json": expected}):
            with self.assertRaisesRegex(ValueError, "完整字节"):
                offline.write_split(self.root, "dev", [r])

    def test_inventory(self):
        index = self.root / "index"
        index.mkdir()
        f = index / "one file"
        f.write_bytes(b"a")
        manifest = self.root / "manifest"
        with patch("builtins.print") as show:
            offline.snapshot(index, manifest, True)
            self.assertEqual(manifest.read_text(), sha256(b"a").hexdigest() + "  ./one file\n")
            offline.snapshot(index, manifest, False)
            show.assert_called_with(sha256(manifest.read_bytes()).hexdigest())
        with self.assertRaises(FileExistsError):
            offline.snapshot(index, manifest, True)
        with self.assertRaisesRegex(ValueError, "之外"):
            offline.snapshot(index, index / "self", True)
        f.write_bytes(b"b")
        with self.assertRaisesRegex(ValueError, "清单不符"):
            offline.snapshot(index, manifest, False)
        f.write_bytes(b"a")
        other = index / "added"
        other.write_bytes(b"c")
        with self.assertRaisesRegex(ValueError, "清单不符"):
            offline.snapshot(index, manifest, False)
        other.unlink()
        other.symlink_to(f)
        with self.assertRaisesRegex(ValueError, "符号链接"):
            offline.inventory(index)

    def test_release_check(self):
        f = self.root / "sample.whl"
        f.write_bytes(b"a")
        table = self.root / "gmst-margin-sources.tsv"
        table.write_text("head\nsample.whl\t1\t" + sha256(b"a").hexdigest() + "\turl\n")
        with patch.object(offline, "REPO", self.root):
            with patch("builtins.print"):
                offline.check_release(f)
            f.write_bytes(b"b")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                offline.check_release(f)
            with self.assertRaisesRegex(ValueError, "文件名"):
                offline.check_release(self.root / "unknown.whl")

    def test_environment_rejects_partial_install(self):
        with patch.object(offline.metadata, "version", return_value="other"):
            with self.assertRaisesRegex(ValueError, "transformers==4.51.3"):
                offline.check_env()

    def test_adapter_copy_and_conflict(self):
        f = self.root / "src" / offline.ADAPTER
        self.assertEqual(offline.engine(self.root), 1)
        self.assertEqual(f.stat().st_size, 873)
        self.assertEqual(sha256(f.read_bytes()).hexdigest(), PINS["engine"][offline.ADAPTER])
        before = f.stat().st_mtime_ns
        self.assertEqual(offline.engine(self.root), 0)
        self.assertEqual(f.stat().st_mtime_ns, before)
        f.write_bytes(b"conflict")
        with self.assertRaisesRegex(ValueError, "指纹不符"):
            offline.engine(self.root)
        self.assertEqual(f.read_bytes(), b"conflict")

    def test_no_writes_to_link_or_partial_source(self):
        other = self.root / "mounted"
        other.mkdir()
        (self.root / "src").symlink_to(other)
        with self.assertRaisesRegex(ValueError, "链接"):
            offline.engine(self.root)
        with self.assertRaisesRegex(ValueError, "缺少"):
            offline.engine(self.root, other)
        self.assertFalse(list(other.iterdir()))

    def test_fixed_sources(self):
        from urllib.parse import unquote
        table = offline.REPO / "gmst-margin-sources.tsv"
        names = set()
        for line in table.read_text().splitlines()[1:]:
            name, size, fingerprint, url = line.split("\t")
            self.assertEqual(unquote(url.rsplit("/", 1)[-1]), name)
            self.assertNotIn(name, names)
            self.assertGreater(int(size), 0)
            self.assertRegex(fingerprint, "^[0-9a-f]{64}$")
            names.add(name)
        self.assertTrue({"en_core_web_sm-3.7.1-py3-none-any.whl", "hotpot_train_v1.1.json",
                         "pytrec_eval-0.5.tar.gz", "beir-1.0.1.tar.gz"} <= names)
