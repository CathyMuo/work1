# -*- coding: utf-8 -*-
"""C1（指南第 13 节）：scripts/c1_corpus.py 的建库（build）与接口核对（check-index），以及
scripts/n2_probe.py diag --corpus-by-dataset 的 C1 实现检查（T0 → D0 端到端）。全部用合成数据，只用 CPU 与标准库。"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, "..", "scripts", file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cc = _load("c1_corpus_under_test", "c1_corpus.py")
n2 = _load("n2_probe_for_c1", "n2_probe.py")
t0 = _load("k1_t0_for_c1", "k1_t0.py")

import bka_probe as bka  # noqa: E402
from k1probe import data as kd  # noqa: E402
from k1probe.chains import title_of  # noqa: E402
from n2probe import c1  # noqa: E402
from steprag.retrieval import Passage  # noqa: E402
from steprag.text import draft_query  # noqa: E402

DSS = ("2wikimultihopqa", "hotpotqa")
BBS = ("Llama-3.1-8B-Instruct", "Qwen3-8B")
N_DEV = 2300
SECRET = "Moon Song is a 1949 film directed by Dee Wu."      # 段落正文：任何回传的输出里都不能出现
PAGES = {
    "Moon Song": SECRET,
    "Dee Wu": "Dee Wu was a director born in Rome.",
    "Sun Song": "Sun Song is a 1950 film produced by Kay Lo.",
    "Kay Lo": "Kay Lo was a producer.",
    "Zed Lane": "Zed Lane was born in Paris.",
    "Rome": "Rome is a city.",
    "Paris": "Paris is a city in France.",
    "Ann": "Ann was born in Rome.",
    "Bob": "Bob is a name.",
    'The "Quoted" Page': "This page has quotes in its title.",
    "Filler Page": "Filler Page is a filler.",
}
DISTRACT = ["Rome", "Paris", "Ann", "Bob", 'The "Quoted" Page']
# 非路由题：问题、金标答案、金标支撑标题、P0 的标题、草稿、池中 P0 之后的标题
REAL = [
    ("Who directed the film Moon Song?", ["Dee Wu"], ["Moon Song", "Dee Wu"], ["Moon Song", "Rome", "Ann"],
     "Moon Song was directed by Dee Wu. So the answer is Dee Wu.", ["Dee Wu", "Bob"]),
    ("Where was Zed Lane born?", ["Paris"], ["Zed Lane"], ["Zed Lane", "Paris", "Rome"],
     "Zed Lane was born in Rome. So the answer is Rome.", ["Ann"]),
    ("Who produced the film Sun Song?", ["Kay Lo"], ["Sun Song", "Kay Lo"], ["Sun Song", "Rome", "Bob"],
     "Sun Song is a film of some year. So the answer is Bob.", ["Ann"]),
]
# train 里的特殊段落：与 dev 相同（去重）、同标题不同正文（另一段，空白规范化）、空标题与空正文（跳过）
TRAIN_EXTRA = [("Moon Song", SECRET), ("Moon Song", "Moon Song   was remade\nin 1960."), ("  ", "No title here."),
               ("Empty Text", "   ")]


def spec_of(i):
    """dev 第 i 题：（问题, 金标答案, 金标支撑标题）。probe300 = 第 2000–2299 题，前 3 题是非路由题，其余是路由题。"""
    if 2000 <= i < 2000 + len(REAL):
        return REAL[i - 2000][:3]
    return (f"Is filler q{i} old?", ["yes"], ["Filler Page"])


def context_titles(gold):
    return list(dict.fromkeys(list(gold) + DISTRACT))


def flash_row(i, ds="hotpotqa"):
    q, ans, gold = spec_of(i)
    titles = context_titles(gold)
    return {"id": f"q{i}", "question": q, "golden_answers": ans,
            "metadata": {"supporting_facts": {"title": list(gold), "sent_id": [0] * len(gold)},
                         "context": {"title": titles, "sentences": [[PAGES[t]] for t in titles]}}}


def official_2wiki_row(i):
    q, ans, gold = spec_of(i)
    return {"_id": f"q{i}", "type": "compositional", "question": q, "answer": ans[0],
            "supporting_facts": [[t, 0] for t in gold], "context": [[t, [PAGES[t]]] for t in context_titles(gold)]}


def flash_train_rows():
    rows = []
    for j, (t, x) in enumerate(TRAIN_EXTRA):
        titles = [t] + DISTRACT
        rows.append({"id": f"t{j}", "question": f"Train question {j}?", "golden_answers": ["x"],
                     "metadata": {"supporting_facts": {"title": [t], "sent_id": [0]},
                                  "context": {"title": titles, "sentences": [[x]] + [[PAGES[d]] for d in DISTRACT]}}})
    return rows


def official_2wiki_train_rows():
    return [{"_id": f"t{j}", "question": f"Train question {j}?", "answer": "x", "supporting_facts": [[t, 0]],
             "context": [[t, [x]]] + [[d, [PAGES[d]]] for d in DISTRACT]} for j, (t, x) in enumerate(TRAIN_EXTRA)]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def read_corpus(path):
    with open(path, encoding="ascii") as f:
        return [json.loads(x) for x in f if x.strip()]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        r = self.tmp.name
        self.data, self.src, self.root = (os.path.join(r, x) for x in ("data", "src", "c1corpus"))
        self.bka_dir, self.t0_dir, self.d0_dir = (os.path.join(r, "runs", "c1", x) for x in ("bka", "k1t0", "n2"))
        ids = [f"q{i}" for i in range(N_DEV)]
        for ds in DSS:                                   # FlashRAG 版的 dev（0a、T0、D0 用的题集）与 probe300
            write_jsonl(os.path.join(self.data, ds, "questions.jsonl"), [flash_row(i, ds) for i in range(N_DEV)])
            write_json(os.path.join(self.data, "qids", f"{ds}_probe300.json"), ids[2000:])
        write_jsonl(os.path.join(self.data, "hotpotqa", "train.jsonl"), flash_train_rows())     # HotpotQA：FlashRAG
        write_json(os.path.join(self.src, "2wiki", "train.json"), official_2wiki_train_rows())  # 2Wiki：官方（JSON 数组）
        write_json(os.path.join(self.src, "2wiki", "dev.json"), [official_2wiki_row(i) for i in range(N_DEV)])
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, {"STEPRAG_DATA_DIR": self.data, "STEPRAG_C1_DIR": "",
                                                         "STEPRAG_INDEX_URL": "http://localhost:9212/c1_hotpotqa"}))
        stack.enter_context(mock.patch.dict(c1.EXPECTED_ROWS, {"hotpotqa": {"train": 4, "dev": N_DEV},
                                                               "2wikimultihopqa": {"train": 4, "dev": N_DEV}}))
        stack.enter_context(mock.patch.object(n2, "DATASETS", DSS))
        stack.enter_context(mock.patch.object(t0, "DATASETS", DSS))

    def cli(self, mod, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            rc = mod.main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def build(self, ds, *extra):
        src = () if ds == "hotpotqa" else ("--train", os.path.join(self.src, "2wiki", "train.json"),
                                           "--dev", os.path.join(self.src, "2wiki", "dev.json"))
        return self.cli(cc, "build", "--dataset", ds, "--root", self.root, *src, *extra)

    def build_ok(self, ds):
        rc, out, err = self.build(ds)
        self.assertEqual(rc, 0, err + out)
        return json.loads(out)

    def corpus_map(self, ds):
        """标题 → 该标题第一段的（段号, 正文）。"""
        m = {}
        for r in read_corpus(c1.corpus_path(self.root, ds)):
            m.setdefault(title_of(r["contents"]), (r["id"], r["contents"]))
        return m


class TestParagraphs(unittest.TestCase):
    def test_shapes(self):
        cols = {"metadata": {"context": {"title": ["A", "B"], "sentences": [[" One.", " Two. "], ["Three."]]}}}
        self.assertEqual(c1.paragraphs_of(cols, "hotpotqa", "q"), ("metadata.context", [("A", "One. Two."),
                                                                                         ("B", "Three.")]))
        pairs = {"context": [["A", ["One.", "Two."]], ["B", "Three  four."]]}
        self.assertEqual(c1.paragraphs_of(pairs, "2wikimultihopqa", "q"),
                         ("context", [("A", "One. Two."), ("B", "Three four.")]))
        mus = {"paragraphs": [{"idx": 0, "title": "A", "paragraph_text": "x  y", "is_supporting": True}]}
        self.assertEqual(c1.paragraphs_of(mus, "musique", "q"), ("paragraphs", [("A", "x y")]))
        self.assertEqual(c1.paragraphs_of({"metadata": mus}, "musique", "q")[0], "metadata.paragraphs")

    def test_unreadable(self):
        flash_musique = {"metadata": {"question_decomposition": [{"support_paragraph": {"title": "A"}}]}}
        with self.assertRaises(kd.StructureError) as cm:
            c1.paragraphs_of(flash_musique, "musique", "q")
        self.assertIn("question_decomposition", str(cm.exception))
        with self.assertRaises(kd.StructureError):
            c1.paragraphs_of({"metadata": {"supporting_facts": {}}}, "hotpotqa", "q")
        with self.assertRaises(kd.StructureError):
            c1.paragraphs_of({"paragraphs": [{"title": "A"}]}, "musique", "q")

    def test_format_and_title_rule(self):
        for t in ("Plain", 'The "Quoted" Page', '"Heroes" (TV series)', 'a"', '"'):
            self.assertEqual(title_of(c1.contents_of(t, "Body.")), t)
        self.assertEqual(c1.pid_of("hotpotqa", 12), "c1-hotpotqa-0000012")
        self.assertEqual(c1.clean(" a \n b\t c "), "a b c")
        self.assertEqual(c1.shape({"b": [1], "a": {"x": "s"}}, 2), "dict{a:dict{x:str},b:list[int]}")


class TestBuild(Base):
    def test_hotpotqa_flashrag(self):
        rc, out, err = self.build("hotpotqa", "--dry-run")
        self.assertEqual(rc, 0, err + out)
        dry = json.loads(out)
        self.assertNotIn(SECRET, out)                                       # 字段结构里只有键名与类型
        self.assertNotIn("Moon Song", out)
        self.assertFalse(os.path.exists(self.root))                         # --dry-run 不写文件
        meta = dry["sources"]["dev"]["fields"]["metadata"]
        self.assertIn("dict{sentences:list[list[str]],title:list[str]}", meta["context"])
        s = self.build_ok("hotpotqa")
        self.assertEqual(s["corpus"]["sha256"], dry["corpus"]["sha256"])     # dry-run 打印的就是将写出的语料哈希
        rows = read_corpus(c1.corpus_path(self.root, "hotpotqa"))
        self.assertEqual(len(rows), 12)                                     # 11 个标题 + Moon Song 的第二段
        self.assertEqual([r["id"] for r in rows], [c1.pid_of("hotpotqa", i) for i in range(12)])
        self.assertEqual(rows[0]["contents"], '"Moon Song"\n' + SECRET)    # 先 train 后 dev，第一次出现的保留
        self.assertEqual(rows[1]["contents"], '"Rome"\nRome is a city.')
        self.assertIn('"Moon Song"\nMoon Song was remade in 1960.', [r["contents"] for r in rows])
        self.assertEqual(sum(1 for r in rows if title_of(r["contents"]) == 'The "Quoted" Page'), 1)
        c = s["counts"]
        self.assertEqual((c["n_passages"], c["n_empty_title"], c["n_empty_text"], c["n_titles"],
                          c["n_titles_multi_passage"], c["n_title_roundtrip_bad"]), (12, 1, 1, 11, 1, 0))
        self.assertTrue(all(s["checks"].values()))
        self.assertEqual(s["sources"]["train"]["fields_used"], {"metadata.context": 4})
        self.assertEqual(s["sources"]["dev"]["paragraphs_per_question"]["median"], 6)
        self.assertEqual(s["probe300"]["n_gold_titles"], s["probe300"]["n_gold_titles_found"])
        self.assertEqual(s["gold_text_only_report"]["n_found_same_text"], s["gold_text_only_report"]["n_gold_paragraphs"])
        with open(c1.corpus_path(self.root, "hotpotqa"), "rb") as f:
            body = f.read()
        self.assertEqual(kd.sha256_file(c1.corpus_path(self.root, "hotpotqa")), s["corpus"]["sha256"])
        self.assertEqual((len(body), body.count(b"\n")), (s["corpus"]["bytes"], s["corpus"]["lines"]))
        body.decode("ascii")
        rec = c1.read_record(self.root, "hotpotqa")
        self.assertEqual(rec["corpus"]["lines"], 12)
        text = json.dumps(rec)
        self.assertNotIn(self.tmp.name, text)                              # 建库记录不含路径
        self.assertNotIn(SECRET, text)
        self.assertEqual(rec["sources"]["train"]["name"], "train.jsonl")
        self.assertEqual(len(rec["sources"]["train"]["sha256"]), 64)
        self.assertEqual(self.build("hotpotqa")[0], 2)                      # 不覆盖
        self.assertFalse(os.path.exists(c1.corpus_path(self.root, "hotpotqa") + ".tmp"))

    def test_2wiki_official_json_array(self):
        s = self.build_ok("2wikimultihopqa")
        self.assertEqual(s["sources"]["dev"]["fields_used"], {"context": N_DEV})
        self.assertEqual(s["sources"]["dev"]["name"], "dev.json")
        self.assertIn("list[list[list[str]|str]]", s["sources"]["dev"]["fields"]["top"]["context"])
        self.assertEqual(s["counts"]["n_passages"], 12)
        self.assertTrue(all(r["id"].startswith("c1-2wikimultihopqa-")
                            for r in read_corpus(c1.corpus_path(self.root, "2wikimultihopqa"))))

    def test_rows_mismatch_stops_without_writing(self):
        with mock.patch.dict(c1.EXPECTED_ROWS, {"2wikimultihopqa": {"train": 167454, "dev": N_DEV}}):
            rc, out, _ = self.build("2wikimultihopqa")
        self.assertEqual(rc, 3)
        s = json.loads(out)
        self.assertEqual((s["status"], s["checks"]["rows_ok"]), ("check_failed", False))
        self.assertFalse(os.path.exists(c1.corpus_path(self.root, "2wikimultihopqa")))
        self.assertFalse(os.path.exists(c1.record_path(self.root, "2wikimultihopqa")))
        self.assertFalse(os.path.exists(c1.corpus_path(self.root, "2wikimultihopqa") + ".tmp"))
        self.assertEqual(self.build_ok("2wikimultihopqa")["status"], "ok")   # 失败不留下文件，可以重建

    def test_support_only_and_missing_gold(self):
        only_gold = []
        for i in range(N_DEV):                                              # 每题只带金标段：中位数 < 5
            r = official_2wiki_row(i)
            r["context"] = [c for c in r["context"] if c[0] in spec_of(i)[2]]
            only_gold.append(r)
        p = os.path.join(self.src, "2wiki", "dev.json")
        write_json(p, only_gold)
        rc, out, _ = self.build("2wikimultihopqa")
        self.assertEqual(rc, 3)
        self.assertFalse(json.loads(out)["checks"]["distractors_ok"])
        rows = [official_2wiki_row(i) for i in range(N_DEV)]                # dev 源文件缺一个金标段（Kay Lo）
        rows[2002]["context"] = [c for c in rows[2002]["context"] if c[0] != "Kay Lo"]
        write_json(p, rows)
        rc, out, _ = self.build("2wikimultihopqa")
        self.assertEqual(rc, 3)
        s = json.loads(out)
        self.assertFalse(s["checks"]["probe300_gold_titles_ok"])
        self.assertEqual(s["probe300"]["first_questions_missing_gold"], ["q2002"])

    def test_bad_json(self):
        p = os.path.join(self.src, "2wiki", "dev.json")
        for body in ('[{"_id": "q0", "context": [', '{"_id": "q0"}\n{"_id": \n'):
            with open(p, "w", encoding="utf-8") as f:
                f.write(body)
            rc, out, err = self.build("2wikimultihopqa", "--dry-run")
            self.assertEqual(rc, 2, err + out)
            s = json.loads(out)
            self.assertIn("dev.json", s["error"])
            self.assertNotIn(self.tmp.name, out)                            # 报错里不留路径
            self.assertIsNone(s["sources"]["dev"]["rows"])

    def test_mixed_fields(self):
        rows = flash_train_rows()
        rows[1] = {"id": "t1", "context": [["X", ["Y."]], ["A", ["B."]], ["C", ["D."]], ["E", ["F."]], ["G", ["H."]]]}
        write_jsonl(os.path.join(self.data, "hotpotqa", "train.jsonl"), rows)
        rc, out, _ = self.build("hotpotqa", "--dry-run")
        self.assertEqual(rc, 3)
        s = json.loads(out)
        self.assertFalse(s["checks"]["single_field_ok"])
        self.assertEqual(s["sources"]["train"]["fields_used"], {"metadata.context": 3, "context": 1})

    def test_inputs(self):
        self.assertEqual(self.cli(cc, "build", "--dataset", "hotpotqa")[0], 2)            # 没有 --root 与 STEPRAG_C1_DIR
        with mock.patch.dict(os.environ, {"STEPRAG_C1_DIR": self.root}):
            rc, out, _ = self.cli(cc, "build", "--dataset", "hotpotqa", "--dry-run")
        self.assertEqual(rc, 0, out)
        rc, out, _ = self.build("2wikimultihopqa", "--dev", os.path.join(self.src, "nope.json"))
        self.assertEqual(rc, 2)
        os.makedirs(c1.corpus_dir(self.root, "hotpotqa"))
        write_json(os.path.join(c1.corpus_dir(self.root, "hotpotqa"), "other.json"), {})
        self.assertEqual(self.build("hotpotqa")[0], 2)                                     # 语料目录必须是空的


class TestMusique(unittest.TestCase):
    """MuSiQue：FlashRAG 版没有 paragraphs，不能建库（退出码 2，回传字段结构）；官方版的 paragraphs 可以。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data, self.root = os.path.join(self.tmp.name, "data"), os.path.join(self.tmp.name, "c1corpus")
        ids = [f"m{i}" for i in range(2417)]
        qd = lambda gold: [{"id": k, "question": "sub?", "answer": "a", "support_paragraph": {   # noqa: E731
            "idx": k, "title": t, "paragraph_text": PAGES[t], "is_supporting": True}} for k, t in enumerate(gold)]
        flash = []
        for i, q in enumerate(ids):
            gold = ["Moon Song", "Dee Wu"] if i % 2 else ["Zed Lane"]
            flash.append({"id": q, "question": "Who directed the film Moon Song?", "golden_answers": ["Dee Wu"],
                          "metadata": {"answerable": True, "question_decomposition": qd(gold)}})
        write_jsonl(os.path.join(self.data, "musique", "questions.jsonl"), flash)
        write_jsonl(os.path.join(self.data, "musique", "train.jsonl"), flash[:3])
        qdir = os.path.join(self.data, "qids")
        write_json(os.path.join(qdir, "musique_eval50.json"), bka.spread_sample(ids, 50))
        write_json(os.path.join(qdir, "musique_eval150.json"), bka.spread_sample(ids, 150))
        write_json(os.path.join(qdir, "musique_probe300.json"), bka.expected_probe_list("musique", ids, qdir))
        self.official = os.path.join(self.tmp.name, "src", "musique_ans_v1.0_dev.jsonl")
        titles = ["Moon Song", "Dee Wu", "Zed Lane"] + DISTRACT
        write_jsonl(self.official, [{"id": f"2hop__{i}", "question": "q?", "answer": "a", "answerable": True,
                                     "paragraphs": [{"idx": j, "title": t, "paragraph_text": PAGES[t],
                                                     "is_supporting": j < 2} for j, t in enumerate(titles)]}
                                    for i in range(2417)])
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, {"STEPRAG_DATA_DIR": self.data}))
        stack.enter_context(mock.patch.dict(c1.EXPECTED_ROWS, {"musique": {"train": 2417, "dev": 2417}}))

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            rc = cc.main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_flashrag_musique_refused(self):
        rc, out, _ = self.cli("build", "--dataset", "musique", "--root", self.root, "--dry-run")
        self.assertEqual(rc, 2)
        s = json.loads(out)
        self.assertIn("paragraphs", s["error"])
        self.assertIn("question_decomposition", s["sources"]["train"]["fields"]["metadata"])
        self.assertNotIn(SECRET, out)

    def test_official_musique(self):
        rc, out, err = self.cli("build", "--dataset", "musique", "--root", self.root, "--train", self.official,
                                "--dev", self.official)
        self.assertEqual(rc, 0, err + out)
        s = json.loads(out)
        self.assertEqual(s["sources"]["dev"]["fields_used"], {"paragraphs": 2417})
        self.assertEqual(s["counts"]["n_passages"], 8)
        self.assertTrue(all(s["checks"].values()))
        self.assertEqual(s["gold_text_only_report"]["n_found_same_text"], s["gold_text_only_report"]["n_gold_paragraphs"])


class FakeRetriever:
    """check-index 用：mode 为 ok（返回库里的段）、foreign（混入 wiki-18 式的纯数字段号）或 text（正文被改）。"""
    mode = "ok"
    pages = {}

    def __init__(self, url, text_field="txt", title_field="title"):
        pass

    def search(self, query, k):
        out = [Passage(pid=pid, text=text) for pid, text in list(self.pages.values())[:k]]
        if self.mode == "foreign":
            out[0] = Passage(pid="1234567", text=out[0].text)
        elif self.mode == "text":
            out[0] = Passage(pid=out[0].pid, text=out[0].text + " changed")
        elif self.mode == "error":
            raise RuntimeError("检索失败：connection refused")
        return out


class TestCheckIndex(Base):
    def test_check_index(self):
        self.build_ok("hotpotqa")
        FakeRetriever.pages = self.corpus_map("hotpotqa")
        args = ("check-index", "--dataset", "hotpotqa", "--root", self.root, "--n", "3", "--k", "4")
        with mock.patch.object(cc, "HttpBM25Retriever", FakeRetriever):
            rc, out, _ = self.cli(cc, *args, "--dry-run")
            self.assertEqual((rc, json.loads(out)["status"], json.loads(out)["n_queries"]), (0, "dry_run", 3))
            for mode, want in (("ok", 0), ("foreign", 3), ("text", 3), ("error", 1)):
                FakeRetriever.mode = mode
                rc, out, err = self.cli(cc, *args)
                self.assertEqual(rc, want, (mode, err + out))
                s = json.loads(out)
                if mode == "ok":
                    self.assertEqual((s["n_hits"], s["n_ids_not_in_corpus"]), (12, 0))
                    self.assertTrue(all(s["checks"].values()))
                if mode == "foreign":
                    self.assertEqual(s["first_ids_not_in_corpus"], ["1234567"])
                if mode == "text":
                    self.assertEqual(s["n_text_mismatch"], 3)
                self.assertNotIn(SECRET, out)
        FakeRetriever.mode = "ok"
        with mock.patch.dict(os.environ, {"STEPRAG_INDEX_URL": ""}):
            self.assertEqual(self.cli(cc, *args)[0], 2)
        self.assertEqual(self.cli(cc, "check-index", "--dataset", "2wikimultihopqa", "--root", self.root)[0], 2)


class TestD0C1(Base):
    """C1 的 T0 → D0：0a 的池子取自建好的库；D0 按数据集扫各自的库并做 C1 的实现检查。"""

    def setUp(self):
        super().setUp()
        for ds in DSS:
            self.build_ok(ds)
        self.write_0a()

    def write_0a(self, tamper=None):
        os.makedirs(self.bka_dir, exist_ok=True)
        for ds in DSS:
            cmap = self.corpus_map(ds)
            for bb in BBS:
                with open(os.path.join(self.bka_dir, f"0a.{ds}.{bb}.jsonl"), "w", encoding="utf-8") as f:
                    for i in range(2000, N_DEV):
                        if i < 2000 + len(REAL):
                            q, golds, gold, p0t, draft, more = REAL[i - 2000]
                            pool = [cmap[t] for t in p0t + more]
                            rec = {"routed": False, "draft": draft, "draft_query": draft_query(draft),
                                   "p0_ids": [p for p, _ in pool[:3]], "pool_ids": [p for p, _ in pool],
                                   "pool_texts": [x for _, x in pool], "seconds": {"retrieval": 0.01, "draft": 1.0}}
                        else:
                            rec = {"routed": True, "draft": None, "draft_query": None, "p0_ids": [], "pool_ids": [],
                                   "pool_texts": [], "seconds": {}}
                        rec.update(dataset=ds, backbone=bb, model=bb, qid=f"q{i}")
                        if tamper and (ds, bb, i) == tamper[0]:
                            tamper[1](rec)
                        f.write(json.dumps(rec) + "\n")

    def run_t0(self):
        rc, out, err = self.cli(t0, "--in-dir", self.bka_dir, "--out-dir", self.t0_dir, "--datasets", *DSS)
        self.assertEqual(rc, 0, err + out)
        return json.loads(out)

    def diag(self, *extra, out_dir=None):
        return self.cli(n2, "diag", "--in-dir", self.bka_dir, "--out-dir", out_dir or self.d0_dir,
                        "--t0-summary", os.path.join(self.t0_dir, "t0.summary.json"),
                        "--corpus-by-dataset", self.root, *extra)

    def test_end_to_end(self):
        ts = self.run_t0()
        rc, out, err = self.cli(n2, "diag", "--in-dir", self.bka_dir, "--out-dir", self.d0_dir, "--t0-summary",
                                os.path.join(self.t0_dir, "t0.summary.json"), "--corpus-by-dataset", self.root,
                                "--dry-run")
        self.assertEqual(rc, 0, err + out)
        dry = json.loads(out)
        self.assertEqual((dry["setting"], dry["guide"]), ("C1", "13.4"))
        self.assertEqual(dry["c1_corpus_lines_expected"], {ds: 12 for ds in DSS})
        self.assertFalse(os.path.exists(self.d0_dir))
        rc, out, err = self.diag()
        self.assertEqual(rc, 0, err + out)
        s = json.loads(out)
        self.assertEqual((s["setting"], s["guide"], s["task"]), ("C1", "13.4", "W1-1217-01"))
        self.assertTrue(s["full_run"])
        impl = s["implementation_checks"]
        self.assertEqual(set(impl), {"corpus_lines_ok", "corpus_sha256_ok", "pool_gold_in_corpus_ok", "t0_crosscheck_ok",
                                     "all_gold_titles_in_corpus_ok", "pool_ids_in_corpus_ok", "probe300_sha256_ok"})
        self.assertTrue(all(impl.values()), impl)
        self.assertEqual(s["probe300_ref"]["status"], "absent")
        self.assertEqual(s["t0_crosscheck"]["status"], "match")
        self.assertEqual(s["verdict"]["role"], "only_report_in_C1")
        self.assertIn(s["verdict"]["D0"], ("pass", "fail"))
        by = s["corpus"]["by_dataset"]
        for ds in DSS:
            self.assertEqual((by[ds]["n_lines"], by[ds]["expected"], by[ds]["n_pool_ids_not_in_corpus"]), (12, 12, 0))
            self.assertEqual(by[ds]["n_gold_titles_found"], by[ds]["n_gold_titles_wanted"])
        self.assertEqual(s["merged"]["categories"]["L0"], 0)
        self.assertEqual((s["merged"]["n_nonrouted"], s["merged"]["n_all_gold"]), (12, 8))
        p = s["c1_predictions_only_report"]
        self.assertAlmostEqual(p["P1_all_gold_in_pool_given_nonrouted"], 8 / 12)
        self.assertTrue(p["P1_holds"])
        self.assertEqual(p["P2_T0_K2_retained"], ts["verdict"]["T0_K2"] == "j1b_eligible")
        self.assertEqual(p["P3_T0_K1_avail"], ts["verdict"]["T0_K1_avail"])
        self.assertNotIn(SECRET, out)
        out.encode("ascii")
        self.assertEqual(self.diag()[0], 2)                                  # 不覆盖

    def test_foreign_pool_id_and_text(self):
        self.write_0a(tamper=(("hotpotqa", "Qwen3-8B", 2001), lambda r: r["pool_ids"].__setitem__(1, "1234567")))
        self.run_t0()
        rc, out, _ = self.diag()
        self.assertEqual(rc, 3, out)
        s = json.loads(out)
        self.assertEqual(s["verdict"]["D0"], "implementation_check_failed")
        self.assertFalse(s["implementation_checks"]["pool_ids_in_corpus_ok"])
        self.assertEqual(s["corpus"]["by_dataset"]["hotpotqa"]["first_pool_ids_not_in_corpus"], ["1234567"])
        self.assertTrue(s["implementation_checks"]["t0_crosscheck_ok"])
        self.write_0a(tamper=(("2wikimultihopqa", "Llama-3.1-8B-Instruct", 2000),
                              lambda r: r["pool_texts"].__setitem__(2, r["pool_texts"][2] + " Extra.")))
        rc, out, _ = self.diag(out_dir=self.d0_dir + "_b")
        self.assertEqual(rc, 3, out)
        self.assertEqual(json.loads(out)["corpus"]["by_dataset"]["2wikimultihopqa"]["n_pool_text_mismatch"], 1)

    def test_corpus_changed_and_gold_missing(self):
        self.run_t0()
        p = c1.corpus_path(self.root, "hotpotqa")
        with open(p, "a", encoding="ascii") as f:                          # 语料被追加一行：行数、哈希与记录不符
            f.write(json.dumps({"id": "c1-hotpotqa-0000099", "contents": '"Extra"\nExtra.'}) + "\n")
        rc, out, _ = self.diag()
        self.assertEqual(rc, 3, out)
        impl = json.loads(out)["implementation_checks"]
        self.assertEqual((impl["corpus_lines_ok"], impl["corpus_sha256_ok"]), (False, False))
        rows = [r for r in read_corpus(p) if title_of(r["contents"]) not in ("Extra", "Kay Lo")]
        with open(p, "w", encoding="ascii") as f:                          # 去掉一个金标页，并同步建库记录
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=True) + "\n")
        with open(c1.record_path(self.root, "hotpotqa"), encoding="utf-8") as f:
            rec = json.load(f)
        rec["corpus"].update(sha256=kd.sha256_file(p), lines=len(rows))
        write_json(c1.record_path(self.root, "hotpotqa"), rec)
        rc, out, _ = self.diag(out_dir=self.d0_dir + "_b")
        self.assertEqual(rc, 3, out)
        s = json.loads(out)
        self.assertFalse(s["implementation_checks"]["all_gold_titles_in_corpus_ok"])
        self.assertTrue(s["implementation_checks"]["corpus_sha256_ok"])
        self.assertEqual(s["merged"]["categories"]["L0"], 2)                 # 两个骨干的 Sun Song 题

    def test_inputs_refused(self):
        self.run_t0()
        t0s = os.path.join(self.t0_dir, "t0.summary.json")
        base = ("diag", "--corpus-by-dataset", self.root)
        self.assertEqual(self.cli(n2, *base, "--in-dir", self.bka_dir, "--out-dir", self.d0_dir)[0], 2)  # 默认 T0
        self.assertEqual(self.cli(n2, *base, "--out-dir", self.d0_dir, "--t0-summary", t0s)[0], 2)      # 默认 0a
        self.assertEqual(self.cli(n2, *base, "--in-dir", self.bka_dir, "--t0-summary", t0s)[0], 2)      # 默认结果目录
        self.assertEqual(self.cli(n2, *base, "--in-dir", os.path.abspath(os.path.join("runs", "bka")), "--out-dir",
                                  self.d0_dir, "--t0-summary", t0s)[0], 2)                         # 绝对路径写法也拒绝
        self.assertEqual(self.diag("--corpus", self.root)[0], 2)
        self.assertEqual(self.cli(n2, *base, "--in-dir", self.bka_dir, "--out-dir", self.d0_dir, "--t0-summary",
                                  t0s + ".missing")[0], 2)
        write_json(os.path.join(c1.corpus_dir(self.root, "hotpotqa"), "extra.jsonl"), {})
        rc, out, _ = self.diag()
        self.assertEqual(rc, 2)
        self.assertIn("corpus.jsonl", json.loads(out)["error"])
        os.remove(os.path.join(c1.corpus_dir(self.root, "hotpotqa"), "extra.jsonl"))
        os.remove(c1.record_path(self.root, "2wikimultihopqa"))
        self.assertEqual(self.diag()[0], 2)
        self.assertFalse(os.path.exists(self.d0_dir))

    def test_probe300_ref(self):
        self.run_t0()
        sha = {ds: kd.sha256_file(os.path.join(self.data, "qids", f"{ds}_probe300.json")) for ds in DSS}
        ref = os.path.join(self.tmp.name, "old_d1.summary.json")
        write_json(ref, {"stage": "d1", "probe300_sha256": dict(sha, musique="0" * 64)})
        rc, out, err = self.diag("--probe300-ref", ref, "--dry-run")
        self.assertEqual((rc, json.loads(out)["probe300_ref"]["status"]), (0, "match"), err + out)
        rc, out, err = self.diag("--probe300-ref", ref)
        self.assertEqual(rc, 0, err + out)
        s = json.loads(out)
        self.assertEqual(s["probe300_ref"], {"status": "match", "file": "old_d1.summary.json", "mismatched": []})
        self.assertTrue(s["implementation_checks"]["probe300_sha256_ok"])
        write_json(ref, {"probe300_sha256": dict(sha, hotpotqa="f" * 64)})          # 清单与旧设定不同：不能配对
        rc, out, _ = self.diag("--probe300-ref", ref, out_dir=self.d0_dir + "_b")
        self.assertEqual(rc, 3, out)
        s = json.loads(out)
        self.assertEqual((s["probe300_ref"]["mismatched"], s["verdict"]["D0"]), (["hotpotqa"], "implementation_check_failed"))
        self.assertFalse(s["implementation_checks"]["probe300_sha256_ok"])
        write_json(ref, {"probe300_sha256": {"hotpotqa": sha["hotpotqa"]}})         # 缺数据集
        self.assertEqual(self.diag("--probe300-ref", ref, out_dir=self.d0_dir + "_c")[0], 2)
        self.assertEqual(self.diag("--probe300-ref", ref + ".missing", out_dir=self.d0_dir + "_c")[0], 2)
        write_json(ref, [1, 2])
        self.assertEqual(self.diag("--probe300-ref", ref, out_dir=self.d0_dir + "_c")[0], 2)
        self.assertFalse(os.path.exists(self.d0_dir + "_c"))
        rc, out, _ = self.cli(n2, "diag", "--probe300-ref", ref, "--corpus", self.root, "--dry-run")  # 只用于 C1
        self.assertEqual(rc, 2)
        self.assertIn("--probe300-ref", json.loads(out)["error"])

    def test_smoke_first(self):
        rc, out, err = self.cli(t0, "--in-dir", self.bka_dir, "--out-dir", self.t0_dir, "--datasets", *DSS,
                                "--backbones", "Qwen3-8B", "--first", "5")
        self.assertEqual(rc, 0, err + out)
        rc, out, err = self.diag("--first", "5", "--backbones", "Qwen3-8B")
        self.assertEqual(rc, 0, err + out)
        s = json.loads(out)
        self.assertEqual((s["verdict"]["D0"], s["t0_crosscheck"]["status"]), ("not_evaluated", "match"))
        self.assertTrue(all(s["implementation_checks"].values()))
        self.assertIsNone(s["c1_predictions_only_report"]["P3_T0_K1_avail"])


class TestWiki18Unchanged(unittest.TestCase):
    def test_parser_default(self):
        a = n2.build_parser().parse_args(["diag"])
        self.assertIsNone(a.corpus_by_dataset)                              # 不给时走第 12.2 节的原路径


if __name__ == "__main__":
    unittest.main()
