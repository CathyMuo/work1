# -*- coding: utf-8 -*-
"""V0 脚本：与包内冻结规则一致、覆盖与段落数的计算、K 的判定规则、输出格式（检索用假函数，不联网）。"""
import gzip
import importlib.util
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from steprag import config, text

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location("v0_coverage", os.path.join(_HERE, "..", "scripts", "v0_coverage.py"))
v0 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(v0)

SAMPLES = [
    "Peter was born in 1950 in London. He directed the film. So the answer is London.",
    "Ann is the director of the film. Thus, the answer is Bob.",
    "Yes. It is. The film was made in 1990 by Cat. The End.\nSo the answer is 1990.",
    "So the answer is yes.", "", "Is Paris older than Rome?", "Name the director.", "Who is The Ann?",
    "The  Eiffel-Tower!", "A cat and an apple",
]


class TestParity(unittest.TestCase):
    def test_same_frozen_functions(self):
        for s in SAMPLES:
            self.assertEqual(v0.normalize_answer(s), text.normalize_answer(s))
            self.assertEqual(v0.draft_query(s), text.draft_query(s))
            self.assertEqual(v0.routes_to_closed_book(s), text.routes_to_closed_book(s))
            self.assertEqual(v0.entity_answer(s, "Where was Ann born?"), text.entity_answer(s, "Where was Ann born?"))

    def test_same_constants(self):
        self.assertEqual(v0.K_CHOICES, config.K_CHOICES)
        self.assertEqual(v0.P0_TOP_K, config.P0_TOP_K)
        self.assertEqual(v0.SHALLOW_K, config.SHALLOW_K)
        self.assertEqual(v0.BASELINE_MAX_PASSAGES, config.BASELINE_MAX_PASSAGES)
        self.assertEqual(v0.V0_MIN_GAIN_PP, config.V0_MIN_GAIN_PP)
        self.assertEqual(v0.V0_MAX_MEAN_POOL, config.V0_MAX_MEAN_POOL)
        self.assertEqual(v0.ANSWER_MARKER, config.ANSWER_MARKER)


def S(gains, pools):
    return {"gain_pp": {str(k): g for k, g in zip((10, 20, 30), gains)},
            "mean_pool": {str(k): m for k, m in zip((10, 20, 30), pools)}}


class TestDecideK(unittest.TestCase):
    def test_smallest_k_where_both_backbones_pass(self):
        sb = {"llama": S([7.9, 8.0, 9.0], [12, 22, 31]), "qwen3": S([9.0, 8.5, 10.0], [12, 22, 31])}
        d = v0.decide_k(sb, ["llama", "qwen3"])
        self.assertEqual(d["K"], 20)
        self.assertFalse(d["stop"])

    def test_mean_pool_limit(self):
        sb = {"llama": S([9.0, 9.0, 9.0], [30.5, 29, 29]), "qwen3": S([9.0, 9.0, 9.0], [12, 22, 29])}
        self.assertEqual(v0.decide_k(sb, ["llama", "qwen3"])["K"], 20)

    def test_stop_when_none_pass(self):
        sb = {"llama": S([1.0, 2.0, 7.99], [12, 22, 32]), "qwen3": S([9.0, 9.0, 9.0], [12, 22, 32])}
        d = v0.decide_k(sb, ["llama", "qwen3"])
        self.assertIsNone(d["K"])
        self.assertTrue(d["stop"])

    def test_other_backbones_do_not_matter_and_missing_fails(self):
        sb = {"llama": S([9, 9, 9], [12, 22, 32]), "qwen3": S([9, 9, 9], [12, 22, 32]),
              "other": S([0, 0, 0], [99, 99, 99])}
        self.assertEqual(v0.decide_k(sb, ["llama", "qwen3"])["K"], 10)
        self.assertTrue(v0.decide_k({"llama": sb["llama"]}, ["llama", "qwen3"])["stop"])


# ---------------------------------------------------------------- 一个小的端到端例子
Q1 = ("q1", "Where was Ann born?", ["Paris"])
Q2 = ("q2", "Is Paris big?", ["yes"])              # 布尔题：路由到闭卷，不是实体答案题
Q3 = ("q3", "Who directed Film Zed?", ["Quentin Rome"])

QHITS = {
    Q1[1]: [("p1", "Ann was born in Paris."), ("p2", "Bob lives in Rome."), ("p3", "Cat filler.")]
    + [(f"qa{i}", f"question filler a{i}") for i in range(17)],
    Q2[1]: [(f"qb{i}", f"question filler b{i}") for i in range(20)],
    Q3[1]: [(f"qc{i}", f"question filler c{i}") for i in range(20)],
}
DRAFTS_A = {"q1": "Ann was born in Paris. So the answer is Paris.", "q2": "So the answer is yes.",
            "q3": "Film Zed was directed by someone famous. So the answer is Bob."}
DRAFTS_B = {"q1": "Ann was born in Paris. So the answer is Paris.", "q2": "So the answer is yes.",
            "q3": "Film Zed had a director who was famous. So the answer is Bob."}
DRAFTS_C = {"q1": "Ann was born in France. So the answer is Paris.", "q2": "So the answer is no.",
            "q3": "The famous director made Film Zed. So the answer is Bob."}


def deep_hits(prefix, rank):
    out = [(f"{prefix}{i}", f"draft filler {prefix}{i}") for i in range(30)]
    out[rank] = (f"{prefix}ans", "Film Zed was directed by Quentin Rome.")
    return out


DHITS = {
    "Ann was born in Paris.": [("p1", "Ann was born in Paris."), ("d1", "draft one")],
    "Film Zed was directed by someone famous.": deep_hits("da", 6),     # 只在前 10 以内
    "Film Zed had a director who was famous.": deep_hits("db", 14),     # 只在前 20 以内
    "Ann was born in France.": [("e1", "France text")],
    "The famous director made Film Zed.": deep_hits("dc", 2),
}
INDEX = dict(QHITS)
INDEX.update(DHITS)


def fake_search(query, k):
    return list(INDEX.get(query, []))[:k]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        self.p = lambda name: os.path.join(d, name)
        write_jsonl(self.p("questions.jsonl"), [{"id": q, "question": t, "golden_answers": a} for q, t, a in (Q1, Q2, Q3)])
        with open(self.p("qids.json"), "w") as f:
            json.dump({"ids": ["q1", "q2", "q3"]}, f)
        write_jsonl(self.p("llama_s1.jsonl"), [{"id": k, "draft": v} for k, v in DRAFTS_A.items()])
        write_jsonl(self.p("qwen_s1.jsonl"), [{"id": k, "draft": v} for k, v in DRAFTS_B.items()])
        write_jsonl(self.p("qwen_s2.jsonl"), [{"id": k, "draft": v} for k, v in DRAFTS_C.items()])
        base = {"q1": ["Ann was born in Paris.", "Bob lives in Rome.", "Cat filler.", "draft one"],
                "q2": [],
                "q3": [t for _, t in QHITS[Q3[1]][:3]] + [t for _, t in deep_hits("da", 6)[:5]]}
        write_jsonl(self.p("llama_base.jsonl"), [{"id": k, "context": v} for k, v in base.items()])
        self.manifest = {
            "rule_backbones": ["llama", "qwen3"],
            "datasets": [{"name": "hotpotqa", "questions": self.p("questions.jsonl"), "qids": self.p("qids.json"),
                          "backbones": {"llama": {"drafts": [self.p("llama_s1.jsonl")],
                                                  "baseline": self.p("llama_base.jsonl")},
                                        "qwen3": {"drafts": [self.p("qwen_s1.jsonl"), self.p("qwen_s2.jsonl")]}}}],
        }

    def tearDown(self):
        self.tmp.cleanup()

    def run_v0(self, manifest=None, search=fake_search):
        return v0.run(manifest or self.manifest, "unused", 2, "txt", "title", search_fn=search, log=io.StringIO())

    def test_coverage_pool_and_decision(self):
        records, summ = self.run_v0()
        lb, qb = summ["backbones"]["llama"], summ["backbones"]["qwen3"]
        self.assertEqual(lb["n_entity"], 2)
        self.assertEqual(lb["baseline_source"], "measured")
        self.assertEqual(lb["selfcheck_match"], 1.0)
        self.assertEqual(lb["baseline_cov"], 50.0)
        self.assertEqual(lb["cov"], {"5": 50.0, "10": 100.0, "20": 100.0, "30": 100.0})
        self.assertEqual(lb["gain_pp"]["10"], 50.0)
        self.assertEqual(lb["mean_pool"]["10"], (4 + 13) / 2)
        self.assertEqual(lb["mean_pool"]["30"], (4 + 33) / 2)
        self.assertEqual(qb["baseline_source"], "simulated")
        self.assertEqual(qb["cov"]["10"], 50.0)
        self.assertEqual(qb["cov"]["20"], 100.0)
        self.assertIn("seeds_pool", qb["reference"])
        self.assertEqual(summ["decision"]["K"], 20)          # qwen3 要到 K = 20 才覆盖第三题
        self.assertTrue(summ["decision"]["valid"])
        self.assertEqual(summ["n_errors"], 0)
        kinds = {r["type"] for r in records}
        self.assertEqual(kinds, {"question", "draft"})
        r2 = [r for r in records if r["type"] == "question" and r["qid"] == "q2"][0]
        self.assertTrue(r2["routed"])
        self.assertFalse(r2["entity"])
        # 空草稿查询（只有答案行）不发检索
        self.assertEqual(summ["n_queries"], 3 + 2 + 2 + 2)

    def test_questions_as_json_array(self):
        with open(self.p("questions.json"), "w", encoding="utf-8") as f:
            json.dump([{"_id": q, "question": t, "answer": a[0]} for q, t, a in (Q1, Q2, Q3)], f, indent=1)
        man = json.loads(json.dumps(self.manifest))
        man["datasets"][0]["questions"] = self.p("questions.json")
        man["fields"] = {"question_id": "_id", "answers": "answer"}
        _, summ = self.run_v0(man)
        self.assertEqual(summ["decision"]["K"], 20)
        self.assertEqual(summ["backbones"]["llama"]["n_entity"], 2)

    def test_selfcheck_mismatch_invalidates(self):
        base = self.p("llama_base.jsonl")
        write_jsonl(base, [{"id": "q1", "context": ["Bob lives in Rome.", "Ann was born in Paris."]},
                           {"id": "q2", "context": []}, {"id": "q3", "context": ["x"]}])
        _, summ = self.run_v0()
        self.assertLess(summ["backbones"]["llama"]["selfcheck_match"], 1.0)
        self.assertFalse(summ["decision"]["valid"])

    def test_missing_draft_invalidates(self):
        write_jsonl(self.p("qwen_s1.jsonl"), [{"id": "q1", "draft": DRAFTS_B["q1"]}])
        _, summ = self.run_v0()
        self.assertEqual(summ["backbones"]["qwen3"]["n_missing_draft"], 2)
        self.assertFalse(summ["decision"]["valid"])

    def test_search_errors_invalidate(self):
        def bad(query, k):
            if query.startswith("Film"):
                raise RuntimeError("boom")
            return fake_search(query, k)
        _, summ = self.run_v0(search=bad)
        self.assertGreater(summ["n_errors"], 0)
        self.assertFalse(summ["decision"]["valid"])

    def test_main_writes_jsonl_and_gzip(self):
        class FakeSearcher:
            def __init__(self, *a, **k):
                pass

            def search(self, query, k):
                return fake_search(query, k)

        mpath = self.p("manifest.json")
        with open(mpath, "w") as f:
            json.dump(self.manifest, f)
        for extra in ([], ["--gzip"], ["--summary-only"]):
            buf = io.BytesIO()
            fake_stdout = io.TextIOWrapper(buf, encoding="utf-8")
            with mock.patch.object(v0, "Searcher", FakeSearcher), mock.patch("sys.stdout", fake_stdout), \
                    mock.patch("sys.stderr", io.StringIO()), \
                    mock.patch.dict(os.environ, {"STEPRAG_INDEX_URL": "http://localhost:1/idx"}):
                rc = v0.main(["--manifest", mpath] + extra)
            self.assertEqual(rc, 0)
            data = buf.getvalue()
            if "--gzip" in extra:
                data = gzip.decompress(data)
            lines = data.decode("utf-8").strip().split("\n")
            last = json.loads(lines[-1])
            self.assertEqual(last["type"], "summary")
            self.assertEqual(last["decision"]["K"], 20)
            if "--summary-only" in extra:
                self.assertEqual(len(lines), 1)
            else:
                self.assertGreater(len(lines), 1)

    def test_missing_index_url(self):
        mpath = self.p("manifest.json")
        with open(mpath, "w") as f:
            json.dump(self.manifest, f)
        with mock.patch.dict(os.environ, {"STEPRAG_INDEX_URL": ""}), mock.patch("sys.stderr", io.StringIO()):
            self.assertEqual(v0.main(["--manifest", mpath]), 2)


if __name__ == "__main__":
    unittest.main()
