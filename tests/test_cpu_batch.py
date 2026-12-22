# -*- coding: utf-8 -*-
"""指南第 16 节（W1-1222-02）的 CPU 批：cpubatch/ 的规则与门槛，以及 scripts/cpu_batch.py 的 check、run 端到端。
全部用合成数据，只用 CPU 与标准库；检索用假的检索类，不开端口。"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))

import bka_probe as bka  # noqa: E402
import cpu_batch as cb  # noqa: E402
import tax_probe as tp  # noqa: E402
from cpubatch import chainreach as cr, jia, mentions as mt, recur as rc  # noqa: E402
from k1probe import data as kd  # noqa: E402
from n2probe import c1, cover as cv  # noqa: E402
from steprag.retrieval import Passage  # noqa: E402

WIKI2, HOTPOT, MUSIQUE = cb.DATASETS
BBS = cb.BACKBONES


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_corpus(path, ds, pages):
    """pages：[(标题, 正文)]；段号按行号编。"""
    write_jsonl(path, [{"id": c1.pid_of(ds, i), "contents": c1.contents_of(t, x)} for i, (t, x) in enumerate(pages)])


def scan_of(pages, wanted, seeds=(), ds=HOTPOT):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "corpus.jsonl")
        write_corpus(path, ds, pages)
        return mt.scan(ds, path, set(wanted) | set(seeds), seeds)


# ================================================================ 提及
class TestMentions(unittest.TestCase):
    def matcher(self, *titles):
        m = mt.TitleMatcher()
        for i, t in enumerate(titles):
            m.add(t, i)
        return m.finish()

    def test_longest_match(self):
        m = self.matcher("New York", "New York City", "City Hall", "It (film)", "It")
        self.assertEqual(m.find(mt.tokens("He left New York City Hall.")), {1})        # 最长优先，用过的词不再参与别的匹配
        self.assertEqual(m.find(mt.tokens("He left New York, City Hall.")), {0, 2})
        self.assertEqual(m.find(mt.tokens("He saw It (film) twice.")), {3})            # 括号保留
        self.assertEqual(m.find(mt.tokens("new york and Newark")), set())              # 区分大小写、整词
        self.assertEqual(m.find([]), set())

    def test_scan(self):
        pages = [("Moon Song", "Moon Song was made by Dee Wu."), ("Dee Wu", "Dee Wu was born in Rome."),
                 ("Moon Song", "The remake starred Ann."), ("Rome", "Rome is a city."), ("Ann", "Ann met Dee Wu.")]
        s = scan_of(pages, {"moon song", "ann"}, {"dee wu", "absent"})
        self.assertEqual((s.n_lines, s.ids_sequential, len(s.pages)), (5, True, 4))
        self.assertEqual(s.mentioned("moon song"), {"dee wu", "ann"})                  # 同标题各段合并；自指不算
        self.assertEqual(s.mentioned("moon song", {0}), {"dee wu"})                    # 只看给定的行
        self.assertEqual(s.mentioned("rome"), set())                                   # 没要求留下的页
        self.assertEqual(s.n_inlinks, {"dee wu": 2})                                   # Moon Song 与 Ann 两页
        good = c1.contents_of("Rome", "Rome is a city.")
        self.assertTrue(s.same_text(c1.pid_of(HOTPOT, 3), good))
        self.assertFalse(s.same_text(c1.pid_of(HOTPOT, 3), good + " "))
        for pid in ("3", c1.pid_of(MUSIQUE, 3), c1.pid_of(HOTPOT, 5), "c1-hotpotqa-3"):
            self.assertIsNone(s.row_of(pid), pid)

    def test_shuffled_ids(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "corpus.jsonl")
            write_jsonl(path, [{"id": c1.pid_of(HOTPOT, 1 - i), "contents": '"A"\nb'} for i in range(2)])
            self.assertFalse(mt.scan(HOTPOT, path, need_mentions=False).ids_sequential)


# ================================================================ 甲
class TestJia(unittest.TestCase):
    PAGES = [("Seed", "Seed points to Fwd and Both."), ("Fwd", "Nothing here."), ("Rev", "Rev cites Seed."),
             ("Both", "Both cites Seed."), ("None", "Alone."), ("Step", "Step cites Rev."),
             ("Rev (disambiguation)", "It cites Seed.")]

    def test_codes_one_step_only(self):
        s = scan_of(self.PAGES, {"fwd", "rev", "both", "none", "step"}, {"seed"})
        self.assertEqual(jia.page_codes(s, ["fwd", "rev", "both", "none", "step"], ["seed"]),
                         ["fwd", "rev", "both", "none", "none"])                       # step 要两步才到，不算
        self.assertEqual(jia.page_codes(s, ["fwd"], ["seed"], visible={1}), ["none"])  # 提及所在的段不可见
        self.assertEqual(jia.page_codes(s, ["rev"], []), ["none"])

    def test_entity_variant_is_wider(self):
        s = scan_of([("Ann (singer)", "Ann (singer) sang."), ("Song", "Song was sung by Ann.")], {"song"}, {"ann singer"})
        self.assertEqual(jia.page_codes(s, ["song"], ["ann singer"]), ["none"])
        self.assertEqual(jia.page_codes(s, ["song"], ["ann singer"], entity=True), ["rev"])

    def test_flags(self):
        def f(*codes):
            x = jia.flags(codes)
            return x["fill_one"], x["fill_all"], x["main"]
        self.assertEqual(f("rev"), (True, True, True))
        self.assertEqual(f("fwd", "rev"), (True, True, True))
        self.assertEqual(f("fwd", "both"), (True, True, False))       # 没有一页是仅反向
        self.assertEqual(f("rev", "none"), (True, False, False))      # 没有补齐
        self.assertEqual(f(), (False, False, False))

    def test_verdict_boundaries(self):
        pp = lambda k: 100.0 * k / 1800                                                # noqa: E731
        cases = [(90, 90, "pass", "pass"), (400, 89, "stop_seed_identification", "gray"),
                 (90, 36, "stop_seed_identification", "gray"), (90, 35, "drop", "drop"), (89, 60, "drop", "gray"),
                 (89, 20, "drop", "drop"), (89, 90, "conflict", "pass")]
        for ideal, deploy, want, band in cases:
            v = jia.verdict(pp(ideal), pp(deploy))
            self.assertEqual((v["verdict"], v["deploy_band"]), (want, band), (ideal, deploy))
        self.assertTrue(jia.verdict(pp(400), pp(90))["experiment2_expected_weak"])
        self.assertTrue(jia.verdict(pp(400), pp(180))["experiment2_expected_weak"])
        self.assertFalse(jia.verdict(pp(400), pp(181))["experiment2_expected_weak"])
        self.assertTrue(jia.verdict(pp(90), pp(20))["seed_identification"])

    def rec(self, titles, draft="It is unknown. So the answer is Bob.", routed=False):
        return {"qid": "q", "routed": routed, "draft": draft, "draft_query": draft, "p0_ids": ["0", "1", "2"],
                "pool_ids": [str(i) for i in range(len(titles))], "pool_texts": [c1.contents_of(t, "x") for t in titles]}

    def state(self, titles, golds=("Seed", "Rev"), **kw):
        return jia.row_state(self.rec(titles, **kw), "Who made it?", ["Zed"], list(golds), HOTPOT, {"seed", "rev", "none"})

    def test_state_seeds_and_group(self):
        st = self.state(["Ax", "Ax", "Seed", "B", "C", "D"])
        self.assertEqual((st["deploy"], st["ideal"]), (["ax", "seed", "b", "c"], ["seed"]))      # 前 4 个不同标题
        self.assertEqual((st["missing_pool"], st["d0"]["category"]), (["rev"], cv.CAT_L1_NOKEY))
        self.assertTrue(jia.in_group(st))
        self.assertFalse(jia.in_group(self.state(["Ax", "B", "C"])))                             # 池中没有金标页
        self.assertFalse(jia.in_group(self.state(["Ax", "Seed", "C"], draft="Rev made it. So the answer is Bob.")))  # 有钥
        self.assertFalse(jia.in_group(self.state(["Ax", "Seed", "C"], draft="So the answer is Zed.")))   # 草稿答对
        st = self.state(["Seed"], routed=True)
        self.assertEqual((jia.in_group(st), st["missing_pool"]), (False, []))

    def test_analyze_and_summarize(self):
        s = scan_of(self.PAGES, {"rev", "none", "fwd"}, {"seed", "ax"})
        rows = [jia.analyze(self.state(t, g), s) for t, g in (
            (["Ax", "Seed", "B"], ("Seed", "Rev")),                     # 仅反向：n
            (["Ax", "Seed", "B"], ("Seed", "Rev", "None")),             # 只补得了一页
            (["Ax", "B", "C", "D", "Seed"], ("Seed", "Rev")),           # 种子排第 5：理想有、部署没有
            (["Ax", "Seed", "B"], ("Seed",)))]                          # 不缺页
        x = jia.summarize(rows)
        self.assertEqual((x["n_total"], x["n_group"]), (4, 3))
        self.assertEqual([x["group"][v]["n_main"] for v in ("ideal", "deploy")], [2, 1])
        self.assertEqual([x["group"][v]["n_fill_one"] for v in ("ideal", "deploy")], [3, 2])
        self.assertEqual(x["main_pp"]["deploy"], 25.0)
        self.assertEqual(x["group"]["deploy"]["n_multi_fill_one"], 1)
        self.assertEqual(x["group"]["ideal"]["single_missing_row_types"], {"rev": 2, "fwd": 0, "both": 0, "none": 0})
        self.assertEqual((x["n_deploy_main_within_cap"], rows[0]["rev_inlinks"]), (1, [3]))    # 3 页提及 Seed
        self.assertNotIn("Seed", json.dumps(rows))


# ================================================================ T0-①′
class TestChainReach(unittest.TestCase):
    def test_hops_2wiki(self):
        h = cr.hops_2wiki([["Moon Song", "director", "Dee Wu"], ["Dee Wu", "born in", "Rome"]], ["Moon Song", "Dee Wu"])
        self.assertEqual([(x["gold"], x["bridge"], x["query"]) for x in h],
                         [("moon song", False, "Moon Song director"), ("dee wu", True, "Dee Wu born in")])
        h = cr.hops_2wiki([["Moon", "director", "I. Kern"], ["I. Kern", "born in", "Rome"]], ["Moon (film)", "Ivo Kern"])
        self.assertEqual([x["gold"] for x in h], ["moon film", "ivo kern"])      # 先去括号，再配剩下的唯一一页
        cmp_ = cr.hops_2wiki([["A1", "born", "1900"], ["B1", "born", "1910"]], ["A1", "B1"])
        self.assertFalse(cr.eligible(cmp_))                                      # 没有桥值
        for ev, titles in ((None, ["A"]), ([], ["A"]), ([["A", "r"]], ["A"]), ([["A", "r", ""]], ["A"]),
                           ([["X", "r", "Y"], ["Z", "r", "W"]], ["P", "Q"]),               # 两跳都配不上
                           ([["Moon", "r", "Y"]], ["Moon (film)", "Moon (song)"])):        # 去括号后同名，不猜
            self.assertIsNone(cr.hops_2wiki(ev, titles), (ev, titles))
        self.assertFalse(cr.eligible(None))

    @staticmethod
    def step(q, a, t):
        return {"question": q, "answer": a, "support_paragraph": {"title": t}}

    def test_hops_musique(self):
        h = cr.hops_musique([self.step("Moon Song >> director", "Dee Wu", "Moon Song"),
                             self.step("Where was #1 born?", "Rome", "Dee Wu"),
                             self.step("#2 >> country of #1", "Italy", "Rome")])
        self.assertEqual([x["bridge"] for x in h], [False, True, True])
        self.assertEqual((h[0]["values"], h[1]["values"], h[2]["values"]), (["Moon Song"], ["Dee Wu"], ["Rome", "Dee Wu"]))
        self.assertEqual((h[1]["query"], h[2]["query"]), ("Where was Dee Wu born?", "Rome country of Dee Wu"))
        self.assertIsNone(cr.hops_musique([self.step("#1 x", "a", "T")]))        # 引用自己
        self.assertIsNone(cr.hops_musique([self.step("a", "a", "T"), self.step("#5 x", "a", "T")]))
        self.assertIsNone(cr.hops_musique([{"question": "a", "answer": "b"}]))
        self.assertIsNone(cr.hops_musique(None))

    def test_run_hop(self):
        hits = [Passage(str(i), c1.contents_of(t, "x")) for i, t in enumerate(["P", "Gold", "Q", "Gold2"])]
        hop = lambda v, g: {"values": [v], "query": "", "gold": g, "gold_entity": g, "bridge": True}       # noqa: E731
        r = cr.run_hop(hop("Gold", "gold"), {"gold"}, [])
        self.assertTrue(r["reach"] and r["title_found"] and r["value_is_title"])
        r = cr.run_hop(hop("Gold name", "gold"), {"gold"}, hits)                  # 标题查不到，用 BM25
        self.assertEqual((r["title_found"], r["reach"], r["value_is_title"]), (False, True, False))
        r = cr.run_hop(hop("P", "gold"), {"gold", "p"}, hits)                     # 查到了别的页：主口径不再用 BM25
        self.assertEqual((r["title_found"], r["reach"], r["reach_fill"], r["reach_bm25"]), (True, False, True, True))
        self.assertFalse(cr.run_hop(hop("Z", "gold2"), {"gold2"}, hits)["reach"])   # 只看前 3 段

    def test_summary_and_verdict(self):
        mk = lambda b, r: {"bridge": b, "title_found": r, "reach": r, "reach_fill": r, "reach_bm25": r,            # noqa: E731
                           "value_is_title": r, "value_is_entity": True, "gold_in_corpus": True}
        rows = [cr.question_row("a", "2hop", [mk(False, False), mk(True, True)]),
                cr.question_row("b", "3hop", [mk(True, True), mk(True, False)])]
        self.assertEqual([(r["chain"], r["chain_all_hops"]) for r in rows], [(True, False), (False, False)])
        s = cr.summarize(rows)
        self.assertEqual((s["n_chain"], s["n_bridge_hops"], s["n_hop_reach"], s["rates"]["chain"]), (1, 3, 2, 0.5))
        self.assertEqual(cr.by_type(rows)["3hop"], {"n_questions": 1, "n_chain": 0})
        self.assertEqual([cr.verdict(x) for x in (0.6, 1200 / 2000, 1199 / 2000)], ["pass", "pass", "stop"])


# ================================================================ T0-②
class TestRecur(unittest.TestCase):
    def test_facts(self):
        f = rc.facts_2wiki([["Moon Song", "director", "Dee Wu"]], ["Moon Song (film)"])
        self.assertEqual(f.pages, {"moon song film"})
        self.assertEqual(f.ents, {"moon song film", "moon song", "dee wu"})
        self.assertEqual(f.facts, rc.facts_2wiki([["moon song", "Director", "The Dee Wu"]], []).facts)
        step = TestChainReach.step
        m = rc.facts_musique([step("X >> maker", "Dee Wu", "X"), step("where is #1", "Rome", "Dee Wu")])
        self.assertIn("where is dee wu\trome", m.facts)
        self.assertEqual(m.ents, {"x", "dee wu", "rome"})
        self.assertEqual(rc.facts_hotpot(["Rome"]).facts, frozenset())
        self.assertIsNone(rc.facts_2wiki(None, []))
        self.assertIsNone(rc.facts_musique([]))

    def test_stream(self):
        others, probe = [f"o{i}" for i in range(50)], [f"p{i}" for i in range(10)]
        a, b = (rc.stream(HOTPOT, others, probe, 0, n) for n in (20, 40))
        self.assertEqual((len(a), len(b)), (20, 40))
        self.assertEqual(set(a[-10:]), set(probe))                   # probe 在末尾
        self.assertEqual(a[:10], b[:10])                             # 短题流是长题流的开头
        self.assertNotEqual(a, rc.stream(HOTPOT, others, probe, 1, 20))
        self.assertEqual(a, rc.stream(HOTPOT, others[::-1], probe[::-1], 0, 20))
        self.assertEqual([len(rc.stream(HOTPOT, others, probe, 0, n)) for n in (None, 3000, 10, 5)], [60, 60, 10, 10])

    def test_run_stream(self):
        f = lambda facts, pages: rc.Facts(frozenset(facts), frozenset(pages), frozenset(pages))           # noqa: E731
        facts = {"a": f(["1"], ["x"]), "b": f(["2"], ["y"]), "c": f(["1"], ["z"]), "d": f(["3"], ["y"]), "e": f([], ["w"])}
        row = lambda key, missing, outside: {"key": key, "missing": missing, "outside_pool": outside}     # noqa: E731
        wrong = {"d": [row("hit", {"q": {"q"}, "zz": {"zz", "z"}}, ["q"])],      # zz 的实体 z 在前面的 c 里
                 "e": [row("miss", {"w": {"w"}}, ["w"])],                        # 自己的事实不算“前面”
                 "b": [row("page", {"x": {"x"}}, ["x"])]}
        r = rc.run_stream(["a", "b", "c", "d", "e"], facts, wrong)
        self.assertEqual((r["n_second_half"], r["n_recur"], r["n_recur_fact"], r["n_recur_page"]), (3, 2, 1, 1))
        self.assertEqual((r["n_hit"], r["n_hit_same_page"], r["n_hit_outside_pool"]), (2, 1, 1))
        self.assertEqual(r["hit_keys"], ["page", "hit"])

    def test_wrong_rows(self):
        def st(cat):
            return {"d0": {"category": cat}, "gold": [("a film", "a"), ("b", "b")], "missing_p0": ["a film", "b"],
                    "missing_pool": ["b"]}
        cats = (cv.CAT_L1_POOL, cv.CAT_L1_KEY, cv.CAT_L1_NOKEY, cv.CAT_L2, cv.CAT_CORRECT, cv.CAT_ROUTED)
        w = rc.wrong_rows({c: st(c) for c in cats}, "k")
        self.assertEqual(set(w), set(cats[:3]))
        self.assertEqual(w[cv.CAT_L1_POOL], {"key": "k/L1_pool", "missing": {"a film": {"a film", "a"}, "b": {"b"}},
                                             "outside_pool": ["b"]})

    def test_verdict_boundaries(self):
        self.assertEqual([rc.verdict(100.0 * k / 1800) for k in (180, 179, 54, 53)], ["pass", "gray", "gray", "stop"])


# ================================================================ 端到端
SECRET = "Ivo Kern designed Blue Hall in 1920."
PAGES = [("Moon Song", "Moon Song is a 1949 film directed by Dee Wu."), ("Dee Wu", "Dee Wu was a director born in Rome."),
         ("Blue Hall", "Blue Hall is a building in Paris."), ("Ivo Kern", SECRET), ("Sun Song", "Sun Song is a 1950 film."),
         ("Kay Lo", "Kay Lo was a producer."), ("Rome", "Rome is a city."), ("Paris", "Paris is a city in France."),
         ("Ann", "Ann was born in Oslo."), ("Ann (singer)", "She sang."), ("Filler Page", "Nothing of note.")]
BODY = dict(PAGES)
# probe300 的前 4 题：（问题, 答案, 金标标题, evidences, 池中标题（前 3 个是 P0）, 草稿）
REAL = [
    ("Who designed the hall in Paris?", "Ivo Kern", ["Blue Hall", "Ivo Kern"], [["Blue Hall", "architect", "Ivo Kern"]],
     ["Blue Hall", "Rome", "Paris"], "The hall is Blue Hall in Paris. So the answer is Bob."),                     # 仅反向
    ("Who directed the 1949 film Moon Song?", "Dee Wu", ["Moon Song", "Dee Wu"], [["Moon Song", "director", "Dee Wu"]],
     ["Moon Song", "Rome", "Paris"], "Moon Song is a film of 1949. So the answer is Bob."),                      # 仅正向
    ("Where is Blue Hall?", "Paris", ["Blue Hall", "Rome"], [["Blue Hall", "place", "Paris"]],
     ["Blue Hall", "Rome", "Paris"], "Blue Hall is in Paris. So the answer is Paris."),                          # 草稿答对
    ("Who produced the 1950 film?", "Kay Lo", ["Sun Song", "Kay Lo"], [["Sun Song", "producer", "Kay Lo"]],
     ["Sun Song", "Rome", "Paris", "Kay Lo"], "Sun Song is a film of 1950. So the answer is Bob.")]              # 池中已全
FILLER = ("yes", ["Filler Page"], [["Filler Page", "is", "old"]])
N_DEV = {WIKI2: 2300, HOTPOT: 2300, MUSIQUE: 2417}


def flash_row(ds, qid, question, answer, titles, steps=None):
    if ds == MUSIQUE:
        steps = steps or [(f"sub {t}", "a", t) for t in titles]
        md = {"answerable": True, "question_decomposition": [
            {"id": k, "question": q, "answer": a, "support_paragraph": {"idx": k, "title": t, "paragraph_text": BODY[t],
                                                                        "is_supporting": True}}
            for k, (q, a, t) in enumerate(steps)]}
    else:
        md = {"supporting_facts": {"title": titles, "sent_id": [0] * len(titles)}}
    return {"id": qid, "question": question, "golden_answers": [answer], "metadata": md}


def official_row(qid, question, titles, evidences, qtype="compositional"):
    return {"_id": f"x{qid}", "type": qtype, "question": question, "supporting_facts": [[t, 0] for t in titles],
            "evidences": evidences, "context": []}


TRAIN_2WIKI = [
    official_row("t1", "Train one?", ["Moon Song", "Dee Wu"], [["Moon Song", "director", "Dee Wu"], ["Dee Wu", "born in", "Rome"]]),
    official_row("t2", "Train two?", ["Blue Hall", "Ivo Kern"], [["Blue Hall", "architect", "I. Kern"], ["I. Kern", "born in", "x"]]),
    official_row("t3", "Train three?", ["Sun Song", "Ann (singer)"], [["Sun Song", "singer", "Ann"], ["Ann", "died in", "x"]]),
    official_row("t4", "Train four?", ["Rome", "Paris"], [["Rome", "size", "1"], ["Paris", "size", "2"]], "comparison"),
    official_row("t6", "Train six?", ["Rome", "Paris"], [["Moon Song", "a", "Ann"], ["Ann", "b", "x"]]),        # 配不上
    official_row("t5", "Banned question?", ["Moon Song", "Dee Wu"], [["Moon Song", "director", "Dee Wu"], ["Dee Wu", "born in", "Rome"]])]
MOON = [("Moon Song >> director", "Dee Wu", "Moon Song"), ("Where was #1 born?", "Rome", "Dee Wu")]
TRAIN_MUSIQUE = [flash_row(MUSIQUE, "m1", "M one?", "Rome", None, MOON), flash_row(MUSIQUE, "m2", "M two?", "Rome", None, MOON),
                 flash_row(MUSIQUE, "m3", "M three?", "x", None, [("hall in Paris", "Blue Hall", "Paris"),
                                                                  ("who designed #1", "Ivo Kern", "Ivo Kern")]),
                 flash_row(MUSIQUE, "banned", "M four?", "Rome", None, MOON)]


class FakeRetriever:
    """按查询与正文共有的词数排序。mode：ok；text 改动返回的正文；down 接口不通。"""
    mode = "ok"

    def __init__(self, url):
        self.ds = url.rsplit("/", 1)[1]

    def search(self, query, k):
        if self.mode == "down":
            raise RuntimeError("检索失败：connection refused")
        q = set(mt.tokens(query.lower()))
        docs = [Passage(c1.pid_of(self.ds, i), c1.contents_of(t, x) + ("!" if self.mode == "text" else ""))
                for i, (t, x) in enumerate(PAGES)]
        return sorted(docs, key=lambda d: -len(q & set(mt.tokens(d.text.lower()))))[:k]


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.template, cls.confirm = os.path.join(tmp.name, "t"), {}
        for ds in cb.DATASETS:
            cls.make(ds)

    @classmethod
    def make(cls, ds):
        data, c1dir, runs = (os.path.join(cls.template, x) for x in ("data", "c1", "runs"))
        ids, qids = [f"{ds[:2]}{i}" for i in range(N_DEV[ds])], os.path.join(data, "qids")
        if ds == MUSIQUE:
            for n in (50, 150):
                write_json(os.path.join(qids, f"musique_eval{n}.json"), bka.spread_sample(ids, n))
        probe = bka.expected_probe_list(ds, ids, qids)
        write_json(os.path.join(qids, f"{ds}_probe300.json"), probe)
        spec = {q: (f"Is filler {q} old?",) + FILLER for q in ids}
        spec.update(zip(probe, (r[:4] for r in REAL)))
        by_id = {q: flash_row(ds, q, s[0], s[1], s[2]) for q, s in spec.items()}
        ns = SimpleNamespace(ids_dir=qids, answers_field="golden_answers")
        confirm = tp.confirm_list(ns, ds, ids, by_id)[0]
        cls.confirm[ds] = hashlib.sha256(kd.list_bytes(confirm)).hexdigest()
        if ds == WIKI2:         # 一道可用的其他 dev 题提到 Ivo Kern；确认集里也放一道提到 Dee Wu 的，它不得产生命中
            other = next(q for q in ids if q not in set(confirm) | set(probe))
            for q, name in ((other, "Ivo Kern"), (confirm[0], "Dee Wu")):
                spec[q] = (f"Is {q} by them?", "yes", ["Filler Page"], [["Filler Page", "author", name]])
                by_id[q] = flash_row(ds, q, *spec[q][:3])
        write_jsonl(os.path.join(data, ds, "questions.jsonl"), [by_id[q] for q in ids])
        train = {WIKI2: [flash_row(ds, "banned", "Banned question?", "x", ["Moon Song"])],
                 HOTPOT: [flash_row(ds, "h1", "H?", "x", ["Moon Song"])], MUSIQUE: TRAIN_MUSIQUE}[ds]
        write_jsonl(os.path.join(data, ds, "train.jsonl"), train)
        for name, q in zip(cb.TRAIN_LISTS, ("banned", "none1", "none2")):
            write_json(os.path.join(qids, f"{ds}_{name}.json"), [q])
        # C1 库、建库记录与 2Wiki 官方包
        corpus, src = os.path.join(c1dir, "corpus"), {}
        write_corpus(c1.corpus_path(corpus, ds), ds, PAGES)
        if ds == WIKI2:
            write_json(os.path.join(c1dir, "src", ds, "train.json"), TRAIN_2WIKI)
            write_json(os.path.join(c1dir, "src", ds, "dev.json"), [official_row(q, s[0], s[2], s[3]) for q, s in spec.items()])
            src = {s: {"sha256": kd.sha256_file(os.path.join(c1dir, "src", ds, f"{s}.json"))} for s in c1.SPLITS}
        write_json(c1.record_path(corpus, ds), {
            "dataset": ds, "status": "ok", "format_version": c1.FORMAT_VERSION, "checks": {"rows_ok": True}, "sources": src,
            "corpus": {"file": c1.CORPUS_FILE, "lines": len(PAGES), "sha256": kd.sha256_file(c1.corpus_path(corpus, ds))}})
        # 0a 与 D0（两个骨干相同）
        row = {t: i for i, (t, _) in enumerate(PAGES)}
        recs = [{"qid": q, "routed": True} for q in probe[len(REAL):]]
        for q, r in zip(probe, REAL):
            pid = [c1.pid_of(ds, row[t]) for t in r[4]]
            recs.append({"qid": q, "routed": False, "draft": r[5], "draft_query": r[5], "p0_ids": pid[:3], "pool_ids": pid,
                         "pool_texts": [c1.contents_of(t, BODY[t]) for t in r[4]]})
        pages = {cv.title_norm(t) for t in BODY}
        d0 = [cv.analyze_d0(r, spec[r["qid"]][0], [spec[r["qid"]][1]], spec[r["qid"]][2], ds, pages) for r in recs]
        for bb in BBS:
            write_jsonl(os.path.join(runs, "bka", f"0a.{ds}.{bb}.jsonl"), recs)
            write_jsonl(os.path.join(runs, "n2", f"d0.{ds}.{bb}.numeric.jsonl"), d0)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.join(tmp.name, "w")
        shutil.copytree(self.template, self.root)
        self.out = os.path.join(self.root, "out")
        FakeRetriever.mode = "ok"
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, {"STEPRAG_DATA_DIR": self.path("data"), "STEPRAG_C1_DIR": self.path("c1")}))
        stack.enter_context(mock.patch.object(cb, "CONFIRM_SHA256", self.confirm))
        stack.enter_context(mock.patch.object(cr, "N_PER_DATASET", 3))
        stack.enter_context(mock.patch.object(cb, "HttpBM25Retriever", FakeRetriever))

    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def cli(self, stage, *extra):
        url = "http://localhost:1"
        argv = [stage, "--in-dir", self.path("runs", "bka"), "--d0-dir", self.path("runs", "n2"),
                "--bm25", f"{WIKI2}={url}/{WIKI2}", "--bm25", f"{MUSIQUE}={url}/{MUSIQUE}"]
        argv += ["--out-dir", self.out, "--workers", "1"] if stage == "run" else []
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            code = cb.main(argv + list(extra))
        self.assertNotIn(self.root, out.getvalue() + err.getvalue())          # 要回传的输出里没有绝对路径
        self.assertTrue(out.getvalue().isascii())
        return code, json.loads(out.getvalue()), err.getvalue()

    def summary(self):
        return read_json(os.path.join(self.out, cb.SUMMARY))

    def test_check(self):
        code, s, err = self.cli("check")
        self.assertEqual((code, s["failed"]), (0, []), err)
        item = next(x for x in s["items"] if x["item"] == "2wiki_official_fields/train")
        self.assertIn("evidences", item["detail"]["keys"])
        self.assertFalse(os.path.exists(self.out))

    def test_full_run(self):
        code, brief, err = self.cli("run", "--workers", "2")
        self.assertEqual(code, 0, err)
        s = self.summary()
        self.assertTrue(s["full_run"] and all(s["implementation_checks"].values()))
        self.assertEqual((s["gold_annotations"], s["auto_proceed_to_gpu"]), ("diagnosis_and_upper_bound_only", False))
        self.assertEqual(brief["verdicts"], {"jia": "drop", "t01p": "pass", "t02": "stop"})
        # 甲：每格一个仅反向、一个仅正向；6 格
        j = s["rejudge_counts"]["jia"]
        self.assertEqual((j["n_total"], j["n_group"], j["deploy"]["n_main"], j["ideal"]["n_main"]), (1800, 12, 6, 6))
        g = {v: s["jia"]["merged"]["group"][v]["page_types"] for v in jia.VARIANTS}
        self.assertEqual(g["ideal"], {"rev": 6, "fwd": 6, "both": 0, "none": 0})
        self.assertEqual(g["deploy"], {"rev": 6, "fwd": 0, "both": 6, "none": 0})     # 缺页还提到了部署种子里的干扰页 Rome
        self.assertEqual(g["deploy_gold_seeds"], g["ideal"])
        # T0-①′：2Wiki 的 t3 与 MuSiQue 的 m3 先查到了同名或别的页；三份 train 清单里的题与 comparison 题不进样本
        t = s["t01p"]
        self.assertEqual((t["merged"]["n_questions"], t["merged"]["n_chain"]), (6, 4))
        self.assertEqual([t["by_dataset"][ds]["n_chain"] for ds in cr.DATASETS], [2, 2])
        self.assertEqual(t["train"][WIKI2]["n_candidates"], 3)
        self.assertEqual(t["train"][WIKI2]["types"]["comparison"], {"no_bridge": 1})
        # T0-②：只有 2Wiki 的可用 dev 题里出现过 Ivo Kern（两个骨干各一次）；确认集里的 Dee Wu 没有产生命中
        n = s["rejudge_counts"]["t02"]
        self.assertEqual((n["n_total"], n["n_wrong_rows"]), (1800, 18))
        self.assertEqual({k: n["n_hit_by_length_and_seed"][k] for k in ("300", "3000", "all")},
                         {"300": [0, 0, 0], "3000": [2, 2, 2], "all": [2, 2, 2]})
        self.assertEqual(n["n_hit_outside_pool_by_length_and_seed"]["all"], [2, 2, 2])
        self.assertAlmostEqual(s["t02"]["U_pp"], 100 * 2 / 1800)
        self.assertEqual({ds: x["n_other_available"] for ds, x in s["dev"].items()}, {WIKI2: 1000, HOTPOT: 1000, MUSIQUE: 1115})
        self.assertEqual(s["t02"]["train_to_dev_only_report"][HOTPOT]["probe300"]["n_page"], 1)
        # 回传的文件：没有正文、标题与路径
        names = sorted(os.listdir(self.out))
        self.assertEqual(len(names), 2 + 6 + 2 + 1)
        for name in names:
            with open(os.path.join(self.out, name), encoding="utf-8") as f:
                text = f.read()
            for word in ("Ivo Kern", "ivo kern", "Blue Hall", "designed", self.root):
                self.assertNotIn(word, text, name)
        with open(os.path.join(self.out, cb.REPORT), encoding="utf-8") as f:
            report = f.read()
        self.assertIn("只用于诊断与上界", report)
        self.assertIn("有 1 题因三元组与支撑标题配不上", report)
        self.assertNotIn("实验二预期偏弱", report)
        code, s, _ = self.cli("run")                                           # 不覆盖
        self.assertEqual((code, s["status"]), (2, "error"))

    def test_first_is_not_a_verdict(self):
        code, brief, err = self.cli("run", "--first", "2")
        self.assertEqual(code, 0, err)
        self.assertFalse(brief["full_run"])
        self.assertEqual(set(brief["verdicts"].values()), {"not_evaluated"})
        self.assertEqual(brief["rejudge_counts"]["jia"]["n_total"], 12)

    def test_weak_note(self):
        with mock.patch.object(jia, "PASS_PP", 0.3), mock.patch.object(jia, "DROP_PP", 0.1):
            self.assertEqual(self.cli("run")[1]["verdicts"]["jia"], "pass")
        with open(os.path.join(self.out, cb.REPORT), encoding="utf-8") as f:
            self.assertIn("实验二预期偏弱", f.read())

    def assert_stops(self, code_want, item=None):
        code, s, err = self.cli("run")
        self.assertEqual(code, code_want, err)
        if item:
            self.assertIn(item, s["error"])
        self.assertFalse(os.path.exists(self.out))

    def test_missing_evidences(self):
        path = self.path("c1", "src", WIKI2, "train.json")
        write_json(path, [{k: v for k, v in r.items() if k != "evidences"} for r in read_json(path)])
        code, s, _ = self.cli("check")
        self.assertEqual(code, 2)
        self.assertEqual(s["failed"], ["2wiki_official_fields/train", "2wiki_official_same_as_c1_source/train"])
        self.assert_stops(2, "2wiki_official_fields/train")

    def test_missing_files(self):
        os.remove(self.path("runs", "n2", f"d0.{HOTPOT}.{BBS[0]}.numeric.jsonl"))
        os.remove(self.path("data", "qids", "musique_eval50.json"))
        code, s, _ = self.cli("check")
        self.assertEqual((code, sorted(s["failed"])), (2, sorted([f"d0_numeric/{HOTPOT}/{BBS[0]}", "qids/musique_eval50"])))

    def test_confirm_list_must_match(self):
        with mock.patch.object(cb, "CONFIRM_SHA256", {**self.confirm, MUSIQUE: "0" * 64}):
            self.assert_stops(2, "确认集")

    def test_implementation_checks(self):
        path = self.path("runs", "n2", f"d0.{MUSIQUE}.{BBS[1]}.numeric.jsonl")
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(x) for x in f]
        rows[-1]["category"] = "L2"
        write_jsonl(path, rows)
        FakeRetriever.mode = "text"                                                    # 接口返回的正文与库里不同
        code, brief, err = self.cli("run")
        self.assertEqual(code, 3, err)
        self.assertEqual(sorted(k for k, v in brief["implementation_checks"].items() if not v),
                         ["bm25_hits_in_corpus_ok", "d0_rows_match_ok"])
        self.assertEqual(set(brief["verdicts"].values()), {"implementation_check_failed"})
        self.assertGreater(brief["rejudge_counts"]["jia"]["n_total"], 0)

    def test_index_down(self):
        FakeRetriever.mode = "down"
        code, s, _ = self.cli("check")
        self.assertEqual((code, s["failed"]), (2, [f"bm25/{ds}" for ds in cr.DATASETS]))

    def test_bm25_argument(self):
        for pairs in ([], [f"{WIKI2}=u"], ["hotpotqa=u"], [WIKI2]):
            with self.assertRaises(cb.InputError):
                cb.bm25_urls(pairs)

    def test_no_paths(self):
        self.assertEqual(cb.no_paths(f"读不到 {self.path('data', 'x.json')}：/opt/some/dir/y.json"),
                         "读不到 $STEPRAG_DATA_DIR/x.json：y.json")


class TestFrozenNumbers(unittest.TestCase):
    """门槛与口径写死：改动这些数要先改指南第 16 节并登记。"""

    def test_values(self):
        self.assertEqual((jia.PASS_PP, jia.DROP_PP, jia.WEAK_PP, jia.SEEDS_DEPLOY, jia.INLINK_CAP), (5.0, 2.0, 10.0, 4, 25))
        self.assertEqual((cr.REACH_MIN, cr.TOP_K, cr.N_PER_DATASET, cr.DATASETS), (0.60, 3, 1000, (WIKI2, MUSIQUE)))
        self.assertEqual((rc.PASS_PP, rc.DROP_PP, rc.SEEDS, rc.LENGTHS, rc.VERDICT_LENGTH),
                         (10.0, 3.0, (0, 1, 2), (300, 1000, 3000, None), 3000))
        self.assertEqual({len(v) for v in cb.CONFIRM_SHA256.values()}, {64})


if __name__ == "__main__":
    unittest.main()
