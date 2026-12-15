# -*- coding: utf-8 -*-
"""k1probe/chains.py（指南第 11.3 节的链规则）：标题与实体、页面、锚点、连边、链枚举、先验、选链、覆盖检验、
K2 的精确可连接、枚举上限。"""
import importlib.util
import math
import os
import unittest
from unittest import mock

from k1probe import chains as ch

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("bka_probe_for_chains", os.path.join(_HERE, "..", "scripts", "bka_probe.py"))
bka = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bka)

FILM = '"Moon Song (film)"\nMoon Song is a 1949 film directed by Dee Wu. It was a hit.'
DIRECTOR = '"Dee Wu"\nDee Wu was a director. Wu died in Rome on 19 June 2013.'
SONG = '"Moon Song (song)"\nMoon Song is a song recorded by Cat Hill.'
ROME = '"Rome"\nRome is a city.'
SINGER = '"Cat Hill"\nCat Hill is a singer.'


class TestTitleEntity(unittest.TestCase):
    def test_same_as_bka_probe(self):
        cases = ['"Moon Song (film)"\nbody', 'Plain Title\nbody', '"unpaired\nbody', ' \t\nbody', '""\nx', '"A"\nx',
                 '"Ann (singer) (band)"\nx', 'one line only']
        for t in cases:
            self.assertEqual(ch.title_of(t), bka.parse_title(t), t)
            ti = ch.title_of(t)
            if ti is not None:
                self.assertEqual(ch.entity_of(ti), bka.subject_entity(ti), t)
            self.assertEqual(ch.body_of(t), bka.body_of(t))

    def test_occurs_whole_word_case_sensitive(self):
        self.assertTrue(ch.occurs("Dee Wu", "directed by Dee Wu."))
        self.assertFalse(ch.occurs("Dee Wu", "directed by dee wu."))
        self.assertFalse(ch.occurs("Wu", "Wuhan"))
        self.assertTrue(ch.contains_norm("dee wu was a director", "dee wu"))
        self.assertFalse(ch.contains_norm("deewu", "dee"))


class TestPages(unittest.TestCase):
    def test_grouping_rank_and_linkable(self):
        texts = [DIRECTOR, FILM, '"Dee Wu"\nMore about Dee Wu.', '"1990"\nA year.', '"The"\nx', '\nno title', '"Ab"\ny']
        pages, of = ch.build_pages(texts, [3, 1, 2, 4, 5, 6, 7])
        self.assertEqual([p.title for p in pages], ["Moon Song (film)", "Dee Wu", "1990", "The", "Ab"])
        dee = pages[1]
        self.assertEqual(dee.passages, (0, 2))
        self.assertEqual(dee.rank, 2)
        self.assertEqual(of, [1, 0, 1, 2, 3, None, 4])
        self.assertTrue(pages[0].linkable)
        self.assertFalse(pages[2].linkable)          # 不含字母
        self.assertFalse(pages[3].linkable)          # 规范化后为空
        self.assertTrue(pages[4].linkable)           # "ab"：两个字符，可连

    def test_rank_length_mismatch(self):
        with self.assertRaises(ValueError):
            ch.build_pages([FILM], [1, 2])


class TestAnchors(unittest.TestCase):
    def anchors(self, q, texts):
        pages, _ = ch.build_pages(texts, list(range(1, len(texts) + 1)))
        return ch.find_anchors(q, pages), pages

    def test_capital_required_and_first_word_excluded(self):
        a, _ = self.anchors("Who directed Moon Song?", [FILM])
        self.assertEqual([x.norm for x in a], ["moon song"])
        a, _ = self.anchors("who directed moon song?", [FILM])
        self.assertEqual(a, [])
        a, _ = self.anchors("Rome is old, is it not?", [ROME])          # 只有首词大写
        self.assertEqual(a, [])

    def test_longest_match_suppresses_inner(self):
        texts = ['"New York"\nA state.', '"New York City"\nA city.']
        a, _ = self.anchors("Where is New York City located?", texts)
        self.assertEqual([x.norm for x in a], ["new york city"])
        a, _ = self.anchors("Is New York City in New York state?", texts)
        self.assertEqual(sorted(x.norm for x in a), ["new york", "new york city"])

    def test_start_pages_include_body_mentions(self):
        a, pages = self.anchors("Who directed Moon Song?", [FILM, SONG, '"Review"\nA review of Moon Song here.'])
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0].titled, (0, 1))
        self.assertEqual(a[0].start, (0, 1, 2))


class TestEdges(unittest.TestCase):
    def test_partial_precision_and_full_title(self):
        texts = ['"Film X"\nStarring John Smith.', '"John Smith (actor)"\nAn actor.', '"John Smith (politician)"\nA man.',
                 '"Film Y"\nStarring John Smith (actor) again.']
        pages, _ = ch.build_pages(texts, [1, 2, 3, 4])
        adj = ch.build_edges(pages)
        self.assertEqual(adj[0], [(1, 0.5), (2, 0.5)])
        self.assertEqual(adj[3], [(1, 1.0), (2, 0.5)])

    def test_no_edge_between_same_entity_pages(self):
        pages, _ = ch.build_pages([FILM, SONG], [1, 2])
        adj = ch.build_edges(pages)
        self.assertEqual(adj[0], [])
        self.assertEqual(adj[1], [])


class TestChains(unittest.TestCase):
    def test_paths_union_prior_and_selection(self):
        q = "Who directed Moon Song and who sang it with Cat Hill?"
        texts = [FILM, DIRECTOR, SONG, ROME, SINGER]
        cs = ch.build_chains(q, texts, [1, 2, 3, 4, 5], "2wikimultihopqa")
        self.assertEqual(sorted(a.norm for a in cs.anchors), ["cat hill", "moon song"])
        sets = {frozenset(c.pages): c for c in cs.candidates}
        self.assertIn(frozenset({0, 1}), sets)            # 电影 → 导演
        self.assertIn(frozenset({2, 4}), sets)            # 歌 → 歌手（同时是两个锚点的并联）
        c = sets[frozenset({0, 1})]
        self.assertAlmostEqual(c.prior, math.sqrt(1 / 61 * 1 / 62))
        self.assertEqual(c.kind, "path")
        self.assertEqual(len(sets), len(cs.candidates))   # 按页集合去重
        priors = [x.prior for x in cs.candidates]
        self.assertEqual(priors, sorted(priors, reverse=True))
        self.assertTrue(any(x.kind == "union" for x in cs.candidates))
        cs1 = ch.build_chains(q, texts, [1, 2, 3, 4, 5], "2wikimultihopqa", m=1)
        self.assertEqual(len(cs1.selected), 1)
        self.assertEqual(cs1.selected[0], cs.candidates[0])

    def test_hop_limit_by_dataset(self):
        a = '"Alpha One"\nAlpha One links to Beta Two.'
        b = '"Beta Two"\nBeta Two links to Gamma Three.'
        c = '"Gamma Three"\nGamma Three links to Delta Four.'
        d = '"Delta Four"\nThe end.'
        q = "What does Alpha One lead to?"
        two = ch.build_chains(q, [a, b, c, d], [1, 2, 3, 4], "hotpotqa")
        self.assertEqual(max(len(x.pages) for x in two.candidates), 2)
        four = ch.build_chains(q, [a, b, c, d], [1, 2, 3, 4], "musique")
        self.assertEqual([x.pages for x in four.candidates], [(0, 1, 2, 3)])
        self.assertEqual(four.passages_of(four.candidates[0]), [0, 1, 2, 3])

    def test_no_anchor_no_chain(self):
        cs = ch.build_chains("what is this?", [FILM, DIRECTOR], [1, 2], "2wikimultihopqa")
        self.assertEqual(cs.candidates, [])
        self.assertEqual(cs.selected, [])

    def test_unknown_dataset(self):
        with self.assertRaises(ValueError):
            ch.build_chains("Who?", [FILM], [1], "nq")


class TestCover(unittest.TestCase):
    def setUp(self):
        self.q = "Who directed Moon Song?"
        self.texts = [FILM, SONG, DIRECTOR, ROME]
        self.cs = ch.build_chains(self.q, self.texts, [1, 2, 3, 4], "2wikimultihopqa")

    def test_cover_and_selected(self):
        bits = [1 if p.title == "Moon Song (film)" else 2 if p.title == "Dee Wu" else 0 for p in self.cs.pages]
        self.assertTrue(ch.cover_exists(self.cs, bits, 3))
        self.assertTrue(ch.selected_cover(self.cs, bits, 3))
        rome = [4 if p.title == "Rome" else 0 for p in self.cs.pages]
        self.assertFalse(ch.cover_exists(self.cs, rome, 4))      # Rome 不在 2 页之内（H = 2）
        cs1 = ch.build_chains(self.q, self.texts, [1, 2, 3, 4], "2wikimultihopqa", m=0)
        self.assertTrue(ch.cover_exists(cs1, bits, 3))           # 文法内存在，不受 M 限制
        self.assertFalse(ch.selected_cover(cs1, bits, 3))

    def test_exact_joinable(self):
        gold = [1 if p.title == "Moon Song (film)" else 2 if p.title == "Dee Wu" else 0 for p in self.cs.pages]
        self.assertTrue(ch.exact_joinable(self.cs, gold, 2))
        missing = [b & 1 for b in gold]
        self.assertFalse(ch.exact_joinable(self.cs, missing, 2))  # 金标页不全
        texts = ['"Film X"\nStarring John Smith.', '"John Smith (actor)"\nAn actor.', '"John Smith (singer)"\nA man.']
        cs = ch.build_chains("Who starred in Film X?", texts, [1, 2, 3], "2wikimultihopqa")
        g = [1 if p.title == "Film X" else 2 if p.title == "John Smith (actor)" else 0 for p in cs.pages]
        self.assertFalse(ch.exact_joinable(cs, g, 2))             # 只有部分精确的边
        self.assertTrue(ch.cover_exists(cs, g, 3))                # 但 K1 的链能覆盖

    def test_overflow(self):
        texts = [f'"Node {c}"\n' + " ".join(f"Node {d}" for d in "ABCDEFG" if d != c) for c in "ABCDEFG"]
        with mock.patch.object(ch, "MAX_PATHS", 50):
            with self.assertRaises(ch.ChainOverflow):
                ch.build_chains("Where does Node A go?", texts, list(range(1, 8)), "musique")


class TestConstants(unittest.TestCase):
    def test_registered_values(self):
        self.assertEqual((ch.PRIOR_C, ch.PARTIAL_LINK, ch.M_CHAINS, ch.UNION_SIDE_MAX, ch.UNION_SIDE_TOPK),
                         (60, 0.5, 12, 2, 4))
        self.assertEqual(ch.H_MAX, {"2wikimultihopqa": 2, "hotpotqa": 2, "musique": 4})


if __name__ == "__main__":
    unittest.main()
