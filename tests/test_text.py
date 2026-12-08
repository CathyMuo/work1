# -*- coding: utf-8 -*-
"""答案抽取三口径与计分、草稿查询、布尔题路由、实体答案题与覆盖、断句规则。"""
import unittest

from steprag.text import (END_EOS, END_MARKER, END_NEWLINE, END_PERIOD, SentenceCutter, answer_in_passages,
                          contains_answer, draft_body_sentences, draft_query, em_f1, ends_with_full_stop,
                          entity_answer, extract_answer, normalize_answer, routes_to_closed_book, score_all)


class TestExtraction(unittest.TestCase):
    def test_strict_cuts_at_question_and_keeps_rest(self):
        text = "Ann was born in Paris. So the answer is Paris.\nQuestion: Who is Bob?"
        self.assertEqual(extract_answer(text, "strict", "hotpotqa"), "Paris.\n")
        self.assertEqual(extract_answer(text, "strict_line", "hotpotqa"), "Paris")

    def test_continuation_on_new_line(self):
        text = "So the answer is Paris.\nThe Eiffel Tower is in Paris."
        self.assertEqual(extract_answer(text, "strict", "hotpotqa"), "Paris.\nThe Eiffel Tower is in Paris")
        self.assertEqual(extract_answer(text, "strict_line", "hotpotqa"), "Paris")
        self.assertEqual(extract_answer(text, "legacy", "hotpotqa"), "Paris.\nThe Eiffel Tower is in Paris")

    def test_continuation_on_same_line(self):
        text = "So the answer is Paris. Paris is the capital of France"
        self.assertEqual(extract_answer(text, "strict", "hotpotqa"), extract_answer(text, "strict_line", "hotpotqa"))

    def test_no_marker(self):
        text = "Ann was born in Paris."
        for conv in ("strict", "strict_line"):
            self.assertEqual(extract_answer(text, conv, "2wikimultihopqa"), "")
        self.assertEqual(extract_answer(text, "legacy", "2wikimultihopqa"), text)   # 2Wiki 无标记时返回原文
        self.assertEqual(extract_answer(text, "legacy", "hotpotqa"), "")

    def test_legacy_does_not_cut_at_question(self):
        text = "So the answer is Paris Question: x"
        self.assertEqual(extract_answer(text, "legacy", "hotpotqa"), "Paris Question: x")
        self.assertEqual(extract_answer(text, "strict", "hotpotqa"), "Paris ")

    def test_marker_offset_skips_one_char(self):
        self.assertEqual(extract_answer("So the answer is:Paris.", "strict", "hotpotqa"), "Paris")

    def test_suffix_stripping(self):
        self.assertEqual(extract_answer("So the answer is Paris.</s>", "strict", "hotpotqa"), "Paris")
        self.assertEqual(extract_answer("So the answer is 5\n", "legacy", "iirc"), "5")
        self.assertEqual(extract_answer("So the answer is 5.\n", "legacy", "hotpotqa"), "5.\n")

    def test_boolean_dataset(self):
        self.assertEqual(extract_answer("So the answer is yes.", "strict", "strategyqa"), "yes")
        self.assertEqual(extract_answer("So the answer is No.", "strict", "strategyqa"), "no")
        self.assertEqual(extract_answer("I think so.", "strict", "strategyqa"), "")

    def test_unknown_convention(self):
        with self.assertRaises(ValueError):
            extract_answer("So the answer is x", "loose", "hotpotqa")

    def test_score_all_three_conventions(self):
        text = "Ann was born in Paris. So the answer is Paris.\nThe city is big."
        sc = score_all(text, ["Paris"], "hotpotqa")
        self.assertEqual(set(sc), {"strict", "strict_line", "legacy"})
        self.assertEqual(sc["strict_line"]["f1"], 1.0)
        self.assertEqual(sc["strict_line"]["em"], 1)
        self.assertEqual(sc["strict_line"]["correct"], 1)
        self.assertLess(sc["strict"]["f1"], 1.0)
        self.assertEqual(sc["strict"]["contain"], 1)          # 包含式：金标作为完整词出现即算
        self.assertEqual(sc["strict"]["pred"], "Paris.\nThe city is big")


class TestScoring(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_answer("The  Eiffel-Tower!"), "eiffeltower")
        self.assertEqual(normalize_answer("A cat and an apple"), "cat and apple")

    def test_em_f1_aliases(self):
        self.assertEqual(em_f1("USA", ["United States", "USA"]), (1, 1.0))
        em, f1 = em_f1("the United States of America", ["United States"])
        self.assertEqual(em, 0)
        self.assertAlmostEqual(f1, 2 * (2 / 4) * 1.0 / (2 / 4 + 1.0))

    def test_yes_no_rules(self):
        self.assertEqual(em_f1("yes", ["no"]), (0, 0.0))
        self.assertEqual(em_f1("no", ["no"]), (1, 1.0))
        self.assertEqual(em_f1("yes it is", ["yes"]), (0, 0.0))
        self.assertEqual(em_f1("", []), (0, 0.0))

    def test_contains_word_boundary(self):
        self.assertEqual(contains_answer("He was born in Paris, France", ["Paris"]), 1)
        self.assertEqual(contains_answer("A Parisian cafe", ["Paris"]), 0)
        self.assertEqual(contains_answer("anything", [""]), 0)


class TestDraftQuery(unittest.TestCase):
    def test_body_before_marker(self):
        d = "Peter was born in 1950 in London. He directed the film. So the answer is London."
        self.assertEqual(draft_query(d), "Peter was born in 1950 in London. He directed the film.")

    def test_trailing_connective_removed(self):
        d = "Ann is the director of the film. Thus, the answer is Bob."
        self.assertEqual(draft_body_sentences(d), ["Ann is the director of the film."])

    def test_short_sentences_dropped_and_at_most_four(self):
        d = "Yes. It is. " + " ".join(f"Sentence number {i} is long enough." for i in range(6))
        out = draft_body_sentences(d)
        self.assertEqual(len(out), 4)
        self.assertTrue(out[0].startswith("Sentence number 0"))

    def test_empty_body(self):
        self.assertEqual(draft_query("So the answer is Paris."), "")
        self.assertEqual(draft_query(""), "")


class TestRoutingAndEntity(unittest.TestCase):
    def test_routing(self):
        self.assertTrue(routes_to_closed_book("Is Paris older than Rome?"))
        self.assertTrue(routes_to_closed_book("Name the director of the film."))
        self.assertFalse(routes_to_closed_book("Who directed the film?"))
        self.assertFalse(routes_to_closed_book("The director of the film was born in which city?"))

    def test_entity_answer(self):
        self.assertIsNone(entity_answer("yes", "Did it rain?"))
        self.assertIsNone(entity_answer("Paris", "Is Paris big?"))
        self.assertEqual(entity_answer("The Paris", "Where was Ann born?"), "paris")

    def test_answer_in_passages(self):
        self.assertTrue(answer_in_passages("paris", ["", "He lived in Paris, France."]))
        self.assertFalse(answer_in_passages("paris", ["He lived in Rome."]))


class TestSentenceCutter(unittest.TestCase):
    def feed_all(self, pieces, marker_in_prefix=False, tail=""):
        c = SentenceCutter(marker_in_prefix, tail)
        out = []
        for p in pieces:
            out.append(c.feed(p, p is None))
        return out

    def test_period_needs_whitespace_lookahead(self):
        res = self.feed_all([" Ann", " lived", ".", " Then"])
        self.assertEqual(res[2], (True, None))
        self.assertEqual(res[3], (False, END_PERIOD))

    def test_decimal_and_abbreviation(self):
        res = self.feed_all([" It", " is", " 3", ".", "5", " km", ".", " So"])
        self.assertEqual(res[4], (True, None))
        self.assertEqual(res[-1], (False, END_PERIOD))
        res = self.feed_all([" Dr", ".", " Smith", " came", ".", " So"])
        self.assertEqual(res[2], (True, None))
        self.assertEqual(res[-1], (False, END_PERIOD))
        self.assertFalse(ends_with_full_stop("John F."))
        self.assertTrue(ends_with_full_stop('He said "yes."'))

    def test_newline(self):
        self.assertEqual(self.feed_all([" Ann", ".\n"])[1], (True, END_NEWLINE))

    def test_marker(self):
        res = self.feed_all([" So", " the", " answer", " is", " Paris"])
        self.assertEqual(res[3], (True, END_MARKER))
        res = self.feed_all([" So", " the", " answer", " is"], marker_in_prefix=True)
        self.assertEqual(res[3], (True, None))
        self.assertEqual(self.feed_all([" is"], tail="so the answer")[0], (True, END_MARKER))

    def test_eos(self):
        self.assertEqual(self.feed_all([" Ann", None])[1], (True, END_EOS))
        self.assertEqual(self.feed_all([" Ann", ".", None])[2], (False, END_PERIOD))

    def test_only_full_stop_counts(self):
        res = self.feed_all([" Who", " is", " Ann", "?", " She"])
        self.assertEqual(res[-1], (True, None))

    def test_no_is_treated_as_abbreviation(self):
        # 冻结的缩写表里有 "no"（如 "No. 5"），所以 "the answer is no." 的句号不算句末，靠换行或 EOS 结束
        self.assertFalse(ends_with_full_stop("So the answer is no."))


if __name__ == "__main__":
    unittest.main()
