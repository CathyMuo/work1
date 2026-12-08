# -*- coding: utf-8 -*-
"""S5：择证公式、平局规则、max a_i ≤ 0 时由 b_0 落笔。"""
import math
import unittest

from steprag.stepread import select_branch, support


class TestSupport(unittest.TestCase):
    def test_formula(self):
        own = [math.log(0.9), math.log(0.8), math.log(0.5)]
        base = [math.log(0.1), math.log(0.4), math.log(0.5)]
        want = (math.log(0.9) - math.log(0.1)) + (math.log(0.8) - math.log(0.4)) + 0.0
        self.assertAlmostEqual(support(own, base), want, places=12)

    def test_identical_trial_gives_zero(self):
        lp = [math.log(0.3), math.log(0.7)]
        self.assertEqual(support(lp, lp), 0.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            support([0.0, 0.0], [0.0])


class TestSelect(unittest.TestCase):
    def test_argmax(self):
        self.assertEqual(select_branch([0.5, 2.0, 1.0]), 2)

    def test_tie_takes_earlier_rank(self):
        self.assertEqual(select_branch([1.0, 3.0, 3.0, 2.0]), 2)
        self.assertEqual(select_branch([3.0, 3.0]), 1)

    def test_nonpositive_max_falls_back_to_closed_book(self):
        self.assertEqual(select_branch([-0.1, -2.0]), 0)
        self.assertEqual(select_branch([0.0, -1.0]), 0)      # 恰好等于 0 也由 b_0 落笔
        self.assertEqual(select_branch([0.0, 0.0]), 0)

    def test_small_positive_wins(self):
        self.assertEqual(select_branch([-5.0, 1e-9]), 2)

    def test_empty_pool(self):
        self.assertEqual(select_branch([]), 0)


if __name__ == "__main__":
    unittest.main()
