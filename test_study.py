import unittest
from study import *


class RiskTests(unittest.TestCase):
    def test_fractional_tail(self):
        self.assertAlmostEqual(tail_mean([1, 4, 7], 0.5), 6)

    def test_storage(self):
        u, s = optimise(scenarios(12, 11), 1)
        self.assertTrue(s.max() <= 8 + 1e-7 and abs(s[-1]) < 1e-7)
        self.assertTrue(abs(u).max() <= 3 + 1e-7)

    def test_in_sample_tradeoff(self):
        d = scenarios(35, 3)
        a, b = (bills(d, optimise(d, w)[0]) for w in [0, 3])
        self.assertLessEqual(a.mean(), b.mean() + 1e-7)
        self.assertLessEqual(tail_mean(b), tail_mean(a) + 1e-7)

    def test_scenario_permutation(self):
        d = scenarios(30, 1)
        a, b = (bills(d, optimise(x, 1)[0]) for x in (d, d[::-1]))
        self.assertAlmostEqual(a.mean() + tail_mean(a), b.mean() + tail_mean(b))
