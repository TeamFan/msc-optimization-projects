"""Small identities for the multinomial loss, control variates and pairing."""
import unittest

import numpy as np

from paired_mnist import RATES, evaluate, fit, interval, residual


class LogisticTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(9, 7))
        self.w = rng.normal(size=(7, 10))
        self.y = np.arange(9)
        self.rng = rng

    def test_directional_derivative_and_null_space(self):
        x, w, y = self.x, self.w, self.y
        g = x.T @ residual(x, y, w) / len(y)
        np.testing.assert_allclose(g.sum(1), 0, atol=1e-14)
        h = self.rng.normal(size=w.shape)
        plus = evaluate(x, y, w+1e-5*h)[1]
        minus = evaluate(x, y, w-1e-5*h)[1]
        self.assertAlmostEqual((plus-minus)/2e-5, np.sum(g*h), places=8)
        np.testing.assert_allclose(residual(x, y, w),
                                   residual(x, y, w+self.rng.normal(size=(7, 1))))

    def test_full_batch_control(self):
        x, y = self.x, self.y
        a = fit(x, y, 4, 'SVRG', passes=6, batch=9)
        b = fit(x, y, 4, 'SGD', passes=3, batch=9)
        np.testing.assert_allclose(a['last'], b['last'])

    def test_streams_and_partial_batches(self):
        for method in RATES:
            w = fit(self.x, self.y, 3, method, passes=4, batch=4)
            again = fit(self.x, self.y, 3, method, passes=4, batch=4)
            np.testing.assert_array_equal(w['average'], again['average'])

    def test_constant_contrast(self):
        d = np.ones((3, 7), dtype=int)
        np.testing.assert_allclose(interval(d, self.rng, 50), [100., 100.])


if __name__ == "__main__":
    unittest.main()
