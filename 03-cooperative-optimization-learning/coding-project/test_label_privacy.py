import unittest
import numpy as np
import distributed_kernel_regression as dkr
from label_privacy import fit_scales, mean_effects, message_sensitivity


class LabelPrivacyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.w = dkr.lazy_metropolis_weights(dkr.adjacency_from_edges(3, [(0, 1), (1, 2)]))
        self.designs = rng.normal(size=(3, 4, 2))
        self.h = self.designs.transpose(0, 2, 1)@self.designs + np.eye(2)
        self.w_off = self.w-np.diag(np.diag(self.w))
        self.steps = 7

    def forward(self, y, inputs, condition):
        x = np.zeros((3, 2))
        b = np.einsum("ajm,aj->am", self.designs, y)
        path = []
        for t, given in enumerate(inputs, 1):
            path.append(x.copy())
            a, g, _ = dkr.noise_schedule(t, 1.)
            messages = given if condition else x+given
            interaction = self.w_off@messages-self.w_off.sum(1)[:, None]*x
            x += g*interaction-a*(np.einsum("aij,aj->ai", self.h, x)-b)
        return np.stack(path), messages.mean(0)

    def test_conditional_shift(self):
        incoming = np.random.default_rng(44).normal(size=(self.steps, 3, 2))
        y = np.ones((3, 4))
        base, _ = self.forward(y, incoming, True)
        d = message_sensitivity(self.h, self.designs, self.w, self.steps, 1.)
        for agent, label in np.ndindex(y.shape):
            other = y.copy()
            other[agent, label] = -1
            new, _ = self.forward(other, incoming, True)
            np.testing.assert_allclose(np.abs(base-new).sum((1, 2)), d[agent, :, label], atol=1e-13)

    def test_adjoint(self):
        weights = mean_effects(self.h, self.w, self.steps)
        direct = np.zeros_like(weights)
        inputs = np.zeros((self.steps, 3, 2))
        for t, i, j in np.ndindex(inputs.shape):
            inputs[t, i, j] = 1.
            _, output = self.forward(np.zeros((3, 4)), inputs, False)
            direct[i, t] += output@output
            inputs[t, i, j] = 0.
        np.testing.assert_allclose(weights, direct, atol=1e-14)

    def test_optimum_and_budget(self):
        d = np.array([[2., 1.], [1., 2.]])
        b, gap = fit_scales(d, np.ones(2))
        np.testing.assert_allclose(b, [3., 3.])
        self.assertLess(gap, 1e-10)
        d = message_sensitivity(self.h, self.designs, self.w, self.steps, 3.)
        for shifts, coeff in zip(d, mean_effects(self.h, self.w, self.steps)):
            b, gap = fit_scales(shifts, coeff)
            self.assertEqual(b[0], 0)
            self.assertLessEqual((shifts[1:]/b[1:, None]).sum(0).max(), 1+1e-10)
            self.assertLess(gap, 1e-7)


if __name__ == "__main__":
    unittest.main()
