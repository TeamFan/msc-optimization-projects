"""Hold the directed edges, starting values and loss functions fixed."""
from pathlib import Path

import numpy as np
import pandas as pd
import distributed_kernel_regression as dkr
from report.make_tables import part1_problem, reduced_spectral_radius


def compare(steps=3000):
    h, b = map(np.stack, part1_problem())
    a, m, _ = h.shape
    target = np.linalg.solve(h.sum(0), b.sum(0))
    row = dkr.directed_weights()
    col = row / row.sum(0)
    np.testing.assert_allclose(row.sum(axis=1), 1.)
    np.testing.assert_allclose(col.sum(axis=0), 1.)
    np.testing.assert_array_equal(col > 0, row > 0)
    eta = .2 / np.linalg.eigvalsh(h).max()
    rows = []

    def record(method, rate, gaps, radius=None):
        hits = np.flatnonzero(gaps < 1e-5)
        rows.append(dict(method=method, step=rate, radius=radius, final=gaps[-1],
                         first_hit=int(hits[0]) if hits.size else None))

    def rng():
        return np.random.default_rng(42 + 3101)

    record("DGD", eta, dkr.run_dgd(h, b, target, row, eta, steps, rng())["gaps"])
    record("push-sum", eta,
           dkr.run_push_sum_gradient(h, b, target, col, eta, steps, rng())["gaps"])
    lam, vec = np.linalg.eigh(h.mean(0))
    for method, rate, transform in [
        ("tracking", eta, np.eye(m)), ("scaled tracking", .05, (vec / np.sqrt(lam)) @ vec.T)
    ]:
        blocks = transform @ h @ transform
        radius = reduced_spectral_radius(blocks, row, rate, tracker=col)
        assert radius < 1.
        x = dkr.default_init(a, m, rng())
        grad = np.einsum("ijk,ik->ij", h, x) - b
        g = grad.copy()
        gaps = [np.linalg.norm(x-target, axis=1).mean()]
        for _ in range(steps):
            x = row @ x - rate * g @ transform @ transform
            fresh = np.einsum("ijk,ik->ij", h, x) - b
            g = col @ g + (fresh-grad)
            grad = fresh
            gaps.append(np.linalg.norm(x-target, axis=1).mean())
        np.testing.assert_allclose(grad.sum(0), g.sum(0), atol=1e-10)
        record(method, rate, np.array(gaps), radius)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = compare()
    print(results)
    results.to_csv(Path(__file__).parent / "results" / "directed.csv", index=False)
