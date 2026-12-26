"""Stability endpoint and common-curvature scaling for quadratic gradient tracking."""
from pathlib import Path

import numpy as np
import pandas as pd
import distributed_kernel_regression as dkr
from report.make_tables import part1_problem, largest_stable_step, reduced_spectral_radius


def endpoint(blocks, w):
    """First positive step where an eigenvalue reaches -1."""
    a, m, _ = blocks.shape
    r = np.kron(np.eye(a)+w, np.eye(m))
    h = np.zeros_like(r)
    for i, b in enumerate(blocks):
        h[i*m:(i+1)*m, i*m:(i+1)*m] = b
    v = np.linalg.solve(r, h)
    gram = np.linalg.solve(r, v.T).T
    return .5/np.linalg.eigvalsh(gram)[-1]


def run(steps=3000):
    h, b = map(np.stack, part1_problem())
    a, m, _ = h.shape
    w = dkr.lazy_metropolis_weights(dkr.adjacency_from_edges(a, dkr.build_line_graph(a)))
    target = np.linalg.solve(h.sum(0), b.sum(0))
    lam, basis = np.linalg.eigh(h.mean(0))
    norm = (basis/np.sqrt(lam))@basis.T
    init = dkr.default_init(a, m, np.random.default_rng(42+dkr.stable_offset("GT")))
    rows = []
    for name, transform in [("raw", np.eye(m)), ("scaled", norm)]:
        blocks = transform@h@transform
        limit = endpoint(blocks, w)
        assert reduced_spectral_radius(blocks, w, .999*limit) < 1
        assert reduced_spectral_radius(blocks, w, 1.001*limit) > 1
        rates = [("half", .5*limit), ("near", .9*limit)]
        candidates = limit*np.arange(1, 100)/100
        rates.append(("spectral", min(candidates,
                      key=lambda step: reduced_spectral_radius(blocks, w, step))))
        if name == "raw":
            smooth = np.linalg.eigvalsh(h).max()
            np.testing.assert_allclose(limit, largest_stable_step(h, w, smooth), rtol=1e-8)
            rates.insert(0, ("baseline", .6/smooth))
        for label, eta in rates:
            model = init.copy()
            grad = np.einsum("aij,aj->ai", h, model)-b
            tracker = grad.copy()
            errors = []
            for _ in range(steps):
                model = w@model - eta*((tracker@transform)@transform)
                fresh = np.einsum("aij,aj->ai", h, model)-b
                tracker = w@tracker + (fresh-grad)
                grad = fresh
                errors.append(np.linalg.norm(model-target, axis=1).mean())
            np.testing.assert_allclose(tracker.sum(0), grad.sum(0), atol=2e-10)
            if label == "baseline":
                np.testing.assert_allclose(errors[-1], 8.591803e-4, rtol=1e-6)
            hits = np.flatnonzero(np.array(errors) < 1e-5)
            rows.append(dict(coordinates=name, rule=label, eta=eta, limit=limit,
                             radius=reduced_spectral_radius(blocks, w, eta),
                             final_gap=errors[-1], first_hit=int(hits[0]+1) if hits.size else None))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    scores = run()
    print(scores.to_string(index=False))
    scores.to_csv(Path(__file__).parent / "results" / "tracking.csv", index=False)
