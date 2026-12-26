"""Pair endpoint losses and benchmark finite-step polynomials on plaintext QPs."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


def factors(eigenvalues, n=9, accelerated_steps=6):
    """Error multipliers of the reported iterate, including extrapolation."""
    lo, hi = min(eigenvalues), max(eigenvalues)
    gd = (1 - 2*eigenvalues/(lo+hi))**n
    beta = (np.sqrt(hi/lo)-1)/(np.sqrt(hi/lo)+1)
    x = prev = np.ones_like(gd)
    for _ in range(accelerated_steps):
        y = (1-eigenvalues/hi)*x
        x, prev = (1+beta)*y - beta*prev, y
    # The extremal polynomial minimizes worst-case relative energy on [lo, hi].
    roots = (hi+lo + (hi-lo)*np.cos((2*np.arange(n)+1)*np.pi/(2*n))) / 2
    cheb = np.prod(1-eigenvalues[:, None]/roots, axis=1)
    if hi > lo:
        point = np.clip((hi+lo-2*eigenvalues)/(hi-lo), -1., 1.)
        bound = 1/np.cosh(n*np.arccosh((hi+lo)/(hi-lo)))
        np.testing.assert_allclose(cheb, bound*np.cos(n*np.arccos(point)), atol=5e-13)
    return np.stack((gd, x, cheb))


def acceleration_probability(eigenvalues):
    """Exact two-dimensional win probability for a uniform starting direction."""
    gd, agd, _ = factors(eigenvalues)
    a, b = eigenvalues*(agd**2 - gd**2)
    if a == b:
        return float(a < 0.)
    cutoff = np.clip(-b/(a-b), 0., 1.)
    below = 2*np.arcsin(np.sqrt(cutoff))/np.pi
    return below if a > b else 1.-below


def summarize():
    records = pd.read_csv(ROOT/'results/paper/paper_metrics.csv')
    pairs = records.pivot(index=['dimension', 'condition_number', 'rep'],
                          columns='algorithm', values='final_gap')
    assert len(pairs) == 2100 and pairs.notna().all().all()
    stored = pd.read_csv(ROOT/'results/paper/table3_gd_vs_agd_medians.csv')
    rows = []
    for (d, k), group in pairs.groupby(level=[0, 1]):
        assert set(group.index.get_level_values(2)) == set(range(100))
        target = stored[(stored.dimension == d) & (stored.condition_number == k)].iloc[0]
        np.testing.assert_allclose(group[['GD', 'AGD']].median(),
                                   [target.median_gd_gap, target.median_agd_gap],
                                   atol=0, rtol=1e-6)
        eig = np.geomspace(1., k, d)
        expected = (factors(eig)**2 @ eig)/(2*d)
        rows.append((d, k, (group.AGD < group.GD).sum(),
                     np.median(group.AGD - group.GD),
                     acceleration_probability(eig) if d == 2 else None, *expected))
    return pd.DataFrame(rows, columns=['d', 'kappa', 'agd_wins', 'median_difference',
                                        'prob_2d_exact', 'mean_gd_exact', 'mean_agd_exact',
                                        'mean_cheb_exact'])


def kernel():
    with (ROOT.parent/'coding-project/data/first_database.pkl').open('rb') as f:
        x, y = [np.asarray(v, dtype=float).ravel()[:100] for v in pickle.load(f)]
    z = x[np.sort(np.random.default_rng(42).choice(100, 10, replace=False))]
    design = np.exp(-(x[:, None]-z)**2)
    q = design.T @ design + 0.25*np.exp(-(z[:, None]-z)**2) + np.eye(10)
    sol = np.linalg.solve(q, design.T @ y)
    eig, vec = np.linalg.eigh(q)
    weights = (vec.T @ sol)**2 * eig/2
    scores = factors(eig)**2 @ weights
    baseline = pd.read_csv(ROOT/'results/kernel/kernel_metrics.csv')
    np.testing.assert_allclose(factors(eig, 80, 80)[:2]**2 @ weights,
                               baseline[baseline.backend == 'plain'].final_gap, rtol=1e-7)
    return scores


if __name__ == '__main__':
    table = summarize()
    table.to_csv(ROOT/'results/paper/paired_gaps.csv', index=False)
    print(table.to_string(index=False))
    print('Kernel objective gaps for 9 GD, 6 AGD and 9 Chebyshev steps:', kernel())
