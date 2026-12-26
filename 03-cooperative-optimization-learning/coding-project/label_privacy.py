"""Finite-horizon label privacy and expected error of the last mean message.

The design, graph, partition and initial zero vectors are public. An adjacent
data set changes one clipped label. The transcript contains only broadcasts.
This module computes scales and errors analytically on the course data.
"""
import csv
from pathlib import Path
import pickle
import numpy as np

import distributed_kernel_regression as dkr


def message_sensitivity(h, designs, w, steps, bound):
    """A[i,k,j] is the conditional shift in message L1 norm for label (i,j).

    Conditioning on the same prior messages fixes all incoming information.
    Only the agent owning the changed label has a nonzero state difference.
    """
    response = np.zeros_like(designs, dtype=float)
    change = np.empty((len(h), steps, designs.shape[1]))
    degree = (1-np.diag(w))[:, None, None]
    for t in range(steps):
        change[:, t] = 2*bound*np.abs(response).sum(2)
        alpha, gamma, _ = dkr.noise_schedule(t+1, 1.)
        response = (1-gamma*degree)*response + alpha*(designs-response@h)
    return change


def mix(w, x):
    """Off-diagonal multiplication on the line graph."""
    return (np.r_[0., w.diagonal(-1)].reshape(-1, 1, 1)*np.roll(x, 1, axis=0)
            + np.r_[w.diagonal(1), 0.].reshape(-1, 1, 1)*np.roll(x, -1, axis=0))


def mean_effects(h, w, steps):
    """Squared Frobenius norms of the noise-to-final-mean blocks."""
    if (not np.allclose(w, w.T)
            or np.any(np.triu(w, 2)) or not np.allclose(w.sum(1), 1.)):
        raise ValueError("expected symmetric stochastic weights on a line")
    a, m, _ = h.shape
    adj = np.repeat(np.eye(m)[None, :, :], a, axis=0)/a
    coeff = np.empty((a, steps))
    coeff[:, -1] = m/a**2
    degree = (1-np.diag(w))[:, None, None]
    for t in reversed(range(steps-1)):
        alpha, gamma, _ = dkr.noise_schedule(t+1, 1.)
        through = gamma*mix(w, adj)
        coeff[:, t] = (through**2).sum((1, 2))
        adj = (1-gamma*degree)*adj - alpha*(h@adj) + through
    return coeff


def fit_scales(d, a, tol=1e-7):
    """Minimize sum a_t b_t^2 subject to every label cost <= 1.

    A mixture of the label constraints gives a lower bound by Hölder.
    Pairwise exchange of mixture weights, with exact line search, closes
    the gap between that bound and a feasible schedule.
    """
    if np.any(d < 0) or np.any(a <= 0):
        raise ValueError("expected nonnegative shifts and positive coefficients")
    active = d.max(axis=1) > 0
    scale = np.zeros(len(a))
    if not active.any():
        return scale, 0.
    d, a = d[active], a[active]
    weights = np.full(d.shape[1], 1/d.shape[1])
    for _ in range(2000):
        avg = d@weights
        if np.any(avg <= 0):
            raise ArithmeticError("zero sensitivity in the active mixture")
        ratio = np.cbrt(a/avg)
        cost = d.T@ratio
        j = int(cost.argmax())
        i = int(np.where(weights > 0, cost, np.inf).argmin())
        lower = (avg@ratio)**3
        scale[active] = cost[j]/ratio
        upper = a @ scale[active]**2
        gap = max(0., upper/lower-1)
        if gap < tol:
            return scale, gap
        direction = d[:, j]-d[:, i]
        lo, hi = 0., weights[i]
        for _ in range(48):
            mid = (lo+hi)/2
            value = avg+mid*direction
            if (value <= 0).any() or direction @ np.cbrt(a/value) <= 0:
                hi = mid
            else:
                lo = mid
        step = weights[i] if weights[i]-hi < 1e-14 else (lo+hi)/2
        weights[i] -= step
        weights[j] += step
    raise ArithmeticError("privacy scale optimization did not reach the target")


def experiment(x, y, n, m, agents, seed, steps=3000, bound=3.):
    data = dkr.build_distributed_kernel_setting(
        x, np.clip(y, -bound, bound), n, m, agents, .5, 1., np.random.default_rng(seed))
    w = dkr.lazy_metropolis_weights(dkr.adjacency_from_edges(agents, dkr.build_line_graph(agents)))
    h = np.stack(data["h_list"])
    designs = np.stack([dkr.kernel(v, data["x_m"]) for v in data["x_blocks"]])
    sens = message_sensitivity(h, designs, w, steps, bound)
    coeff = mean_effects(h, w, steps)
    profile = dkr.noise_schedule(np.arange(1, steps+1), 1.)[2]
    cost = (sens / profile[None, :, None]).sum(1)
    budget = cost.max()
    # Each agent can calibrate separately under single-label adjacency.
    shared = np.broadcast_to(budget*profile, coeff.shape).copy()
    local = cost.max(1)[:, None]*profile
    shared[:, 0] = local[:, 0] = 0.
    solutions = [fit_scales(d, a) for d, a in zip(sens, coeff)]
    aligned = np.stack([pair[0] for pair in solutions])
    gap = max(pair[1] for pair in solutions)
    # Deterministic bias of the noiseless initialised dynamics.
    state = np.zeros((agents, m))
    linear = np.stack(data["b_list"])
    for k in range(1, steps):
        alpha, gamma, _ = dkr.noise_schedule(k, 1.)
        grad = np.einsum("ijk,ik->ij", h, state)-linear
        state += gamma*(w@state-state)-alpha*grad
    bias = np.linalg.norm(state.mean(0)-data["alpha_star"])**2
    row = dict(n=n, agents=agents, m=m, steps=steps, nominal_cost=budget,
               bias_squared=bias, relative_gap=gap)
    for key, scale in [("common", shared), ("agent", local), ("optimized", aligned)]:
        spent = (sens[:, 1:]/scale[:, 1:, None]).sum(1)
        np.testing.assert_allclose(spent.max(), 1., atol=1e-9, rtol=0)
        row[key+"_rms"] = np.sqrt(bias+2*np.sum(coeff*scale**2))
    # Releasing each clipped label once, then solving, is a different protocol.
    influence = np.linalg.solve(h.sum(0), designs.reshape(n, m).T)
    row["once_rms"] = np.sqrt(2)*(2*bound)*np.linalg.norm(influence)
    # A trusted server may instead release only noisy model coefficients.
    # Rotations depend on the public design, not on the responses.
    u, _, _ = np.linalg.svd(influence, full_matrices=False)
    for name, basis in [("coordinate", np.eye(m)), ("rotated", u)]:
        shift = 2*bound*np.abs(basis.T@influence)
        scales, gap = fit_scales(shift, np.ones(m))
        np.testing.assert_allclose((shift/scales[:, None]).sum(0).max(), 1., atol=1e-9, rtol=0)
        row[name+"_rms"] = np.sqrt(2)*np.linalg.norm(scales)
        row[name+"_gap"] = gap
    return row


if __name__ == "__main__":
    with open(dkr.project_file_path("first_database.pkl"), "rb") as stream:
        x, y = pickle.load(stream)
    results = [experiment(x, y, *params) for params in
               [(100, 10, 5, 42), (1000, 33, 100, 76042)]]
    path = Path(__file__).parent / "results" / "label_privacy.csv"
    with path.open("w", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=results[0], lineterminator="\n")
        out.writeheader()
        out.writerows(results)
    print(path.read_text())
