"""Matched full-batch client draws and the exact fixed point of FedAvg."""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

import distributed_kernel_regression as dkr


def run(participants=3, epochs=50, trials=200, rounds=150, eta=.002):
    with open(dkr.project_file_path("second_database.pkl"), "rb") as fh:
        x, y = pickle.load(fh)
    x, y = list(map(np.asarray, x)), list(map(np.asarray, y))
    centers = np.linspace(-1., 1., 10)
    kernel = dkr.kernel(centers, centers)
    n, m = len(x), len(centers)
    if not all(len(v) == 20 for v in x):
        raise ValueError("this experiment uses equal client sizes and full batches")
    h, b = map(np.stack, zip(*(dkr.local_quadratic_terms(u, v, centers, kernel, .5, 1., n)
                              for u, v in zip(x, y))))
    opt = np.linalg.solve(h.sum(0), b.sum(0))
    power = np.linalg.matrix_power(np.eye(m) - eta*h, epochs)
    response = np.linalg.solve(h, np.eye(m)-power)
    drift = np.linalg.solve((np.eye(m)-power).sum(0), (response @ b[..., None]).sum(0))[:, 0]

    def loss(u):
        return .5*np.sum(((u-opt) @ h.sum(0))*(u-opt), axis=-1)

    seeds = np.arange(42, 42+trials)
    draws = np.array([[rng.choice(n, size=participants, replace=False) for _ in range(rounds)]
                      for rng in map(np.random.default_rng, seeds)])
    row = np.arange(trials)[:, None]
    out = dict(seed=seeds, participants=participants, steps=epochs, fixed_gap=loss(drift))
    for adjusted, name in [(False, "fedavg"), (True, "scaffold")]:
        model = np.zeros((trials, m))
        controls = np.zeros((trials, n, m))
        for ids in draws.transpose(1, 0, 2):
            rhs = b[ids]
            if adjusted:
                correction = controls[row, ids] - controls.mean(axis=1, keepdims=True)
                rhs = rhs + correction
            local = (power[ids] @ model[:, None, :, None] +
                     response[ids] @ rhs[..., None])[..., 0]
            if adjusted:
                controls[row, ids] = correction + (model[:, None]-local)/(epochs*eta)
            model = local.mean(axis=1)
        out[name] = loss(model)
        common = (x, y, centers, kernel, .5, 1., opt, rounds, 20, participants, epochs, eta)
        rng = np.random.default_rng(seeds[0])
        direct = (dkr.run_scaffold(*common, rng) if adjusted else
                  dkr.run_fedavg(*common, False, rng))
        np.testing.assert_allclose(model[0], direct["alpha_final"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(out[name][0], direct["gaps"][-1], atol=1e-11, rtol=0)
    return pd.DataFrame(out)


if __name__ == "__main__":
    frame = pd.concat([run(c, e, 200 if c == 3 else 1)
                       for c in (3, 5) for e in (1, 5, 50)])
    frame.to_csv(Path(__file__).parent / "results" / "paired_clients.csv", index=False)
    for key, d in frame.groupby(["participants", "steps"]):
        print(key, d.fixed_gap.iloc[0], (d.scaffold < d.fedavg).sum())
        print(d[["fedavg", "scaffold"]].quantile([.1, .5, .9]).to_numpy())
