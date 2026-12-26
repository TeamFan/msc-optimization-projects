"""Increasing output weights for strongly convex losses and metric acceleration."""
from pathlib import Path
import numpy as np
import pandas as pd

from online_experiments import build_core_problems, build_ill_conditioned_logistic


def weighted(problem, beta, steps=2000):
    mu = problem.reg_lambda*(1-beta**2)
    x = avg = problem.initial_point()
    for t in range(1, steps+1):
        prev = avg
        avg = ((t-1)*avg+2*x)/(t+1)
        z = (1-beta)*x+beta*avg
        g = problem.subgradient(z)
        if t in (1, 2, 10, 100, steps):
            for v in (np.zeros_like(x), .5*x, avg):
                delta = ((t+1)*problem.objective(avg)-(t-1)*problem.objective(prev))/2
                bound = g@(x-v) - mu*np.linalg.norm(x-v)**2/2
                if delta-problem.objective(v) > bound + 1e-10:
                    raise ArithmeticError("One-step bound")
        x = problem.project(x-2*g/(mu*(t+1)))
    return avg


def accelerated(problem, metric, steps=1500):
    """Accelerated proximal gradient on a box after diagonal scaling."""
    a = problem.X_train
    h = a.T@a/(4*len(a))+problem.reg_lambda*np.eye(a.shape[1])
    inv = 1/np.sqrt(metric)
    smooth = np.linalg.eigvalsh(inv[:, None]*h*inv[None, :])[-1]
    x = y = problem.initial_point()
    theta = 1.
    for _ in range(steps):
        prev = x
        x = problem.project(y-problem.subgradient(y)/(smooth*metric))
        new = (1+np.sqrt(1+4*theta**2))/2
        y = x+(theta-1)/new*(x-prev)
        theta = new
    return x


def rows():
    path = Path(__file__).resolve().parents[1]/"results"
    lower = pd.read_csv(path/"bounds.csv").set_index("problem").lower
    for p in build_core_problems().values():
        for beta in [0., .5, .9]:
            x = weighted(p, beta)
            v = p.objective(x)
            yield dict(problem=p.name, method="linear weights", beta=beta, steps=2000,
                       objective=v, gap_upper=v-lower[p.name], test_accuracy=p.accuracy(x))
    p = build_ill_conditioned_logistic()
    for name, metric in [("Euclidean", np.ones(p.dim)), ("diagonal", p.metric_diag)]:
        x = accelerated(p, metric)
        v = p.objective(x)
        yield dict(problem=p.name, method=name, beta=None, steps=1500,
                   objective=v, gap_upper=v-lower[p.name], test_accuracy=p.accuracy(x))


if __name__ == "__main__":
    frame = pd.DataFrame(rows())
    frame.to_csv(Path(__file__).resolve().parents[1]/"results/curvature.csv", index=False)
    print(frame.to_string(index=False))
