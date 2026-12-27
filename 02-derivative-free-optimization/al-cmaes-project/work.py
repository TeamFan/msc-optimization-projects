"""Primal gradient work and a common KKT stopping rule for the two equality examples."""
from dataclasses import replace
import csv
from pathlib import Path

import numpy as np

from lagrangian_comparison import (augmented_lagrangian, create_convex_qp,
                                   create_double_well, primal_dual_gradient)


def residual(problem, x, lam):
    stationarity = problem.grad_objective(x)+lam*problem.grad_constraint(x)
    return max(np.abs(stationarity).max(), abs(problem.constraint(x)))


def compare(problem, cap, augmented):
    """Count gradient calls in the plotted algorithms, excluding final diagnostics."""
    calls = 0

    def count(x):
        nonlocal calls
        calls += 1
        return problem.grad_objective(x)

    p = replace(problem, grad_objective=count)
    result = (augmented_lagrangian(p, max_outer_iter=cap) if augmented else
              primal_dual_gradient(p, max_iter=cap))
    return (result.iterations, calls, result.final_f, abs(result.final_constraint),
            residual(problem, result.final_x, result.final_lambda))


def fixed_sweeps(problem, sweeps, augmented, budget=1000, tol=1e-6):
    """Use exactly k primal steps between successive multiplier updates."""
    x = problem.x0.copy()
    lam = 0.
    rho = problem.rho if augmented else 0.
    dual_step = problem.rho if augmented else problem.alpha_lambda
    for step in range(1, budget+1):
        c = problem.constraint(x)
        x -= problem.alpha_x*(problem.grad_objective(x) +
                              (lam + rho*c)*problem.grad_constraint(x))
        if step % sweeps:
            continue
        lam += dual_step*problem.constraint(x)
        error = residual(problem, x, lam)
        if error < tol:
            break
    return (step//sweeps, step, problem.objective(x), abs(problem.constraint(x)), error)


def rows():
    for label, p, limits in [("A", create_convex_qp(), [200, 30]),
                             ("B", create_double_well(), [500, 50])]:
        for method, augmented in [("plain", False), ("augmented", True)]:
            yield (label, method, "plotted", *compare(p, limits[int(augmented)], augmented))
            for k in ([1, 2, 5, 10, 25, 50] if augmented else [1]):
                yield (label, method, str(k), *fixed_sweeps(p, k, augmented))


if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "results" / "lagrangian_comparison" / "work.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["case", "method", "sweeps", "updates", "gradients",
                         "objective", "violation", "kkt"])
        writer.writerows(rows())
