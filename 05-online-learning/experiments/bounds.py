"""Upper and lower objective bounds for the five convex benchmarks."""
import csv
from pathlib import Path

import numpy as np

from online_experiments import (build_core_problems, build_ill_conditioned_logistic,
                                build_simplex_problem, assert_feasible)


def quadratic_step(h, rhs, radius):
    """Minimize .5 x'Hx - rhs'x, optionally over a Euclidean ball."""
    x = np.linalg.solve(h, rhs)
    if radius is None or np.linalg.norm(x) <= radius:
        return x
    eig, vec = np.linalg.eigh(h)
    c = vec.T @ rhs
    left, right = 0., np.linalg.norm(c)/radius
    for _ in range(65):
        mid = (left+right)/2
        if np.linalg.norm(c/(eig+mid)) > radius:
            left = mid
        else:
            right = mid
    return vec @ (c/(eig+right))


def smooth(problem):
    """Damped Newton for logistic or Huber loss. Bound with the loss tangent."""
    x = problem.initial_point()
    a, y = problem.X_train, problem.y_train
    reg = problem.reg_lambda
    for k in range(100):
        z = a @ x
        if problem.loss == "logistic":
            p = np.exp(-np.logaddexp(0., y*z))
            u, d = -y*p, p*(1-p)
        else:
            u = np.clip(z-y, -problem.delta, problem.delta)
            d = (np.abs(z-y) < problem.delta).astype(float)
        slope = a.T @ u/len(a)
        minimizer = problem.project(-slope/reg)
        upper = problem.objective(x)
        lower = (upper + slope @ (minimizer-x)
                 + .5*reg*(minimizer @ minimizer - x @ x))
        if upper-lower < 1e-12:
            return x, lower, k
        grad = reg*x+slope
        h = reg*np.eye(len(x)) + a.T @ (d[:, None]*a)/len(a)
        candidate = quadratic_step(h, h@x-grad, problem.radius)
        direction = problem.project(candidate)-x
        step = 1.
        while problem.objective(x+step*direction) > upper + .01*step*(grad @ direction):
            step *= .5
            if step < 1e-12:
                raise ArithmeticError("Newton step stalled")
        x = problem.project(x+step*direction)
    raise ArithmeticError("Newton iteration limit")


def hinge(problem):
    """Accelerated projected ascent in sample weights, with primal recovery."""
    a = problem.y_train[:, None]*problem.X_train
    n = len(a)
    reg = problem.reg_lambda
    step = n*reg/np.linalg.eigvalsh(a.T@a)[-1]
    w = z = np.zeros(n)
    best_upper, best_lower = np.inf, -np.inf
    for k in range(1, 200001):
        x = problem.project((a.T@z)/(n*reg))
        new = np.clip(z + step*(1.-a@x), 0., 1.)
        z, w = new + (k-1)/(k+2)*(new-w), new
        if k % 100:
            continue
        slope = a.T @ w/n
        x = problem.project(slope/reg)
        dual = w.mean() - slope @ x + .5*reg*(x @ x)
        primal = problem.objective(x)
        if primal < best_upper:
            best_x, best_upper = x.copy(), primal
        best_lower = max(best_lower, dual)
        if best_upper-best_lower < 1e-10:
            return best_x, best_lower, k
    raise ArithmeticError(f"Hinge gap {best_upper-best_lower}")


def lad_vertex(a, b, x):
    """Try the LP vertex suggested by the support and the smallest residuals."""
    n = len(a)
    support = np.flatnonzero(x > 1e-5)
    if not len(support):
        return None
    rows = np.argsort(np.abs(a@x-b))[:len(support)-1]
    mat = np.vstack([a[rows][:, support], np.ones(len(support))])
    try:
        v = np.zeros_like(x)
        v[support] = np.linalg.solve(mat, np.r_[b[rows], 1.])
        v = np.maximum(v, 0.)
        v /= v.sum()
        u = np.sign(a@v-b)
        u[rows] = 0.
        u[rows] = np.linalg.solve(mat.T, -(a[:, support].T@u))[:-1]
        u = np.clip(u, -1., 1.)
    except np.linalg.LinAlgError:
        return None
    lower = ((a.T@u).min()-b@u)/n
    if np.mean(np.abs(a@v-b))-lower < 1e-10:
        return v, lower


def lad(problem):
    """Smooth absolute values with log barriers and keep feasible dual weights."""
    a, b = problem.X_train, problem.y_train
    n = len(a)
    x = problem.initial_point()
    count = 0
    for mu in np.logspace(-1, -11, 21):
        def potential(v):
            r = a@v-b
            q = np.hypot(mu, r)
            # Derivative in r is u=r/(mu+q), with |u|<1.
            return q.sum()-mu*(np.log(mu+q).sum()+np.log(v).sum())

        for _ in range(60):
            count += 1
            r = a@x-b
            q = np.hypot(mu, r)
            u = r/(mu+q)
            lower = ((a.T@u).min()-b@u)/n
            upper = np.mean(np.abs(r))
            if upper-lower < 1e-9:
                return x, lower, count
            if mu <= 1e-6:
                candidate = lad_vertex(a, b, x)
                if candidate is not None:
                    return *candidate, count
            grad = a.T@u-mu/x
            d = mu/(q*(mu+q))
            h = a.T@(d[:, None]*a)+np.diag(mu/x**2)
            # Solve in the tangent space of the unit-sum constraint.
            v, e = np.linalg.solve(h, np.column_stack((grad, np.ones(len(x))))).T
            dx = e*(v.sum()/e.sum())-v
            if -grad@dx < max(1e-16, mu*1e-8):
                break
            step = min(1., -.99/(dx/x).min())
            start = potential(x)
            while potential(x+step*dx) > start+.01*step*(grad@dx) + 1e-14:
                step *= .5
                if step < 1e-14:
                    raise ArithmeticError("LAD step stalled")
            x = x+step*dx
            x /= x.sum()
    raise ArithmeticError(f"LAD gap {upper-lower}")


def solutions():
    problems = [*build_core_problems().values(), build_simplex_problem(),
                build_ill_conditioned_logistic()]
    solvers = dict(hinge=hinge, logistic=smooth, huber=smooth, lad=lad)
    for problem in problems:
        solve = solvers[problem.loss]
        x, lower, iterations = solve(problem)
        assert_feasible(problem, x)
        upper = problem.objective(x)
        if not (-1e-12 <= upper-lower < 1e-9):
            raise ArithmeticError(problem.name)
        yield dict(problem=problem.name, method=solve.__name__, lower=lower,
                   upper=upper, width=max(0., upper-lower), iterations=iterations)


if __name__ == "__main__":
    rows = list(solutions())
    target = Path(__file__).resolve().parents[1]/"results"/"bounds.csv"
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(target.read_text())
