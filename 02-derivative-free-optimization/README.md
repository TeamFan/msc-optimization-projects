# Derivative-Free Optimization — CMA-ES and Constraint Handling

## Contents

| Folder | Topic |
|---|---|
| [`cmaes-exercises/`](cmaes-exercises) | Class exercises with `pycma`: ill-conditioned and rotated quadratics, CMA-ES vs. (1+1)-ES, population size on Rastrigin |
| [`al-cmaes-project/`](al-cmaes-project) | Course project: Augmented Lagrangian constraint handling in CMA-ES (report + experiments) |

## CMA-ES exercises

`solve_cmaes_exercises.py` runs every question and writes `results/`:

* **Q1–Q6** — CMA-ES on `f_elli`, `f_tablet` and the randomly rotated
  `f_ellirot` in dimension 10 (rotation invariance: `f_elli` and `f_ellirot`
  need comparable budgets, about 5.0k and 4.5k evaluations to reach 1e-12).
* **Q7** — evaluations to reach 1e-6 on `f_elli_2` (condition number 10^4): CMA-ES (~2.4k) vs.
  (1+1)-ES with the one-fifth success rule (~1.6e5), i.e. covariance
  learning saves almost two orders of magnitude.
* **Q9** — Rastrigin: success probability as a function of the population
  size multiplier. Both 16× and 32× reach the target in 4/5 runs. The
  former uses 22,881 evaluations on average and the latter 31,041.

```bash
cd cmaes-exercises && python solve_cmaes_exercises.py
```

## AL-CMA-ES project

| File | Description |
|---|---|
| `lagrangian_comparison.py` | Deterministic augmented Lagrangian vs. standard Lagrangian/penalty on a convex QP and a non-convex double well (landscape shaping, multiplier sweeps) |
| `alcmaes_comparison.py` | CMA-ES constraint handling benchmark: vanilla, death penalty, static penalty, adaptive penalty, AL-CMA-ES and a surrogate-assisted AL on (1) sphere + linear constraint, (2) ill-conditioned ellipsoid, (3) non-smooth (kinked) constraint; 5 seeded runs each |
| `report_figures.py` | Illustrations of the penalty-update Conditions 1 and 2 and the AL-CMA-ES vs. static penalty convergence plots used in Section 3 of the report |
| `report/al_cmaes_report.{tex,pdf}` | Report |

```bash
cd al-cmaes-project
python work.py                    # -> results/lagrangian_comparison/work.csv
python lagrangian_comparison.py   # -> results/lagrangian_comparison/
python alcmaes_comparison.py      # -> results/alcmaes_comparison/
python report_figures.py          # -> results/report_figures/
```

The comparison uses seeds 42–46 with `pycma` 4.5.0, NumPy 2.4 and
Python 3.11. The tables give the number of offspring, true constraint
values and feasibility at a tolerance of 1e-4. The augmented method uses
fewer median evaluations on the two smooth benchmarks. With the kinked
constraint, only one of its five endpoints is feasible. Both the adaptive
penalty and affine surrogate give five feasible endpoints.

For the two equality examples, `work.py` counts primal gradients and
compares inner-loop lengths using a common first-order residual. One or
two primal steps per multiplier update reach the target in 64 calls for
the quadratic and 684 for the double well.

The LaTeX source compiles from its own folder (`graphicspath` points to
the project root, so figures are read from `results/`).
