# Constraint handling in CMA-ES

[Report](al-cmaes-project/report/al_cmaes_report.pdf) · [Download PDF](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/02-derivative-free-optimization/al-cmaes-project/report/al_cmaes_report.pdf) · [LaTeX](al-cmaes-project/report/al_cmaes_report.tex) · [Gradient counts](al-cmaes-project/results/lagrangian_comparison/work.csv)

The project compares constraint penalties, augmented Lagrangians and
an affine surrogate on two smooth problems and one with a kinked
constraint. With seeds 42–46, the augmented method uses fewer median
evaluations on the smooth benchmarks. On the kinked problem, one of
its five endpoints is feasible at tolerance 10⁻⁴. The adaptive penalty
and the surrogate each produce five feasible endpoints.

A separate comparison counts primal gradients at a common first-order
residual. With one or two primal steps per multiplier update, the
quadratic reaches the target in 64 calls and the double well in 684.

## Project experiments

The recorded environment used Python 3.11, NumPy 2.4 and pycma 4.5.0.
Run this block from the course directory.

```bash
(
  cd al-cmaes-project
  python work.py
  python lagrangian_comparison.py
  python alcmaes_comparison.py
  python report_figures.py
  latexmk -cd -pdf report/al_cmaes_report.tex
)
```

## CMA-ES exercises

The [quadratic runs](cmaes-exercises/results/summary.md) record the
best objective, evaluation count and iteration count. The
[full results](cmaes-exercises/results/all_results.json) include the
starting points, solutions and stopping criteria.

- [Rotation](cmaes-exercises/results/q6_metrics.md) changes the count to
  reach 10⁻¹² from 5,021 to 4,481 on the ten-dimensional ellipsoid.
- [Six paired seeds](cmaes-exercises/results/q7/q7_metrics.md) give
  2,384 evaluations on average for CMA-ES and 157,297 for (1+1)-ES at
  tolerance 10⁻⁶.
- [Population sizes](cmaes-exercises/results/q9/q9_metrics.md) of 160
  and 320 each yield four successes in five Rastrigin runs. Mean cost
  rises from 22,881 to 31,041 evaluations.

The [convergence traces](cmaes-exercises/results/q6_elli_vs_ellirot_fbest.png),
[evaluation counts](cmaes-exercises/results/q7/q7_evals_comparison.png)
and [success frequencies](cmaes-exercises/results/q9/q9_success_probability.png)
plot the same runs.

```bash
(cd cmaes-exercises && python solve_cmaes_exercises.py)
```
