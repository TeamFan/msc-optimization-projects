# Online learning and weighted averages in convex optimization

[Read PDF](https://teamfan.github.io/msc-optimization-projects/online-learning.pdf) · [GitHub](report/online_learning_report.pdf) · [LaTeX](report/online_learning_report.tex) · [Objective bounds](results/bounds.csv) · [Equal sample budgets](results/matched_work.csv)

The oracle evaluates a subgradient between the current decision and the
weighted mean. A one-step inequality converts linear regret to an objective
bound for mirror descent, dual averaging and AdaGrad-Norm. For strongly
convex losses with interpolation bounded by b < 1, the proof retains a
fraction 1 − b² of the curvature. Linearly increasing output weights then
lead to an expected gap of order 1/T.

## Experiments

* On the digits SVM at 2,000 steps, dual averaging attains an upper bound
  on suboptimality of 1.67e−5, compared with 2.14e−5 for AdaGrad-Norm.
  Both methods and projected subgradient descent classify 331 of 360 test
  images correctly. On logistic regression, increasing weights and a
  curvature-based step reduce the upper gap to 6.25e−6.
* On the poorly scaled logistic problem, diagonal and Euclidean accelerated
  updates reach 94.2% and 89.4% test accuracy after 1,500 iterations.
  On the simplex LAD problem Euclidean projection gives a smaller objective
  gap than the entropy update.
* Full gradients give the smallest errors after 1,000 updates. At 45,984
  example gradients per run, batches of 32 have the smallest mean error
  for every method on both classification tasks. This comparison transfers
  the parameters selected at 1,000 steps to seeds 101–120.

## Reproduction

Use the [project dependencies](../requirements.txt) and run in this directory.

```bash
python experiments/online_experiments.py --stage all
python experiments/bounds.py
python experiments/curvature.py
python experiments/matched_work.py
latexmk -cd -pdf report/online_learning_report.tex
```

The first command fits the SVM schedules, the deterministic family,
the geometry comparisons and the stochastic sweeps. The 50,000-step
reference runs supply the origin of the trajectory plots. They have
`is_reference=True` in the [SVM and deterministic](results/svm_summary.csv),
[geometry](results/geometry_summary.csv) and [stochastic](results/stochastic_summary.csv)
tables. The columns ending in `objective_gap` use these reference values.
In the [best runs by regime](results/stochastic_regime_best.csv), filtering
for `batch_size=32` and `noise_mode=gaussian` gives the six noisy settings.
Independent
primal and dual calculations in `bounds.py` supply lower and upper
bounds for all five problems. Subtracting the lower bound gives the
`gap_upper` column in the curvature and equal-budget experiments.
The full histories can be regenerated locally.
