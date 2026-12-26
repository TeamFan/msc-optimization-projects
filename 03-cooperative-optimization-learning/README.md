# Cooperative optimization and learning

## Kernel regression across clients

[Report](coding-project/report/coding_project_report.pdf) · [Download PDF](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/03-cooperative-optimization-learning/coding-project/report/coding_project_report.pdf) · [LaTeX](coding-project/report/coding_project_report.tex) · [Summary measures](coding-project/results/metrics_summary.csv)

A regularized kernel regression problem gives a common objective for
comparing the information clients exchange. The [course data](coding-project/data/)
contain one-dimensional observations (`first_database.pkl`) and five
client samples (`second_database.pkl`). Use trusted copies of the two
pickle files.

- With scaling by the mean Hessian, mean coefficient error drops below
  10⁻⁵ in [298 rounds on a line](coding-project/results/tracking.csv)
  and [219 on a fixed directed graph](coding-project/results/directed.csv).
- With three clients per round and 50 full-batch steps,
  [SCAFFOLD](https://proceedings.mlr.press/v119/karimireddy20a.html)
  gives a smaller round-150 objective gap than FedAvg in
  [all 200 paired trials](coding-project/results/paired_clients.csv).
  The controls cancel at one step with full participation.
- The [label privacy experiment](coding-project/results/label_privacy.csv)
  studies a change to one clipped response with public features and graph.
  The simulations compare the utility of perturbing messages throughout
  a run and perturbing the fitted coefficients once.

The main runs use seed 42 with fixed offsets. Client comparisons use
seeds 42–241. Run each command block from the course directory.

```bash
(
  cd coding-project
  python distributed_kernel_regression.py --mode full
  python tracking.py
  python directed.py
  python paired_clients.py
  python label_privacy.py
  python -m unittest test_label_privacy
  python report/make_tables.py
  latexmk -cd -pdf report/coding_project_report.tex
)
```

## First-order methods at fixed arithmetic depth

[Course review](paper-review/report/paper_review.pdf) · [Download PDF](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/03-cooperative-optimization-learning/paper-review/report/paper_review.pdf) · [LaTeX](paper-review/report/paper_review.tex) · [Source article](https://arxiv.org/abs/2309.01559)

The [review project](paper-review/) compares gradient descent and
acceleration on quadratic objectives. Its arithmetic simulation uses a
prescribed error model. The comparison covers 2,100 paired problems and
a kernel regression example from the first project.

```bash
(
  cd paper-review
  python he_qp.py all --mode full --outdir results
  python horizon.py
  latexmk -cd -pdf report/paper_review.tex
)
```
