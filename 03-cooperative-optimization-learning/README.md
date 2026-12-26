# Cooperative Optimization and Learning

Both projects study the same regularized quadratic loss. One varies the
information exchanged between clients. The other compares first-order
methods with a fixed arithmetic depth budget.

| Folder | Topic |
|---|---|
| [`coding-project/`](coding-project) | Decentralized, federated and differentially private kernel regression |
| [`paper-review/`](paper-review) | Review and reproduction of *Homomorphically encrypted gradient descent algorithms for quadratic programming* |

## Coding project — distributed kernel regression

`distributed_kernel_regression.py` solves

$$\min_\alpha\ \tfrac{\sigma^2}{2}\alpha^\top K_{mm}\alpha + \tfrac12\|y-K_{nm}\alpha\|^2 + \tfrac{\nu}{2}\|\alpha\|^2$$

split over agents/clients, and compares three settings.

* **Part I — decentralized optimization** on line, small-world and complete
  graphs: DGD, gradient tracking, dual decomposition, ADMM (β sweep), a
  directed/lossy/asynchronous variant with push-sum, and an `n`-scaling study
  up to `n = 30 000`.
* **Part II — federated learning**: FedAvg (batch size, participation, local
  steps, constant vs. diminishing rates) and SCAFFOLD.
* **Part III — label privacy** compares a noisy consensus sweep with a
  finite transcript budget for a change to one clipped response. The
  feature matrix and graph are public. A trusted server can also perturb
  just the fitted coefficients. Seeded simulations measure utility and
  do not produce private releases.

```bash
cd coding-project
python distributed_kernel_regression.py --mode full      # ~1 min; --mode quick for a smoke test
python tracking.py
python directed.py
python paired_clients.py
python label_privacy.py
python -m unittest test_label_privacy
python report/make_tables.py                              # regenerate report/tables/*.tex
```

Scaling by the mean Hessian reaches mean coefficient error below
`1e-5` after 298 rounds on the line graph and 219 on a fixed directed graph.
At three clients per round and 50 full-batch steps, SCAFFOLD has a
smaller round-150 objective gap in all 200 paired draws. The controls
cancel exactly at one step with full participation.

Figures and `metrics_summary.csv` are written to `results/`; the report
(`report/coding_project_report.tex`) reads its figures from there.
`make_tables.py` recomputes the step-size checks of the parameter table directly from the
data (L-smoothness / strong convexity constants, spectral radius of the
gradient-tracking iteration restricted to its invariant subspace, the
largest stable GT step by bisection, the dual-ascent bound and the federated
smoothness constant).

Datasets: `data/first_database.pkl` (1-D noisy regression samples) and
`data/second_database.pkl` (five client datasets).

The main experiments use seed 42 with deterministic offsets. The paired
client experiment uses seeds 42–241. Recorded times depend on the machine.

## Paper review — homomorphic encryption

`he_qp.py` reproduces the depth-limited GD/AGD trade-off of the reviewed
paper with a simulated CKKS backend (multiplicative depth and ciphertext
operation accounting), and extends it to the kernel regression QP of the
coding project.

```bash
cd paper-review
python he_qp.py all --mode full --outdir results   # simulation and plots
python horizon.py    # paired gaps and exact polynomial comparisons
```

[The review](paper-review/report/paper_review.pdf) pairs the two
endpoints on 2,100 quadratic programs. At dimension eight and condition
number ten, acceleration wins 66 of 100 pairs. A separate spectral
calculation compares both methods to the degree-nine minimax polynomial
on the regression design. The simulation tracks arithmetic depth and
uses a prescribed numerical error model.
