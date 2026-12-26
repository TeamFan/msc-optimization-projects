# Master's in Optimization — Course Projects

Projects, reports and code from my master's in optimization at Université
Paris-Saclay. The project folders contain the source files, data instructions and
commands for reproducing each study.

| # | Project | Course | Topic | Paper |
|---|---|---|---|---|
| 01 | [`01-operations-research`](01-operations-research) | Operations Research (IORA) | Integer programming, aircraft landing and exact home-care routes | [PDF](01-operations-research/nurse-scheduling/report/nurse_scheduling_report.pdf) |
| 02 | [`02-derivative-free-optimization`](02-derivative-free-optimization) | Derivative-Free Optimization | Derivative-free search and augmented Lagrangian methods | [PDF](02-derivative-free-optimization/al-cmaes-project/report/al_cmaes_report.pdf) |
| 03 | [`03-cooperative-optimization-learning`](03-cooperative-optimization-learning) | Cooperative Optimization and Learning | Gradient tracking, federated updates, label privacy and quadratic programs | [Regression](03-cooperative-optimization-learning/coding-project/report/coding_project_report.pdf) · [Review](03-cooperative-optimization-learning/paper-review/report/paper_review.pdf) |
| 04 | [`04-stochastic-optimization`](04-stochastic-optimization) | Stochastic Optimization | MNIST validation, paired test results and variance reduction | [PDF](04-stochastic-optimization/report/stochastic_opt_report.pdf) |
| 05 | [`05-online-learning`](05-online-learning) | Online Learning | Regret bounds, interpolation and comparisons at equal sample cost | [PDF](05-online-learning/report/online_learning_report.pdf) |
| 06 | [`06-game-theory-smart-charging`](06-game-theory-smart-charging) | Applied Game Theory | EV best responses, dispatch emissions and peak feasibility | [PDF](06-game-theory-smart-charging/report/smart_charging_report.pdf) |
| 07 | [`07-dynamic-programming`](07-dynamic-programming) | MDPs and Dynamic Programming | Risk-sensitive portfolio allocation and policy iteration | [PDF](07-dynamic-programming/report/risk_sensitive_portfolio_report.pdf) |
| 08 | [`08-polynomial-saddle-points`](08-polynomial-saddle-points) | Algebra and Geometry in Optimization | Polynomial saddle points and moment relaxations | [PDF](08-polynomial-saddle-points/report/saddle_point_report.pdf) |
| 09 | [`09-high-dimensional-convex-geometry`](09-high-dimensional-convex-geometry) | PGMO course | Thin shell, slicing and the KLS conjecture | [PDF](09-high-dimensional-convex-geometry/report/pgmo_report.pdf) |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run each experiment from its project directory. Each paper links to the
compiled PDF, with the LaTeX source in the same folder.
