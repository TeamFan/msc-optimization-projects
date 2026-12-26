# Master's course projects in optimization

The ten reports below cover nine courses. Each course link opens the code,
data notes and commands for that project. The [BibTeX entries](CITATION.bib)
list the authors of each report in the order shown on its first page.

| Course | Topic | Report |
| --- | --- | --- |
| [Operations research](01-operations-research/) | Home-care routes, shift lengths and time windows | [PDF](01-operations-research/nurse-scheduling/report/nurse_scheduling_report.pdf) · [Download](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/01-operations-research/nurse-scheduling/report/nurse_scheduling_report.pdf) · [TeX](01-operations-research/nurse-scheduling/report/nurse_scheduling_report.tex) |
| [Derivative-free optimization](02-derivative-free-optimization/) | Constraint handling in CMA-ES | [PDF](02-derivative-free-optimization/al-cmaes-project/report/al_cmaes_report.pdf) · [Download](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/02-derivative-free-optimization/al-cmaes-project/report/al_cmaes_report.pdf) · [TeX](02-derivative-free-optimization/al-cmaes-project/report/al_cmaes_report.tex) |
| [Cooperative optimization](03-cooperative-optimization-learning/) | Kernel regression across clients | [PDF](03-cooperative-optimization-learning/coding-project/report/coding_project_report.pdf) · [Download](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/03-cooperative-optimization-learning/coding-project/report/coding_project_report.pdf) · [TeX](03-cooperative-optimization-learning/coding-project/report/coding_project_report.tex) |
| [Cooperative optimization](03-cooperative-optimization-learning/) | A review of first-order methods at fixed arithmetic depth | [PDF](03-cooperative-optimization-learning/paper-review/report/paper_review.pdf) · [Download](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/03-cooperative-optimization-learning/paper-review/report/paper_review.pdf) · [TeX](03-cooperative-optimization-learning/paper-review/report/paper_review.tex) |
| [Stochastic optimization](04-stochastic-optimization/) | Stochastic gradients for multiclass logistic regression on MNIST | [PDF](04-stochastic-optimization/report/stochastic_opt_report.pdf) · [Download](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/04-stochastic-optimization/report/stochastic_opt_report.pdf) · [TeX](04-stochastic-optimization/report/stochastic_opt_report.tex) |
| [Online learning](05-online-learning/) | Weighted averages and interpolated queries | [PDF](05-online-learning/report/online_learning_report.pdf) · [Download](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/05-online-learning/report/online_learning_report.pdf) · [TeX](05-online-learning/report/online_learning_report.tex) |
| [Applied game theory](06-game-theory-smart-charging/) | Vehicle charging and electricity dispatch | [PDF](06-game-theory-smart-charging/report/smart_charging_report.pdf) · [Download](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/06-game-theory-smart-charging/report/smart_charging_report.pdf) · [TeX](06-game-theory-smart-charging/report/smart_charging_report.tex) |
| [Dynamic programming](07-dynamic-programming/) | Risk-sensitive portfolios in a Markov market | [PDF](07-dynamic-programming/report/risk_sensitive_portfolio_report.pdf) · [Download](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/07-dynamic-programming/report/risk_sensitive_portfolio_report.pdf) · [TeX](07-dynamic-programming/report/risk_sensitive_portfolio_report.tex) |
| [Algebra and geometry](08-polynomial-saddle-points/) | Polynomial saddle points and moment relaxations | [PDF](08-polynomial-saddle-points/report/saddle_point_report.pdf) · [Download](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/08-polynomial-saddle-points/report/saddle_point_report.pdf) · [TeX](08-polynomial-saddle-points/report/saddle_point_report.tex) |
| [High-dimensional convex geometry](09-high-dimensional-convex-geometry/) | Thin shells, slicing and the KLS conjecture | [PDF](09-high-dimensional-convex-geometry/report/pgmo_report.pdf) · [Download](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/09-high-dimensional-convex-geometry/report/pgmo_report.pdf) · [TeX](09-high-dimensional-convex-geometry/report/pgmo_report.tex) |

## Reproduction

The reports compile from the files in this repository without rerunning
the experiments. Run `latexmk -cd -pdf` with the path of the corresponding
TeX file from the table. For example, the home-care routing report builds
from the repository root with

```bash
latexmk -cd -pdf 01-operations-research/nurse-scheduling/report/nurse_scheduling_report.tex
```

The [Python dependencies](requirements.txt) cover all nine courses. To
run the experiments, use Python 3.11 in a separate environment, run
`python -m pip install -r requirements.txt` here and follow the instructions
in the course directory. The exact route calculation also uses a C++17
compiler. The MNIST training script downloads the images on its first run.
