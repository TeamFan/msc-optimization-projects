# Saddle points of polynomials

[Course review](report/saddle_point_report.pdf) · [Download PDF](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/08-polynomial-saddle-points/report/saddle_point_report.pdf) · [LaTeX](report/saddle_point_report.tex) · [Numerical examples](results/saddle_point_run.txt)

The report studies [Nie, Yang and Zhou, *The Saddle Point Problem of
Polynomials*](https://arxiv.org/abs/1809.01218). The minimizing player
chooses x and the maximizing player chooses y. A saddle pair must pass
both one-sided global optimality tests.

The [candidate search](saddle_point.py) imposes both sets of stationarity
conditions and then solves the two one-sided problems. A better response
gives a polynomial inequality that excludes the candidate while retaining
every saddle pair. The [relaxation code](polyopt.py) builds moment and
localizing matrices, tests flat truncation and extracts candidate points.

| Example | Result |
| --- | --- |
| Example 6.1(i) on two simplices | Value ¼ at x = (0, 1, 0). Every feasible y with second coordinate ½ is a saddle partner for this x. |
| xy + x² − y² on [−1, 1]² | Saddle at (0, 0) with value zero. |
| (x − y)² on [−1, 1]² | The min–max is 1 and the max–min is 0, so no saddle exists. The numerical search uses two cuts. |

## Reproduction

From the course directory, run the following with the
[shared dependencies](../requirements.txt). The solver prints candidates
and one-sided bounds to standard output. It uses Clarabel with SCS as
a fallback. The report gives the analytic checks for the three examples.

```bash
python saddle_point.py
latexmk -cd -pdf report/saddle_point_report.tex
```
