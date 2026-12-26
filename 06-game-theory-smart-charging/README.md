# Decentralized electric vehicle charging

[Report](report/smart_charging_report.pdf) · [Download PDF](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/06-game-theory-smart-charging/report/smart_charging_report.pdf) · [LaTeX](report/smart_charging_report.tex) · [Centralized comparison](results/centralized_check.csv) · [Plant-level scores](results/dispatch_scores.csv)

How does the ranking of charging schedules depend on the way generation
emissions are counted? The study uses four day-ahead demand profiles
from [RTE éCO₂mix](https://www.rte-france.com/en/eco2mix) and the
[charging scenarios](data/ev_scenarios.csv) supplied with the course.
The 500 simulated vehicles represent a fleet of 15 million. Each
vehicle must meet its energy requirement within its plug-in window
at a charging rate of up to 7 kW.

## Two ways to score the same schedules

The course objective uses cumulative combustion rates in merit order,
giving a convex piecewise-linear function of total load. Vehicles apply
sequential water-filling updates to this common objective. Over the four
days the stopping test takes three to seven sweeps and the final score
matches the centralized linear program to numerical precision.

| Daily course score (tonnes CO₂) | Plug-and-charge | Random off-peak start | Best responses | Change from plug-and-charge |
| --- | ---: | ---: | ---: | ---: |
| Summer 2019 | 143,790 | 141,684 | 141,684 | −1.5% |
| Winter 2019 | 395,700 | 351,850 | 332,257 | −16.0% |
| Summer 2020 | 93,699 | 88,842 | 85,640 | −8.6% |
| Winter 2020 | 470,941 | 419,486 | 399,541 | −15.2% |

Charging at arrival scores better than the best-response schedule on
both summer days when each plant contributes its own combustion rate.
A flow through zero-rate capacity attains the plant-level minimum on
three days. In winter 2020 the maximum-flow lower bound and the
best-response schedule agree at 40,615.63 tonnes. Demand above installed
capacity uses the last plant's rate.

The [load metrics](results/intermediate_metrics.csv) also cover a
synchronized 22:00 start. [Threshold totals](results/threshold_metrics.csv)
give hours and energy above the nuclear and gas breakpoints.

## Reproduction

From the course directory, run the simulation and then score the
schedules and check the centralized optimum. The [headroom calculation](headroom.py)
allocates charging within the available zero-rate capacity.

```bash
python smart_charging.py
python dispatch_scores.py
python centralized_check.py
latexmk -cd -pdf report/smart_charging_report.tex
```
