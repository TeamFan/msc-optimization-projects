# Operations research and home-care routing

[Report](nurse-scheduling/report/nurse_scheduling_report.pdf) · [Download PDF](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/01-operations-research/nurse-scheduling/report/nurse_scheduling_report.pdf) · [LaTeX](nurse-scheduling/report/nurse_scheduling_report.tex) · [Route calculation](nurse-scheduling/exact_routes.cpp)

How much can a nurse shorten a shift by choosing when to leave the depot?
The models minimise the sum of departure-to-return times. Each patient
needs one visit inside a service window. A nurse with no assigned patients
can go straight to the sink.

| Team | Small instance | Large instance |
| --- | ---: | ---: |
| One nurse | 186 min | 337 min |
| Two nurses | 354 min | 848 min |

These are four different instances. In the 20-patient case the timed
solver run found a schedule of 848 minutes. A subset recurrence retains
nondominated schedules for each endpoint and departure time and proves
that this cost is optimal.

## Exact calculation

From this directory, use a C++17 compiler and Python with NumPy. The
[checker](nurse-scheduling/check_routes.py) reads the instances from the model
files and replays the service times, depot returns and costs.

```bash
cd nurse-scheduling
c++ -std=c++17 -O3 exact_routes.cpp -o exact_routes
python check_routes.py ./exact_routes
python timeline.py ./exact_routes
latexmk -cd -pdf report/nurse_scheduling_report.tex
```

## Routing models

From the course directory, run the single-nurse model, the team model
and the team model with symmetry breaking and tighter time constraints.
Each solve writes a Gantt chart and a route map in the working directory.
The maps use coordinates estimated from travel times by classical
multidimensional scaling.

```bash
python nurse-scheduling/p1.py --instance small
python nurse-scheduling/p1.py --instance large
python nurse-scheduling/p2.py --instance small --solver cp_sat
python nurse-scheduling/p2.py --instance large --solver cp_sat
python nurse-scheduling/p2_improve.py --solver cp_sat --strengthen 1,2,3
```

## Mixed-integer exercises

The [four exercises](mixed-integer-exercises/) use OR-Tools with CBC.
The landing instance comes from [J. E. Beasley's OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/airlandinfo.html).

| Script | Model | Optimum |
| --- | --- | ---: |
| `ex1_1_integer_program.py` | Integer covering | 50 |
| `ex1_2_binary_knapsack.py` | Knapsack with logical constraints | 14 |
| `ex2_1_staff_covering.py` | Staff coverage | 413 |
| `ex4_aircraft_landing.py` | Single runway, `airland1` | 700 |
