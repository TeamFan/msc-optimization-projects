# Risk-sensitive portfolios in a Markov market

[Read PDF](https://teamfan.github.io/msc-optimization-projects/risk-sensitive-portfolios.pdf) · [GitHub](report/risk_sensitive_portfolio_report.pdf) · [LaTeX](report/risk_sensitive_portfolio_report.tex) · [Policy and growth rates](results/risk_sensitive_sweep.csv)

An investor observes a bull, neutral or bear regime before allocating
wealth between a safe and a risky asset. The monthly safe log-return
is 0.2%. A nine-point Gauss–Hermite rule approximates the
next regime's risky return. The investor chooses a risky weight between
0 and 1.5.

The [portfolio program](risk_sensitive_portfolio.py) solves the ergodic
Bellman equation by relative value iteration. At γ = 0 the objective
is expected log growth. Positive γ penalizes risk and negative γ rewards it.

| Risk parameter γ | −4 | −1 | 0 | 1 | 4 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Risky weight in the neutral regime | 1.50 | 1.50 | 0.98 | 0.64 | 0.31 | 0.10 |
| Annualized criterion (12ρ, %) | 13.1 | 9.3 | 8.2 | 7.5 | 6.0 | 3.6 |

The optimal risky weight is zero in the bear regime throughout the
13-point sweep. A Perron eigenvalue calculation checks each policy's
growth rate. Maximizing the Bellman update over the continuous interval
bounds the monthly cost of the allocation grid by 1.82 × 10⁻⁷ on the
nine-point return support.

The nine-point support admits borrowing. A continuous lognormal
return can lead to nonpositive wealth at any risky weight above one.
Restricting weights to [0, 1] gives 6.67% annual log growth at γ = 0,
compared with 8.21% when borrowing is allowed. The unlevered grid
policies agree at nine and 33 quadrature nodes.

## Reproduction

Run the commands from the course directory. The [average-reward examples](mdp_average_reward.py)
compare relative value iteration and policy iteration, including a
periodic chain where the iteration oscillates. The portfolio sweep
also checks the risk-neutral solution on a path of 200,000 steps.
Both programs accept `--no-plot` for numerical results with NumPy alone.

```bash
python mdp_average_reward.py
python risk_sensitive_portfolio.py
latexmk -cd -pdf report/risk_sensitive_portfolio_report.tex
```
