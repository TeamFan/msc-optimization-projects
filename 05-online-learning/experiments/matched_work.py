"""Use the same number of training-example gradients across batch sizes."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from online_experiments import RunConfig, build_core_problems, run_configuration


BASE = Path(__file__).resolve().parents[1]/"results"


def compare():
    problems = build_core_problems()
    pilots = pd.read_csv(BASE/"stochastic_summary.csv")
    pilots = pilots[~pilots.is_reference]
    lower = pd.read_csv(BASE/"bounds.csv").set_index("problem").lower
    choices = (pilots[pilots.noise_mode == "none"]
               .groupby(["problem", "algorithm", "batch_size", "base_scale",
                         "beta_name"], as_index=False).final_train_objective.mean())
    best = choices.groupby(["problem", "algorithm", "batch_size"]).final_train_objective.idxmin()
    for r in choices.loc[best].itertuples():
        problem = problems[r.problem]
        budget = 32 * problem.n_train
        assert budget % r.batch_size == 0
        pilot_noise = pilots[(pilots.problem == r.problem) & (pilots.noise_mode == "gaussian")]
        sigma = pilot_noise.noise_scale.unique()
        assert len(sigma) == 1
        cfg = RunConfig(stage="matched", study="matched", problem_name=r.problem,
                        algorithm=r.algorithm, geometry="euclidean", beta_name=r.beta_name,
                        gamma_name="c/sqrt(t)" if r.algorithm == "projected_subgradient" else "1",
                        base_scale=r.base_scale, horizon=budget//r.batch_size,
                        batch_size=r.batch_size, seed=101)
        # The full-batch path has no random draws.
        seeds = [101] if r.batch_size == problem.n_train else range(101, 121)
        for mode in (["none", "gaussian"] if r.batch_size == 32 else ["none"]):
            for seed in seeds:
                trial = replace(cfg, seed=seed, noise_mode=mode,
                                noise_scale=sigma[0] if mode == "gaussian" else 0.)
                if seed == 101:
                    check = replace(trial, horizon=37)
                    full, _ = run_configuration(problem, check)
                    last, _ = run_configuration(problem, check, endpoint_only=True)
                    assert full["final_train_objective"] == last["final_train_objective"]
                output, _ = run_configuration(problem, trial, endpoint_only=True)
                value = output["final_train_objective"]
                yield dict(problem=r.problem, algorithm=r.algorithm, batch=r.batch_size,
                           steps=cfg.horizon, noise=mode, seed=seed, beta=cfg.beta_name,
                           scale=cfg.base_scale, objective=value, gap_upper=value-lower[r.problem],
                           accuracy=output["final_test_accuracy"])


if __name__ == "__main__":
    rows = pd.DataFrame(compare())
    rows.to_csv(BASE/"matched_work.csv", index=False)
    print(rows.groupby(["problem", "algorithm", "batch", "noise"]).gap_upper.agg(["mean", "std"]))
