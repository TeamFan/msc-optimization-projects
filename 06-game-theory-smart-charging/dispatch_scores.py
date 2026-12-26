"""Score fixed charging profiles with cumulative and individual plant rates."""
import csv
from pathlib import Path

import numpy as np
import smart_charging as sc
from headroom import allocate


def stack(load, context):
    assets = context["assets"]
    rates = [a["co2_rate"] for a in assets]
    amount = np.clip(load[:, None]-context["p_hat"][:-1], 0, np.diff(context["p_hat"]))
    excess = np.maximum(0, load-context["p_hat"][-1])
    # Hypothetical backup supply at the last plant's rate.
    return (amount @ rates + excess*rates[-1]).sum()*sc.SLOT_HOURS/1000, excess.sum()*sc.SLOT_HOURS


def run(year, season):
    ev, base = sc.load_data(year=year, season=season, ev_limit=sc.DEFAULT_SIM_FLEET_SIZE)
    ctx = sc.get_model_context()
    scale = sc.FLEET_SIZE/len(ev)
    rng = np.random.default_rng(sc.OFF_PEAK_SEED)
    profiles = {"PC": [sc.policy_plug_and_charge(r) for r in ev],
                "OP": [sc.policy_off_peak(r, rng) for r in ev],
                "OP22": [sc.policy_off_peak_22(r) for r in ev],
                "BRD": sc.brd_coordination(ev, base, scale, ctx=ctx)[0]}
    flow, unmet = allocate(ev, base, scale, ctx)
    lower, _ = stack(base, ctx)
    if unmet < 1e-7:
        profiles["Plant"] = flow
    else:
        # Above the bioenergy segment, every MWh beyond nuclear headroom
        # costs at least the gas rate, including the backup segment.
        assert np.min(base) >= ctx["cumulative_capacity_until"]("Bioenergy")
        lower += .429*unmet
        profiles["Plant"] = profiles["BRD"]
    for name, x in profiles.items():
        x = np.asarray(x)
        np.testing.assert_allclose(x.sum(1)*sc.SLOT_HOURS,
                                   [float(r["energy_need (kWh)"]) for r in ev], atol=1e-7)
        assert x.min() >= 0 and x.max() <= sc.EV_MAX_POWER_KW+1e-9
        for row, r in zip(x, ev):
            slots = sc._available_slots(r["time_slot_arr"], r["time_slot_dep"])
            assert set(np.flatnonzero(row)+1) <= set(slots)
        load = sc.total_load_mw(base, x, scale)
        individual, excess = stack(load, ctx)
        score = sc.calculate_co2_scores(base, x, scale, ctx)/1e6
        if name == "Plant":
            np.testing.assert_allclose(individual, lower, rtol=0, atol=1e-6)
            assert excess < 1e-7
        yield [year, season, name, score, individual, excess, unmet, lower]


if __name__ == "__main__":
    rows = [row for y in (2019, 2020) for s in ("summer", "winter") for row in run(y, s)]
    with Path("results/dispatch_scores.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["year", "season", "policy", "cumulative_t", "individual_t", "backup_mwh", "free_shortfall_mwh", "lower_t"])
        writer.writerows(rows)
