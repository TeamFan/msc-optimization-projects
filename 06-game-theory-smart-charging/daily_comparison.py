"""Compare immediate and coordinated charging on a common fleet across dates."""
import contextlib
import csv
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import smart_charging as sc
from dispatch_scores import stack


def sample():
    with Path("data/ev_scenarios.csv").open() as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    ids = np.random.default_rng(42).choice(len(rows), sc.DEFAULT_SIM_FLEET_SIZE,
                                          replace=False)
    return [rows[i] for i in ids]


def loads():
    for path in sorted(Path("data").glob("eCO2mix_*.csv")):
        with path.open() as f:
            series = list(csv.DictReader(f, delimiter=";"))
        T = sc.TIME_SLOTS_PER_DAY
        for start in range(0, len(series), T):
            day = series[start:start + T]
            date = day[0]["date"][:10]
            assert [r["date"] for r in day] == [
                f"{date} {i//2:02d}:{30*(i%2):02d}:00" for i in range(T)]
            yield date, np.array([float(r["forecast_day-1"]) for r in day])


def linear_gap(ev, profiles, load, scale, ctx):
    """Bound the daily course-score gap in tonnes by minimizing a supporting plane."""
    idx = np.searchsorted(ctx["p_hat"][1:-1], load, side="right")
    rate = np.asarray(ctx["cumulative_rates"])[idx]
    residual = 0.
    for row, x in zip(ev, profiles):
        slots = sc._available_slots(row["time_slot_arr"], row["time_slot_dep"])
        assert set(np.flatnonzero(x) + 1) <= set(slots)
        target = float(row["energy_need (kWh)"])/sc.SLOT_HOURS
        assert abs(x.sum() - target) < 1e-8 and 0 <= x.min() <= x.max() <= sc.EV_MAX_POWER_KW
        prices = np.sort(rate[np.asarray(slots) - 1])
        cap = sc.EV_MAX_POWER_KW
        best = np.clip(target - cap*np.arange(len(slots)), 0, cap)
        residual += max(float(rate @ x - prices @ best), 0.)
    return residual*sc.SLOT_HOURS*scale/1e6


def compare(item):
    date, base = item
    ev = sample()
    ctx = sc.get_model_context()
    scale = sc.FLEET_SIZE/len(ev)
    pc = [sc.policy_plug_and_charge(r) for r in ev]
    with contextlib.redirect_stdout(io.StringIO()):
        brd, history = sc.brd_coordination(ev, base, scale, max_k=10)
    row = dict(date=date, sweeps=len(history), squared_move_kw2=history[-1])
    for name, profiles in (("pc", pc), ("brd", brd)):
        load = sc.total_load_mw(base, profiles, scale)
        row[name+"_course_t"] = sc.calculate_co2_scores(base, profiles, scale, ctx)/1e6
        row[name+"_plant_t"], row[name+"_backup_mwh"] = stack(load, ctx)
    row["course_gap_bound_t"] = linear_gap(ev, brd, load, scale, ctx)
    return row


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = sorted(pool.map(compare, loads()), key=lambda r: r["date"])
    assert len(set(r["date"] for r in rows)) == len(rows)
    with Path("results/daily_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
