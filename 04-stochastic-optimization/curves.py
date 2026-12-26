"""Extract epoch series from the three recorded optimization paths."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def series(source, output):
    records = json.loads(source.read_text())
    cols = {}
    for name, row in records.items():
        train = np.asarray(row["train_accs"])
        val = np.asarray(row["val_accs"])
        best = int(val.argmax())
        assert best+1 == row["best_epoch"] and val[best] == row["final_val_acc"]
        assert len(val)-best-1 == 11
        np.testing.assert_allclose(np.cumsum(np.add(row["train_times"], row["eval_times"])),
                                   row["total_times"])
        np.testing.assert_allclose(row["ce_losses"], row["obj_losses"])
        cols[name+"CE"] = row["ce_losses"]
        cols[name+"Train"] = train
        cols[name+"Val"] = val
        cols[name+"Diff"] = train-val
        cols[name+"Time"] = row["total_times"]
        cols[name+"Norm"] = row["grad_norms"]
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["Epoch", *cols])
        for j in range(max(map(len, cols.values()))):
            writer.writerow([j+1, *(f"{a[j]:.9g}" if j < len(a) else "nan"
                                   for a in cols.values())])


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "results"
    args = argparse.ArgumentParser()
    args.add_argument("--source", type=Path, default=root/"training_results_20260125_130540.json")
    series(args.parse_args().source, root/"curves.csv")
