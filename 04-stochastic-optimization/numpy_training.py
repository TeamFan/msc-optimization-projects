"""Compute the grid and validation trajectories with NumPy on the CPU."""
import argparse
import json
from pathlib import Path

import numpy as np

from paired_mnist import ROOT, data, residual


def words(rng, size):
    return rng.randint(0, 2**32, size=size, dtype=np.uint32)


def permutation(rng, size):
    """Forward Fisher--Yates using the small-array CPU randperm convention."""
    result = list(range(size))
    choices = words(rng, size-1) % np.arange(size, 1, -1) + np.arange(size-1)
    for i, j in enumerate(choices.tolist()):
        result[i], result[j] = result[j], result[i]
    return np.asarray(result)


def initial_weights(stream):
    # A float32 uniform sample takes 24 random bits per weight.
    u = (words(stream, 7840) & 0xffffff)/2**24
    return ((u-.5)*np.float32(2/28)).reshape(10, 784).T.astype(np.float32)


def epoch_order(stream, n):
    words(stream, 2)                 # DataLoader iterator seed
    order = permutation(stream, n)
    words(stream, n-1)               # RandomSampler's empty remainder
    return order


def train(method, lr, alpha, epochs, arrays, init_rng, batch_rng, trace):
    x, y, val_x, val_y = arrays
    w = initial_weights(init_rng)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    step = 0
    log = []
    for epoch in range(epochs):
        correct = 0
        for ix in epoch_order(batch_rng, len(y)).reshape(-1, 64):
            xb, yb = x[ix], y[ix]
            if trace:
                correct += int(np.sum((xb @ w).argmax(axis=1) == yb))
            g = xb.T @ residual(xb, yb, w)/len(ix) + alpha*w
            step += 1
            if method == "Adam":
                m = .9*m + .1*g
                v = .999*v + .001*g*g
                g = (m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            if method == "Adagrad":
                v += g*g
                w -= (lr/(np.sqrt(v)+1e-8))*g
            else:
                w -= lr*g
        words(init_rng, 2)           # validation iterator seed
        if trace or epoch+1 == epochs:
            hits = int(np.sum((val_x @ w).argmax(axis=1) == val_y))
            log.append((correct, hits))
    if trace:
        words(init_rng, 2)           # restored checkpoint evaluation
    return np.array(log)


def compare(raw, stamp):
    x, y = data(raw, "train")
    ids = permutation(np.random.RandomState(42), len(y))
    a, b = ids[:48000], ids[48000:]
    arrays = x[a], y[a], x[b], y[b]
    init_rng, batch_rng = np.random.RandomState(42), np.random.RandomState(42)
    grid = json.loads((ROOT / f"results/tuning_history_{stamp}.json").read_text())
    fits = json.loads((ROOT / f"results/training_results_{stamp}.json").read_text())
    for method, stages in grid.items():
        for stage, candidates in stages.items():
            scores = []
            for row in candidates:
                log = train(method, row["lr"], row["alpha"], row["epochs"],
                            arrays, init_rng, batch_rng, False)
                count = log[-1, 1]
                scores.append(count)
                if count != round(120*row["val_acc"]):
                    print(method, stage, row['lr'], row['alpha'],
                          "recorded and computed validation counts",
                          round(120*row["val_acc"]), count)
            print(method, stage, "winning index", np.argmax(scores), "count", max(scores))
    for method, row in fits.items():
        log = train(method, row["lr"], row["alpha"], len(row["val_accs"]),
                    arrays, init_rng, batch_rng, True)
        reference = np.column_stack((row["train_accs"], row["val_accs"]))*[480, 120]
        diff = np.abs(log-np.rint(reference)).astype(int)
        print(method, "epochs", len(log), "largest count differences", diff.max(0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=ROOT/"data/MNIST/raw")
    cli.add_argument("--stamp", default="20260125_130540")
    args = cli.parse_args()
    compare(args.raw, args.stamp)
