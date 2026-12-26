"""Fixed-budget, matched-seed comparison on the official MNIST split."""
import argparse
import csv
import gzip
import hashlib
import struct
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DIGESTS = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
RATES = {"SGD": np.sqrt(.1), "Adam": .001, "Adagrad": .1, "SVRG": np.sqrt(.1)}
SEEDS = range(42, 52)
PASSES = 30


def data(directory, split):
    def read(stem, shape):
        name = f"{split}-{stem}-ubyte.gz"
        blob = (directory/name).read_bytes()
        if hashlib.md5(blob, usedforsecurity=False).hexdigest() != DIGESTS[name]:
            raise ValueError(f"MNIST archive checksum mismatch for {name}")
        raw = gzip.decompress(blob)
        header = struct.pack(">"+"I"*(len(shape)+1), 2048+len(shape), *shape)
        if not raw.startswith(header):
            raise ValueError(f"Unexpected IDX header in {name}")
        return np.frombuffer(raw, dtype=np.uint8, offset=len(header)).reshape(shape)

    count = {"train": 60000, "t10k": 10000}[split]
    x = read("images-idx3", (count, 28, 28)).reshape(count, -1)
    y = read("labels-idx1", (count,))
    return x.astype(np.float32)/255, y


def residual(x, y, w):
    a = x @ w
    a -= a.max(1, keepdims=True)
    np.exp(a, out=a)
    a /= a.sum(1, keepdims=True)
    a[np.arange(len(y)), y] -= 1
    return a


def fit(x, y, seed, method, passes=PASSES, batch=64):
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1., 1., (x.shape[1], 10)).astype(x.dtype)/np.sqrt(x.shape[1]).astype(x.dtype)
    rate = x.dtype.type(RATES[method])
    m, v = np.zeros_like(w), np.zeros_like(w)
    total = np.zeros(w.shape, dtype=np.float64)
    count = step = 0
    epochs = passes // 2 if method == "SVRG" else passes
    for epoch in range(epochs):
        order = rng.permutation(len(y))
        if method == "SVRG":
            snapshot = residual(x, y, w)
            full = x.T @ snapshot / len(y)
        for start in range(0, len(y), batch):
            ix = order[start:start+batch]
            xb = x[ix]
            error = residual(xb, y[ix], w)
            if method == "SVRG":
                error -= snapshot[ix]
            grad = xb.T @ error / len(ix)
            if method == "SVRG":
                grad += full
            step += 1
            if method == "Adam":
                m = .9*m + .1*grad
                v = .999*v + .001*grad**2
                grad = (m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            elif method == "Adagrad":
                v += grad**2
                grad = grad/(np.sqrt(v)+1e-8)
            w -= rate*grad
            if epoch >= epochs // 2:
                total += w
                count += 1
    if not np.all(np.isfinite(w)):
        raise FloatingPointError(method)
    return {"last": w, "average": (total/count).astype(x.dtype)}


def evaluate(x, y, w):
    logits = (x @ w).astype(np.float64)
    correct = logits.argmax(axis=1) == y
    logits -= logits.max(axis=1, keepdims=True)
    loss = np.log(np.exp(logits).sum(1)) - logits[np.arange(len(y)), y]
    return correct, loss.mean()


def interval(delta, rng, draws=10000):
    """Resample seeds and test images independently, preserving each pairing."""
    s, n = delta.shape
    # Groups of images with the same difference vector are exchangeable.
    groups, freq = np.unique(delta.T, axis=0, return_counts=True)
    columns = rng.multinomial(n, freq/n, size=draws)
    rows = rng.multinomial(s, np.full(s, 1./s), size=draws)
    mean = ((columns @ groups)*rows).sum(1)/(n*s)
    return 100*np.quantile(mean, [.025, .975])


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(directory, out):
    x, y = data(directory, "train")
    models = {}
    for seed in SEEDS:
        for name in RATES:
            for rule, w in fit(x, y, seed, name).items():
                models[seed, name, rule] = w
        print("Completed seed", seed, flush=True)
    xt, yt = data(directory, "t10k")
    scores, hits = [], {}
    for (seed, name, rule), w in models.items():
        correct, loss = evaluate(xt, yt, w)
        hits.setdefault((name, rule), []).append(correct.astype(np.int8))
        scores.append(dict(seed=seed, method=name, output=rule, correct=correct.sum(),
                           test_accuracy_pct=100*correct.mean(), cross_entropy=loss))
    rng = np.random.default_rng(4231)
    comparisons = []
    contrasts = [((name, "average"), (name, "last")) for name in RATES]
    contrasts += [((name, rule), ("Adagrad", rule)) for name in RATES
                  if name != "Adagrad" for rule in ("last", "average")]
    for first, second in contrasts:
        d = np.array(hits[first]) - hits[second]
        left, right = interval(d, rng)
        comparisons.append(dict(first=" ".join(first), second=" ".join(second),
                                gain_pp=100*d.mean(), lower_pp=left, upper_pp=right))
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/"paired_mnist.csv", scores)
    write_csv(out/"paired_differences.csv", comparisons)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=ROOT/"data/MNIST/raw")
    cli.add_argument("--out", type=Path, default=ROOT/"results")
    args = cli.parse_args()
    run(args.raw, args.out)
