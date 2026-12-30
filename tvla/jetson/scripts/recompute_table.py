#!/usr/bin/env python3
"""Table 3: leakage tests from the power traces in ../logs, or from one new file (--traces).

t     Welch's t of the mean power (Orin NX) or of the energy of the GPU rail (Thor)
acc   accuracy of a linear discriminant on the energy (Orin NX) or on the traces of two rails (Thor), five-fold
      cross-validation
"""

import argparse
import sys
from pathlib import Path

import numpy as np

LOGS = Path(__file__).resolve().parents[1] / "logs"
ROWS = (  # traces, printed values: plaintext t, acc, Carnevale-SW (AES) t, acc
    ("orin/cnn_two_images", "54.94", "96.1", "-2.11", "50.9"),
    ("orin/resnet20_two_images", "8.71", "64.5", "-0.32", "48.1"),
    ("orin/bert_two_reviews", "11.08", "65.2", "-0.11", "49.2"),
    ("thor/qwen3-0.6b_two_prompts", "51.23", "97.9", "0.01", "48.6"),
    ("thor/qwen3-8b_two_prompts", "45.07", "96.1", "-0.27", "48.8"),
    ("orin/cnn_1_vs_other_digits", "29.51", "86.9", "0.82", "48.9"),
    ("orin/resnet20_airplane_vs_frog", "5.00", "58.3", "-0.26", "49.7"),
    ("orin/bert_length_8_vs_28", "14.10", "68.0", "0.23", "46.9"),
    ("orin/bert_length_4_vs_45", "23.18", "79.2", "-0.02", "50.6"),
    ("thor/qwen3-8b_review_vs_math", "9.79", "77.2", "-1.03", "52.2"),
)


def welch(x, y):
    a, b = x[y == 0], x[y == 1]
    return (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def folds_by_input(y, inputs, k=5):
    """all traces of an input go to the same fold; the classes are balanced over the folds"""
    names, index = np.unique(inputs, return_inverse=True)
    count = np.zeros((len(names), 2))
    np.add.at(count, (index, y), 1)
    total = np.bincount(y, minlength=2).astype(float)
    load, fold = np.zeros((k, 2)), np.empty(len(names), int)
    for i in np.argsort(-count.std(1), kind="stable"):
        best, best_spread, best_size = None, None, None
        for f in range(k):
            trial = load.copy()
            trial[f] += count[i]
            spread, size = (trial / total).std(0).mean(), load[f].sum()
            if best is None or spread < best_spread or np.isclose(spread, best_spread) and size < best_size:
                best, best_spread, best_size = f, spread, size
        load[best] += count[i]
        fold[i] = best
    return fold[index]


def folds(y, inputs, block):
    if min(len(np.unique(inputs[y == c])) for c in (0, 1)) >= 2:
        order, fold = np.argsort(block, kind="stable"), np.empty(len(y), int)
        fold[order] = folds_by_input(y[order], inputs[order])
        return fold
    parts = np.array_split(np.unique(block), 5)  # two fixed inputs: consecutive blocks of traces
    return sum(i * np.isin(block, part) for i, part in enumerate(parts))


def threshold(x_train, y_train, x):
    a, b = (x_train[y_train == c].mean() for c in (0, 1))
    return ((x - (a + b) / 2) * (b - a) > 0).astype(int)


def shrunk_covariance(x):
    """Ledoit-Wolf"""
    n, p = x.shape
    scale = x.std(0)
    scale = np.where(scale == 0, 1, scale)
    z = (x - x.mean(0)) / scale
    s = z.T @ z / n
    mu = np.trace(s) / p
    delta = ((s - mu * np.eye(p)) ** 2).sum() / p
    beta = min((((z**2).T @ (z**2)).sum() / n - (s**2).sum()) / (n * p), delta)
    a = 0.0 if beta == 0 else beta / delta
    return ((1 - a) * s + a * mu * np.eye(p)) * np.outer(scale, scale)


def discriminant(x_train, y_train, x):
    mean, scale = x_train.mean(0), x_train.std(0)
    scale = np.where(scale == 0, 1, scale)
    a, b = (x_train - mean) / scale, (x - mean) / scale
    share = np.bincount(y_train, minlength=2) / len(y_train)
    centers = np.stack([a[y_train == c].mean(0) for c in (0, 1)])
    covariance = sum(share[c] * shrunk_covariance(a[y_train == c]) for c in (0, 1))
    w = np.linalg.lstsq(covariance, centers.T, rcond=None)[0].T
    return (b @ w.T - 0.5 * np.einsum("ij,ij->i", centers, w)).argmax(1)


def features(watt, energy):
    """power over time, energy, standard deviation, and skewness of one rail"""
    watt = watt.astype(float)
    c = watt - watt.mean(1, keepdims=True)
    std = np.sqrt((c**2).mean(1))
    skew = np.where(std > 1e-12, (c**3).mean(1) / np.where(std > 1e-12, std, 1) ** 3, 0)
    return np.column_stack([watt, energy, watt.std(1), skew])


def evaluate(path, masked):
    d = np.load(path)
    if "plain_cls" in d:  # Orin NX
        arm = "masked" if masked else "plain"
        y, x = d[f"{arm}_cls"].astype(int), d[f"{arm}_mean_mw"]
        fold = folds(y, d[f"{arm}_input_id"], np.arange(len(y)))
        inputs, classify = d[f"{arm}_energy_mj"], threshold
    else:
        m = d["masked"] == masked
        y, x = d["cls"][m].astype(int), d["gpu_energy_mj"][m]
        fold = folds(y, d["prompt_id"][m], d["block"][m])
        inputs, classify = (
            np.hstack([features(d[f"{rail}_w"][m], d[f"{rail}_energy_mj"][m]) for rail in ("gpu", "vin")]),
            discriminant,
        )
    guess = np.empty(len(y), int)
    for f in range(5):
        test = fold == f
        if test.any():
            guess[test] = classify(inputs[~test], y[~test], inputs[test])
    return len(y), welch(x, y), 100 * (guess == y).mean()


def row(name, path):
    n, *plain = evaluate(path, 0)
    _, *masked = evaluate(path, 1)
    return (*plain, *masked), f"{name:32s}{n:7d}{plain[0]:13.2f}{plain[1]:7.1f}%{masked[0]:10.2f}{masked[1]:7.1f}%"


def main():
    p = argparse.ArgumentParser(description="Table 3: leakage tests from power traces")
    p.add_argument("--traces", type=Path, help="file of tvla/capture.py (default: the traces of the paper)")
    traces = p.parse_args().traces
    print(f"{'':32s}{'traces':>7s}{'plaintext t':>13s}{'acc':>8s}{'masked t':>10s}{'acc':>8s}")
    if traces:
        print(row(traces.stem, traces)[1])
        return 0
    bad = 0
    for name, *paper in ROWS:
        values, line = row(name, LOGS / f"{name}.npz")
        ok = [abs(v - float(p)) <= limit for v, p, limit in zip(values, paper, (0.00501, 0.0501) * 2)]
        bad += ok.count(False)
        print(line, "  OK" if all(ok) else "  paper: " + " ".join(paper))
    print("cells that differ from the table:", bad)
    return bad > 0


if __name__ == "__main__":
    sys.exit(main())
