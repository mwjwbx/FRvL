"""Check every forecast array and summarize the prespecified paired comparisons."""

import argparse
import csv
from pathlib import Path

import numpy as np

CASES = range(20261231, 20261239)
WEIGHTS = (0.0, 0.2, 0.02, 0.005)


def scores(root, case):
    path = root / str(case)
    with (path / "scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(WEIGHTS) or {float(r["weight"]) for r in rows} != set(WEIGHTS):
        raise ValueError(f"Missing or duplicate arm in {case}")
    if len({r["rng"] for r in rows}) != 1:
        raise ValueError(f"Shared generator mismatch in {case}")
    if len({r["device"] for r in rows}) != 1:
        raise ValueError(f"Paired devices differ in {case}")
    with np.load(path / "forecast.npz", allow_pickle=False) as data:
        truth = data["truth"].astype(np.float64)
        if truth.shape != (1024, 50) or data["prefix"].shape != (1024, 16):
            raise ValueError(f"Unexpected data shape in {case}")
        result = {}
        for row in rows:
            settings = [
                int(row[k]) for k in ("case", "seed", "cutoff", "horizon", "steps", "iterations")
            ]
            if settings != [case, 42, 200, 50, 40, 30]:
                raise ValueError(f"Unexpected settings in {case}")
            weight = float(row["weight"])
            pred = data[f"pred_{weight:g}"]
            if (
                pred.shape != truth.shape
                or not np.isfinite(pred).all()
                or not np.isfinite(truth).all()
            ):
                raise ValueError(f"Invalid prediction or reference in {case}")
            err = pred - truth
            pair = [
                np.linalg.norm(err) / np.linalg.norm(truth),
                np.linalg.norm(err[:, -1]) / np.linalg.norm(truth[:, -1]),
            ]
            np.testing.assert_allclose(
                pair, [float(row[k]) for k in ("rel_l2", "last_frame")], rtol=2e-6
            )
            result[weight] = pair
    return np.array([result[w] for w in WEIGHTS]), rows[0]["device"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    pairs, devices = zip(*(scores(root, case) for case in CASES))
    if len(set(devices)) != 1:
        raise ValueError("Use one device type across all cases")
    values = np.stack(pairs)
    resamples = np.random.default_rng(42).integers(0, len(CASES), size=(50000, len(CASES)))
    for j, label in enumerate(("forecast", "last_frame")):
        grid = values[:, :, j]
        with (root / f"{label}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case", *[f"weight_{w:g}" for w in WEIGHTS]])
            writer.writerows([case, *row] for case, row in zip(CASES, grid))
        print(f"{label} mean control {grid[:, 0].mean():.6f}")
        for i, w in enumerate(WEIGHTS[1:], 1):
            delta = grid[:, i] - grid[:, 0]
            pct = 100 * delta.mean() / grid[:, 0].mean()
            changes = 100 * delta[resamples].mean(axis=1) / grid[resamples, 0].mean(axis=1)
            lo, hi = np.quantile(changes, [0.025, 0.975])
            print(
                f"  {w:g} mean {grid[:,i].mean():.6f} change {pct:+.2f}% "
                f"improved {sum(delta < 0)}/{len(delta)} "
                f"95% paired bootstrap interval [{lo:+.2f}%, {hi:+.2f}%]"
            )


if __name__ == "__main__":
    main()
