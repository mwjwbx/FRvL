"""Generate a PDEBench-style initial ensemble with the project's spectral solver."""

from pathlib import Path
import argparse
import numpy as np
from .burgers_long import solve_burgers_periodic


def initial(x, rng):
    k = rng.integers(1, 5, size=2)
    phase = rng.uniform(0, 2 * np.pi, 2)
    amplitude = rng.random(2) * rng.choice([-1.0, 1.0], size=2)
    u = amplitude @ np.sin(np.pi * k[:, None] * x + phase[:, None])
    if rng.random() < 0.1:
        u = np.abs(u)
    if rng.random() < 0.1:
        u *= 0.5 * (np.tanh(10 * (x + 0.5)) - np.tanh(10 * (x - 0.5)))
    return u


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("burgers.npy"))
    p.add_argument("--seed", type=int, default=2022)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--frames", type=int, default=201)
    args = p.parse_args()
    if min(args.samples, args.frames) < 1:
        p.error("Require positive counts")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(args.seed)
    x = (np.arange(1024) + 0.5) / 512 - 1
    out = np.lib.format.open_memmap(
        args.output, mode="w+", dtype="float32", shape=(args.samples, 1024, args.frames)
    )
    for i in range(args.samples):
        out[i] = solve_burgers_periodic(initial(x, rng), 0.001, 0.01, 0.0001, args.frames - 1, 1 / 512)
        out.flush()


if __name__ == "__main__":
    main()
