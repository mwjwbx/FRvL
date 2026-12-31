"""CPU check for training, reload, ECI and a fixed-weight Burgers physical correction."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from datasets.burgers import initial, solve_burgers_periodic
from .infer import predict
from .models import PROFILES, config
from .train import train


def check(path, name):
    cfg = config(name, tiny=True)
    frames = cfg["window"] + cfg["hop"]
    rng = np.random.default_rng(42)
    if name == "burgers":
        grid = (np.arange(64) + .5) / 32 - 1
        x = np.stack([solve_burgers_periodic(initial(grid, rng), .001, .01, .0002,
                                              frames - 1, 1/32) for _ in range(3)])
    else:
        # Shape and gradient checks only. These arrays are not flow solutions.
        shape = ([2] if name == "velocity" else []) + cfg["grid"] + [frames]
        x = rng.standard_normal([3] + shape).astype(np.float32)
    data, run = path / (name + ".npy"), path / name
    np.save(data, x[:2])
    train(argparse.Namespace(name=name, input=data, run=run, encoder="coordinate", tiny=True,
                             seed=42, train_only=True, device="cpu", queries=64, batch=1,
                             encode_chunk=1, epochs=2, batches=2))
    if cfg["branch"]:
        obs = np.where(rng.random(x[-1].shape) < .05, x[-1], np.nan)
        # Inference checks strict loading and equality of the frozen DiT weights.
        for parallel in [False, True]:
            physics = .1 if name == "burgers" and not parallel else 0.
            with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
                y = predict(run, obs, steps=2, iterations=2, physics=physics, parallel=parallel)
            if y.shape != obs.shape or not np.isfinite(y).all():
                raise RuntimeError(f"Invalid output for {name}")
    print(name, "passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Also run small 2D tensor checks")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        for name in PROFILES if args.all else ["burgers"]:
            check(Path(tmp), name)


if __name__ == "__main__":
    main()
