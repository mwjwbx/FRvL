#!/usr/bin/env python3
"""Generate a small long-duration 1D viscous Burgers held-out file.

The archived base generator is empty, so this script
records the numerical procedure used for the paper-only long-duration tests.
It writes the same HDF5 keys as the existing converted files: u, x_coord,
t_coord, and mu.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def initial_condition(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = np.zeros_like(x)
    for k in range(1, 6):
        amp = rng.normal(scale=0.25 / k)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        u += amp * np.sin(k * np.pi * (x + 1.0) + phase)
    u += 0.45 * np.sin(np.pi * (x + 1.0))
    return u.astype(np.float64)


def solve_burgers_periodic(
    u0: np.ndarray, nu: float, output_dt: float, internal_dt: float, n_steps: int, dx: float
) -> np.ndarray:
    """Pseudo-spectral semi-implicit solver on the periodic interval [-1, 1)."""
    u = u0.copy()
    nx = u0.size
    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    dealias = np.abs(k) <= (2.0 / 3.0) * np.max(np.abs(k))
    out = np.empty((u0.size, n_steps + 1), dtype=np.float32)
    out[:, 0] = u.astype(np.float32)
    substeps = max(1, int(round(output_dt / internal_dt)))
    dt = output_dt / substeps
    u_hat = np.fft.fft(u)
    for n in range(1, n_steps + 1):
        for _ in range(substeps):
            u = np.fft.ifft(u_hat).real
            flux_hat = np.fft.fft(0.5 * u * u)
            flux_hat[~dealias] = 0.0
            rhs = u_hat - dt * (1j * k) * flux_hat
            u_hat = rhs / (1.0 + dt * nu * k * k)
            u_hat[~dealias] = 0.0
        u = np.fft.ifft(u_hat).real
        if not np.isfinite(u).all():
            raise FloatingPointError(f"Non-finite Burgers state at output step {n}")
        out[:, n] = u.astype(np.float32)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="data/test/paper_references/long_data/burgers1d/1D_Burgers_Nu0.001_long_converted.h5",
    )
    parser.add_argument("--num_samples", type=int, default=2)
    parser.add_argument("--nx", type=int, default=1024)
    parser.add_argument("--time_end", type=float, default=4.02)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--internal_dt", type=float, default=0.0005)
    parser.add_argument("--nu", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=20260507)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    x = np.linspace(-1.0 + 1.0 / args.nx, 1.0 - 1.0 / args.nx, args.nx, dtype=np.float32)
    n_steps = int(round(args.time_end / args.dt))
    t = np.linspace(0.0, args.time_end, n_steps + 1, dtype=np.float32)
    dx = 2.0 / args.nx
    rng = np.random.default_rng(args.seed)
    data = np.empty((args.num_samples, args.nx, n_steps + 1), dtype=np.float32)
    for i in range(args.num_samples):
        u0 = initial_condition(x.astype(np.float64), rng)
        data[i] = solve_burgers_periodic(u0, args.nu, args.dt, args.internal_dt, n_steps, dx)
    with h5py.File(output, "w") as f:
        f.create_dataset("u", data=data, compression="gzip")
        f.create_dataset("x_coord", data=x)
        f.create_dataset("t_coord", data=t)
        f.create_dataset("mu", data=np.full(args.num_samples, args.nu, dtype=np.float32))
    print(f"Wrote {output} with u shape {data.shape}, t=[0,{args.time_end}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
