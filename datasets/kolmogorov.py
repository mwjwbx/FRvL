"""Periodic, forced 2D vorticity with an integrating-factor RK4 solver."""

import argparse
import math
from pathlib import Path
import numpy as np
import torch


def solve_kol_batch(
    w0: np.ndarray,
    force: np.ndarray,
    visc: float,
    t_end: float,
    n_frames: int,
    internal_dt: float,
    device: str,
) -> np.ndarray:
    import torch

    torch_device = torch.device(device)
    batch, n, _ = w0.shape
    dt_out = t_end / (n_frames - 1)
    substeps = max(1, int(round(dt_out / internal_dt)))
    dt = dt_out / substeps
    kmax = n // 2
    modes = torch.cat(
        (torch.arange(0, kmax, device=torch_device), torch.arange(-kmax, 0, device=torch_device))
    )
    ky = modes.repeat(n, 1)
    kx = ky.transpose(0, 1)
    lap = 4 * math.pi**2 * (kx**2 + ky**2)
    lap[0, 0] = 1.0
    lap_decay = lap.clone()
    lap_decay[0, 0] = 0.0
    linear = -visc * lap_decay
    E = torch.exp(linear * dt)
    Ehalf = torch.exp(linear * dt / 2)
    dealias = ((torch.abs(kx) <= (2 / 3) * kmax) & (torch.abs(ky) <= (2 / 3) * kmax)).float()
    wh = torch.fft.fftn(torch.from_numpy(w0).to(torch_device), dim=(-2, -1), norm="backward")
    fh = torch.fft.fftn(torch.from_numpy(force).to(torch_device), dim=(-2, -1), norm="backward")

    def nonlinear(current):
        psi = current / lap
        psi[:, 0, 0] = 0.0
        q = psi.clone()
        qr = q.real.clone()
        q.real = -2 * math.pi * ky * q.imag
        q.imag = 2 * math.pi * ky * qr
        q = torch.fft.ifftn(q, dim=(-2, -1), norm="backward").real
        v = psi.clone()
        vr = v.real.clone()
        v.real = 2 * math.pi * kx * v.imag
        v.imag = -2 * math.pi * kx * vr
        v = torch.fft.ifftn(v, dim=(-2, -1), norm="backward").real
        wx = current.clone()
        wr = wx.real.clone()
        wx.real = -2 * math.pi * kx * wx.imag
        wx.imag = 2 * math.pi * kx * wr
        wx = torch.fft.ifftn(wx, dim=(-2, -1), norm="backward").real
        wy = current.clone()
        wr = wy.real.clone()
        wy.real = -2 * math.pi * ky * wy.imag
        wy.imag = 2 * math.pi * ky * wr
        wy = torch.fft.ifftn(wy, dim=(-2, -1), norm="backward").real
        adv = torch.fft.fftn(q * wx + v * wy, dim=(-2, -1), norm="backward")
        return -adv * dealias + fh

    out = np.empty((batch, n, n, n_frames), dtype=np.float32)
    out[..., 0] = w0
    with torch.no_grad():
        for frame in range(1, n_frames):
            for _ in range(substeps):
                k1 = nonlinear(wh)
                k2 = nonlinear(Ehalf * (wh + 0.5 * dt * k1))
                k3 = nonlinear(Ehalf * wh + 0.5 * dt * k2)
                k4 = nonlinear(E * wh + dt * Ehalf * k3)
                wh = E * wh + (dt / 6) * (E * k1 + 2 * Ehalf * (k2 + k3) + k4)
            state = torch.fft.ifftn(wh, dim=(-2, -1), norm="backward").real
            if not torch.isfinite(state).all():
                raise FloatingPointError(f"Kolmogorov non-finite state at frame {frame}")
            out[..., frame] = state.cpu().numpy().astype(np.float32)
    return out


def initial_states(count, n, seed):
    modes = torch.fft.fftfreq(n, d=1 / n)
    norm2 = modes[:, None] ** 2 + modes[None, :] ** 2
    std = n**2 * np.sqrt(2.0) * 7**1.5 * (4 * np.pi**2 * norm2 + 49) ** (-1.25)
    std[0, 0] = 0
    noise = torch.randn(count, n, n, 2, generator=torch.Generator().manual_seed(seed))
    return torch.fft.ifft2(torch.view_as_complex(noise) * std).real.numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--duration", type=float, default=100.0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--output", type=Path, default=Path("kolmogorov.npy"))
    args = p.parse_args()
    if (
        args.size % 2
        or args.size < 8
        or min(args.samples, args.batch) < 1
        or args.frames < 2
        or args.duration <= 0
    ):
        p.error(
            "Use an even grid >= 8, positive sample count, batch size and duration, and at least two frames"
        )
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    n = args.size
    x = np.arange(n) / n
    f = (0.1 * np.sqrt(2) * np.sin(2 * np.pi * (x[:, None] + x[None, :]))).astype("float32")
    init = initial_states(args.samples, n, args.seed)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    out = np.lib.format.open_memmap(
        args.output, mode="w+", dtype="float32", shape=(args.samples, n, n, args.frames)
    )
    for j in range(0, args.samples, args.batch):
        out[j : j + args.batch] = solve_kol_batch(
            init[j : j + args.batch], f, 1.0e-4, args.duration, args.frames, 1.0e-3, args.device
        )
        out.flush()


if __name__ == "__main__":
    main()
