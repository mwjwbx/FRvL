"""Fourier physical consistency for Table 8, using archived 64 x 64 vorticity models."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from .archive import INDEX, fetch
from .autoencoder import FunctionAutoencoder2D
from .check_models import load_model
from .sparse import META


def balance(omega, force, dt=.502):
    """Mean trapezoidal imbalance on the Fourier disk |k| <= 5, including the mean."""
    if omega.ndim != 3 or omega.shape[1:] != (32, 32) or len(omega) < 2:
        raise ValueError("Expected two or more consecutive 32 x 32 fields")
    if force.shape != (64, 64) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Supply a 64 x 64 forcing field and a positive time spacing")
    n = 32
    k = 2 * torch.pi * torch.fft.fftfreq(n, d=1/n, device=omega.device)
    kx, ky = k[:, None], k[None, :]
    lap = kx**2 + ky**2
    wt = torch.fft.fft2(omega)
    psi = wt / lap.clamp_min(1.)
    u = torch.fft.ifft2(1j * ky * psi).real
    v = torch.fft.ifft2(-1j * kx * psi).real
    adv = 1j * (kx * torch.fft.fft2(u * omega) + ky * torch.fft.fft2(v * omega))
    forcing = torch.as_tensor(force, device=omega.device)[::2, ::2].contiguous()
    rhs = torch.fft.fft2(forcing) - .0001 * lap * wt - adv
    imbalance = (wt[1:] - wt[:-1]) / dt - .5 * (rhs[1:] + rhs[:-1])
    error = (imbalance.abs() / n**2).square()
    return (error * (lap <= (2 * torch.pi * 5)**2)).sum((-1, -2)).mean()


def field(z, decoder, frames):
    x = torch.arange(32, device=z.device, dtype=z.dtype) * 2 / 63
    t = torch.tensor(frames, device=z.device, dtype=z.dtype) / 15
    tt, xx, yy = torch.meshgrid(t, x, x, indexing="ij")
    coords = torch.stack((xx, yy, tt), dim=-1).reshape(1, -1, 3)
    return decoder(z, coords, None)["u"].reshape(-1, 32, 32)


def physical_loss(z, previous, decoder, force, dt):
    """Average the seven interior steps as one group and the interface as another."""
    new = field(z, decoder, range(8, 16))
    interior = balance(new, force, dt)
    if previous is None:
        return interior
    left = field(previous.detach(), decoder, [15])
    right = field(z, decoder, [8])
    interface = balance(torch.cat([left, right]), force, dt)
    return (interface + interior) / 2


def table_mask(protocol):
    """Select 1% before completing the 17-frame history, or two layers on every edge."""
    mask = np.zeros((64, 64, 67), dtype=bool)
    if protocol == "random":
        ids = np.random.RandomState(42).choice(mask.size, int(.01 * mask.size), replace=False)
        mask.flat[ids] = True
    elif protocol == "boundary":
        mask[:2] = mask[-2:] = mask[:, :2] = mask[:, -2:] = True
    else:
        raise ValueError("Choose random or boundary")
    mask[..., :17] = True
    return mask


def models(directory, device):
    weights = fetch(INDEX["kol2d-autoencoder"], directory, offline=True)
    ae = FunctionAutoencoder2D(META["kol2d"])
    ae.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    fetch(INDEX["conditional-kol2d"], directory, offline=True)
    fm = load_model("conditional-kol2d", directory)
    return ae.eval().requires_grad_(False).to(device), fm.to(device)


def reconstruct(ae, fm, observed, force, weight=.1, dt=.502, steps=40, iterations=28, seed=42):
    """Only the masked physical measurements and known forcing enter the sampler."""
    if observed.shape != (64, 64, 67) or not np.isfinite(observed[..., :17]).all():
        raise ValueError("Expected [64,64,67] with 17 complete history frames")
    if np.isinf(observed).any() or force.shape != (64, 64) or not np.isfinite(force).all():
        raise ValueError("Use NaN for missing values and a finite [64,64] forcing")
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(weight) or weight < 0:
        raise ValueError("Require positive dt and a nonnegative physical weight")
    if min(steps, iterations) < 1:
        raise ValueError("Both sampling budgets must be positive")

    def decoder(z, coords_u=None, coords_f=None):
        return {} if coords_u is None else {"u": ae.decode(z, coords_u)}

    device = next(fm.parameters()).device
    torch.manual_seed(seed)
    result = fm.long_sequence_guided_sample(
        latent_shape=[256, 128], decoder=decoder, encoder=ae.encoder,
        obs_data={"u": torch.tensor(observed[None], device=device, dtype=torch.float32)},
        window_phys_time=16*dt, stride_phys_time=8*dt, spatial_resolution=(64, 64),
        obs_phys_time_range=[0., dt*66], steps=steps, phase2_steps=steps,
        max_opt_iter=iterations, stitch_weight=5., obs_weight=1.,
        phase1_mode="cond_guide_gen", phase2_mode="cond_guide_gen",
        generation_paradigm="sequential", max_parallel_phase_chunks=1,
        overlap_frames_phase1=8, overlap_frames_phase2=8,
        physics_loss_weight=weight, dynamic_physics_weight=False,
        physics_config=dict(type="kolmogorov_fourier", pde="kol2d",
                            forcing_field=torch.as_tensor(force, device=device),
                            spatial_range=[[0., 1.], [0., 1.]], dt=dt))
    pred = torch.as_tensor(result["u"]).detach().cpu().numpy().squeeze()
    if pred.shape != observed.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid reconstructed vorticity")
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ with observed [64,64,67] and force [64,64]")
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--physics", type=float, default=.1)
    parser.add_argument("--dt", type=float, default=.502)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--iterations", type=int, default=28)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    with np.load(args.input, allow_pickle=False) as data:
        obs, force = data["observed"], data["force"]
    ae, fm = models(args.weights, args.device)
    pred = reconstruct(ae, fm, obs, force, args.physics, args.dt, args.steps, args.iterations)
    with args.output.open("xb") as stream:
        np.save(stream, pred)


if __name__ == "__main__":
    main()
