"""Paired, blind Burgers forecasts from the last 16 frames of known history."""

import argparse
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from datasets.burgers_long import initial_condition, solve_burgers_periodic
from .demo import META, load_models

CONTEXT = 16
DT = 0.01


def observation(prefix, horizon):
    if prefix.shape != (1024, CONTEXT) or not np.isfinite(prefix).all():
        raise ValueError("Expected a finite 16-frame prefix on the 1024-point grid")
    obs = np.full((1, 1024, CONTEXT + horizon), np.nan, dtype=np.float32)
    obs[0, :, :CONTEXT] = (prefix - META["norm"]["mean"]) / META["norm"]["std"]
    return torch.from_numpy(obs)


def forecast(models, prefix, args, weight):
    ae, _, flow = models
    obs = observation(prefix, args.horizon)
    torch.manual_seed(args.seed)
    # Sampling control volumes must not shift future latent or overlap draws.
    volumes = torch.Generator(device=args.device).manual_seed(args.seed + 1000000)
    start = volumes.get_state()

    def decoder(z, coords_u=None, coords_f=None):
        if coords_u is None:
            return {}
        return {"u": ae.decode(z, coords_u).squeeze(-1)}

    result = flow.long_sequence_guided_sample(
        latent_shape=[64, 128],
        decoder=decoder,
        encoder=ae.encoder,
        obs_data={"u": obs},
        window_phys_time=0.16,
        stride_phys_time=0.12,
        spatial_resolution=1024,
        obs_phys_time_range=[0.0, DT * (obs.shape[-1] - 1)],
        steps=args.steps,
        phase2_steps=args.steps,
        max_opt_iter=args.iterations,
        stitch_weight=5.0,
        phase1_mode="cond_guide_gen",
        phase2_mode="cond_guide_gen",
        overlap_frames_phase1=4,
        overlap_frames_phase2=4,
        physics_loss_weight=weight,
        dynamic_physics_weight=False,
        normalization_params=META["norm"],
        physics_config=dict(
            type="dfvm",
            dfvm_sample_mode="random",
            generator=volumes,
            nu=0.001,
            gauss_point=2,
            h=0.01,
            tau=0.25,
            num_physics_pts=32,
            num_physics_pts_intra=32,
            num_physics_pts_cross=16,
            dfvm_cross_ratio=1.0,
            dfvm_intra_ratio=1.0,
            spatial_range=[[-1.0, 1.0]],
        ),
    )
    if torch.equal(start, volumes.get_state()) != (weight == 0):
        raise RuntimeError("Unexpected control-volume sampling status")
    rng = torch.get_rng_state() if args.device == "cpu" else torch.cuda.get_rng_state()
    state = hashlib.sha256(rng.cpu().numpy().tobytes()).hexdigest()
    u = torch.as_tensor(result["u"]).detach().cpu().numpy().squeeze()
    if u.shape != obs.shape[1:] or not np.isfinite(u).all():
        raise ValueError("Invalid prediction")
    return u[:, CONTEXT:] * META["norm"]["std"] + META["norm"]["mean"], state


def relative(pred, truth):
    return float(np.linalg.norm(pred - truth) / np.linalg.norm(truth))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default="weights")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--case", type=int, default=20261230)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cutoff", type=int, default=200)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--physics", type=float, nargs="+", default=[0.2])
    args = p.parse_args()
    if args.cutoff < CONTEXT - 1 or min(args.horizon, args.steps, args.iterations) < 1:
        p.error("Invalid window or solver budget")
    if any(not np.isfinite(w) or w <= 0 for w in args.physics):
        p.error("Pass positive weights only. Zero is always evaluated first.")
    if len({f"{w:g}" for w in args.physics}) != len(args.physics):
        p.error("Use distinct weights with at most six significant digits")
    if any(k.startswith("PAPER_") for k in os.environ):
        p.error("Unset PAPER_* overrides for the controlled comparison")
    torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    x = (np.arange(1024) + 0.5) / 512 - 1
    u0 = initial_condition(x, np.random.default_rng(args.case))
    u = solve_burgers_periodic(u0, 0.001, DT, 0.0005, args.cutoff + args.horizon, 1 / 512)
    if not np.isfinite(u).all():
        raise ValueError("Nonfinite reference")
    split = args.cutoff + 1
    prefix = u[:, split - CONTEXT : split].copy()
    truth = u[:, split:]
    models = load_models(args.weights, args.device)
    args.output.mkdir(exist_ok=True, parents=True)
    arrays = dict(prefix=prefix, truth=truth)
    rows = []
    for weight in [0.0, *args.physics]:
        pred, state = forecast(models, prefix, args, weight)
        if weight == 0:
            shared = state
        if shared != state:
            raise RuntimeError("Shared random streams diverged")
        arrays[f"pred_{weight:g}"] = pred
        row = dict(
            device=args.device,
            case=args.case,
            seed=args.seed,
            cutoff=args.cutoff,
            horizon=args.horizon,
            steps=args.steps,
            iterations=args.iterations,
            weight=weight,
            rel_l2=relative(pred, truth),
            last_frame=relative(pred[:, -1], truth[:, -1]),
            rng=state,
        )
        print(row, flush=True)
        rows.append(row)
    np.savez_compressed(args.output / "forecast.npz", **arrays)
    with (args.output / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
