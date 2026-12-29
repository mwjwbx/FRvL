"""Reconstruct a 2D vorticity sequence from a masked NPY using an archived conditional model."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .autoencoder import FunctionAutoencoder2D
from .archive import INDEX, fetch
from .check_models import load_model

META = json.loads(Path(__file__).with_name("fields.json").read_text())


def valid_cells(name, n):
    if name == "kol2d":
        return np.ones((n, n), dtype=bool)
    # Use the integer disk of the dataset generator.
    x, y = np.ogrid[:n, :n]
    return (x - int(0.2 * n)) ** 2 + (y - int(0.5 * n)) ** 2 > int(0.08 * n) ** 2


def infer(name, values, directory, device, steps, iterations):
    """Pass only observations to ECI. All missing samples must be NaN."""
    cfg = META[name]
    n = cfg["data"]["spatial_resolution"][0]
    w = cfg["data"]["window_size"]
    if values.ndim != 3 or values.shape[:2] != (n, n) or values.shape[-1] < w:
        raise ValueError(f"Expected a [{n},{n},T] tensor with T >= {w}")
    valid = valid_cells(name, n)
    obs = np.where(valid[..., None], values, np.nan).astype(np.float32)
    if np.isinf(obs).any() or not np.isfinite(obs).any():
        raise ValueError("Supply at least one finite measurement and use NaN for missing values")
    branch = "conditional-" + name
    prior = INDEX[INDEX[branch]["config"]["prior"]]["config"]
    model_name = prior["autoencoder"]
    weight = fetch(INDEX[model_name], directory, offline=True)
    ae = FunctionAutoencoder2D(cfg)
    ae.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    ae.eval().requires_grad_(False).to(device)
    fetch(INDEX[branch], directory, offline=True)
    flow = load_model(branch, directory).to(device)

    def decoder(z, coords_u=None, coords_f=None):
        if coords_u is None:
            return {}
        return {"u": ae.decode(z, coords_u).squeeze(-1)}

    dt = 0.5 if name == "kol2d" else 0.1
    hop = INDEX[branch]["config"]["model"]["forward_frames"]
    result = flow.long_sequence_guided_sample(
        latent_shape=prior["model"]["input_shape"],
        decoder=decoder,
        encoder=ae.encoder,
        obs_data={"u": torch.tensor(obs[None])},
        window_phys_time=w * dt,
        stride_phys_time=hop * dt,
        spatial_resolution=[n, n],
        obs_phys_time_range=[0.0, dt * (obs.shape[-1] - 1)],
        steps=steps,
        phase2_steps=steps,
        max_opt_iter=iterations,
        phase1_mode="cond_guide_gen",
        phase2_mode="cond_guide_gen",
        overlap_frames_phase1=w - hop,
        overlap_frames_phase2=w - hop,
        valid_spatial_mask=valid,
        physics_loss_weight=0.0,
        dynamic_physics_weight=False,
    )
    pred = torch.as_tensor(result["u"]).detach().cpu().numpy().squeeze()
    if pred.shape != values.shape or not np.isfinite(pred).all():
        raise ValueError("Unexpected prediction or nonfinite output")
    return pred


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["kol2d", "cylinder2d"])
    p.add_argument("input", type=Path, help="X,Y,T or N,X,Y,T vorticity in physical units")
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--frames", type=int, help="Default is one window")
    p.add_argument(
        "--fraction",
        type=float,
        help="Generate sparse samples from a complete input for evaluation",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--device", default="cpu")
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--output", type=Path, default=Path("sparse.npz"))
    a = p.parse_args()
    w = META[a.name]["data"]["window_size"]
    frames = w if a.frames is None else a.frames
    if min(a.sample, a.start) < 0 or min(a.steps, a.iterations) < 1 or frames < w:
        p.error("Check indices, window length and iteration counts.")
    torch.manual_seed(a.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    x = np.load(a.input, allow_pickle=False, mmap_mode="r")
    if x.ndim == 3:
        x = x[None]
    if x.ndim != 4 or a.sample >= len(x) or a.start + frames > x.shape[-1]:
        p.error("Input does not cover the requested trajectory and interval")
    u = x[a.sample, ..., a.start : a.start + frames]
    valid = valid_cells(a.name, len(u))
    if a.fraction is not None:
        if not 0 < a.fraction < 1 or not np.isfinite(u).all():
            p.error("Use a finite full input with a sampling fraction between zero and one")
        mask = np.random.default_rng(a.seed).random(u.shape) < a.fraction
    else:
        mask = np.isfinite(u)
        if np.isinf(u).any() or mask[valid].all():
            p.error("Mark missing values with NaN, or use --fraction for a complete field")
    mask &= valid[..., None]
    values = np.where(mask, u, np.nan)
    pred = infer(a.name, values, a.weights, a.device, a.steps, a.iterations)
    res = dict(observations=values, mask=mask, valid=valid, prediction=pred)
    if a.fraction is not None:
        missing = valid[..., None] & ~mask
        norm = np.linalg.norm(u[missing])
        if norm > 0:
            print(
                "Demo relative L2 at unobserved sites", np.linalg.norm((u - pred)[missing]) / norm
            )
        res["truth"] = u
    np.savez_compressed(a.output, **res)


if __name__ == "__main__":
    main()
