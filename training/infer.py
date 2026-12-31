"""Apply the original window sampler to one scalar sequence trained with training.train."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from frvl.sparse import valid_cells
from .models import autoencoder, flow


# Physics gradients require second derivatives through decoder attention.
@torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
def predict(run, values, device="cpu", steps=10, iterations=100, physics=0., parallel=False):
    p = json.loads((run / "run.json").read_text())
    w, hop = p["window"], p["hop"]
    if not p["branch"]:
        raise ValueError("The velocity profile trains a marginal prior only")
    if list(values.shape[:-1]) != p["grid"] or values.shape[-1] < w:
        raise ValueError(f"Expected spatial axes {p['grid']} and at least {w} frames")
    if np.isinf(values).any() or min(steps, iterations) < 1:
        raise ValueError("Use NaN for unobserved entries and positive budgets")
    if not math.isfinite(physics) or physics < 0 or (physics and p["name"] != "burgers"):
        raise ValueError("The optional finite-volume term in this entry point is for Burgers")
    valid = None
    if p["name"] == "cylinder2d":
        valid = valid_cells("cylinder2d", p["grid"][0])
        values = np.where(valid[..., None], values, np.nan)
    if not np.isfinite(values).any():
        raise ValueError("At least one valid measurement is required")

    def state(stage):
        return torch.load(run / (stage + ".pt"), weights_only=True, map_location="cpu")

    ae = autoencoder(p)
    ae.load_state_dict(state("ae"), strict=True)
    ae.eval().requires_grad_(False).to(device)
    fm = flow(p, state("prior"))
    branch = state("branch")
    for k, v in fm.backbone.state_dict().items():
        if not torch.equal(v, branch["backbone." + k]):
            raise ValueError("Branch and prior are from different runs")
    fm.load_state_dict(branch, strict=True)
    del branch
    fm.eval().requires_grad_(False).to(device)

    def decoder(z, coords_u=None, coords_f=None):
        if coords_u is None:
            return {}
        return {"u": ae.decode(z, coords_u).squeeze(-1)}

    dt = p["dt"]
    model = p["model"]
    result = fm.long_sequence_guided_sample(
        latent_shape=[model["encoder"]["num_latent_queries"], model["latent_dim"]],
        decoder=decoder, encoder=ae.encoder,
        obs_data={"u": torch.tensor(values[None], dtype=torch.float32)},
        valid_spatial_mask=valid, window_phys_time=w * dt, stride_phys_time=hop * dt,
        spatial_resolution=p["grid"][0] if len(p["grid"]) == 1 else p["grid"],
        obs_phys_time_range=[0., dt * (values.shape[-1] - 1)],
        phase1_mode="cond_guide_gen", phase2_mode="cond_guide_gen",
        generation_paradigm="parallel_then_sequential" if parallel else "sequential",
        overlap_frames_phase1=w - hop, overlap_frames_phase2=w - hop,
        steps=steps, phase2_steps=steps, max_opt_iter=iterations,
        dynamic_physics_weight=False, physics_loss_weight=physics,
        physics_config=dict(type="dfvm", dfvm_sample_mode="random", nu=.001,
                            gauss_point=2, h=.01, tau=.05, num_physics_pts=16,
                            num_physics_pts_intra=16, num_physics_pts_cross=16,
                            dfvm_cross_ratio=1., dfvm_intra_ratio=1., spatial_range=[[-1., 1.]]))
    pred = torch.as_tensor(result["u"]).detach().cpu().numpy().squeeze()
    if pred.shape != values.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid reconstructed field")
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("input", type=Path, help="One masked X,T or X,Y,T array")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--physics", type=float, default=0.)
    parser.add_argument("--parallel", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    values = np.load(args.input, allow_pickle=False)
    prediction = predict(args.run, values, args.device, args.steps, args.iterations,
                         args.physics, args.parallel)
    with args.output.open("xb") as stream:
        np.save(stream, prediction)


if __name__ == "__main__":
    main()
