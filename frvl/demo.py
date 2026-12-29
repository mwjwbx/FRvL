"""Run the archived Burgers branch on a generated or supplied space-time field."""

import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from .autoencoder import FunctionAutoencoder1D
from .flow import ConditionalFlowMatching
from .prior import DiT
from datasets.burgers_long import initial_condition, solve_burgers_periodic

META = json.loads(Path(__file__).with_name("burgers.json").read_text())


def load_models(directory, device):
    cfg = META["prior"]
    net = dict(input_dim=cfg["input_channels"], **cfg["dit"])
    ae = FunctionAutoencoder1D(META)
    prior = DiT(**net)
    flow = ConditionalFlowMatching(
        is_controlnet=True,
        backbone_type="dit_token",
        backbone_config=dict(net, cond_dim=cfg["cond_channels"]),
    )
    for label, model in [("encoder_decoder", ae), ("prior", prior), ("conditional", flow)]:
        file = Path(directory) / f"burgers-{label}.pt"
        if hashlib.sha256(file.read_bytes()).hexdigest() != META["files"][file.name]:
            raise ValueError(f"Unexpected checkpoint: {file}")
        state = torch.load(file, map_location="cpu", weights_only=True)
        if model is prior:
            state = {k.removeprefix("backbone."): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        model.eval().requires_grad_(False).to(device)
    return ae, prior, flow


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default="weights")
    p.add_argument("--input", type=Path, help="NPY with shape [1024,T], dt=0.01")
    p.add_argument("--output", type=Path, default="reconstruction.npz")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--physics", type=float, default=0.0)
    args = p.parse_args()
    if min(args.steps, args.iterations) < 1 or args.physics < 0:
        p.error("Choose positive iteration counts and a nonnegative physics weight.")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rng = np.random.default_rng(args.seed)
    if args.input:
        u = np.load(args.input, allow_pickle=False)
    else:
        x = (np.arange(1024) + 0.5) / 512 - 1
        u = solve_burgers_periodic(initial_condition(x, rng), 0.001, 0.01, 0.0002, 27, 1 / 512)
    if u.ndim != 2 or u.shape[0] != 1024 or u.shape[1] < 16 or not np.isfinite(u).all():
        p.error("Expected a finite array [1024,T] with T >= 16.")
    ae, prior, flow = load_models(args.weights, args.device)
    mean, std = (META["norm"][k] for k in ("mean", "std"))
    # The dense-window check is independent of the sparse inference below.
    with torch.no_grad():
        w = torch.tensor((u[:, :16] - mean) / std, device=args.device, dtype=torch.float32)
        z, _ = ae.encode(w[None, None])
        v = prior(z, torch.zeros(1, device=args.device))
        assert z.shape == v.shape == (1, 64, 128) and torch.isfinite(v).all()
        del z, v, w
    mask = rng.random(u.shape) < 0.05
    obs = np.where(mask, (u - mean) / std, np.nan).astype(np.float32)

    def decoder(z, coords_u=None, coords_f=None):
        if coords_u is None:
            return {}
        return {"u": ae.decode(z, coords_u).squeeze(-1)}

    result = flow.long_sequence_guided_sample(
        latent_shape=[64, 128],
        decoder=decoder,
        encoder=ae.encoder,
        obs_data={"u": torch.tensor(obs[None])},
        window_phys_time=0.16,
        stride_phys_time=0.12,
        spatial_resolution=1024,
        obs_phys_time_range=[0.0, 0.01 * (u.shape[-1] - 1)],
        steps=args.steps,
        phase2_steps=args.steps,
        max_opt_iter=args.iterations,
        phase1_mode="cond_guide_gen",
        phase2_mode="cond_guide_gen",
        overlap_frames_phase1=4,
        overlap_frames_phase2=4,
        physics_loss_weight=args.physics,
        dynamic_physics_weight=False,
        normalization_params=META["norm"],
        physics_config=dict(
            type="dfvm",
            dfvm_sample_mode="random",
            nu=0.001,
            gauss_point=2,
            h=0.01,
            tau=0.05,
            num_physics_pts=16,
            num_physics_pts_intra=16,
            num_physics_pts_cross=16,
            dfvm_cross_ratio=1.0,
            dfvm_intra_ratio=1.0,
            spatial_range=[[-1.0, 1.0]],
        ),
    )
    pred = torch.as_tensor(result["u"]).detach().cpu().numpy().squeeze() * std + mean
    if pred.shape != u.shape or not np.isfinite(pred).all():
        raise ValueError(f"Invalid output: {pred.shape}, expected {u.shape}")
    print("Demo relative L2:", np.linalg.norm(pred - u) / np.linalg.norm(u))
    np.savez_compressed(args.output, truth=u, prediction=pred, mask=mask)


if __name__ == "__main__":
    main()
