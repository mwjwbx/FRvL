"""Load archived 2D models strictly and test a single CPU forward pass."""

import argparse
import json
from pathlib import Path
import torch
from .prior import DiT
from .flow import ConditionalFlowMatching
from .autoencoder import FunctionAutoencoder2D

INDEX = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
NAMES = [n for n, c in INDEX.items() if c["tag"] == "models-v1"]


@torch.no_grad()
def load_model(name, directory):
    row = INDEX[name]
    cfg = row["config"]
    state = torch.load(
        directory / row["filename"], mmap=True, map_location="cpu", weights_only=True
    )
    ae = name.startswith(("representation-", "autoencoder-"))
    conditional = name.startswith("conditional-")
    if ae:
        model = FunctionAutoencoder2D(cfg)
    else:
        params = (INDEX[cfg["prior"]]["config"] if conditional else cfg)["model"]
        shape = params["input_shape"]
        args = dict(params["dit"], input_dim=params["input_channels"], phys_dim=params["phys_dim"])
        with torch.device("meta"):
            if conditional:
                model = ConditionalFlowMatching(
                    is_controlnet=True,
                    backbone_type=params["backbone"],
                    backbone_config=dict(args, cond_dim=params["cond_channels"]),
                )
            else:
                model = DiT(**args)
                state = {k.removeprefix("backbone."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def check(name, directory):
    model = load_model(name, directory)
    cfg = INDEX[name]["config"]
    conditional = name.startswith("conditional-")
    if name.startswith(("representation-", "autoencoder-")):
        d = cfg["data"]
        x = torch.zeros(1, cfg["model"]["in_channels"], *d["spatial_resolution"], d["window_size"])
        z, _ = model.encode(x)
        y = model.decode(z, torch.full((1, 4, 3), 0.5))
        expected = (1, 4, cfg["model"]["out_channels"])
    else:
        shape = (INDEX[cfg["prior"]]["config"] if conditional else cfg)["model"]["input_shape"]
        x = torch.zeros(1, *shape)
        if conditional:
            y = model.sample_cond(shape, condition=x, x0=x, steps=1)
        else:
            y = model(x, torch.zeros(1))
        expected = x.shape
    if y.shape != expected or not torch.isfinite(y).all():
        raise ValueError(f"Invalid output for {name}, shape {tuple(y.shape)}")
    print(name, INDEX[name]["tensors"], "tensors, output", tuple(y.shape), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=NAMES + ["all"])
    parser.add_argument("--directory", type=Path, default=Path("weights"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    for n in NAMES if args.names == ["all"] else args.names:
        check(n, args.directory)


if __name__ == "__main__":
    main()
