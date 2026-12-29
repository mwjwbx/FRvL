"""Test the independent two-grid Burgers representation model on CPU."""

import argparse
from pathlib import Path

import torch

from .archive import INDEX, fetch
from .autoencoder import FunctionAutoencoder1D


@torch.no_grad()
def check(directory):
    row = INDEX["burgers-multires"]
    cfg = row["config"]
    path = fetch(row, directory, offline=True)
    net = FunctionAutoencoder1D(cfg)
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    net.eval()
    codes = []
    d = cfg["data"]
    for factor in cfg["rep_multires"]["downsample_factors"]:
        nx = d["spatial_resolution"][0] // factor
        nt = d["window_size"] // factor
        x = torch.linspace(0, 1, nx).view(1, 1, nx, 1)
        t = torch.linspace(0, 1, nt).view(1, 1, 1, nt)
        # Analytic input checks tensor shapes only.
        u = torch.sin(2 * torch.pi * (x - t))
        code, _ = net.encode((u - cfg["norm"]["mean"]) / cfg["norm"]["std"])
        if not torch.isfinite(code).all():
            raise ValueError("Invalid latent state")
        codes.append(code)
        print(f"{nx} x {nt} input, code shape {tuple(code.shape)}")
    coordinates = torch.linspace(0, 1, 12).view(1, 6, 2)
    values = net.decode(torch.stack(codes).mean(0), coordinates)
    if values.shape != (1, 6, 1) or not torch.isfinite(values).all():
        raise ValueError("Invalid decoded output")
    print("Decoded the mean representation at six query points.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("weights"))
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    check(parser.parse_args().directory)
