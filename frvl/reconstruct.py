"""Dense 2D autoencoder inference on one space-time window."""

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import torch

from .autoencoder import FunctionAutoencoder2D


@torch.no_grad()
def reconstruct(field, name, directory, device):
    metadata = json.loads(Path(__file__).with_name("fields.json").read_text())
    cfg = metadata[name]
    shape = (*cfg["data"]["spatial_resolution"], cfg["data"]["window_size"])
    if field.shape != shape or not np.isfinite(field).all():
        raise ValueError(f"Expected a finite window of shape {shape}")
    weight = directory / f"{name}-autoencoder.pt"
    if hashlib.sha256(weight.read_bytes()).hexdigest() != metadata["files"][weight.name]:
        raise ValueError("Wrong checkpoint, please check the selected flow")
    model = FunctionAutoencoder2D(cfg)
    model.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"), strict=True)
    model.eval().to(device)
    x = torch.tensor(field, device=device, dtype=torch.float32)
    z, _ = model.encode(x[None, None])
    coords = torch.cartesian_prod(*(torch.linspace(0, 1, n, device=device) for n in shape))
    y = torch.cat([model.decode(z, q[None])[0, :, 0] for q in coords.split(2048)]).reshape(shape)
    if not torch.isfinite(y).all():
        raise FloatingPointError("Nonfinite decoded values")
    return y.cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["kol2d", "cylinder2d"])
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, default=Path("decoded.npy"))
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    window = 16 if args.name == "kol2d" else 8
    x = np.load(args.input, mmap_mode="r", allow_pickle=False)
    if x.ndim != 4 or args.start < 0 or args.sample < 0:
        p.error("Use [N,X,Y,T] and nonnegative indices")
    field = x[args.sample, ..., args.start : args.start + window]
    pred = reconstruct(field, args.name, args.weights, args.device)
    print("Decoded", pred.shape, "range", float(pred.min()), float(pred.max()))
    np.save(args.output, pred)


if __name__ == "__main__":
    main()
