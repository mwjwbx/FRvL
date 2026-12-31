"""Load and check the matched coordinate autoencoder, prior and conditional model."""

import argparse
import hashlib
from pathlib import Path

import torch

from .archive import INDEX, fetch
from .coordinates.FAEutils_slice import FunctionAutoencoder2DSlice
from .coordinates.FAEutils_slice_1d import FunctionAutoencoder1DSlice
from .flow import ConditionalFlowMatching


FIELDS = ("burgers1d", "kol2d", "cylinder2d")


def state_fingerprint(state):
    """Use the same key, shape, dtype and tensor byte order as latent training."""
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_models(field, directory="weights", device="cpu"):
    """Return the autoencoder, prior, conditional model and physical mean/std.

    Download the three artifacts with python -m frvl.archive first.
    The encoder expects standardized fields. The decoder returns standardized
    values at queries with normalized space and local time coordinates.
    """
    prefix = f"coordinates-{field}-"
    ae_name, prior_name, cond_name = [prefix + r for r in ("autoencoder", "prior", "conditional")]
    rows = [INDEX[name] for name in (ae_name, prior_name, cond_name)]
    ae_cfg, prior_cfg, cond_cfg = [row["config"] for row in rows]
    if (ae_cfg["data"]["name"] != field or cond_cfg["prior"] != prior_name
            or any(c["autoencoder"] != ae_name for c in (prior_cfg, cond_cfg))):
        raise ValueError("Inconsistent model pairing in the checkpoint catalog")
    ae_state, prior_state, cond_state = [
        torch.load(fetch(row, Path(directory), offline=True), weights_only=True,
                   map_location="cpu", mmap=True)
        for row in rows
    ]
    fingerprint = state_fingerprint(ae_state)
    if any(row["config"]["autoencoder_fingerprint"] != fingerprint for row in rows):
        raise ValueError("The generator pair requires a different autoencoder")
    if any(not torch.equal(cond_state[key], v) for key, v in prior_state.items()):
        raise ValueError("The conditional backbone differs from its frozen prior")

    cls = FunctionAutoencoder1DSlice if ae_cfg["model"]["spatial_dim"] == 1 else FunctionAutoencoder2DSlice
    ae = cls(ae_cfg)
    ae.load_state_dict(ae_state, strict=True)
    shape = [ae.num_latent_queries, ae.latent_dim]

    def generator(config, weights, conditional):
        if config["latent_shape"] != shape:
            raise ValueError("Generator and autoencoder latent dimensions differ")
        options = dict(config["model"]["dit"], input_dim=shape[1], max_len=shape[0],
                       cond_dim=0, phys_dim=0)
        model = ConditionalFlowMatching(is_controlnet=conditional, backbone_type="dit_token",
                                        backbone_config=options, latent_format="token")
        model.load_state_dict(weights, strict=True)
        return model

    prior = generator(prior_cfg, prior_state, False)
    conditional = generator(cond_cfg, cond_state, True)
    for model in (ae, prior, conditional):
        model.eval().requires_grad_(False).to(device)
    return ae, prior, conditional, dict(ae_cfg["normalization"])


@torch.no_grad()
def check(field, directory, device):
    """Exercise both latent velocities and a few decoder queries on synthetic input."""
    ae, prior, conditional, stats = load_models(field, directory, device)
    grid = (512, 16) if field == "burgers1d" else (32, 32, 16)
    x = torch.linspace(-1, 1, grid[-1], device=device).expand(1, 1, *grid)
    code, _ = ae.encode((x - stats["mean"]) / stats["std"])
    expected = (1, ae.num_latent_queries, ae.latent_dim)
    latent = torch.randn(expected, device=device)
    t = torch.tensor([0.5], device=device)
    v = prior.backbone(latent, t)
    features = conditional.controlnet(latent, code, t)
    v_cond = conditional.backbone(latent, t, control_features=features)
    queries = torch.rand((1, 12, len(grid)), device=device)
    values = ae.decode(latent + 0.5 * v_cond, queries) * stats["std"] + stats["mean"]
    for tensor in (code, v, v_cond):
        if tensor.shape != expected or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid latent output for {field}")
    if values.shape != (1, 12, 1) or not torch.isfinite(values).all():
        raise ValueError(f"Invalid decoded field for {field}")
    print(f"{field} passed with latent shape {expected} and {values.shape[1]} queries", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", choices=(*FIELDS, "all"))
    parser.add_argument("--directory", type=Path, default=Path("weights"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    for field in FIELDS if args.field == "all" else (args.field,):
        check(field, args.directory, args.device)


if __name__ == "__main__":
    main()
