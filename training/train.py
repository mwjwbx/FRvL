"""Fit the autoencoder, marginal DiT and frozen-backbone conditional branch."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from .models import PROFILES, autoencoder, config, flow


class Windows(Dataset):
    """All valid start times from training trajectories, with optional history."""

    def __init__(self, source, train_ids, window, hop):
        self.source = source
        self.ids = train_ids
        self.length = window + hop
        self.count = source.shape[-1] - self.length + 1
        if self.count < 1:
            raise ValueError(f"Each training trajectory needs at least {self.length} frames")

    def __len__(self):
        return len(self.ids) * self.count

    def __getitem__(self, index):
        i, start = divmod(index, self.count)
        array = self.source[self.ids[i], ..., start:start + self.length]
        w = torch.tensor(array, dtype=torch.float32)
        if not torch.isfinite(w).all():
            raise ValueError("Use complete, finite training trajectories")
        return w


def coarsen(u, factor):
    if factor == 1:
        return u
    mode = "bilinear" if u.ndim == 4 else "trilinear"
    shape = tuple(n // factor for n in u.shape[2:])
    return F.interpolate(u, size=shape, mode=mode, align_corners=True)


def reconstruction_loss(ae, u, factor, queries, kl):
    """Query the same grid that was encoded and penalize the field error."""
    u = coarsen(u, factor)
    z, logvar = ae.encode(u)
    flat = u.flatten(2).transpose(1, 2)
    ids = torch.randperm(flat.shape[1], device=u.device)[:queries]
    indices = torch.unravel_index(ids, u.shape[2:])
    # long_sequence_guided_sample indexes its spatial and temporal grids from 0 to 1.
    points = torch.stack([i / (n - 1) for i, n in zip(indices, u.shape[2:])], -1)
    pred = ae.decode(z, points.unsqueeze(0).expand(len(u), -1, -1))
    loss = (pred - flat[:, ids]).square().sum(-1).mean()
    if kl:
        loss = loss + kl * .5 * (z.square() + logvar.exp() - 1 - logvar).mean()
    return loss


@torch.no_grad()
def codes(ae, u, chunk):
    return torch.cat([ae.encode(part)[0] for part in u.split(chunk)])


def fit(p, stage, source, train_ids, ae, prior_state, args):
    history = stage == "branch"
    if stage == "ae":
        batch, accumulation, epochs, lr = p["ae"]
        model = ae
    else:
        ae.eval().requires_grad_(False)
        accumulation = 1
        if history:
            batch, epochs, lr, noise = p["branch"]
        else:
            batch, epochs = p["prior"]
            lr = .0002
        model = flow(p, prior_state if history else None).to(args.device)
    dataset = Windows(source, train_ids, p["window"], p["hop"] if history else 0)
    loader = DataLoader(dataset, batch_size=args.batch or batch, shuffle=True)
    params = [v for v in model.parameters() if v.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1.e-4 if history else 1.e-5)
    schedule = torch.optim.lr_scheduler.StepLR(opt, 200 if stage == "prior" else 50, .5)
    limit = min(len(loader), args.batches or len(loader))
    for epoch in range(args.epochs or epochs):
        total = 0.
        samples = 0
        opt.zero_grad(set_to_none=True)
        for i, u in enumerate(loader):
            u = u.to(args.device)
            if stage == "ae" or history:
                factor = p["factors"][torch.randint(len(p["factors"]), ()).item()]
            if stage == "ae":
                loss = reconstruction_loss(ae, u, factor, args.queries, p["kl"])
            else:
                z = codes(ae, u[..., -p["window"]:], args.encode_chunk)
                cond = None
                if history:
                    prev = coarsen(u[..., :p["window"]], factor)
                    cond = codes(ae, prev, args.encode_chunk)
                    if noise:
                        cond = cond + torch.randn_like(cond) * noise
                loss = model.compute_loss(z, condition=cond)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {stage} loss")
            group = min(accumulation, limit - i + i % accumulation)
            (loss / group).backward()
            total += float(loss.detach()) * len(u)
            samples += len(u)
            if (i + 1) % accumulation == 0 or i + 1 == limit:
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if i + 1 == limit:
                break
        schedule.step()
        print(f"{stage} epoch {epoch+1}  samples {samples}  loss {total / samples:.7g}", flush=True)
        tmp = args.run / f"{stage}.part"
        torch.save(model.state_dict(), tmp)
        tmp.replace(args.run / f"{stage}.pt")


def train(args):
    torch.manual_seed(args.seed)
    p = config(args.name, args.encoder, args.tiny)
    x = np.load(args.input, mmap_mode="r", allow_pickle=False)
    if p["model"]["in_channels"] == 1:
        x = x[:, None]
    expected = [p["model"]["in_channels"], *p["grid"]]
    if list(x.shape[1:-1]) != expected or not len(x) or x.dtype.kind != "f":
        raise ValueError(f"Expected floating-point trajectories for {args.name}, got {x.shape}")
    if x.shape[-1] < p["window"] + p["hop"]:
        raise ValueError("Insufficient frames for adjacent training windows")
    if args.train_only:
        ids = list(range(len(x)))
        val, test = [], []
    else:
        if len(x) < 20:
            raise ValueError("The 90/5/5 split needs at least 20 trajectories. "
                             "Use --train-only with a dedicated training array.")
        order = np.random.default_rng(args.seed).permutation(len(x)).tolist()
        n, v = int(len(x) * .9), int(len(x) * .05)
        ids, val, test = order[:n], order[n:n+v], order[n+v:]
    p.update(train_ids=ids, val_ids=val, test_ids=test, source_shape=list(x.shape),
             options={k: v for k, v in vars(args).items() if k not in ("input", "run")})
    args.run.mkdir(parents=True, exist_ok=False)
    (args.run / "run.json").write_text(json.dumps(p, indent=2) + "\n")
    ae = autoencoder(p).to(args.device)
    fit(p, "ae", x, ids, ae, None, args)
    fit(p, "prior", x, ids, ae, None, args)
    if p["branch"]:
        prior = torch.load(args.run / "prior.pt", weights_only=True, map_location="cpu")
        fit(p, "branch", x, ids, ae, prior, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=PROFILES)
    parser.add_argument("input", type=Path)
    parser.add_argument("run", type=Path, help="New directory for this run")
    parser.add_argument("--encoder", choices=["coordinate", "patch"], default="coordinate")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-only", action="store_true", help="Input has already been split")
    parser.add_argument("--epochs", type=int, help="Override epochs for each stage")
    parser.add_argument("--batch", type=int, help="Override minibatch size for each stage")
    parser.add_argument("--batches", type=int, help="Limit minibatches per epoch")
    parser.add_argument("--queries", type=int, default=4096)
    parser.add_argument("--encode-chunk", type=int, default=2)
    parser.add_argument("--tiny", action="store_true", help="Small CPU test profile")
    args = parser.parse_args()
    for k in ("epochs", "batch", "batches", "queries", "encode_chunk"):
        v = getattr(args, k)
        if v is not None and v < 1:
            parser.error(f"{k} must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train(args)


if __name__ == "__main__":
    main()
