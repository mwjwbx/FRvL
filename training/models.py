"""Window and network settings. Widths, batch sizes and epochs follow Appendix B."""

import json
from pathlib import Path

from frvl.autoencoder import FunctionAutoencoder1D, FunctionAutoencoder2D
from frvl.coordinates.FAEutils_slice_1d import FunctionAutoencoder1DSlice
from frvl.coordinates.FAEutils_slice import FunctionAutoencoder2DSlice
from frvl.flow import ConditionalFlowMatching, ControlNetDiT

ROOT = Path(__file__).resolve().parents[1] / "frvl"
PROFILES = {
    # AE settings are (batch, accumulation, epochs, learning rate).
    # Prior settings are (batch, epochs). Branch settings are (batch, epochs, lr, noise).
    "burgers": dict(grid=[1024], dt=.01, window=16, hop=4, factors=[1, 2],
                    ae=[8, 1, 200, .0002], prior=[256, 1000], branch=[16, 200, .0002, 0]),
    "kol2d": dict(grid=[64, 64], dt=.5, window=16, hop=8, factors=[1, 2, 4],
                  ae=[4, 2, 300, .0001], prior=[32, 1000], branch=[16, 200, .0003, .01]),
    "cylinder2d": dict(grid=[128, 128], dt=.1, window=8, hop=4, factors=[1, 2, 4],
                       ae=[8, 1, 300, .0001], prior=[64, 1000], branch=[8, 200, .0002, 0]),
    "velocity": dict(grid=[256, 256], window=32, hop=0, factors=[1],
                     ae=[2, 1, 160, .00002], prior=[8, 500], branch=None),
}


def config(name, encoder="coordinate", tiny=False):
    """Return a self-contained, serializable recipe for a new run."""
    p = dict(PROFILES[name], name=name, encoder=encoder, tiny=tiny)
    one = name == "burgers"
    if one:
        ref = json.loads((ROOT / "burgers.json").read_text())
        dit = ref["prior"]["dit"]
    else:
        field = "cylinder2d" if name == "velocity" else name
        ref = json.loads((ROOT / "fields.json").read_text())[field]
        index = json.loads((ROOT / "checkpoints.json").read_text())
        prior = index["conditional-" + field]["config"]["prior"]
        dit = index[prior]["config"]["model"]["dit"]
    model = ref["model"]
    enc = model["encoder"]
    if name == "velocity":
        if encoder != "coordinate":
            raise ValueError("Use the coordinate model for the two-component velocity example")
        model.update(in_channels=2, out_channels=2)
        enc["num_latent_queries"] = 128
    if encoder == "coordinate":
        base = "burgers1d" if one else "kol2d"
        coord = json.loads((ROOT / "coordinates" / f"{base}.json").read_text())
        ag = coord["model"]["encoder"]
        ag.update(num_heads=enc["vit_heads"], perceiver_num_heads=enc["vit_heads"],
                  num_latent_queries=enc["num_latent_queries"], num_scales=8,
                  perceiver_depth=enc["perceiver_depth"], pos_enc_dim=enc["pos_enc_dim"],
                  periodic_spatial=name != "cylinder2d", checkpoint_chunks=True)
        # Use the same fixed coordinate features in the two input branches.
        ag["local_branch"].update(
            input_pos_encoding="vit_fourier_v1", support_volume_normalization=False,
            input_pos_config=dict(spatial_features=32 if one else 16, temporal_features=8))
        model["encoder"] = ag
    else:
        # Use the stride and input grid of the historical released networks.
        if one:
            p["hop"] = ref["stride"]
        p["factors"] = [1]
    if tiny:
        if encoder != "coordinate":
            raise ValueError("The tiny CPU test uses the coordinate encoder")
        p["grid"] = [64] if one else [16, 16]
        ag.update(feature_dim=32, num_latent_queries=8, perceiver_depth=1,
                  perceiver_cross_depth=1, checkpoint_chunks=False)
        centers = [4, 2] if one else [4, 4, 2]
        ag["local_branch"].update(channels=32, centers_per_axis=centers,
                                  support_width=[1/n for n in centers], kernel_grid=[2]*len(centers))
        model["decoder"].update(vit_hidden_dim=32, vit_layers=1, vit_fourier_scales=2)
        model.update(latent_dim=16)
        dit.update(embed_dim=32, depth=2, num_heads=4, max_len=16)
    p.update(model=model, dit=dit, kl=1.e-5 if name == "velocity" else 0.)
    return p


def autoencoder(p):
    one = len(p["grid"]) == 1
    if p["encoder"] == "patch":
        return (FunctionAutoencoder1D if one else FunctionAutoencoder2D)(p)
    ae = (FunctionAutoencoder1DSlice if one else FunctionAutoencoder2DSlice)(p)
    enc = ae.encoder
    pos = enc.local_branch.input_position
    pos.spatial.B.copy_(enc.spatial_pos_enc.B)
    pos.temporal.B.copy_(enc.temporal_pos_enc.B)
    return ae


def flow(p, prior_state=None):
    net = ConditionalFlowMatching(backbone_type="dit_token", backbone_config=dict(
        p["dit"], input_dim=p["model"]["latent_dim"]))
    if prior_state is not None:
        # The branch copies the trained DiT weights at construction.
        net.load_state_dict(prior_state, strict=True)
        net.backbone.requires_grad_(False).eval()
        net.controlnet = ControlNetDiT(net.backbone)
        net.is_controlnet = True
    return net
