"""Optional global/local physical-token mixing before Perceiver compression."""

from torch import nn


class SupportedTokenLayerNorm(nn.LayerNorm):
    """Channel LayerNorm that keeps zero placeholders for empty supports zero.

    Both branches explicitly zero unsupported tokens after adding positional
    codes. Affine bias must not turn these placeholders into fabricated content.
    """

    def forward(self, tokens):
        supported = tokens.ne(0).any(dim=-1, keepdim=True)
        return super().forward(tokens) * supported


def add_token_encoding(content, encoding, max_rms_ratio=None):
    """Add token identity/position without allowing it to dominate content.

    One detached scale per sample preserves the relative encoding of all its
    tokens. Only the additive encoding is limited; content is not normalized.
    None keeps historical addition exactly unchanged.
    """
    if max_rms_ratio is None:
        return content + encoding
    content_rms = content.detach().float().square().mean((-2, -1), keepdim=True).sqrt()
    encoding_rms = encoding.detach().float().square().mean((-2, -1), keepdim=True).sqrt()
    scale = (max_rms_ratio * content_rms / encoding_rms.clamp_min(1e-12)).clamp(max=1)
    return content + encoding * scale.to(encoding.dtype)


def physical_token_attention(dim, heads, depth, mlp_ratio=2):
    if type(depth) is not int or depth < 0:
        raise ValueError("pre_perceiver_depth must be a nonnegative integer")
    # Empty sequential is identity, has no parameters and preserves old state dicts.
    return nn.Sequential(
        *[
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=dim * mlp_ratio,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(depth)
        ]
    )
