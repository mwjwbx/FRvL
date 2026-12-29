import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import roots_legendre
import numpy as np
import math


class SinusoidalPosEmb(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class DiTBlock(nn.Module):

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-06)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-06)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
            nn.Dropout(dropout),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(
            c
        ).chunk(6, dim=1)
        x_norm = self.norm1(x)
        x_norm = x_norm * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        (attn_out, _) = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_out
        x_norm = self.norm2(x)
        x_norm = x_norm * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        mlp_out = self.mlp(x_norm)
        x = x + gate_mlp.unsqueeze(1) * mlp_out
        return x


class DiT(nn.Module):
    """
    Diffusion Transformer for Token-format Latents.

    Input: [B, N, D] where N = num_tokens, D = token_dim
    Output: [B, N, D] velocity field for flow matching

    设计说明:
    - 直接处理 token 序列，不需要 patch embedding
    - 输入输出都是 [B, N, D] 形式
    - 适用于 ViT FAE 输出的 token 格式潜在向量
    """

    def __init__(
        self,
        input_dim,
        cond_dim=0,
        embed_dim=256,
        depth=8,
        num_heads=8,
        mlp_ratio=4.0,
        max_len=1024,
        phys_dim=0,
        dropout=0.0,
        **kwargs
    ):
        """
        Args:
            input_dim: token dimension D (e.g., 128 for burgers1d ViT FAE)
            cond_dim: condition dimension (if conditional generation)
            embed_dim: Transformer hidden dimension
            depth: number of DiT blocks
            num_heads: number of attention heads
            mlp_ratio: MLP hidden ratio
            max_len: maximum sequence length (number of tokens)
            phys_dim: physics parameter dimension
        """
        super().__init__()
        self.input_dim = input_dim
        self.cond_dim = cond_dim
        self.embed_dim = embed_dim
        self.phys_dim = phys_dim
        self.token_embed = nn.Linear(input_dim, embed_dim)
        self.cond_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.target_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        self.t_embedder = nn.Sequential(
            SinusoidalPosEmb(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        if phys_dim > 0:
            self.phys_embedder = nn.Sequential(
                nn.Linear(phys_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim)
            )
        self.blocks = nn.ModuleList(
            [DiTBlock(embed_dim, num_heads, mlp_ratio, dropout=dropout) for _ in range(depth)]
        )
        self.final_layer = nn.Sequential(
            nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-06),
            nn.Linear(embed_dim, input_dim),
        )
        self.initialize_weights()

    def initialize_weights(self):

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        pos_embed = self._get_sinusoidal_pos_embed(self.pos_embed.shape[1], self.embed_dim)
        self.pos_embed.data.copy_(pos_embed.unsqueeze(0))
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer[-1].weight, 0)
        nn.init.constant_(self.final_layer[-1].bias, 0)

    def _get_sinusoidal_pos_embed(self, num_pos, dim):
        """Generate sinusoidal positional embeddings."""
        position = torch.arange(num_pos).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe = torch.zeros(num_pos, dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, x, t, condition=None, phys_params=None):
        """
        Args:
            x: [B, N, D] - Noisy token latent (N = num_tokens, D = token_dim)
            t: [B] - Time step
            condition: [B, N, C_cond] - Optional condition tokens
            phys_params: [B, phys_dim] - Optional physics parameters
        Returns:
            v: [B, N, D] - Predicted velocity field
        """
        N_target = x.shape[1]
        if condition is not None:
            x_in = torch.cat([condition, x], dim=1)
        else:
            x_in = x
        x_emb = self.token_embed(x_in)
        if condition is not None:
            x_emb[:, :N_target, :] = (
                x_emb[:, :N_target, :] + self.cond_type_embed + self.pos_embed[:, :N_target, :]
            )
            x_emb[:, N_target:, :] = (
                x_emb[:, N_target:, :] + self.target_type_embed + self.pos_embed[:, :N_target, :]
            )
        else:
            x_emb = x_emb + self.target_type_embed + self.pos_embed[:, :N_target, :]
        t_emb = self.t_embedder(t)
        if self.phys_dim > 0 and phys_params is not None:
            t_emb = t_emb + self.phys_embedder(phys_params)
        for block in self.blocks:
            x_emb = block(x_emb, t_emb)
        v_full = self.final_layer(x_emb)
        if condition is not None:
            v = v_full[:, N_target:, :]
        else:
            v = v_full
        return v
