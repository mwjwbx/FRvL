"""
FAEutils_vit.py - 精简版 Function Autoencoder 工具
只保留 ViT 架构的 Encoder 和 Decoder，去除 CNN/Swin/FNO/LNO 相关代码
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ============================================================================
# Weight Initialization Functions
# ============================================================================


def init_weights_default(module):
    """Default weight initialization (PyTorch default: Kaiming Uniform for Linear/Conv)."""
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        nn.init.kaiming_uniform_(module.weight, a=np.sqrt(5))
        if module.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
            bound = 1 / np.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(module.bias, -bound, bound)


# ============================================================================
# Fourier Features (位置编码)
# ============================================================================


def _fourier_features_full_precision(x, frequencies):
    """Keep coordinate phases and trigonometry out of AMP's low precision.

    High-frequency phases are sensitive to BF16/FP16 rounding. Return FP32
    features under normal mixed-precision execution; downstream projections
    may still use AMP. Preserve explicitly requested FP64 for numerical tests.
    No parameters/buffers are added, so checkpoint state keys are unchanged.
    """
    dtype = (
        torch.float64
        if x.dtype == torch.float64 or frequencies.dtype == torch.float64
        else torch.float32
    )
    with torch.autocast(device_type=x.device.type, enabled=False):
        phase = (2 * math.pi * x.to(dtype=dtype)) @ frequencies.to(dtype=dtype).T
        return torch.cat((phase.sin(), phase.cos()), dim=-1)


class FourierFeatures(nn.Module):
    """Single-scale Fourier feature mapping with fixed, non-trainable frequencies."""

    def __init__(self, in_features, out_features, std=1.0):
        super().__init__()
        assert out_features % 2 == 0
        B = torch.randn(out_features // 2, in_features) * std
        self.register_buffer("B", B)

    def forward(self, x):
        return _fourier_features_full_precision(x, self.B)


class MultiScaleFourierFeatures(nn.Module):
    """
    Multi-scale Fourier feature mapping with geometric scale progression.
    """

    def __init__(self, in_features, out_features, num_scales=4, base_std=1.0, scale_factor=2.0):
        super().__init__()
        assert out_features % 2 == 0
        self.in_features = in_features
        self.out_features = out_features

        # Distribute frequencies across scales
        freqs_per_scale = (out_features // 2) // num_scales

        B_list = []
        for i in range(num_scales):
            std = base_std * (scale_factor**i)
            B_i = torch.randn(freqs_per_scale, in_features) * std
            B_list.append(B_i)

        B = torch.cat(B_list, dim=0)
        self.register_buffer("B", B)

    def forward(self, x):
        return _fourier_features_full_precision(x, self.B)


# ============================================================================
# ViT Backbone (Encoder 骨干网络)
# ============================================================================


class ViTBackbone(nn.Module):
    """
    Vision Transformer Backbone for 1D, 2D, and 3D spatiotemporal data.

    FunDiff Architecture (修正后):
    - 只做 PatchEmbed + Position Encoding
    - 不包含 Transformer Self-Attention！
    - Self-Attention 在 Perceiver 之后进行

    原因: FunDiff 的 FAE Encoder 架构是:
        PatchEmbed + PosEnc → PerceiverBlock (Cross-Attn) → SelfAttnBlock × depth
    而不是:
        PatchEmbed + PosEnc → TransformerEncoder (Self-Attn) → Perceiver
    """

    def __init__(
        self,
        input_dim,
        embed_dim,
        depth,
        num_heads,
        mlp_ratio=4.0,
        patch_size=2,
        conv_dim=2,
        max_seq_len=1024,
        use_transformer=False,
    ):
        """
        Args:
            use_transformer: 是否在 patch embedding 后使用 Transformer Self-Attention
                           FunDiff 不使用! 设为 False (默认)
        """
        super().__init__()
        # Support both scalar and tuple patch_size
        # For 2D: patch_size can be (spatial_patch, temporal_patch)
        # For 3D: patch_size can be (spatial_patch_h, spatial_patch_w, temporal_patch)
        if isinstance(patch_size, (list, tuple)):
            self.patch_size = tuple(patch_size)
        else:
            # If scalar, use same size for all dimensions
            if conv_dim == 2:
                self.patch_size = (patch_size, patch_size)
            elif conv_dim == 3:
                self.patch_size = (patch_size, patch_size, patch_size)

        self.conv_dim = conv_dim
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.use_transformer = use_transformer

        # Patch Embedding (spatiotemporal patching)
        if conv_dim == 2:
            self.patch_embed = nn.Conv2d(
                input_dim, embed_dim, kernel_size=self.patch_size, stride=self.patch_size
            )
        elif conv_dim == 3:
            self.patch_embed = nn.Conv3d(
                input_dim, embed_dim, kernel_size=self.patch_size, stride=self.patch_size
            )

        # Learnable Position Encoding with sinusoidal initialization
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))
        self._init_pos_embed()

        # FunDiff: 只在 use_transformer=True 时使用 Transformer
        # 默认 False，因为 Self-Attention 应该在 Perceiver 之后
        if use_transformer:
            # Pre-LayerNorm
            self.norm_pre = nn.LayerNorm(embed_dim)

            # Transformer Encoder
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                activation="gelu",
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        else:
            self.norm_pre = None
            self.transformer = None

    def _init_pos_embed(self):
        """Initialize position embedding with sinusoidal encoding."""
        position = torch.arange(self.max_seq_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, self.embed_dim, 2).float() * (-math.log(10000.0) / self.embed_dim)
        )
        pe = torch.zeros(1, self.max_seq_len, self.embed_dim)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.pos_embed.data.copy_(pe)

    def _interpolate_pos_embed(self, num_patches):
        """Interpolate position embedding for variable-length sequences."""
        if num_patches == self.max_seq_len:
            return self.pos_embed

        pos_embed = self.pos_embed.transpose(1, 2)  # [1, E, max_seq_len]
        pos_embed = F.interpolate(pos_embed, size=num_patches, mode="linear", align_corners=False)
        pos_embed = pos_embed.transpose(1, 2)  # [1, num_patches, E]
        return pos_embed

    def forward(self, x):
        # x: [B, C, H, T] for 2D or [B, C, H, W, T] for 3D
        x = self.patch_embed(x)  # [B, E, H', T'] or [B, E, H', W', T']

        # Flatten spatial dims to sequence
        x = x.flatten(2).transpose(1, 2)  # [B, N, E]

        # Add Position Encoding with dynamic interpolation
        num_patches = x.shape[1]
        pos_embed = self._interpolate_pos_embed(num_patches)
        x = x + pos_embed

        # FunDiff: 只有 PatchEmbed + PosEnc, 不使用 Transformer
        # Self-Attention 在 Perceiver 之后
        if self.use_transformer and self.transformer is not None:
            # Pre-normalization
            x = self.norm_pre(x)
            # Transformer
            x = self.transformer(x)  # [B, N, E]

        return x  # [B, N, E]


# ============================================================================
# Perceiver Module (将可变长度 tokens 映射到固定长度 latent tokens)
# ============================================================================


class PerceiverModule(nn.Module):
    """
    Perceiver module that maps variable-length ViT tokens to fixed-size latent tokens.

    FunDiff Architecture (参考 https://github.com/sifanexisted/fundiff/blob/main/function_diffusion/models/fae.py):

    关键流程 (正确顺序！):
    1. Cross-Attention (depth=2): learnable queries attend to input tokens → 压缩到 N 个 latent tokens
    2. LayerNorm
    3. Self-Attention Blocks (depth=8): 精炼 latent tokens, 让它们互相交流
    4. LayerNorm

    这与你之前的实现有重大区别:
    - 之前: ViT (Self-Attn) → Perceiver (Cross-Attn only) → NO Self-Attn
    - 正确: Input → Perceiver (Cross-Attn) → Self-Attn × depth → Output

    维度变化:
        Input:  [B, L, dim]  (L = num_patches, 可变)
        Output: [B, N, dim]  (N = num_latent_queries, 固定)
    """

    def __init__(
        self,
        dim,
        num_heads,
        num_latent_queries=256,
        num_self_attn_layers=4,
        perceiver_cross_depth=2,
        mlp_ratio=2,
    ):
        super().__init__()
        self.num_latent_queries = num_latent_queries
        self.dim = dim

        # FunDiff 源码: latents = self.param('latents', normal(), ...)
        # 使用标准正态初始化
        self.latent_queries = nn.Parameter(torch.randn(1, num_latent_queries, dim) * 0.02)

        # ============ Part 1: Cross-Attention (压缩) ============
        # FunDiff: PerceiverBlock with depth=2
        self.cross_attn_layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln_q": nn.LayerNorm(dim),
                        "ln_kv": nn.LayerNorm(dim),
                        "cross_attn": nn.MultiheadAttention(
                            dim, num_heads=num_heads, batch_first=True
                        ),
                        "ln_ffn": nn.LayerNorm(dim),
                        "ffn": nn.Sequential(
                            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim)
                        ),
                    }
                )
                for _ in range(perceiver_cross_depth)
            ]
        )

        # LayerNorm after cross-attention (FunDiff: PerceiverBlock 内部的 final norm)
        self.cross_final_ln = nn.LayerNorm(dim)

        # ============ Part 2: Self-Attention (精炼) ============
        # FunDiff: SelfAttnBlock × depth (在 Perceiver 之后!)
        # 这是关键! 让 latent tokens 之间可以交流信息
        self.self_attn_layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln": nn.LayerNorm(dim),
                        "self_attn": nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True),
                        "ln_ffn": nn.LayerNorm(dim),
                        "ffn": nn.Sequential(
                            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim)
                        ),
                    }
                )
                for _ in range(num_self_attn_layers)
            ]
        )

        # Final layer norm
        self.final_ln = nn.LayerNorm(dim)

    def forward(self, x, return_with_pos_enc=True):
        """
        Args:
            x: [B, L, dim] - Input tokens (from patch embedding + pos enc)
            return_with_pos_enc: 保留此参数以兼容旧接口（不再使用）
        Returns:
            h: [B, N, dim] - Latent tokens (N = num_latent_queries)

        FunDiff 正确架构:
        1. Cross-Attention: latent queries attend to input patches → 压缩
        2. Self-Attention: latent tokens 互相交流 → 精炼
        """
        B = x.shape[0]

        # 扩展 latent queries 到 batch
        latents = self.latent_queries.expand(B, -1, -1)  # [B, N, dim]

        # ============ Part 1: Cross-Attention (压缩) ============
        # Perceiver: latents attend to input tokens
        for layer in self.cross_attn_layers:
            q = layer["ln_q"](latents)
            kv = layer["ln_kv"](x)
            attn_out, _ = layer["cross_attn"](q, kv, kv, need_weights=False)
            latents = latents + attn_out

            # FFN
            latents = latents + layer["ffn"](layer["ln_ffn"](latents))

        latents = self.cross_final_ln(latents)  # [B, N, dim]

        # ============ Part 2: Self-Attention (精炼) ============
        # 关键: 让 latent tokens 之间互相交流
        for layer in self.self_attn_layers:
            # Self-Attention
            x_norm = layer["ln"](latents)
            attn_out, _ = layer["self_attn"](x_norm, x_norm, x_norm, need_weights=False)
            latents = latents + attn_out

            # FFN
            latents = latents + layer["ffn"](layer["ln_ffn"](latents))

        # Final norm
        h = self.final_ln(latents)  # [B, N, dim]

        return h


# ============================================================================
# ViT Encoder (1D Burgers / 2D Kolmogorov)
# ============================================================================


class ViTEncoder1D(nn.Module):
    """
    ViT-based Encoder for 1D spatial + time data (e.g., Burgers equation).

    FunDiff Architecture (参考 https://arxiv.org/html/2506.07902v2):
        ViT Backbone → Perceiver → FC → (mu, logvar) per token

    Output: [B, N, latent_dim] latent tokens (N = num_latent_queries)

    维度变化:
        Input: [B, C, H, T]  (e.g., [B, 1, 1024, 16])
        ViT patches: [B, L, vit_dim]  (L = (H/p_h) * (T/p_t))
        Perceiver: [B, N, vit_dim]  (N = num_latent_queries)
        Output: mu [B, N, latent_dim], logvar [B, N, latent_dim]
    """

    def __init__(
        self,
        in_channels=1,
        latent_dim=256,
        param_cond_num=0,
        spatial_cond_num=0,
        st_cond_num=0,
        use_pos_encoding=True,
        pos_enc_dim=32,
        num_scales=4,
        vit_dim=256,
        vit_depth=4,
        vit_heads=4,
        vit_patch_size=8,
        num_latent_queries=256,
        perceiver_depth=4,
    ):
        """
        Args:
            latent_dim: 每个 latent token 的维度
            num_latent_queries: 输出的 latent tokens 数量 (N)
            vit_patch_size: int or tuple (spatial_patch, temporal_patch)
        """
        super().__init__()
        self.param_cond_num = param_cond_num
        self.spatial_cond_num = spatial_cond_num
        self.st_cond_num = st_cond_num
        self.use_pos_encoding = use_pos_encoding
        self.latent_dim = latent_dim
        self.num_latent_queries = num_latent_queries

        # Positional encoding dimensions
        actual_pos_enc_dim = 0
        if use_pos_encoding:
            spatial_pos_dim = int(pos_enc_dim * 0.75)
            temporal_pos_dim = pos_enc_dim - spatial_pos_dim
            spatial_scales = num_scales
            temporal_scales = max(2, num_scales // 2)

            # Ensure divisibility
            spatial_pos_dim = max(spatial_pos_dim, 2 * spatial_scales)
            temporal_pos_dim = max(temporal_pos_dim, 2 * temporal_scales)
            if spatial_pos_dim % (2 * spatial_scales) != 0:
                spatial_pos_dim = ((spatial_pos_dim // (2 * spatial_scales)) + 1) * (
                    2 * spatial_scales
                )
            if temporal_pos_dim % (2 * temporal_scales) != 0:
                temporal_pos_dim = ((temporal_pos_dim // (2 * temporal_scales)) + 1) * (
                    2 * temporal_scales
                )

            self.spatial_pos_enc = MultiScaleFourierFeatures(
                1, spatial_pos_dim, spatial_scales, 1.0, 2.0
            )
            self.temporal_pos_enc = MultiScaleFourierFeatures(
                1, temporal_pos_dim, temporal_scales, 0.25, 2.0
            )
            actual_pos_enc_dim = spatial_pos_dim + temporal_pos_dim

        # Input channels
        actual_in_channels = (
            in_channels + param_cond_num + spatial_cond_num + st_cond_num + actual_pos_enc_dim
        )

        # ViT Backbone
        self.backbone = ViTBackbone(
            input_dim=actual_in_channels,
            embed_dim=vit_dim,
            depth=vit_depth,
            num_heads=vit_heads,
            patch_size=vit_patch_size,
            conv_dim=2,  # 1D spatial + time = 2D
            use_transformer=False,  # FunDiff: 不在 backbone 使用 Transformer
        )

        # Perceiver (Cross-Attn 压缩 + Self-Attn 精炼)
        # FunDiff 架构: PatchEmbed+PosEnc → Perceiver(Cross-Attn, depth=2) → SelfAttn × depth
        self.perceiver = PerceiverModule(
            dim=vit_dim,
            num_heads=vit_heads,
            num_latent_queries=num_latent_queries,
            num_self_attn_layers=perceiver_depth,  # Self-Attention 层数 (在 Cross-Attn 之后)
            perceiver_cross_depth=2,  # FunDiff 默认: Cross-Attention 层数 = 2
            mlp_ratio=2,  # FunDiff 默认 mlp_ratio
        )

        # Projection to latent (per token)
        # 每个 token 独立投影到 (mu, logvar)
        self.fc_mu = nn.Linear(vit_dim, latent_dim)
        self.fc_logvar = nn.Linear(vit_dim, latent_dim)

        # Position encoding cache
        self._cached_pos_enc = None
        self._cached_shape = None

    def _compute_pos_enc(self, shape, device):
        """Compute and cache positional encoding."""
        if self._cached_pos_enc is not None and self._cached_shape == shape:
            if self._cached_pos_enc.device == device:
                return self._cached_pos_enc
            self._cached_pos_enc = self._cached_pos_enc.to(device)
            return self._cached_pos_enc

        H, T = shape
        grid_h = torch.linspace(0, 1, H, device=device).unsqueeze(-1)
        spatial_enc = self.spatial_pos_enc(grid_h).unsqueeze(1).expand(-1, T, -1)

        grid_t = torch.linspace(0, 1, T, device=device).unsqueeze(-1)
        temporal_enc = self.temporal_pos_enc(grid_t).unsqueeze(0).expand(H, -1, -1)

        pos_enc = torch.cat([spatial_enc, temporal_enc], dim=-1).permute(2, 0, 1)

        self._cached_pos_enc = pos_enc
        self._cached_shape = shape
        return pos_enc

    def forward(self, x, param_cond=None, spatial_cond=None, st_cond=None):
        """
        Args:
            x: [B, C, H, T] - Input field
            param_cond: [B, param_cond_num] - Physical parameters
            spatial_cond: [B, spatial_cond_num, H] - Spatial conditions
            st_cond: [B, st_cond_num, H, T] - Spatiotemporal conditions
        Returns:
            mu: [B, N, latent_dim] - Mean of latent tokens
            logvar: [B, N, latent_dim] - Log variance of latent tokens

        其中 N = num_latent_queries (固定数量的 latent tokens)
        """
        B, _, H, T = x.shape
        x_input = x

        # Concatenate conditions
        if self.param_cond_num > 0 and param_cond is not None:
            param_expanded = param_cond.view(B, self.param_cond_num, 1, 1).expand(B, -1, H, T)
            x_input = torch.cat([x_input, param_expanded], dim=1)

        if self.spatial_cond_num > 0 and spatial_cond is not None:
            spatial_expanded = spatial_cond.unsqueeze(-1).expand(B, -1, H, T)
            x_input = torch.cat([x_input, spatial_expanded], dim=1)

        if self.st_cond_num > 0 and st_cond is not None:
            x_input = torch.cat([x_input, st_cond], dim=1)

        # Add positional encoding
        if self.use_pos_encoding:
            pos_enc = self._compute_pos_enc((H, T), x.device)
            pos_enc = pos_enc.unsqueeze(0).expand(B, -1, -1, -1)
            x_input = torch.cat([x_input, pos_enc], dim=1)

        # ViT + Perceiver
        h = self.backbone(x_input)  # [B, L, vit_dim] (L = num_patches)
        h = self.perceiver(h)  # [B, N, vit_dim] (N = num_latent_queries)

        # Project to latent (per token)
        mu = self.fc_mu(h)  # [B, N, latent_dim]
        logvar = self.fc_logvar(h)  # [B, N, latent_dim]
        return mu, logvar


class ViTEncoder2D(nn.Module):
    """
    ViT-based Encoder for 2D spatial + time data (e.g., Kolmogorov flow).

    FunDiff Architecture (参考 https://arxiv.org/html/2506.07902v2):
    - ViT Backbone → Perceiver → FC → (mu, logvar)
    - 输出 N 个 latent tokens: [B, N, latent_dim]
    - 没有 mean pooling! Perceiver 输出直接投影到 latent space

    Output: token format latent [B, N, latent_dim] where N = num_latent_queries
    """

    def __init__(
        self,
        in_channels=2,
        latent_dim=256,
        param_cond_num=0,
        spatial_cond_num=0,
        st_cond_num=0,
        use_pos_encoding=True,
        pos_enc_dim=32,
        num_scales=4,
        vit_dim=256,
        vit_depth=4,
        vit_heads=4,
        vit_patch_size=4,
        num_latent_queries=256,
        perceiver_depth=4,
    ):
        """
        Args:
            vit_patch_size: int or tuple (spatial_patch_h, spatial_patch_w, temporal_patch)
                           For 2D data [B,C,H,W,T]: (H_patch, W_patch, T_patch)
        """
        super().__init__()
        self.param_cond_num = param_cond_num
        self.spatial_cond_num = spatial_cond_num
        self.st_cond_num = st_cond_num
        self.use_pos_encoding = use_pos_encoding
        self.latent_dim = latent_dim

        # Positional encoding
        actual_pos_enc_dim = 0
        if use_pos_encoding:
            spatial_pos_dim = int(pos_enc_dim * 0.75)
            temporal_pos_dim = pos_enc_dim - spatial_pos_dim
            spatial_scales = num_scales
            temporal_scales = max(2, num_scales // 2)

            spatial_pos_dim = max(spatial_pos_dim, 2 * spatial_scales)
            temporal_pos_dim = max(temporal_pos_dim, 2 * temporal_scales)
            if spatial_pos_dim % (2 * spatial_scales) != 0:
                spatial_pos_dim = ((spatial_pos_dim // (2 * spatial_scales)) + 1) * (
                    2 * spatial_scales
                )
            if temporal_pos_dim % (2 * temporal_scales) != 0:
                temporal_pos_dim = ((temporal_pos_dim // (2 * temporal_scales)) + 1) * (
                    2 * temporal_scales
                )

            self.spatial_pos_enc = MultiScaleFourierFeatures(
                2, spatial_pos_dim, spatial_scales, 1.0, 2.0
            )
            self.temporal_pos_enc = MultiScaleFourierFeatures(
                1, temporal_pos_dim, temporal_scales, 0.25, 2.0
            )
            actual_pos_enc_dim = spatial_pos_dim + temporal_pos_dim

        # Input channels
        actual_in_channels = (
            in_channels + param_cond_num + spatial_cond_num + st_cond_num + actual_pos_enc_dim
        )

        # ViT Backbone (3D for 2D spatial + time)
        self.backbone = ViTBackbone(
            input_dim=actual_in_channels,
            embed_dim=vit_dim,
            depth=vit_depth,
            num_heads=vit_heads,
            patch_size=vit_patch_size,
            conv_dim=3,
            use_transformer=False,  # FunDiff: 不在 backbone 使用 Transformer
        )

        # Perceiver (Cross-Attn 压缩 + Self-Attn 精炼)
        # FunDiff 架构: PatchEmbed+PosEnc → Perceiver(Cross-Attn, depth=2) → SelfAttn × depth
        self.perceiver = PerceiverModule(
            dim=vit_dim,
            num_heads=vit_heads,
            num_latent_queries=num_latent_queries,
            num_self_attn_layers=perceiver_depth,  # Self-Attention 层数 (在 Cross-Attn 之后)
            perceiver_cross_depth=2,  # FunDiff 默认: Cross-Attention 层数 = 2
            mlp_ratio=2,  # FunDiff 默认 mlp_ratio
        )

        # Projection to latent (per token, no pre_latent_fc pooling)
        # 每个 token 独立投影到 (mu, logvar)
        self.fc_mu = nn.Linear(vit_dim, latent_dim)
        self.fc_logvar = nn.Linear(vit_dim, latent_dim)

        # Cache
        self._cached_pos_enc = None
        self._cached_shape = None

    def _compute_pos_enc(self, shape, device):
        """Compute and cache positional encoding for 2D+T."""
        if self._cached_pos_enc is not None and self._cached_shape == shape:
            if self._cached_pos_enc.device == device:
                return self._cached_pos_enc
            self._cached_pos_enc = self._cached_pos_enc.to(device)
            return self._cached_pos_enc

        H, W, T = shape

        # 2D spatial
        grid_h = torch.linspace(0, 1, H, device=device)
        grid_w = torch.linspace(0, 1, W, device=device)
        grid_spatial = torch.stack(torch.meshgrid(grid_h, grid_w, indexing="ij"), dim=-1)
        spatial_enc = self.spatial_pos_enc(grid_spatial).unsqueeze(2).expand(-1, -1, T, -1)

        # Temporal
        grid_t = torch.linspace(0, 1, T, device=device).unsqueeze(-1)
        temporal_enc = self.temporal_pos_enc(grid_t).unsqueeze(0).unsqueeze(0).expand(H, W, -1, -1)

        pos_enc = torch.cat([spatial_enc, temporal_enc], dim=-1).permute(3, 0, 1, 2)

        self._cached_pos_enc = pos_enc
        self._cached_shape = shape
        return pos_enc

    def forward(self, x, param_cond=None, spatial_cond=None, st_cond=None):
        """
        Args:
            x: [B, C, H, W, T] - Input field
            param_cond: [B, param_cond_num]
            spatial_cond: [B, spatial_cond_num, H, W]
            st_cond: [B, st_cond_num, H, W, T]
        Returns:
            mu: [B, N, latent_dim] - Mean of latent tokens
            logvar: [B, N, latent_dim] - Log variance of latent tokens

        其中 N = num_latent_queries (固定数量的 latent tokens)
        """
        B, _, H, W, T = x.shape
        x_input = x

        if self.param_cond_num > 0 and param_cond is not None:
            param_expanded = param_cond.view(B, self.param_cond_num, 1, 1, 1).expand(B, -1, H, W, T)
            x_input = torch.cat([x_input, param_expanded], dim=1)

        if self.spatial_cond_num > 0 and spatial_cond is not None:
            spatial_expanded = spatial_cond.unsqueeze(-1).expand(B, -1, H, W, T)
            x_input = torch.cat([x_input, spatial_expanded], dim=1)

        if self.st_cond_num > 0 and st_cond is not None:
            x_input = torch.cat([x_input, st_cond], dim=1)

        if self.use_pos_encoding:
            pos_enc = self._compute_pos_enc((H, W, T), x.device)
            pos_enc = pos_enc.unsqueeze(0).expand(B, -1, -1, -1, -1)
            x_input = torch.cat([x_input, pos_enc], dim=1)

        # ViT + Perceiver
        h = self.backbone(x_input)  # [B, L, vit_dim] (L = num_patches)
        h = self.perceiver(h)  # [B, N, vit_dim] (N = num_latent_queries)

        # Project to latent (per token, no pooling)
        mu = self.fc_mu(h)  # [B, N, latent_dim]
        logvar = self.fc_logvar(h)  # [B, N, latent_dim]
        return mu, logvar


# ============================================================================
# ViT Decoder (Cross-Attention based)
# ============================================================================


class ViTDecoder(nn.Module):
    """
    ViT-based Decoder using Cross-Attention (FunDiff Architecture).

    FunDiff 架构 (参考 https://arxiv.org/html/2506.07902v2):
    - Memory: 直接使用 Encoder 输出的 N 个 latent tokens (NO expansion!)
    - Query: Coordinates → Fourier Features → [B, M, hidden_dim]
    - Cross-Attention: Query attends to Memory
    - Output FFN

    维度变化:
        Memory (from encoder): [B, N, latent_dim] → [B, N, hidden_dim]
        Query coords: [B, M, coord_dim] → Fourier → [B, M, hidden_dim]
        Cross-Attention: [B, M, hidden_dim]
        Output: [B, M, total_out_dim]

    注意: 不再有 num_memory_tokens 参数! Memory tokens 数量由 encoder 决定.
    """

    def __init__(
        self,
        latent_dim,
        coord_dim,
        hidden_dim=256,
        num_layers=4,
        nhead=4,
        out_channels=1,
        param_cond_num=0,
        spatial_cond_num=0,
        st_cond_num=0,
        fourier_scales=4,
        conditional=False,
        spatial_dim=2,
        num_memory_tokens=None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.param_cond_num = param_cond_num
        self.spatial_cond_num = spatial_cond_num
        self.st_cond_num = st_cond_num
        self.coord_dim = coord_dim
        self.out_channels = out_channels  # 物理场通道 (u, v)
        self.spatial_dim = spatial_dim  # 1 for 1D, 2 for 2D
        self.conditional = conditional  # 是否在decoder输入端加入条件

        # Total output dim = out_channels + param_cond + spatial_cond + st_cond
        self.total_out_dim = out_channels + param_cond_num + spatial_cond_num + st_cond_num

        # 如果conditional模式，decoder输入端需要condition信息
        self.cond_input_dim = (param_cond_num + spatial_cond_num + st_cond_num) if conditional else 0

        # Coordinate Fourier Features
        self.coord_fourier = MultiScaleFourierFeatures(
            coord_dim, hidden_dim, num_scales=fourier_scales
        )

        # Query embedding (Fourier + optional conditions -> hidden_dim)
        self.coord_embed = nn.Linear(hidden_dim + self.cond_input_dim, hidden_dim)

        # Memory projection: 直接投影 encoder tokens 到 hidden_dim
        # 不再扩展! 输入是 [B, N, latent_dim], 输出是 [B, N, hidden_dim]
        self.mem_proj = nn.Linear(latent_dim, hidden_dim)

        # 纯 Cross-Attention Decoder (不使用 Self-Attention!)
        # 论文: "The core of our decoder uses embedded coordinates x_0 as queries,
        #        with the encoder output z_L serving as both keys and values
        #        in a series of K cross-attention Transformer blocks"
        # Self-Attention 会让不同坐标的 query 变得相似，降低空间分辨率
        self.cross_attn_layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln_q": nn.LayerNorm(hidden_dim),
                        "ln_kv": nn.LayerNorm(hidden_dim),
                        "cross_attn": nn.MultiheadAttention(hidden_dim, nhead, batch_first=True),
                        "ln_ffn": nn.LayerNorm(hidden_dim),
                        "ffn": nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim * 4),
                            nn.GELU(),
                            nn.Linear(hidden_dim * 4, hidden_dim),
                        ),
                    }
                )
                for _ in range(num_layers)
            ]
        )

        # FFN Output Head - 更深的输出网络以保留空间差异
        # 问题诊断: LayerNorm 会归一化掉不同样本之间的差异！
        # 解决方案: 移除 LayerNorm，使用 BatchNorm 或直接移除
        #
        # 注意: 不使用 LayerNorm 在 output head，因为:
        # 1. LN 会把每个位置归一化到相同统计量，抹平样本差异
        # 2. Output head 的目的是保留不同位置/样本的差异
        self.output_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, self.total_out_dim),
        )

        # 初始化最后一层以保留差异
        self._init_output_layer()

    def _init_output_layer(self):
        """
        初始化输出层 - 使用正常的 Xavier 初始化。
        之前 gain=0.1 导致差异被严重压缩！

        注意: 移除了 LayerNorm 后，索引变化：
        - output_ffn[0]: Linear(hidden_dim, hidden_dim)
        - output_ffn[1]: GELU
        - output_ffn[2]: Linear(hidden_dim, hidden_dim // 2)
        - output_ffn[3]: GELU
        - output_ffn[4]: Linear(hidden_dim // 2, out_dim)
        """
        # 获取最后一层 Linear - 使用正常初始化
        last_linear = self.output_ffn[-1]  # Linear(hidden_dim // 2, out_dim)
        nn.init.xavier_uniform_(last_linear.weight, gain=1.0)
        if last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)

        # 对倒数第二个 Linear 也使用正常初始化
        second_last = self.output_ffn[-3]  # Linear(hidden_dim, hidden_dim // 2)
        nn.init.xavier_uniform_(second_last.weight, gain=1.0)
        if second_last.bias is not None:
            nn.init.zeros_(second_last.bias)

    def _sample_conditions_for_input(self, coords, param_cond, spatial_cond, st_cond):
        """
        Sample conditions at query coordinates for decoder input (conditional mode only).
        Only used when self.conditional=True.
        """
        if not self.conditional:
            return None

        B, N, _ = coords.shape
        cond_parts = []

        # param_cond: broadcast to all coordinates
        if param_cond is not None and self.param_cond_num > 0:
            cond_parts.append(param_cond.unsqueeze(1).expand(-1, N, -1))

        # spatial_cond: sample at spatial coordinates
        if spatial_cond is not None and self.spatial_cond_num > 0:
            if self.spatial_dim == 1:
                spatial_coords = coords[..., :1]
                grid = spatial_coords.unsqueeze(2) * 2.0 - 1.0
                spatial_cond_2d = spatial_cond.unsqueeze(2)
                sampled = F.grid_sample(spatial_cond_2d, grid, align_corners=False, mode="bilinear")
                cond_parts.append(sampled.squeeze(2).transpose(1, 2))
            elif self.spatial_dim == 2:
                spatial_coords = coords[..., :2]
                grid = spatial_coords.unsqueeze(2) * 2.0 - 1.0
                sampled = F.grid_sample(spatial_cond, grid, align_corners=False, mode="bilinear")
                cond_parts.append(sampled.squeeze(-1).transpose(1, 2))

        # st_cond: sample at spatiotemporal coordinates
        if st_cond is not None and self.st_cond_num > 0:
            if self.spatial_dim == 1:
                grid = coords.unsqueeze(2) * 2.0 - 1.0
                sampled = F.grid_sample(st_cond, grid, align_corners=False, mode="bilinear")
                cond_parts.append(sampled.squeeze(-1).transpose(1, 2))
            elif self.spatial_dim == 2:
                grid = coords.view(B, N, 1, 1, 3) * 2.0 - 1.0
                sampled = F.grid_sample(st_cond, grid, align_corners=False, mode="trilinear")
                cond_parts.append(sampled.squeeze(-1).squeeze(-1).transpose(1, 2))

        if cond_parts:
            return torch.cat(cond_parts, dim=-1)
        return None

    def forward(self, z, coords, param_cond=None, spatial_cond=None, st_cond=None):
        """
        Args:
            z: [B, N, latent_dim] - Latent TOKENS from encoder (包含位置编码!)
            coords: [B, M, coord_dim] - Query coordinates in [0, 1]
            param_cond: [B, param_cond_num] (only used if conditional=True)
            spatial_cond: [B, spatial_cond_num, H, (W)] (only used if conditional=True)
            st_cond: [B, st_cond_num, H, (W), T] (only used if conditional=True)
        Returns:
            output: [B, M, total_out_dim]
            Output channel order: [out_channels (u,v,...), param_cond (μ,...), spatial_cond (f,...), st_cond]

        关键: Cross-Attention 如何工作:
        - Query: 坐标 → Fourier Features (提供查询位置信息)
        - Memory: Encoder tokens (包含 latent_pos_enc, 提供记忆位置身份)
        - Attention: Query 根据坐标位置，从不同 Memory tokens 收集相关信息

        位置编码流动:
        1. Encoder ViT: 输入 patches 有 ViT 位置编码
        2. Perceiver: 输出 tokens 有 latent_pos_enc (已添加)
        3. Decoder: Query 有 coord_fourier 编码, Memory 继承位置信息
        """
        B = z.shape[0]
        N_mem = z.shape[1]  # Number of memory tokens (with position encoding)
        M = coords.shape[1]  # Number of query coordinates

        # Memory: project encoder tokens to decoder hidden_dim
        # z 已经包含 latent_pos_enc，投影后保留位置信息
        # [B, N, latent_dim] -> [B, N, hidden_dim]
        mem = self.mem_proj(z)  # [B, N, hidden_dim]

        # Query: Fourier encode coordinates
        coords_enc = self.coord_fourier(coords)  # [B, M, hidden_dim]

        # Build query input
        if self.conditional:
            # Sample conditions at query coordinates for decoder input
            c_expanded = self._sample_conditions_for_input(coords, param_cond, spatial_cond, st_cond)
            if c_expanded is not None:
                query_input = torch.cat([coords_enc, c_expanded], dim=-1)
            else:
                if self.cond_input_dim > 0:
                    zero_cond = torch.zeros(
                        B, M, self.cond_input_dim, device=coords.device, dtype=coords.dtype
                    )
                    query_input = torch.cat([coords_enc, zero_cond], dim=-1)
                else:
                    query_input = coords_enc
        else:
            # Unconditional mode: only use coordinates
            if self.cond_input_dim > 0:
                zero_cond = torch.zeros(
                    B, M, self.cond_input_dim, device=coords.device, dtype=coords.dtype
                )
                query_input = torch.cat([coords_enc, zero_cond], dim=-1)
            else:
                query_input = coords_enc

        query = self.coord_embed(query_input)  # [B, M, hidden_dim]

        # 纯 Cross-Attention Decoder (无 Self-Attention)
        # 每个 query 独立地从 memory 中收集信息
        out = query
        for layer in self.cross_attn_layers:
            # Cross-Attention: query attends to memory
            q = layer["ln_q"](out)
            kv = layer["ln_kv"](mem)
            attn_out, _ = layer["cross_attn"](q, kv, kv, need_weights=False)
            out = out + attn_out

            # FFN
            out = out + layer["ffn"](layer["ln_ffn"](out))

        # FFN Output: [B, M, total_out_dim]
        # Channel order: [out_channels, param_cond, spatial_cond, st_cond]
        output = self.output_ffn(out)

        return output


# ============================================================================
# Function Autoencoder (完整模型)
# ============================================================================


class FunctionAutoencoder1D(nn.Module):
    """
    Function Autoencoder for 1D spatial + time data (Burgers equation).

    FunDiff Architecture (参考 https://arxiv.org/html/2506.07902v2):
    - Encoder: ViTEncoder1D (ViT + Perceiver) → [B, N, latent_dim] latent tokens
    - Decoder: ViTDecoder (Cross-Attention) 直接使用 encoder tokens 作为 memory

    关键变化 (相比之前的架构):
    - 潜在表示是 [B, N, D] tokens, 不是 [B, D] vector
    - 没有 mean pooling 信息瓶颈
    - Decoder 直接使用 encoder tokens 作为 cross-attention memory

    维度变化:
        Input: [B, 1, 1024, 16]

        Encoder:
            ViT patches (8x2): [B, 128*8=1024, vit_dim=128]
            Perceiver (N=64): [B, 64, 128]
            FC projection: [B, 64, latent_dim=128]

        Decoder:
            Memory (from encoder): [B, 64, hidden_dim=256]
            Query coords: [B, 16384, 2]
            Fourier features: [B, 16384, 256]
            Cross-Attention: [B, 16384, 256]
            Output: [B, 16384, 1]
    """

    def __init__(self, config):
        super().__init__()

        model_cfg = config["model"]
        enc_cfg = config["model"]["encoder"]
        dec_cfg = config["model"]["decoder"]

        self.latent_dim = model_cfg["latent_dim"]
        self.only_kl = model_cfg.get("only_KLRegularization", True)

        # Condition numbers
        self.out_channels = model_cfg["out_channels"]
        self.param_cond_num = model_cfg["param_cond_num"]
        self.spatial_cond_num = model_cfg["spatial_cond_num"]
        self.st_cond_num = model_cfg["st_cond_num"]

        # Conditional mode: type="conditional" means conditions are fed to decoder input
        self.conditional = model_cfg["type"] == "conditional"

        # Number of latent tokens (from encoder)
        self.num_latent_queries = enc_cfg["num_latent_queries"]

        # Encoder (outputs [B, N, latent_dim] tokens)
        self.encoder = ViTEncoder1D(
            in_channels=self.out_channels,
            latent_dim=self.latent_dim,
            param_cond_num=self.param_cond_num,
            spatial_cond_num=self.spatial_cond_num,
            st_cond_num=self.st_cond_num,
            use_pos_encoding=enc_cfg["use_pos_enc"],
            pos_enc_dim=enc_cfg["pos_enc_dim"],
            num_scales=enc_cfg["num_scales"],
            vit_dim=enc_cfg["vit_dim"],
            vit_depth=enc_cfg["vit_depth"],
            vit_heads=enc_cfg["vit_heads"],
            vit_patch_size=enc_cfg["vit_patch_size"],
            num_latent_queries=enc_cfg["num_latent_queries"],
            perceiver_depth=enc_cfg["perceiver_depth"],
        )

        # Decoder (directly uses encoder tokens as memory)
        coord_dim = 2  # (x, t)
        self.decoder = ViTDecoder(
            latent_dim=self.latent_dim,
            coord_dim=coord_dim,
            hidden_dim=dec_cfg["vit_hidden_dim"],
            num_layers=dec_cfg["vit_layers"],
            nhead=dec_cfg["vit_heads"],
            out_channels=self.out_channels,
            param_cond_num=self.param_cond_num,
            spatial_cond_num=self.spatial_cond_num,
            st_cond_num=self.st_cond_num,
            fourier_scales=dec_cfg["vit_fourier_scales"],
            conditional=self.conditional,
            spatial_dim=1,
            # 注意: 不再需要 num_memory_tokens, memory tokens 数量由 encoder 决定
        )

    def encode(self, x, param_cond=None, spatial_cond=None, st_cond=None):
        """
        Returns:
            mu: [B, N, latent_dim] - Mean of latent tokens
            logvar: [B, N, latent_dim] - Log variance of latent tokens
        """
        return self.encoder(x, param_cond, spatial_cond, st_cond)

    def reparameterize(self, mu, logvar):
        """
        Args:
            mu: [B, N, latent_dim]
            logvar: [B, N, latent_dim]
        Returns:
            z: [B, N, latent_dim]
        """
        if self.only_kl:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, coords, param_cond=None, spatial_cond=None, st_cond=None):
        """
        Args:
            z: [B, N, latent_dim] - Latent tokens
            coords: [B, M, 2] - Query coordinates
        Returns:
            output: [B, M, total_out_dim]
        """
        return self.decoder(z, coords, param_cond, spatial_cond, st_cond)

    def forward(self, x, coords, param_cond=None, spatial_cond=None, st_cond=None):
        """
        Args:
            x: [B, C, H, T] - Input field
            coords: [B, M, 2] - Query coordinates
        Returns:
            recon: [B, M, total_out_dim]
            mu: [B, N, latent_dim]
            logvar: [B, N, latent_dim]
        """
        mu, logvar = self.encode(x, param_cond, spatial_cond, st_cond)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, coords, param_cond, spatial_cond, st_cond)
        return recon, mu, logvar


class FunctionAutoencoder2D(nn.Module):
    """
    Function Autoencoder for 2D spatial + time data (Kolmogorov flow).

    FunDiff Architecture (参考 https://arxiv.org/html/2506.07902v2):
    - Encoder: ViTEncoder2D (ViT + Perceiver) → [B, N, latent_dim] latent tokens
    - Decoder: ViTDecoder (Cross-Attention) 直接使用 encoder tokens 作为 memory

    关键变化 (相比之前的架构):
    - 潜在表示是 [B, N, D] tokens, 不是 [B, D] vector
    - 没有 mean pooling 信息瓶颈
    - Decoder 直接使用 encoder tokens 作为 cross-attention memory
    """

    def __init__(self, config):
        super().__init__()

        model_cfg = config["model"]
        enc_cfg = config["model"]["encoder"]
        dec_cfg = config["model"]["decoder"]

        self.latent_dim = model_cfg["latent_dim"]
        self.only_kl = model_cfg.get("only_KLRegularization", True)

        # Condition numbers
        self.out_channels = model_cfg["out_channels"]
        self.param_cond_num = model_cfg["param_cond_num"]
        self.spatial_cond_num = model_cfg["spatial_cond_num"]
        self.st_cond_num = model_cfg["st_cond_num"]

        # Conditional mode: type="conditional" means conditions are fed to decoder input
        self.conditional = model_cfg["type"] == "conditional"

        # Number of latent tokens (from encoder)
        self.num_latent_queries = enc_cfg["num_latent_queries"]

        # Encoder (outputs [B, N, latent_dim] tokens)
        self.encoder = ViTEncoder2D(
            in_channels=self.out_channels,
            latent_dim=self.latent_dim,
            param_cond_num=self.param_cond_num,
            spatial_cond_num=self.spatial_cond_num,
            st_cond_num=self.st_cond_num,
            use_pos_encoding=enc_cfg["use_pos_enc"],
            pos_enc_dim=enc_cfg["pos_enc_dim"],
            num_scales=enc_cfg["num_scales"],
            vit_dim=enc_cfg["vit_dim"],
            vit_depth=enc_cfg["vit_depth"],
            vit_heads=enc_cfg["vit_heads"],
            vit_patch_size=enc_cfg["vit_patch_size"],
            num_latent_queries=enc_cfg["num_latent_queries"],
            perceiver_depth=enc_cfg["perceiver_depth"],
        )

        # Decoder (directly uses encoder tokens as memory)
        coord_dim = 3  # (x, y, t)
        self.decoder = ViTDecoder(
            latent_dim=self.latent_dim,
            coord_dim=coord_dim,
            hidden_dim=dec_cfg["vit_hidden_dim"],
            num_layers=dec_cfg["vit_layers"],
            nhead=dec_cfg["vit_heads"],
            out_channels=self.out_channels,
            param_cond_num=self.param_cond_num,
            spatial_cond_num=self.spatial_cond_num,
            st_cond_num=self.st_cond_num,
            fourier_scales=dec_cfg["vit_fourier_scales"],
            conditional=self.conditional,
            spatial_dim=2,
        )

    def encode(self, x, param_cond=None, spatial_cond=None, st_cond=None):
        """
        Returns:
            mu: [B, N, latent_dim] - Mean of latent tokens
            logvar: [B, N, latent_dim] - Log variance of latent tokens
        """
        return self.encoder(x, param_cond, spatial_cond, st_cond)

    def reparameterize(self, mu, logvar):
        """
        Args:
            mu: [B, N, latent_dim]
            logvar: [B, N, latent_dim]
        Returns:
            z: [B, N, latent_dim]
        """
        if self.only_kl:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, coords, param_cond=None, spatial_cond=None, st_cond=None):
        """
        Args:
            z: [B, N, latent_dim] - Latent tokens
            coords: [B, M, 3] - Query coordinates
        Returns:
            output: [B, M, total_out_dim]
        """
        return self.decoder(z, coords, param_cond, spatial_cond, st_cond)

    def forward(self, x, coords, param_cond=None, spatial_cond=None, st_cond=None):
        """
        Args:
            x: [B, C, H, W, T] - Input field
            coords: [B, M, 3] - Query coordinates
        Returns:
            recon: [B, M, total_out_dim]
            mu: [B, N, latent_dim]
            logvar: [B, N, latent_dim]
        """
        mu, logvar = self.encode(x, param_cond, spatial_cond, st_cond)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, coords, param_cond, spatial_cond, st_cond)
        return recon, mu, logvar
