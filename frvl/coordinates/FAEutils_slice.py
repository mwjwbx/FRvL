"""Slice aggregation encoder for discretization-consistent function latents."""

from __future__ import annotations

import math
import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from frvl.coordinates.faster_slice import raw_slice_sums, project_slice_sums
from frvl.coordinates.local_continuous_tokens import (
    FixedCenterContinuousTokens,
    FixedCenterSpacetimeTokens,
    OverlappingSpacetimeTokens,
    physical_position_encoding,
    physical_quadrature_weights,
)
from frvl.coordinates.physical_token_attention import (
    physical_token_attention,
    add_token_encoding,
    SupportedTokenLayerNorm,
)

from frvl.autoencoder import (
    MultiScaleFourierFeatures,
    PerceiverModule,
    ViTDecoder,
)


class SlicePerceiverEncoder2D(nn.Module):
    """Map a 2D space-time point set to a fixed set of latent tokens."""

    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 128,
        param_cond_num: int = 0,
        spatial_cond_num: int = 0,
        st_cond_num: int = 0,
        use_pos_encoding: bool = True,
        pos_enc_dim: int = 32,
        num_scales: int = 8,
        point_hidden_dim: int = 256,
        feature_dim: int = 256,
        num_slices: int = 256,
        num_latent_queries: int = 256,
        num_heads: int = 8,
        perceiver_cross_depth: int = 2,
        perceiver_depth: int = 4,
        perceiver_mlp_ratio: int = 2,
        slice_chunk_size: int = 4096,
        checkpoint_chunks: bool = True,
        periodic_spatial: bool = False,
        aggregation_eps: float = 1e-6,
        assignment_init: str = "xavier_uniform",
        learnable_temperature: bool = False,
        temperature_init: float = 1.0,
        temperature_min: float = 1e-2,
        temperature_max: float = 1.0,
        temperature_mode: str = "scalar",
        max_encoder_points: Optional[int] = None,
        local_branch: Optional[dict] = None,
        faster_slice: bool = False,
        pre_perceiver_depth: int = 0,
        aggregation_mlp_position: str = "pre",
        aggregation_projection: str = "mlp",
        use_perceiver: bool = True,
        perceiver_num_heads: Optional[int] = None,
        slice_identity: bool = False,
        slice_identity_init_std: float = 1e-3,
        slice_identity_max_ratio: float = 0.1,
        branch_norm: str = "none",
    ) -> None:
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError("feature_dim must be divisible by num_heads")
        if min(num_slices, num_latent_queries, slice_chunk_size) <= 0:
            raise ValueError("num_slices, num_latent_queries, and slice_chunk_size must be positive")

        self.param_cond_num = int(param_cond_num)
        self.spatial_cond_num = int(spatial_cond_num)
        self.st_cond_num = int(st_cond_num)
        self.use_pos_encoding = bool(use_pos_encoding)
        self.num_slices = int(num_slices)
        self.num_orientation_heads = int(num_heads)
        self.head_dim = int(feature_dim) // self.num_orientation_heads
        self.num_latent_queries = int(num_latent_queries)
        self.slice_chunk_size = int(slice_chunk_size)
        self.checkpoint_chunks = bool(checkpoint_chunks)
        self.faster_slice = bool(faster_slice)
        if aggregation_mlp_position not in ("pre", "post"):
            raise ValueError("aggregation_mlp_position must be 'pre' or 'post'")
        self.aggregation_mlp_position = aggregation_mlp_position
        aggregation_projection = str(aggregation_projection).lower()
        if aggregation_projection not in ("mlp", "linear"):
            raise ValueError("aggregation_projection must be 'mlp' or 'linear'")
        self.aggregation_projection = aggregation_projection
        self.periodic_spatial = bool(periodic_spatial)
        self.aggregation_eps = float(aggregation_eps)
        self.learnable_temperature = bool(learnable_temperature)
        self.temperature_min = float(temperature_min)
        self.temperature_max = float(temperature_max)
        self.temperature_mode = str(temperature_mode).lower()
        # Legacy configs remain loadable, but cannot truncate encoder input.
        self.max_encoder_points = None
        if max_encoder_points is not None:
            warnings.warn(
                "max_encoder_points is ignored by the 2D slice encoder: all "
                "space-time points are aggregated. Use slice_chunk_size to "
                "control working memory, not input coverage.",
                UserWarning,
                stacklevel=2,
            )
        if self.temperature_mode not in {"scalar", "pointwise"}:
            raise ValueError("temperature_mode must be 'scalar' or 'pointwise'")
        if self.temperature_mode == "pointwise":
            if not self.temperature_min < temperature_init < self.temperature_max:
                raise ValueError("Pointwise temperature_init must lie strictly between min and max")
        elif temperature_init <= self.temperature_min:
            raise ValueError("temperature_init must be greater than temperature_min")

        actual_pos_enc_dim = 0
        if self.use_pos_encoding:
            spatial_pos_dim = int(pos_enc_dim * 0.75)
            temporal_pos_dim = pos_enc_dim - spatial_pos_dim
            spatial_scales = int(num_scales)
            temporal_scales = max(2, spatial_scales // 2)
            spatial_pos_dim = self._compatible_fourier_dim(spatial_pos_dim, spatial_scales)
            temporal_pos_dim = self._compatible_fourier_dim(temporal_pos_dim, temporal_scales)
            self.spatial_pos_enc = MultiScaleFourierFeatures(
                2, spatial_pos_dim, spatial_scales, 1.0, 2.0
            )
            self.temporal_pos_enc = MultiScaleFourierFeatures(
                1, temporal_pos_dim, temporal_scales, 0.25, 2.0
            )
            actual_pos_enc_dim = spatial_pos_dim + temporal_pos_dim

        point_input_dim = (
            int(in_channels)
            + self.param_cond_num
            + self.spatial_cond_num
            + self.st_cond_num
            + actual_pos_enc_dim
        )
        self.point_mlp = (
            nn.Sequential(
                nn.Linear(point_input_dim, point_hidden_dim),
                nn.GELU(),
                nn.Linear(point_hidden_dim, feature_dim),
                nn.LayerNorm(feature_dim),
            )
            if aggregation_mlp_position == "pre"
            else nn.Identity()
        )
        assignment_dim = feature_dim if aggregation_mlp_position == "pre" else point_input_dim
        if aggregation_mlp_position == "post":
            aggregation_input_dim = self.num_orientation_heads * point_input_dim
            self.psi_ag = (
                nn.Linear(aggregation_input_dim, feature_dim)
                if aggregation_projection == "linear"
                else nn.Sequential(
                    nn.Linear(aggregation_input_dim, point_hidden_dim),
                    nn.GELU(),
                    nn.Linear(point_hidden_dim, feature_dim),
                    nn.LayerNorm(feature_dim),
                )
            )
        else:
            self.psi_ag = nn.Identity()
        self.assignment_proj = nn.Linear(assignment_dim, self.num_orientation_heads * self.num_slices)
        self.value_proj = (
            nn.Linear(feature_dim, self.num_orientation_heads * self.head_dim)
            if aggregation_mlp_position == "pre"
            else None
        )
        if assignment_init != "xavier_uniform":
            raise ValueError(f"Unsupported assignment_init: {assignment_init}")
        nn.init.xavier_uniform_(self.assignment_proj.weight)
        nn.init.zeros_(self.assignment_proj.bias)
        if self.temperature_mode == "pointwise":
            self.temperature_proj = nn.Linear(assignment_dim, self.num_orientation_heads)
            nn.init.zeros_(self.temperature_proj.weight)
            fraction = (temperature_init - self.temperature_min) / (
                self.temperature_max - self.temperature_min
            )
            nn.init.constant_(
                self.temperature_proj.bias,
                math.log(fraction / (1.0 - fraction)),
            )
            if not self.learnable_temperature:
                self.temperature_proj.requires_grad_(False)
        else:
            raw_temperature = torch.log(
                torch.expm1(torch.tensor(float(temperature_init) - self.temperature_min))
            )
            if self.learnable_temperature:
                self.raw_temperature = nn.Parameter(raw_temperature)
            else:
                self.register_buffer("raw_temperature", raw_temperature)

        self.use_perceiver = bool(use_perceiver)
        perceiver_heads = num_heads if perceiver_num_heads is None else int(perceiver_num_heads)
        if perceiver_heads <= 0 or feature_dim % perceiver_heads:
            raise ValueError("feature_dim must be divisible by positive perceiver_num_heads")
        self.perceiver = (
            PerceiverModule(
                dim=feature_dim,
                num_heads=perceiver_heads,
                num_latent_queries=self.num_latent_queries,
                num_self_attn_layers=perceiver_depth,
                perceiver_cross_depth=perceiver_cross_depth,
                mlp_ratio=perceiver_mlp_ratio,
            )
            if self.use_perceiver
            else nn.Identity()
        )
        self.fc_mu = nn.Linear(feature_dim, latent_dim)
        self.fc_logvar = nn.Linear(feature_dim, latent_dim)
        local_cfg = dict(local_branch) if local_branch is not None else None
        overlap = local_cfg.pop("overlap_fraction", None) if local_cfg is not None else None
        local_class = (
            FixedCenterSpacetimeTokens
            if local_cfg is not None and local_cfg.pop("spacetime", False)
            else FixedCenterContinuousTokens
        )
        if overlap is not None:
            if local_class is not FixedCenterSpacetimeTokens:
                raise ValueError("Overlap requires joint space-time convolution")
            local_class = OverlappingSpacetimeTokens
            local_cfg["overlap_fraction"] = overlap
        if local_cfg is not None and "nonlinear_residual" in local_cfg:
            if local_class is not OverlappingSpacetimeTokens:
                raise ValueError("Nonlinear residual requires continuous space-time tokens")
            from frvl.coordinates.nonlinear_neighborhood_tokens import NonlinearNeighborhoodTokens

            local_class = NonlinearNeighborhoodTokens
        self.local_branch = (
            local_class(
                spatial_dim=2,
                in_channels=in_channels,
                output_dim=feature_dim,
                periodic=self.periodic_spatial,
                checkpoint_chunks=self.checkpoint_chunks,
                **local_cfg,
            )
            if local_cfg is not None
            else None
        )

        # Normalize complete tokens (including their position/slot codes) before
        # concatenation, so the pre-LN mixer's residual stream is balanced too.
        # Missing config must preserve legacy checkpoint behavior and state keys.
        if branch_norm not in ("none", "layer_norm"):
            raise ValueError("branch_norm must be 'none' or 'layer_norm'")
        if branch_norm != "none" and self.local_branch is None:
            raise ValueError("Branch normalization requires a local branch")
        self.branch_norm = branch_norm
        self.global_token_norm = (
            SupportedTokenLayerNorm(feature_dim, eps=1e-6)
            if branch_norm == "layer_norm"
            else nn.Identity()
        )
        self.local_token_norm = (
            SupportedTokenLayerNorm(feature_dim, eps=1e-6)
            if branch_norm == "layer_norm"
            else nn.Identity()
        )

        self.physical_token_attention = physical_token_attention(
            feature_dim, num_heads, pre_perceiver_depth, perceiver_mlp_ratio
        )
        self.register_parameter("slice_identity", None)
        self.slice_identity_max_ratio = float(slice_identity_max_ratio)
        if slice_identity:
            if (
                not math.isfinite(slice_identity_init_std)
                or slice_identity_init_std <= 0
                or not math.isfinite(self.slice_identity_max_ratio)
                or not 0 < self.slice_identity_max_ratio <= 1
            ):
                raise ValueError("Invalid slice identity initialization or amplitude limit")
            self.slice_identity = nn.Parameter(torch.empty(1, self.num_slices, feature_dim))
            nn.init.normal_(self.slice_identity, std=slice_identity_init_std)
        if not self.use_perceiver:
            if self.local_branch is not None and not isinstance(
                self.local_branch, FixedCenterSpacetimeTokens
            ):
                raise ValueError("Direct latent tokens require a fixed space-time local token count")
            self.num_latent_queries = self.num_slices + (
                self.local_branch.num_centers if self.local_branch is not None else 0
            )
        self._cached_pos_enc: Optional[torch.Tensor] = None
        self._cached_shape: Optional[tuple[int, int, int]] = None

    @staticmethod
    def _compatible_fourier_dim(requested: int, num_scales: int) -> int:
        block = 2 * num_scales
        requested = max(requested, block)
        return ((requested + block - 1) // block) * block

    def assignment_temperature(self) -> torch.Tensor:
        if self.temperature_mode != "scalar":
            raise RuntimeError("Pointwise temperature depends on the point features")
        return (self.temperature_min + F.softplus(self.raw_temperature)).clamp(
            max=self.temperature_max
        )

    def _assignment_temperature(self, features: torch.Tensor) -> torch.Tensor:
        if self.temperature_mode == "scalar":
            return self.assignment_temperature()
        fraction = torch.sigmoid(self.temperature_proj(features).float())
        temperature = self.temperature_min + (self.temperature_max - self.temperature_min) * fraction
        return temperature.unsqueeze(-1)

    def _compute_pos_enc(self, shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
        if self._cached_pos_enc is not None and self._cached_shape == shape:
            if self._cached_pos_enc.device != device:
                self._cached_pos_enc = self._cached_pos_enc.to(device)
            return self._cached_pos_enc

        height, width, time = shape
        if self.periodic_spatial:
            grid_h = torch.arange(height, device=device, dtype=torch.float32) / height
            grid_w = torch.arange(width, device=device, dtype=torch.float32) / width
        else:
            grid_h = torch.linspace(0.0, 1.0, height, device=device)
            grid_w = torch.linspace(0.0, 1.0, width, device=device)
        spatial_grid = torch.stack(torch.meshgrid(grid_h, grid_w, indexing="ij"), dim=-1)
        spatial = self.spatial_pos_enc(spatial_grid)
        spatial = spatial.unsqueeze(2).expand(-1, -1, time, -1)

        grid_t = torch.linspace(0.0, 1.0, time, device=device).unsqueeze(-1)
        temporal = self.temporal_pos_enc(grid_t)
        temporal = temporal.view(1, 1, time, -1).expand(height, width, -1, -1)
        pos_enc = torch.cat((spatial, temporal), dim=-1)

        self._cached_pos_enc = pos_enc
        self._cached_shape = shape
        return pos_enc

    @staticmethod
    def _resize_spatial_condition(condition: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        if condition.shape[-2:] == shape:
            return condition
        return F.interpolate(condition, size=shape, mode="bilinear", align_corners=False)

    @staticmethod
    def _resize_st_condition(condition: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
        if condition.shape[-3:] == shape:
            return condition
        return F.interpolate(condition, size=shape, mode="trilinear", align_corners=False)

    def _point_inputs(
        self,
        x: torch.Tensor,
        param_cond: Optional[torch.Tensor],
        spatial_cond: Optional[torch.Tensor],
        st_cond: Optional[torch.Tensor],
        time_coords=None,
    ) -> torch.Tensor:
        batch, _, height, width, time = x.shape
        parts = [x]

        if self.param_cond_num:
            if param_cond is None:
                param_cond = x.new_zeros(batch, self.param_cond_num)
            param = param_cond.reshape(batch, self.param_cond_num, 1, 1, 1)
            parts.append(param.expand(-1, -1, height, width, time))

        if self.spatial_cond_num:
            if spatial_cond is None:
                spatial_cond = x.new_zeros(batch, self.spatial_cond_num, height, width)
            spatial_cond = self._resize_spatial_condition(spatial_cond, (height, width))
            parts.append(spatial_cond.unsqueeze(-1).expand(-1, -1, -1, -1, time))

        if self.st_cond_num:
            if st_cond is None:
                st_cond = x.new_zeros(batch, self.st_cond_num, height, width, time)
            parts.append(self._resize_st_condition(st_cond, (height, width, time)))

        if self.use_pos_encoding:
            pos = self._compute_pos_enc((height, width, time), x.device)
            pos = pos.permute(3, 0, 1, 2).unsqueeze(0).expand(batch, -1, -1, -1, -1)
            if time_coords is not None:
                pos = physical_position_encoding(self, (height, width, time), time_coords, x.device)
            parts.append(pos.to(dtype=x.dtype))

        point_tensor = torch.cat(parts, dim=1)
        return point_tensor.permute(0, 2, 3, 4, 1).reshape(batch, -1, point_tensor.shape[1])

    @staticmethod
    def _flatten_measure(
        value: Optional[torch.Tensor],
        batch: int,
        shape: tuple[int, int, int],
        device: torch.device,
        name: str,
        default_value: float,
    ) -> torch.Tensor:
        point_count = shape[0] * shape[1] * shape[2]
        if value is None:
            return torch.full(
                (batch, point_count, 1),
                float(default_value),
                device=device,
                dtype=torch.float32,
            )

        value = torch.as_tensor(value, device=device)
        if value.ndim == 3 and tuple(value.shape) == shape:
            value = value.unsqueeze(0)
        elif value.ndim == 5 and value.shape[1] == 1:
            value = value[:, 0]
        elif value.ndim == 1 and value.numel() == point_count:
            value = value.unsqueeze(0)
        elif value.ndim == 3 and value.shape[-1] == 1 and value.shape[1] == point_count:
            value = value[..., 0]

        if value.ndim == 4 and tuple(value.shape[1:]) == shape:
            value = value.reshape(value.shape[0], point_count)
        elif value.ndim == 2 and value.shape[1] == point_count:
            pass
        else:
            raise ValueError(
                f"{name} must match [H,W,T], [B,H,W,T], [B,1,H,W,T], "
                f"[N], or [B,N]; got {tuple(value.shape)}"
            )

        if value.shape[0] == 1 and batch > 1:
            value = value.expand(batch, -1)
        if value.shape[0] != batch:
            raise ValueError(f"{name} batch dimension must be 1 or {batch}")
        value = value.to(dtype=torch.float32)
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")
        if (value < 0).any():
            raise ValueError(f"{name} must be non-negative")
        return value.unsqueeze(-1)

    def _aggregate_chunk(
        self,
        point_inputs: torch.Tensor,
        measure: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.point_mlp(point_inputs)
        batch, points, _ = features.shape
        logits = (
            self.assignment_proj(features)
            .float()
            .view(batch, points, self.num_orientation_heads, self.num_slices)
        )
        assignments = torch.softmax(logits / self._assignment_temperature(features), dim=-1)
        if self.faster_slice or self.aggregation_mlp_position == "post":
            return raw_slice_sums(features, assignments, measure)
        values = (
            self.value_proj(features)
            .float()
            .view(batch, points, self.num_orientation_heads, self.head_dim)
        )
        weighted_assignments = assignments * measure.unsqueeze(-1)
        numerator = torch.einsum("bnhs,bnhd->bhsd", weighted_assignments, values)
        denominator = weighted_assignments.sum(dim=1).unsqueeze(-1)
        return numerator, denominator

    def _add_slice_identity(self, tokens, denominator):
        if self.slice_identity is None:
            return tokens
        supported = denominator.squeeze(-1).sum(1).unsqueeze(-1) > 0
        return (
            add_token_encoding(
                tokens * supported, self.slice_identity * supported, self.slice_identity_max_ratio
            )
            * supported
        )

    def _slice_tokens(
        self,
        point_inputs: torch.Tensor,
        measure: torch.Tensor,
    ) -> torch.Tensor:
        numerator = None
        denominator = None
        for start in range(0, point_inputs.shape[1], self.slice_chunk_size):
            end = min(start + self.slice_chunk_size, point_inputs.shape[1])
            chunk_inputs = point_inputs[:, start:end]
            chunk_measure = measure[:, start:end]
            if self.training and self.checkpoint_chunks:
                chunk_num, chunk_den = checkpoint(
                    self._aggregate_chunk,
                    chunk_inputs,
                    chunk_measure,
                    use_reentrant=False,
                )
            else:
                chunk_num, chunk_den = self._aggregate_chunk(chunk_inputs, chunk_measure)
            numerator = chunk_num if numerator is None else numerator + chunk_num
            denominator = chunk_den if denominator is None else denominator + chunk_den
        if self.aggregation_mlp_position == "post":
            # Aggregate raw field/condition/Fourier features in each head first.
            # Psi_Ag is shared across states and runs only on J tokens, never N points.
            pooled = numerator / denominator.clamp_min(self.aggregation_eps)
            joined = pooled.permute(0, 2, 1, 3).reshape(pooled.shape[0], self.num_slices, -1)
            supported = denominator.squeeze(-1).sum(1).unsqueeze(-1) > 0
            return self._add_slice_identity(self.psi_ag(joined) * supported, denominator)
        tokens = (
            project_slice_sums(numerator, denominator, self.value_proj, self.aggregation_eps)
            if self.faster_slice
            else numerator / denominator.clamp_min(self.aggregation_eps)
        )
        tokens = tokens.permute(0, 2, 1, 3).reshape(tokens.shape[0], self.num_slices, -1)
        return self._add_slice_identity(tokens, denominator)

    def forward(
        self,
        x: torch.Tensor,
        param_cond: Optional[torch.Tensor] = None,
        spatial_cond: Optional[torch.Tensor] = None,
        st_cond: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        quadrature_weights: Optional[torch.Tensor] = None,
        time_coords=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 5:
            raise ValueError(f"Expected x with shape [B,C,H,W,T], got {tuple(x.shape)}")
        batch, _, height, width, time = x.shape
        shape = (height, width, time)
        point_inputs = self._point_inputs(x, param_cond, spatial_cond, st_cond, time_coords)
        mask = self._flatten_measure(valid_mask, batch, shape, x.device, "valid_mask", 1.0)
        weights = (
            self._flatten_measure(
                quadrature_weights, batch, shape, x.device, "quadrature_weights", 1.0
            )
            if quadrature_weights is not None
            else physical_quadrature_weights(
                shape,
                x.device,
                periodic_spatial_dim=2,
                time_coords=time_coords,
                batch_size=batch,
                dtype=torch.float32,
            )
        )
        # Chunking only partitions computation; every input point contributes.
        slice_tokens = self._slice_tokens(point_inputs, mask * weights)
        if self.local_branch is not None:
            kwargs = {} if time_coords is None else {"time_coords": time_coords}
            # Raw local sums have no quadrature weights; global aggregation is unchanged.
            local_measure = mask if getattr(self.local_branch, "raw_sum", False) else mask * weights
            local_tokens = self.local_branch(x, local_measure, **kwargs)
            slice_tokens = self.global_token_norm(slice_tokens)
            local_tokens = self.local_token_norm(local_tokens)
            slice_tokens = torch.cat((slice_tokens, local_tokens), dim=1)
        hidden = self.perceiver(self.physical_token_attention(slice_tokens))
        return self.fc_mu(hidden), self.fc_logvar(hidden)


class FunctionAutoencoder2DSlice(nn.Module):
    """Function autoencoder with slice aggregation and a Perceiver encoder."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        model_cfg = config["model"]
        enc_cfg = model_cfg["encoder"]
        dec_cfg = model_cfg["decoder"]

        self.latent_dim = int(model_cfg["latent_dim"])
        self.only_kl = bool(model_cfg.get("only_KLRegularization", True))
        self.out_channels = int(model_cfg["out_channels"])
        self.param_cond_num = int(model_cfg["param_cond_num"])
        self.spatial_cond_num = int(model_cfg["spatial_cond_num"])
        self.st_cond_num = int(model_cfg["st_cond_num"])
        self.conditional = model_cfg["type"] == "conditional"
        self.num_latent_queries = int(enc_cfg["num_latent_queries"])

        self.encoder = SlicePerceiverEncoder2D(
            in_channels=int(model_cfg["in_channels"]),
            latent_dim=self.latent_dim,
            param_cond_num=self.param_cond_num,
            spatial_cond_num=self.spatial_cond_num,
            st_cond_num=self.st_cond_num,
            use_pos_encoding=bool(enc_cfg.get("use_pos_enc", True)),
            pos_enc_dim=int(enc_cfg.get("pos_enc_dim", 32)),
            num_scales=int(enc_cfg.get("num_scales", 8)),
            point_hidden_dim=int(enc_cfg.get("point_hidden_dim", 256)),
            feature_dim=int(enc_cfg.get("feature_dim", 256)),
            num_slices=int(enc_cfg.get("num_slices", 256)),
            num_latent_queries=self.num_latent_queries,
            num_heads=int(enc_cfg.get("num_heads", 8)),
            perceiver_cross_depth=int(enc_cfg.get("perceiver_cross_depth", 2)),
            perceiver_depth=int(enc_cfg.get("perceiver_depth", 4)),
            perceiver_mlp_ratio=int(enc_cfg.get("perceiver_mlp_ratio", 2)),
            slice_chunk_size=int(enc_cfg.get("slice_chunk_size", 4096)),
            checkpoint_chunks=bool(enc_cfg.get("checkpoint_chunks", True)),
            periodic_spatial=bool(enc_cfg.get("periodic_spatial", False)),
            aggregation_eps=float(enc_cfg.get("aggregation_eps", 1e-6)),
            assignment_init=str(enc_cfg.get("assignment_init", "xavier_uniform")),
            learnable_temperature=bool(enc_cfg.get("learnable_temperature", False)),
            temperature_init=float(enc_cfg.get("temperature_init", 1.0)),
            temperature_min=float(enc_cfg.get("temperature_min", 1e-2)),
            temperature_max=float(enc_cfg.get("temperature_max", 1.0)),
            temperature_mode=str(enc_cfg.get("temperature_mode", "scalar")),
            max_encoder_points=enc_cfg.get("max_encoder_points"),
            local_branch=enc_cfg.get("local_branch"),
            faster_slice=bool(enc_cfg.get("faster_slice", False)),
            pre_perceiver_depth=enc_cfg.get("pre_perceiver_depth", 0),
            aggregation_mlp_position=enc_cfg.get("aggregation_mlp_position", "pre"),
            aggregation_projection=enc_cfg.get("aggregation_projection", "mlp"),
            use_perceiver=bool(enc_cfg.get("use_perceiver", True)),
            perceiver_num_heads=enc_cfg.get("perceiver_num_heads"),
            slice_identity=bool(enc_cfg.get("slice_identity", False)),
            slice_identity_init_std=float(enc_cfg.get("slice_identity_init_std", 1e-3)),
            slice_identity_max_ratio=float(enc_cfg.get("slice_identity_max_ratio", 0.1)),
            branch_norm=enc_cfg.get("branch_norm", "none"),
        )
        self.num_latent_queries = self.encoder.num_latent_queries
        self.decoder = ViTDecoder(
            latent_dim=self.latent_dim,
            coord_dim=3,
            hidden_dim=int(dec_cfg["vit_hidden_dim"]),
            num_layers=int(dec_cfg["vit_layers"]),
            nhead=int(dec_cfg["vit_heads"]),
            out_channels=self.out_channels,
            param_cond_num=self.param_cond_num,
            spatial_cond_num=self.spatial_cond_num,
            st_cond_num=self.st_cond_num,
            fourier_scales=int(dec_cfg["vit_fourier_scales"]),
            conditional=self.conditional,
            spatial_dim=2,
        )

    def encode(
        self,
        x: torch.Tensor,
        param_cond: Optional[torch.Tensor] = None,
        spatial_cond: Optional[torch.Tensor] = None,
        st_cond: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        quadrature_weights: Optional[torch.Tensor] = None,
        time_coords=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(
            x,
            param_cond,
            spatial_cond,
            st_cond,
            valid_mask,
            quadrature_weights,
            time_coords=time_coords,
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.only_kl:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(
        self,
        z: torch.Tensor,
        coords: torch.Tensor,
        param_cond: Optional[torch.Tensor] = None,
        spatial_cond: Optional[torch.Tensor] = None,
        st_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.decoder(z, coords, param_cond, spatial_cond, st_cond)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        param_cond: Optional[torch.Tensor] = None,
        spatial_cond: Optional[torch.Tensor] = None,
        st_cond: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        quadrature_weights: Optional[torch.Tensor] = None,
        time_coords=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(
            x,
            param_cond,
            spatial_cond,
            st_cond,
            valid_mask,
            quadrature_weights,
            time_coords=time_coords,
        )
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, coords, param_cond, spatial_cond, st_cond)
        return recon, mu, logvar
