"""Fixed-physical-center continuous tokens, including legacy nonoverlapping kernels.

Overlapping kernels support either coordinate MLPs or learnable multilinear
control grids. Control-grid kernels accumulate separable basis integrals before
channel mixing; neither input resampling nor per-point channel weights are needed.
"""

from __future__ import annotations

import math
import itertools
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from frvl.autoencoder import MultiScaleFourierFeatures
from frvl.coordinates.physical_token_attention import add_token_encoding


def physical_quadrature_weights(
    shape, device, *, periodic_spatial_dim=0, time_coords=None, batch_size=1, dtype=torch.float32
):
    """Return tensor-product physical quadrature weights as ``[B,N,1]``.

    Spatial periodic axes use midpoint/cell weights ``1/N``.  Non-periodic
    axes and the explicit time axis use trapezoidal weights on the normalized
    physical coordinates.  Thus changing the sample density changes only the
    quadrature discretization, not the continuous integral's scale.
    """
    shape = tuple(int(v) for v in shape)
    if len(shape) < 2 or batch_size <= 0:
        raise ValueError("shape must contain at least one spatial and one time axis")
    spatial = shape[:-1]
    frames = shape[-1]
    vectors = []
    for axis, count in enumerate(spatial):
        if count <= 0:
            raise ValueError("quadrature shape must be positive")
        if axis < int(periodic_spatial_dim):
            vectors.append(torch.full((count,), 1.0 / count, device=device, dtype=dtype))
        elif count == 1:
            vectors.append(torch.ones(1, device=device, dtype=dtype))
        else:
            coords = torch.linspace(0.0, 1.0, count, device=device, dtype=dtype)
            delta = coords.diff()
            weights = torch.empty_like(coords)
            weights[0] = delta[0] * 0.5
            weights[-1] = delta[-1] * 0.5
            weights[1:-1] = 0.5 * (delta[:-1] + delta[1:])
            vectors.append(weights)
    if time_coords is None:
        times = torch.linspace(0.0, 1.0, frames, device=device, dtype=dtype)
        times = times.unsqueeze(0).expand(batch_size, -1)
    else:
        times = torch.as_tensor(time_coords, device=device, dtype=dtype)
        if times.ndim == 1:
            times = times.unsqueeze(0).expand(batch_size, -1)
        if tuple(times.shape) != (batch_size, frames):
            raise ValueError("time_coords must have shape [B,T] or [T]")
    if frames == 1:
        time_weights = torch.ones_like(times)
    else:
        dt = times.diff(dim=-1)
        if (dt <= 0).any() or not torch.isfinite(times).all():
            raise ValueError("time_coords must be finite and strictly increasing")
        time_weights = torch.empty_like(times)
        time_weights[:, 0] = dt[:, 0] * 0.5
        time_weights[:, -1] = dt[:, -1] * 0.5
        time_weights[:, 1:-1] = 0.5 * (dt[:, :-1] + dt[:, 1:])
    spatial_weight = vectors[0]
    for vector in vectors[1:]:
        spatial_weight = spatial_weight.unsqueeze(-1) * vector
    weight = spatial_weight.reshape((1,) + spatial + (1,)) * time_weights.reshape(
        (batch_size,) + (1,) * len(spatial) + (frames,)
    )
    return weight.reshape(batch_size, -1, 1)


def physical_position_encoding(encoder, shape, time_coords, device):
    """Keep spatial Fourier features, replace only the true window-time axis."""
    times = time_coords.to(device=device, dtype=torch.float32)
    if times.ndim != 2 or times.shape[-1] != shape[-1]:
        raise ValueError("Explicit encoder frame times must be [B,T]")
    base = encoder._compute_pos_enc(shape, device)
    temporal = encoder.temporal_pos_enc(times.unsqueeze(-1))
    spatial = (
        base[..., : -temporal.shape[-1]].unsqueeze(0).expand(times.shape[0], *base.shape[:-1], -1)
    )
    temporal = temporal.reshape(times.shape[0], *([1] * (len(shape) - 1)), shape[-1], -1).expand(
        times.shape[0], *shape, -1
    )
    return torch.cat((spatial, temporal), -1).movedim(-1, 1)


class PhysicalFourierInputs(nn.Module):
    """Concatenate field and legacy-ViT-sized Fourier features on physical grids.

    Defaults (16 spatial + 8 temporal) preserve legacy Kol dimensions/scales.
    Burgers uses 32 spatial + 8 temporal features to match its reference ViT.
    Frequencies are fixed checkpoint buffers, not resampled
    when the input resolution changes. Time uses true normalized window times.
    """

    channels = 24

    def __init__(self, spatial_dim, periodic, spatial_features=16, temporal_features=8):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.periodic = periodic
        if (
            type(spatial_features) is not int
            or spatial_features <= 0
            or spatial_features % 16
            or type(temporal_features) is not int
            or temporal_features <= 0
            or temporal_features % 8
        ):
            raise ValueError(
                "Fourier feature counts must be positive multiples of 16 (space) / 8 (time)"
            )
        self.channels = spatial_features + temporal_features
        self.temporal_features = temporal_features
        self.spatial = MultiScaleFourierFeatures(spatial_dim, spatial_features, 8, 1.0, 2.0)
        self.temporal = MultiScaleFourierFeatures(1, temporal_features, 4, 0.25, 2.0)

    def forward(self, x, time_coords=None):
        if x.ndim != self.spatial_dim + 3:
            raise ValueError("Fourier inputs expect [B,C,*space,T]")
        batch, _, *shape = x.shape
        spatial_shape, frames = shape[:-1], shape[-1]
        # Construct coordinates at full precision too; promoting already
        # quantized coordinates inside the Fourier map cannot recover them.
        dtype = torch.float64 if self.spatial.B.dtype == torch.float64 else torch.float32
        axes = [
            (
                torch.arange(n, device=x.device, dtype=dtype) / n
                if self.periodic
                else torch.linspace(0, 1, n, device=x.device, dtype=dtype)
            )
            for n in spatial_shape
        ]
        coordinates = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
        spatial = self.spatial(coordinates).movedim(-1, 0)
        spatial = spatial[None, ..., None].expand(batch, -1, *spatial_shape, frames)
        times = (
            torch.linspace(0, 1, frames, device=x.device, dtype=dtype)
            if time_coords is None
            else torch.as_tensor(time_coords, device=x.device, dtype=dtype)
        )
        if times.ndim == 1:
            times = times[None].expand(batch, -1)
        if (
            times.shape != (batch, frames)
            or not torch.isfinite(times).all()
            or (times < -1e-5).any()
            or (times > 1 + 1e-5).any()
            or (times.diff(dim=-1) <= 0).any()
        ):
            raise ValueError("Fourier times must be increasing normalized window times [B,T]")
        temporal = self.temporal(times[..., None]).movedim(-1, 1)
        temporal = temporal.reshape(batch, self.temporal_features, *([1] * self.spatial_dim), frames)
        temporal = temporal.expand(batch, -1, *spatial_shape, frames)
        return torch.cat((x, spatial.to(x.dtype), temporal.to(x.dtype)), dim=1)


class FourierCenterEncoding(nn.Module):
    """Continuous physical-center encoding, independent of input grid indices."""

    def __init__(self, coordinate_dim, output_dim, scale):
        super().__init__()
        self.fourier = MultiScaleFourierFeatures(coordinate_dim, 32, 4, 1.0, 2.0)
        self.projection = nn.Linear(32, output_dim, bias=False)
        nn.init.normal_(self.projection.weight, std=0.02)
        self.scale = float(scale)

    def forward(self, centers):
        return self.scale * self.projection(self.fourier(centers))


class FixedTokenPositionEncoding(nn.Module):
    """ViT-style learned positions for a fixed ordered physical center grid.

    Input resolution never selects or interpolates this table. The table is
    meaningful only with the center count/order stored in the model config.
    """

    def __init__(self, count, output_dim):
        super().__init__()
        positions = torch.arange(count, dtype=torch.float32)[:, None]
        frequency = torch.exp(
            torch.arange(0, output_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / output_dim)
        )
        table = torch.zeros(count, output_dim)
        table[:, 0::2] = torch.sin(positions * frequency)
        table[:, 1::2] = torch.cos(positions * frequency[: output_dim // 2])
        self.embedding = nn.Parameter(table)

    def forward(self, centers):
        if centers.ndim != 2 or len(centers) != len(self.embedding):
            raise ValueError("Fixed positional table requires the configured center grid")
        return self.embedding


class InterpolatedContinuousKernel(nn.Module):
    """Multilinear continuous kernel on a resolution-independent control grid."""

    def __init__(
        self,
        grid,
        in_channels,
        channels,
        *,
        basis_layout="endpoints",
        coefficient_scale=1.0,
        patch_initialization=False,
    ):
        super().__init__()
        if basis_layout not in ("endpoints", "reference_left"):
            raise ValueError("Unknown control-node layout")
        if not math.isfinite(coefficient_scale) or coefficient_scale <= 0:
            raise ValueError("Kernel coefficient scale must be finite and positive")
        self.basis_layout = basis_layout
        self.coefficient_scale = float(coefficient_scale)
        self.grid = tuple(grid)
        self.in_channels, self.channels = in_channels, channels
        self.weight = nn.Parameter(torch.empty(channels, in_channels * math.prod(grid)))
        if patch_initialization:
            # Same fan-in initialization as PyTorch's discrete patch Conv.
            # The optimized parameter remains patch-sized, not O(1 / q_ref).
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        else:
            nn.init.xavier_uniform_(self.weight)

    @staticmethod
    def axis_basis(relative, count):
        position = (relative.clamp(-1, 1) + 1) * ((count - 1) / 2)
        nodes = torch.arange(count, device=relative.device, dtype=relative.dtype)
        return (1 - (position[..., None] - nodes).abs()).clamp_min(0)

    def basis(self, relative, axis):
        count = self.grid[axis]
        if self.basis_layout == "endpoints":
            return self.axis_basis(relative, count)
        # Cardinal nodes -1 + 2*m/G match the left-sampled reference lattice.
        # Constant extension beyond the last node keeps partition of unity,
        # continuity inside the support, and avoids unconstrained extrapolation.
        position = ((relative + 1) * (count / 2)).clamp(0, count - 1)
        nodes = torch.arange(count, device=relative.device, dtype=relative.dtype)
        return (1 - (position[..., None] - nodes).abs()).clamp_min(0)

    def forward(self, relative):
        # Direct evaluation is for reference/testing; production accumulates bases first.
        basis = self.basis(relative[..., 0], 0)
        for axis in range(1, len(self.grid)):
            basis = (
                basis[..., :, None] * self.basis(relative[..., axis], axis)[..., None, :]
            ).flatten(-2)
        weights = self.weight.reshape(self.channels, self.in_channels, -1)
        return torch.einsum("...m,dcm->...cd", basis * self.coefficient_scale, weights).flatten(-2)


class FixedCenterContinuousTokens(nn.Module):
    def __init__(
        self,
        spatial_dim,
        in_channels,
        output_dim,
        centers_per_axis,
        channels=32,
        kernel_hidden=16,
        periodic=False,
        spatial_chunk_size=1024,
        checkpoint_chunks=True,
        token_projection="gelu_linear",
    ):
        super().__init__()
        self.spatial_dim = int(spatial_dim)
        self.in_channels = int(in_channels)
        self.centers_per_axis = tuple(int(v) for v in centers_per_axis)
        if (
            self.spatial_dim not in (1, 2, 3)
            or len(self.centers_per_axis) != self.spatial_dim
            or min(*self.centers_per_axis, channels, kernel_hidden, spatial_chunk_size) <= 0
        ):
            raise ValueError("Invalid local continuous convolution dimensions")
        self.channels = int(channels)
        self.num_centers = math.prod(self.centers_per_axis)
        self.periodic = bool(periodic)
        self.spatial_chunk_size = int(spatial_chunk_size)
        self.checkpoint_chunks = bool(checkpoint_chunks)
        self.kernel = nn.Sequential(
            nn.Linear(self.spatial_dim, kernel_hidden),
            nn.GELU(),
            nn.Linear(kernel_hidden, self.in_channels * self.channels),
        )
        self.bias = nn.Parameter(torch.zeros(self.channels))
        # Missing config preserves historical checkpoint parameters and behavior.
        if token_projection not in ("gelu_linear", "psi_conv", "identity"):
            raise ValueError("Unknown local token_projection")
        if token_projection == "identity" and self.channels != output_dim:
            raise ValueError("Identity local tokens require channels == output_dim")
        self.token_projection = token_projection
        self.activation = nn.GELU() if token_projection == "gelu_linear" else nn.Identity()
        self.projection = (
            nn.Linear(self.channels, output_dim)
            if token_projection == "gelu_linear"
            else nn.Identity()
        )
        # PsiConv is a shared post-convolution feature map.  It is kept
        # separate from the coordinate-dependent continuous convolution so
        # that the latter remains resolution independent.
        self.psi_conv = (
            nn.Sequential(
                nn.Linear(self.channels, output_dim),
                nn.GELU(),
                nn.Linear(output_dim, output_dim),
            )
            if token_projection == "psi_conv"
            else nn.Identity()
        )
        # Position distinguishes cells/frames. It is not a positional kernel bank.
        self.position = nn.Linear(self.spatial_dim + 1, output_dim, bias=False)
        self._geometry_cache = None

    def _project_channels(self, values):
        if self.token_projection == "psi_conv":
            return self.psi_conv(values)
        return self.projection(self.activation(values))

    def geometry(self, spatial_shape, device):
        key = (tuple(spatial_shape), str(device))
        if self._geometry_cache is not None and self._geometry_cache[0] == key:
            return self._geometry_cache[1:]
        axes = [
            (
                torch.arange(n, device=device, dtype=torch.float32) / n
                if self.periodic and axis < getattr(self, "periodic_dimensions", self.spatial_dim)
                else torch.linspace(0.0, 1.0, n, device=device)
            )
            for axis, n in enumerate(spatial_shape)
        ]
        coordinates = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(
            -1, self.spatial_dim
        )
        counts = torch.tensor(self.centers_per_axis, device=device)
        cell = (coordinates * counts).floor().long()
        cell = torch.minimum(cell, counts - 1)
        index = cell[:, 0]
        for axis in range(1, self.spatial_dim):
            index = index * self.centers_per_axis[axis] + cell[:, axis]
        relative = (coordinates * counts - cell.float() - 0.5) * 2.0
        centers = torch.stack(
            torch.meshgrid(
                *[
                    (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
                    for n in self.centers_per_axis
                ],
                indexing="ij",
            ),
            -1,
        ).reshape(-1, self.spatial_dim)
        self._geometry_cache = (key, index, relative, centers)
        return index, relative, centers

    def _chunk(self, values, measure, relative, index):
        # values [B,S,T,C], measure [B,S,T,1], kernel [S,C,D].
        kernel = self.kernel(relative).view(-1, self.in_channels, self.channels)
        weighted = torch.einsum("bstc,scd->bstd", values, kernel) * measure
        numerator = weighted.new_zeros(
            values.shape[0], self.num_centers, values.shape[2], self.channels
        )
        denominator = measure.new_zeros(values.shape[0], self.num_centers, values.shape[2], 1)
        return numerator.index_add(1, index, weighted), denominator.index_add(1, index, measure)

    def forward(self, x, measure):
        if x.ndim != self.spatial_dim + 3 or x.shape[1] != self.in_channels:
            raise ValueError("Local branch expects [B,C,*space,T]")
        batch, _, *shape = x.shape
        spatial_shape, frames = shape[:-1], shape[-1]
        points = math.prod(spatial_shape)
        if measure.shape != (batch, points * frames, 1):
            raise ValueError("Local quadrature must cover every space-time point")
        index, relative, centers = self.geometry(spatial_shape, x.device)
        values = x.reshape(batch, self.in_channels, points, frames).permute(0, 2, 3, 1)
        measure = measure.reshape(batch, points, frames, 1)
        numerator = denominator = None
        for start in range(0, points, self.spatial_chunk_size):
            end = min(start + self.spatial_chunk_size, points)
            arguments = (
                values[:, start:end],
                measure[:, start:end],
                relative[start:end],
                index[start:end],
            )
            if self.training and self.checkpoint_chunks:
                num, den = checkpoint(self._chunk, *arguments, use_reentrant=False)
            else:
                num, den = self._chunk(*arguments)
            numerator = num if numerator is None else numerator + num
            denominator = den if denominator is None else denominator + den
        supported = denominator > 0
        convolved = numerator / torch.where(supported, denominator, torch.ones_like(denominator))
        local = self._project_channels(convolved + self.bias)
        time = torch.linspace(0.0, 1.0, frames, device=x.device)
        positions = torch.cat(
            (
                centers[:, None, :].expand(-1, frames, -1),
                time[None, :, None].expand(self.num_centers, -1, -1),
            ),
            -1,
        )
        local = (local + self.position(positions).unsqueeze(0)) * supported
        return local.reshape(batch, self.num_centers * frames, -1)


class FixedCenterSpacetimeTokens(FixedCenterContinuousTokens):
    """Joint space-time kernels at fixed space-time centers, not framewise.

    The spatial axes use the same normalized physical coordinates as the encoder;
    time is the normalized window time and is never periodic. Every cell includes
    all its input space-time points. The output count is fixed across resolutions.
    """

    def __init__(
        self,
        spatial_dim,
        in_channels,
        output_dim,
        centers_per_axis,
        channels=32,
        kernel_hidden=16,
        periodic=False,
        point_chunk_size=4096,
        checkpoint_chunks=True,
        token_projection="gelu_linear",
    ):
        if spatial_dim not in (1, 2):
            raise ValueError("Expected one or two spatial axes plus time")
        super().__init__(
            spatial_dim + 1,
            in_channels,
            output_dim,
            centers_per_axis,
            channels,
            kernel_hidden,
            periodic,
            point_chunk_size,
            checkpoint_chunks,
            token_projection=token_projection,
        )
        self.periodic_dimensions = spatial_dim
        self.position = nn.Linear(spatial_dim + 1, output_dim, bias=False)

    def forward(self, x, measure):
        if x.ndim != self.spatial_dim + 2 or x.shape[1] != self.in_channels:
            raise ValueError("Space-time branch expects [B,C,*space,T]")
        batch = x.shape[0]
        shape = x.shape[2:]
        points = math.prod(shape)
        if measure.shape != (batch, points, 1):
            raise ValueError("Quadrature must include every space-time point")
        index, relative, centers = self.geometry(shape, x.device)
        values = x.reshape(batch, self.in_channels, points).transpose(1, 2).unsqueeze(2)
        measure = measure.unsqueeze(2)
        numerator = denominator = None
        for start in range(0, points, self.spatial_chunk_size):
            end = min(start + self.spatial_chunk_size, points)
            arguments = (
                values[:, start:end],
                measure[:, start:end],
                relative[start:end],
                index[start:end],
            )
            if self.training and self.checkpoint_chunks:
                num, den = checkpoint(self._chunk, *arguments, use_reentrant=False)
            else:
                num, den = self._chunk(*arguments)
            numerator = num if numerator is None else numerator + num
            denominator = den if denominator is None else denominator + den
        numerator, denominator = numerator.squeeze(2), denominator.squeeze(2)
        supported = denominator > 0
        convolved = numerator / torch.where(supported, denominator, torch.ones_like(denominator))
        return (
            self._project_channels(convolved + self.bias) + self.position(centers).unsqueeze(0)
        ) * supported


class OverlappingSpacetimeTokens(FixedCenterSpacetimeTokens):
    """Shared continuous kernel on explicit physical supports.

    Kernel parameters are shared by every center and are evaluated from the
    normalized relative coordinate ``(x-c)/radius``.  ``support_width`` is
    independent of ``centers_per_axis`` and is expressed in normalized
    physical coordinates.  This permits a ViT-like local width while keeping
    a fixed number of output centers.  ``continuous_integral_v1`` uses the
    physical quadrature measure supplied by the encoder and does not divide
    by the number of sampled points.
    """

    def __init__(
        self,
        *args,
        overlap_fraction=0.5,
        nonperiodic_sliding=False,
        operator="normalized_tent_v1",
        kernel_grid=None,
        input_pos_encoding="none",
        center_pos_encoding="linear",
        center_pos_scale=1e-3,
        center_pos_max_ratio=None,
        input_pos_config=None,
        support_width=None,
        support_overlap=0.0,
        support_volume_normalization=False,
        kernel_parameterization="legacy",
        support_boundary="closed",
        detail_residual=False,
        **kwargs,
    ):
        if overlap_fraction != 0.5:
            raise ValueError("This sparse implementation requires 50% overlap")
        super().__init__(*args, **kwargs)
        if center_pos_encoding not in ("linear", "fourier_v1", "learned_table_v1"):
            raise ValueError("Unknown local center_pos_encoding")
        if center_pos_encoding == "fourier_v1":
            if not math.isfinite(center_pos_scale) or center_pos_scale <= 0:
                raise ValueError("center_pos_scale must be finite and positive")
            self.position = FourierCenterEncoding(
                self.spatial_dim, self.position.out_features, center_pos_scale
            )
        elif center_pos_encoding == "learned_table_v1":
            if center_pos_max_ratio is not None:
                raise ValueError("ViT-style token positions must not be content-amplitude capped")
            self.position = FixedTokenPositionEncoding(self.num_centers, self.position.out_features)
        if center_pos_max_ratio is not None and (
            not math.isfinite(center_pos_max_ratio) or not 0 < center_pos_max_ratio <= 1
        ):
            raise ValueError("center_pos_max_ratio must be in (0,1]")
        self.center_pos_max_ratio = center_pos_max_ratio
        if min(self.centers_per_axis) < 2:
            raise ValueError("Overlapping periodic supports require at least two centers per axis")
        self.overlap_fraction = overlap_fraction
        self.nonperiodic_sliding = bool(nonperiodic_sliding)
        if operator not in (
            "normalized_tent_v1",
            "continuous_sum_v1",
            "continuous_mean_v1",
            "neighborhood_mean_v1",
            "continuous_integral_v1",
        ):
            raise ValueError("Unknown local convolution operator")
        # Default preserves the meaning of already-saved checkpoint configs.
        self.operator = operator
        # Legacy direct sums retain their historical normalization. The new
        # neighborhood mean divides by valid points within each closed box.
        self.neighbor_mean = operator == "neighborhood_mean_v1"
        # ``raw_sum`` selects the historical unweighted path.  A physical
        # integral deliberately stays off this path so the encoder supplies
        # mask * quadrature_weight.
        self.continuous_integral = operator == "continuous_integral_v1"
        self.raw_sum = operator in ("continuous_sum_v1", "continuous_mean_v1", "neighborhood_mean_v1")
        if not math.isfinite(float(support_overlap)) or not 0 <= float(support_overlap) < 1:
            raise ValueError("support_overlap must be in [0,1)")
        self.support_overlap = float(support_overlap)
        # For continuous integrals, optionally divide by the fixed physical
        # support volume after quadrature.  This keeps token magnitudes stable
        # while retaining resolution-independent quadrature weights.
        self.support_volume_normalization = bool(support_volume_normalization)
        if support_width is None:
            self.support_width = None
        else:
            width = tuple(float(v) for v in support_width)
            if len(width) != self.spatial_dim or any(
                not math.isfinite(v) or v <= 0 or v > 1.0 + 1e-6 for v in width
            ):
                raise ValueError("support_width must contain normalized positive widths <= 1")
            self.support_width = tuple(v * (1.0 + self.support_overlap) for v in width)
        self.support_radius = (
            None if self.support_width is None else tuple(v * 0.5 for v in self.support_width)
        )
        self._overlap_cache = {}
        self.kernel_grid = tuple(kernel_grid) if kernel_grid is not None else None
        if kernel_parameterization not in ("legacy", "reference_patch_v1"):
            raise ValueError("Unknown kernel parameterization")
        if support_boundary not in ("closed", "partition"):
            raise ValueError("Unknown support boundary convention")
        self.kernel_parameterization = kernel_parameterization
        self.support_boundary = support_boundary
        # Optional within-cell detail path. The default remains off for
        # existing checkpoints; Burgers can enable it explicitly to retain
        # oscillations that local averaging would otherwise suppress.
        self.detail_residual = bool(detail_residual)
        if support_boundary == "partition":
            if (
                not self.continuous_integral
                or self.kernel_grid is None
                or self.support_width is None
                or any(
                    not math.isclose(h, 1 / c, rel_tol=0, abs_tol=1e-12)
                    for h, c in zip(self.support_width, self.centers_per_axis)
                )
            ):
                raise ValueError(
                    "Partition supports require nonoverlapping integral cells of width 1/C"
                )
        if kernel_parameterization == "reference_patch_v1":
            if support_boundary != "partition" or self.support_volume_normalization:
                raise ValueError(
                    "Reference-patch kernel requires partition supports and no volume division"
                )
        if self.detail_residual and (kernel_grid is None or support_boundary != "partition"):
            raise ValueError("detail_residual requires a partitioned interpolated kernel")
        self.field_in_channels = self.in_channels
        if input_pos_encoding not in ("none", "vit_fourier_v1"):
            raise ValueError("Unknown local input_pos_encoding")
        if input_pos_encoding != "none" and self.kernel_grid is None:
            raise ValueError("Fourier local inputs require an interpolated kernel")
        if input_pos_config is not None and input_pos_encoding != "vit_fourier_v1":
            raise ValueError("input_pos_config requires vit_fourier_v1")
        # Absent option preserves old field-only checkpoint state and behavior.
        self.input_position = (
            PhysicalFourierInputs(self.spatial_dim - 1, self.periodic, **(input_pos_config or {}))
            if input_pos_encoding == "vit_fourier_v1"
            else None
        )
        if self.input_position is not None:
            self.in_channels += self.input_position.channels
        if self.kernel_grid is not None:
            if not (self.neighbor_mean or self.continuous_integral):
                raise ValueError(
                    "Interpolated kernels require neighborhood_mean_v1 or continuous_integral_v1"
                )
            if len(self.kernel_grid) != self.spatial_dim or min(self.kernel_grid) < 2:
                raise ValueError("One control-grid size >= 2 is required per space-time axis")
            # Remove the coordinate MLP: all kernel parameters live at control nodes.
            reference_patch = kernel_parameterization == "reference_patch_v1"
            # Fixed dimensionless reference-grid quadrature q_ref = 1/prod(C*G).
            # This is part of K's parameterization, never a runtime grid- or
            # sampled-mass normalization. K remains unchanged at other resolutions.
            self.reference_shape = (
                tuple(c * g for c, g in zip(self.centers_per_axis, self.kernel_grid))
                if reference_patch
                else None
            )
            self.kernel = InterpolatedContinuousKernel(
                self.kernel_grid,
                self.in_channels,
                self.channels,
                basis_layout="reference_left" if reference_patch else "endpoints",
                coefficient_scale=math.prod(self.reference_shape) if reference_patch else 1.0,
                patch_initialization=reference_patch,
            )
            if self.detail_residual:
                self.detail_kernel = InterpolatedContinuousKernel(
                    self.kernel_grid,
                    self.in_channels,
                    self.channels,
                    basis_layout="reference_left" if reference_patch else "endpoints",
                    coefficient_scale=math.prod(self.reference_shape) if reference_patch else 1.0,
                    patch_initialization=reference_patch,
                )
                # Start from the existing encoder and let the detail branch
                # learn its correction from zero.
                self.detail_projection = nn.Linear(2 * self.channels, self.channels)
                with torch.no_grad():
                    self.detail_projection.weight.zero_()
                    self.detail_projection.bias.zero_()
                    self.detail_projection.weight[:, : self.channels].copy_(torch.eye(self.channels))
            else:
                self.detail_kernel = None
                self.detail_projection = None
        self._basis_cache = {}

    def _basis_geometry(self, shape, device, dtype, time_axis):
        key = (tuple(shape), str(device), dtype, None if time_axis is None else tuple(time_axis))
        if key in self._basis_cache:
            return self._basis_cache[key]
        bases, supports, center_axes = [], [], []
        for axis, (n, count, controls) in enumerate(
            zip(shape, self.centers_per_axis, self.kernel_grid)
        ):
            periodic = self.periodic and axis < self.periodic_dimensions
            coords = (
                torch.arange(n, device=device, dtype=dtype) / n
                if periodic
                else torch.linspace(0, 1, n, device=device, dtype=dtype)
            )
            if axis == self.spatial_dim - 1 and time_axis is not None:
                coords = torch.as_tensor(time_axis, device=device, dtype=dtype)
                if coords.shape != (n,):
                    raise ValueError("Local convolution frame coordinates mismatch")
            centers = (torch.arange(count, device=device, dtype=dtype) + 0.5) / count
            delta = coords[None, :] - centers[:, None]
            if periodic:
                delta = (delta + 0.5).remainder(1.0) - 0.5
                if count == 2:
                    delta = torch.where(delta == -0.5, 0.5, delta)
            relative = (
                delta * count if self.support_radius is None else delta / self.support_radius[axis]
            )
            if self.support_boundary == "partition":
                support = self._partition_support(coords, count, periodic).to(dtype)
            else:
                support = (relative.abs() <= 1.0 + 1e-6).to(dtype)
            basis = self.kernel.basis(relative, axis)
            # [center, control, input point]; never [input point, output channel].
            bases.append((basis.movedim(-1, 1) * support[:, None]).flatten(0, 1))
            supports.append(support)
            center_axes.append(centers)
        centers = torch.stack(torch.meshgrid(*center_axes, indexing="ij"), -1).reshape(
            -1, self.spatial_dim
        )
        result = bases, supports, centers
        if len(self._basis_cache) >= 12:
            self._basis_cache.pop(next(iter(self._basis_cache)))
        self._basis_cache[key] = result
        return result

    @staticmethod
    def _partition_support(coords, count, periodic):
        """One owner per point, including the nonperiodic upper endpoint.

        Snap only roundoff-sized differences at cell boundaries; this prevents
        a physical timestamp represented as 0.24999999999999997 from changing
        ownership between dtype conversions. Invalid domain values are rejected.
        """
        if not torch.isfinite(coords).all() or (coords < -1e-6).any() or (coords > 1 + 1e-6).any():
            raise ValueError("Partition coordinates must lie in the normalized window domain")
        unit = coords.remainder(1.0) if periodic else coords.clamp(0.0, 1.0)
        scaled = unit * count
        nearest = scaled.round()
        scaled = torch.where((scaled - nearest).abs() <= 1e-6, nearest, scaled)
        owner = scaled.floor().long()
        owner = owner.remainder(count) if periodic else owner.clamp(0, count - 1)
        return owner[None] == torch.arange(count, device=coords.device)[:, None]

    @staticmethod
    def _separable_accumulate(values, matrices):
        # Contract time first. Replace each input axis by (center * control).
        for axis in reversed(range(len(matrices))):
            dim = axis + 2
            values = (values.movedim(dim, -1) @ matrices[axis].T).movedim(-1, dim)
        return values

    def _interpolated_integrals(self, x, measure, time_axis):
        bases, supports, centers = self._basis_geometry(x.shape[2:], x.device, x.dtype, time_axis)
        mass = measure.reshape(x.shape[0], 1, *x.shape[2:])
        coefficients = self._separable_accumulate(x * mass, bases)
        interleaved = [v for pair in zip(self.centers_per_axis, self.kernel_grid) for v in pair]
        coefficients = coefficients.reshape(x.shape[0], self.in_channels, *interleaved)
        order = [0, *range(2, 2 + 2 * self.spatial_dim, 2), 1, *range(3, 2 + 2 * self.spatial_dim, 2)]
        coefficients = coefficients.permute(order).reshape(x.shape[0], self.num_centers, -1)
        denominator = self._separable_accumulate(mass, supports).reshape(
            x.shape[0], self.num_centers, 1
        )
        # The only channel expansion follows the fixed-size basis accumulation.
        numerator = F.linear(coefficients * self.kernel.coefficient_scale, self.kernel.weight)
        if not self.detail_residual:
            return numerator, denominator, centers

        # The detail branch uses the requested local residual feature
        # a_i - sum_i w_i a_i.  Partition supports provide a unique owner for
        # every input point, so the center residual can be gathered back to
        # the original grid before applying the same quadrature projection.
        owners = [support.argmax(dim=0) for support in supports]
        owner_grid = torch.meshgrid(*owners, indexing="ij")
        owner = owner_grid[0]
        for axis in range(1, len(owner_grid)):
            owner = owner * self.centers_per_axis[axis] + owner_grid[axis]
        owner = owner.reshape(-1)
        local_mean = self._separable_accumulate(x * mass, supports)
        local_mean = local_mean.reshape(x.shape[0], self.in_channels, self.num_centers)
        local_mean = local_mean.transpose(1, 2)
        local_mean = local_mean / torch.where(
            denominator > 0, denominator, torch.ones_like(denominator)
        )
        local_mean = local_mean[:, owner, :].transpose(1, 2)
        residual = x - local_mean.reshape(x.shape[0], self.in_channels, *x.shape[2:])
        detail_coefficients = self._separable_accumulate(residual * mass, bases)
        detail_coefficients = detail_coefficients.reshape(x.shape[0], self.in_channels, *interleaved)
        detail_coefficients = detail_coefficients.permute(order).reshape(
            x.shape[0], self.num_centers, -1
        )
        detail_numerator = F.linear(
            detail_coefficients * self.detail_kernel.coefficient_scale, self.detail_kernel.weight
        )
        return numerator, denominator, centers, detail_numerator

    def _support_weight(self, relative):
        if self.neighbor_mean or self.continuous_integral:
            return (relative.abs() <= 1.0 + 1e-6).all(-1).to(relative.dtype)
        if self.raw_sum:
            # A rectangular cutoff, not a distance-decay envelope. Boundary
            # points use the same open-box convention in all execution paths.
            return (relative.abs() < 1.0 - 1e-6).all(-1).to(relative.dtype)
        return (1.0 - relative.abs()).clamp_min(0).prod(-1)

    def _overlap_chunk(self, values, measure, relative, index):
        if not self.raw_sum or self.neighbor_mean:
            return self._chunk(values, measure, relative, index)
        kernel = self.kernel(relative).view(-1, self.in_channels, self.channels)
        weighted = torch.einsum("bstc,scd->bstd", values, kernel) * measure
        output = weighted.new_zeros(values.shape[0], self.num_centers, values.shape[2], self.channels)
        return output.index_add(1, index, weighted), None

    def _project_local(self, numerator, denominator, centers, detail_numerator=None):
        if self.raw_sum and not self.neighbor_mean:
            return self._project_channels(numerator + self.bias) + self.position(centers).unsqueeze(0)
        supported = denominator > 0
        if self.continuous_integral:
            # numerator already contains physical quadrature weights.  This is
            # the continuous convolution integral, not a point-count mean.
            if self.support_volume_normalization:
                if self.support_width is None:
                    support_volume = 1.0 / math.prod(self.centers_per_axis)
                else:
                    support_volume = math.prod(self.support_width)
                numerator = numerator / max(float(support_volume), 1e-12)
            if detail_numerator is not None:
                numerator = self.detail_projection(torch.cat((numerator, detail_numerator), dim=-1))
            content = self._project_channels(numerator + self.bias)
            position = self.position(centers).unsqueeze(0)
            if self.center_pos_max_ratio is not None:
                content, position = content * supported, position * supported
            return add_token_encoding(content, position, self.center_pos_max_ratio) * supported
        pooled = numerator / torch.where(supported, denominator, torch.ones_like(denominator))
        if detail_numerator is not None:
            pooled = self.detail_projection(torch.cat((pooled, detail_numerator), dim=-1))
        content = self._project_channels(pooled + self.bias)
        position = self.position(centers).unsqueeze(0)
        if self.center_pos_max_ratio is not None:
            content, position = content * supported, position * supported
        return add_token_encoding(content, position, self.center_pos_max_ratio) * supported

    def overlap_geometry(self, shape, device, time_axis=None):
        key = (tuple(shape), str(device), None if time_axis is None else tuple(time_axis))
        if key in self._overlap_cache:
            return self._overlap_cache[key]
        axes = [
            (
                torch.arange(n, device=device, dtype=torch.float32) / n
                if self.periodic and axis < self.periodic_dimensions
                else torch.linspace(0.0, 1.0, n, device=device)
            )
            for axis, n in enumerate(shape)
        ]
        if time_axis is not None:
            axes[-1] = torch.as_tensor(time_axis, device=device, dtype=torch.float32)
            if axes[-1].shape != (shape[-1],):
                raise ValueError("Local convolution frame coordinates mismatch")
        coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, self.spatial_dim)
        counts = torch.tensor(self.centers_per_axis, device=device)
        scaled = coords * counts - 0.5
        lower = scaled.floor().long()
        sources, targets, offsets, envelopes = [], [], [], []
        shifts = (-1, 0, 1) if (self.neighbor_mean or self.support_radius is not None) else (0, 1)
        for shift in itertools.product(shifts, repeat=self.spatial_dim):
            cell = lower + torch.tensor(shift, device=device)
            if self.support_radius is None:
                relative = scaled - cell
            else:
                center = (cell.to(coords.dtype) + 0.5) / counts.to(coords.dtype)
                for axis in range(self.spatial_dim):
                    if self.periodic and axis < self.periodic_dimensions:
                        center[:, axis].remainder_(1.0)
                delta = coords - center
                for axis in range(self.periodic_dimensions):
                    if self.periodic:
                        delta[:, axis] = (delta[:, axis] + 0.5).remainder(1.0) - 0.5
                relative = delta / coords.new_tensor(self.support_radius)
            valid = torch.ones(coords.shape[0], device=device, dtype=torch.bool)
            wrapped = cell.clone()
            for axis, count in enumerate(self.centers_per_axis):
                if self.periodic and axis < self.periodic_dimensions:
                    wrapped[:, axis].remainder_(count)
                    if self.neighbor_mean and count == 2 and shift[axis] == -1:
                        # The two half-period endpoints identify the same point.
                        valid &= False
                    if self.neighbor_mean and count == 2:
                        relative[:, axis] = torch.where(
                            relative[:, axis] == -1.0, 1.0, relative[:, axis]
                        )
                else:
                    valid &= (cell[:, axis] >= 0) & (cell[:, axis] < count)
            envelope = self._support_weight(relative)
            valid &= envelope > 0
            source = valid.nonzero().flatten()
            target = wrapped[valid, 0]
            for axis in range(1, self.spatial_dim):
                target = target * self.centers_per_axis[axis] + wrapped[valid, axis]
            sources.append(source)
            targets.append(target)
            offsets.append(relative[valid])
            envelopes.append(envelope[valid])
        centers = torch.stack(
            torch.meshgrid(
                *[
                    (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
                    for n in self.centers_per_axis
                ],
                indexing="ij",
            ),
            -1,
        ).reshape(-1, self.spatial_dim)
        result = (
            torch.cat(sources),
            torch.cat(targets),
            torch.cat(offsets),
            torch.cat(envelopes),
            centers,
        )
        # Five resolutions plus neighboring time-frame counts; bounded cache.
        if len(self._overlap_cache) >= 12:
            self._overlap_cache.pop(next(iter(self._overlap_cache)))
        self._overlap_cache[key] = result
        return result

    def forward(self, x, measure, time_coords=None):
        if time_coords is not None:
            # Shape-batched windows can still have different true time offsets.
            # Group equal axes, rather than silently using the first sample's.
            rows = time_coords.detach().cpu().tolist()
            groups = {}
            for index, row in enumerate(rows):
                groups.setdefault(tuple(row), []).append(index)
            outputs = [None] * x.shape[0]
            for axis, indices in groups.items():
                ids = torch.tensor(indices, device=x.device)
                result = self._forward_axis(x.index_select(0, ids), measure.index_select(0, ids), axis)
                for local, original in enumerate(indices):
                    outputs[original] = result[local : local + 1]
            return torch.cat(outputs, 0)
        return self._forward_axis(x, measure)

    def _forward_axis(self, x, measure, time_axis=None):
        if x.ndim != self.spatial_dim + 2 or x.shape[1] != self.field_in_channels:
            raise ValueError("Space-time branch expects [B,C,*space,T]")
        batch, points = x.shape[0], math.prod(x.shape[2:])
        if measure.shape != (batch, points, 1):
            raise ValueError("Quadrature must cover every input point")
        if self.input_position is not None:
            x = self.input_position(x, time_axis)
        if self.kernel_grid is not None:
            result = self._interpolated_integrals(x, measure, time_axis)
            if self.detail_residual:
                numerator, denominator, centers, detail_numerator = result
            else:
                numerator, denominator, centers = result
                detail_numerator = None
            return self._project_local(numerator, denominator, centers, detail_numerator)
        if self.operator == "continuous_mean_v1":
            # Historical operator retained only for old checkpoint semantics.
            measure = measure / points
        strides = [n // c for n, c in zip(x.shape[2:-1], self.centers_per_axis[:-1])]
        regular = (
            self.periodic
            and self.in_channels == 1
            and all(
                n % c == 0 and stride % 2 == 0 and stride >= 2
                for n, c, stride in zip(x.shape[2:-1], self.centers_per_axis[:-1], strides)
            )
        )
        rectangular = (
            not self.periodic
            and self.nonperiodic_sliding
            and self.periodic_dimensions == 2
            and self.in_channels == 1
            and all(
                n % c == 0 and stride % 2 == 0 and stride >= 2
                for n, c, stride in zip(x.shape[2:-1], self.centers_per_axis[:-1], strides)
            )
        )
        if (regular or rectangular) and not getattr(self, "force_sparse", False):
            times = (
                torch.linspace(0.0, 1.0, x.shape[-1], device=x.device)
                if time_axis is None
                else torch.as_tensor(time_axis, device=x.device, dtype=torch.float32)
            )
            integrals = self._regular_integrals if regular else self._rectangular_integrals
            if self.training and self.checkpoint_chunks:
                numerator, denominator = checkpoint(integrals, x, measure, times, use_reentrant=False)
            else:
                numerator, denominator = integrals(x, measure, times)
            centers = torch.stack(
                torch.meshgrid(
                    *[
                        (torch.arange(n, device=x.device, dtype=torch.float32) + 0.5) / n
                        for n in self.centers_per_axis
                    ],
                    indexing="ij",
                ),
                -1,
            ).reshape(-1, self.spatial_dim)
            return self._project_local(numerator, denominator, centers)
        source, target, relative, envelope, centers = self.overlap_geometry(
            x.shape[2:], x.device, time_axis
        )
        values = x.reshape(batch, self.in_channels, points).transpose(1, 2).unsqueeze(2)
        numerator = denominator = None
        # Chunk support edges, not a dense grid of points times centers.
        for start in range(0, source.numel(), self.spatial_chunk_size):
            end = min(start + self.spatial_chunk_size, source.numel())
            ids = source[start:end]
            arguments = (
                values[:, ids],
                (measure[:, ids] * envelope[start:end][None, :, None]).unsqueeze(2),
                relative[start:end],
                target[start:end],
            )
            if self.training and self.checkpoint_chunks:
                num, den = checkpoint(self._overlap_chunk, *arguments, use_reentrant=False)
            else:
                num, den = self._overlap_chunk(*arguments)
            numerator = num if numerator is None else numerator + num
            if den is not None:
                denominator = den if denominator is None else denominator + den
        return self._project_local(
            numerator.squeeze(2), None if denominator is None else denominator.squeeze(2), centers
        )

    def _regular_integrals(self, x, measure, times):
        """Exact translated spatial stencil; temporal coordinates remain explicit.

        Temporal input frames become conv channels, with a distinct output group
        per temporal center. The SAME coordinate-kernel MLP generates all weights.
        This evaluates the local kernel sum, not grid resampling or a new
        learned discrete-convolution parameter bank. Legacy configs additionally
        use tent weighting and mass normalization.
        """
        batch, spatial, frames = x.shape[0], x.shape[2:-1], x.shape[-1]
        strides = tuple(n // c for n, c in zip(spatial, self.centers_per_axis[:-1]))
        offsets = [
            torch.arange(
                -s + (0 if self.neighbor_mean and c > 2 else 1),
                s + int(self.neighbor_mean),
                device=x.device,
                dtype=torch.float32,
            )
            / s
            for s, c in zip(strides, self.centers_per_axis)
        ]
        kernels, envelopes = [], []
        time_centers = self.centers_per_axis[-1]
        for center in range(time_centers):
            delta_t = times * time_centers - (center + 0.5)
            delta = torch.stack(torch.meshgrid(*offsets, delta_t, indexing="ij"), -1)
            envelope = self._support_weight(delta)
            kernel = self.kernel(delta) * envelope.unsqueeze(-1)
            # [*kernel,T,D] -> [D,T,*kernel]
            order = (self.spatial_dim + 0, self.spatial_dim - 1, *range(self.spatial_dim - 1))
            kernels.append(kernel.permute(order))
            if not self.raw_sum or self.neighbor_mean:
                envelopes.append(envelope.movedim(-1, 0).unsqueeze(0))
        weight = torch.cat(kernels, 0)
        field = x[:, 0].movedim(-1, 1)
        quadrature = measure.reshape(batch, *spatial, frames).movedim(-1, 1)
        padding = tuple(
            p
            for s, c in reversed(list(zip(strides, self.centers_per_axis)))
            for p in (
                s // 2 - (0 if self.neighbor_mean and c > 2 else 1),
                s // 2 + int(self.neighbor_mean),
            )
        )
        values = F.pad(field * quadrature, padding, mode="circular")
        conv = F.conv1d if len(spatial) == 1 else F.conv2d
        numerator = conv(values, weight, stride=strides)
        grid = self.centers_per_axis[:-1]
        numerator = numerator.reshape(batch, time_centers, self.channels, *grid)
        numerator = numerator.permute(0, *range(3, 3 + len(grid)), 1, 2).reshape(
            batch, self.num_centers, self.channels
        )
        denominator = None
        if not self.raw_sum or self.neighbor_mean:
            mass = F.pad(quadrature, padding, mode="circular")
            denominator = conv(mass, torch.cat(envelopes, 0), stride=strides)
            denominator = denominator.movedim(1, -1).reshape(batch, self.num_centers, 1)
        return numerator, denominator

    def _rectangular_integrals(self, x, measure, times):
        """Vectorized sliding patches on an endpoint-inclusive nonperiodic grid.

        Pixel-space center phases vary because N-1 need not divide the number
        of physical centers. Evaluate the shared continuous kernel at each true
        phase instead of resampling the field or pretending the grid is periodic.
        Padding outside the rectangle contributes neither numerator nor mass.
        No cylinder-interior mask is applied here.
        """
        batch, _, height, width, frames = x.shape
        cx, cy, ct = self.centers_per_axis
        sx, sy = height // cx, width // cy
        field = x[:, 0].movedim(-1, 1)
        mass = measure.reshape(batch, height, width, frames).movedim(-1, 1)

        def patches(value):
            value = F.unfold(
                value, kernel_size=(2 * sx, 2 * sy), stride=(sx, sy), padding=(sx // 2, sy // 2)
            )
            return value.reshape(batch, frames, 2 * sx, 2 * sy, cx * cy).permute(0, 4, 2, 3, 1)

        value_patches = patches(field * mass)
        mass_patches = patches(mass) if not self.raw_sum or self.neighbor_mean else None
        x_ids = torch.arange(cx, device=x.device, dtype=torch.float32)
        y_ids = torch.arange(cy, device=x.device, dtype=torch.float32)
        dx = (x_ids[:, None] * sx - sx // 2 + torch.arange(2 * sx, device=x.device)) / (
            height - 1
        ) * cx - (x_ids[:, None] + 0.5)
        dy = (y_ids[:, None] * sy - sy // 2 + torch.arange(2 * sy, device=x.device)) / (
            width - 1
        ) * cy - (y_ids[:, None] + 0.5)
        dx = dx[:, None, :, None].expand(cx, cy, 2 * sx, 2 * sy).reshape(cx * cy, 2 * sx, 2 * sy)
        dy = dy[None, :, None, :].expand(cx, cy, 2 * sx, 2 * sy).reshape(cx * cy, 2 * sx, 2 * sy)
        numerators, denominators = [], []
        for center_t in range(ct):
            dt = times * ct - (center_t + 0.5)
            valid_t = (
                ((dt.abs() <= 1.0 + 1e-6) if self.neighbor_mean else (dt.abs() < 1))
                .nonzero()
                .flatten()
            )
            block_num, block_den = [], []
            for start in range(0, cx * cy, 64):
                end = min(start + 64, cx * cy)
                shape = (end - start, 2 * sx, 2 * sy, len(valid_t))
                delta = torch.stack(
                    (
                        dx[start:end, ..., None].expand(shape),
                        dy[start:end, ..., None].expand(shape),
                        dt[valid_t].expand(shape),
                    ),
                    -1,
                )
                envelope = self._support_weight(delta)
                weights = (self.kernel(delta) * envelope[..., None]).reshape(
                    end - start, -1, self.channels
                )
                values = value_patches[:, start:end, ..., valid_t].reshape(batch, end - start, -1)
                block_num.append(torch.einsum("bcp,cpd->bcd", values, weights))
                if not self.raw_sum or self.neighbor_mean:
                    masses = mass_patches[:, start:end, ..., valid_t].reshape(batch, end - start, -1)
                    block_den.append(
                        (masses * envelope.reshape(1, end - start, -1)).sum(-1, keepdim=True)
                    )
            numerators.append(torch.cat(block_num, 1))
            if not self.raw_sum or self.neighbor_mean:
                denominators.append(torch.cat(block_den, 1))
        return (
            torch.stack(numerators, 2).reshape(batch, self.num_centers, self.channels),
            (
                None
                if self.raw_sum and not self.neighbor_mean
                else torch.stack(denominators, 2).reshape(batch, self.num_centers, 1)
            ),
        )
