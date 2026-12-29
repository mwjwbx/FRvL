"""Residual nonlinear continuous tokens with fixed physical neighborhoods.

The inherited linear integral, bias and token positions are preserved. A
separate nonlinear path lifts points, applies two local physical integral
residual blocks, integrates onto the SAME centers, and adds a zero-start
correction before the existing branch LayerNorm. No encoder/decoder skip.
"""

from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from frvl.coordinates.local_continuous_tokens import (
    OverlappingSpacetimeTokens,
    InterpolatedContinuousKernel,
)


def axis_quadrature(coords, periodic):
    if periodic:
        return torch.full_like(coords, 1.0 / coords.numel())
    if coords.numel() == 1:
        return torch.ones_like(coords)
    delta = coords.diff()
    if not torch.isfinite(coords).all() or (delta <= 0).any():
        raise ValueError("Physical coordinates must be finite and strictly increasing")
    weights = torch.empty_like(coords)
    weights[0], weights[-1] = delta[0] / 2, delta[-1] / 2
    weights[1:-1] = (delta[1:] + delta[:-1]) / 2
    return weights


def neighborhood_bases(coords, radius, periodic, controls):
    """Continuous compact kernel bases times source quadrature / fixed radius.

    Rows are target points, columns source points. The taper is continuous at
    the support boundary. There is no nearest-index stencil, time wrapping,
    replicated edge sample, or sample-count normalization.
    """
    delta = coords[None, :] - coords[:, None]
    if periodic:
        delta = (delta + 0.5).remainder(1.0) - 0.5
    relative = delta / radius
    nodes = torch.linspace(-1.0, 1.0, controls, device=coords.device, dtype=coords.dtype)
    basis = (1.0 - (relative[None] - nodes[:, None, None]).abs() * ((controls - 1) / 2)).clamp_min(0)
    taper = (1.0 - relative.abs()).clamp_min(0)
    return basis * taper[None] * axis_quadrature(coords, periodic)[None, None, :] / radius


class PointFieldLift(nn.Module):
    def __init__(self, input_channels, field_channels, channels, hidden):
        super().__init__()
        self.field_channels = field_channels
        self.field_projection = nn.Conv3d(field_channels, channels, 1, bias=False)
        self.nonlinear = nn.Sequential(
            nn.Conv3d(input_channels, hidden, 1), nn.SiLU(), nn.Conv3d(hidden, channels, 1)
        )

    def forward(self, inputs):
        return self.field_projection(inputs[:, : self.field_channels]) + self.nonlinear(inputs)


class PhysicalNeighborhoodBlock(nn.Module):
    """Learned separable physical integral + pointwise nonlinear residual.

    A different compact kernel is learned for each feature channel. Channel
    mixing happens in the residual MLP; separability keeps memory proportional
    to the input feature grid rather than all 3D neighbor pairs.
    """

    def __init__(self, channels, hidden, controls):
        super().__init__()
        self.kernel_coefficients = nn.Parameter(torch.ones(3, channels, controls))
        with torch.no_grad():
            self.kernel_coefficients.add_(0.02 * torch.randn_like(self.kernel_coefficients))
        self.norm = nn.LayerNorm(channels)
        self.update = nn.Sequential(
            nn.Conv3d(2 * channels, hidden, 1), nn.SiLU(), nn.Conv3d(hidden, channels, 1)
        )
        with torch.no_grad():
            self.update[-1].weight.mul_(0.01)
            self.update[-1].bias.zero_()

    def aggregate(self, values, bases):
        for axis in (2, 1, 0):
            # Do coordinate/kernel arithmetic at full precision under AMP.
            with torch.autocast(device_type=values.device.type, enabled=False):
                matrix = torch.einsum(
                    "cq,qij->cij", self.kernel_coefficients[axis].float(), bases[axis].float()
                )
            moved = values.movedim(axis + 2, -1)
            shape = moved.shape
            flat = moved.reshape(shape[0], shape[1], -1, shape[-1])
            values = torch.matmul(flat, matrix.to(flat.dtype).transpose(-1, -2)[None])
            values = values.reshape(shape).movedim(-1, axis + 2)
        return values

    def forward(self, h, bases, valid):
        normalized = self.norm(h.movedim(1, -1)).movedim(-1, 1) * valid
        neighbors = self.aggregate(normalized, bases)
        return (h + self.update(torch.cat((normalized, neighbors), dim=1))) * valid


class NonlinearNeighborhoodTokens(OverlappingSpacetimeTokens):
    def __init__(self, *args, nonlinear_residual, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            self.spatial_dim != 3
            or not self.periodic
            or not self.continuous_integral
            or self.input_position is None
            or self.detail_residual
            or self.kernel_grid is None
            or self.support_boundary != "partition"
            or self.kernel_parameterization != "reference_patch_v1"
        ):
            raise ValueError(
                "Nonlinear neighborhood tokens require periodic Kol2D reference-patch integrals"
            )
        required = {
            "version",
            "lift_channels",
            "lift_hidden_channels",
            "neighbor_layers",
            "neighbor_hidden_channels",
            "neighbor_radius",
            "neighbor_kernel_controls",
            "checkpoint_features",
            "zero_init_output",
        }
        if (
            set(nonlinear_residual) != required
            or nonlinear_residual["version"] != "physical_separable_v1"
        ):
            raise ValueError("Explicit complete physical_separable_v1 config required")
        cfg = nonlinear_residual
        channels, hidden = int(cfg["lift_channels"]), int(cfg["lift_hidden_channels"])
        layers, neighbor_hidden = int(cfg["neighbor_layers"]), int(cfg["neighbor_hidden_channels"])
        controls = int(cfg["neighbor_kernel_controls"])
        self.neighbor_radius = tuple(float(v) for v in cfg["neighbor_radius"])
        if (
            min(channels, hidden, layers, neighbor_hidden) <= 0
            or controls < 3
            or len(self.neighbor_radius) != 3
            or any(not math.isfinite(r) or not 0 < r <= 0.5 for r in self.neighbor_radius)
        ):
            raise ValueError("Invalid nonlinear residual dimensions/physical radii")
        if cfg["zero_init_output"] is not True:
            raise ValueError("This variant requires zero-initialized final residual projection")
        self.lift_channels = channels
        self.neighbor_controls = controls
        self.checkpoint_features = bool(cfg["checkpoint_features"])
        self.lift = PointFieldLift(self.in_channels, self.field_in_channels, channels, hidden)
        self.neighbor_blocks = nn.ModuleList(
            [PhysicalNeighborhoodBlock(channels, neighbor_hidden, controls) for _ in range(layers)]
        )
        self.nonlinear_kernel = InterpolatedContinuousKernel(
            self.kernel_grid,
            channels,
            self.channels,
            basis_layout="reference_left",
            coefficient_scale=self.kernel.coefficient_scale,
            patch_initialization=True,
        )
        self.residual_out = nn.Linear(self.channels, self.channels, bias=False)
        nn.init.zeros_(self.residual_out.weight)
        self._neighborhood_cache = {}

    def _neighbor_geometry(self, shape, device, time_axis):
        key = (tuple(shape), str(device), None if time_axis is None else tuple(time_axis))
        if key not in self._neighborhood_cache:
            axes = [torch.arange(n, device=device, dtype=torch.float32) / n for n in shape[:2]]
            axes.append(
                torch.linspace(0, 1, shape[-1], device=device)
                if time_axis is None
                else torch.as_tensor(time_axis, device=device, dtype=torch.float32)
            )
            if axes[-1].shape != (shape[-1],):
                raise ValueError("Physical neighbor frame times mismatch")
            with torch.autocast(device_type=device.type, enabled=False):
                bases = tuple(
                    neighborhood_bases(c, r, i < 2, self.neighbor_controls)
                    for i, (c, r) in enumerate(zip(axes, self.neighbor_radius))
                )
            if len(self._neighborhood_cache) >= 12:
                self._neighborhood_cache.pop(next(iter(self._neighborhood_cache)))
            self._neighborhood_cache[key] = bases
        return self._neighborhood_cache[key]

    def _nonlinear_content(self, inputs, measure, time_axis):
        bases = self._neighbor_geometry(inputs.shape[2:], inputs.device, time_axis)
        valid = (measure > 0).reshape(inputs.shape[0], 1, *inputs.shape[2:]).to(inputs.dtype)
        h = self.lift(inputs) * valid
        for block in self.neighbor_blocks:
            if self.checkpoint_features and self.training and torch.is_grad_enabled():
                h = checkpoint(block, h, bases, valid, use_reentrant=False)
            else:
                h = block(h, bases, valid)
        integration_bases, _, _ = self._basis_geometry(
            inputs.shape[2:], inputs.device, inputs.dtype, time_axis
        )
        coefficients = self._separable_accumulate(
            h * measure.reshape(inputs.shape[0], 1, *inputs.shape[2:]), integration_bases
        )
        interleaved = [v for pair in zip(self.centers_per_axis, self.kernel_grid) for v in pair]
        coefficients = coefficients.reshape(inputs.shape[0], self.lift_channels, *interleaved)
        order = [0, *range(2, 2 + 2 * self.spatial_dim, 2), 1, *range(3, 2 + 2 * self.spatial_dim, 2)]
        coefficients = coefficients.permute(order).reshape(inputs.shape[0], self.num_centers, -1)
        return F.linear(
            coefficients * self.nonlinear_kernel.coefficient_scale, self.nonlinear_kernel.weight
        )

    def _forward_axis(self, x, measure, time_axis=None):
        # Keep the inherited field + Fourier linear path exactly intact.
        linear_tokens = super()._forward_axis(x, measure, time_axis)
        inputs = self.input_position(x, time_axis)
        if self.checkpoint_features and self.training and torch.is_grad_enabled():
            nonlinear_tokens = checkpoint(
                self._nonlinear_content, inputs, measure, time_axis, use_reentrant=False
            )
        else:
            nonlinear_tokens = self._nonlinear_content(inputs, measure, time_axis)
        return linear_tokens + self.residual_out(nonlinear_tokens)
