"""Transolver-3-style exact linear reassociation for independent slice heads.

Keep full features for each head's weighted sum; splitting input features into
heads before summation would change a dense value projection. State-dict keys
and learned parameters remain unchanged. No point sampling is introduced.
"""

import torch


def raw_slice_sums(features, assignments, measure):
    batch, points, heads, slices = assignments.shape
    weighted = (assignments * measure.unsqueeze(-1)).reshape(batch, points, heads * slices)
    # One GEMM over all head/slice rows, avoiding a replicated per-head feature tensor.
    numerator = torch.bmm(weighted.transpose(1, 2), features.float())
    denominator = weighted.sum(dim=1).reshape(batch, heads, slices, 1)
    return numerator.reshape(batch, heads, slices, -1), denominator


def project_slice_sums(numerator, denominator, projection, eps):
    heads = numerator.shape[1]
    weight = projection.weight.float().reshape(heads, -1, numerator.shape[-1])
    projected = torch.einsum("bhsf,hdf->bhsd", numerator, weight)
    if projection.bias is not None:
        # Bias is multiplied by the ACTUAL mass before clamping: empty and
        # tiny-mass slices must remain equivalent to the original pointwise path.
        projected = projected + denominator * projection.bias.float().reshape(1, heads, 1, -1)
    return projected / denominator.clamp_min(eps)
