# Copyright (c) 2026 Rohit Jena. All rights reserved.
# Distributed under the FireANTs License version 1.0; see LICENSE.
"""Tiled separable filtering for channels-last vector fields, with autograd."""
import torch
from fireants.losses.cc import separable_filtering

try:
    import fireants_fused_ops as ffo
except ImportError:
    ffo = None


class _SmoothField(torch.autograd.Function):
    @staticmethod
    def forward(ctx, field, transpose, *kernels):
        ctx.transpose = transpose
        ctx.save_for_backward(*kernels)
        output = torch.empty(field.shape, device=field.device, dtype=field.dtype)
        ffo.smooth_field(field, kernels, output, transpose)
        return output

    @staticmethod
    def backward(ctx, gradient):
        kernels = ctx.saved_tensors
        result = _SmoothField.apply(gradient, not ctx.transpose, *kernels)
        return (result, None, *(None for _ in kernels))


def smooth_field(field, kernels, out=None):
    """Zero-padded separable filtering of [B, H, W, (D), C] vector fields.

    CUDA tiles preserve per-axis dtype rounding and accept strided inputs. An
    optional distinct, dense output reuses storage in no-grad optimizer updates.
    Other devices, dtypes, kernels, and extensions retain convolution filtering.
    """
    kernels = [k.to(field).contiguous() for k in kernels]
    supported = (ffo is not None and hasattr(ffo, 'field_smoothing_supported')
                 and not any(k.requires_grad for k in kernels)
                 and ffo.field_smoothing_supported(field, kernels))
    if out is not None and torch.is_grad_enabled() and (field.requires_grad or any(k.requires_grad for k in kernels)):
        raise ValueError('preallocated smoothing output requires a no-grad operation')
    if supported:
        if out is not None:
            ffo.smooth_field(field, kernels, out, False)
            return out
        return _SmoothField.apply(field, False, *kernels)
    to_image = (0, field.ndim-1, *range(1, field.ndim-1))
    to_field = (0, *range(2, field.ndim), 1)
    result = separable_filtering(field.permute(*to_image), kernels).permute(*to_field)
    if out is not None:
        out.copy_(result)
        return out
    return result
