# Copyright (c) 2026 Rohit Jena. All rights reserved.
#
# This file is part of FireANTs, distributed under the terms of
# the FireANTs License version 1.0. A copy of the license can be found
# in the LICENSE file at the root of this repository.
#
# IMPORTANT: This code is part of FireANTs and its use, reproduction, or
# distribution must comply with the full license terms, including:
# - Maintaining all copyright notices and bibliography references
# - Using only approved (re)-distribution channels
# - Proper attribution in derivative works
#
# For full license details, see: https://github.com/rohitrango/FireANTs/blob/main/LICENSE


"""Default tiled fused cross correlation for positive odd window sizes."""
import torch
import fireants_fused_ops as ffo
from fireants.losses.untiled_fusedcc import (
    UntiledLocalNormalizedCrossCorrelationLoss, reduction_table,
    FusedNCC2d, FusedNCC3d, FusedNCC2dGaussian, FusedNCC3dGaussian,
)


class FusedNCCTiled(torch.autograd.Function):
    """Tiled filtering with compact backward factors instead of saved moment volumes."""

    @staticmethod
    def forward(ctx, pred, target, weights, nr, dr, reduction, ants_gradient):
        reduction = reduction_table[reduction.lower()]
        out, state = ffo.cc_tiled_forward(
            pred, target, weights, reduction, nr, dr,
            pred.requires_grad and target.requires_grad, ants_gradient)
        ctx.save_for_backward(state, pred, target, weights)
        ctx.reduction, ctx.dr, ctx.ants_gradient = reduction, dr, ants_gradient
        return out

    @staticmethod
    def backward(ctx, grad_output):
        state, pred, target, weights = ctx.saved_tensors
        need_pred, need_target = ctx.needs_input_grad[:2]
        grad_pred, grad_target = ffo.cc_tiled_backward(
            state, pred, target, weights, grad_output.contiguous(),
            ctx.reduction, ctx.dr, ctx.ants_gradient, need_pred, need_target)
        return (grad_pred if need_pred else None, grad_target if need_target else None,
                None, None, None, None, None)


class FusedLocalNormalizedCrossCorrelationLoss(UntiledLocalNormalizedCrossCorrelationLoss):
    """Default tiled LNCC for rectangular/Gaussian windows of any positive odd width.

    Inherits the legacy loss configuration, mask handling, and scale interface.
    Unsupported extension/device/dtype configurations use the untiled path.
    """

    def _forward_impl(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if (hasattr(ffo, 'cc_tiled_supported')
                and ffo.cc_tiled_supported(pred, self.kernel_size,
                                           pred.requires_grad and target.requires_grad,
                                           self.use_ants_gradient)):
            if not hasattr(self, '_tiled_weights'):
                self._tiled_weights = {}
            key = (pred.device, pred.dtype, self.kernel_size, self.kernel_type, self.sigma)
            if key not in self._tiled_weights:
                if self.kernel_type == 'rectangular':
                    weights = torch.ones(self.kernel_size, device=pred.device, dtype=pred.dtype) / self.kernel_size
                elif self.kernel_type == 'gaussian':
                    if self.sigma <= 0:
                        raise ValueError('Gaussian sigma must be positive')
                    # Explicit coordinates support every odd size, including 1,
                    # without converting a device sigma to a host scalar.
                    x = torch.arange(-(self.kernel_size // 2), self.kernel_size // 2 + 1,
                                     device=pred.device, dtype=pred.dtype)
                    sigma = torch.as_tensor(self.sigma, device=pred.device, dtype=pred.dtype)
                    weights = torch.exp(-0.5 / (sigma * sigma) * x**2)
                    weights = weights / weights.sum()
                else:
                    raise ValueError(f'Unsupported kernel type: {self.kernel_type}')
                self._tiled_weights[key] = weights.float().contiguous()
            return -FusedNCCTiled.apply(
                pred, target, self._tiled_weights[key], self.smooth_nr, self.smooth_dr,
                self.reduction, self.use_ants_gradient)
        return super()._forward_impl(pred, target)
