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


''' class for SGD for compositive warps '''
import torch
import math
from numbers import Real
from torch.nn import functional as F
# from fireants.utils.imageutils import compute_inverse_warp_displacement
from fireants.utils.imageutils import jacobian as jacobian_fn
from fireants.losses.cc import separable_filtering
from fireants.utils.field_smoothing import smooth_field
from fireants.interpolator import fireants_interpolator
from fireants.registration.distributed.utils import add_distributed_padding, crop_distributed_padding
import logging
logger = logging.getLogger(__name__)
from fireants.registration.distributed import parallel_state
from typing import Optional
from fireants.utils.globals import MIN_IMG_SIZE

import os
import logging
logger = logging.getLogger(__name__)
USE_NO_GP = bool(int(os.environ.get('USE_NO_GP', '0').lower()))

def _compose_displacement_fields(u, v, affine_init, grid):
    """Displacement of (Id + u) ∘ (Id + v): apply v first, then u.

    Result at x: v(x) + u(x + v(x))
    """
    return v + fireants_interpolator.warp_composer(u, affine=affine_init, v=v, grid=grid, align_corners=True)


def compose_n_warps(u, n, affine_init, grid):
    """Compute displacement of (Id + u)^n via binary scaling-and-squaring.

    For n = 13 = 8 + 4 + 1:
        result = (Id + u)^8 ∘ (Id + u)^4 ∘ (Id + u)^1

    Powers of 2 are built by repeated squaring; only the powers whose
    bit is set in n are composed (from lowest to highest exponent so that
    the highest-exponent term is applied outermost, matching the notation
    above).
    """
    if n <= 1:
        return u

    result = None
    power = u.clone()   # displacement of (Id + u)^(2^k), starting at k=0

    while n > 0:
        if n & 1:
            if result is None:
                result = power.clone()
            else:
                # higher-exponent power is applied after accumulated result
                result = _compose_displacement_fields(power, result, affine_init, grid)
        power = _compose_displacement_fields(power, power, affine_init, grid)
        n >>= 1

    return result


def adam_update_fused_baseline(grad, exp_avg, exp_avg_sq, beta1, beta2, eps):
    grad.copy_(exp_avg / (beta1) / (exp_avg_sq / (beta2)).sqrt().add_(eps))

try:
    import fireants_fused_ops as ffo
    adam_update_fused = ffo.adam_update_fused
except ImportError:
    logger.warning("Fused ops not found, using baseline implementation")
    adam_update_fused = adam_update_fused_baseline

## Function for smoothing
def _get_smoothing_wrapper(optimizer):
    '''
    Get wrapper for smoothing

    Binds the permutations by value: callers store this wrapper on the optimizer itself, so closing
    over `optimizer` makes it reference itself and leaks every warp. Set in __init__, never reassigned.
    '''
    gp_group = parallel_state.get_parallel_state().get_current_gp_group() if parallel_state.is_initialized() else [0]
    gp_size = len(gp_group)
    permute_vtoimg = optimizer.permute_vtoimg
    permute_imgtov = optimizer.permute_imgtov

    if gp_size <= 1:
        def smoothing_wrapper_nodist(tensor, kernels, padding=0, out=None):
            return smooth_field(tensor, kernels, out=out)
        return smoothing_wrapper_nodist
    else:
        # write a distributed version
        dim_to_shard = optimizer.dim_to_shard
        def smoothing_wrapper_dist(tensor, kernels, padding=0, out=None):
            if padding > 0:
                tensor = add_distributed_padding(tensor, padding, dim_to_shard-1) # 2 will be added to dim_to_shard anyway
            tensor = separable_filtering(tensor.permute(*permute_vtoimg).contiguous(), kernels).permute(*permute_imgtov).contiguous()
            if padding > 0:
                tensor = crop_distributed_padding(tensor, padding, dim_to_shard-1)
            if out is not None:
                out.copy_(tensor)
                return out
            return tensor
        return smoothing_wrapper_dist

def validate_adam_moment_scale(value, scales=None):
    """Validate the optimizer option, and its registration schedule if known."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError("adam_moment_scale must be a finite positive number")
    if scales is not None and value != 1 and value not in scales:
        raise ValueError(f"adam_moment_scale must be 1 or a value from scales; got {value} for {scales}")


class WarpAdam:
    ''' at the moment we only support a single warp function 
    also supports multi-scale (by simply interpolating to the target size)
    shape of warp = [B, H, W, [D], dims]
    '''
    def __init__(self, warp, lr,
                 beta1=0.9, beta2=0.99, weight_decay=0, eps=1e-8,
                 scaledown=False, multiply_jacobian=False,
                 smoothing_gaussians=None,
                 grad_gaussians=None,
                 freeform=False,
                 offload=False,   # try offloading to CPU
                 reset=False,
                 reset_step=True,
                 compose_n=1,     # apply (Id + update)^n before composing with existing warp
                 # distributed params
                 rank: int = 0, 
                 dim_to_shard: int = 0,
                 dtype: torch.dtype = torch.float32,
                 adam_moment_scale: float = 1,
                 reference_size=None):
        # init
        self.dtype = dtype
        if beta1 < 0.0 or beta1 >= 1.0:
            raise ValueError("Invalid beta1 value: {}".format(beta1))
        if beta2 < 0.0 or beta2 >= 1.0:
            raise ValueError("Invalid beta2 value: {}".format(beta2))
        if weight_decay < 0.0:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
        if lr < 0.0:
            raise ValueError("Invalid lr value: {}".format(lr))
        self.n_dims = len(warp.shape) - 2
        validate_adam_moment_scale(adam_moment_scale)
        self.adam_moment_scale = adam_moment_scale
        self.reference_size = tuple(reference_size if reference_size is not None else warp.shape[1:-1])
        if len(self.reference_size) != self.n_dims or any(s < 1 for s in self.reference_size):
            raise ValueError("reference_size must match the positive spatial dimensions of the field")
        if adam_moment_scale != 1 and parallel_state.is_initialized():
            if len(parallel_state.get_parallel_state().get_current_gp_group()) > 1:
                raise NotImplementedError("capped Adam moments require an unsharded spatial field")
        # get half resolutions
        self.half_resolution = 1.0/(max(warp.shape[1:-1]) - 1)
        self.warp = warp
        self.freeform = freeform
        self.lr = lr
        self.eps = eps
        self.beta1 = beta1
        self.beta2 = beta2
        self.step_t = 0    # initialize step to 0
        self.weight_decay = weight_decay
        self.multiply_jacobian = multiply_jacobian
        self.reset = reset
        self.reset_step = reset_step
        self.compose_n = compose_n
        self.scaledown = scaledown   # if true, the scale the gradient even if norm is below 1
        # offload params
        self.device = warp.device
        self.adam_update_kernel = adam_update_fused if self.device.type == 'cuda' else adam_update_fused_baseline
        self.offload = offload
        # warp grad params
        state_device = self.device if not self.offload else 'cpu'
        if self.adam_moment_scale == 1:
            self.exp_avg = torch.zeros_like(warp, device=state_device)
            self.exp_avg_sq = torch.zeros_like(warp, device=state_device)
        else:
            moment_shape = (warp.shape[0], *self._moment_size(warp.shape[1:-1]), self.n_dims)
            self.exp_avg = torch.zeros(moment_shape, dtype=warp.dtype, device=state_device)
            self.exp_avg_sq = torch.zeros_like(self.exp_avg)
        self.permute_imgtov = (0, *range(2, self.n_dims+2), 1)  # [N, HWD, dims] -> [N, HWD, dims] -> [N, dims, HWD]
        self.permute_vtoimg = (0, self.n_dims+1, *range(1, self.n_dims+1))  # [N, dims, HWD] -> [N, HWD, dims]
        # set grid
        self.batch_size = batch_size = warp.shape[0]
        # init grid
        self.affine_init = torch.eye(self.n_dims, self.n_dims+1, device=warp.device, dtype=dtype)[None].expand(batch_size, -1, -1).contiguous()
        self.initialize_grid(warp.shape[1:-1])
        # gaussian smoothing parameters (if any)
        self.smoothing_gaussians = smoothing_gaussians
        self.grad_gaussians = grad_gaussians            # unused
        # distributed params
        self.rank = rank
        self.dim_to_shard = dim_to_shard
        # get padding lengths
        if self.smoothing_gaussians is not None:
            self.padding_smoothing = [len(x) for x in self.smoothing_gaussians] if isinstance(self.smoothing_gaussians, (list, tuple)) else [len(self.smoothing_gaussians) for _ in range(self.n_dims)]
            self.padding_smoothing = (self.padding_smoothing[self.dim_to_shard] - 1) // 2
        else:
            self.padding_smoothing = 0

        if USE_NO_GP:
            logger.warning(f"⚠️ Overriding GP with no GP (use this setting with caution)")
            self.padding_smoothing = 0
        # get wrapper around smoothing for distributed / not distributed
        self.smoothing_wrapper = _get_smoothing_wrapper(self)
    
    def _moment_size(self, size):
        if self.adam_moment_scale == 1:
            return tuple(size)
        return tuple(min(current, max(int(full / self.adam_moment_scale), MIN_IMG_SIZE))
                     for current, full in zip(size, self.reference_size))

    def _resample_field(self, field, size, out=None):
        """Linear field resampling, optionally directly into an existing buffer.

        The native out operator accepts the channels-last image memory format,
        avoiding a full-resolution intermediate when projecting the update.
        """
        if out is None:
            out = torch.empty((field.shape[0], *size, self.n_dims), dtype=field.dtype, device=field.device)
        operator = (torch.ops.aten.upsample_bilinear2d.out if self.n_dims == 2
                    else torch.ops.aten.upsample_trilinear3d.out)
        operator(field.permute(*self.permute_vtoimg), list(size), True,
                 out=out.permute(*self.permute_vtoimg))
        return out

    def cleanup(self):
        # manually clean up
        del self.exp_avg
        del self.exp_avg_sq
        del self.grid
    
    def set_data_and_size(self, warp, size, grid_copy=None):
        ''' change the optimization variables sizes '''
        field_size_changed = tuple(self.warp.shape[1:-1]) != tuple(size)
        self.warp = warp
        moment_size = self._moment_size(size)
        mode = 'bilinear' if self.n_dims == 2 else 'trilinear'

        # check size to upsample if not already in correct size
        if tuple(self.exp_avg.shape[1:-1]) != moment_size:
            if self.offload:
                self.exp_avg = self.exp_avg.to(self.device)
                self.exp_avg_sq = self.exp_avg_sq.to(self.device)

            # if resetting, we dont need to interpolate at all
            if self.reset:
                logger.info("Resetting optimizer")
                warp_size = [self.batch_size, *moment_size, self.n_dims]
                self.exp_avg = torch.zeros(warp_size, dtype=self.exp_avg.dtype, device=self.device if not self.offload else 'cpu')
                self.exp_avg_sq = torch.zeros(warp_size, dtype=self.exp_avg_sq.dtype, device=self.device if not self.offload else 'cpu')
            else:
                self.exp_avg = F.interpolate(self.exp_avg.detach().permute(*self.permute_vtoimg), size=moment_size, mode=mode, align_corners=True,
                                    ).permute(*self.permute_imgtov)
                self.exp_avg_sq = F.interpolate(self.exp_avg_sq.detach().permute(*self.permute_vtoimg), size=moment_size, mode=mode, align_corners=True,
                                    ).permute(*self.permute_imgtov)
            
            # offload it back to CPU
            if self.offload:
                self.exp_avg = self.exp_avg.to('cpu')
                self.exp_avg_sq = self.exp_avg_sq.to('cpu')

        elif self.reset and field_size_changed:
            # A new optimization level can share the capped state shape.
            self.exp_avg.zero_()
            self.exp_avg_sq.zero_()

        self.half_resolution = 1.0/(max(warp.shape[1:-1]) - 1)
        if self.reset_step:
            self.step_t = 0
        self.initialize_grid(size, grid_copy=grid_copy)
        # print(self.warp.shape, warpinv)
    
    def initialize_grid(self, size, grid_copy=None):
        ''' initialize the grid (so that we can use it independent of the grid elsewhere) '''
        if fireants_interpolator.use_ffo:
            self.grid = None
        else:
            if grid_copy is None:
                self.grid = F.affine_grid(self.affine_init, [self.batch_size, 1, *size], align_corners=True).detach()
            else:
                self.grid = grid_copy 

    def zero_grad(self):
        ''' set the gradient to none '''
        self.warp.grad = None
    
    def augment_jacobian(self, u):
        # Multiply u (which represents dL/dphi most likely) with Jacobian indexed by J[..., xyz, ..., phi]
        if fireants_interpolator.use_ffo:
            #TODO: Implement Jacobian computation for fused grid sampler
            logger.warning("Using fused grid sampler, Jacobian is not computed, returning input")
            return u
        else:
            jac = jacobian_fn(self.warp.data + self.grid, normalize=True)  # [B, dims, H, W, [D], dims]
            if self.n_dims == 2:
                ujac = torch.einsum('bxhwp,bhwp->bhwx', jac, u)
            else:
                ujac = torch.einsum('bxhwdp,bhwdp->bhwdx', jac, u)
            return ujac
    
    def step(self, loss: Optional[torch.Tensor] = None):
        ''' check for momentum, and other things '''
        grad = self.warp.grad.data
        if self.multiply_jacobian:
            grad = self.augment_jacobian(grad)
        # add weight decay term
        if self.weight_decay > 0:
            grad.add_(self.warp.data, alpha=self.weight_decay)
        # compute moments
        self.step_t += 1

        # we onload this to GPU
        if self.offload:
            # torch.cuda.synchronize()
            # move to device
            self.exp_avg = self.exp_avg.to(self.device)
            self.exp_avg_sq = self.exp_avg_sq.to(self.device)

        moment_grad = (grad if tuple(grad.shape[1:-1]) == tuple(self.exp_avg.shape[1:-1])
                       else self._resample_field(grad, self.exp_avg.shape[1:-1]))
        self.exp_avg.mul_(self.beta1).add_(moment_grad, alpha=1-self.beta1)
        self.exp_avg_sq.mul_(self.beta2).addcmul_(moment_grad, moment_grad.conj(), value=1-self.beta2)
        # bias correction
        beta_correction1 = 1 - self.beta1 ** self.step_t
        beta_correction2 = 1 - self.beta2 ** self.step_t

        # adam_update_fused(grad, self.exp_avg, self.exp_avg_sq, beta_correction1, beta_correction2, self.eps)
        self.adam_update_kernel(moment_grad, self.exp_avg, self.exp_avg_sq, beta_correction1, beta_correction2, self.eps)
        if moment_grad is not grad:
            self._resample_field(moment_grad, grad.shape[1:-1], out=grad)
        del moment_grad

        # we offload this to CPU
        if self.offload:
            # torch.cuda.synchronize()
            # move to device
            self.exp_avg = self.exp_avg.to('cpu')
            self.exp_avg_sq = self.exp_avg_sq.to('cpu')
            torch.cuda.empty_cache()

        # denom = (self.exp_avg_sq / beta_correction2).sqrt().add_(self.eps)
        # get updated gradient (this will be normalized and passed in)
        # grad = self.exp_avg / beta_correction1 / denom
        # grad.copy_(self.exp_avg).div_(beta_correction1).div_(denom)
        # del denom
        # grad.data.copy_(self.exp_avg / beta_correction1)
        # grad.data.div_(denom)
        # renormalize and update warp
        if self.freeform:
            grad.mul_(-self.lr)
            if self.compose_n > 1:
                grad = compose_n_warps(grad, self.compose_n, self.affine_init, self.grid)
            # self.warp.data.copy_(grad + self.warp.data)
            self.warp.data.add_(grad)
            if self.smoothing_gaussians is not None:
                self.warp.data = self.smoothing_wrapper(self.warp.data, self.smoothing_gaussians, self.padding_smoothing)
        else:
            # This is the diffeomorphic update
            # gradmax = self.eps + grad.reshape(grad.shape[0], -1).abs().max(1).values  # [B,]
            gradmax = self.eps + grad.norm(p=2, dim=-1, keepdim=True).flatten(1).max(1).values
            gradmax = gradmax.reshape(-1, *([1])*(self.n_dims+1))
            if not self.scaledown:  # if scaledown is "True", then we scale down even if the norm is below 1
                gradmax = torch.clamp(gradmax, min=1)
            # print(gradmax.abs().min(), gradmax.abs().max())
            # grad = grad / gradmax * self.half_resolution   # norm is now 0.5r
            grad.div_(gradmax).mul_(self.half_resolution)
            # multiply by learning rate
            grad.mul_(-self.lr)
            if self.compose_n > 1:
                grad = compose_n_warps(grad, self.compose_n, self.affine_init, self.grid)
            # print(grad.abs().max().item(), self.half_resolution, self.warp.shape)
            # compositional update
            # w = grad + F.grid_sample(self.warp.data.permute(*self.permute_vtoimg), self.grid + grad, mode='bilinear', align_corners=True).permute(*self.permute_imgtov)
            # w = grad + 
            ## grad = grad + warp * (x + grad)   # this is the compositional update
            grad.add_(fireants_interpolator.warp_composer(self.warp.data, affine=self.affine_init, v=grad, grid=self.grid, align_corners=True))
            ### WRONG Code below - do not uncomment (think why)
            # fireants_interpolator.warp_composer(self.warp.data, affine=self.affine_init, v=grad, grid=self.grid, align_corners=True, min_coords=None, max_coords=None, output=grad)
            # w = grad
            # smooth result if asked for
            if self.smoothing_gaussians is not None:
                grad = self.smoothing_wrapper(grad, self.smoothing_gaussians, self.padding_smoothing, out=self.warp.data)
            self.warp.data.copy_(grad)
