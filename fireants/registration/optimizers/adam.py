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
from torch.nn import functional as F
# from fireants.utils.imageutils import compute_inverse_warp_displacement
from fireants.utils.imageutils import jacobian as jacobian_fn
from fireants.losses.cc import separable_filtering
from fireants.interpolator import fireants_interpolator
from fireants.registration.distributed.utils import add_distributed_padding, crop_distributed_padding
import logging
logger = logging.getLogger(__name__)
from fireants.registration.distributed import parallel_state
from typing import Optional

import os
import logging
logger = logging.getLogger(__name__)
USE_NO_GP = bool(int(os.environ.get('USE_NO_GP', '0').lower()))

def _compose_displacement_fields(u, v, affine_init, grid, direct=False):
    """Displacement of (Id + u) ∘ (Id + v): apply v first, then u.

    Result at x: v(x) + u(x + v(x))
    """
    if direct:
        from fireants.interpolator.quantized import compose
        return compose(u, v)
    return v + fireants_interpolator.warp_composer(u, affine=affine_init, v=v, grid=grid, align_corners=True)


def compose_n_warps(u, n, affine_init, grid, direct=False):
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
                result = _compose_displacement_fields(power, result, affine_init, grid, direct=direct)
        power = _compose_displacement_fields(power, power, affine_init, grid, direct=direct)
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
        def smoothing_wrapper_nodist(tensor, kernels, padding=0):
            # tensor is a warp field
            tensor = separable_filtering(tensor.permute(*permute_vtoimg).contiguous(), kernels).permute(*permute_imgtov).contiguous()
            return tensor
        return smoothing_wrapper_nodist
    else:
        # write a distributed version
        dim_to_shard = optimizer.dim_to_shard
        def smoothing_wrapper_dist(tensor, kernels, padding=0):
            if padding > 0:
                tensor = add_distributed_padding(tensor, padding, dim_to_shard-1) # 2 will be added to dim_to_shard anyway
            tensor = separable_filtering(tensor.permute(*permute_vtoimg).contiguous(), kernels).permute(*permute_imgtov).contiguous()
            if padding > 0:
                tensor = crop_distributed_padding(tensor, padding, dim_to_shard-1)
            return tensor
        return smoothing_wrapper_dist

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
                 state_dtype: Optional[torch.dtype] = None,
                 update_dtype: Optional[torch.dtype] = None):
        # init
        self.dtype = dtype
        if update_dtype not in (None, torch.float32, torch.bfloat16):
            raise ValueError('update_dtype must be torch.float32 or torch.bfloat16')
        self.update_dtype = dtype if update_dtype is None else update_dtype
        if state_dtype not in (None, torch.float32, torch.bfloat16):
            raise ValueError('state_dtype must be torch.float32 or torch.bfloat16')
        self.state_dtype = self.update_dtype if state_dtype is None else state_dtype
        if beta1 < 0.0 or beta1 >= 1.0:
            raise ValueError("Invalid beta1 value: {}".format(beta1))
        if beta2 < 0.0 or beta2 >= 1.0:
            raise ValueError("Invalid beta2 value: {}".format(beta2))
        if weight_decay < 0.0:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
        if lr < 0.0:
            raise ValueError("Invalid lr value: {}".format(lr))
        self.n_dims = len(warp.shape) - 2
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
        if self.update_dtype == torch.bfloat16:
            # Keep bias-correction, sqrt/division intermediates as BF16 tensors
            # rather than using a float-expression fused update.
            self.adam_update_kernel = adam_update_fused_baseline
        self.offload = offload
        # warp grad params
        self.exp_avg = torch.zeros(warp.shape, dtype=self.state_dtype, device=self.device if not self.offload else 'cpu')
        self.exp_avg_sq = torch.zeros(warp.shape, dtype=self.state_dtype, device=self.device if not self.offload else 'cpu')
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
    
    def cleanup(self):
        # manually clean up
        del self.exp_avg
        del self.exp_avg_sq
        del self.grid
    
    def set_data_and_size(self, warp, size, grid_copy=None):
        ''' change the optimization variables sizes '''
        self.warp = warp
        mode = 'bilinear' if self.n_dims == 2 else 'trilinear'

        # check size to upsample if not already in correct size
        if any([s != size[i] for i, s in enumerate(self.exp_avg.shape[1:-1])]):
            if self.offload:
                self.exp_avg = self.exp_avg.to(self.device)
                self.exp_avg_sq = self.exp_avg_sq.to(self.device)

            # if resetting, we dont need to interpolate at all
            if self.reset:
                logger.info("Resetting optimizer")
                warp_size = [self.batch_size, *size, self.n_dims]
                self.exp_avg = torch.zeros(warp_size, dtype=self.exp_avg.dtype, device=self.device if not self.offload else 'cpu')
                self.exp_avg_sq = torch.zeros(warp_size, dtype=self.exp_avg_sq.dtype, device=self.device if not self.offload else 'cpu')
            else:
                self.exp_avg = F.interpolate(self.exp_avg.detach().permute(*self.permute_vtoimg), size=size, mode=mode, align_corners=True, 
                                    ).permute(*self.permute_imgtov).contiguous()
                self.exp_avg_sq = F.interpolate(self.exp_avg_sq.detach().permute(*self.permute_vtoimg), size=size, mode=mode, align_corners=True, 
                                    ).permute(*self.permute_imgtov).contiguous()
            
            # offload it back to CPU
            if self.offload:
                self.exp_avg = self.exp_avg.to('cpu')
                self.exp_avg_sq = self.exp_avg_sq.to('cpu')

        self.half_resolution = 1.0/(max(warp.shape[1:-1]) - 1)
        if self.reset_step:
            self.step_t = 0
        self.initialize_grid(size, grid_copy=grid_copy)
        # print(self.warp.shape, warpinv)
    
    def initialize_grid(self, size, grid_copy=None):
        ''' initialize the grid (so that we can use it independent of the grid elsewhere) '''
        if (fireants_interpolator.use_ffo or not isinstance(self.warp, torch.Tensor)
                or self.update_dtype == torch.bfloat16):
            self.grid = None
        else:
            if grid_copy is None:
                self.grid = F.affine_grid(self.affine_init, [self.batch_size, 1, *size], align_corners=True).detach()
            else:
                self.grid = grid_copy 

    def zero_grad(self):
        ''' set the gradient to none '''
        self.warp.grad = None
        if not isinstance(self.warp, torch.Tensor):
            self.warp.zero_grad()
    
    def augment_jacobian(self, u):
        # Multiply u (which represents dL/dphi most likely) with Jacobian indexed by J[..., xyz, ..., phi]
        if fireants_interpolator.use_ffo:
            #TODO: Implement Jacobian computation for fused grid sampler
            logger.warning("Using fused grid sampler, Jacobian is not computed, returning input")
            return u
        else:
            grid = self.grid
            if grid is None:
                grid = F.affine_grid(self.affine_init, [self.batch_size, 1, *self.warp.shape[1:-1]], align_corners=True)
            jac = jacobian_fn(self.warp.data + grid, normalize=True).to(u.dtype)  # [B, dims, H, W, [D], dims]
            if self.n_dims == 2:
                ujac = torch.einsum('bxhwp,bhwp->bhwx', jac, u)
            else:
                ujac = torch.einsum('bxhwdp,bhwdp->bhwdx', jac, u)
            return ujac
    
    def step(self, loss: Optional[torch.Tensor] = None):
        ''' check for momentum, and other things '''
        if self.warp.grad is None:
            return
        grad = self.warp.grad.data.to(self.update_dtype).contiguous()
        if self.multiply_jacobian:
            grad = self.augment_jacobian(grad)
        # add weight decay term
        if self.weight_decay > 0:
            grad.add_(self.warp.data.to(grad.dtype), alpha=self.weight_decay)
        # compute moments
        self.step_t += 1

        # we onload this to GPU
        if self.offload:
            # torch.cuda.synchronize()
            # move to device
            self.exp_avg = self.exp_avg.to(self.device)
            self.exp_avg_sq = self.exp_avg_sq.to(self.device)

        # Cast only when explicitly requesting different storage/update formats.
        # BF16 state + BF16 updates create no FP32 moment promotion buffers.
        exp_avg = self.exp_avg.to(self.update_dtype)
        exp_avg_sq = self.exp_avg_sq.to(self.update_dtype)
        exp_avg.mul_(self.beta1).add_(grad, alpha=1-self.beta1)
        exp_avg_sq.mul_(self.beta2).addcmul_(grad, grad.conj(), value=1-self.beta2)
        # bias correction
        beta_correction1 = 1 - self.beta1 ** self.step_t
        beta_correction2 = 1 - self.beta2 ** self.step_t

        # adam_update_fused(grad, self.exp_avg, self.exp_avg_sq, beta_correction1, beta_correction2, self.eps)
        self.adam_update_kernel(grad, exp_avg, exp_avg_sq, beta_correction1, beta_correction2, self.eps)
        if self.state_dtype != self.update_dtype:
            self.exp_avg.copy_(exp_avg)
            self.exp_avg_sq.copy_(exp_avg_sq)
        del exp_avg, exp_avg_sq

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
                grad = compose_n_warps(grad, self.compose_n, self.affine_init, self.grid,
                                       direct=self.update_dtype == torch.bfloat16)
            # self.warp.data.copy_(grad + self.warp.data)
            if not isinstance(self.warp, torch.Tensor):
                grad.add_(self.warp.data.to(grad.dtype))
                if self.smoothing_gaussians is not None:
                    grad = self.smoothing_wrapper(grad, self.smoothing_gaussians, self.padding_smoothing)
                self.warp.encode_(grad)
                return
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
                grad = compose_n_warps(grad, self.compose_n, self.affine_init, self.grid,
                                       direct=self.update_dtype == torch.bfloat16)
            # print(grad.abs().max().item(), self.half_resolution, self.warp.shape)
            # compositional update
            # w = grad + F.grid_sample(self.warp.data.permute(*self.permute_vtoimg), self.grid + grad, mode='bilinear', align_corners=True).permute(*self.permute_imgtov)
            # w = grad + 
            ## grad = grad + warp * (x + grad)   # this is the compositional update
            if isinstance(self.warp, torch.Tensor) and self.update_dtype != torch.bfloat16:
                grad.add_(fireants_interpolator.warp_composer(self.warp.data.to(self.dtype), affine=self.affine_init, v=grad, grid=self.grid, align_corners=True))
            else:
                from fireants.interpolator.quantized import compose
                with torch.no_grad():
                    grad = compose(self.warp, grad)
            ### WRONG Code below - do not uncomment (think why)
            # fireants_interpolator.warp_composer(self.warp.data, affine=self.affine_init, v=grad, grid=self.grid, align_corners=True, min_coords=None, max_coords=None, output=grad)
            # w = grad
            # smooth result if asked for
            if self.smoothing_gaussians is not None:
                grad = self.smoothing_wrapper(grad, self.smoothing_gaussians, self.padding_smoothing)
            if isinstance(self.warp, torch.Tensor):
                self.warp.data.copy_(grad)
            else:
                self.warp.encode_(grad)
