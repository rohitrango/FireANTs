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
from fireants.utils.imageutils import jacobian as jacobian_fn
from fireants.interpolator import fireants_interpolator
from fireants.registration.distributed import parallel_state
from fireants.registration.optimizers.adam import _get_smoothing_wrapper, compose_n_warps
import logging
logger = logging.getLogger(__name__)
from typing import Optional

class WarpSGD:
    ''' at the moment we only support a single warp function
    also supports multi-scale (by simply interpolating to the target size)

    shape of warp = [B, H, W, [D], dims]
    '''
    def __init__(self, warp, lr,
                 momentum=0, dampening=0, weight_decay=0, nesterov=False, scaledown=False, multiply_jacobian=False,
                 smoothing_gaussians=None, grad_gaussians=None,
                 freeform=False,
                 compose_n=10,     # apply (Id + update)^n before composing with existing warp
                 # distributed params
                 rank: int = 0,
                 dim_to_shard: int = 0,
                 dtype: torch.dtype = torch.float32,
                 update_dtype: Optional[torch.dtype] = None):
        # init
        self.dtype = dtype
        if update_dtype not in (None, torch.float32, torch.bfloat16):
            raise ValueError('update_dtype must be torch.float32 or torch.bfloat16')
        self.update_dtype = dtype if update_dtype is None else update_dtype
        self.freeform = freeform
        if freeform:
            logger.warning("Freeform warps are not supported yet, setting freeform to False")
            freeform = False

        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        if momentum < 0.0:
            raise ValueError("Invalid momentum value: {}".format(momentum))
        if weight_decay < 0.0:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
        if lr < 0.0:
            raise ValueError("Invalid lr value: {}".format(lr))
        self.n_dims = len(warp.shape) - 2
        # get half resolutions
        self.half_resolution = 1.0/(max(warp.shape[1:-1]) - 1)
        self.warp = warp
        self.lr = lr
        self.momentum = momentum
        self.dampening = dampening
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.multiply_jacobian = multiply_jacobian
        self.compose_n = compose_n
        self.scaledown = scaledown   # if true, normalize each voxel's gradient by its own norm, not by the image's largest
        self.velocity = torch.zeros(warp.shape, device=warp.device, dtype=self.update_dtype) if momentum > 0 else None
        self.permute_imgtov = (0, *range(2, self.n_dims+2), 1)  # [N, HWD, dims] -> [N, HWD, dims] -> [N, dims, HWD]
        self.permute_vtoimg = (0, self.n_dims+1, *range(1, self.n_dims+1))  # [N, dims, HWD] -> [N, HWD, dims]
        self.eps = 1e-10
        # set grid
        self.batch_size = batch_size = warp.shape[0]
        # init grid
        self.affine_init = torch.eye(self.n_dims, self.n_dims+1, device=warp.device, dtype=dtype)[None].expand(batch_size, -1, -1).contiguous()
        self.initialize_grid(warp.shape[1:-1])
        # gaussian smoothing parameters (if any)
        self.smoothing_gaussians = smoothing_gaussians
        self.grad_gaussians = grad_gaussians
        # distributed params
        self.rank = rank
        self.dim_to_shard = dim_to_shard
        # get padding lengths
        if self.smoothing_gaussians is not None:
            self.padding_smoothing = [len(x) for x in self.smoothing_gaussians] if isinstance(self.smoothing_gaussians, (list, tuple)) else [len(self.smoothing_gaussians) for _ in range(self.n_dims)]
            self.padding_smoothing = (self.padding_smoothing[self.dim_to_shard] - 1) // 2
        else:
            self.padding_smoothing = 0
        # get wrapper around smoothing for distributed / not distributed
        self.smoothing_wrapper = _get_smoothing_wrapper(self)

    def cleanup(self):
        # manually clean up
        del self.velocity
        del self.grid

    def set_data_and_size(self, warp, size, grid_copy=None):
        ''' change the optimization variables sizes '''
        self.warp = warp
        mode = 'bilinear' if self.n_dims == 2 else 'trilinear'
        if self.velocity is not None:
            self.velocity = F.interpolate(self.velocity.detach().permute(*self.permute_vtoimg), size=size, mode=mode, align_corners=True,
                                ).permute(*self.permute_imgtov)
        self.half_resolution = 1.0/(max(warp.shape[1:-1]) - 1)
        self.initialize_grid(size, grid_copy=grid_copy)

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
        grad = self.warp.grad.data.detach().to(self.update_dtype)
        if self.multiply_jacobian:
            grad = self.augment_jacobian(grad)
        # add weight decay term
        if self.weight_decay > 0:
            grad.add_(self.warp.data.to(grad.dtype), alpha=self.weight_decay)
        # add momentum
        if self.momentum > 0:
            if self.velocity is None:
                self.velocity = self.warp.data
            else:
                self.velocity.mul_(self.momentum).add_(grad, alpha=1-self.dampening)
            # update equation for nesterov or not
            buf = self.velocity
            if self.nesterov:
                # grad = grad.add(buf, alpha=self.momentum)
                grad.add_(buf, alpha=self.momentum)
            else:
                # grad = buf
                grad.copy_(buf)
        ## renormalize and update warp (per pixel)
        gradmax = self.eps + grad.norm(p=2, dim=-1, keepdim=True)
        # gradmean = gradmax.flatten(1).mean(1)  # [B,]
        # gradmean = gradmean.reshape(-1, *([1])*(self.n_dims+1)).expand(*gradmax.shape)
        # gradmax[gradmax < gradmean] = gradmean[gradmax < gradmean]

        ## renormalize and update warp
        # if scaledown is "True", every voxel moves by the learning rate (in half voxels, composed compose_n times); otherwise
        # the voxel with the largest gradient of its image does, and the others in proportion, whatever the gradient's scale
        if not self.scaledown:
            gradmax = gradmax.flatten(1).amax(1)  # [B,]
            if parallel_state.is_initialized():  # the shards of an image share its maximum
                parallel_state.all_reduce_across_gp_ranks(gradmax, op=torch.distributed.ReduceOp.MAX)
            gradmax = gradmax.reshape(-1, *([1])*(self.n_dims+1))
        # grad = grad / gradmax * self.half_resolution   # norm is now 0.5r
        grad.div_(gradmax).mul_(self.half_resolution)
        # multiply by learning rate
        grad.mul_(-self.lr)
        if self.compose_n > 1:
            grad = compose_n_warps(grad, self.compose_n, self.affine_init, self.grid,
                                   direct=self.update_dtype == torch.bfloat16)
        # compositional update
        if self.freeform:
            grad.add_(self.warp.data.to(grad.dtype))
        elif not isinstance(self.warp, torch.Tensor) or self.update_dtype == torch.bfloat16:
            from fireants.interpolator.quantized import compose
            with torch.no_grad():
                grad = compose(self.warp, grad)
        else:
            grad.add_(fireants_interpolator.warp_composer(self.warp.data.to(self.dtype), affine=self.affine_init, v=grad, grid=self.grid, align_corners=True))
        # smooth result if asked for
        if self.smoothing_gaussians is not None:
            grad = self.smoothing_wrapper(grad, self.smoothing_gaussians, self.padding_smoothing)
        if isinstance(self.warp, torch.Tensor):
            self.warp.data.copy_(grad)
        else:
            self.warp.encode_(grad)
        pass
