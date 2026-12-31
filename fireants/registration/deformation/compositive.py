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


'''
author: rohitrango
'''
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from typing import Union
from fireants.registration.deformation.abstract import AbstractDeformation
from fireants.io.image import Image, BatchedImages
from fireants.utils.imageutils import scaling_and_squaring, _find_integrator_n
from fireants.types import devicetype
from fireants.losses.cc import gaussian_1d, separable_filtering
from fireants.utils.util import grad_smoothing_hook
from fireants.utils.imageutils import jacobian
from fireants.registration.optimizers.sgd import WarpSGD
from fireants.registration.optimizers.adam import WarpAdam
from fireants.registration.optimizers.levenberg import WarpLevenbergMarquardt
from fireants.utils.globals import MIN_IMG_SIZE
from typing import Optional

from logging import getLogger
from copy import deepcopy

class CompositiveWarp(nn.Module, AbstractDeformation):
    '''
    Class for compositive warp function (collects gradients of dL/dp)
    The image is computed as M \circ (\phi + u)
    '''
    def __init__(self, fixed_images: BatchedImages, moving_images: BatchedImages,
                optimizer: str = 'Adam', optimizer_lr: float = 1e-2, optimizer_params: dict = {},
                init_scale: int = 1, 
                smoothing_grad_sigma: float = 0.5, smoothing_warp_sigma: float = 0.5, 
                freeform: bool = False,
                dtype: torch.dtype = torch.float32,
                displacement_dtype: Optional[torch.dtype] = None,
                displacement_amax: float = 0.25,
                displacement_rounding: str = 'stochastic',
                displacement_seed: int = 0,
                displacement_grad_dtype: Optional[torch.dtype] = None,
                save_memory_level: int = 0,
                ) -> None:
        super().__init__()
        if type(save_memory_level) is not int or save_memory_level not in (0, 1):
            raise ValueError('save_memory_level must be 0 or 1')
        self.save_memory_level = save_memory_level
        optimizer_params = deepcopy(optimizer_params)
        self.num_images = num_images = max(fixed_images.size(), moving_images.size())
        spatial_dims = fixed_images.shape[2:]  # [H, W, [D]]
        self.n_dims = len(spatial_dims)  # number of spatial dimensions
        self.freeform = freeform
        # permute indices
        self.permute_imgtov = (0, *range(2, self.n_dims+2), 1)  # [N, HWD, dims] -> [N, HWD, dims] -> [N, dims, HWD]
        self.permute_vtoimg = (0, self.n_dims+1, *range(1, self.n_dims+1))  # [N, dims, HWD] -> [N, HWD, dims]
        self.device = fixed_images.device
        if optimizer_lr > 1:
            getLogger("CompositiveWarp").warning(f'optimizer_lr is {optimizer_lr}, which is very high. Unexpected registration may occur.')

        # define warp and register it as a parameter
        # set size
        if init_scale > 1:
            spatial_dims = [max(int(s / init_scale), MIN_IMG_SIZE) for s in spatial_dims]
        displacement_dtype = dtype if displacement_dtype is None else displacement_dtype
        if displacement_dtype not in (torch.float32, torch.bfloat16, torch.float64, torch.float16, torch.int8):
            raise ValueError('unsupported displacement_dtype')
        self.quantized = displacement_dtype == torch.int8
        if optimizer.lower() in ('sgd', 'adam') and displacement_dtype in (torch.int8, torch.bfloat16, torch.float32):
            # Presets reproduce the mixed-precision and BF16-update experiments.
            # Explicit dtype options remain available as independent overrides.
            optimizer_params.setdefault('update_dtype', torch.float32 if save_memory_level == 0 else torch.bfloat16)
            if optimizer.lower() == 'adam':
                optimizer_params.setdefault('state_dtype', torch.bfloat16)
            if self.quantized and displacement_grad_dtype is None:
                displacement_grad_dtype = torch.bfloat16
        elif save_memory_level:
            raise ValueError('save_memory_level=1 requires compositive SGD/Adam with INT8, BF16 or FP32 fields')
        if not self.quantized and displacement_grad_dtype not in (None, displacement_dtype):
            raise ValueError('floating displacement parameters require a matching displacement_grad_dtype')
        if self.quantized:
            dtype = torch.float32
            from .quantized import QuantizedDisplacement
            if optimizer.lower() not in ('sgd', 'adam'):
                raise ValueError('INT8 displacement supports SGD and Adam')
            self.warp = QuantizedDisplacement(
                [num_images, *spatial_dims, self.n_dims], fixed_images.device,
                amax=displacement_amax, rounding=displacement_rounding, seed=displacement_seed,
                gradient_dtype=displacement_grad_dtype or optimizer_params.get('update_dtype') or torch.float32)
        else:
            warp = torch.zeros([num_images, *spatial_dims, self.n_dims], dtype=displacement_dtype, device=fixed_images.device)
            self.register_parameter('warp', nn.Parameter(warp))

        # attach grad hook if smooothing of the gradient is required
        self.smoothing_grad_sigma = smoothing_grad_sigma
        self.compute_dtype = dtype
        self.gradient_compute_dtype = optimizer_params.get('update_dtype') or dtype
        if smoothing_grad_sigma > 0:
            self.smoothing_grad_gaussians = [gaussian_1d(s, truncated=2) for s in (torch.zeros(self.n_dims, device=fixed_images.device, dtype=dtype) + smoothing_grad_sigma)]
        self.attach_grad_hook()

        # if the warp is also to be smoothed, add this constraint to the optimizer (in the optimizer_params dict)
        oparams = deepcopy(optimizer_params)
        self.smoothing_warp_sigma = smoothing_warp_sigma
        if self.smoothing_warp_sigma > 0:
            smoothing_warp_gaussians = [gaussian_1d(s, truncated=2) for s in (torch.zeros(self.n_dims, device=fixed_images.device, dtype=dtype) + smoothing_warp_sigma)]
            oparams['smoothing_gaussians'] = smoothing_warp_gaussians

        if oparams.get('freeform') is None:
            oparams['freeform'] = freeform
        # add optimizer
        optimizer = optimizer.lower()
        if optimizer == 'sgd':
            self.optimizer = WarpSGD(self.warp, lr=optimizer_lr, dtype=dtype, **oparams)
        elif optimizer == 'adam':
            self.optimizer = WarpAdam(self.warp, lr=optimizer_lr, dtype=dtype, **oparams)
        elif optimizer == 'levenberg':
            self.optimizer = WarpLevenbergMarquardt(self.warp, lr=optimizer_lr, dtype=dtype, **oparams)
        else:
            raise NotImplementedError(f'Optimizer {optimizer} not implemented')
    
    def attach_grad_hook(self):
        ''' attack the grad hook to the velocity field if needed '''
        if self.smoothing_grad_sigma > 0 and not self.quantized:
            compute_dtype = self.gradient_compute_dtype
            gaussians = self.smoothing_grad_gaussians
            def hook(grad):
                return grad_smoothing_hook(grad.to(compute_dtype), gaussians).to(grad.dtype)
            self.warp.register_hook(hook)
    
    def initialize_grid(self):
        ''' initialize grid to a size 
        Simply use the grid from the optimizer, which should be initialized to the correct size
        '''
        self.grid = self.optimizer.grid

    def set_zero_grad(self):
        ''' set the gradient to zero (or None) '''
        self.optimizer.zero_grad()
    
    def step(self, loss: Optional[torch.Tensor] = None):
        if self.quantized and self.smoothing_grad_sigma > 0 and self.warp.grad is not None:
            self.warp.grad = grad_smoothing_hook(
                self.warp.grad.to(self.gradient_compute_dtype), self.smoothing_grad_gaussians).to(self.warp.gradient_dtype)
        self.optimizer.step(loss)

    def get_warp(self):
        ''' return warp function '''
        warp = self.warp.decode() if self.quantized else self.warp
        return warp

    def sample_image(self, image, affine=None):
        if self.quantized:
            from fireants.interpolator.quantized import sample
            return sample(image, self.warp, affine=affine)
        from fireants.interpolator import fireants_interpolator
        return fireants_interpolator(image, affine=affine, grid=self.warp,
                                     mode='bilinear', align_corners=True, is_displacement=True)
    
    def get_inverse_warp(self):
        raise NotImplementedError('Inverse warp not implemented for compositive warp, use `compositive_warp_inverse` from warputils.py instead')
    
    def set_size(self, size):
        if self.quantized:
            self.warp.resize_(size)
            self.optimizer.set_data_and_size(self.warp, size)
            self.initialize_grid()
            return
        # print(f"Setting size to {size}")
        ''' size: [H, W, D] or [H, W] '''
        mode = 'bilinear' if self.n_dims == 2 else 'trilinear'
        # get new displacement field
        warp = F.interpolate(self.warp.detach().permute(*self.permute_vtoimg), size=size, mode=mode, align_corners=True, 
                    ).permute(*self.permute_imgtov)
        self.register_parameter('warp', nn.Parameter(warp))
        # set new inverse displacement field
        # if len(self.inv.shape) > 1:
        #     self.inv = F.interpolate(self.inv.permute(*self.permute_vtoimg), size=size, mode=mode, align_corners=True).permute(*self.permute_imgtov)
        self.attach_grad_hook()
        self.optimizer.set_data_and_size(self.warp, size)
        # interpolate inverse warp if it exists
        self.initialize_grid()


if __name__ == '__main__':
    img1 = Image.load_file('/data/BRATS2021/training/BraTS2021_00598/BraTS2021_00598_t1.nii.gz')
    img2 = Image.load_file('/data/BRATS2021/training/BraTS2021_00597/BraTS2021_00597_t1.nii.gz')
    fixed = BatchedImages([img1, ])
    moving = BatchedImages([img2,])
    deformation = CompositiveWarp(fixed, moving )
    for i in range(100):
        deformation.set_zero_grad() 
        w = deformation.get_warp()
        loss = ((w-1/155)**2).mean()
        if i%10 == 0:
            print(loss)
        loss.backward()
        deformation.step()
    # w = deformation.get_inverse_warp(debug=True)
