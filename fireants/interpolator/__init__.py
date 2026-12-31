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
Dispatcher for fused operations
'''
import os
from typing import Dict, Any, Callable
from fireants.interpolator.grid_sample import torch_grid_sampler_2d, torch_grid_sampler_3d, torch_warp_composer_2d, torch_warp_composer_3d, torch_affine_warp_2d, torch_affine_warp_3d
import logging
import torch
logger = logging.getLogger(__name__)

# Try to import fused operations
try:
    import fireants_fused_ops as ffo
    FFO_AVAILABLE = True
    # safe to import fused grid sampler
    from fireants.interpolator.fused_grid_sample import fused_grid_sampler_3d, fused_warp_composer_3d, fused_affine_warp_3d
    from fireants.interpolator.fused_grid_sample import fused_grid_sampler_2d, fused_warp_composer_2d
    from fireants.interpolator.fused_grid_sample_genericlabel import (
        fused_grid_sampler_2d_generic_label,
        fused_grid_sampler_3d_generic_label,
    )
except ImportError:
    logger.warning("Fused operations not available, compile the fused ops to use them")
    FFO_AVAILABLE = False
    ffo = None
    fused_grid_sampler_2d = None
    fused_grid_sampler_3d = None
    fused_warp_composer_3d = None
    fused_affine_warp_3d = None
    fused_warp_composer_2d = None
    fused_grid_sampler_2d_generic_label = None
    fused_grid_sampler_3d_generic_label = None

# Get environment variable with default True
USE_FFO = os.getenv('USE_FFO', 'True').lower() == 'true'

class GridSampleDispatcher:
    """Dispatcher for grid sample operations that handles both fused and non-fused implementations."""
    
    def __init__(self):
        self._use_ffo = (USE_FFO and FFO_AVAILABLE)
        print(f"USE_FFO: {USE_FFO}")
        print(f"FFO_AVAILABLE: {FFO_AVAILABLE}")
        logger.info(f"Using FFO: {self._use_ffo}")
        print(f"Using FFO: {self._use_ffo}")
        self._registry: Dict[bool, Dict[str, Callable]] = {
            True: {},  # FFO backend
            False: {}  # PyTorch backend
        }
        self._setup_registry()
    
    def _setup_registry(self) -> None:
        """Set up the function registry with appropriate implementations."""
        # Set up FFO backend
        self._registry[True]['grid_sample_2d'] = fused_grid_sampler_2d
        self._registry[True]['grid_sample_3d'] = fused_grid_sampler_3d
        self._registry[True]['warp_composer_2d'] = fused_warp_composer_2d
        self._registry[True]['warp_composer_3d'] = fused_warp_composer_3d
        self._registry[True]['affine_warp_3d'] = fused_affine_warp_3d
        self._registry[True]['affine_warp_2d'] = torch_affine_warp_2d    # TODO: add fused affine warp 2d

        # Set up PyTorch backend
        self._registry[False]['grid_sample_2d'] = torch_grid_sampler_2d
        self._registry[False]['grid_sample_3d'] = torch_grid_sampler_3d
        self._registry[False]['warp_composer_2d'] = torch_warp_composer_2d
        self._registry[False]['warp_composer_3d'] = torch_warp_composer_3d
        self._registry[False]['affine_warp_3d'] = torch_affine_warp_3d
        self._registry[False]['affine_warp_2d'] = torch_affine_warp_2d
    
    @property
    def use_ffo(self) -> bool:
        """Get the current backend state."""
        return self._use_ffo
    
    @use_ffo.setter
    def use_ffo(self, value: bool) -> None:
        """Set the backend state. Raises ValueError if trying to use FFO when not available."""
        print(f"Setting use_ffo to {value}")
        if value and not FFO_AVAILABLE:
            raise ValueError("Cannot set use_ffo to True when fused operations are not available")
        self._use_ffo = value
    
    def _get_image_dim(self, *args, image_idx: int = 0, arg_name: str = "input", **kwargs) -> int:
        ''' return spatial dimensions of image '''
        image = kwargs.get(arg_name, None)
        if image is None:
            image = args[image_idx]
        if isinstance(image, torch.Tensor):
            return image.ndim - 2
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
    
    @staticmethod
    def augment_registry_backend(func: Callable):
        ''' For each function, we want to fallback to torch if the tensor is not on cuda '''
        def wrapper(self, *args, **kwargs):
            prev_ffo = self._use_ffo
            # get any tensor arg
            tensor_arg = [arg for arg in args if isinstance(arg, torch.Tensor)] + [arg for arg in kwargs.values() if isinstance(arg, torch.Tensor)]
            if len(tensor_arg) > 0 and any([x.device.type != 'cuda' for x in tensor_arg]):
                self._use_ffo = False
            ret = func(self, *args, **kwargs)
            self._use_ffo = prev_ffo
            return ret
        return wrapper
    
    @augment_registry_backend.__func__
    def __call__(self, *args, **kwargs) -> Any:
        """Dispatch to appropriate grid sample implementation."""
        image = kwargs.get('input', args[0] if args else None)
        field = kwargs.get('grid', args[2] if len(args) > 2 else None)
        affine = kwargs.get('affine', args[1] if len(args) > 1 else None)
        grid_affine = kwargs.get('grid_affine', args[3] if len(args) > 3 and image.ndim == 5 else None)
        mixed_geometry = isinstance(field, torch.Tensor) and any(
            isinstance(matrix, torch.Tensor) and matrix.dtype != field.dtype
            for matrix in (affine, grid_affine))
        # The standalone sampler also provides floating mixed precision when
        # the optional original fused extension is unavailable, or when affine
        # and field storage differ. Preserve compatible installed FFO paths.
        if (isinstance(image, torch.Tensor) and image.is_cuda
                and isinstance(field, torch.Tensor)
                and (not self._use_ffo or mixed_geometry)
                and image.dtype in (torch.float32, torch.bfloat16)
                and field.dtype in (torch.float32, torch.bfloat16)
                and (image.dtype == torch.bfloat16 or field.dtype == torch.bfloat16)
                and kwargs.get('mode', 'bilinear') in ('bilinear', 'nearest')
                and kwargs.get('is_displacement', True)):
            from fireants.interpolator.quantized import sample
            options = dict(kwargs)
            options.pop('input', None)
            options.pop('grid', None)
            if len(args) > 1:
                # Keep the legacy positional (input, affine, grid, ...) API.
                import inspect
                function = torch_grid_sampler_3d if image.ndim == 5 else torch_grid_sampler_2d
                options = dict(inspect.signature(function).bind_partial(*args, **kwargs).arguments)
                options.pop('input', None)
                options.pop('grid', None)
            return sample(image, field, **options)
        mode = kwargs.get("mode", "bilinear")
        if mode == "genericlabel":
            # Reroute to generic-label fused sampler (single tensor, return_probs=False)
            if not self._use_ffo or fused_grid_sampler_2d_generic_label is None:
                raise RuntimeError(
                    "genericlabel interpolation requires fused ops (FFO). "
                    "Either compile fused ops or use is_onehot=True for segmentation images."
                )
            dim = self._get_image_dim(*args, **kwargs)
            input_tensor = kwargs.get("input", args[0] if args else None)
            if dim == 2:
                return fused_grid_sampler_2d_generic_label(*args, **kwargs)
            return fused_grid_sampler_3d_generic_label(*args, **kwargs)
        # otherwise, dispatch to the appropriate grid sample implementation
        dim = self._get_image_dim(*args, **kwargs)
        return self._registry[self._use_ffo][f'grid_sample_{dim}d'](*args, **kwargs)
    
    @augment_registry_backend.__func__
    def warp_composer(self, *args, **kwargs) -> Any:
        ''' Dispatch to appropriate warp composer implementation '''
        dim = self._get_image_dim(*args, **kwargs)
        return self._registry[self._use_ffo][f'warp_composer_{dim}d'](*args, **kwargs)
    
    @augment_registry_backend.__func__
    def affine_warp(self, *args, **kwargs) -> Any:
        ''' Dispatch to appropriate affine warp implementation '''
        dim = self._get_image_dim(*args, image_idx=1, **kwargs, arg_name="grid")
        return self._registry[self._use_ffo][f'affine_warp_{dim}d'](*args, **kwargs)

    # individual functions are called by the user at their discretion, we do not need to check
    # for the backend

    def warp_composer_2d(self, *args, **kwargs) -> Any:
        """Dispatch to appropriate 2D warp composer implementation."""
        return self._registry[self._use_ffo]['warp_composer_2d'](*args, **kwargs)
    
    def warp_composer_3d(self, *args, **kwargs) -> Any:
        """Dispatch to appropriate 3D warp composer implementation."""
        return self._registry[self._use_ffo]['warp_composer_3d'](*args, **kwargs)
    
    def grid_sample_2d(self, *args, **kwargs) -> Any:
        """Dispatch to appropriate 2D grid sample implementation."""
        return self._registry[self._use_ffo]['grid_sample_2d'](*args, **kwargs)
    
    def grid_sample_3d(self, *args, **kwargs) -> Any:
        """Dispatch to appropriate 3D grid sample implementation."""
        return self._registry[self._use_ffo]['grid_sample_3d'](*args, **kwargs)
    
    def __str__(self) -> str:
        """String representation of the dispatcher."""
        return f"GridSampleDispatcher(use_ffo={self._use_ffo}, registry={self._registry})"
    
    def affine_warp_3d(self, *args, **kwargs) -> Any:
        """Dispatch to appropriate 3D affine warp implementation."""
        return self._registry[self._use_ffo]['affine_warp_3d'](*args, **kwargs)
    
    def affine_warp_2d(self, *args, **kwargs) -> Any:
        """Dispatch to appropriate 2D affine warp implementation."""
        return self._registry[self._use_ffo]['affine_warp_2d'](*args, **kwargs)


# Create a singleton instance
fireants_interpolator = GridSampleDispatcher()
