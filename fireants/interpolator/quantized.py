"""Compressed displacement kernels with floating coordinates and surrogate gradients."""
from functools import lru_cache
import math
import os
import tempfile
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable


def validate_amax(amax):
    amax = float(amax)
    if not math.isfinite(amax) or amax <= 0:
        raise ValueError("displacement_amax must be finite and positive")
    return amax


@lru_cache(maxsize=1)
def _ops():
    try:
        import fireants_quantized_ops
        return fireants_quantized_ops
    except ImportError:
        from torch.utils.cpp_extension import load
        source = Path(__file__).resolve().parents[2] / "fused_ops" / "src"
        if not (source / "QuantizedDisplacement.cpp").is_file():
            raise RuntimeError("Build fused_ops/setup_quantized.py or use a source checkout for INT8 kernels")
        os.environ.setdefault("MAX_JOBS", "2")
        os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(
            Path(tempfile.gettempdir()) / f"fireants-extensions-{os.getuid()}"))
        return load(
            name="fireants_quantized_ops",
            sources=[str(source / name) for name in (
                "QuantizedDisplacement.cpp", "QuantizedSampler.cu", "QuantizedField.cu")],
            extra_cflags=["-O2"],
            extra_cuda_cflags=["-O2"],
            verbose=os.environ.get("FIREANTS_INT8_BUILD_VERBOSE", "0") == "1",
        )


def _optional_matrix(value, image):
    if value is None:
        return torch.empty(0, device=image.device, dtype=torch.float32)
    return value.to(dtype=torch.float32).contiguous()


def _reference_sample(image, displacement, affine, grid_affine, padding, mode, align):
    """CPU/reference fallback preserves FP32 geometry even for BF16 images."""
    from torch.nn import functional as F
    dims = displacement.shape[-1]
    batch = max(image.shape[0], displacement.shape[0],
                affine.shape[0] if affine.numel() else 1,
                grid_affine.shape[0] if grid_affine.numel() else 1)
    identity = torch.eye(dims, dims + 1, device=image.device).unsqueeze(0)
    transform = affine if affine.numel() else identity
    grid = F.affine_grid(transform.expand(batch, -1, -1),
                         [batch, image.shape[1], *displacement.shape[1:-1]], align_corners=align)
    displacement = displacement.float().expand(batch, *displacement.shape[1:])
    if grid_affine.numel():
        displacement = torch.einsum("bij,b...j->b...i", grid_affine.expand(batch, -1, -1), displacement)
    return F.grid_sample(image.float().expand(batch, *image.shape[1:]), grid + displacement,
                         mode=mode, padding_mode=padding, align_corners=align).to(image.dtype)


class _Sample(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, field, affine, grid_affine, trigger, owner, amax, padding, mode, align):
        ctx.save_for_backward(image, field, affine, grid_affine)
        ctx.owner, ctx.amax = owner, amax
        ctx.generation = owner._generation if owner is not None else None
        ctx.padding, ctx.mode, ctx.align = padding, mode, align
        return _ops().sample_forward(image, field, amax, affine, grid_affine, padding, mode, align)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        image, field, affine, grid_affine = ctx.saved_tensors
        if ctx.owner is not None and ctx.owner._generation != ctx.generation:
            raise RuntimeError("displacement field was resized after forward")
        gi, gu, ga = _ops().sample_backward(
            grad_output.contiguous(), image, field, ctx.amax, affine, grid_affine,
            ctx.padding, ctx.mode, ctx.align, ctx.needs_input_grad[0], ctx.needs_input_grad[2],
            ctx.owner.gradient_dtype == torch.bfloat16 if ctx.owner is not None else field.dtype == torch.bfloat16)
        if ctx.owner is not None:
            ctx.owner.accumulate_grad(gu)
        return (gi.to(image.dtype) if ctx.needs_input_grad[0] else None,
                gu.to(field.dtype) if ctx.owner is None and ctx.needs_input_grad[1] else None,
                ga if ctx.needs_input_grad[2] else None, None,
                grad_output.new_zeros((), dtype=torch.float32) if ctx.needs_input_grad[4] else None,
                None, None, None, None, None)


def sample(image, field, affine=None, grid_affine=None, mode="bilinear",
           padding_mode="zeros", align_corners=True, is_displacement=True, **kwargs):
    """Sample with a floating tensor or a QuantizedDisplacement owner.

    INT8 backward returns dL/du for decoded normalized displacement (a
    straight-through surrogate), rather than differentiating integer rounding.
    """
    if not is_displacement:
        raise ValueError("compressed sampler accepts displacements, not absolute grids")
    if mode not in ("bilinear", "nearest") or padding_mode not in ("zeros", "border", "reflection"):
        raise ValueError("unsupported compressed sampler interpolation or padding mode")
    if any(value is not None for value in kwargs.values()):
        raise ValueError("compressed sampler does not support custom output shapes/bounds or output buffers")
    image = image.contiguous()
    owner = field if hasattr(field, "values") and not isinstance(field, torch.Tensor) else None
    values = owner.values if owner is not None else field.contiguous()
    if owner is None and not values.is_floating_point():
        raise ValueError("integer displacement tensors require a QuantizedDisplacement owner with amax")
    if grid_affine is not None and grid_affine.requires_grad:
        raise ValueError("grid_affine gradients are not implemented")
    affine = _optional_matrix(affine, image)
    grid_affine = _optional_matrix(grid_affine, image)
    amax = owner.amax if owner is not None else 1.0
    if not image.is_cuda:
        displacement = owner.decode() if owner is not None else values
        return _reference_sample(image, displacement, affine, grid_affine, padding_mode, mode, align_corners)
    trigger = owner._grad_trigger if owner is not None else image.new_zeros((), dtype=torch.float32)
    return _Sample.apply(image, values, affine, grid_affine, trigger, owner, amax,
                         {"zeros": 0, "border": 1, "reflection": 2}[padding_mode],
                         {"bilinear": 0, "nearest": 1}[mode], align_corners)


class _Compose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, trigger, values, update, owner, align):
        ctx.save_for_backward(values, update)
        ctx.owner, ctx.align = owner, align
        ctx.amax = owner.amax if owner is not None else 1.0
        ctx.generation = owner._generation if owner is not None else None
        return _ops().compose_forward(values, update, ctx.amax, align)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        values, update = ctx.saved_tensors
        if ctx.owner is not None and ctx.owner._generation != ctx.generation:
            raise RuntimeError("displacement field was resized after forward")
        gu, gv = _ops().compose_backward(gradient.float().contiguous(), values, update, ctx.amax, ctx.align)
        if ctx.owner is not None:
            ctx.owner.accumulate_grad(gu)
        return (gradient.new_zeros((), dtype=torch.float32) if ctx.needs_input_grad[0] else None,
                gu.to(values.dtype) if ctx.owner is None and ctx.needs_input_grad[1] else None,
                gv.to(update.dtype), None, None)


def compose(owner, update, align_corners=True):
    update = update.contiguous()
    if update.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("composition update must be FP32 or BF16")
    quantized = not isinstance(owner, torch.Tensor)
    values = owner.values if quantized else owner.contiguous()
    if values.is_cuda:
        trigger = owner._grad_trigger if quantized else update.new_zeros((), dtype=torch.float32)
        return _Compose.apply(trigger, values, update, owner if quantized else None, align_corners)
    from torch.nn import functional as F
    dims = update.shape[-1]
    field = (owner.decode() if quantized else values).float().movedim(-1, 1)
    identity = torch.eye(dims, dims + 1, device=update.device)[None].expand(update.shape[0], -1, -1)
    grid = F.affine_grid(identity, [update.shape[0], dims, *update.shape[1:-1]], align_corners=align_corners)
    return (update.float() + F.grid_sample(field, grid + update.float(), align_corners=align_corners).movedim(1, -1)).to(update.dtype)
