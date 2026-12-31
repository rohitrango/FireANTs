"""Symmetric compositive registration with independent image/field dtypes."""

import pytest
import SimpleITK as sitk
import torch
from torch import nn
from torch.nn import functional as F

from fireants.io.image import Image, BatchedImages
from fireants.registration.syn import SyNRegistration


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class FloatMSE(nn.Module):
    def forward(self, prediction, target):
        return (prediction.float() - target.float()).square().mean()

    def get_image_padding(self):
        return 0


def image_pair(dimensions, image_dtype):
    shape = (36, 40) if dimensions == 2 else (32, 32, 32)
    axes = [torch.linspace(-1, 1, length, device="cuda") for length in shape]
    coords = list(reversed(torch.meshgrid(*axes, indexing="ij")))
    first = sum((coordinate + 0.2 * (axis == 0)).square()
                for axis, coordinate in enumerate(coords))
    second = sum((coordinate - 0.3 * (axis == 1)).square()
                 for axis, coordinate in enumerate(coords))
    moving = (torch.exp(-first / 0.13) + 0.5 * torch.exp(-second / 0.06))[None, None]
    grid = F.affine_grid(
        torch.eye(dimensions, dimensions + 1, device="cuda")[None],
        moving.shape, align_corners=True,
    )
    shift = torch.tensor([0.06, -0.04, 0.025][:dimensions], device="cuda")
    fixed = F.grid_sample(moving, grid + shift, align_corners=True)
    batches = []
    for tensor in (fixed, moving):
        batches.append(BatchedImages([
            Image(sitk.GetImageFromArray(tensor[0, 0].cpu().numpy()),
                  device="cuda", dtype=image_dtype),
        ]))
    return batches


@pytest.mark.parametrize("dimensions", [2, 3])
@pytest.mark.parametrize("optimizer", ["SGD", "Adam"])
@pytest.mark.parametrize("image_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("field_dtype,gradient_dtype", [
    (torch.int8, torch.float32), (torch.int8, torch.bfloat16), (torch.bfloat16, None)])
def test_syn_independent_dtypes_smoke(dimensions, optimizer, image_dtype, field_dtype, gradient_dtype):
    fixed, moving = image_pair(dimensions, image_dtype)
    iterations = 20 if dimensions == 2 else 2
    registration = SyNRegistration(
        [1], [iterations], fixed, moving,
        dtype=torch.float32, displacement_dtype=field_dtype, displacement_amax=0.25,
        displacement_rounding="stochastic", displacement_seed=17,
        displacement_grad_dtype=gradient_dtype,
        optimizer=optimizer, optimizer_lr=0.25,
        optimizer_params={"scaledown": True, "compose_n": 1},
        loss_type="custom", custom_loss=FloatMSE(),
        smooth_warp_sigma=0.5, smooth_grad_sigma=0.5,
        progress_bar=False, blur=False, max_tolerance_iters=iterations + 1,
    )
    initial_mse = (fixed().float() - moving().float()).square().mean()
    registration.optimize()
    assert fixed().dtype == moving().dtype == image_dtype
    assert registration.affine.dtype == torch.float32
    assert registration.smooth_warp_sigma == 0
    for deformation in (registration.fwd_warp, registration.rev_warp):
        field = deformation.get_warp()
        assert tuple(field.shape) == (1, *fixed.shape[2:], dimensions)
        assert torch.isfinite(field).all()
        assert torch.count_nonzero(field) > 0
        if field_dtype == torch.int8:
            assert deformation.quantized
            assert deformation.warp.values.dtype == torch.int8
            assert deformation.warp.amax == 0.25
            assert field.abs().max() <= 0.25
            assert deformation.warp.grad.dtype == gradient_dtype
        else:
            assert field.dtype == torch.bfloat16
        if optimizer == "Adam":
            assert deformation.optimizer.exp_avg.dtype == torch.bfloat16
            assert deformation.optimizer.exp_avg_sq.dtype == torch.bfloat16
    if dimensions == 2:
        with torch.no_grad():
            moved_midpoint = registration.fwd_warp.sample_image(moving())
            fixed_midpoint = registration.rev_warp.sample_image(fixed())
            final_mse = (moved_midpoint.float() - fixed_midpoint.float()).square().mean()
        assert final_mse < initial_mse * 0.95


@pytest.mark.parametrize("optimizer", ["SGD", "Adam"])
def test_syn_compressed_training_does_not_decode_fields(monkeypatch, optimizer):
    fixed, moving = image_pair(2, torch.float32)
    registration = SyNRegistration(
        [1], [2], fixed, moving, displacement_dtype=torch.int8,
        optimizer=optimizer, optimizer_params={"scaledown": True, "compose_n": 1},
        loss_type="custom", custom_loss=FloatMSE(),
        smooth_warp_sigma=0.5, smooth_grad_sigma=0.5,
        progress_bar=False, blur=False,
    )

    def reject_decode():
        raise AssertionError("sampling should read the compressed displacement directly")

    monkeypatch.setattr(registration.fwd_warp, "get_warp", reject_decode)
    monkeypatch.setattr(registration.rev_warp, "get_warp", reject_decode)
    registration.optimize()


def test_syn_explicit_field_dtype_requires_compositive_deformation():
    fixed, moving = image_pair(2, torch.float32)
    with pytest.raises(ValueError, match="requires compositive"):
        SyNRegistration(
            [1], [1], fixed, moving,
            deformation_type="geodesic", displacement_dtype=torch.int8,
        )
