"""Focused INT8 field ownership, autograd, and optimizer integration tests."""

import io

import pytest
import SimpleITK as sitk
import torch
from torch import nn
from torch.nn import functional as F

from fireants.io.image import Image, BatchedImages
from fireants.interpolator.quantized import sample, compose
from fireants.registration.deformation.quantized import QuantizedDisplacement
from fireants.registration.greedy import GreedyRegistration


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("amax", [0.0, -0.25, float("inf"), float("nan")])
def test_amax_validation(amax):
    with pytest.raises(ValueError):
        QuantizedDisplacement((1, 9, 11, 2), device="cuda", amax=amax)


def test_default_amax_is_quarter_and_storage_is_int8():
    field = QuantizedDisplacement((1, 9, 11, 2), device="cuda", rounding="nearest")
    assert field.amax == 0.25
    field.encode_(torch.ones(field.shape, device="cuda"))
    assert field.values.dtype == torch.int8
    torch.testing.assert_close(field.decode(), torch.full(field.shape, 0.25, device="cuda"))


@pytest.mark.parametrize("amax", [0.25, 0.5])
def test_decode_autograd_accumulates_float_displacement_gradient(amax):
    field = QuantizedDisplacement(
        (1, 9, 11, 2), device="cuda", amax=amax, rounding="nearest",
    )
    initial = torch.linspace(-amax, amax, field.values.numel(), device="cuda")
    field.encode_(initial.reshape(field.shape))
    decoded = field.decode()
    weight = torch.randn_like(decoded)
    (decoded * weight).sum().backward()
    assert field.grad.dtype == torch.float32
    torch.testing.assert_close(field.grad, weight)
    (field.decode() * weight).sum().backward()
    torch.testing.assert_close(field.grad, 2 * weight)
    field.zero_grad()
    assert field.grad is None or torch.count_nonzero(field.grad) == 0


def test_state_dict_preserves_quantization_scale_and_field():
    source = QuantizedDisplacement(
        (1, 9, 11, 2), device="cuda", amax=0.25, rounding="nearest", seed=123,
    )
    source.encode_(torch.randn(source.shape, device="cuda") * 0.07)
    buffer = io.BytesIO()
    torch.save(source.state_dict(), buffer)
    buffer.seek(0)
    restored = QuantizedDisplacement(
        source.shape, device="cuda", amax=0.5, rounding="nearest", seed=123,
    )
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    assert restored.amax == source.amax == 0.25
    torch.testing.assert_close(restored.values, source.values)
    torch.testing.assert_close(restored.decode(), source.decode())
    # A floating scalar autograd trigger is fine; a full float master is not.
    assert sum(parameter.numel() for parameter in source.parameters()) <= 1
    assert source.values.dtype == torch.int8


def test_checkpoint_reproduces_next_stochastic_update():
    source = QuantizedDisplacement((1, 9, 11, 2), device="cuda", amax=0.25, seed=123)
    initial = torch.full(source.shape, 0.031, device="cuda")
    source.encode_(initial)
    buffer = io.BytesIO()
    torch.save(source.state_dict(), buffer)
    buffer.seek(0)
    restored = QuantizedDisplacement(source.shape, device="cuda", amax=0.5, seed=999)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    source.encode_(initial + 0.0001)
    restored.encode_(initial + 0.0001)
    torch.testing.assert_close(source.values, restored.values)


def test_stochastic_rounding_preserves_sub_bin_updates_and_is_reproducible():
    shape = (1, 128, 128, 2)
    first = QuantizedDisplacement(shape, device="cuda", amax=0.25, seed=2026)
    second = QuantizedDisplacement(shape, device="cuda", amax=0.25, seed=2026)
    increment = torch.full(shape, (0.25 / 127) / 16, device="cuda")
    for _ in range(32):
        with torch.no_grad():
            first.encode_(first.decode() + increment)
            second.encode_(second.decode() + increment)
    torch.testing.assert_close(first.values, second.values)
    # Compare a spatial mean: individual stochastic trajectories are noisy.
    expected = 32 * increment.flatten()[0].item()
    assert first.decode().mean().item() == pytest.approx(expected, rel=0.06)


def test_resize_preserves_constant_normalized_displacement():
    field = QuantizedDisplacement(
        (1, 9, 11, 2), device="cuda", amax=0.25, rounding="nearest",
    )
    field.encode_(torch.full(field.shape, 0.125, device="cuda"))
    before = field.decode()[0, 0, 0].detach().clone()
    field.resize_((13, 17))
    assert tuple(field.shape) == (1, 13, 17, 2)
    torch.testing.assert_close(field.decode(), before.expand(field.shape))


@pytest.mark.parametrize("spatial", [(9, 11), (5, 7, 9)])
@pytest.mark.parametrize("image_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("gradient_dtype", [torch.float32, torch.bfloat16])
def test_sampler_owner_backward_matches_decoded_float_reference(spatial, image_dtype, gradient_dtype):
    dimensions = len(spatial)
    torch.manual_seed(56)
    field = QuantizedDisplacement(
        (1, *spatial, dimensions), device="cuda", amax=0.25, rounding="nearest", gradient_dtype=gradient_dtype,
    )
    field.encode_(torch.randn(field.shape, device="cuda") * 0.09)
    image = torch.randn((1, 2, *spatial), device="cuda", dtype=image_dtype, requires_grad=True)
    affine = torch.eye(dimensions, dimensions + 1, device="cuda")[None]
    affine[..., -1] = 0.017
    affine.requires_grad_()
    actual = sample(image, field, affine=affine, padding_mode="border")
    reference_u = field.decode().detach().requires_grad_()
    reference_image = image.detach().clone().requires_grad_()
    reference_affine = affine.detach().clone().requires_grad_()
    reference_grid = F.affine_grid(reference_affine, image.shape, align_corners=True)
    reference = F.grid_sample(
        reference_image.float(), reference_grid + reference_u,
        padding_mode="border", align_corners=True,
    ).to(image_dtype)
    weight = torch.randn_like(actual)
    (actual * weight).sum().backward()
    (reference * weight).sum().backward()
    tolerance = 2e-5 if image_dtype == torch.float32 else 0.016
    torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(image.grad, reference_image.grad, atol=tolerance, rtol=tolerance)
    assert field.grad.dtype == gradient_dtype
    gradient_tolerance = 3e-4 if gradient_dtype == torch.float32 else 0.016
    torch.testing.assert_close(field.grad, reference_u.grad.to(gradient_dtype),
                               atol=gradient_tolerance, rtol=gradient_tolerance)
    torch.testing.assert_close(affine.grad, reference_affine.grad, atol=7e-4, rtol=3e-4)


@pytest.mark.parametrize("spatial", [(9, 11), (5, 7, 9)])
def test_composition_owner_backward_matches_decoded_float_reference(spatial):
    torch.manual_seed(79)
    dimensions = len(spatial)
    field = QuantizedDisplacement(
        (1, *spatial, dimensions), device="cuda", amax=0.25, rounding="nearest",
    )
    field.encode_(torch.randn(field.shape, device="cuda") * 0.07)
    update = (torch.randn(field.shape, device="cuda") * 0.017).requires_grad_()
    actual = compose(field, update)
    reference_u = field.decode().detach().requires_grad_()
    reference_update = update.detach().clone().requires_grad_()
    identity = F.affine_grid(
        torch.eye(dimensions, dimensions + 1, device="cuda")[None],
        (1, dimensions, *spatial), align_corners=True,
    )
    reference = reference_update + F.grid_sample(
        reference_u.movedim(-1, 1), identity + reference_update, align_corners=True,
    ).movedim(1, -1)
    weight = torch.randn_like(actual)
    (actual * weight).sum().backward()
    (reference * weight).sum().backward()
    torch.testing.assert_close(actual, reference, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(field.grad, reference_u.grad, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(update.grad, reference_update.grad, atol=3e-5, rtol=3e-5)


class FloatMSE(nn.Module):
    def forward(self, prediction, target):
        return (prediction.float() - target.float()).square().mean()

    def get_image_padding(self):
        return 0


@pytest.mark.parametrize("optimizer", ["SGD", "Adam"])
@pytest.mark.parametrize("image_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("field_dtype,gradient_dtype", [
    (torch.int8, torch.float32), (torch.int8, torch.bfloat16), (torch.bfloat16, None)])
def test_greedy_independent_dtypes_and_optimizer_progress(optimizer, image_dtype, field_dtype, gradient_dtype):
    # Two smooth structures and a known subpixel normalized translation.
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, 36, device="cuda"),
        torch.linspace(-1, 1, 40, device="cuda"), indexing="ij",
    )
    moving = (
        torch.exp(-((x + 0.25).square() + y.square()) / 0.13)
        + 0.7 * torch.exp(-((x - 0.3).square() + (y + 0.2).square()) / 0.06)
    )[None, None]
    identity = F.affine_grid(
        torch.eye(2, 3, device="cuda")[None], moving.shape, align_corners=True,
    )
    target = F.grid_sample(
        moving, identity + torch.tensor([0.06, -0.04], device="cuda"),
        align_corners=True,
    )
    fixed_images = BatchedImages([
        Image(sitk.GetImageFromArray(target[0, 0].cpu().numpy()),
              device="cuda", dtype=image_dtype),
    ])
    moving_images = BatchedImages([
        Image(sitk.GetImageFromArray(moving[0, 0].cpu().numpy()),
              device="cuda", dtype=image_dtype),
    ])
    optimizer_params = {"scaledown": True, "compose_n": 1}
    if optimizer == "SGD":
        optimizer_params["momentum"] = 0.5
    registration = GreedyRegistration(
        [1], [20], fixed_images, moving_images,
        custom_loss=FloatMSE(), loss_type="custom", optimizer=optimizer,
        optimizer_lr=0.5, optimizer_params=optimizer_params,
        dtype=torch.float32, displacement_dtype=field_dtype,
        displacement_amax=0.25, displacement_seed=123,
        displacement_grad_dtype=gradient_dtype,
        smooth_grad_sigma=0.5, smooth_warp_sigma=0.5,
        blur=False, progress_bar=False, max_tolerance_iters=21,
    )
    initial_mse = (moving - target).square().mean()
    registration.optimize()
    displacement = registration.warp.get_warp().float().detach()
    assert tuple(displacement.shape) == (1, 36, 40, 2)
    state = registration.warp.optimizer
    assert state.affine_init.dtype == torch.float32
    if optimizer == "Adam":
        assert state.exp_avg.dtype == torch.bfloat16
        assert state.exp_avg_sq.dtype == torch.bfloat16
    else:
        assert state.velocity.dtype == torch.float32
    result = F.grid_sample(moving, identity + displacement, align_corners=True)
    assert torch.isfinite(displacement).all()
    assert (result - target).square().mean() < initial_mse * 0.95
    assert fixed_images().dtype == image_dtype
    if field_dtype == torch.int8:
        assert displacement.abs().max() <= 0.25
        assert registration.warp.warp.grad.dtype == gradient_dtype
    else:
        assert registration.warp.get_warp().dtype == torch.bfloat16
