"""Memory presets reproduce explicit precision settings through real updates."""
import numpy as np
import pytest
import SimpleITK as sitk
import torch

from fireants.io.image import BatchedImages, Image
from fireants.registration.deformation.compositive import CompositiveWarp
from fireants.registration.greedy import GreedyRegistration
from fireants.registration.syn import SyNRegistration


@pytest.fixture
def images():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    y, x = np.mgrid[-1:1:32j, -1:1:36j]
    data = (np.exp(-3 * (x * x + y * y)) + .1 * np.sin(9 * x + 3 * y)).astype(np.float32)
    return BatchedImages(Image(sitk.GetImageFromArray(data), device="cuda", dtype=torch.bfloat16))


@pytest.mark.parametrize("level", [0, 1])
@pytest.mark.parametrize("field_dtype", [torch.int8, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("optimizer_name", ["SGD", "Adam"])
def test_memory_preset_matches_explicit_forward_backward_update(images, level, field_dtype, optimizer_name):
    update_dtype = torch.float32 if level == 0 else torch.bfloat16
    gradient_dtype = torch.bfloat16 if field_dtype == torch.int8 else field_dtype
    options = {"compose_n": 1, "scaledown": True}
    if optimizer_name == "SGD":
        options["momentum"] = .5
    kwargs = dict(
        optimizer=optimizer_name, optimizer_lr=.2, dtype=torch.float32,
        displacement_dtype=field_dtype, displacement_amax=.25,
        displacement_seed=41, smoothing_grad_sigma=.5, smoothing_warp_sigma=.5,
    )
    preset = CompositiveWarp(images, images, save_memory_level=level,
                             optimizer_params=options, **kwargs)
    explicit_options = {**options, "update_dtype": update_dtype}
    if optimizer_name == "Adam":
        explicit_options["state_dtype"] = torch.bfloat16
    # Opposite preset makes these explicit overrides observable.
    explicit = CompositiveWarp(
        images, images, save_memory_level=1 - level,
        optimizer_params=explicit_options, displacement_grad_dtype=gradient_dtype, **kwargs,
    )
    assert options == ({"compose_n": 1, "scaledown": True, "momentum": .5}
                       if optimizer_name == "SGD" else {"compose_n": 1, "scaledown": True})
    target = torch.roll(images().float(), shifts=(2, -1), dims=(-2, -1))
    for _ in range(3):
        gradients = []
        outputs = []
        for model in (preset, explicit):
            model.set_zero_grad()
            prediction = model.sample_image(images())
            outputs.append(prediction.detach())
            (prediction.float() - target).square().mean().backward()
            assert model.warp.grad.dtype == gradient_dtype
            gradients.append(model.warp.grad.detach().clone())
            model.step()
            assert model.optimizer.update_dtype == update_dtype
            if optimizer_name == "Adam":
                assert model.optimizer.exp_avg.dtype == torch.bfloat16
                assert model.optimizer.exp_avg_sq.dtype == torch.bfloat16
            else:
                assert model.optimizer.velocity.dtype == update_dtype
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
        torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
        torch.testing.assert_close(preset.get_warp(), explicit.get_warp(), rtol=0, atol=0)
    assert torch.isfinite(preset.get_warp()).all()
    assert preset.get_warp().abs().max() > 0


@pytest.mark.parametrize("level", [0, 1])
def test_greedy_forwards_memory_preset(images, level):
    registration = GreedyRegistration(
        [1], [2], images, images, loss_type="mse", displacement_dtype=torch.int8,
        save_memory_level=level, progress_bar=False,
    )
    assert registration.warp.optimizer.update_dtype == (torch.float32 if level == 0 else torch.bfloat16)
    assert registration.warp.optimizer.exp_avg.dtype == torch.bfloat16
    assert registration.warp.warp.gradient_dtype == torch.bfloat16
    assert registration.warp.warp.amax == .25


@pytest.mark.parametrize("level", [0, 1])
def test_syn_forwards_memory_preset_to_both_fields(images, level):
    registration = SyNRegistration(
        [1], [2], images, images, loss_type="mse", displacement_dtype=torch.int8,
        save_memory_level=level, progress_bar=False,
    )
    for model in (registration.fwd_warp, registration.rev_warp):
        assert model.optimizer.update_dtype == (torch.float32 if level == 0 else torch.bfloat16)
        assert model.optimizer.exp_avg.dtype == torch.bfloat16
        assert model.warp.gradient_dtype == torch.bfloat16
        assert model.warp.amax == .25


def test_default_level_zero_and_explicit_storage_overrides(images):
    default = CompositiveWarp(images, images, displacement_dtype=torch.int8)
    assert default.optimizer.update_dtype == torch.float32
    assert default.optimizer.exp_avg.dtype == default.optimizer.exp_avg_sq.dtype == torch.bfloat16
    assert default.warp.gradient_dtype == torch.bfloat16
    assert default.warp.amax == .25
    override = CompositiveWarp(
        images, images, displacement_dtype=torch.int8, save_memory_level=1,
        displacement_grad_dtype=torch.float32,
        optimizer_params={"update_dtype": torch.float32, "state_dtype": torch.float32},
    )
    assert override.optimizer.update_dtype == torch.float32
    assert override.optimizer.exp_avg.dtype == override.optimizer.exp_avg_sq.dtype == torch.float32
    assert override.warp.gradient_dtype == torch.float32


@pytest.mark.parametrize("level", [-1, 2, True, False, 0.0, 1.0, "1", None])
@pytest.mark.parametrize("entry_point", [CompositiveWarp, GreedyRegistration])
def test_memory_level_validation(images, level, entry_point):
    positional = (images, images) if entry_point is CompositiveWarp else ([1], [2], images, images)
    with pytest.raises(ValueError, match="save_memory_level"):
        entry_point(*positional, save_memory_level=level)


def test_level_zero_preserves_other_deformation_and_optimizer_support(images):
    CompositiveWarp(images, images, optimizer="levenberg", save_memory_level=0)
    GreedyRegistration([1], [2], images, images, deformation_type="geodesic",
                       save_memory_level=0, progress_bar=False)
    with pytest.raises(ValueError, match="save_memory_level"):
        CompositiveWarp(images, images, optimizer="levenberg", save_memory_level=1)
    with pytest.raises(ValueError, match="save_memory_level"):
        GreedyRegistration([1], [2], images, images, deformation_type="geodesic",
                           save_memory_level=1, progress_bar=False)
