"""Independent moment storage and update precision, including BF16 tensor updates."""
import pytest
import torch

from fireants.registration.optimizers.adam import WarpAdam
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten


class NoFullFP32Tensors(TorchDispatchMode):
    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        result = function(*args, **(kwargs or {}))
        for value in tree_flatten(result)[0]:
            if isinstance(value, torch.Tensor):
                assert not (value.dtype == torch.float32 and value.numel() > 1), function
        return result


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bf16_adam_moments_match_rounded_state_reference(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    generator = torch.Generator().manual_seed(82)
    initial = torch.randn(1, 5, 7, 2, generator=generator, device="cpu").to(device) * .01
    warp = torch.nn.Parameter(initial.clone())
    optimizer = WarpAdam(warp, lr=.05, beta1=.1, beta2=.99, freeform=True,
                         dtype=torch.float32, state_dtype=torch.bfloat16)
    expected = initial.clone()
    m = torch.zeros_like(initial, dtype=torch.bfloat16)
    v = torch.zeros_like(initial, dtype=torch.bfloat16)
    for step in range(1, 5):
        grad = torch.randn(initial.shape, generator=generator).to(device)
        m32 = m.float().mul_(.1).add_(grad, alpha=.9)
        v32 = v.float().mul_(.99).addcmul_(grad, grad, value=.01)
        expected.add_(-.05 * (m32 / (1-.1**step)) /
                      ((v32 / (1-.99**step)).sqrt() + optimizer.eps))
        m, v = m32.bfloat16(), v32.bfloat16()
        warp.grad = grad.clone()
        optimizer.step()
        assert optimizer.exp_avg.dtype == optimizer.exp_avg_sq.dtype == torch.bfloat16
        torch.testing.assert_close(optimizer.exp_avg, m, atol=0, rtol=0)
        torch.testing.assert_close(optimizer.exp_avg_sq, v, atol=0, rtol=0)
        torch.testing.assert_close(warp, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("reset", [False, True])
def test_bf16_moment_storage_survives_resize(reset):
    warp = torch.nn.Parameter(torch.zeros(1, 5, 7, 2))
    optimizer = WarpAdam(warp, lr=.05, state_dtype=torch.bfloat16, reset=reset)
    resized = torch.nn.Parameter(torch.zeros(1, 9, 11, 2))
    optimizer.set_data_and_size(resized, (9, 11))
    assert optimizer.exp_avg.dtype == optimizer.exp_avg_sq.dtype == torch.bfloat16
    assert optimizer.exp_avg.shape == resized.shape


def test_adam_state_dtype_validation():
    with pytest.raises(ValueError, match="state_dtype"):
        WarpAdam(torch.nn.Parameter(torch.zeros(1, 5, 7, 2)), lr=.1, state_dtype=torch.int8)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bf16_updates_have_no_fp32_gradient_or_moment_buffers(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    warp = torch.nn.Parameter(torch.zeros(1, 5, 7, 2, device=device, dtype=torch.bfloat16))
    optimizer = WarpAdam(warp, lr=.05, beta1=.1, beta2=.99, freeform=True,
                         dtype=torch.float32, update_dtype=torch.bfloat16)
    assert optimizer.exp_avg.dtype == optimizer.exp_avg_sq.dtype == torch.bfloat16
    expected = warp.detach().clone()
    m, v = torch.zeros_like(warp), torch.zeros_like(warp)
    for step in range(1, 5):
        gradient = torch.full_like(warp, .125 * step)
        m.mul_(.1).add_(gradient, alpha=.9)
        v.mul_(.99).addcmul_(gradient, gradient, value=.01)
        direction = m / (1-.1**step) / (v / (1-.99**step)).sqrt().add_(optimizer.eps)
        expected.add_(direction.mul(-.05))
        warp.grad = gradient
        with NoFullFP32Tensors():
            optimizer.step()
        torch.testing.assert_close(warp, expected, atol=0, rtol=0)
        torch.testing.assert_close(optimizer.exp_avg, m, atol=0, rtol=0)
        torch.testing.assert_close(optimizer.exp_avg_sq, v, atol=0, rtol=0)


@pytest.mark.parametrize("field_dtype", [torch.bfloat16, torch.int8])
@pytest.mark.parametrize("optimizer_name", ["SGD", "Adam"])
def test_compositive_bf16_update_step_keeps_buffers_bf16(field_dtype, optimizer_name):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import numpy as np
    import SimpleITK as sitk
    from fireants.io.image import Image, BatchedImages
    from fireants.registration.deformation.compositive import CompositiveWarp
    image = BatchedImages(Image(sitk.GetImageFromArray(np.zeros((32, 36), np.float32)),
                                device="cuda", dtype=torch.bfloat16))
    deformation = CompositiveWarp(
        image, image, optimizer=optimizer_name, optimizer_lr=.25,
        dtype=torch.float32, displacement_dtype=field_dtype,
        displacement_grad_dtype=torch.bfloat16,
        optimizer_params={"update_dtype": torch.bfloat16, "compose_n": 1, "scaledown": True},
        smoothing_grad_sigma=.5, smoothing_warp_sigma=.5,
    )
    gradient = torch.full(deformation.warp.shape, .125, device="cuda", dtype=torch.bfloat16)
    deformation.warp.grad = gradient
    with NoFullFP32Tensors():
        deformation.step()
    assert deformation.warp.grad.dtype == torch.bfloat16
    assert deformation.optimizer.grid is None
    if optimizer_name == "Adam":
        assert deformation.optimizer.exp_avg.dtype == torch.bfloat16
        assert deformation.optimizer.exp_avg_sq.dtype == torch.bfloat16


@pytest.mark.parametrize("optimizer_name", ["SGD", "Adam"])
def test_bf16_update_accepts_optional_geometric_jacobian(monkeypatch, optimizer_name):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from fireants.interpolator import fireants_interpolator
    from fireants.registration.optimizers.sgd import WarpSGD
    monkeypatch.setattr(fireants_interpolator, "_use_ffo", False)
    warp = torch.nn.Parameter(torch.zeros(1, 12, 14, 2, device="cuda", dtype=torch.bfloat16))
    cls = WarpAdam if optimizer_name == "Adam" else WarpSGD
    optimizer = cls(warp, lr=.1, update_dtype=torch.bfloat16, compose_n=1,
                    multiply_jacobian=True)
    warp.grad = torch.full_like(warp, .125)
    optimizer.step()
    assert warp.dtype == warp.grad.dtype == torch.bfloat16
    assert torch.isfinite(warp).all()
