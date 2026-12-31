"""Compact Adam moments retain FP32 update arithmetic and their storage policy."""
import pytest
import torch

from fireants.registration.optimizers.adam import WarpAdam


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
