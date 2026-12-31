"""Focused CUDA composition/quantization tests against decoded floating fields."""
import pytest
import torch
import torch.nn.functional as F

from fireants.interpolator.quantized import _ops


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _compose_reference(u, update, align_corners):
    dim = u.shape[-1]
    affine = torch.eye(dim, dim + 1, device=u.device)[None].expand(u.shape[0], -1, -1)
    identity = F.affine_grid(affine, (u.shape[0], dim, *u.shape[1:-1]),
                             align_corners=align_corners)
    return update + F.grid_sample(
        u.movedim(-1, 1), identity + update,
        mode="bilinear", padding_mode="zeros", align_corners=align_corners,
    ).movedim(1, -1)


@pytest.mark.parametrize("shape", [(2, 9, 11, 2), (2, 5, 7, 9, 3)])
@pytest.mark.parametrize("align_corners", [False, True])
@pytest.mark.parametrize("amax", [0.25, 0.5])
def test_composition_forward_backward(shape, align_corners, amax):
    torch.manual_seed(21)
    q = torch.randint(-127, 128, shape, device="cuda", dtype=torch.int8)
    # Covers interior and out-of-domain samples; avoid integer-grid derivative kinks.
    update = (torch.randn(shape, device="cuda") * 0.27 + 0.0031).requires_grad_()
    u = (q.float() * (amax / 127)).requires_grad_()
    expected = _compose_reference(u, update, align_corners)
    grad_output = torch.randn_like(update)
    expected.backward(grad_output)
    actual = _ops().compose_forward(q, update.detach(), amax, align_corners)
    grad_u, grad_update = _ops().compose_backward(
        grad_output, q, update.detach(), amax, align_corners)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(grad_u, u.grad, atol=4e-6, rtol=3e-5)
    torch.testing.assert_close(grad_update, update.grad, atol=4e-6, rtol=3e-5)


@pytest.mark.parametrize("shape", [(1, 1, 7, 2), (1, 3, 1, 5, 3)])
@pytest.mark.parametrize("align_corners", [False, True])
def test_composition_singleton_axis(shape, align_corners):
    q = torch.randint(-127, 128, shape, device="cuda", dtype=torch.int8)
    u = (q.float() * (0.25 / 127)).requires_grad_()
    update = (torch.randn(shape, device="cuda") * 0.2).requires_grad_()
    expected = _compose_reference(u, update, align_corners)
    grad_output = torch.randn_like(update)
    expected.backward(grad_output)
    actual = _ops().compose_forward(q, update.detach(), 0.25, align_corners)
    gu, gv = _ops().compose_backward(grad_output, q, update.detach(), 0.25, align_corners)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=2e-5)
    torch.testing.assert_close(gu, u.grad, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(gv, update.grad, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("amax", [0.25, 0.5])
def test_quantize_endpoints_saturation_and_roundtrip(amax):
    scale = amax / 127
    values = torch.tensor([-2 * amax, -amax, -3 * scale, 0, 2 * scale, amax, 2 * amax,
                           0], device="cuda").reshape(1, 2, 2, 2)
    q = _ops().quantize(values, amax)
    torch.testing.assert_close(q.flatten(), torch.tensor(
        [-127, -127, -3, 0, 2, 127, 127, 0], device="cuda", dtype=torch.int8))
    decoded = _ops().dequantize(q, amax)
    torch.testing.assert_close(decoded, values.clamp(-amax, amax), atol=1e-7, rtol=1e-6)
    assert q.dtype == torch.int8


def test_quantize_nearest_even():
    # amax=127 makes exact half-bin values representable without scale error.
    field = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5],
                         device="cuda").reshape(1, 2, 2, 2)
    expected = torch.round(field).to(torch.int8)
    torch.testing.assert_close(_ops().quantize(field, 127), expected)


def test_stochastic_quantize_unbiased_and_reproducible():
    field = torch.full((1, 256, 256, 2), 0.23, device="cuda")
    # Unit scale: samples should be zero/one with mean .23.
    first = _ops().quantize(field, 127, True, 12345, 7)
    again = _ops().quantize(field, 127, True, 12345, 7)
    other = _ops().quantize(field, 127, True, 12345, 8)
    assert torch.equal(first, again)
    assert not torch.equal(first, other)
    assert abs(first.float().mean().item() - 0.23) < 0.004
    negative = _ops().quantize(-field, 127, True, 12345, 7)
    assert abs(negative.float().mean().item() + 0.23) < 0.004


def test_stochastic_rounding_retains_sub_bin_update_in_expectation():
    q = torch.zeros((1, 128, 128, 2), device="cuda", dtype=torch.int8)
    increment = 0.02 * (0.25 / 127)
    for step in range(50):
        field = _ops().dequantize(q, 0.25) + increment
        q = _ops().quantize(field, 0.25, True, 321, step)
    # Expected total update is exactly one bin; nearest rounding stays identically zero.
    assert abs(q.float().mean().item() - 1.0) < 0.03


@pytest.mark.parametrize("amax", [0, -1, float("inf"), float("nan")])
def test_invalid_amax(amax):
    field = torch.zeros((1, 2, 2, 2), device="cuda")
    with pytest.raises(RuntimeError, match="amax"):
        _ops().quantize(field, amax)


def test_composition_rejects_mismatched_inputs():
    q = torch.zeros((1, 3, 4, 2), device="cuda", dtype=torch.int8)
    with pytest.raises(RuntimeError, match="dtype"):
        _ops().compose_forward(q, torch.zeros_like(q), 0.25)
    with pytest.raises(RuntimeError, match="shapes"):
        _ops().compose_forward(q, torch.zeros((1, 3, 5, 2), device="cuda"), 0.25)


@pytest.mark.parametrize("shape", [(1, 7, 9, 2), (1, 5, 7, 9, 3)])
def test_composition_and_quantize_follow_current_stream(shape):
    # Finish JIT compilation before constructing the stream ordering dependency.
    ops = _ops()
    q = torch.zeros(shape, device="cuda", dtype=torch.int8)
    update = torch.zeros(shape, device="cuda")
    grad_output = torch.ones(shape, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # A default-stream kernel would otherwise race ahead of these writes.
        torch.cuda._sleep(2_000_000)
        q.fill_(64)
        update.fill_(0.013)
        actual = ops.compose_forward(q, update, 0.25, True)
        grad_u, grad_update = ops.compose_backward(grad_output, q, update, 0.25, True)
        encoded = ops.quantize(actual, 0.25, False, 0, 0)
    torch.cuda.current_stream().wait_stream(stream)
    u = (q.float() * (0.25 / 127)).requires_grad_()
    update_ref = update.detach().clone().requires_grad_()
    expected = _compose_reference(u, update_ref, True)
    expected.backward(grad_output)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(grad_u, u.grad, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(grad_update, update_ref.grad, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(encoded, (actual / (0.25 / 127)).clamp(-127, 127).round().to(torch.int8))


@pytest.mark.parametrize("shape", [(2, 7, 9, 2), (2, 5, 7, 9, 3)])
@pytest.mark.parametrize("field_dtype", [torch.int8, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("update_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("align_corners", [False, True])
def test_composition_independent_field_and_update_dtypes(
        shape, field_dtype, update_dtype, align_corners):
    torch.manual_seed(143)
    amax = 0.25
    if field_dtype == torch.int8:
        field = torch.randint(-127, 128, shape, device="cuda", dtype=field_dtype)
        decoded = field.float() * (amax / 127)
    else:
        field = (torch.randn(shape, device="cuda") * 0.2).to(field_dtype)
        decoded = field.float()
    update = (torch.randn(shape, device="cuda") * 0.27 + 0.0031).to(update_dtype)
    decoded.requires_grad_()
    update_ref = update.float().detach().requires_grad_()
    expected = _compose_reference(decoded, update_ref, align_corners).to(update_dtype)
    # BF16 output gradients arrive rounded to BF16; the low-level backward
    # accepts their FP32 representation and accumulates both gradients in FP32.
    grad_output = torch.randn_like(update)
    expected.backward(grad_output)
    actual = _ops().compose_forward(field, update, amax, align_corners)
    grad_field, grad_update = _ops().compose_backward(
        grad_output.float(), field, update, amax, align_corners)
    assert actual.dtype == update_dtype
    assert grad_field.dtype == grad_update.dtype == torch.float32
    tolerance = 0.004 if update_dtype == torch.bfloat16 else 3e-6
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(grad_field, decoded.grad, atol=5e-6, rtol=4e-5)
    torch.testing.assert_close(grad_update, update_ref.grad, atol=7e-6, rtol=4e-5)


@pytest.mark.parametrize("shape", [(1, 8, 10, 2), (1, 4, 6, 8, 3)])
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("amax", [0.25, 0.5])
def test_quantize_bfloat16_reads_identical_values_without_promotion(shape, stochastic, amax):
    torch.manual_seed(241)
    field = (torch.randn(shape, device="cuda") * amax).to(torch.bfloat16)
    field.flatten()[:4] = torch.tensor([-2 * amax, -amax, amax, 2 * amax], device="cuda")
    actual = _ops().quantize(field, amax, stochastic, 12345, 8)
    expected = _ops().quantize(field.float(), amax, stochastic, 12345, 8)
    assert actual.dtype == torch.int8
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.flatten()[:4], torch.tensor(
        [-127, -127, 127, 127], device="cuda", dtype=torch.int8))
    if stochastic:
        torch.testing.assert_close(actual, _ops().quantize(field, amax, True, 12345, 8))
