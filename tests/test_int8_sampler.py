"""Quantized sampling against differentiable FP32 geometry, not integer differences."""
import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference(image, u, affine, pre, padding, mode, align, batch):
    dim = u.shape[-1]
    spatial = u.shape[1:-1]
    identity = torch.eye(dim, dim + 1, device=image.device)[None].expand(batch, -1, -1)
    base = F.affine_grid(identity, [batch, image.shape[1], *spatial], align_corners=align)
    grid = base
    if affine.numel():
        a = affine.expand(batch, -1, -1)
        grid = torch.einsum("bij,b...j->b...i", a[:, :, :dim], base)
        grid = grid + a[:, :, dim].reshape(batch, *([1] * dim), dim)
    if pre.numel():
        u = torch.einsum("bij,b...j->b...i", pre.expand(batch, -1, -1), u.expand(batch, *u.shape[1:]))
    grid = grid + u
    return F.grid_sample(image.expand(batch, *image.shape[1:]), grid,
                         mode=mode, padding_mode=padding, align_corners=align)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("image_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("field_dtype", [torch.int8, torch.bfloat16, torch.float32])
def test_sampler_forward_backward(dim, align, padding, image_dtype, field_dtype):
    from fireants.interpolator.quantized import _ops
    torch.manual_seed(73)
    image_spatial = (6, 7) if dim == 2 else (5, 6, 7)
    output_spatial = (5, 6) if dim == 2 else (4, 5, 6)
    image = torch.randn(2, 2, *image_spatial, device="cuda", dtype=image_dtype)
    q = torch.randint(-127, 128, (2, *output_spatial, dim), device="cuda", dtype=torch.int8)
    amax = 0.25
    field = q if field_dtype == torch.int8 else (q.float() * (amax / 127)).to(field_dtype)
    u = (field.float() * (amax / 127) if field_dtype == torch.int8 else field.float()).requires_grad_()
    affine = (torch.eye(dim, dim + 1, device="cuda")[None].repeat(2, 1, 1) +
              0.09 * torch.randn(2, dim, dim + 1, device="cuda")).requires_grad_()
    pre = (torch.eye(dim, device="cuda")[None] + 0.13 * torch.randn(1, dim, dim, device="cuda"))
    ref_image = image.float().requires_grad_()
    expected = _reference(ref_image, u, affine, pre, padding, "bilinear", align, 2)
    ops = _ops()
    actual = ops.sample_forward(image, field, amax, affine.detach(), pre, ["zeros", "border", "reflection"].index(padding), 0, align)
    tolerance = 0.016 if image_dtype == torch.bfloat16 else 4e-6
    torch.testing.assert_close(actual.float(), expected.to(image_dtype).float(), atol=tolerance, rtol=tolerance)
    gout = torch.randn_like(actual)
    expected.backward(gout.float())
    gi, gu, ga = ops.sample_backward(gout, image, field, amax, affine.detach(), pre,
                                     ["zeros", "border", "reflection"].index(padding), 0, align, True, True)
    # Reference uses the same decoded field and rounded image samples; only kernel
    # arithmetic is compared here, isolating quantization from implementation error.
    torch.testing.assert_close(gi, ref_image.grad, atol=2e-5, rtol=3e-5)
    torch.testing.assert_close(gu, u.grad, atol=2e-4, rtol=8e-5)
    torch.testing.assert_close(ga, affine.grad, atol=4e-4, rtol=1e-4)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("broadcast", ["image", "field", "affine"])
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_sampler_broadcast_and_nearest(dim, broadcast, mode):
    from fireants.interpolator.quantized import _ops
    torch.manual_seed(417)
    spatial = (6, 8) if dim == 2 else (4, 5, 6)
    image = torch.randn(1 if broadcast == "image" else 2, 2, *spatial, device="cuda")
    q = torch.randint(-110, 111, (1 if broadcast == "field" else 2, *spatial, dim), device="cuda", dtype=torch.int8)
    affine = torch.eye(dim, dim + 1, device="cuda")[None].repeat(2 if broadcast == "affine" else 1, 1, 1)
    affine[:, :, -1] = 0.031
    affine.requires_grad_()
    pre = torch.empty(0, device="cuda")
    u = (q.float() * (0.5 / 127)).requires_grad_()
    ref_image = image.detach().requires_grad_()
    expected = _reference(ref_image, u, affine, pre, "zeros", mode, True, 2)
    actual = _ops().sample_forward(image, q, 0.5, affine.detach(), pre, 0, int(mode == "nearest"), True)
    torch.testing.assert_close(actual, expected, atol=4e-6, rtol=4e-6)
    gout = torch.randn_like(actual)
    expected.backward(gout)
    gi, gu, ga = _ops().sample_backward(gout, image, q, 0.5, affine.detach(), pre, 0,
                                        int(mode == "nearest"), True, True, True)
    torch.testing.assert_close(gi, ref_image.grad, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(gu, u.grad, atol=2e-4, rtol=8e-5)
    torch.testing.assert_close(ga, affine.grad, atol=4e-4, rtol=1e-4)


@pytest.mark.parametrize("amax", [0.25, 0.5])
@pytest.mark.parametrize("dim", [2, 3])
def test_identity_singleton_and_current_stream(amax, dim):
    from fireants.interpolator.quantized import _ops
    stream = torch.cuda.Stream()
    # Singleton axes require identity coordinate zero with align_corners=True.
    spatial = (1, 7) if dim == 2 else (3, 1, 7)
    with torch.cuda.stream(stream):
        image = torch.randn(1, 1, *spatial, device="cuda")
        q = torch.zeros(1, *spatial, dim, dtype=torch.int8, device="cuda")
        empty = torch.empty(0, device="cuda")
        result = _ops().sample_forward(image, q, amax, empty, empty, 0, 0, True)
    stream.synchronize()
    torch.testing.assert_close(result, image, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("amax", [0.0, -0.25, float("nan"), float("inf")])
def test_sampler_rejects_invalid_amax(amax):
    from fireants.interpolator.quantized import _ops
    image = torch.ones(1, 1, 3, 4, device="cuda")
    q = torch.zeros(1, 3, 4, 2, dtype=torch.int8, device="cuda")
    empty = torch.empty(0, device="cuda")
    with pytest.raises(RuntimeError, match="amax"):
        _ops().sample_forward(image, q, amax, empty, empty, 0, 0, True)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("coordinate", [-2.5, -1.0, 1.0, 2.5])
def test_exact_boundary_and_outside_gradients(dim, align, padding, coordinate):
    from fireants.interpolator.quantized import _ops
    torch.manual_seed(97)
    spatial = (4, 5) if dim == 2 else (3, 4, 5)
    output_spatial = (2, 3) if dim == 2 else (2, 2, 3)
    image = torch.randn(1, 2, *spatial, device="cuda")
    q = torch.zeros(1, *output_spatial, dim, device="cuda", dtype=torch.int8)
    # Constant affine map places every sample exactly on a boundary, or far
    # outside it. This verifies the defined padding derivative at clipping and
    # reflection transitions, beyond random-coordinate correctness checks.
    affine = torch.zeros(1, dim, dim + 1, device="cuda")
    affine[:, :, -1] = coordinate
    affine.requires_grad_()
    empty = torch.empty(0, device="cuda")
    u = torch.zeros_like(q, dtype=torch.float32, requires_grad=True)
    ref_image = image.detach().requires_grad_()
    expected = _reference(ref_image, u, affine, empty, padding, "bilinear", align, 1)
    index = ["zeros", "border", "reflection"].index(padding)
    actual = _ops().sample_forward(image, q, 0.25, affine.detach(), empty, index, 0, align)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
    gout = torch.randn_like(actual)
    expected.backward(gout)
    gi, gu, ga = _ops().sample_backward(gout, image, q, 0.25, affine.detach(), empty,
                                        index, 0, align, True, True)
    torch.testing.assert_close(gi, ref_image.grad, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(gu, u.grad, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(ga, affine.grad, atol=8e-5, rtol=3e-5)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
def test_singleton_backward_without_affine(dim, align, padding):
    from fireants.interpolator.quantized import _ops
    torch.manual_seed(118)
    spatial = (1, 7) if dim == 2 else (3, 1, 7)
    image = torch.randn(1, 2, *spatial, device="cuda")
    q = torch.randint(-90, 91, (1, *spatial, dim), dtype=torch.int8, device="cuda")
    empty = torch.empty(0, device="cuda")
    u = (q.float() * (0.25 / 127)).requires_grad_()
    ref_image = image.detach().requires_grad_()
    expected = _reference(ref_image, u, empty, empty, padding, "bilinear", align, 1)
    index = ["zeros", "border", "reflection"].index(padding)
    actual = _ops().sample_forward(image, q, 0.25, empty, empty, index, 0, align)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
    gout = torch.randn_like(actual)
    expected.backward(gout)
    gi, gu, ga = _ops().sample_backward(gout, image, q, 0.25, empty, empty,
                                        index, 0, align, True, False)
    torch.testing.assert_close(gi, ref_image.grad, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(gu, u.grad, atol=3e-5, rtol=3e-5)
    assert ga.numel() == 0


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("image_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("field_dtype", [torch.float32, torch.bfloat16])
def test_floating_autograd_wrapper_and_noncontiguous_inputs(dim, image_dtype, field_dtype):
    from fireants.interpolator.quantized import sample
    torch.manual_seed(612)
    spatial = (5, 7) if dim == 2 else (3, 5, 7)
    image = torch.randn(1, 2, *spatial, device="cuda", dtype=image_dtype).transpose(-1, -2).requires_grad_()
    spatial = image.shape[2:]
    field = (0.07 * torch.randn(1, *spatial, dim, device="cuda")).to(field_dtype).requires_grad_()
    affine = torch.eye(dim, dim + 1, device="cuda", dtype=torch.bfloat16)[None].requires_grad_()
    actual = sample(image, field, affine=affine, padding_mode="border", align_corners=False)
    ref_image = image.detach().float().requires_grad_()
    ref_field = field.detach().float().requires_grad_()
    ref_affine = affine.detach().float().requires_grad_()
    empty = torch.empty(0, device="cuda")
    expected = _reference(ref_image, ref_field, ref_affine, empty, "border", "bilinear", False, 1)
    # Sum produces an expanded, noncontiguous grad_output. The wrapper must
    # materialize it for the kernel while preserving all floating leaf grads.
    actual.sum().backward()
    expected.to(image_dtype).sum().backward()
    tol = 0.016 if image_dtype == torch.bfloat16 else 5e-6
    torch.testing.assert_close(actual, expected.to(image_dtype), atol=tol, rtol=tol)
    torch.testing.assert_close(image.grad, ref_image.grad.to(image_dtype), atol=tol, rtol=tol)
    field_tol = 0.016 if field_dtype == torch.bfloat16 else 8e-5
    torch.testing.assert_close(field.grad, ref_field.grad.to(field_dtype), atol=field_tol, rtol=field_tol)
    torch.testing.assert_close(affine.grad, ref_affine.grad.to(affine.dtype), atol=0.05, rtol=0.02)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("arguments", ["positional", "mixed"])
def test_mixed_precision_dispatcher_preserves_positional_affines(dim, arguments):
    from fireants.interpolator import GridSampleDispatcher
    from fireants.interpolator.quantized import sample
    torch.manual_seed(883)
    spatial = (5, 7) if dim == 2 else (3, 5, 7)
    image = torch.randn(1, 1, *spatial, device="cuda", dtype=torch.bfloat16)
    field = (0.07 * torch.randn(1, *spatial, dim, device="cuda")).requires_grad_()
    affine = torch.eye(dim, dim + 1, device="cuda")[None]
    affine[:, :, -1] = 0.11
    pre = torch.eye(dim, device="cuda")[None] * 0.6 if dim == 3 else None
    dispatcher = GridSampleDispatcher()
    dispatcher._use_ffo = False
    if arguments == "positional":
        args = (image, affine, field, pre) if dim == 3 else (image, affine, field)
        actual = dispatcher(*args, padding_mode="border")
    else:
        options = {"grid": field, "padding_mode": "border"}
        if dim == 3:
            options["grid_affine"] = pre
        actual = dispatcher(image, affine, **options)
    expected = sample(image, field, affine=affine, grid_affine=pre, padding_mode="border")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual.sum().backward()
    assert field.grad is not None and torch.isfinite(field.grad).all()


@pytest.mark.parametrize("mixed_geometry", [False, True])
def test_installed_fused_backend_preserved_for_compatible_dtypes(mixed_geometry):
    from fireants.interpolator import GridSampleDispatcher
    from fireants.interpolator.quantized import sample
    image = torch.ones(1, 1, 5, 7, device="cuda", dtype=torch.bfloat16)
    field = torch.zeros(1, 5, 7, 2, device="cuda", dtype=torch.bfloat16)
    affine = torch.eye(2, 3, device="cuda", dtype=torch.float32 if mixed_geometry else torch.bfloat16)[None]
    dispatcher = GridSampleDispatcher()
    dispatcher._use_ffo = True
    called = []

    def existing_backend(*args, **kwargs):
        called.append(True)
        return image

    dispatcher._registry[True]["grid_sample_2d"] = existing_backend
    actual = dispatcher(image, affine=affine, grid=field)
    assert bool(called) == (not mixed_geometry)
    if mixed_geometry:
        torch.testing.assert_close(actual, sample(image, field, affine=affine))
    else:
        assert actual is image


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("image_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("field_dtype", [torch.int8, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shared_grid", [False, True])
def test_bf16_gradient_buffer_matches_fp32_computation(dim, image_dtype, field_dtype, shared_grid):
    from fireants.interpolator.quantized import _ops
    torch.manual_seed(1612)
    spatial = (5, 7) if dim == 2 else (4, 5, 7)
    image = torch.randn(3, 3, *spatial, device="cuda", dtype=image_dtype)
    q = torch.randint(-110, 111, (1 if shared_grid else 3, *spatial, dim),
                      device="cuda", dtype=torch.int8)
    amax = 0.25
    field = q if field_dtype == torch.int8 else (q.float() * (amax / 127)).to(field_dtype)
    u = (field.float() * (amax / 127) if field_dtype == torch.int8 else field.float()).requires_grad_()
    affine = (torch.eye(dim, dim + 1, device="cuda")[None] +
              0.07 * torch.randn(1, dim, dim + 1, device="cuda")).requires_grad_()
    pre = torch.eye(dim, device="cuda")[None] + 0.11 * torch.randn(1, dim, dim, device="cuda")
    ref_image = image.float().requires_grad_()
    expected = _reference(ref_image, u, affine, pre, "border", "bilinear", False, 3)
    gout = torch.randn_like(expected).to(image_dtype)
    expected.backward(gout.float())
    args = (gout, image, field, amax, affine.detach(), pre, 1, 0, False, True, True)
    gi_float, gu_float, ga_float = _ops().sample_backward(*args)
    gi, gu, ga = _ops().sample_backward(*args, bf16_gradient=True)
    assert gu.dtype == torch.bfloat16
    assert gi.dtype == ga.dtype == torch.float32
    assert gu_float.dtype == torch.float32
    assert gu.element_size() * gu.numel() == gu_float.element_size() * gu_float.numel() // 2
    torch.testing.assert_close(gu.float(), u.grad.to(torch.bfloat16).float(), atol=1e-4, rtol=0.008)
    if shared_grid:
        # Atomic reduction order may change the last FP32 bits between launches.
        torch.testing.assert_close(gu.float(), gu_float.to(torch.bfloat16).float(), atol=1e-5, rtol=0.008)
    else:
        # Direct BF16 stores round only after the complete FP32 channel sum.
        torch.testing.assert_close(gu, gu_float.to(torch.bfloat16), atol=0, rtol=0)
    torch.testing.assert_close(gi, gi_float, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(ga, ga_float, atol=4e-4, rtol=2e-4)


def test_shared_bf16_gradient_reduces_small_terms_in_fp32():
    from fireants.interpolator.quantized import _ops
    # d(image)/du_x = 1 at the center. Cancellation exposes loss from rounding
    # each broadcast contribution to BF16 instead of reducing first in FP32.
    image = torch.tensor([[[[-1.0, 0.0, 1.0]]]], device="cuda").expand(3, 1, 1, 3).contiguous()
    q = torch.zeros(1, 1, 1, 2, device="cuda", dtype=torch.int8)
    gout = torch.tensor([1.0, 0.001, -1.0], device="cuda").reshape(3, 1, 1, 1)
    empty = torch.empty(0, device="cuda")
    _, gu, _ = _ops().sample_backward(gout, image, q, 0.25, empty, empty,
                                      0, 0, True, False, False, True)
    assert gu.dtype == torch.bfloat16
    torch.testing.assert_close(gu[..., 0].float(), torch.full((1, 1, 1), 0.001, device="cuda"),
                               atol=3e-6, rtol=0)
    assert torch.count_nonzero(gu[..., 1]) == 0
