"""Ownership and CPU fallback checks independent of CUDA kernel compilation."""
import pytest
import torch
from torch.nn import functional as F

from fireants.interpolator.quantized import sample, compose
from fireants.registration.deformation.quantized import QuantizedDisplacement


@pytest.mark.parametrize("operation", ["decode", "sample", "compose"])
@pytest.mark.parametrize("mutation", ["encode", "resize"])
def test_outstanding_graph_rejects_field_mutation(operation, mutation):
    # CPU sample/compose use ordinary decoded references; decode's saved tensor
    # and owner generation checks must protect those graphs too.
    field = QuantizedDisplacement((1, 5, 7, 2), "cpu", rounding="nearest")
    if operation == "decode":
        output = field.decode()
    elif operation == "sample":
        output = sample(torch.randn(1, 1, 5, 7), field)
    else:
        output = compose(field, torch.full(field.shape, 0.017))
    if mutation == "encode":
        field.encode_(torch.zeros(field.shape))
    else:
        field.resize_((7, 9))
    with pytest.raises(RuntimeError):
        output.sum().backward()


@pytest.mark.parametrize("image_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 5, 7, 2), (1, 3, 5, 7, 3)])
def test_cpu_fallback_preserves_geometry_and_gradients(image_dtype, shape):
    torch.manual_seed(99)
    dims = shape[-1]
    owner = QuantizedDisplacement(shape, "cpu", amax=0.25, rounding="nearest")
    owner.encode_(torch.randn(shape) * 0.05)
    image = torch.randn(1, 1, *shape[1:-1], dtype=image_dtype, requires_grad=True)
    output = sample(image, owner, padding_mode="border")
    displacement = owner.decode().detach().requires_grad_()
    reference_image = image.detach().clone().requires_grad_()
    grid = F.affine_grid(torch.eye(dims, dims + 1)[None], image.shape, align_corners=True)
    expected = F.grid_sample(reference_image.float(), grid + displacement,
                             padding_mode="border", align_corners=True).to(image_dtype)
    output.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(owner.grad, displacement.grad)
    torch.testing.assert_close(image.grad, reference_image.grad)


def test_bare_integer_field_rejected_without_scale_metadata():
    with pytest.raises(ValueError, match="owner"):
        sample(torch.ones(1, 1, 5, 7), torch.zeros(1, 5, 7, 2, dtype=torch.int8))


def test_bf16_gradient_configuration_survives_checkpoint_and_accumulation():
    owner = QuantizedDisplacement((1, 5, 7, 2), "cpu", gradient_dtype=torch.bfloat16)
    (owner.decode() * 0.125).sum().backward()
    (owner.decode() * 0.25).sum().backward()
    assert owner.grad.dtype == torch.bfloat16
    torch.testing.assert_close(owner.grad, torch.full(owner.shape, 0.375, dtype=torch.bfloat16))
    restored = QuantizedDisplacement(owner.shape, "cpu")
    restored.load_state_dict(owner.state_dict())
    assert restored.gradient_dtype == torch.bfloat16
    restored.decode().sum().backward()
    assert restored.grad.dtype == torch.bfloat16
    legacy = owner.state_dict()
    legacy["_extra_state"] = {"rounding": "stochastic"}
    restored.load_state_dict(legacy)
    assert restored.gradient_dtype == torch.float32


@pytest.mark.parametrize("gradient_dtype", [torch.float16, torch.int8])
def test_invalid_gradient_dtype_rejected(gradient_dtype):
    with pytest.raises(ValueError, match="grad_dtype"):
        QuantizedDisplacement((1, 5, 7, 2), "cpu", gradient_dtype=gradient_dtype)
