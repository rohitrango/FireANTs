"""Tiled smoothing preserves separable filtering and its adjoint without copies."""
import pytest
import torch
from fireants.losses.cc import separable_filtering
from fireants.utils.field_smoothing import smooth_field

ffo = pytest.importorskip('fireants_fused_ops')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not hasattr(ffo, 'smooth_field'),
                                reason='rebuilt CUDA extension required')


@pytest.fixture(autouse=True)
def precise_convolutions():
    previous = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cudnn.allow_tf32 = previous


def reference(field, kernels):
    return separable_filtering(field.movedim(-1, 1), kernels).movedim(1, -1)


def tensors(dim, dtype, widths, strided=False):
    torch.manual_seed(904)
    shape = (2, 13, 37, 2) if dim == 2 else (1, 7, 9, 37, 3)
    x = torch.randn(shape, device='cuda', dtype=dtype)
    if strided:
        x = x.movedim(-1, 1).contiguous().movedim(1, -1)
    # Asymmetric taps verify adjoint reversal as well as Gaussian-like filtering.
    kernels = [torch.rand(k, device='cuda', dtype=dtype) for k in widths]
    kernels = [k/k.sum() for k in kernels]
    return x, kernels


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize('width', [1, 3, 5, 7, 'anisotropic'])
@pytest.mark.parametrize('strided', [False, True])
def test_forward_backward(dim, dtype, width, strided):
    widths = [3, 5, 7][-dim:] if width == 'anisotropic' else [width]*dim
    x, kernels = tensors(dim, dtype, widths, strided)
    assert ffo.field_smoothing_supported(x, kernels)
    a = x.detach().requires_grad_()
    b = x.detach().clone().requires_grad_()
    actual = smooth_field(a, kernels)
    expected = reference(b, kernels)
    upstream = torch.randn_like(actual)
    ga, = torch.autograd.grad(actual, a, upstream)
    gb, = torch.autograd.grad(expected, b, upstream)
    rtol, atol = (5e-5, 3e-6) if dtype == torch.float32 else (.03, .015 if dtype == torch.bfloat16 else .002)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(ga, gb, rtol=rtol, atol=atol)


@pytest.mark.parametrize('strided_out', [False, True])
def test_preallocated_output_reuses_storage(strided_out):
    x, kernels = tensors(3, torch.float32, [3]*3, True)
    out = torch.empty_like(x) if strided_out else torch.empty(x.shape, device=x.device)
    result = smooth_field(x, kernels, out=out)
    assert result is out
    torch.testing.assert_close(out, reference(x, kernels), rtol=5e-5, atol=3e-6)
    with pytest.raises(RuntimeError, match='distinct input/output storage'):
        smooth_field(x, kernels, out=x)


def test_preallocated_output_rejects_autograd():
    x, kernels = tensors(2, torch.float32, [3, 3])
    x.requires_grad_()
    with pytest.raises(ValueError, match='no-grad'):
        smooth_field(x, kernels, out=torch.empty_like(x))


def test_second_derivative():
    x, kernels = tensors(2, torch.float32, [3, 5])
    a = x.detach().requires_grad_(); b = x.detach().clone().requires_grad_()
    ga, = torch.autograd.grad(smooth_field(a, kernels).square().sum(), a, create_graph=True)
    gb, = torch.autograd.grad(reference(b, kernels).square().sum(), b, create_graph=True)
    vector = torch.randn_like(a)
    ha, = torch.autograd.grad(ga, a, vector)
    hb, = torch.autograd.grad(gb, b, vector)
    torch.testing.assert_close(ha, hb, rtol=5e-5, atol=3e-6)


def test_current_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x, kernels = tensors(3, torch.float32, [5]*3)
        result = smooth_field(x, kernels)
    stream.synchronize()
    torch.testing.assert_close(result, reference(x, kernels), rtol=5e-5, atol=3e-6)


def test_cpu_and_float64_fallback():
    x = torch.randn(1, 5, 7, 2, dtype=torch.float64, requires_grad=True)
    kernels = [torch.tensor([.2, .6, .2], dtype=x.dtype)]*2
    result = smooth_field(x, kernels)
    torch.testing.assert_close(result, reference(x, kernels), rtol=0, atol=0)
    result.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_kernel_gradients_keep_reference_path():
    x, kernels = tensors(2, torch.float32, [3, 3])
    kernels[0].requires_grad_()
    result = smooth_field(x, kernels)
    grad, = torch.autograd.grad(result.sum(), kernels[0])
    expected, = torch.autograd.grad(reference(x, kernels).sum(), kernels[0])
    torch.testing.assert_close(grad, expected)


def test_no_saved_field_volume():
    x, kernels = tensors(3, torch.float32, [3]*3)
    x.requires_grad_()
    saved = []
    def pack(tensor):
        saved.append(tensor.numel())
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        value = smooth_field(x, kernels)
    assert saved == [3, 3, 3]
    value.sum().backward()


def test_optimizer_smoother_avoids_full_volume_scratch():
    x = torch.rand(1, 64, 80, 96, 3, device='cuda')
    kernels = [torch.tensor([.2, .6, .2], device=x.device)]*3
    out = torch.empty_like(x)
    smooth_field(x, kernels, out=out)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    smooth_field(x, kernels, out=out)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated()-baseline < x.numel()*x.element_size()//10


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('optimizer_name', ['Adam', 'SGD'])
def test_optimizer_updates_match_convolution_smoothing(dim, optimizer_name):
    from fireants.registration.optimizers.adam import WarpAdam
    from fireants.registration.optimizers.sgd import WarpSGD
    field, kernels = tensors(dim, torch.float32, [3]*dim)
    constructor = WarpAdam if optimizer_name == 'Adam' else WarpSGD
    a = torch.nn.Parameter(field*.01)
    b = torch.nn.Parameter(a.detach().clone())
    options = dict(lr=.25, scaledown=True, compose_n=1, smoothing_gaussians=kernels)
    actual, expected = constructor(a, **options), constructor(b, **options)
    # The original implementation allocates the smoothing result, then copies
    # it into the warp. Ignore `out` here to retain that independent reference.
    expected.smoothing_wrapper = lambda tensor, taps, padding=0, out=None: reference(tensor, taps)
    for _ in range(3):
        gradient = torch.randn_like(field)
        a.grad = gradient.clone(); b.grad = gradient.clone()
        actual.step(); expected.step()
        torch.testing.assert_close(a, b, rtol=5e-5, atol=3e-7)
