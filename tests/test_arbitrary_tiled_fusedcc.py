"""Runtime odd-window tiling must match the existing fusedcc formulas."""
import pytest
import torch

ffo = pytest.importorskip('fireants_fused_ops')
from fireants.losses.fusedcc import FusedLocalNormalizedCrossCorrelationLoss as Loss
from fireants.losses.untiled_fusedcc import UntiledLocalNormalizedCrossCorrelationLoss as UntiledLoss

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(ffo, 'cc_tiled_forward'),
    reason='rebuilt fused CUDA extension required')


@pytest.fixture(autouse=True, scope='module')
def precise_filtering():
    previous = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cudnn.allow_tf32 = previous


def inputs(dim, dtype=torch.float32, shape=None):
    shape = shape or ((2, 2, 9, 37) if dim == 2 else (2, 2, 9, 10, 37))
    generator = torch.Generator().manual_seed(765)
    p = torch.randn(shape, generator=generator)
    t = .6*p+.4*torch.randn(shape, generator=generator)
    return p.to('cuda', dtype), t.to('cuda', dtype)


def compare(p, t, dim, k, kind, ants, reduction='mean', gradients='both', **options):
    generator = torch.Generator().manual_seed(42)
    upstream = (torch.randn(p.shape, generator=generator).to(p) if reduction.lower() == 'none'
                else torch.tensor(-.37, device=p.device, dtype=p.dtype))
    results = []
    for tiled in (False, True):
        a = p.detach().clone().requires_grad_(gradients != 'target')
        b = t.detach().clone().requires_grad_(gradients != 'pred')
        # A size-one Gaussian has the same taps as a box, whereas its legacy
        # Gaussian tap builder rejects nonpositive truncation.
        reference_kind = 'rectangular' if k == 1 and not tiled else kind
        loss_class = Loss if tiled else UntiledLoss
        value = loss_class(dim, kernel_size=k, kernel_type=reference_kind,
                           use_ants_gradient=ants, reduction=reduction, **options)(a, b)
        value.backward(upstream)
        results.append((value.detach(), a.grad, b.grad))
    low = p.dtype != torch.float32
    for old, new in zip(*results):
        if old is None:
            assert new is None
            continue
        assert torch.equal(torch.isnan(new), torch.isnan(old))
        assert torch.equal(torch.isinf(new), torch.isinf(old))
        if new.numel() == 1 or k == 1 or torch.isnan(new).any():
            torch.testing.assert_close(new, old, rtol=.02 if low else 5e-5,
                                       atol=.005 if low else 2e-6, equal_nan=True)
        else:
            relative = (new.float()-old.float()).norm()/old.float().norm().clamp_min(1e-20)
            assert relative < (.08 if p.dtype == torch.bfloat16 else .012 if low else 5e-4), float(relative)
    return results


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('k', [1, 11, 13, 15, 21, 31, 33, 65, 129])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
@pytest.mark.parametrize('ants', [False, True])
@pytest.mark.parametrize('reduction', ['mean', 'sum', 'none'])
def test_runtime_windows_forward_backward(dim, k, kind, ants, reduction):
    p, t = inputs(dim)
    assert ffo.cc_tiled_supported(p, k, True, ants)
    compare(p, t, dim, k, kind, ants, reduction)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('k', [11, 33, 65])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('ants', [False, True])
def test_runtime_windows_reduced_precision(dim, k, kind, dtype, ants):
    p, t = inputs(dim, dtype)
    compare(p, t, dim, k, kind, ants)


@pytest.mark.parametrize('gradients', ['pred', 'target'])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
@pytest.mark.parametrize('ants', [False, True])
def test_multiple_output_tiles_and_single_input_gradient(gradients, kind, ants):
    p, t = inputs(3, shape=(1, 1, 9, 11, 269))
    compare(p, t, 3, 33, kind, ants, 'none', gradients)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
@pytest.mark.parametrize('ants', [False, True])
@pytest.mark.parametrize('mask_mode', ['mult', 'max'])
def test_runtime_windows_masks(dim, kind, ants, mask_mode):
    p, t = inputs(dim)
    p[:, -1] = p[:, -1].sigmoid()
    t[:, -1] = t[:, -1].sigmoid()
    compare(p, t, dim, 15, kind, ants, masked=True, mask_mode=mask_mode)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('ants', [False, True])
@pytest.mark.parametrize('gradients', ['pred', 'both'])
def test_retained_graph_repeats_backward(dim, ants, gradients):
    p, t = inputs(dim)
    p.requires_grad_(); t.requires_grad_(gradients == 'both')
    tensors = (p, t) if gradients == 'both' else (p,)
    loss = Loss(dim, kernel_size=33, kernel_type='gaussian', use_ants_gradient=ants)(p, t)
    first = torch.autograd.grad(loss, tensors, retain_graph=True)
    second = torch.autograd.grad(loss, tensors, retain_graph=True)
    final = torch.autograd.grad(loss, tensors)
    for a, b, c in zip(first, second, final):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a, c, rtol=0, atol=0)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
def test_nonfinite_and_case_insensitive_reductions(dim, kind):
    p, t = inputs(dim)
    compare(p, t, dim, 11, kind, False, 'MEAN')
    p[(0, 0, *[s//2 for s in p.shape[2:]])] = float('nan')
    compare(p, t, dim, 11, kind, False, 'NONE')


def test_runtime_window_current_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p, t = inputs(3)
        p.requires_grad_(); t.requires_grad_()
        value = Loss(3, kernel_size=33, kernel_type='gaussian', use_ants_gradient=False)(p, t)
        value.backward()
        result = (value.detach().clone(), p.grad.clone(), t.grad.clone())
    stream.synchronize()
    reference_p = p.detach().clone().requires_grad_()
    reference_t = t.detach().clone().requires_grad_()
    reference = UntiledLoss(3, kernel_size=33, kernel_type='gaussian', use_ants_gradient=False)(reference_p, reference_t)
    reference.backward()
    for actual, expected in zip(result, (reference.detach(), reference_p.grad, reference_t.grad)):
        torch.testing.assert_close(actual, expected, rtol=5e-4, atol=2e-6)


@pytest.mark.parametrize('k', [0, -1, 2, 14, [3, 0], [3, 8]])
def test_window_sizes_must_be_positive_and_odd(k):
    with pytest.raises(ValueError, match='positive odd'):
        Loss(3, kernel_size=k)


@pytest.mark.parametrize('dim', [2, 3])
def test_large_float64_window_retains_legacy_fallback(dim):
    p, t = inputs(dim, torch.float64)
    assert not ffo.cc_tiled_supported(p, 33, True, False)
    compare(p, t, dim, 33, 'gaussian', False)


def test_large_gaussian_tap_count_with_rounded_sigma():
    p, t = inputs(3, torch.bfloat16, shape=(1, 1, 3, 5, 7))
    p.requires_grad_()
    loss = Loss(3, kernel_size=1025, kernel_type='gaussian', sigma=.7)
    value = loss(p, t)
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(p.grad).all()
    weights = next(iter(loss._tiled_weights.values()))
    assert weights.numel() == 1025
    torch.testing.assert_close(weights, weights.flip(0), rtol=0, atol=0)
