"""Tiled kernels must preserve fusedcc semantics, including its ANTs gradient."""
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

ffo = pytest.importorskip('fireants_fused_ops')
from fireants.losses.fusedcc import FusedLocalNormalizedCrossCorrelationLoss

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(ffo, 'cc_tiled_forward'),
    reason='new fused CUDA extension required')


@pytest.fixture(autouse=True, scope='module')
def precise_convolution():
    old = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cudnn.allow_tf32 = old


def pair(dim, dtype=torch.float32, shape=None):
    shape = shape or ((2, 2, 11, 13) if dim == 2 else (2, 2, 7, 9, 11))
    generator = torch.Generator().manual_seed(418)
    p = torch.randn(shape, generator=generator)
    t = .6*p + .4*torch.randn(shape, generator=generator)
    return p.to('cuda', dtype), t.to('cuda', dtype)


def run(p, t, dim, tiled, gradients='both', upstream=None, **options):
    p = p.detach().clone().requires_grad_(gradients != 'target')
    t = t.detach().clone().requires_grad_(gradients != 'pred')
    loss = FusedLocalNormalizedCrossCorrelationLoss(dim, **options)
    # Exercise the old reference without adding a user-facing backend mode.
    with nullcontext() if tiled else patch.object(ffo, 'cc_tiled_supported', return_value=False, create=True):
        value = loss(p, t)
    if upstream is None:
        upstream = torch.full_like(value, -.37)
    value.backward(upstream)
    return value.detach(), p.grad, t.grad


def compare(p, t, dim, gradients='both', rtol=5e-4, **options):
    reduction = options.get('reduction', 'mean')
    generator = torch.Generator().manual_seed(21)
    upstream = (torch.randn(p.shape, generator=generator).to(p)
                if reduction == 'none' else torch.tensor(-.37, device=p.device, dtype=p.dtype))
    old = run(p, t, dim, False, gradients, upstream, **options)
    new = run(p, t, dim, True, gradients, upstream, **options)
    low = p.dtype != torch.float32
    torch.testing.assert_close(new[0], old[0], rtol=.02 if low else 5e-5,
                               atol=.005 if low else 2e-6)
    for actual, expected in zip(new[1:], old[1:]):
        if expected is None:
            assert actual is None
        else:
            assert torch.isfinite(actual).all()
            error = (actual.float()-expected.float()).norm()/expected.float().norm().clamp_min(1e-20)
            assert error < rtol, float(error)
    return new


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('k', [3, 5, 7, 9])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
@pytest.mark.parametrize('ants', [False, True])
@pytest.mark.parametrize('reduction', ['mean', 'sum', 'none'])
@pytest.mark.parametrize('gradients', ['pred', 'target', 'both'])
def test_forward_backward_match_legacy(dim, k, kind, ants, reduction, gradients):
    p, t = pair(dim)
    assert ffo.cc_tiled_supported(p, k, gradients == 'both', ants)
    compare(p, t, dim, gradients, kernel_size=k, kernel_type=kind,
            use_ants_gradient=ants, reduction=reduction)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('k', [3, 5, 7, 9])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
@pytest.mark.parametrize('ants', [False, True])
def test_reduced_precision_inputs(dtype, dim, k, kind, ants):
    p, t = pair(dim, dtype)
    compare(p, t, dim, 'both', rtol=.08 if dtype == torch.bfloat16 else .012,
            kernel_size=k, kernel_type=kind, use_ants_gradient=ants)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('ants', [False, True])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
@pytest.mark.parametrize('mask_mode', ['mult', 'max'])
def test_masked_loss_and_mask_gradients(dim, ants, kind, mask_mode):
    p, t = pair(dim)
    p[:, -1] = p[:, -1].sigmoid()
    t[:, -1] = t[:, -1].sigmoid()
    for reduction in ('mean', 'sum'):
        compare(p, t, dim, 'both', kernel_size=7, kernel_type=kind,
                use_ants_gradient=ants, reduction=reduction, masked=True, mask_mode=mask_mode)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
@pytest.mark.parametrize('k', [11, 13])
def test_large_windows_use_existing_path(monkeypatch, dim, kind, k):
    p, t = pair(dim)
    assert not ffo.cc_tiled_supported(p, k, True, False)
    def forbidden(*args):
        raise AssertionError('large window reached tiled kernel')
    monkeypatch.setattr(ffo, 'cc_tiled_forward', forbidden)
    compare(p, t, dim, kernel_size=k, kernel_type=kind, use_ants_gradient=False)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
def test_float64_uses_legacy_path(monkeypatch, dim, kind):
    p, t = pair(dim, torch.float64)
    assert not ffo.cc_tiled_supported(p, 7, True, False)
    monkeypatch.setattr(ffo, 'cc_tiled_forward', lambda *a: pytest.fail('FP64 should fall back'))
    compare(p, t, dim, kernel_size=7, kernel_type=kind, use_ants_gradient=False)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('sigma', [1., 2.])
def test_gaussian_sigma_and_nonseparable_reference(dim, sigma):
    p, t = pair(dim)
    compare(p, t, dim, kernel_size=7, kernel_type='gaussian', sigma=sigma,
            use_ants_gradient=False, use_separable=False, rtol=7e-4)


@pytest.mark.parametrize('sigma', [.7, 2.3])
def test_gaussian_tap_count_is_robust_to_sigma_rounding(sigma):
    p, t = pair(3)
    loss = FusedLocalNormalizedCrossCorrelationLoss(3, kernel_size=7, kernel_type='gaussian',
                                                  sigma=sigma, use_ants_gradient=False)
    p.requires_grad_()
    value = loss(p, t)
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(p.grad).all()
    weights = next(iter(loss._tiled_weights.values()))
    x = torch.arange(-3, 4, device='cuda', dtype=p.dtype)
    expected = torch.exp(-.5*x.square()/sigma**2)
    expected /= expected.sum()
    torch.testing.assert_close(weights, expected, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize('dim', [2, 3])
def test_noncontiguous_inputs_and_multiscale_windows(dim):
    p, t = pair(dim)
    p, t = p.transpose(-1, -2), t.transpose(-1, -2)
    compare(p, t, dim, kernel_size=5, use_ants_gradient=False)
    old = FusedLocalNormalizedCrossCorrelationLoss(dim, kernel_size=[9, 7, 3, 11])
    new = FusedLocalNormalizedCrossCorrelationLoss(dim, kernel_size=[9, 7, 3, 11])
    for loss in (old, new):
        loss.set_scales([8, 4, 2, 1])
    for scale in (8, 4, 2, 1):
        for loss in (old, new):
            loss.set_current_scale_and_iterations(scale, 2)
        with patch.object(ffo, 'cc_tiled_supported', return_value=False):
            reference = old(p, t)
        torch.testing.assert_close(new(p, t), reference, rtol=5e-5, atol=2e-6)


@pytest.mark.parametrize('dim', [2, 3])
def test_zero_images_remain_finite(dim):
    p, t = pair(dim)
    p.zero_(); t.zero_()
    value, gp, gt = compare(p, t, dim, kernel_size=9, use_ants_gradient=False)
    assert torch.isfinite(value).all()
    assert torch.count_nonzero(gp) == torch.count_nonzero(gt) == 0


def test_uses_current_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p, t = pair(3)
        loss = FusedLocalNormalizedCrossCorrelationLoss(3, kernel_size=7, kernel_type='gaussian',
                                                       use_ants_gradient=False)
        p.requires_grad_(); t.requires_grad_()
        value = loss(p, t)
        value.backward()
        result = (value.detach().clone(), p.grad.clone(), t.grad.clone())
    stream.synchronize()
    expected = run(p, t, 3, False, upstream=torch.ones_like(value), kernel_size=7,
                   kernel_type='gaussian', use_ants_gradient=False)
    torch.testing.assert_close(result[0], expected[0], rtol=5e-5, atol=2e-6)
    for actual, reference in zip(result[1:], expected[1:]):
        torch.testing.assert_close(actual, reference, rtol=1e-3, atol=2e-6)


def test_older_extensions_fall_back(monkeypatch):
    p, t = pair(3)
    monkeypatch.delattr(ffo, 'cc_tiled_supported')
    compare(p, t, 3, kernel_size=7, use_ants_gradient=False)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('k', [3, 5, 7, 9, 11, 13])
def test_backend_is_selected_automatically(dim, k):
    p, t = pair(dim)
    with patch.object(ffo, 'cc_tiled_forward', wraps=ffo.cc_tiled_forward) as tiled:
        FusedLocalNormalizedCrossCorrelationLoss(dim, kernel_size=k)(p, t)
    assert tiled.call_count == int(k < 11)
