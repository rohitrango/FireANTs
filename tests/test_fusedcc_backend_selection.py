"""Public tiled/untiled names must route consistently through registration."""
import numpy as np
import pytest
import SimpleITK as sitk
import torch

ffo = pytest.importorskip('fireants_fused_ops')
from fireants.io.image import Image, BatchedImages
from fireants.io.imagemask import apply_mask_to_image, generate_image_mask_allones
from fireants.losses.fusedcc import FusedLocalNormalizedCrossCorrelationLoss
from fireants.losses.untiled_fusedcc import UntiledLocalNormalizedCrossCorrelationLoss
from fireants.registration.greedy import GreedyRegistration

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def image(dim, offset, masked):
    coordinates = np.indices((32,)*dim).astype(np.float32)
    values = np.exp(-sum(((axis-(15+offset))/3)**2 for axis in coordinates)).astype(np.float32)
    result = Image(sitk.GetImageFromArray(values), device='cuda')
    if masked:
        result = apply_mask_to_image(result, generate_image_mask_allones(result))
    return BatchedImages([result])


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
@pytest.mark.parametrize('loss_type', ['fusedcc', 'untiled_fusedcc', 'masked_fusedcc', 'masked_untiled_fusedcc'])
def test_registration_selects_named_backend(dim, kind, loss_type):
    masked = loss_type.startswith('masked_')
    fixed, moving = image(dim, 0, masked), image(dim, 1, masked)
    registration = GreedyRegistration(
        [1], [2], fixed, moving, loss_type=loss_type, cc_kernel_size=11,
        cc_kernel_type=kind, optimizer_lr=.1, progress_bar=False,
    )
    expected = UntiledLocalNormalizedCrossCorrelationLoss if 'untiled' in loss_type else FusedLocalNormalizedCrossCorrelationLoss
    assert type(registration.loss_fn) is expected
    assert registration.loss_fn.kernel_type == kind
    assert registration.loss_fn.masked == masked
    registration.optimize()
    assert torch.isfinite(registration.warp.get_warp()).all()


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('kind', ['rectangular', 'gaussian'])
@pytest.mark.parametrize('k', [3, 11, 33])
def test_untiled_never_queries_or_launches_tiled_backend(monkeypatch, dim, kind, k):
    def forbidden(*args, **kwargs):
        pytest.fail('untiled_fusedcc must not query or launch tiled kernels')
    monkeypatch.setattr(ffo, 'cc_tiled_supported', forbidden)
    monkeypatch.setattr(ffo, 'cc_tiled_forward', forbidden)
    p = torch.rand((1, 1, *((9,)*dim)), device='cuda', requires_grad=True)
    t = torch.rand_like(p, requires_grad=True)
    loss = UntiledLocalNormalizedCrossCorrelationLoss(dim, kernel_size=k, kernel_type=kind)(p, t)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(p.grad).all() and torch.isfinite(t.grad).all()


def test_loss_params_can_override_default_kernel_type():
    registration = GreedyRegistration(
        [1], [1], image(2, 0, False), image(2, 1, False),
        loss_type='fusedcc', cc_kernel_type='rectangular',
        loss_params={'kernel_type': 'gaussian'}, progress_bar=False,
    )
    assert registration.loss_fn.kernel_type == 'gaussian'


@pytest.mark.parametrize('loss_type', ['fusedcc', 'untiled_fusedcc'])
def test_named_backend_keeps_optional_extension_fallback(monkeypatch, loss_type):
    import builtins
    from fireants.losses.cc import LocalNormalizedCrossCorrelationLoss
    original_import = builtins.__import__
    def without_fused_loss(name, *args, **kwargs):
        if name == f'fireants.losses.{loss_type}':
            raise ImportError('simulate missing optional fused extension')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', without_fused_loss)
    registration = GreedyRegistration(
        [1], [1], image(2, 0, False), image(2, 1, False),
        loss_type=loss_type, cc_kernel_type='gaussian', progress_bar=False,
    )
    assert type(registration.loss_fn) is LocalNormalizedCrossCorrelationLoss
