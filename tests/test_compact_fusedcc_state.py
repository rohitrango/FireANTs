"""Compact fusedcc caches derivative factors, never five moment volumes."""
import pytest
import torch

ffo = pytest.importorskip('fireants_fused_ops')
from fireants.losses.fusedcc import FusedLocalNormalizedCrossCorrelationLoss as Loss
from fireants.losses.untiled_fusedcc import UntiledLocalNormalizedCrossCorrelationLoss as UntiledLoss

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('k', [7, 15, 63])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('gradients', ['pred', 'target', 'both'])
def test_saved_state_has_only_backward_factors(k, dtype, gradients):
    p = torch.randn(1, 1, 9, 11, 13, device='cuda', dtype=dtype, requires_grad=gradients != 'target')
    t = torch.randn_like(p, requires_grad=gradients != 'pred')
    metadata = []
    def pack(tensor):
        metadata.append((tuple(tensor.shape), tensor.dtype))
        return tensor.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        value = Loss(3, kernel_size=k)(p, t)
    planes = 5 if gradients == 'both' else 3
    states = [(shape, dt) for shape, dt in metadata if len(shape) == 2 and shape[-1] == p.numel()]
    assert states == [((planes, p.numel()), torch.float32)]
    value.backward()
    for image in (p, t):
        if image.requires_grad:
            assert torch.isfinite(image.grad).all()


def forward_peak(loss, p, t):
    with torch.no_grad():
        loss(p, t)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        result = loss(p, t)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()-baseline
    assert torch.isfinite(result)
    return peak


@pytest.mark.parametrize('k', [15, 31])
def test_streamed_forward_avoids_full_volume_temporary(k):
    p = torch.rand(1, 1, 64, 80, 96, device='cuda')
    t = .7*p+.3*torch.rand_like(p)
    old = forward_peak(UntiledLoss(3, kernel_size=k), p, t)
    new = forward_peak(Loss(3, kernel_size=k), p, t)
    assert new < .8*old, (new, old)
