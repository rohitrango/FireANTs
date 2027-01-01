"""Capped-grid Adam state, resampling math, and registration integration."""
import copy
import numpy as np
import pytest
import SimpleITK as sitk
import torch
from torch.nn import functional as F
from fireants.io.image import Image, BatchedImages
from fireants.registration.greedy import GreedyRegistration
from fireants.registration.syn import SyNRegistration
from fireants.registration.optimizers.adam import WarpAdam, validate_adam_moment_scale


def resize(field, size):
    mode = 'bilinear' if field.ndim == 4 else 'trilinear'
    return F.interpolate(field.movedim(-1, 1), size=size, mode=mode, align_corners=True).movedim(1, -1)


@pytest.mark.parametrize('value', [0, -1, float('inf'), float('nan'), True, '2', 3])
def test_schedule_validation_rejects_invalid_cap(value):
    with pytest.raises(ValueError, match='adam_moment_scale'):
        validate_adam_moment_scale(value, [4, 2, 1])


@pytest.mark.parametrize('value,scales', [(1, [4, 2]), (2, [4, 2, 1]), (4, [4, 2, 1]), (2.5, [5, 2.5, 1])])
def test_schedule_validation_accepts_default_or_schedule_member(value, scales):
    validate_adam_moment_scale(value, scales)


@pytest.mark.parametrize('cap', [1, 2, 4])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_state_shape_ownership_and_carry(cap, dtype):
    reference = (128, 160)
    opt = WarpAdam(torch.zeros(1, 32, 40, 2, dtype=dtype), lr=.1, dtype=dtype,
                   adam_moment_scale=cap, reference_size=reference, reset_step=False)
    for scale in (4, 2, 1):
        size = tuple(s//scale for s in reference)
        old_size = tuple(opt.exp_avg.shape[1:-1])
        addresses = (opt.exp_avg.data_ptr(), opt.exp_avg_sq.data_ptr())
        opt.exp_avg.fill_(.25); opt.exp_avg_sq.fill_(.5); opt.step_t = 11
        expected = tuple(s//max(scale, cap) for s in reference)
        expected_m = resize(opt.exp_avg, expected) if expected != old_size else opt.exp_avg.clone()
        expected_v = resize(opt.exp_avg_sq, expected) if expected != old_size else opt.exp_avg_sq.clone()
        opt.set_data_and_size(torch.zeros(1, *size, 2, dtype=dtype), size)
        expected = tuple(s//max(scale, cap) for s in reference)
        assert tuple(opt.exp_avg.shape[1:-1]) == expected
        assert opt.exp_avg.dtype == opt.exp_avg_sq.dtype == dtype
        torch.testing.assert_close(opt.exp_avg, expected_m, rtol=0, atol=0)
        torch.testing.assert_close(opt.exp_avg_sq, expected_v, rtol=0, atol=0)
        assert opt.step_t == 11
        assert opt.half_resolution == 1/(max(size)-1)
        if expected == old_size:
            assert addresses == (opt.exp_avg.data_ptr(), opt.exp_avg_sq.data_ptr())


@pytest.mark.parametrize('reset', [False, True])
@pytest.mark.parametrize('reset_step', [False, True])
def test_level_transition_resets_are_independent_of_capped_state_resize(reset, reset_step):
    opt = WarpAdam(torch.zeros(1, 64, 80, 2), lr=.1, adam_moment_scale=2,
                   reference_size=(128, 160), reset=reset, reset_step=reset_step)
    opt.exp_avg.fill_(.25); opt.exp_avg_sq.fill_(.5); opt.step_t = 7
    addresses = (opt.exp_avg.data_ptr(), opt.exp_avg_sq.data_ptr())
    opt.set_data_and_size(torch.zeros(1, 128, 160, 2), [128, 160])
    assert addresses == (opt.exp_avg.data_ptr(), opt.exp_avg_sq.data_ptr())
    assert torch.all(opt.exp_avg == (0 if reset else .25))
    assert torch.all(opt.exp_avg_sq == (0 if reset else .5))
    assert opt.step_t == (0 if reset_step else 7)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_freeform_updates_match_independent_projected_adam_reference(dim, dtype):
    torch.manual_seed(42)
    size = (65, 73) if dim == 2 else (65, 73, 69)
    moment_size = tuple(max(s//2, 32) for s in size)
    warp = torch.nn.Parameter(torch.randn(1, *size, dim, dtype=dtype)*.01)
    opt = WarpAdam(warp, lr=.03, beta1=.2, beta2=.9, eps=1e-6, freeform=True,
                   adam_moment_scale=2, reference_size=size, weight_decay=.1, dtype=dtype)
    expected = warp.detach().clone()
    m = torch.zeros(1, *moment_size, dim, dtype=dtype); v = torch.zeros_like(m)
    for step in range(1, 4):
        gradient = torch.randn_like(warp)*.2
        g = gradient.clone().add_(expected, alpha=.1)
        coarse = resize(g, moment_size).contiguous()
        m.mul_(.2).add_(coarse, alpha=.8)
        v.mul_(.9).addcmul_(coarse, coarse, value=.1)
        update = m/(1-.2**step)/(v/(1-.9**step)).sqrt().add_(1e-6)
        expected.add_(resize(update, size).mul_(-.03))
        warp.grad = gradient
        opt.step()
        tolerance = .003 if dtype == torch.bfloat16 else 2e-6
        torch.testing.assert_close(warp, expected, rtol=tolerance, atol=tolerance)
        torch.testing.assert_close(opt.exp_avg, m, rtol=0, atol=0)
        torch.testing.assert_close(opt.exp_avg_sq, v, rtol=0, atol=0)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_resampling_matches_reference_and_reuses_destination(dim, dtype):
    torch.manual_seed(4)
    size = (37, 43) if dim == 2 else (35, 37, 43)
    x = torch.randn(1, *size, dim, dtype=dtype)
    opt = WarpAdam(x, lr=.1, dtype=dtype)
    target = tuple(s+9 for s in size)
    out = torch.empty(1, *target, dim, dtype=dtype)
    assert opt._resample_field(x, target, out=out) is out
    torch.testing.assert_close(out, resize(x, target), rtol=0, atol=0)
    # Also accept the dense strided field layout used by some parameter paths.
    strided = x.movedim(-1, 1).contiguous().movedim(1, -1)
    opt._resample_field(strided, target, out=out)
    torch.testing.assert_close(out, resize(strided, target), rtol=0, atol=0)


def images():
    array = np.random.default_rng(1).random((48, 64), dtype=np.float32)
    return [BatchedImages([Image(sitk.GetImageFromArray(array), device='cpu')]) for _ in range(2)]


@pytest.mark.parametrize('cls', [GreedyRegistration, SyNRegistration])
def test_optimizer_params_integration_and_no_input_mutation(cls):
    fixed, moving = images()
    options = dict(adam_moment_scale=2, beta1=.2)
    before = copy.deepcopy(options)
    reg = cls([4, 2, 1], [1, 1, 1], fixed, moving, loss_type='mse',
              optimizer='Adam', optimizer_params=options)
    warps = [reg.warp] if hasattr(reg, 'warp') else [reg.fwd_warp, reg.rev_warp]
    for warp in warps:
        assert warp.optimizer.adam_moment_scale == 2
        assert warp.optimizer.reference_size == tuple(fixed.shape[2:])
    assert options == before
    with pytest.raises(ValueError, match='value from scales'):
        cls([4, 2, 1], [1, 1, 1], fixed, moving, loss_type='mse', optimizer='Adam',
            optimizer_params={'adam_moment_scale': 3})


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dim', [2, 3])
def test_normalization_uses_displacement_resolution(dim):
    torch.manual_seed(19)
    size = (65, 73) if dim == 2 else (65, 73, 69)
    warp = torch.nn.Parameter(torch.zeros(1, *size, dim, device='cuda'))
    opt = WarpAdam(warp, lr=.25, scaledown=True, adam_moment_scale=2)
    warp.grad = torch.randn_like(warp)
    opt.step()
    maximum = warp.detach().norm(dim=-1).max()
    torch.testing.assert_close(maximum, torch.tensor(.25/(max(size)-1), device='cuda'), rtol=2e-5, atol=1e-8)
    assert tuple(opt.exp_avg.shape[1:-1]) != size


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_output_resampling_has_no_full_volume_temporary():
    coarse = torch.rand(1, 48, 56, 40, 3, device='cuda')
    full = torch.empty(1, 192, 224, 160, 3, device='cuda')
    opt = WarpAdam(coarse, lr=.1)
    opt._resample_field(coarse, full.shape[1:-1], out=full)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    opt._resample_field(coarse, full.shape[1:-1], out=full)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated()-baseline < full.numel()*full.element_size()//20


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_offloaded_moments_keep_capped_shape():
    warp = torch.nn.Parameter(torch.zeros(1, 65, 73, 2, device='cuda'))
    opt = WarpAdam(warp, lr=.1, freeform=True, adam_moment_scale=2, offload=True)
    warp.grad = torch.randn_like(warp)
    opt.step()
    assert opt.exp_avg.device.type == opt.exp_avg_sq.device.type == 'cpu'
    assert tuple(opt.exp_avg.shape) == (1, 32, 36, 2)
    assert torch.isfinite(warp).all()
