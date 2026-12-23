"""The warp optimizers take the same step whatever constant the loss's gradient carries (1/numel for a mean, a window volume, ...)."""
import pytest
import torch

from fireants.registration.optimizers.levenberg import WarpLevenbergMarquardt
from fireants.registration.optimizers.sgd import WarpSGD


def _step(optimizer_class, grad, lr, **kwargs):
    """One step from a zero warp; the displacement of each voxel, in half voxels (the unit of the learning rate)."""
    warp = torch.nn.Parameter(torch.zeros_like(grad))
    optimizer = optimizer_class(warp, lr=lr, **kwargs)
    warp.grad = grad.clone()
    optimizer.step(torch.zeros(()))
    return warp.detach() * (max(grad.shape[1:-1]) - 1)


@pytest.mark.parametrize("optimizer_class, kwargs", [
    (WarpSGD, {"compose_n": 1}),
    (WarpLevenbergMarquardt, {}),
    (WarpLevenbergMarquardt, {"lambda_init": "auto"}),
    (WarpLevenbergMarquardt, {"tile_size": 2}),
], ids=["sgd", "levenberg", "levenberg-auto", "levenberg-tiles"])
@pytest.mark.parametrize("shape", [(2, 12, 11, 10, 3), (2, 16, 15, 2)], ids=["3d", "2d"])
@pytest.mark.parametrize("scale", [1e-6, 1e4])
def test_step_does_not_depend_on_the_gradient_scale(optimizer_class, kwargs, shape, scale):
    grad = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    grad[1] *= 10  # each image of the batch has its own largest gradient
    moved = _step(optimizer_class, grad, lr=0.5, **kwargs)
    assert torch.allclose(_step(optimizer_class, grad * scale, lr=0.5, **kwargs), moved, rtol=1e-3, atol=1e-5)
    assert torch.allclose(moved.norm(dim=-1).flatten(1).amax(1), torch.full((2,), 0.5), rtol=1e-3)


def test_sgd_scaledown_moves_every_voxel_by_the_learning_rate():
    grad = torch.randn((1, 12, 11, 10, 3), generator=torch.Generator().manual_seed(0)) * 1e-4
    norms = _step(WarpSGD, grad, lr=0.5, compose_n=1, scaledown=True).norm(dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, 0.5), rtol=1e-3)


@pytest.mark.parametrize("tile_size", [1, 2])
def test_levenberg_takes_its_reference_once_an_image_has_a_gradient(tile_size):
    grad = torch.randn((2, 12, 11, 10, 3), generator=torch.Generator().manual_seed(0))
    warp = torch.nn.Parameter(torch.zeros_like(grad))
    optimizer = WarpLevenbergMarquardt(warp, lr=0.5, tile_size=tile_size)
    for weight in (0.0, 1.0):  # the first image has no gradient at the first step
        warp.data.zero_()
        warp.grad = grad * torch.tensor([weight, 1.0]).reshape(2, 1, 1, 1, 1)
        optimizer.step(torch.zeros(()))
    largest = warp.detach().norm(dim=-1).flatten(1).amax(1) * 11
    assert torch.allclose(largest, torch.full((2,), 0.5), rtol=1e-3)
