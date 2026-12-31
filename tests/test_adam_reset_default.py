# Copyright (c) 2026 Rohit Jena. All rights reserved.
#
# This file is part of FireANTs, distributed under the terms of
# the FireANTs License version 1.0. A copy of the license can be found
# in the LICENSE file at the root of this repository.
#
# IMPORTANT: Any use of this file, in whole or in part, must retain
# this header and comply with the terms of the license.
import pytest
import torch
import numpy as np
import SimpleITK as sitk
from fireants.io.image import Image, BatchedImages
from fireants.registration.greedy import GreedyRegistration
from fireants.registration.syn import SyNRegistration
from fireants.registration.optimizers.adam import WarpAdam


def _images():
    x = np.random.default_rng(0).random((16, 16, 16)).astype(np.float32)
    return [BatchedImages([Image(sitk.GetImageFromArray(x), device="cpu")]) for _ in range(2)]


def _optimizers(reg):
    warps = [reg.warp] if hasattr(reg, "warp") else [reg.fwd_warp, reg.rev_warp]
    return [w.optimizer for w in warps]


@pytest.mark.parametrize("cls", [GreedyRegistration, SyNRegistration])
def test_adam_moments_are_carried_between_scales_by_default(cls):
    fixed, moving = _images()
    reg = cls(scales=[2, 1], iterations=[1, 1], fixed_images=fixed, moving_images=moving, loss_type="mse", optimizer="adam", optimizer_lr=0.1)
    assert not any(o.reset for o in _optimizers(reg))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_adam_reset_keeps_the_moment_dtype(dtype):
    warp = torch.zeros(1, 8, 8, 8, 3, dtype=dtype)
    opt = WarpAdam(warp, lr=0.1, reset=True, dtype=dtype)
    opt.set_data_and_size(torch.zeros(1, 16, 16, 16, 3, dtype=dtype), [16, 16, 16])
    assert opt.exp_avg.shape[1:4] == (16, 16, 16) and opt.exp_avg_sq.shape[1:4] == (16, 16, 16)
    assert opt.exp_avg.dtype == dtype and opt.exp_avg_sq.dtype == dtype
