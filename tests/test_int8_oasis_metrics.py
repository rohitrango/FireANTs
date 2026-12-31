"""Analytic checks for the metrics used in native OASIS validation."""
import pytest
import torch
from torch.nn import functional as F

from scripts.benchmark_int8_oasis import dice_scores, jacobian_metrics


def test_oasis_macro_dice_excludes_background_and_keeps_all_35_labels():
    fixed = torch.arange(36).repeat_interleave(2)
    assert dice_scores(fixed, fixed)["macro_dice"] == 1.0
    moved = fixed.clone()
    moved[fixed == 1] = 2
    scores = dice_scores(fixed, moved)
    assert len(scores["per_label_dice"]) == 35
    assert scores["per_label_dice"][0] == 0.0
    assert scores["per_label_dice"][1] == pytest.approx(2 / 3)
    assert scores["macro_dice"] == pytest.approx((33 + 2 / 3) / 35)


@pytest.mark.parametrize("diagonal", [(1.1, 1.2, 1.3), (-1.0, 1.0, 1.0)])
def test_oasis_jacobian_matches_analytic_mapping_with_anisotropic_shape(diagonal):
    shape = (1, 1, 7, 9, 11)
    affine = torch.eye(3, 4)[None]
    identity = F.affine_grid(affine, shape, align_corners=True)
    displacement = identity * (torch.tensor(diagonal) - 1)
    foreground = torch.ones(shape[0], *shape[2:], dtype=torch.bool)
    stats = jacobian_metrics(displacement, affine, foreground)
    determinant = diagonal[0] * diagonal[1] * diagonal[2]
    for region in ("interior", "foreground"):
        assert stats[f"jacobian_min_{region}"] == pytest.approx(determinant, abs=2e-6)
        assert stats[f"jacobian_negative_fraction_{region}"] == float(determinant < 0)
