import numpy as np
import pytest

from src.pilot.cross_treatment import (
    METHODS,
    fit_cross_mask,
    inpaint,
    mark_mask_from_points,
    placebo_mask,
    render_synthetic_cross,
)


@pytest.fixture
def speckle_image():
    rng = np.random.default_rng(0)
    return np.clip(rng.normal(90, 12, size=(120, 140)), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("shape", ["+", "x"])
@pytest.mark.parametrize("offset", [45, 120])
def test_fit_cross_recovers_faint_and_bright_crosses(speckle_image, shape, offset):
    marked, truth = render_synthetic_cross(speckle_image, 60, 50, 4, shape, 90 + offset)
    fitted = fit_cross_mask(marked, 61, 49)
    assert (fitted & truth).sum() / truth.sum() > 0.8


@pytest.mark.parametrize("method", METHODS)
def test_inpaint_only_touches_masked_pixels(speckle_image, method):
    marked, _ = render_synthetic_cross(speckle_image, 60, 50, 4, "+", 220)
    mask, _ = mark_mask_from_points(marked, [(60, 50)])
    treated = inpaint(marked, mask, method, np.random.default_rng(1))
    assert (treated[~mask] == marked[~mask]).all()
    assert np.abs(treated[mask].astype(int) - 220).mean() > 50


def test_placebo_has_same_area_and_avoids_forbidden(speckle_image):
    marked, _ = render_synthetic_cross(speckle_image, 60, 50, 4, "+", 220)
    mask, _ = mark_mask_from_points(marked, [(60, 50)])
    placebo = placebo_mask(marked, mask, forbidden=mask, rng=np.random.default_rng(2))
    assert placebo is not None
    assert placebo.sum() == mask.sum()
    assert not (placebo & mask).any()
