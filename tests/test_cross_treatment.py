import cv2
import numpy as np
import pytest

from src.pilot.cross_treatment import (
    METHODS,
    fit_cross_mask,
    inpaint,
    mark_mask_from_points,
    placebo_mask,
    random_edit_mask,
    render_synthetic_cross,
    treat_with_random_edits,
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


def test_random_edits_avoid_marks_and_only_touch_edited_pixels(speckle_image):
    marked, _ = render_synthetic_cross(speckle_image, 60, 50, 4, "+", 220)
    marks, _ = mark_mask_from_points(marked, [(60, 50)])
    rng = np.random.default_rng(3)
    random_only = random_edit_mask(marked.shape, rng, forbidden=marks, n_sites=4)
    n_components = cv2.connectedComponents(random_only.astype(np.uint8), connectivity=8)[0] - 1
    assert n_components == 4
    assert not (random_only & marks).any()

    treated, edits = treat_with_random_edits(marked, marks, np.random.default_rng(4))
    assert (edits & marks).sum() == marks.sum()
    assert (treated[~edits] == marked[~edits]).all()
