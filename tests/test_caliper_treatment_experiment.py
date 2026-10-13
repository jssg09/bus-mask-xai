"""Pruebas de la logica determinista del experimento de tratamiento de
calcos (muestreo estratificado, regiones, metricas). No se prueba contra el
dataset real completo (eso se ejecuta aparte con `python -m
src.data.caliper_treatment_experiment`); aqui solo se verifica que la
geometria y las metricas hacen lo que deben sobre casos sinteticos.
"""

from __future__ import annotations

import random

import numpy as np

from src.data.caliper_treatment_experiment import (
    build_regions,
    compute_condition_metrics,
    detect_blob_component_mask,
    region_intensity_stats,
)


def test_build_regions_mark_and_ring_do_not_overlap_lesion_or_each_other():
    shape = (100, 100)
    lesion_mask = np.zeros(shape, dtype=bool)
    lesion_mask[40:60, 40:60] = True
    mark_mask = np.zeros(shape, dtype=bool)
    mark_mask[49:52, 49:52] = True
    rng = random.Random(0)

    regions = build_regions(shape, lesion_mask, mark_mask, rng=rng)

    assert not np.any(regions["mark"] & regions["ring"])
    assert not np.any(regions["ring"] & regions["lesion"])
    assert not np.any(regions["background"] & regions["lesion"])


def test_build_regions_background_avoids_mark_window():
    shape = (100, 100)
    lesion_mask = np.zeros(shape, dtype=bool)
    mark_mask = np.zeros(shape, dtype=bool)
    mark_mask[49:52, 49:52] = True
    rng = random.Random(0)

    regions = build_regions(shape, lesion_mask, mark_mask, rng=rng)

    mark_and_ring_area = regions["mark"] | regions["ring"]
    assert not np.any(regions["background"] & mark_and_ring_area)


def test_build_regions_without_blob_has_no_mark_or_ring():
    shape = (100, 100)
    lesion_mask = np.zeros(shape, dtype=bool)
    rng = random.Random(0)

    regions = build_regions(shape, lesion_mask, mark_mask=None, rng=rng)

    assert "mark" not in regions
    assert "ring" not in regions
    assert "background" in regions


def test_region_intensity_stats_on_uniform_region():
    image = np.full((20, 20), 100, dtype=np.uint8)
    region = np.zeros((20, 20), dtype=bool)
    region[5:10, 5:10] = True

    stats = region_intensity_stats(image, region)

    assert stats["mean"] == 100.0
    assert stats["std"] == 0.0
    assert stats["n_pixels"] == 25


def test_region_intensity_stats_on_empty_region_returns_nan():
    image = np.full((20, 20), 100, dtype=np.uint8)
    region = np.zeros((20, 20), dtype=bool)

    stats = region_intensity_stats(image, region)

    assert np.isnan(stats["mean"])
    assert stats["n_pixels"] == 0


def test_compute_condition_metrics_mark_vs_ring_contrast():
    shape = (60, 60)
    image = np.full(shape, 50, dtype=np.uint8)
    image[25:35, 25:35] = 255  # marca brillante
    lesion_mask = np.zeros(shape, dtype=bool)
    mark_mask = np.zeros(shape, dtype=bool)
    mark_mask[25:35, 25:35] = True
    rng = random.Random(0)
    regions = build_regions(shape, lesion_mask, mark_mask, rng=rng)

    metrics = compute_condition_metrics(image, regions)

    assert metrics["mark_mean"] > metrics["ring_mean"]
    assert metrics["mark_vs_ring_contrast"] > 0


def test_detect_blob_component_mask_finds_exact_pixels_not_a_window():
    image = np.full((50, 50), 100, dtype=np.uint8)
    image[20:25, 20:25] = 255  # marca de 5x5 = 25 px

    mask = detect_blob_component_mask(image, cx=22.0, cy=22.0)

    assert mask is not None
    assert mask.sum() == 25  # exactamente los pixeles de la marca, no una ventana mas grande
    assert mask[22, 22]
    assert not mask[0, 0]


def test_detect_blob_component_mask_returns_none_when_nothing_matches():
    image = np.full((50, 50), 100, dtype=np.uint8)

    mask = detect_blob_component_mask(image, cx=22.0, cy=22.0)

    assert mask is None
