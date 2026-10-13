"""Pruebas del preprocesado de Diptho et al. replicado en bus_preprocessing.py."""

from __future__ import annotations

import numpy as np

from src.data.bus_preprocessing import apply_clahe, percentile_clip_rescale, preprocess


def test_percentile_clip_rescale_spans_full_range():
    rng = np.random.default_rng(0)
    image = rng.integers(50, 150, size=(64, 64), dtype=np.uint8)
    # un pico de intensidad extrema que, sin recorte, comprimiria el resto
    # de la distribucion (50-150) hacia la mitad inferior del rango de salida
    image[0, 0] = 255

    result = percentile_clip_rescale(image)

    assert result.dtype == np.uint8
    assert result.min() == 0
    # el recorte usa el percentil 99 (~149) como techo, no el maximo real
    # (255): por eso la mediana de la distribucion principal (50-150) debe
    # mapear a un valor relativamente alto, no quedar comprimida hacia la
    # mitad inferior del rango como ocurriria sin recorte (~62 en este caso).
    assert np.median(result) > 100


def test_percentile_clip_rescale_handles_uniform_image():
    image = np.full((32, 32), 128, dtype=np.uint8)

    result = percentile_clip_rescale(image)

    assert result.shape == image.shape  # no debe lanzar excepcion por division entre cero


def test_apply_clahe_preserves_shape_and_dtype():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)

    result = apply_clahe(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_preprocess_composes_both_steps():
    rng = np.random.default_rng(2)
    image = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)

    result = preprocess(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
