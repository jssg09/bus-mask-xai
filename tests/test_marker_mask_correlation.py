"""Pruebas de la logica geometrica del diagnostico marca-mascara.

No se prueba la calidad del heuristico sobre imagenes reales (no hay
ground truth de "es una cruz de calibre"): solo se verifica que la deteccion
de componentes conexas y el calculo de distancia hacen lo que deben sobre
casos sinteticos con respuesta conocida.
"""

from __future__ import annotations

import numpy as np

from src.data.marker_mask_correlation import detect_bright_blobs, distance_to_mask


def test_detect_bright_blobs_finds_isolated_bright_square():
    image = np.zeros((50, 50), dtype=np.uint8)
    image[10:15, 20:25] = 255  # cuadrado brillante de 5x5 = 25 px, centro en (22, 12)

    blobs = detect_bright_blobs(image)

    assert len(blobs) == 1
    cx, cy, area = blobs[0]
    assert area == 25
    assert abs(cx - 22) < 1
    assert abs(cy - 12) < 1


def test_detect_bright_blobs_ignores_large_bright_regions():
    image = np.zeros((50, 50), dtype=np.uint8)
    image[0:50, 0:50] = 255  # toda la imagen brillante: no es una marca pequena

    assert detect_bright_blobs(image) == []


def test_detect_bright_blobs_ignores_dim_regions():
    image = np.full((50, 50), 200, dtype=np.uint8)  # por debajo del umbral de brillo
    image[10:15, 20:25] = 240

    assert detect_bright_blobs(image) == []


def test_distance_to_mask_is_zero_inside_mask():
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[20:30, 20:30] = 255

    assert distance_to_mask(mask, x=25, y=25) == 0.0


def test_distance_to_mask_matches_manual_euclidean_distance():
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[20, 20] = 255  # un unico pixel de mascara

    distance = distance_to_mask(mask, x=20, y=30)  # 10 px en linea recta

    assert abs(distance - 10.0) < 0.5  # cv2.distanceTransform aproxima, no es exacto
