"""Replica exacta del preprocesado de Diptho et al. (2026), seccion 3.5:

  (i) escala de grises de 1 canal (ya lo es en BUS-BRA);
  (ii) recorte de intensidad a los percentiles 1 y 99 DE CADA IMAGEN y
       remapeo lineal del rango retenido a [0, 255];
  (iii) CLAHE (contrast-limited adaptive histogram equalization) con
       clipLimit=2.0 y rejilla de tiles 8x8.

Sin estadisticas cruzadas entre imagenes ni parametros ajustados: cada
imagen se procesa de forma independiente, igual que en el paper.
"""

from __future__ import annotations

import cv2
import numpy as np

CLIP_LOW_PERCENTILE = 1
CLIP_HIGH_PERCENTILE = 99
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)


def percentile_clip_rescale(image: np.ndarray) -> np.ndarray:
    """Recorta a los percentiles 1/99 de la propia imagen y remapea a [0,255]."""
    low, high = np.percentile(image, [CLIP_LOW_PERCENTILE, CLIP_HIGH_PERCENTILE])
    if high <= low:
        return image.copy()
    clipped = np.clip(image.astype(np.float32), low, high)
    rescaled = (clipped - low) * (255.0 / (high - low))
    return np.clip(rescaled, 0, 255).astype(np.uint8)


def apply_clahe(image: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    return clahe.apply(image)


def preprocess(image: np.ndarray) -> np.ndarray:
    """Cadena completa: recorte de percentiles + CLAHE, en ese orden."""
    return apply_clahe(percentile_clip_rescale(image))
