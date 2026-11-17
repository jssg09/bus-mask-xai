"""Comparacion de mapas de atribucion entre si (estabilidad, X) y con la mascara (localizacion).

Todo se calcula en el espacio 224x224 del letterbox y solo dentro de la region con imagen, sin el
relleno negro. Binarizacion por defecto al 50 % del maximo de cada mapa (propuesta pendiente de
confirmar); `energy_in_mask` y `map_correlation` no dependen de umbral.
"""

from __future__ import annotations

import numpy as np

from src.data.bus_bra.transforms import LetterboxInfo

THRESHOLD_FRAC = 0.5


def valid_region(info: LetterboxInfo) -> np.ndarray:
    region = np.zeros((info.size, info.size), dtype=bool)
    region[info.top:info.top + info.new_h, info.left:info.left + info.new_w] = True
    return region


def binarize(cam: np.ndarray, region: np.ndarray, frac: float = THRESHOLD_FRAC) -> np.ndarray:
    peak = cam[region].max(initial=0.0)
    if peak <= 0:
        return np.zeros_like(region)
    return (cam >= frac * peak) & region


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def dice(a: np.ndarray, b: np.ndarray) -> float:
    total = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / total) if total else 0.0


def energy_in_mask(cam: np.ndarray, mask: np.ndarray, region: np.ndarray) -> float:
    """Fraccion de la energia del mapa (dentro de la region) que cae en la mascara; 0 si el mapa es nulo."""
    total = cam[region].sum()
    return float(cam[region & mask.astype(bool)].sum() / total) if total > 0 else 0.0


def map_correlation(a: np.ndarray, b: np.ndarray, region: np.ndarray) -> float:
    """Correlacion de Pearson entre dos mapas dentro de la region; 0 si alguno es constante."""
    x, y = a[region].ravel(), b[region].ravel()
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def instability(cam_ref: np.ndarray, cam_pert: np.ndarray, region: np.ndarray, frac: float = THRESHOLD_FRAC) -> dict:
    """Inestabilidad entre el mapa original y el perturbado (mayor = mas inestable).

    Un mapa degenerado (nulo) da IoU 0 y correlacion 0, es decir, inestabilidad maxima: regla
    provisional para no descartar esos casos.
    """
    return {
        "x_iou": 1.0 - iou(binarize(cam_ref, region, frac), binarize(cam_pert, region, frac)),
        "x_corr": 1.0 - map_correlation(cam_ref, cam_pert, region),
    }


def localization(cam: np.ndarray, mask: np.ndarray, region: np.ndarray, frac: float = THRESHOLD_FRAC) -> dict:
    """Alineamiento del mapa con la mascara de la lesion (Q1 y descripcion de Q2)."""
    binary = binarize(cam, region, frac)
    target = mask.astype(bool) & region
    return {"dice": dice(binary, target), "iou": iou(binary, target), "energy_in_mask": energy_in_mask(cam, mask, region)}
