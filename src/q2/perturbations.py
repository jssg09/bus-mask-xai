"""Perturbaciones de entrada para la estabilidad de las explicaciones (Q2).

Conjunto aprobado: brillo y contraste de +-10 %, speckle multiplicativo de baja intensidad,
perdida de resolucion (reducir a la mitad y volver al tamano) y, como ajustes propios del
ecografista, ganancia dependiente de la profundidad (TGC, +-10 % entre la parte superior y la
inferior) y curva gamma (0,9 y 1,1). Se aplican sobre la imagen ya
recortada y redimensionada con letterbox (uint8, 224x224), solo dentro de la region con imagen:
el relleno negro no cambia y la geometria se conserva, asi que los mapas se comparan pixel a
pixel sin realinear. Las magnitudes se fijan en desarrollo y nunca segun el acierto del modelo
ni la conservacion de la clase predicha.
"""

from __future__ import annotations

import zlib

import cv2
import numpy as np

PERTURBATIONS: dict[str, tuple[str, float]] = {
    "brillo_+10": ("brightness", 0.10),
    "brillo_-10": ("brightness", -0.10),
    "contraste_+10": ("contrast", 0.10),
    "contraste_-10": ("contrast", -0.10),
    "speckle_0.05": ("speckle", 0.05),
    "resolucion_x0.5": ("resolution", 0.5),
    "tgc_+10": ("tgc", 0.10),
    "tgc_-10": ("tgc", -0.10),
    "gamma_0.9": ("gamma", 0.9),
    "gamma_1.1": ("gamma", 1.1),
}


def seed_for(image_id: str, name: str, base_seed: int = 20261116) -> int:
    """Semilla reproducible por imagen y perturbacion, independiente del orden de proceso."""
    return zlib.crc32(f"{image_id}|{name}|{base_seed}".encode())


def _bbox(region: np.ndarray) -> tuple[slice, slice]:
    rows, cols = np.flatnonzero(region.any(axis=1)), np.flatnonzero(region.any(axis=0))
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def perturb(image_u8: np.ndarray, region: np.ndarray, kind: str, magnitude: float, seed: int = 0) -> np.ndarray:
    x = image_u8.astype(np.float32) / 255.0
    out = x.copy()
    inside = x[region]
    if kind == "brightness":
        out[region] = inside * (1.0 + magnitude)
    elif kind == "contrast":
        mu = inside.mean()
        out[region] = (inside - mu) * (1.0 + magnitude) + mu
    elif kind == "speckle":
        noise = np.random.default_rng(seed).standard_normal(inside.shape).astype(np.float32)
        out[region] = inside * (1.0 + magnitude * noise)
    elif kind == "resolution":
        rs, cs = _bbox(region)
        crop = x[rs, cs]
        h, w = crop.shape
        small = cv2.resize(crop, (max(1, round(w * magnitude)), max(1, round(h * magnitude))), interpolation=cv2.INTER_AREA)
        out[rs, cs] = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif kind == "tgc":
        # la sonda esta arriba: la profundidad crece hacia abajo dentro de la region
        rs, _ = _bbox(region)
        depth = np.zeros(x.shape[0], dtype=np.float32)
        depth[rs] = np.linspace(0.0, 1.0, rs.stop - rs.start, dtype=np.float32)
        gain = 1.0 + magnitude * (2.0 * depth - 1.0)
        out = x * gain[:, None]
    elif kind == "gamma":
        out[region] = inside ** magnitude
    else:
        raise ValueError(f"Perturbacion desconocida: {kind}")
    out[~region] = x[~region]
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def perturb_all(image_u8: np.ndarray, region: np.ndarray, image_id: str,
                perturbations: dict[str, tuple[str, float]] = PERTURBATIONS) -> dict[str, np.ndarray]:
    return {name: perturb(image_u8, region, kind, mag, seed_for(image_id, name))
            for name, (kind, mag) in perturbations.items()}
